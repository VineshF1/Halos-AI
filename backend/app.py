"""
app.py — FastAPI backend for Halos AI.

Endpoints:
  POST /api/v1/chat         hybrid RAG (trivia) or Text-to-SQL (statistics)
  POST /api/v1/chat/stream  same, streamed as Server-Sent Events
  POST /api/v1/feedback     per-answer thumbs up/down, stored for evaluation
  GET  /api/v1/health       health check (used by the frontend wake toggle)
  GET  /metrics             Prometheus text exposition

Cross-cutting concerns live in dedicated modules:
  sanitizer.py      input validation and prompt-injection detection
  rate_limiter.py   per-IP sliding window
  observability.py  request traces, structured logs, metrics
  llm_client.py     timeouts, retries, fallback model, circuit breakers
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from typing import Any, Iterator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from config import LLM_MODEL, NVIDIA_EMBEDDING_MODEL, RERANK_ENABLED
from db import close_pools, connection, warm_pools
from observability import METRICS, ObservabilityMiddleware, current_trace
from rag_pipeline import rag_answer, rag_answer_stream, rewrite_query
from rate_limiter import RateLimitMiddleware
from sanitizer import (
    check_injection,
    sanitize_text,
    validate_history,
    validate_metadata_filter,
    validate_message,
)
from sql_pipeline import OFF_TOPIC_ANSWER, SQLAnswer, answer_question

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("halos.api")

@asynccontextmanager
async def lifespan(_: FastAPI):
    warm_pools()
    yield
    close_pools()


app = FastAPI(title="Halos F1 AI", version="2.0.0", lifespan=lifespan)

_CORS_ORIGINS = [o.strip() for o in os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,https://halos-ai.vercel.app"
).split(",") if o.strip()]

# Middleware runs outermost-first in reverse registration order, so the
# observability layer is added last to time the whole request.
app.add_middleware(CORSMiddleware, allow_origins=_CORS_ORIGINS,
                   allow_methods=["*"], allow_headers=["*"])
app.add_middleware(RateLimitMiddleware)
app.add_middleware(ObservabilityMiddleware)


# ═══════════════════════════════════════════════════════════════════════════
# Schemas
# ═══════════════════════════════════════════════════════════════════════════

class HistoryItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryItem] = Field(default_factory=list)
    metadata_filter: dict[str, Any] | None = None

    _validate_message = field_validator("message")(validate_message)

    @field_validator("history", mode="before")
    @classmethod
    def _to_dicts(cls, value: Any) -> Any:
        if value is None:
            return []
        items = [item.model_dump() if isinstance(item, HistoryItem) else item for item in value]
        return validate_history(items)

    _validate_meta = field_validator("metadata_filter")(validate_metadata_filter)


class Source(BaseModel):
    n: int
    id: int
    url: str
    chunk_index: int
    score: float


class ChatResponse(BaseModel):
    reply: str
    route: str
    sources: list[Source] = Field(default_factory=list)
    request_id: str | None = None
    latency_ms: float = 0.0
    refused: bool = False


class FeedbackRequest(BaseModel):
    request_id: str
    rating: str
    question: str = ""
    answer: str = ""
    route: str = ""

    @field_validator("rating")
    @classmethod
    def _rating_allowed(cls, value: str) -> str:
        if value not in ("up", "down"):
            raise ValueError("rating must be 'up' or 'down'")
        return value

    @field_validator("question", "answer")
    @classmethod
    def _limit_length(cls, value: str) -> str:
        return sanitize_text(value)[:2000]

    @field_validator("request_id")
    @classmethod
    def _request_id_format(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError("invalid request_id")
        return value


# ═══════════════════════════════════════════════════════════════════════════
# Query router
# ═══════════════════════════════════════════════════════════════════════════

_STATS_PATTERN = re.compile(
    r"\b(win|wins|won|winner|champion|championship|championships|point|points|pole|poles"
    r"|podium|podiums|finish|finished|fastest lap|dnf|retire|retired|crash|grid|qualif\w*"
    r"|season|standings|constructor|constructors|driver.{0,3}s title|race.{0,3}s result"
    r"|grand prix|record|records|consecutive|streak|hat trick|grand slam|how many)\b",
    re.IGNORECASE,
)
_YEAR_PATTERN = re.compile(r"\b(19|20)\d{2}\b")
_STATS_ONLY_CIRCUITS = re.compile(
    r"\b(monaco|bahrain|silverstone|spa|monza|suzuka|jeddah|qatar|abu dhabi|imola"
    r"|barcelona|zandvoort|singapore|austin|cota|mexico|brazil|interlagos|vegas)\b",
    re.IGNORECASE,
)
_NARRATIVE_HINTS = re.compile(
    r"\b(tell me about|explain|why|history of|describe|meaning|biography)\b",
    re.IGNORECASE,
)
_STRONG_STATS = re.compile(
    r"\b(p\d{1,2}|standings?|championships?|champions?|points?|wins?|won|winner"
    r"|poles?|podiums?|constructors?|drove for|drove in|raced for|driver line-?up"
    r"|line-?up)\b",
    re.IGNORECASE,
)
_WEAK_TRIVIA = re.compile(r"\b(who is|who was)\b", re.IGNORECASE)


def classify_query(text: str) -> str:
    """
    Route to the statistics (SQL) or trivia (RAG) pipeline.

    Trivia cues win first: "tell me about the 2024 season" is a narrative
    question even though it contains a year and the word "season".
    """
    if _NARRATIVE_HINTS.search(text):
        return "trivia"
    if _STRONG_STATS.search(text):
        return "stats"
    if _WEAK_TRIVIA.search(text):
        return "trivia"
    score = len(_STATS_PATTERN.findall(text))
    if _YEAR_PATTERN.search(text):
        score += 1
    if _STATS_ONLY_CIRCUITS.search(text):
        score += 1
    return "stats" if score >= 1 else "trivia"


# ═══════════════════════════════════════════════════════════════════════════
# Pipeline execution
# ═══════════════════════════════════════════════════════════════════════════

def _history_pairs(req: ChatRequest) -> list[dict[str, str]]:
    """History for rewriting, with the current message removed.

    The frontend appends the outgoing question to the history it sends, so the
    same text arrives twice; keeping both makes the rewriter treat the question
    as its own context.
    """
    pairs = [{"role": item.role, "content": item.content} for item in req.history]
    while (
        pairs
        and pairs[-1]["role"] == "user"
        and pairs[-1]["content"].strip() == req.message.strip()
    ):
        pairs.pop()
    return pairs


_FOLLOW_UP = re.compile(
    r"^\s*(then|and|so|also|what about|how about|where is|where's|where does)\b",
    re.IGNORECASE,
)
_STAT_CUE = re.compile(
    r"\b(constructors?|drivers?.{0,3}championship|standings?)\b", re.IGNORECASE
)
_META_FOLLOW_UP = re.compile(r"\bi\s+(asked|meant|was asking)\b", re.IGNORECASE)
_REMAINING = re.compile(r"\b(remaining|other|rest)\b", re.IGNORECASE)
_EXCLUDED = re.compile(r"\b(other than|excluding|except)\b", re.IGNORECASE)


def _referenced_driver(history: list[dict[str, str]]) -> str:
    """Full name of the driver a follow-up refers to, e.g. 'Max' -> Max Verstappen."""
    with connection() as cur:
        cur.execute("SELECT DISTINCT driver_full_name FROM race_results")
        names = [row[0] for row in cur.fetchall()]
    for item in reversed(history):
        text = item["content"].lower()
        for name in names:
            parts = name.lower().split()
            if name.lower() in text or any(
                re.search(rf"\b{re.escape(part)}\b", text) for part in parts
            ):
                return name
    return ""


def _borrow_complement_subject(message: str, history: list[dict[str, str]]) -> str:
    """Turn 'the remaining races' into '... other than <driver>'."""
    if not _REMAINING.search(message) or _EXCLUDED.search(message):
        return message
    driver = _referenced_driver(history)
    return f"{message.rstrip(' ?.')} other than {driver}" if driver else message


def _borrow_stat_cue(message: str, history: list[dict[str, str]]) -> str:
    """Keep the statistic a follow-up asks about.

    "where did cadillac finish then" after a constructors question means the
    constructors championship, not a race finish; the rewriter often drops the
    statistic, so copy the last one the user named.
    """
    if _NARRATIVE_HINTS.search(message) or _STAT_CUE.search(message):
        return message
    cue = ""
    plain_question = ""
    for item in reversed(history):
        if item["role"] != "user":
            continue
        question = item["content"]
        if not plain_question and not _STAT_CUE.search(question):
            plain_question = question
        if re.search(r"constructors?", question, re.IGNORECASE):
            cue = "in the constructors championship"
            break
        if re.search(r"drivers?.{0,3}championship|standings?", question, re.IGNORECASE):
            cue = "in the drivers championship"
            break
    if not cue:
        return message
    base = plain_question if _META_FOLLOW_UP.search(message) and plain_question else message
    return f"{base.rstrip(' ?.')} {cue}"


def _contextual_message(req: ChatRequest) -> str:
    """Attach the previous question to a terse follow-up so it can be resolved."""
    pairs = [(item.role, item.content) for item in req.history]
    if pairs and pairs[-1] == ("user", req.message):
        pairs = pairs[:-1]
    previous = [content for role, content in pairs if role == "user"]
    if not previous:
        return req.message
    if not (len(req.message.split()) <= 6 or _FOLLOW_UP.search(req.message)):
        return req.message
    history = _history_pairs(req)
    resolved = rewrite_query(req.message, history).strip() or req.message
    resolved = _borrow_stat_cue(resolved, history)
    return _borrow_complement_subject(resolved, history)


def _elapsed_ms(trace) -> float:
    """Elapsed time so far; the middleware sets total_ms only after the response."""
    return round((time.perf_counter() - trace.started) * 1000, 2) if trace else 0.0


def _run(req: ChatRequest) -> ChatResponse:
    check_injection(req.message)
    for item in req.history:
        check_injection(item.content)

    trace = current_trace()
    message = _contextual_message(req)
    route = classify_query(message)
    if trace is not None:
        trace.route_decision = route

    if route == "stats":
        sql_result: SQLAnswer = answer_question(message)
        if sql_result.off_topic or sql_result.error or not sql_result.answer:
            log.info("SQL path unusable (%s) — not asking Wikipedia for numbers", sql_result.error or "off-topic")
            reply = (
                OFF_TOPIC_ANSWER
                if sql_result.off_topic
                else "I couldn't answer that from the results data. "
                "Try naming the season, race or driver."
            )
            return ChatResponse(
                reply=reply,
                route="stats",
                request_id=trace.request_id if trace else None,
                latency_ms=_elapsed_ms(trace),
                refused=sql_result.off_topic,
            )
        return ChatResponse(
            reply=sql_result.answer,
            route="stats",
            request_id=trace.request_id if trace else None,
            latency_ms=_elapsed_ms(trace),
        )

    result = rag_answer(req.message, _history_pairs(req), req.metadata_filter)
    return ChatResponse(
        reply=result.answer,
        route=route,
        sources=[Source(**s) for s in result.sources],
        request_id=trace.request_id if trace else None,
        latency_ms=_elapsed_ms(trace),
        refused=result.refused,
    )


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


def _stream(req: ChatRequest) -> Iterator[str]:
    check_injection(req.message)
    for item in req.history:
        check_injection(item.content)

    trace = current_trace()
    message = _contextual_message(req)
    route = classify_query(message)
    if trace is not None:
        trace.route_decision = route

    yield _sse({"type": "meta", "route": route, "request_id": trace.request_id if trace else None})

    if route == "stats":
        result = answer_question(message)
        if result.off_topic or result.error or not result.answer:
            reply = (
                OFF_TOPIC_ANSWER
                if result.off_topic
                else "I couldn't answer that from the results data. "
                "Try naming the season, race or driver."
            )
            yield _sse({"type": "delta", "text": reply})
            yield _sse({"type": "done"})
            return
        yield _sse({"type": "delta", "text": result.answer})
    else:
        for event in rag_answer_stream(req.message, _history_pairs(req), req.metadata_filter):
            yield _sse(event)

    yield _sse({"type": "done"})


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        return _run(req)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        log.error("Chat error: %s", exc, exc_info=True)
        trace = current_trace()
        if trace is not None:
            trace.errors.append(type(exc).__name__)
        raise HTTPException(status_code=500, detail="The assistant failed to answer. Please retry.")


@app.post("/api/v1/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        _stream(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@app.post("/api/v1/feedback")
def feedback(req: FeedbackRequest) -> dict[str, str]:
    try:
        with connection() as cur:
            cur.execute(
                "INSERT INTO answer_feedback (request_id, rating, question, answer, route) "
                "VALUES (%s, %s, %s, %s, %s)",
                (req.request_id, req.rating, req.question, req.answer, req.route),
            )
    except Exception as exc:  # noqa: BLE001
        log.warning("Feedback not stored: %s", exc)
        raise HTTPException(status_code=503, detail="Feedback storage unavailable") from exc
    METRICS.inc("halos_feedback_total", {"rating": req.rating}, help_text="User feedback ratings")
    return {"status": "recorded"}


# ═══════════════════════════════════════════════════════════════════════════
# Health and metrics
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/")
def root() -> dict[str, str]:
    return {"service": "Halos F1 AI", "status": "running"}


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "llm_model": LLM_MODEL,
        "embedding_model": NVIDIA_EMBEDDING_MODEL,
        "rerank_enabled": RERANK_ENABLED,
    }


@app.get("/health")
def health_alias() -> dict[str, Any]:
    """Alias for uptime monitors configured against the original path."""
    return health()


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return METRICS.render()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
