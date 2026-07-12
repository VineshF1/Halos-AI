"""
app.py — FastAPI backend for Halos F1 AI Chatbot

Endpoints:
  POST /api/v1/chat   — hybrid RAG (Wikipedia trivia) + Text-to-SQL (statistics)
  GET  /api/v1/health — health check (used by wake-up toggle)

Security features:
  - Input validation via Pydantic field validators  (sanitizer.py)
  - Prompt injection detection                     (sanitizer.py)
  - Rate limiting (in-memory sliding window)       (rate_limiter.py)
  - Hallucination prevention via strict grounding  (rag_pipeline.py)
  - Read-only DB user + SQL validation             (app.py)
"""

import json
import logging
import os
import re
import sys
from typing import Any

# Ensure backend/ is on the path so local imports (config, rag_pipeline, etc.) resolve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import psycopg2
import psycopg2.extras
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel, field_validator

from config import (
    ADMIN_CONN_STR,
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    NVIDIA_EMBEDDING_MODEL,
    LLM_MODEL,
    LLM_MAX_TOKENS_RESPONSE,
    READONLY_CONN_STR,
    SQL_QUERY_TIMEOUT_SECONDS,
)
from rag_pipeline import rag_answer
from rate_limiter import RateLimitMiddleware
from sanitizer import (
    check_injection,
    check_injection_bulk,
    sanitize_text,
    validate_history,
    validate_metadata_filter,
    validate_message,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("halos_api")

app = FastAPI(title="Halos F1 AI")

# ── CORS: allow Vercel frontend and local dev ──────────────────────────────
_CORS_ORIGINS = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,https://halos-ai.vercel.app",
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Rate limiting middleware (per-IP sliding window) ───────────────────────
app.add_middleware(RateLimitMiddleware)

# ── Unified Nvidia client (embeddings + LLM) ───────────────────────────────
_nv_client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)


# ── Schema with Pydantic validators ────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    history: list[dict[str, str]] = []
    metadata_filter: dict[str, Any] | None = None

    # ── Field validators ──────────────────────────────────────────────
    _validate_message = field_validator("message")(validate_message)
    _validate_history = field_validator("history")(validate_history)
    _validate_meta = field_validator("metadata_filter")(validate_metadata_filter)


class ChatResponse(BaseModel):
    reply: str


# ── Query classifier ──────────────────────────────────────────────────────

_STATS_PATTERN = re.compile(
    r"\b(win|won|winner|champion|championship|point|pole|podium|finish|fastest lap"
    r"|dnf|retire|crash|grid|qualif|season|standings|constructor|driver.*title"
    r"|race.*result|grand prix|monaco|bahrain|silverstone|spa|monza|suzuka"
    r"|record|consecutive|streak|hat trick|grand slam"
    r"|time\s+champion|world\s+champion|title|standings)\b",
    re.IGNORECASE,
)

_CHAMPIONSHIP_PATTERN = re.compile(
    r"(time\s+champion|world\s+champion|championship|title|standings|leader)",
    re.IGNORECASE,
)

def classify_query(text: str) -> str:
    stats_matches = _STATS_PATTERN.findall(text)
    is_championship = bool(_CHAMPIONSHIP_PATTERN.search(text))
    score = len(stats_matches)
    if is_championship:
        score += 1
    year_match = re.search(r"\b(19|20)\d{2}\b", text)
    if year_match:
        score += 1
    return "stats" if score >= 1 else "trivia"


# ── RAG search (delegates to rag_pipeline) ─────────────────────────────────

def embed_text(text: str) -> list[float]:
    resp = _nv_client.embeddings.create(
        model=NVIDIA_EMBEDDING_MODEL,
        input=text,
        extra_body={"input_type": "query"},
    )
    return resp.data[0].embedding


# ── SQL agent integration ─────────────────────────────────────────────────

_DESTRUCTIVE_PATTERN = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|TRUNCATE|CREATE|REPLACE"
    r"|GRANT|REVOKE|EXECUTE|CALL|MERGE|LOAD)\b", re.IGNORECASE)

_SQL_SYSTEM = (
    "You generate PostgreSQL SELECT queries for an F1 database.\n"
    "Rules:\n"
    "- Output ONLY the SQL. No explanations, no markdown.\n"
    "- Use season (NOT year) for the year column.\n"
    "- Use ILIKE for fuzzy matching on race_name, driver_full_name, team_name.\n"
    "- finishing_position=1 = winner.\n"
    "- driver_code is 3-letter (VER, HAM, LEC).\n"
    "- If not about F1 stats, output: -- NOT_F1\n\n"
    "Tables:\n"
    "  races: race_id, season, round, race_name, circuit, date\n"
    "  race_results: result_id, race_id, driver_code, driver_full_name, team_name, "
    "grid_position, finishing_position, points, laps, status, race_time_seconds\n"
    "  qualifying_results: qualifying_id, race_id, driver_code, driver_full_name, "
    "team_name, position, q1_seconds, q2_seconds, q3_seconds\n\n"
    "Join pattern: races r JOIN race_results rr ON r.race_id = rr.race_id\n\n"
    "Examples:\n"
    "-- Who won the 2025 Monaco GP?\n"
    "SELECT rr.driver_full_name, rr.team_name FROM races r JOIN race_results rr ON r.race_id = rr.race_id WHERE r.season = 2025 AND r.race_name ILIKE '%monaco%' AND rr.finishing_position = 1;\n"
    "-- How many wins does Verstappen have?\n"
    "SELECT COUNT(*) FROM races r JOIN race_results rr ON r.race_id = rr.race_id WHERE rr.driver_code = 'VER' AND rr.finishing_position = 1;\n"
    "-- 2024 constructor standings\n"
    "SELECT rr.team_name, SUM(rr.points) FROM races r JOIN race_results rr ON r.race_id = rr.race_id WHERE r.season = 2024 GROUP BY rr.team_name ORDER BY SUM(rr.points) DESC;"
)

def _validate_sql(sql: str) -> str | None:
    s = sql.strip().rstrip(";").strip()
    if not s:
        return "Empty SQL."
    if s.startswith("-- NOT_F1"):
        return None  # Not an F1 question — handled gracefully in sql_answer
    if not re.match(r"^\s*(SELECT|WITH)\s", s, re.IGNORECASE):
        return "Only SELECT permitted."
    if _DESTRUCTIVE_PATTERN.search(s):
        return "Destructive SQL not allowed."
    return None

def sql_answer(question: str) -> str:
    # Generate SQL
    resp = _nv_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": _SQL_SYSTEM},
            {"role": "user", "content": question},
        ],
        temperature=0,
        max_tokens=500,
    )
    sql = resp.choices[0].message.content.strip()
    m = re.search(r"```(?:sql)?\s*\n?(.*?)```", sql, re.DOTALL | re.IGNORECASE)
    if m:
        sql = m.group(1).strip()
    sql = sql.strip("` \n\t\r")

    # Graceful handling of non-F1 questions
    if sql.startswith("-- NOT_F1") or "NOT_F1" in sql:
        return "I'm an F1 assistant and can only answer Formula 1 statistics questions."

    err = _validate_sql(sql)
    if err:
        return f"Could not generate a valid query: {err}"

    # Execute
    conn = psycopg2.connect(READONLY_CONN_STR)
    try:
        cur = conn.cursor()
        cur.execute(f"SET statement_timeout = '{SQL_QUERY_TIMEOUT_SECONDS * 1000}'")
        cur.execute(sql)
        cols = [desc[0] for desc in cur.description] if cur.description else []
        rows = cur.fetchall()
        results = [dict(zip(cols, r)) for r in rows]
    except Exception as exc:
        return f"Query error: {exc}"
    finally:
        cur.close()
        conn.close()

    # Format answer
    resp2 = _nv_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are an F1 statistician. Answer concisely from the data. Do NOT use your own knowledge."},
            {"role": "user", "content": f"Question: {question}\nSQL: {sql}\nResults: {json.dumps(results, default=str)}"},
        ],
        temperature=0.3,
        max_tokens=LLM_MAX_TOKENS_RESPONSE,
    )
    content = resp2.choices[0].message.content
    return content.strip() if content else "No results found."


# ── Chat endpoint ─────────────────────────────────────────────────────────

@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        # ── Security: prompt-injection check on message + history ──
        check_injection(req.message)
        for h in req.history:
            check_injection(h.get("content", ""))

        query_type = classify_query(req.message)
        log.info("Query type=%s | message=%s", query_type, req.message[:80])

        if query_type == "stats":
            reply = sql_answer(req.message)
            # If SQL returned nothing useful, fall back to RAG
            if not reply or "no results" in reply.lower() or "no data" in reply.lower():
                log.info("SQL returned empty, falling back to RAG")
                reply = rag_answer(req.message, req.history, req.metadata_filter)
        else:
            # Upgraded RAG pipeline with hybrid search, reranking, etc.
            reply = rag_answer(req.message, req.history, req.metadata_filter)

        return ChatResponse(reply=reply)
    except HTTPException:
        raise  # Re-raise validation errors as-is
    except Exception as exc:
        log.error("Chat error: %s", exc, exc_info=True)
        err_str = str(exc).lower()
        if any(kw in err_str for kw in ["could not translate host", "connection refused", "could not connect", "name or service not known"]):
            detail = "Database unavailable — Neon may be paused. Visit console.neon.tech to unpause, then refresh."
        else:
            detail = str(exc)
        raise HTTPException(status_code=500, detail=detail)


# ── Health ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"service": "Halos F1 AI", "status": "running"}

@app.get("/api/v1/health")
def health():
    return {"status": "ok"}

# Legacy /api/ routes for backward compatibility during transition
@app.get("/api/health")
def health_legacy():
    return {"status": "ok"}

@app.post("/api/chat")
def chat_legacy(req: ChatRequest) -> ChatResponse:
    return chat(req)


# ── Main ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
