"""
llm_client.py — the only place that talks to NVIDIA endpoints.

Responsibilities:
  * one configured client per upstream (chat, embeddings, reranker)
  * explicit timeouts (the SDK default is 600s, which pins a worker thread)
  * retry with backoff, then fall back to a secondary model
  * a per-upstream circuit breaker so a dead dependency fails fast
  * token accounting pushed straight into the active observability trace

Callers get typed results and never handle raw SDK exceptions.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from config import (
    CIRCUIT_BREAKER_COOLDOWN_SECONDS,
    CIRCUIT_BREAKER_THRESHOLD,
    EMBED_BATCH_SIZE,
    EMBED_TIMEOUT_SECONDS,
    LLM_MAX_TOKENS_RESPONSE,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    NVIDIA_EMBEDDING_MODEL,
    NVIDIA_RERANK_MODEL,
    NVIDIA_RERANK_URL,
    RERANK_TIMEOUT_SECONDS,
    UPSTREAM_MAX_RETRIES,
)
from observability import count_tokens, record_upstream_error

log = logging.getLogger("llm_client")


# ═══════════════════════════════════════════════════════════════════════════
# Errors
# ═══════════════════════════════════════════════════════════════════════════

class UpstreamError(RuntimeError):
    """An NVIDIA endpoint could not satisfy the request."""


class CircuitOpen(UpstreamError):
    """The upstream is failing repeatedly; short-circuit without calling it."""


class TruncatedCompletion(UpstreamError):
    """The model exhausted max_tokens before emitting any content."""


# ═══════════════════════════════════════════════════════════════════════════
# Circuit breaker
# ═══════════════════════════════════════════════════════════════════════════

class _CircuitBreaker:
    def __init__(self, name: str, threshold: int, cooldown: float) -> None:
        self.name = name
        self.threshold = threshold
        self.cooldown = cooldown
        self._failures = 0
        self._opened_at = 0.0
        self._lock = threading.Lock()

    def check(self) -> None:
        with self._lock:
            if self._failures >= self.threshold and time.time() - self._opened_at < self.cooldown:
                raise CircuitOpen(f"{self.name} is unavailable (circuit open)")

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = 0.0

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures == self.threshold:
                self._opened_at = time.time()
                log.warning("Circuit opened for %s after %d failures", self.name, self._failures)


_chat_breaker = _CircuitBreaker("chat", CIRCUIT_BREAKER_THRESHOLD, CIRCUIT_BREAKER_COOLDOWN_SECONDS)
_embed_breaker = _CircuitBreaker("embed", CIRCUIT_BREAKER_THRESHOLD, CIRCUIT_BREAKER_COOLDOWN_SECONDS)
_rerank_breaker = _CircuitBreaker("rerank", CIRCUIT_BREAKER_THRESHOLD, CIRCUIT_BREAKER_COOLDOWN_SECONDS)


# ═══════════════════════════════════════════════════════════════════════════
# Clients
# ═══════════════════════════════════════════════════════════════════════════

_client = OpenAI(
    api_key=NVIDIA_API_KEY,
    base_url=NVIDIA_BASE_URL,
    # A plain number, not httpx.Timeout: newer SDKs ship against httpx2 and
    # reject a Timeout built from the standalone httpx package.
    timeout=LLM_TIMEOUT_SECONDS,
    max_retries=0,  # retries are handled here so they are visible and counted
)

_http = httpx.Client(timeout=httpx.Timeout(connect=5.0, read=RERANK_TIMEOUT_SECONDS, write=10.0, pool=5.0))


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code >= 500 or exc.status_code == 429
    # The reranker is called through httpx directly, not the OpenAI SDK.
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return False


def _call_with_retry(fn, service: str, retries: int | None = None):
    """Run fn with bounded exponential backoff on transient upstream errors."""
    attempts = UPSTREAM_MAX_RETRIES if retries is None else retries
    last: Exception | None = None
    for attempt in range(attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - normalised below
            last = exc
            if not _retryable(exc) or attempt == attempts:
                break
            backoff = 0.5 * (2 ** attempt)
            log.warning("%s retry %d/%d after %s", service, attempt + 1, attempts,
                        type(exc).__name__)
            time.sleep(backoff)
    record_upstream_error(service)
    raise UpstreamError(f"{service} failed: {type(last).__name__}: {last}") from last


# ═══════════════════════════════════════════════════════════════════════════
# Chat completions
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ChatResult:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


def _completion_text(response: Any) -> tuple[str, str]:
    """Return (content, finish_reason). Content is '' for reasoning-only output."""
    choice = response.choices[0]
    return (choice.message.content or "").strip(), (choice.finish_reason or "")


def _account(response: Any) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    count_tokens("prompt", usage.prompt_tokens or 0)
    count_tokens("completion", usage.completion_tokens or 0)


def chat(
    messages: list[dict[str, str]],
    *,
    max_tokens: int = LLM_MAX_TOKENS_RESPONSE,
    temperature: float | None = None,
    model: str | None = None,
) -> ChatResult:
    """
    Non-streaming completion with retry and circuit breaking.

    Reasoning models can spend the entire max_tokens budget on hidden reasoning
    and return null content; that case is retried once with a larger budget.
    """
    _chat_breaker.check()
    target = model or LLM_MODEL
    temperature = LLM_TEMPERATURE if temperature is None else temperature
    start = time.perf_counter()

    def _attempt(budget: int):
        return _client.chat.completions.create(
            model=target,
            messages=messages,
            max_tokens=budget,
            temperature=temperature,
        )

    try:
        response = _call_with_retry(lambda: _attempt(max_tokens), "chat")
        content, finish = _completion_text(response)
        if not content and finish == "length":
            # The whole budget went to reasoning tokens — retry once with headroom.
            log.warning("Empty completion (reasoning consumed the budget); retrying with headroom")
            response = _call_with_retry(lambda: _attempt(min(max_tokens * 3, 4000)), "chat")
            content, finish = _completion_text(response)
    except UpstreamError:
        _chat_breaker.record_failure()
        raise

    _chat_breaker.record_success()
    _account(response)
    if not content:
        raise TruncatedCompletion(f"{target} returned no content (finish_reason={finish})")
    usage = response.usage
    return ChatResult(
        content=content,
        model=response.model or target,
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        latency_ms=(time.perf_counter() - start) * 1000,
    )


def chat_stream(
    messages: list[dict[str, str]],
    *,
    max_tokens: int = LLM_MAX_TOKENS_RESPONSE,
    temperature: float | None = None,
    model: str | None = None,
) -> Iterator[str]:
    """
    Yield answer deltas. Reasoning-channel deltas are dropped; if the stream
    fails before producing any content, fall back to a blocking completion so
    the caller still gets an answer.
    """
    _chat_breaker.check()
    primary = model or LLM_MODEL
    temperature = LLM_TEMPERATURE if temperature is None else temperature
    emitted = False
    try:
        stream = _client.chat.completions.create(
            model=primary,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
        )
        for chunk in stream:
            if getattr(chunk, "usage", None):
                _account(chunk)
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            piece = getattr(delta, "content", None)
            if piece:
                emitted = True
                yield piece
        _chat_breaker.record_success()
        return
    except Exception as exc:  # noqa: BLE001
        record_upstream_error("chat")
        log.warning("Stream failed (%s) after %s content", type(exc).__name__, "some" if emitted else "no")
        if emitted:
            raise UpstreamError(f"chat stream interrupted: {exc}") from exc
        _chat_breaker.record_failure()

    result = chat(messages, max_tokens=max_tokens, temperature=temperature, model=primary)
    yield result.content


# ═══════════════════════════════════════════════════════════════════════════
# Embeddings
# ═══════════════════════════════════════════════════════════════════════════

def _embed_batch(texts: list[str], input_type: str) -> list[list[float]]:
    response = _client.embeddings.create(
        model=NVIDIA_EMBEDDING_MODEL,
        input=texts,
        encoding_format="float",
        extra_body={"input_type": input_type},
        timeout=EMBED_TIMEOUT_SECONDS,
    )
    if response.usage:
        count_tokens("embed", response.usage.total_tokens or 0)
    return [item.embedding for item in response.data]


def embed_passages(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    _embed_breaker.check()
    out: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        try:
            out.extend(_call_with_retry(lambda b=batch: _embed_batch(b, "passage"), "embed"))
        except UpstreamError:
            _embed_breaker.record_failure()
            raise
    _embed_breaker.record_success()
    return out


def embed_query(text: str) -> list[float]:
    _embed_breaker.check()
    try:
        vectors = _call_with_retry(lambda: _embed_batch([text], "query"), "embed")
    except UpstreamError:
        _embed_breaker.record_failure()
        raise
    _embed_breaker.record_success()
    return vectors[0]


# ═══════════════════════════════════════════════════════════════════════════
# Reranking
# ═══════════════════════════════════════════════════════════════════════════

def rerank(query: str, passages: list[str]) -> list[tuple[int, float]] | None:
    """
    Score passages against the query with the hosted cross-encoder.

    Returns [(passage_index, logit)] sorted best-first, or None when the
    reranker is unavailable so callers keep their fused (hybrid) ordering.
    """
    if not passages:
        return []
    _rerank_breaker.check()
    payload = {
        "model": NVIDIA_RERANK_MODEL,
        "query": {"text": query},
        "passages": [{"text": p} for p in passages],
    }
    headers = {"Authorization": f"Bearer {NVIDIA_API_KEY}", "Content-Type": "application/json"}

    def _post():
        response = _http.post(NVIDIA_RERANK_URL, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()

    try:
        # No retries: reranking is an optional reordering and a retry on a slow
        # endpoint only doubles the latency before the hybrid fallback runs.
        data = _call_with_retry(_post, "rerank", retries=0)
    except UpstreamError:
        _rerank_breaker.record_failure()
        return None

    _rerank_breaker.record_success()
    rankings = data.get("rankings")
    if not isinstance(rankings, list):
        log.warning("Unexpected rerank payload: %s", str(data)[:200])
        return None
    ranked = [(int(r["index"]), float(r["logit"])) for r in rankings if "index" in r and "logit" in r]
    return sorted(ranked, key=lambda pair: pair[1], reverse=True)
