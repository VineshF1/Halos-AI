"""
observability.py — request tracing, structured logs, and Prometheus metrics.

Every request carries a Trace in a contextvar. Any layer (retrieval, reranking,
SQL) can append stage timings, token counts, and retrieved-document IDs without
plumbing parameters through the call graph. One JSON line is emitted per
request, and /metrics exposes counters and latency histograms in Prometheus
text format.
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from config import (
    EMBED_PRICE_PER_1M,
    LLM_PRICE_INPUT_PER_1M,
    LLM_PRICE_OUTPUT_PER_1M,
)

log = logging.getLogger("halos.obs")

LATENCY_BUCKETS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0)
COUNT_BUCKETS = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0)


# ═══════════════════════════════════════════════════════════════════════════
# Metrics registry
# ═══════════════════════════════════════════════════════════════════════════

class _Histogram:
    def __init__(self, buckets: tuple[float, ...]) -> None:
        self.buckets = buckets
        self.counts = [0] * len(buckets)
        self.total = 0.0
        self.count = 0

    def observe(self, value: float) -> None:
        self.total += value
        self.count += 1
        for i, edge in enumerate(self.buckets):
            if value <= edge:
                self.counts[i] += 1


class Metrics:
    """Thread-safe in-process metrics registry (per worker, like the rate limiter)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self.histograms: dict[tuple[str, tuple[tuple[str, str], ...]], _Histogram] = {}
        self._help: dict[str, str] = {}
        self._types: dict[str, str] = {}

    @staticmethod
    def _key(name: str, labels: dict[str, str] | None):
        return name, tuple(sorted((labels or {}).items()))

    def _declare(self, name: str, kind: str, help_text: str) -> None:
        self._help.setdefault(name, help_text)
        self._types[name] = kind

    def inc(self, name: str, labels: dict[str, str] | None = None, value: float = 1.0,
            help_text: str = "") -> None:
        with self._lock:
            self._declare(name, "counter", help_text or name)
            key = self._key(name, labels)
            self.counters[key] = self.counters.get(key, 0.0) + value

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None,
                help_text: str = "", buckets: tuple[float, ...] = LATENCY_BUCKETS) -> None:
        with self._lock:
            self._declare(name, "histogram", help_text or name)
            key = self._key(name, labels)
            hist = self.histograms.get(key)
            if hist is None:
                hist = _Histogram(buckets)
                self.histograms[key] = hist
            hist.observe(value)

    def render(self) -> str:
        with self._lock:
            lines: list[str] = []
            emitted: set[str] = set()
            for (name, labels), value in sorted(self.counters.items()):
                if name not in emitted:
                    lines.append(f"# HELP {name} {self._help.get(name, name)}")
                    lines.append(f"# TYPE {name} counter")
                    emitted.add(name)
                lines.append(f"{name}{self._fmt(labels)} {value:g}")
            emitted.clear()
            for (name, labels), hist in sorted(self.histograms.items()):
                if name not in emitted:
                    lines.append(f"# HELP {name} {self._help.get(name, name)}")
                    lines.append(f"# TYPE {name} histogram")
                    emitted.add(name)
                for edge, count in zip(hist.buckets, hist.counts):
                    lines.append(f"{name}_bucket{self._fmt((*labels, ('le', str(edge))))} {count}")
                lines.append(f"{name}_bucket{self._fmt((*labels, ('le', '+Inf')))} {hist.count}")
                lines.append(f"{name}_sum{self._fmt(labels)} {hist.total:g}")
                lines.append(f"{name}_count{self._fmt(labels)} {hist.count}")
            return "\n".join(lines) + "\n"

    @staticmethod
    def _fmt(labels: tuple[tuple[str, str], ...]) -> str:
        if not labels:
            return ""
        inner = ",".join(f'{k}="{v}"' for k, v in labels)
        return "{" + inner + "}"


METRICS = Metrics()


# ═══════════════════════════════════════════════════════════════════════════
# Request trace
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Trace:
    route: str
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started: float = field(default_factory=time.perf_counter)
    stages_ms: dict[str, float] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    embed_tokens: int = 0
    llm_calls: int = 0
    route_decision: str | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    sql_attempts: int = 0
    refused: bool = False
    errors: list[str] = field(default_factory=list)
    total_ms: float = 0.0
    status: int = 200

    def add_stage(self, name: str, ms: float) -> None:
        self.stages_ms[name] = round(self.stages_ms.get(name, 0.0) + ms, 2)

    def add_tokens(self, kind: str, count: int) -> None:
        if kind == "prompt":
            self.prompt_tokens += count
        elif kind == "completion":
            self.completion_tokens += count
        elif kind == "embed":
            self.embed_tokens += count

    @property
    def cost_usd(self) -> float:
        return (
            self.prompt_tokens / 1_000_000 * LLM_PRICE_INPUT_PER_1M
            + self.completion_tokens / 1_000_000 * LLM_PRICE_OUTPUT_PER_1M
            + self.embed_tokens / 1_000_000 * EMBED_PRICE_PER_1M
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "event": "request",
            "request_id": self.request_id,
            "route": self.route,
            "status": self.status,
            "route_decision": self.route_decision,
            "total_ms": round(self.total_ms, 2),
            "stages_ms": self.stages_ms,
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "embed_tokens": self.embed_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "sources": [s.get("id") for s in self.sources],
            "sql_attempts": self.sql_attempts,
            "refused": self.refused,
            "errors": self.errors,
        }


_current: contextvars.ContextVar[Trace | None] = contextvars.ContextVar("halos_trace", default=None)


def start_trace(route: str) -> Trace:
    trace = Trace(route=route)
    _current.set(trace)
    return trace


def current_trace() -> Trace | None:
    return _current.get()


def count_tokens(kind: str, count: int) -> None:
    trace = _current.get()
    if trace is not None and count:
        trace.add_tokens(kind, count)


def record_upstream_error(service: str) -> None:
    METRICS.inc(
        "halos_upstream_errors_total",
        {"service": service},
        help_text="Upstream call failures after retries",
    )
    trace = _current.get()
    if trace is not None:
        trace.errors.append(f"{service}:upstream")


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Time a pipeline stage into the current trace and metrics."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        trace = _current.get()
        if trace is not None:
            trace.add_stage(name, elapsed_ms)
        METRICS.observe(
            "halos_stage_duration_seconds",
            elapsed_ms / 1000,
            {"stage": name},
            help_text="Pipeline stage duration",
        )


# ═══════════════════════════════════════════════════════════════════════════
# ASGI middleware
# ═══════════════════════════════════════════════════════════════════════════

class ObservabilityMiddleware:
    """Assign a request ID, time the request, and emit one structured log line."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "unknown")
        trace = start_trace(path)
        status = 500

        async def _send(message: dict) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", trace.request_id.encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, _send)
        finally:
            trace.total_ms = (time.perf_counter() - trace.started) * 1000
            trace.status = status
            METRICS.inc("halos_requests_total", {"route": path, "status": str(status)},
                        help_text="HTTP requests by route and status")
            METRICS.observe("halos_request_duration_seconds", trace.total_ms / 1000,
                            help_text="End-to-end request duration")
            log.info(json.dumps(trace.as_dict(), default=str))
            _current.set(None)
