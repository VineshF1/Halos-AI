"""
rate_limiter.py — Lightweight in-memory sliding-window rate limiter for FastAPI.

No external dependencies. Uses a dict of deque-timestamps per client IP.
Resets on service restart (acceptable for Render free tier).

Config:
  RATE_LIMIT_REQUESTS — max requests per window (default: 30)
  RATE_LIMIT_WINDOW  — window size in seconds      (default: 60)
"""

import logging
import os
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

log = logging.getLogger("rate_limiter")

# ── Config from env ────────────────────────────────────────────────────────

_RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "30"))
_RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", "60"))
_RATE_LIMIT_BYPASS = os.getenv("RATE_LIMIT_BYPASS", "").split(",")
_RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true"


# ── Sliding-window tracker ──────────────────────────────────────────────────

class SlidingWindowTracker:
    """
    Per-IP sliding window using a dict of deques.
    Each deque holds timestamps of recent requests.
    Entries older than the window are evicted on access.
    """

    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}

    def _clean(self, ip: str) -> deque[float]:
        """Evict expired timestamps for an IP, return the bucket."""
        now = time.time()
        cutoff = now - self.window_seconds
        bucket = self._buckets.get(ip)
        if bucket is None:
            bucket = deque()
            self._buckets[ip] = bucket
        # Evict expired entries from the front
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        return bucket

    def is_allowed(self, ip: str) -> bool:
        """Check and record a request. Returns True if under the limit."""
        bucket = self._clean(ip)
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(time.time())
        return True

    def remaining(self, ip: str) -> int:
        """How many requests the IP can still make in this window."""
        bucket = self._clean(ip)
        return max(0, self.max_requests - len(bucket))

    def reset_time(self, ip: str) -> float:
        """When the current window resets (Unix timestamp)."""
        bucket = self._buckets.get(ip)
        if not bucket:
            return 0.0
        return bucket[0] + self.window_seconds if bucket else 0.0


# ── Singleton tracker (shared across workers — resets on restart) ──────────

_tracker = SlidingWindowTracker(
    max_requests=_RATE_LIMIT_REQUESTS,
    window_seconds=_RATE_LIMIT_WINDOW,
)


# ── FastAPI middleware ─────────────────────────────────────────────────────

class RateLimitMiddleware:
    """
    ASGI middleware that enforces per-IP rate limits.

    Usage:
        app.add_middleware(RateLimitMiddleware)
    """

    def __init__(
        self,
        app: FastAPI,
        max_requests: int = _RATE_LIMIT_REQUESTS,
        window_seconds: int = _RATE_LIMIT_WINDOW,
        bypass_ips: list[str] | None = None,
    ):
        self.app = app
        self.tracker = SlidingWindowTracker(max_requests, window_seconds)
        self.bypass_ips = set(bypass_ips or _RATE_LIMIT_BYPASS)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        """ASGI callable — called by Uvicorn for every request."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        if not _RATE_LIMIT_ENABLED:
            await self.app(scope, receive, send)
            return

        # Extract client IP from ASGI scope
        ip = self._get_client_ip(scope)
        if not ip or ip in self.bypass_ips:
            await self.app(scope, receive, send)
            return

        if not self.tracker.is_allowed(ip):
            remaining = self.tracker.remaining(ip)
            reset_at = self.tracker.reset_time(ip)
            headers = {
                b"X-RateLimit-Limit": str(self.tracker.max_requests).encode(),
                b"X-RateLimit-Remaining": str(remaining).encode(),
                b"X-RateLimit-Reset": str(int(reset_at)).encode(),
                b"Retry-After": str(max(1, int(reset_at - time.time()))).encode(),
            }
            log.warning("Rate limit hit from IP=%s", ip)
            response = JSONResponse(
                status_code=429,
                content={"detail": "Too many requests. Please slow down."},
                headers=dict(headers),
            )
            await response(scope, receive, send)
            return

        # Wrap send to inject rate-limit headers
        original_send = send

        async def _send_with_headers(message: Any) -> None:
            if message["type"] == "http.response.start":
                headers = message.get("headers", [])
                headers.append(
                    (b"X-RateLimit-Limit", str(self.tracker.max_requests).encode())
                )
                headers.append(
                    (b"X-RateLimit-Remaining", str(self.tracker.remaining(ip)).encode())
                )
                message["headers"] = headers
            await original_send(message)

        await self.app(scope, receive, _send_with_headers)

    @staticmethod
    def _get_client_ip(scope: dict) -> str | None:
        """Extract client IP from ASGI scope."""
        # Check X-Forwarded-For (Vercel proxy sets this)
        headers = dict(scope.get("headers", []))
        forwarded = headers.get(b"x-forwarded-for")
        if forwarded:
            ip = forwarded.decode().split(",")[0].strip()
            return ip
        # Fall back to direct peer
        client = scope.get("client")
        if client:
            return client[0]
        return None
