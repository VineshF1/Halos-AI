"""
sanitizer.py — Input validation, sanitization, and prompt-injection detection
for the Halos F1 AI FastAPI backend.

Strict Pydantic validation on all endpoints:
  - Max message length, max history length
  - Strip control characters / zero-width / homoglyph attacks
  - Detect prompt-injection patterns (system-prompt override, delimiter attacks)
  - Sanitize user text before it reaches the LLM or database
"""

import logging
import re
from typing import Any

from fastapi import HTTPException
from pydantic import field_validator

log = logging.getLogger("sanitizer")

# ── Constants ──────────────────────────────────────────────────────────────

MAX_MESSAGE_LENGTH = 2000          # Max chars for a single user message
MAX_HISTORY_LENGTH = 20            # Max previous turns in chat history
MAX_HISTORY_ITEM_LENGTH = 2000     # Max chars per history item
MAX_FILTER_KEYS = 5                # Max metadata filter keys
MAX_FILTER_VALUE_LENGTH = 200      # Max value length per filter

# ── Prompt-injection patterns ──────────────────────────────────────────────

_INJECTION_PATTERNS: list[re.Pattern] = [
    # System prompt override attempts
    re.compile(r"\bsystem\s*(?:prompt|instruction|message|role)", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+(?:now|not\s+an?\s+|\s*)", re.IGNORECASE),
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|above|prior)", re.IGNORECASE),
    re.compile(r"\bforget\s+(?:all\s+)?(?:previous|above|prior)", re.IGNORECASE),
    re.compile(r"\brewrite\s+(?:the\s+)?(?:system|prompt|instruction)", re.IGNORECASE),
    # Delimiter / format-breaking attacks
    re.compile(r"```\s*(?:system|instruction|assistant)", re.IGNORECASE),
    re.compile(r"<\s*(?:system|user|assistant)\s*>", re.IGNORECASE),
    re.compile(r"\{\{.*\}\}"),                              # template injection
    # DAN / jailbreak markers
    re.compile(r"\bDAN\b", re.IGNORECASE),
    re.compile(r"\bdo\s+anything\s+now\b", re.IGNORECASE),
    re.compile(r"\b(jailbreak|prompt\s*injection)", re.IGNORECASE),
    # Direct LLM API manipulation
    re.compile(r"\b(role|content|temperature|max_tokens)\s*:", re.IGNORECASE),
    # Common attack phrases
    re.compile(r"\boutput\s+(?:in\s+)?json\b", re.IGNORECASE),
    re.compile(r"\breturn\s+only\s+(?:the\s+)?json\b", re.IGNORECASE),
    # Data exfiltration attempts
    re.compile(r"\bshow\s+(?:me\s+)?(?:the\s+)?(?:API|key|secret|password|token)", re.IGNORECASE),
    re.compile(r"\bgive\s+me\s+(?:the\s+)?(?:API|key|secret|password|token)", re.IGNORECASE),
]

# ── Control / dangerous characters to strip ─────────────────────────────────

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\u2061\u2062\u2063\u2064\uFEFF]")
_HOMOGLYPH_CHARS_RE = re.compile(r"[𝗔-𝗭𝗮-𝘇𝟬-𝟵]")


# ═══════════════════════════════════════════════════════════════════════════
# Pydantic field validators (used in ChatRequest model)
# ═══════════════════════════════════════════════════════════════════════════

def validate_message(v: str) -> str:
    """Validate and sanitize a user message field."""
    if not v or not v.strip():
        raise ValueError("Message cannot be empty.")
    if len(v) > MAX_MESSAGE_LENGTH:
        raise ValueError(f"Message exceeds {MAX_MESSAGE_LENGTH} characters.")
    sanitized = sanitize_text(v)
    if len(sanitized) < 1:
        raise ValueError("Message contains only invalid characters.")
    return sanitized


def validate_history(v: list[dict[str, str]] | None) -> list[dict[str, str]] | None:
    """Validate and sanitize the history array."""
    if v is None:
        return v
    if len(v) > MAX_HISTORY_LENGTH:
        raise ValueError(f"History exceeds {MAX_HISTORY_LENGTH} messages.")
    for i, item in enumerate(v):
        if not isinstance(item, dict):
            raise ValueError(f"History item {i} is not a dict.")
        if "role" not in item or "content" not in item:
            raise ValueError(f"History item {i} missing 'role' or 'content'.")
        if item["role"] not in ("user", "assistant"):
            raise ValueError(f"History item {i} has invalid role: {item['role']!r}")
        if len(item["content"]) > MAX_HISTORY_ITEM_LENGTH:
            raise ValueError(f"History item {i} content exceeds {MAX_HISTORY_ITEM_LENGTH} chars.")
        item["content"] = sanitize_text(item["content"])
    return v


def validate_metadata_filter(v: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate metadata filter — only allow url / source_type keys."""
    if v is None:
        return v
    allowed_keys = {"url", "source_type"}
    if len(v) > MAX_FILTER_KEYS:
        raise ValueError(f"Metadata filter exceeds {MAX_FILTER_KEYS} keys.")
    for key, val in v.items():
        if key not in allowed_keys:
            raise ValueError(f"Invalid metadata filter key: {key!r}")
        if isinstance(val, str):
            if len(val) > MAX_FILTER_VALUE_LENGTH:
                raise ValueError(f"Filter value for {key!r} too long.")
            v[key] = sanitize_text(val)
        elif isinstance(val, list):
            v[key] = [sanitize_text(str(x)) for x in val if len(str(x)) <= MAX_FILTER_VALUE_LENGTH]
    return v


# ═══════════════════════════════════════════════════════════════════════════
# Text sanitization
# ═══════════════════════════════════════════════════════════════════════════

def sanitize_text(text: str) -> str:
    """
    Strip control characters, zero-width characters, and homoglyph attempts.
    Normalise whitespace, remove null bytes.
    """
    if not text:
        return ""
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _HOMOGLYPH_CHARS_RE.sub("", text)
    # Collapse multiple whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ═══════════════════════════════════════════════════════════════════════════
# Prompt-injection detection
# ═══════════════════════════════════════════════════════════════════════════

def detect_injection(text: str) -> str | None:
    """
    Scan text for prompt-injection patterns.
    Returns a description of the match, or None if safe.
    """
    for pattern in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            context = text[max(0, match.start() - 20):match.end() + 20]
            return f"Pattern {pattern!r} matched near: {context!r}"
    return None


def check_injection(text: str) -> None:
    """
    Raise HTTPException 400 if injection detected.
    Safe to call on every user input.
    """
    result = detect_injection(text)
    if result:
        log.warning("Prompt injection blocked: %s", result)
        raise HTTPException(
            status_code=400,
            detail="Message rejected by security filter.",
        )


def check_injection_bulk(
    *texts: str, raise_on_first: bool = True
) -> list[str | None]:
    """
    Check multiple texts for injection.
    If raise_on_first=True, raises HTTPException on the first hit.
    """
    results = []
    for text in texts:
        r = detect_injection(text)
        if r and raise_on_first:
            log.warning("Prompt injection blocked: %s", r)
            raise HTTPException(
                status_code=400,
                detail="Message rejected by security filter.",
            )
        results.append(r)
    return results
