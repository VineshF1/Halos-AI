"""Tests for the hardened client: budget retry and circuit breaking (no network)."""

import types

import pytest

import llm_client
from llm_client import CircuitOpen, TruncatedCompletion, UpstreamError


def resp(content, finish="stop"):
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=content), finish_reason=finish)],
        usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="fake",
    )


class FakeClient:
    def __init__(self, responses):
        self.calls = []
        self._responses = list(responses)
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_empty_length_retries_with_bigger_budget(monkeypatch):
    fake = FakeClient([resp(None, "length"), resp("answer")])
    monkeypatch.setattr(llm_client, "_client", fake)
    out = llm_client.chat([{"role": "user", "content": "x"}], max_tokens=100)
    assert out.content == "answer"
    assert len(fake.calls) == 2
    assert fake.calls[1]["max_tokens"] > 100


def test_no_content_raises_truncated(monkeypatch):
    fake = FakeClient([resp("", "length"), resp("", "length")])
    monkeypatch.setattr(llm_client, "_client", fake)
    with pytest.raises(TruncatedCompletion):
        llm_client.chat([{"role": "user", "content": "x"}], max_tokens=50)


def test_breaker_opens_after_repeated_failures(monkeypatch):
    monkeypatch.setattr(llm_client, "_chat_breaker",
                        llm_client._CircuitBreaker("chat", threshold=2, cooldown=60))
    monkeypatch.setattr(llm_client, "_client", FakeClient([ValueError("boom")] * 4))
    with pytest.raises(UpstreamError):
        llm_client.chat([{"role": "user", "content": "x"}])
    with pytest.raises(UpstreamError):
        llm_client.chat([{"role": "user", "content": "x"}])
    with pytest.raises(CircuitOpen):
        llm_client.chat([{"role": "user", "content": "x"}])
