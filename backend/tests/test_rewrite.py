"""Query rewriting must resolve pronouns without corrupting entity names."""

from types import SimpleNamespace

from app import ChatRequest, HistoryItem, _history_pairs
from rag_pipeline import rewrite_query


def _fake_chat(monkeypatch, content: str):
    monkeypatch.setattr(
        "rag_pipeline.llm_client.chat",
        lambda *args, **kwargs: SimpleNamespace(content=content),
    )


def test_rewrite_falls_back_when_entity_is_corrupted(monkeypatch):
    _fake_chat(monkeypatch, "Rafaele Caramaro F1 driver")
    history = [{"role": "user", "content": "who is rafael camara"}]
    assert rewrite_query("who is rafael camara", history) == "who is rafael camara"


def test_rewrite_keeps_resolved_pronoun(monkeypatch):
    _fake_chat(monkeypatch, "why is Kimi Antonelli called Kimi")
    history = [
        {"role": "user", "content": "Who is Kimi Antonelli?"},
        {"role": "assistant", "content": "He drives for Mercedes."},
    ]
    assert rewrite_query("why is he called kimi?", history) == "why is Kimi Antonelli called Kimi"


def test_history_pairs_drops_the_current_message():
    request = ChatRequest(
        message="who is rafael camara",
        history=[HistoryItem(role="user", content="who is rafael camara")],
    )
    assert _history_pairs(request) == []


def test_history_pairs_keeps_earlier_turns():
    request = ChatRequest(
        message="who is rafael camara",
        history=[
            HistoryItem(role="user", content="Who is Kimi Antonelli?"),
            HistoryItem(role="assistant", content="A Mercedes driver."),
            HistoryItem(role="user", content="who is rafael camara"),
        ],
    )
    assert _history_pairs(request) == [
        {"role": "user", "content": "Who is Kimi Antonelli?"},
        {"role": "assistant", "content": "A Mercedes driver."},
    ]
