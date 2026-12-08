"""Routing: standings must reach SQL even when phrased as "who is ..."."""

import pytest

from app import ChatRequest, HistoryItem, _contextual_message, classify_query


@pytest.mark.parametrize(
    "question",
    [
        "who is p1 in drivers championship",
        "who is p2 in drivers championship",
        "who is p3 in 2026 constructors championship",
        "where is max verstappen in the 2026 drivers championship",
        "how many wins does Verstappen have",
        "who won the 2024 abu dhabi grand prix",
        "who drove for haas in 2026",
        "which drivers raced for red bull in 2025",
    ],
)
def test_statistics_questions_route_to_sql(question: str):
    assert classify_query(question) == "stats"


@pytest.mark.parametrize(
    "question",
    [
        "who is Ayrton Senna",
        "who is Sergio Perez",
        "what is the drag reduction system",
        "why is Monaco special",
        "tell me about the 2024 season",
        "explain Ferrari's history",
        "why did Ferrari replace their team principal",
        "when did Rafael Camara replace Esteban Ocon",
    ],
)
def test_narrative_questions_route_to_retrieval(question: str):
    assert classify_query(question) == "trivia"


def test_then_follow_up_keeps_the_constructors_context():
    history = [
        HistoryItem(role="user", content="where did racing bulls finish in the constructors"),
        HistoryItem(role="assistant", content="Racing Bulls finished fifth with 116.0 points."),
        HistoryItem(role="user", content="where did cadillac finish then"),
    ]
    message = _contextual_message(ChatRequest(message=history[-1].content, history=history))
    assert "constructors" in message
    assert classify_query(message) == "stats"


def test_remaining_races_follow_up_names_the_excluded_driver(monkeypatch):
    import app

    monkeypatch.setattr(app, "rewrite_query", lambda *a, **k: "who won the remaining races in 2023")
    monkeypatch.setattr(app, "_referenced_driver", lambda history: "Max Verstappen")
    history = [
        HistoryItem(role="user", content="how many races did max win in 2023"),
        HistoryItem(role="assistant", content="Max won 19 races in 2023."),
    ]
    message = _contextual_message(
        ChatRequest(message="who won the remaining races then", history=history)
    )
    assert message.endswith("other than Max Verstappen")


def test_meta_follow_up_reuses_the_previous_question():
    history = [
        HistoryItem(role="user", content="where did racing bulls finish in the constructors"),
        HistoryItem(role="assistant", content="Racing Bulls finished fifth with 116.0 points."),
        HistoryItem(role="user", content="where did cadillac finish then"),
        HistoryItem(role="assistant", content="Valtteri Bottas retired."),
        HistoryItem(role="user", content="i asked about the team"),
    ]
    message = _contextual_message(ChatRequest(message=history[-1].content, history=history))
    assert "cadillac" in message.lower()
    assert "constructors" in message
    assert classify_query(message) == "stats"
