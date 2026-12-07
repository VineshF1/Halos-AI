"""Routing: standings must reach SQL even when phrased as "who is ..."."""

import pytest

from app import classify_query


@pytest.mark.parametrize(
    "question",
    [
        "who is p1 in drivers championship",
        "who is p2 in drivers championship",
        "who is p3 in 2026 constructors championship",
        "where is max verstappen in the 2026 drivers championship",
        "how many wins does Verstappen have",
        "who won the 2024 abu dhabi grand prix",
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
    ],
)
def test_narrative_questions_route_to_retrieval(question: str):
    assert classify_query(question) == "trivia"
