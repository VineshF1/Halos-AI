"""Tests for Text-to-SQL validation. These are the guards that keep a generated
query from touching anything but a read-only SELECT."""

import pytest

from sql_pipeline import (
    _clean_sql,
    _distinct_rows,
    _single_standing_sentence,
    validate_sql,
)


@pytest.mark.parametrize("sql", [
    "SELECT 1",
    "select count(*) from races",
    "WITH x AS (SELECT 1) SELECT * FROM x",
    "SELECT rr.driver_full_name FROM races r JOIN race_results rr ON r.race_id = rr.race_id",
])
def test_accepts_select_and_with(sql):
    assert validate_sql(sql) is None


@pytest.mark.parametrize("sql", [
    "DROP TABLE races",
    "DELETE FROM races",
    "UPDATE races SET season = 1",
    "INSERT INTO races VALUES (1,2,'x','y','2020-01-01')",
    "CREATE TABLE t (id int)",
    "SELECT 1; DROP TABLE races",
    "SELECT pg_sleep(10)",
    "SELECT * FROM dblink('x', 'y') AS t(a int)",
    "SELECT set_config('a', 'b', false)",
])
def test_rejects_unsafe(sql):
    assert validate_sql(sql) is not None


def test_rejects_empty_and_not_f1():
    assert validate_sql("") is not None
    assert validate_sql("-- NOT_F1") == "NOT_F1"


def test_clean_sql_strips_fences():
    assert _clean_sql("```sql\nSELECT 1\n```") == "SELECT 1"
    assert _clean_sql("  `SELECT 1`  ") == "SELECT 1"


def test_trailing_semicolon_is_allowed():
    assert validate_sql("SELECT 1;") is None


def test_standings_prompt_uses_championship_points_view():
    from sql_pipeline import _SQL_SYSTEM

    assert "championship_points" in _SQL_SYSTEM
    assert "Never sum race_results" in _SQL_SYSTEM
    assert "championship_rank" in _SQL_SYSTEM


def test_standings_query_without_season_is_flagged():
    from sql_pipeline import _missing_season_filter

    assert _missing_season_filter(
        "SELECT team_name, SUM(points) FROM championship_points GROUP BY team_name"
    )
    assert not _missing_season_filter(
        "SELECT team_name, SUM(points) FROM championship_points "
        "WHERE season = 2026 GROUP BY team_name"
    )
    assert not _missing_season_filter("SELECT count(*) FROM race_results")


def test_format_answer_retries_when_rows_present_but_answer_denies(monkeypatch):
    from types import SimpleNamespace

    from sql_pipeline import format_answer

    responses = iter(
        [
            "no matching data was found.",
            "Max Verstappen is second with 321.0 points.",
        ]
    )
    calls = []

    def fake_chat(messages, max_tokens=400):
        calls.append(messages)
        return SimpleNamespace(content=next(responses))

    monkeypatch.setattr("sql_pipeline.llm_client.chat", fake_chat)
    answer = format_answer("who is p2", "SELECT 1", [{"driver_full_name": "Max Verstappen"}])

    assert "no matching" not in answer.lower()
    assert len(calls) == 2


def test_single_standing_row_is_formatted_in_code():
    rows = [{"team_name": "Cadillac", "total": 0.0, "championship_rank": 11}]
    assert _single_standing_sentence(rows) == (
        "Cadillac finished in 11th position with 0 points."
    )


def test_single_standing_needs_a_rank_column():
    assert _single_standing_sentence([{"team_name": "Haas", "total": 32.0}]) is None


def test_distinct_rows_collapses_repeated_entities():
    rows = [
        {"driver_full_name": "Esteban Ocon"},
        {"driver_full_name": "Esteban Ocon"},
        {"driver_full_name": "Rafael Camara"},
    ]
    assert _distinct_rows(rows) == [
        {"driver_full_name": "Esteban Ocon"},
        {"driver_full_name": "Rafael Camara"},
    ]
