"""
sql_pipeline.py — Text-to-SQL with validation, a plan-cost guard, and
bounded self-correction.

Flow:
    generate -> validate -> EXPLAIN cost guard -> execute (READ ONLY)
                     ^                                   |
                     +---- feedback on error, max 2 attempts ----+

Safety layers (independent of each other, so one failing does not expose the DB):
    * statement must start with SELECT or WITH, single statement only
    * destructive keywords and file/system functions are rejected
    * EXPLAIN plan cost is capped before execution
    * execution runs in a READ ONLY transaction with statement_timeout
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import psycopg2

import llm_client
from config import (
    LLM_MAX_TOKENS_SQL,
    SQL_MAX_ATTEMPTS,
    SQL_MAX_PLAN_COST,
    SQL_MAX_ROWS_IN_PROMPT,
    SQL_QUERY_TIMEOUT_SECONDS,
)
from db import connection
from llm_client import UpstreamError
from observability import current_trace, stage

log = logging.getLogger("sql_pipeline")

OFF_TOPIC_ANSWER = "I'm an F1 assistant and can only answer Formula 1 statistics questions."

SCHEMA_PROMPT = """Tables:
  races: race_id, season, round, race_name, circuit, date
  race_results: result_id, race_id, driver_code, driver_full_name, team_name,
                grid_position, finishing_position, points, laps, status, race_time_seconds
  sprint_results: sprint_id, race_id, driver_code, driver_full_name, team_name,
                  grid_position, finishing_position, points, laps, status, race_time_seconds
  qualifying_results: qualifying_id, race_id, driver_code, driver_full_name, team_name,
                      position, q1_seconds, q2_seconds, q3_seconds
  championship_points (view): season, driver_code, driver_full_name, team_name, points
      race points plus sprint points, one row per driver per scoring event

Join pattern: races r JOIN race_results rr ON r.race_id = rr.race_id
Notes: finishing_position = 1 means the winner; NULL means DNF. driver_code is a
3-letter code (VER, HAM, LEC). Use season (not year) for the year column.
race_name holds the Grand Prix name ('Italian Grand Prix', 'Monaco Grand Prix');
circuit holds the venue ('Monza', 'Monaco', 'Silverstone', 'Spa-Francorchamps',
'Suzuka', 'Baku', 'Sakhir', 'Marina Bay', 'Lusail', 'Yas Island'). A question naming a venue
must match both columns:
  WHERE (r.circuit ILIKE '%monza%' OR r.race_name ILIKE '%monza%')
Championship standings MUST use championship_points, never race_results: race_results
holds race points only and omits sprint points, so summing it understates every
season total. race_results is still correct for one race or for wins/podiums.
"""

_SQL_SYSTEM = (
    "You generate PostgreSQL SELECT queries for a Formula 1 database.\n"
    "Output ONLY the SQL. No explanation, no markdown fences.\n"
    "Use ILIKE for fuzzy matching on race_name, driver_full_name and team_name.\n"
    "A question naming a circuit may match circuit or race_name — match both.\n"
    "Users often join compound venue names into one word ('abudhabi', 'lasvegas',\n"
    "'mexicocity', 'saopaulo'). ILIKE will not match those, so when matching a\n"
    "venue also allow a trigram match with the pg_trgm extension:\n"
    "  (r.circuit ILIKE '%abu dhabi%' OR r.race_name ILIKE '%abu dhabi%'\n"
    "   OR word_similarity('abu dhabi', r.race_name) > 0.4\n"
    "   OR word_similarity('abu dhabi', r.circuit) > 0.4)\n"
    "Use spaced words in the trigram argument, not the joined-up spelling.\n"
    "Alias aggregates (COUNT(*) AS total) so the answer is readable.\n"
    "A roster question ('who drove for <team>', 'which drivers raced for <team>')\n"
    "must return SELECT DISTINCT driver_full_name: race_results has one row per\n"
    "driver per race, so without DISTINCT the same driver repeats.\n"
    "A driver can change teams mid-season and appear under two teams in one\n"
    "season. Group standings by driver (driver_code, driver_full_name) only, or\n"
    "that driver's points split across two rows.\n"
    "'Other than X' or 'the remaining races' excludes X: add\n"
    "driver_full_name NOT ILIKE '%X%' to the winner filter.\n"
    "Never AND two different driver_full_name filters in one query: that asks\n"
    "for one driver who is also the other and returns zero rows. Filter by\n"
    "team and season instead, or use OR when either driver will do.\n"
    "Standings MUST query the championship_points view, which unions race and\n"
    "sprint points. Never sum race_results for a championship total.\n"
    "A 'where did <team> finish' question is a standings question: rank every\n"
    "team by total points for that season and return the named team's rank.\n"
    "New entries (Cadillac, Audi, Racing Bulls) are F1 teams; never answer\n"
    "NOT_F1 for a named team. If the season is omitted use the latest.\n"
    "A position question (P1/P2/P3, 'leader') must compute a rank column with\n"
    "RANK() OVER (ORDER BY SUM(points) DESC) and filter on it, so the result row\n"
    "carries the position itself.\n"
    "When no season is given, use the latest: season = (SELECT max(season) FROM races)\n"
    "Every standings query needs a season filter. Without one it sums every\n"
    "season together and the total is meaningless.\n"
    "If the question is not about Formula 1 at all, output exactly: -- NOT_F1\n\n"
    f"{SCHEMA_PROMPT}\n\n"
    "Examples:\n"
    "-- Who won the 2025 Monaco GP?\n"
    "SELECT rr.driver_full_name, rr.team_name FROM races r "
    "JOIN race_results rr ON r.race_id = rr.race_id "
    "WHERE r.season = 2025 AND (r.circuit ILIKE '%monaco%' OR r.race_name ILIKE '%monaco%') "
    "AND rr.finishing_position = 1;\n"
    "-- Who took pole at Monza in 2022?\n"
    "SELECT q.driver_full_name, q.q3_seconds FROM races r "
    "JOIN qualifying_results q ON r.race_id = q.race_id "
    "WHERE r.season = 2022 AND (r.circuit ILIKE '%monza%' OR r.race_name ILIKE '%monza%') "
    "AND q.position = 1;\n"
    "-- Who is P2 in the drivers championship?\n"
    "SELECT driver_full_name, total, championship_rank FROM ("
    "SELECT driver_code, driver_full_name, SUM(points) AS total, "
    "RANK() OVER (ORDER BY SUM(points) DESC) AS championship_rank "
    "FROM championship_points "
    "WHERE season = (SELECT max(season) FROM races) "
    "GROUP BY driver_code, driver_full_name"
    ") ranked WHERE championship_rank = 2;\n"
    "-- Who is P3 in the 2026 constructors championship?\n"
    "SELECT team_name, total, championship_rank FROM ("
    "SELECT team_name, SUM(points) AS total, "
    "RANK() OVER (ORDER BY SUM(points) DESC) AS championship_rank "
    "FROM championship_points WHERE season = 2026 GROUP BY team_name"
    ") ranked WHERE championship_rank = 3;\n"
    "-- Where is Verstappen in the 2026 drivers championship?\n"
    "SELECT driver_full_name, total, championship_rank FROM ("
    "SELECT driver_code, driver_full_name, SUM(points) AS total, "
    "RANK() OVER (ORDER BY SUM(points) DESC) AS championship_rank "
    "FROM championship_points WHERE season = 2026 "
    "GROUP BY driver_code, driver_full_name"
    ") ranked WHERE driver_full_name ILIKE '%verstappen%';\n"
    "The outer SELECT may only use the subquery's column names, never table aliases.\n"
    "-- Where did Haas finish in the constructors championship?\n"
    "SELECT team_name, total, championship_rank FROM ("
    "SELECT team_name, SUM(points) AS total, "
    "RANK() OVER (ORDER BY SUM(points) DESC) AS championship_rank "
    "FROM championship_points "
    "WHERE season = (SELECT max(season) FROM races) GROUP BY team_name"
    ") ranked WHERE team_name ILIKE '%haas%';\n"
    "-- 2026 constructor standings\n"
    "SELECT team_name, SUM(points) AS total FROM championship_points "
    "WHERE season = 2026 GROUP BY team_name ORDER BY total DESC;"
)

_FORBIDDEN = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE"
    r"|EXECUTE|CALL|MERGE|COPY|VACUUM|ANALYZE|REINDEX|COMMENT|SECURITY|OWNER"
    r"|pg_sleep|pg_read_file|pg_read_binary_file|pg_ls_dir|lo_import|lo_export"
    r"|dblink|set_config|pg_terminate_backend|pg_cancel_backend)\b",
    re.IGNORECASE,
)
_STATEMENT_START = re.compile(r"^\s*(SELECT|WITH)\s", re.IGNORECASE)


@dataclass
class SQLAnswer:
    answer: str
    sql: str | None = None
    rows: int = 0
    attempts: int = 0
    off_topic: bool = False
    error: str | None = None


# ═══════════════════════════════════════════════════════════════════════════
# Generation
# ═══════════════════════════════════════════════════════════════════════════

def _clean_sql(raw: str) -> str:
    text = (raw or "").strip()
    fenced = re.search(r"```(?:sql)?\s*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    return text.strip().strip("`").strip()


def generate_sql(question: str, feedback: str | None = None) -> str:
    user = f"Question: {question}"
    if feedback:
        user += (
            f"\n\nYour previous attempt failed with this error:\n{feedback}\n"
            "Write a corrected query."
        )
    messages = [
        {"role": "system", "content": _SQL_SYSTEM},
        {"role": "user", "content": user},
    ]
    result = llm_client.chat(messages, max_tokens=LLM_MAX_TOKENS_SQL, temperature=0.0)
    trace = current_trace()
    if trace is not None:
        trace.llm_calls += 1
    return _clean_sql(result.content)


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════

def validate_sql(sql: str) -> str | None:
    """Return an error string, or None when the statement is safe to plan."""
    stripped = (sql or "").strip().rstrip(";").strip()
    if not stripped:
        return "empty SQL"
    if "NOT_F1" in stripped:
        return "NOT_F1"
    if not _STATEMENT_START.match(stripped):
        return "only SELECT or WITH queries are permitted"
    if ";" in stripped:
        return "multiple statements are not permitted"
    match = _FORBIDDEN.search(stripped)
    if match:
        return f"forbidden keyword or function: {match.group(0)}"
    return None


def plan_cost(sql: str) -> float:
    """Run EXPLAIN (no execution) and return the highest total plan cost."""
    with connection(readonly=True, dict_rows=True) as cur:
        cur.execute(f"SET LOCAL statement_timeout = '{SQL_QUERY_TIMEOUT_SECONDS * 1000}'")
        cur.execute(f"EXPLAIN (FORMAT JSON) {sql}")
        row = cur.fetchone()
    try:
        document = list(row.values())[0] if isinstance(row, dict) else None
        plans = document if isinstance(document, list) else [document]
        costs = [float(p["Plan"]["Total Cost"]) for p in plans if p and "Plan" in p]
        return max(costs) if costs else 0.0
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"could not parse EXPLAIN output: {exc}") from exc


def execute(sql: str) -> list[dict[str, Any]]:
    with connection(readonly=True, dict_rows=True) as cur:
        cur.execute(f"SET LOCAL statement_timeout = '{SQL_QUERY_TIMEOUT_SECONDS * 1000}'")
        cur.execute(sql)
        if cur.description is None:
            return []
        return [dict(row) for row in cur.fetchall()]


# ═══════════════════════════════════════════════════════════════════════════
# Answer formatting
# ═══════════════════════════════════════════════════════════════════════════

def _distinct_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse identical rows so a repeated driver does not hide the rest."""
    seen: set[tuple] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        key = tuple(sorted(row.items()))
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def _ordinal(value: int) -> str:
    if 10 <= value % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")
    return f"{value}{suffix}"


def _single_standing_sentence(rows: list[dict[str, Any]]) -> str | None:
    """Format a one-row standings result in code; the model misreads rank 11."""
    if len(rows) != 1:
        return None
    row = rows[0]
    name = next(
        (v for k, v in row.items() if k.lower() in ("team_name", "driver_full_name")), None
    )
    rank = next((v for k, v in row.items() if "rank" in k.lower()), None)
    points = next((v for k, v in row.items() if k.lower() in ("total", "points")), None)
    if not isinstance(name, str):
        return None
    if not isinstance(rank, (int, float)) or isinstance(rank, bool):
        return None
    if not isinstance(points, (int, float)) or isinstance(points, bool):
        return None
    return f"{name} finished in {_ordinal(int(rank))} position with {points:g} points."


def _looks_complete(text: str) -> bool:
    """A short answer with no terminal punctuation is usually a truncated thought."""
    stripped = text.strip()
    if not stripped:
        return False
    return stripped[-1] in ".!?)]" or len(stripped.split()) >= 12


def format_answer(question: str, sql: str, rows: list[dict[str, Any]]) -> str:
    unique = _distinct_rows(rows)
    standing = _single_standing_sentence(unique)
    if standing:
        return standing
    shown = unique[:SQL_MAX_ROWS_IN_PROMPT]
    note = ""
    if len(unique) > len(shown):
        note = f"\n(Only the first {len(shown)} of {len(unique)} rows are shown.)"
    messages = [
        {
            "role": "system",
            "content": (
                "You are an F1 statistician. Answer only from the query results. "
                "The SQL already applied any ranking, limit or offset, so the returned "
                "rows are the answer to the question as asked. "
                "For standings, give the position (first, second, third) and the points. "
                "Name the entity in the result: use driver_full_name or team_name when "
                "the column is present. A rank number alone is not an answer. "
                "When the results contain several distinct entities (for example "
                "every driver who raced for a team), name all of them, not just the "
                "first. "
                "Do not mention a team unless the results include a team column. "
                "Reply with one complete sentence ending in a period, including the "
                "key numbers. Name the driver, team, race and season when the results "
                "contain them, and never state a season that is not in the results. "
                "If the result set is empty, say no matching data was found. "
                "If any row is present, never say no matching data was found: a row "
                "means the data exists, even when it does not repeat the question wording."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\nSQL: {sql}\n"
                f"Results ({len(shown)} row(s)): "
                f"{json.dumps(shown, default=str)}{note}"
            ),
        },
    ]
    result = llm_client.chat(messages, max_tokens=400)
    denied = bool(shown) and "no matching data" in result.content.lower()
    if denied or not _looks_complete(result.content):
        log.info(
            "Answer looked wrong (%r); asking for a full sentence",
            result.content[:60],
        )
        correction = (
            "The result set is not empty. Answer from the rows above, in one "
            "complete sentence ending in a period."
            if denied
            else "That answer is incomplete. Reply again with one complete "
                 "sentence ending in a period."
        )
        result = llm_client.chat(
            [
                *messages,
                {"role": "assistant", "content": result.content},
                {"role": "user", "content": correction},
            ],
            max_tokens=400,
        )
    trace = current_trace()
    if trace is not None:
        trace.llm_calls += 1
    return result.content


# ═══════════════════════════════════════════════════════════════════════════
# Orchestration
# ═══════════════════════════════════════════════════════════════════════════

def _missing_season_filter(sql: str) -> bool:
    """A standings query with no season filter sums every season together."""
    lowered = sql.lower()
    return "championship_points" in lowered and "season" not in lowered


def answer_question(question: str) -> SQLAnswer:
    feedback: str | None = None
    last_sql: str | None = None
    last_error = "no attempts made"

    for attempt in range(1, SQL_MAX_ATTEMPTS + 1):
        with stage("sql_generate"):
            try:
                sql = generate_sql(question, feedback)
            except UpstreamError as exc:
                log.warning("SQL generation failed: %s", exc)
                return SQLAnswer(
                    answer="I can't reach the language model right now. Please try again shortly.",
                    error=str(exc),
                    attempts=attempt,
                )

        trace = current_trace()
        if trace is not None:
            trace.sql_attempts = attempt

        if not sql or "NOT_F1" in sql:
            return SQLAnswer(answer=OFF_TOPIC_ANSWER, attempts=attempt, off_topic=True)

        problem = validate_sql(sql)
        if problem:
            last_sql, last_error = sql, problem
            feedback = f"Validation error: {problem}. Return a single SELECT statement."
            log.info("SQL attempt %d rejected: %s", attempt, problem)
            continue

        last_sql = sql
        if _missing_season_filter(sql):
            last_sql, last_error = sql, "standings query has no season filter"
            feedback = (
                "This query reads championship_points but filters no season, so it "
                "sums every season together. Add WHERE season = (SELECT max(season) "
                "FROM races) when the question names no season, or the stated season."
            )
            log.info("SQL attempt %d has no season filter", attempt)
            continue

        try:
            with stage("sql_plan"):
                cost = plan_cost(sql)
            if cost > SQL_MAX_PLAN_COST:
                last_error = f"query plan cost {cost:.0f} exceeds the limit of {SQL_MAX_PLAN_COST:.0f}"
                feedback = (
                    f"The query is too expensive (estimated plan cost {cost:.0f}). "
                    "Add filters or aggregates to reduce the work."
                )
                log.info("SQL attempt %d too expensive: %.0f", attempt, cost)
                continue

            with stage("sql_execute"):
                rows = execute(sql)
        except (psycopg2.Error, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            feedback = f"The query failed when run: {last_error}"
            log.info("SQL attempt %d failed: %s", attempt, last_error)
            continue

        if not rows and attempt < SQL_MAX_ATTEMPTS:
            last_error = "the query returned 0 rows"
            feedback = (
                "The query ran but returned no rows. Name and venue spellings vary: "
                "users may join compound words ('abudhabi', 'lasvegas'), and ILIKE "
                "will not match those. Widen the matching, for example "
                "(r.race_name ILIKE '%abu dhabi%' OR word_similarity('abu dhabi', "
                "r.race_name) > 0.4), while keeping the season filter."
            )
            log.info("SQL attempt %d returned no rows; asking for a wider match", attempt)
            continue

        try:
            with stage("sql_format"):
                answer = format_answer(question, sql, rows)
        except UpstreamError as exc:
            log.warning("SQL answer formatting failed: %s", exc)
            return SQLAnswer(
                answer="I ran the query but couldn't summarise the result. Please try again.",
                sql=sql,
                rows=len(rows),
                attempts=attempt,
                error=str(exc),
            )

        return SQLAnswer(answer=answer, sql=sql, rows=len(rows), attempts=attempt)

    return SQLAnswer(
        answer=(
            "I couldn't build a working query for that. "
            "Try rephrasing it with a specific driver, race, or season."
        ),
        sql=last_sql,
        attempts=SQL_MAX_ATTEMPTS,
        error=last_error,
    )
