"""Canonicalise team and driver spellings so standings aggregate correctly.

FastF1 serves different spellings for the same entity across rounds
("Red Bull" / "Red Bull Racing", "Kimi Antonelli" / "Andrea Kimi Antonelli"),
which splits a driver's points across rows and breaks every SUM(points) query.
"""

import logging
import sys

import psycopg2

from config import ADMIN_CONN_STR

log = logging.getLogger("normalize")

TEAM_ALIASES = {
    "red bull": "Red Bull Racing",
    "red bull racing": "Red Bull Racing",
    "rb f1 team": "Racing Bulls",
    "racing bulls": "Racing Bulls",
    "rb": "Racing Bulls",
    "alpine f1 team": "Alpine",
    "alpine": "Alpine",
    "cadillac f1 team": "Cadillac",
    "cadillac": "Cadillac",
    "haas f1 team": "Haas",
    "haas": "Haas",
    "kick sauber": "Sauber",
    "sauber": "Sauber",
    "alfa romeo": "Alfa Romeo",
    "alphatauri": "AlphaTauri",
    "alpha tauri": "AlphaTauri",
}


def normalize_team(name: str) -> str:
    return TEAM_ALIASES.get((name or "").strip().lower(), name)


_TEAM_SQL = """
UPDATE {table} t
SET team_name = m.canonical
FROM races r, (VALUES {values}) AS m(alias, canonical)
WHERE r.race_id = t.race_id AND lower(t.team_name) = m.alias
"""

_NAME_SQL = """
WITH counts AS (
    SELECT r.season, t.driver_code, t.driver_full_name,
           count(*) AS n, max(r.round) AS last_round
    FROM {table} t JOIN races r ON r.race_id = t.race_id
    GROUP BY 1, 2, 3
), ranked AS (
    SELECT *, row_number() OVER (
        PARTITION BY season, driver_code ORDER BY n DESC, last_round DESC
    ) AS rn
    FROM counts
), canonical AS (
    SELECT season, driver_code, driver_full_name FROM ranked WHERE rn = 1
)
UPDATE {table} t
SET driver_full_name = c.driver_full_name
FROM races r, canonical c
WHERE r.race_id = t.race_id AND c.season = r.season AND c.driver_code = t.driver_code
"""


def normalize_season(season: int) -> None:
    with psycopg2.connect(ADMIN_CONN_STR) as conn, conn.cursor() as cur:
        for table in ("race_results", "sprint_results", "qualifying_results"):
            cur.execute(
                f"SELECT count(*) FROM {table} t JOIN races r ON r.race_id = t.race_id "
                "WHERE r.season = %s",
                (season,),
            )
            if not cur.fetchone()[0]:
                continue
            values = ", ".join(cur.mogrify("(%s,%s)", pair).decode() for pair in TEAM_ALIASES.items())
            cur.execute(_TEAM_SQL.format(table=table, values=values))
            cur.execute(_NAME_SQL.format(table=table))
    log.info("Normalised identities for season %d", season)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    seasons = [int(arg) for arg in sys.argv[1:]] or list(range(2021, 2027))
    for year in seasons:
        normalize_season(year)
