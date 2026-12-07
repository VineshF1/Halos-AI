"""
db_schema.py — create extensions, tables, and indexes.

Idempotent: every statement is CREATE ... IF NOT EXISTS, so running it against
a live database is safe. Pass --reset to drop and recreate (destroys all data).

    python db_schema.py            # migrate (safe)
    python db_schema.py --reset    # wipe and recreate
"""

from __future__ import annotations

import argparse
import logging

from config import ADMIN_CONN_STR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("db_schema")

CREATE_EXTENSIONS = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
"""

RESET_TABLES = """
DROP TABLE IF EXISTS answer_feedback    CASCADE;
DROP TABLE IF EXISTS sprint_results      CASCADE;
DROP TABLE IF EXISTS qualifying_results CASCADE;
DROP TABLE IF EXISTS race_results       CASCADE;
DROP TABLE IF EXISTS races              CASCADE;
DROP TABLE IF EXISTS knowledge_chunks   CASCADE;
"""

CREATE_TABLES = """
CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id            SERIAL PRIMARY KEY,
    url           TEXT NOT NULL,
    chunk_index   INT  NOT NULL,
    content       TEXT NOT NULL,
    -- 4096-d vectors from nvidia/nemotron-3.5-embed-8b. pgvector's HNSW and
    -- IVFFlat indexes top out at 2000 dimensions, so similarity search is a
    -- sequential scan by design at this corpus size.
    embedding     vector(4096),
    source_type   TEXT DEFAULT 'wikipedia',
    search_vector tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(content, ''))
    ) STORED,
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS races (
    race_id   SERIAL PRIMARY KEY,
    season    INT  NOT NULL,
    round     INT  NOT NULL,
    race_name TEXT NOT NULL,
    circuit   TEXT,
    date      DATE,
    UNIQUE (season, round)
);

CREATE TABLE IF NOT EXISTS race_results (
    result_id          SERIAL PRIMARY KEY,
    race_id            INT  NOT NULL REFERENCES races(race_id) ON DELETE CASCADE,
    driver_code        VARCHAR(3),
    driver_full_name   TEXT,
    team_name          TEXT,
    grid_position      INT,
    finishing_position INT,
    points             FLOAT,
    laps               INT,
    status             TEXT,
    race_time_seconds  FLOAT,
    UNIQUE (race_id, driver_code)
);

CREATE TABLE IF NOT EXISTS qualifying_results (
    qualifying_id    SERIAL PRIMARY KEY,
    race_id          INT  NOT NULL REFERENCES races(race_id) ON DELETE CASCADE,
    driver_code      VARCHAR(3),
    driver_full_name TEXT,
    team_name        TEXT,
    position         INT,
    q1_seconds       FLOAT,
    q2_seconds       FLOAT,
    q3_seconds       FLOAT,
    UNIQUE (race_id, driver_code)
);

CREATE TABLE IF NOT EXISTS sprint_results (
    sprint_id          SERIAL PRIMARY KEY,
    race_id            INT  NOT NULL REFERENCES races(race_id) ON DELETE CASCADE,
    driver_code        VARCHAR(3),
    driver_full_name   TEXT,
    team_name          TEXT,
    grid_position      INT,
    finishing_position INT,
    points             FLOAT,
    laps               INT,
    status             TEXT,
    race_time_seconds  FLOAT,
    UNIQUE (race_id, driver_code)
);

CREATE TABLE IF NOT EXISTS answer_feedback (
    id         SERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    rating     TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    question   TEXT,
    answer     TEXT,
    route      TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
"""

CREATE_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_knowledge_search_vector ON knowledge_chunks USING GIN(search_vector);
CREATE INDEX IF NOT EXISTS idx_knowledge_url           ON knowledge_chunks(url);
CREATE INDEX IF NOT EXISTS idx_knowledge_source_type   ON knowledge_chunks(source_type);
CREATE INDEX IF NOT EXISTS idx_race_results_race_id    ON race_results(race_id);
CREATE INDEX IF NOT EXISTS idx_sprint_results_race_id  ON sprint_results(race_id);
CREATE INDEX IF NOT EXISTS idx_qualifying_race_id      ON qualifying_results(race_id);
CREATE INDEX IF NOT EXISTS idx_races_season            ON races(season);
CREATE INDEX IF NOT EXISTS idx_feedback_request        ON answer_feedback(request_id);
CREATE INDEX IF NOT EXISTS idx_feedback_created        ON answer_feedback(created_at DESC);
"""

# Championship points are race points plus sprint points. Sprint sessions are
# separate events, so race_results alone understates every season total. The
# view keeps standings queries a single grouped SUM.
CREATE_VIEWS = """
CREATE OR REPLACE VIEW championship_points AS
SELECT r.season, rr.driver_code, rr.driver_full_name, rr.team_name, rr.points
  FROM races r JOIN race_results rr ON r.race_id = rr.race_id
UNION ALL
SELECT r.season, sr.driver_code, sr.driver_full_name, sr.team_name, sr.points
  FROM races r JOIN sprint_results sr ON r.race_id = sr.race_id;
"""


def run(reset: bool = False) -> None:
    import psycopg2

    conn = psycopg2.connect(ADMIN_CONN_STR)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            log.info("Creating extensions")
            cur.execute(CREATE_EXTENSIONS)
            if reset:
                log.warning("Dropping all tables")
                cur.execute(RESET_TABLES)
            log.info("Creating tables")
            cur.execute(CREATE_TABLES)
            log.info("Creating indexes")
            cur.execute(CREATE_INDEXES)
            log.info("Creating views")
            cur.execute(CREATE_VIEWS)
        log.info("Schema ready")
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create Halos AI database schema")
    parser.add_argument("--reset", action="store_true", help="drop all tables first (destructive)")
    run(reset=parser.parse_args().reset)
