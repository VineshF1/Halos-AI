"""
reembed.py — re-embed every knowledge chunk with the current embedding model.

Needed because nvidia/nv-embed-v1 reached end of life (HTTP 410) and vectors
from two different models are not comparable. Writes a JSONL backup of the
existing vectors before overwriting, because the old model can no longer
regenerate them.

Usage:
    python reembed.py --dry-run
    python reembed.py
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import llm_client
from config import EMBEDDING_DIM, EMBED_BATCH_SIZE, NVIDIA_EMBEDDING_MODEL
from db import connection

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("reembed")

BACKUP_DIR = os.environ.get("TEMP") or os.environ.get("TMPDIR") or "/tmp"


def _load_chunks() -> list[tuple[int, str]]:
    with connection() as cur:
        cur.execute("SELECT id, content FROM knowledge_chunks ORDER BY id")
        return cur.fetchall()


def _backup(rows: list[tuple[int, str]]) -> str:
    path = os.path.join(BACKUP_DIR, f"halos_embeddings_backup_{int(time.time())}.jsonl")
    with connection(dict_rows=True) as cur:
        cur.execute("SELECT id, embedding::text AS embedding FROM knowledge_chunks ORDER BY id")
        with open(path, "w", encoding="utf-8") as handle:
            for row in cur.fetchall():
                handle.write(json.dumps({"id": row["id"], "embedding": row["embedding"]}) + "\n")
    log.info("Backed up %d vectors to %s", len(rows), path)
    return path


def _write_batch(pairs: list[tuple[int, str]]) -> None:
    from psycopg2.extras import execute_values

    with connection() as cur:
        execute_values(
            cur,
            "UPDATE knowledge_chunks AS k SET embedding = v.embedding::vector "
            "FROM (VALUES %s) AS v(id, embedding) WHERE k.id = v.id",
            pairs,
            template="(%s, %s)",
        )


def run(dry_run: bool = False, limit: int | None = None) -> None:
    rows = _load_chunks()
    if limit:
        rows = rows[:limit]
    log.info("Re-embedding %d chunks with %s (%d dims)", len(rows), NVIDIA_EMBEDDING_MODEL, EMBEDDING_DIM)
    if dry_run:
        log.info("Dry run — no writes performed")
        return

    _backup(rows)

    started = time.time()
    written = 0
    for start in range(0, len(rows), EMBED_BATCH_SIZE):
        batch = rows[start:start + EMBED_BATCH_SIZE]
        vectors = llm_client.embed_passages([content for _, content in batch])
        if len(vectors) != len(batch):
            raise RuntimeError(f"Embedding count mismatch: {len(vectors)} != {len(batch)}")
        for vector in vectors:
            if len(vector) != EMBEDDING_DIM:
                raise RuntimeError(f"Unexpected embedding dimension {len(vector)} != {EMBEDDING_DIM}")
        pairs = [(chunk_id, "[" + ",".join(f"{x:.7f}" for x in vector) + "]")
                 for (chunk_id, _), vector in zip(batch, vectors)]
        _write_batch(pairs)
        written += len(pairs)
        elapsed = time.time() - started
        log.info("  %d/%d (%.1fs)", written, len(rows), elapsed)

    log.info("Done: %d chunks re-embedded in %.1fs", written, time.time() - started)


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-embed knowledge_chunks with the current model")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    try:
        run(dry_run=args.dry_run, limit=args.limit)
    except Exception as exc:  # noqa: BLE001
        log.error("Re-embed failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
