"""metrics.py — pure scoring functions (no network, no DB)."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def recall_at_k(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    if not gold:
        return 0.0
    targets = set(gold)
    return len(set(_dedupe(ranked)[:k]) & targets) / len(targets)


def mrr_at_k(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    targets = set(gold)
    for position, value in enumerate(_dedupe(ranked)[:k], start=1):
        if value in targets:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    targets = set(gold)
    if not targets:
        return 0.0
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, value in enumerate(_dedupe(ranked)[:k], start=1)
        if value in targets
    )
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(targets), k) + 1))
    return dcg / ideal if ideal else 0.0


def _normalise(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, str):
        return value.strip().lower()
    return value


def result_rows(rows: Sequence[dict[str, Any]]) -> list[tuple]:
    """Order-insensitive, type-tolerant representation of a result set."""
    return sorted(tuple(_normalise(v) for v in row.values()) for row in rows)


def result_sets_match(left: Sequence[dict[str, Any]], right: Sequence[dict[str, Any]]) -> bool:
    """Execution accuracy: does the candidate query return the gold result set?"""
    return result_rows(left) == result_rows(right)


def answer_matches(candidate: Sequence[dict[str, Any]], gold: Sequence[dict[str, Any]]) -> bool:
    """Execution accuracy: each gold row's values must appear inside a candidate row.

    Extra columns are allowed ('who won' may return driver and team), but the
    row-count guard rejects a query that dumps the whole table.
    """
    if not gold:
        return False
    if len(candidate) > max(2 * len(gold), len(gold) + 2):
        return False
    rows = [[_normalise(v) for v in row.values()] for row in candidate]
    for gold_row in gold:
        wanted = [_normalise(v) for v in gold_row.values()]
        if not any(all(value in row for value in wanted) for row in rows):
            return False
    return True
