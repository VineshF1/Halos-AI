"""Tests for the evaluation metrics (no DB, no network)."""

from eval.metrics import answer_matches, mrr_at_k, ndcg_at_k, recall_at_k


def test_recall_at_k_basic():
    ranked = ["a", "b", "c"]
    assert recall_at_k(ranked, ["a"], 1) == 1.0
    assert recall_at_k(ranked, ["c"], 1) == 0.0
    assert recall_at_k(ranked, ["a", "c"], 2) == 0.5


def test_recall_dedupes_repeated_urls():
    assert recall_at_k(["a", "a", "b"], ["b"], 2) == 1.0


def test_mrr_and_ndcg():
    assert mrr_at_k(["x", "a"], ["a"], 5) == 0.5
    assert mrr_at_k(["a"], ["a"], 5) == 1.0
    assert ndcg_at_k(["a"], ["a"], 5) == 1.0
    assert ndcg_at_k(["x", "a"], ["a"], 5) < 1.0


def test_empty_gold_is_zero():
    assert recall_at_k(["a"], [], 5) == 0.0
    assert ndcg_at_k(["a"], [], 5) == 0.0


def test_answer_matches_allows_extra_columns():
    gold = [{"driver_full_name": "Lando Norris"}]
    candidate = [{"driver_full_name": "Lando Norris", "team_name": "McLaren"}]
    assert answer_matches(candidate, gold)


def test_answer_matches_rejects_dumped_table():
    gold = [{"driver_full_name": "Lando Norris"}]
    candidate = [{"driver_full_name": f"Driver {i}"} for i in range(20)]
    assert not answer_matches(candidate, gold)


def test_answer_matches_rejects_wrong_value():
    gold = [{"count": 19}]
    assert not answer_matches([{"count": 18}], gold)
