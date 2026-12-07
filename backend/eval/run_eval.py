"""
run_eval.py — evaluation harness for retrieval, answers, and Text-to-SQL.

    python eval/run_eval.py --verify      # check gold labels against the corpus
    python eval/run_eval.py               # full run, writes eval/report.md
    python eval/run_eval.py --skip-judge  # metrics only, no LLM judge calls

Retrieval is scored at URL level and the ablation compares four retrieval
configurations on the same questions, so the published numbers describe exactly
the code path the API uses.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llm_client
import rag_pipeline as rp
import sql_pipeline as sp
from config import FINAL_TOP_K, RERANK_TOP_K
from db import connection
from eval.metrics import answer_matches, mrr_at_k, ndcg_at_k, recall_at_k

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
GOLD_PATH = os.path.join(EVAL_DIR, "gold_set.jsonl")
REPORT_PATH = os.path.join(EVAL_DIR, "report.md")
RESULTS_PATH = os.path.join(EVAL_DIR, "results.json")


def load_gold() -> list[dict[str, Any]]:
    with open(GOLD_PATH, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def verify_gold(rows: list[dict[str, Any]]) -> tuple[int, list[str]]:
    """Confirm every gold URL is in the corpus and contains the required string."""
    problems: list[str] = []
    checked = 0
    with connection(dict_rows=True) as cur:
        for row in rows:
            if row["category"] != "trivia":
                continue
            url = row["gold_urls"][0]
            needle = row.get("must_contain", "")
            cur.execute(
                "SELECT COUNT(*) AS n FROM knowledge_chunks "
                "WHERE url = %s AND content ILIKE %s",
                (url, f"%{needle}%"),
            )
            hits = cur.fetchone()["n"]
            checked += 1
            if not hits:
                problems.append(f"{row['id']}: {url} has no chunk containing {needle!r}")
    return checked, problems


CONFIGS = ("bm25", "vector", "hybrid_rrf", "hybrid_rrf+rerank")


def rank_all_configs(question: str) -> dict[str, list[str]]:
    """Run every retrieval configuration once on the same candidates."""
    embedding = llm_client.embed_query(question)
    lexical = rp.bm25_search(question, None, RERANK_TOP_K)
    dense = rp.vector_search(embedding, None, RERANK_TOP_K)
    fused = rp.fuse(lexical, dense, limit=RERANK_TOP_K)
    reranked = rp.rerank_docs(question, list(fused), FINAL_TOP_K)
    return {
        "bm25": [doc.url for doc in lexical],
        "vector": [doc.url for doc in dense],
        "hybrid_rrf": [doc.url for doc in fused],
        "hybrid_rrf+rerank": [doc.url for doc in reranked],
    }


def score_retrieval(rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, float]], list[dict]]:
    totals: dict[str, dict[str, list[float]]] = {name: defaultdict(list) for name in CONFIGS}
    detail: list[dict[str, Any]] = []

    for row in rows:
        if row["category"] != "trivia":
            continue
        gold = row["gold_urls"]
        rankings = rank_all_configs(row["question"])
        for name, ranked in rankings.items():
            totals[name]["recall@1"].append(recall_at_k(ranked, gold, 1))
            totals[name]["recall@5"].append(recall_at_k(ranked, gold, 5))
            totals[name]["recall@10"].append(recall_at_k(ranked, gold, 10))
            totals[name]["mrr@10"].append(mrr_at_k(ranked, gold, 10))
            totals[name]["ndcg@10"].append(ndcg_at_k(ranked, gold, 10))
        detail.append({
            "id": row["id"],
            "question": row["question"],
            "gold": gold[0].rsplit("/", 1)[-1],
            "bm25": rankings["bm25"][:1],
            "vector": rankings["vector"][:1],
            "hybrid_rrf": rankings["hybrid_rrf"][:1],
            "hybrid_rrf+rerank": rankings["hybrid_rrf+rerank"][:1],
        })
        print(f"    {row['id']} scored", file=sys.stderr)

    summary = {
        name: {metric: sum(values) / len(values) for metric, values in metrics.items() if values}
        for name, metrics in totals.items()
    }
    return summary, detail


_JUDGE_SYSTEM = (
    "You grade assistant answers. You are given a question, a reference answer, "
    "and a candidate answer. Reply with exactly one number: 1 if the candidate is "
    "correct and consistent with the reference, 0.5 if partially correct, 0 if it "
    "is wrong, unsupported, or irrelevant. Output only the number."
)


def judge_answer(question: str, reference: str, candidate: str) -> float | None:
    try:
        result = llm_client.chat(
            [
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": f"Question: {question}\nReference: {reference}\nCandidate: {candidate}"},
            ],
            max_tokens=16,
            temperature=0.0,
        )
        return float(result.content.strip().split()[0])
    except Exception as exc:  # noqa: BLE001
        print(f"    judge failed: {exc}", file=sys.stderr)
        return None


def score_answers(rows: list[dict[str, Any]], skip_judge: bool) -> dict[str, Any]:
    scores: list[float] = []
    refusals_correct = 0
    refusals_total = 0
    cited = 0
    cited_total = 0
    detail: list[dict[str, Any]] = []

    for row in rows:
        result = rp.rag_answer(row["question"])
        entry = {"id": row["id"], "answer": result.answer[:400], "refused": result.refused}

        if row["category"] in ("off_topic", "unanswerable"):
            refusals_total += 1
            if result.refused:
                refusals_correct += 1
            entry["refusal_expected"] = True
        else:
            cited_total += 1
            if any(f"[{s['n']}]" in result.answer for s in result.sources):
                cited += 1
            if not skip_judge and "reference_answer" in row:
                value = judge_answer(row["question"], row["reference_answer"], result.answer)
                if value is not None:
                    scores.append(value)
                    entry["score"] = value

        detail.append(entry)
        print(f"    {row['id']} answered", file=sys.stderr)

    return {
        "answer_score": sum(scores) / len(scores) if scores else None,
        "judged": len(scores),
        "refusal_accuracy": refusals_correct / refusals_total if refusals_total else None,
        "citation_rate": cited / cited_total if cited_total else None,
        "detail": detail,
    }


def score_sql(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = 0
    total = 0
    attempts: list[int] = []
    detail: list[dict[str, Any]] = []

    for row in rows:
        if row["category"] != "stats":
            continue
        total += 1
        gold_rows = sp.execute(row["gold_sql"])
        result = sp.answer_question(row["question"])
        attempts.append(result.attempts)
        ok = False
        if result.sql:
            try:
                ok = answer_matches(sp.execute(result.sql), gold_rows)
            except Exception:  # noqa: BLE001
                ok = False
        correct += 1 if ok else 0
        detail.append({
            "id": row["id"],
            "question": row["question"],
            "correct": ok,
            "attempts": result.attempts,
            "sql": (result.sql or "")[:300],
        })
        print(f"    {row['id']} {'ok' if ok else 'MISS'}", file=sys.stderr)

    return {
        "execution_accuracy": correct / total if total else None,
        "cases": total,
        "mean_attempts": sum(attempts) / len(attempts) if attempts else None,
        "detail": detail,
    }


_METRIC_COLUMNS = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")


def write_report(retrieval: dict, answers: dict, sql: dict, elapsed: float) -> None:
    lines = [
        "# Halos AI evaluation report",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')} in {elapsed:.0f}s by "
        "`backend/eval/run_eval.py`. The retrieval path is the one the API serves.",
        "",
        "## Retrieval ablation (trivia questions, URL-level)",
        "",
        "| configuration | " + " | ".join(_METRIC_COLUMNS) + " |",
        "|" + "---|" * (len(_METRIC_COLUMNS) + 1),
    ]
    for name, metrics in retrieval.items():
        cells = " | ".join(f"{metrics.get(column, 0.0):.3f}" for column in _METRIC_COLUMNS)
        lines.append(f"| {name} | {cells} |")

    lines += ["", "## Answers", ""]
    if answers["answer_score"] is not None:
        lines.append(f"- LLM-judge answer score: **{answers['answer_score']:.3f}** ({answers['judged']} judged)")
    if answers["refusal_accuracy"] is not None:
        lines.append(f"- Refusal accuracy on off-topic/unanswerable: **{answers['refusal_accuracy']:.3f}**")
    if answers["citation_rate"] is not None:
        lines.append(f"- Answers containing a citation marker: **{answers['citation_rate']:.3f}**")

    lines += ["", "## Text-to-SQL", ""]
    if sql["execution_accuracy"] is not None:
        lines.append(f"- Execution accuracy: **{sql['execution_accuracy']:.3f}** over {sql['cases']} questions")
        lines.append(f"- Mean generation attempts per question: {sql['mean_attempts']:.2f}")

    with open(REPORT_PATH, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Halos AI evaluation suite")
    parser.add_argument("--verify", action="store_true", help="check gold labels against the corpus")
    parser.add_argument("--skip-judge", action="store_true", help="skip LLM judge calls")
    parser.add_argument("--only", choices=("retrieval", "answers", "sql"), default=None)
    args = parser.parse_args()

    rows = load_gold()
    if args.verify:
        checked, problems = verify_gold(rows)
        print(f"checked {checked} trivia labels; {len(problems)} problems")
        for problem in problems:
            print(f"  - {problem}")
        return

    evaluate(rows, args)


def evaluate(rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    started = time.time()
    retrieval: dict[str, Any] = {}
    retrieval_detail: list[dict[str, Any]] = []
    answers = {"answer_score": None, "judged": 0, "refusal_accuracy": None,
               "citation_rate": None, "detail": []}
    sql = {"execution_accuracy": None, "cases": 0, "mean_attempts": None, "detail": []}

    if args.only in (None, "retrieval"):
        print("retrieval ablation ...", file=sys.stderr)
        retrieval, retrieval_detail = score_retrieval(rows)
    if args.only in (None, "answers"):
        print("answer scoring ...", file=sys.stderr)
        answers = score_answers(rows, args.skip_judge)
    if args.only in (None, "sql"):
        print("text-to-sql scoring ...", file=sys.stderr)
        sql = score_sql(rows)

    elapsed = time.time() - started
    write_report(retrieval, answers, sql, elapsed)
    with open(RESULTS_PATH, "w", encoding="utf-8") as handle:
        json.dump({"retrieval": retrieval, "retrieval_detail": retrieval_detail,
                   "answers": answers, "sql": sql, "elapsed_s": elapsed}, handle, indent=2)
    print(f"wrote {REPORT_PATH} in {elapsed:.0f}s")


if __name__ == "__main__":
    main()
