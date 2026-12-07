# Halos AI evaluation report

Generated 2026-12-07 11:39 in 415s by `backend/eval/run_eval.py`. The retrieval path is the one the API serves.

## Retrieval ablation (trivia questions, URL-level)

| configuration | recall@1 | recall@5 | recall@10 | mrr@10 | ndcg@10 |
|---|---|---|---|---|---|
| bm25 | 0.700 | 0.950 | 0.950 | 0.796 | 0.835 |
| vector | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_rrf | 0.950 | 1.000 | 1.000 | 0.963 | 0.972 |
| hybrid_rrf+rerank | 0.950 | 1.000 | 1.000 | 0.963 | 0.972 |

## Answers

- LLM-judge answer score: **0.950** (20 judged)
- Refusal accuracy on off-topic/unanswerable: **1.000**
- Answers containing a citation marker: **0.867**

## Text-to-SQL

- Execution accuracy: **1.000** over 10 questions
- Mean generation attempts per question: 1.00
