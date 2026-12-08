# Halos AI evaluation report

Generated 2026-12-08 09:04 in 252s by `backend/eval/run_eval.py`. The retrieval path is the one the API serves.

## Retrieval ablation (trivia questions, URL-level)

| configuration | recall@1 | recall@5 | recall@10 | mrr@10 | ndcg@10 |
|---|---|---|---|---|---|
| bm25 | 0.650 | 0.900 | 0.950 | 0.749 | 0.798 |
| vector | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_rrf | 0.950 | 1.000 | 1.000 | 0.967 | 0.975 |
| hybrid_rrf+rerank | 0.950 | 1.000 | 1.000 | 0.963 | 0.972 |

## Answers

- LLM-judge answer score: **0.950** (20 judged)
- Refusal accuracy on off-topic/unanswerable: **1.000**
- Answers containing a citation marker: **0.900**

## Text-to-SQL

- Execution accuracy: **1.000** over 10 questions
- Mean generation attempts per question: 1.00
