# Halos AI

Halos AI answers Formula 1 questions in natural language. F1 questions split
into two kinds that need different machinery, so the app runs two pipelines
behind a router and returns one answer with the sources it used.

- **Trivia and explanation** — "What is the Drag Reduction System?", "Why is
  Monaco considered a special race?" These need prose. The question is embedded,
  matched against 2,489 chunks from 106 Wikipedia pages with BM25 and pgvector,
  reranked by a cross-encoder, then answered only from the retrieved passages
  with inline `[1]` citations back to the source page.
- **Statistics** — "Who won the 2026 Abu Dhabi Grand Prix?", "Which constructor
  scored the most points in 2024?" These need exact numbers. The question becomes
  a SQL query over 137 races, 2,784 race results and 612 sprint results
  (2021–2026), executed in a read-only transaction, and the result set is
  summarised in prose.

A result has to come from a row and an explanation has to come from a paragraph.
Sending either one down the wrong path produces a confident wrong answer, so the
router is the part that has to be right.

## How the router decides

Routing is a regex classifier, not a model call, so it costs no tokens and adds
no latency. `classify_query()` in `backend/app.py` applies the rules in order.

1. **Narrative cues win.** "tell me about", "explain", "why", "history of",
   "describe", "meaning" or "biography" route to retrieval, so "tell me about
   the 2024 season" is answered from prose despite the year and the word
   "season".
2. **Results words route to SQL next.** A rank ("p1"–"p12"), "standings",
   "championship", "points", "wins", "pole", "podium" or "constructors" routes
   to SQL even when the sentence starts with "who is", so "who is P2 in the
   drivers championship" queries the results tables.
3. **"Who is / who was" routes to retrieval** when no results word appears, so
   "who is Sergio Perez" stays a narrative question.
4. **Otherwise the question is scored.** A statistics keyword adds one, a
   four-digit year adds one, a known circuit name (Monaco, Monza, Silverstone,
   Spa, Suzuka, …) adds one. A score of one or more routes to SQL.
5. **Everything else defaults to retrieval**, which can answer or refuse openly.

Two edge cases are handled outside the router. A question naming a venue ("pole
at Monza") matches the `circuit` column, not `race_name` ("Italian Grand Prix"),
so the SQL prompt instructs the model to match both. When the SQL path returns
nothing usable, the answer is an explicit failure: retrieval over Wikipedia
tables is stale and has no row-level guarantee, and using it for numbers produced
confidently wrong standings.

Terse follow-ups are resolved against the conversation history before routing.
"where did Cadillac finish then" keeps the constructors championship from the
previous question, "who won the remaining races" keeps the excluded driver
("other than Max Verstappen"), and a complaint such as "i asked about the team"
reuses the previous question with that statistic. A rewrite that shares no word
with the original is rejected, so an entity cannot be replaced by a
hallucinated spelling. F1 shorthand is expanded before retrieval ("ot" →
overtaking, "drs" → drag reduction system, "vsc" → virtual safety car).

## Measured results

From `backend/eval/run_eval.py` over a 36-question gold set (20 trivia, 10
statistical, 6 off-topic/unanswerable), scored on the same code path the API
serves.

| retrieval config | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 only | 0.650 | 0.900 | 0.950 | 0.749 | 0.798 |
| pgvector only | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid (RRF) | 0.950 | 1.000 | 1.000 | 0.967 | 0.975 |
| hybrid + cross-encoder rerank | 0.950 | 1.000 | 1.000 | 0.963 | 0.972 |

| pipeline | metric | value |
|---|---|---|
| Answers | LLM-judge score vs reference | 0.950 (20 judged) |
| Answers | refusal accuracy, off-topic / unanswerable | 1.000 |
| Answers | answers containing a citation marker | 0.900 |
| Text-to-SQL | execution accuracy vs gold result set | 1.000 (10 questions) |
| Text-to-SQL | mean generation attempts per question | 1.00 |

**Honest reading.** Dense retrieval already saturates this set, so fusion and
reranking have nothing left to fix: reranking slightly lowers MRR (0.967 to
0.963) because it reorders an already-correct top list. The gold labels are
single pages and most questions name a distinctive entity; proving the reranker
would need harder multi-entity questions.

## Architecture

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryTextColor": "#e2e8f0", "textColor": "#e2e8f0", "lineColor": "#94a3b8", "edgeLabelBackground": "#111c2e"}}}%%
flowchart TB
    subgraph canvas["Halos AI"]
        direction TB
        subgraph offline["Offline ingestion"]
            W["106 Wikipedia pages"] --> CH["Chunk + embed<br/>2,489 chunks, 4096-d"]
            CH --> PG[("Neon<br/>pgvector + tsvector")]
        end

        Q["Question + history"] --> API["FastAPI<br/>sanitise, rate limit, trace"]
        API --> RT{"Router"}

        RT -->|trivia| TR["Rewrite, then embed"]
        TR --> HY["BM25 + pgvector<br/>RRF fusion"]
        HY --> RR["Cross-encoder rerank"]
        RR --> GEN["Grounded answer<br/>with citations"]

        RT -->|statistics| SQ["LLM writes SQL"]
        SQ --> SG["SELECT-only<br/>cost cap"]
        SG --> EX["READ ONLY execute"]
        EX --> GEN
        SG -.->|invalid SQL| SQ

        PG -.-> HY
        PG -.-> EX

        GEN --> OUT["Reply + sources"]
    end

    style canvas fill:#0d1117,stroke:#334155,stroke-width:1px,color:#f8fafc
    style offline fill:#111c2e,stroke:#334155,color:#cbd5e1
    linkStyle default stroke:#94a3b8,stroke-width:1.5px

    classDef source fill:#78350f,stroke:#f59e0b,color:#fef3c7
    classDef ingest fill:#1e3a8a,stroke:#60a5fa,color:#dbeafe
    classDef store fill:#14532d,stroke:#34d399,color:#dcfce7
    classDef api fill:#4c1d95,stroke:#a78bfa,color:#f3e8ff
    classDef retrieve fill:#164e63,stroke:#22d3ee,color:#cffafe
    classDef sql fill:#7c2d12,stroke:#fb923c,color:#ffedd5
    classDef answer fill:#831843,stroke:#f472b6,color:#fce7f3

    class W source
    class CH ingest
    class PG store
    class Q,API,RT api
    class TR,HY,RR retrieve
    class SQ,SG,EX sql
    class GEN,OUT answer
```

## Stack

- **Backend** — Python, FastAPI, Uvicorn
- **Models** — `nvidia/nemotron-3.5-bolt-e4b` (chat),
  `nvidia/nemotron-3.5-embed-8b` (4096-d embeddings),
  `nvidia/nemotron-3.5-rerank-1b` (cross-encoder) via NVIDIA NIM
- **Data** — PostgreSQL (Neon) with pgvector and `tsvector` full-text search
- **Ingestion** — Playwright for the knowledge base, FastF1 for results
- **Frontend** — React, TypeScript, Vite, Tailwind CSS

## Data coverage

- Knowledge base: 106 Wikipedia pages, 2,489 embedded chunks
- Statistics: seasons 2021–2026, 137 races, 2,784 race results,
  612 sprint results across 30 sprint events, 2,783 qualifying results
- Championship totals come from `championship_points`, a view that unions race
  and sprint points; summing `race_results` alone understates every season
  (for example 411 vs the correct 442 points in 2026).

## Reliability

Every upstream call has an explicit timeout, bounded exponential-backoff
retries, and a per-upstream circuit breaker. Embeddings and reranking degrade
instead of failing: without the embedding API retrieval falls back to BM25 only,
and without the reranker the fused hybrid order is kept. Reranking is the one
optional call, so it runs with a 3s timeout and no retries. Database access uses
a connection pool that probes connections idle longer than 45 seconds and
discards the ones Neon has reaped.

## Observability

Each request logs one JSON line: per-stage timings, token counts, estimated
cost, retrieved document IDs, SQL attempts, and refusals. `/metrics` exposes
counters and latency histograms in Prometheus format.

## Safety

- Prompt-injection detection and input sanitisation on message and history
- Generated SQL must be a single `SELECT`/`WITH`; destructive keywords and
  file/system functions are rejected
- `EXPLAIN` plan cost is capped before execution
- Execution runs in a `READ ONLY` transaction with a statement timeout
- Answers are grounded to retrieved passages and refuse when context is missing
- Off-topic questions are refused before generation when the closest chunk is
  semantically far and no chunk contains every query term; the threshold
  (`RETRIEVAL_MIN_SIMILARITY`, cosine 0.44) was calibrated on the gold set,
  where on-topic questions scored ≥ 0.478 and off-topic ≤ 0.411

## Limits

- No authentication or per-document access control: the corpus is entirely
  public Wikipedia text, so there is no entitlement to enforce
- Rate limiting is in-process, so it applies per worker, not per deployment
- pgvector's HNSW and IVFFlat indexes cap at 2000 dimensions, so the 4096-d
  vectors are searched with a sequential scan. At 2,489 chunks this is fast; it
  would need half-precision vectors or a sharded index to scale
- Retrieval evaluation saturates at 20 questions, as noted above

## Development

```bash
pip install -r requirements-dev.txt
python backend/db_schema.py          # migrate (safe, idempotent)
python backend/sql_ingestion.py --seasons 2026
python backend/rag_ingestion.py
python backend/reembed.py            # only after changing embedding model

pytest backend/tests                 # 86 tests, no network required
ruff check backend
python backend/smoke_test.py         # live end-to-end check
python backend/eval/run_eval.py      # writes eval/report.md
uvicorn app:app --app-dir backend --reload
```

The API serves `/api/v1`, so use `--app-dir backend` and open
`http://127.0.0.1:8000/api/v1/health`. The Vite dev server proxies `/api/v1` to
port 8000.

## Author

**Vinesh**
