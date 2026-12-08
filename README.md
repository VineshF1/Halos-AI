# Halos AI

Halos AI answers Formula 1 questions in natural language. F1 questions split
into two kinds that need different machinery, so the app runs two pipelines
behind a router and returns one answer with the sources it used.

- **Trivia and explanation** â€” "What is the Drag Reduction System?", "Why is
  Monaco considered a special race?" These need prose. The question is embedded,
  matched against 2,489 chunks from 106 Wikipedia pages with BM25 and pgvector,
  reranked by a cross-encoder, then answered only from the retrieved passages
  with inline `[1]` citations back to the source page.
- **Statistics** â€” "Who won the 2026 Abu Dhabi Grand Prix?", "Which constructor
  scored the most points in 2024?" These need exact numbers. The question becomes
  a SQL query over 137 races, 2,784 race results and 612 sprint results
  (2021â€“2026), executed in a read-only transaction, and the result set is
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
2. **Results words route to SQL next.** A rank ("p1"â€“"p12"), "standings",
   "championship", "points", "wins", "pole", "podium" or "constructors" routes
   to SQL even when the sentence starts with "who is", so "who is P2 in the
   drivers championship" queries the results tables.
3. **"Who is / who was" routes to retrieval** when no results word appears, so
   "who is Sergio Perez" stays a narrative question.
4. **Otherwise the question is scored.** A statistics keyword adds one, a
   four-digit year adds one, a known circuit name (Monaco, Monza, Silverstone,
   Spa, Suzuka, â€¦) adds one. A score of one or more routes to SQL.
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
hallucinated spelling. F1 shorthand is expanded before retrieval ("ot" â†’
overtaking, "drs" â†’ drag reduction system, "vsc" â†’ virtual safety car).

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
flowchart TB
    subgraph INGESTION["Ingestion"]
        A["106 Wikipedia pages"] --> B["Playwright scraper"]
        B --> C["Token-aware chunker"]
        C --> D["nemotron-3.5-embed-8b<br/>4096-d"]
        D --> E["Neon + pgvector"]
    end

    subgraph QUERY["Query"]
        F["Question"] --> G["FastAPI<br/>sanitize Â· rate limit Â· trace"]
        G --> H{"Router"}
        H -->|trivia| R["Query rewrite"]
        R --> I["Embed"]
        I --> J["BM25 + pgvector<br/>RRF fusion"]
        J --> K["Cross-encoder rerank"]
        K --> L["LLM<br/>grounded + cited"]
        H -->|stats| S1["LLM â†’ SQL"]
        S1 --> S2["Validate<br/>SELECT-only"]
        S2 --> S3["EXPLAIN cost guard"]
        S3 --> S4["Execute READ ONLY"]
        S4 --> L
        S3 -.->|error / too costly| S1
        L --> Z["Answer + sources"]
    end

    style INGESTION fill:#eff6ff,stroke:#3b82f6,stroke-width:2px,color:#1e3a8a
    style QUERY fill:#fefce8,stroke:#eab308,stroke-width:2px,color:#713f12

    classDef source fill:#fde68a,stroke:#d97706,color:#78350f
    classDef ingest fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef store fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef api fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef retrieve fill:#cffafe,stroke:#0891b2,color:#164e63
    classDef sql fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef answer fill:#fce7f3,stroke:#db2777,color:#831843

    class A source
    class B,C,D ingest
    class E store
    class F,G,H api
    class R,I,J,K retrieve
    class S1,S2,S3,S4 sql
    class L,Z answer
```

## Stack

- **Backend** â€” Python, FastAPI, Uvicorn
- **Models** â€” `nvidia/nemotron-3.5-bolt-e4b` (chat),
  `nvidia/nemotron-3.5-embed-8b` (4096-d embeddings),
  `nvidia/nemotron-3.5-rerank-1b` (cross-encoder) via NVIDIA NIM
- **Data** â€” PostgreSQL (Neon) with pgvector and `tsvector` full-text search
- **Ingestion** â€” Playwright for the knowledge base, FastF1 for results
- **Frontend** â€” React, TypeScript, Vite, Tailwind CSS

## Data coverage

- Knowledge base: 106 Wikipedia pages, 2,489 embedded chunks
- Statistics: seasons 2021â€“2026, 137 races, 2,784 race results,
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
  where on-topic questions scored â‰¥ 0.478 and off-topic â‰¤ 0.411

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

pytest backend/tests                 # 72 tests, no network required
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
