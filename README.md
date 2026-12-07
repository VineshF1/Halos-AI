# Halos AI

Halos AI answers Formula 1 questions in natural language. F1 questions split
into two kinds that need different machinery, so the app runs two pipelines
behind a router and returns one answer with the sources it used.

- **Trivia and explanation** — "What is the Drag Reduction System?", "Why is
  Monaco considered a special race?" These need prose. The question is embedded,
  matched against 1,466 chunks from 64 Wikipedia pages with BM25 and pgvector,
  reranked by a cross-encoder, then answered only from the retrieved passages
  with inline `[1]` citations back to the source page.
- **Statistics** — "Who won the 2026 Abu Dhabi Grand Prix?", "Which constructor
  scored the most points in 2024?" These need exact numbers. The question becomes
  a SQL query over 137 races and 2,784 results (2021–2026), executed in a
  read-only transaction, and the result set is summarised in prose.

The reason for two pipelines: the answer to "who won the 2026 Abu Dhabi GP" has
to come from a row, and the answer to "why is Monaco special" has to come from a
paragraph. Sending either one down the wrong path produces a confident wrong
answer, so the router is the part that has to be right.

## How the router decides

Routing is a regex classifier, not a model call, so it costs no tokens and adds
no latency. `classify_query()` in `backend/app.py` applies the rules in order.

1. **Narrative cues win.** "tell me about", "explain", "why", "history of",
   "describe", "meaning" or "biography" route to retrieval. This is why "tell me
   about the 2024 season" is answered from prose even though it contains a year
   and the word "season".
2. **Results words route to SQL next.** A rank ("p1"–"p12"), "standings",
   "championship", "points", "wins", "pole", "podium" or "constructors" routes
   to SQL, even when the sentence starts with "who is". "Who is P2 in the drivers
   championship" and "who is the 2021 world champion" therefore query the results
   table instead of phrasing a paragraph from Wikipedia.
3. **"Who is / who was" routes to retrieval** when no results word appears, so
   "who is Sergio Perez" stays a narrative question.
4. **Otherwise the question is scored.** Any remaining statistics keyword adds
   one; a four-digit year adds one; a known circuit name (Monaco, Monza,
   Silverstone, Spa, Suzuka, …) adds one. A score of one or more routes to SQL.
5. **Everything else defaults to retrieval**, which can answer or refuse openly.

The router fails in one predictable way, and the fix lives in the SQL prompt
rather than in the router: a question naming a venue ("pole at Monza") matches
the `circuit` column, not `race_name`, which stores "Italian Grand Prix". The SQL
system prompt therefore instructs the model to match both columns.

When the SQL path returns nothing usable, the answer is an explicit failure, not
a retrieval answer. Retrieval over Wikipedia tables is stale and has no row-level
guarantee, so using it for numbers produced confidently wrong standings; the
stats route now says it could not answer instead.

Terse follow-ups ("then where is Max?") are resolved against the conversation
history before routing, so they keep the standing topic. F1 shorthand in the
search query is expanded before retrieval ("ot" → overtaking, "drs" → drag
reduction system, "vsc" → virtual safety car).

## Measured results

From `backend/eval/run_eval.py` over a 36-question gold set (20 trivia,
10 statistical, 6 off-topic/unanswerable), scored on the same code path the
API serves. Regenerate with `python backend/eval/run_eval.py`.

| retrieval config | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 only | 0.700 | 0.950 | 0.950 | 0.796 | 0.835 |
| pgvector only | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid (RRF) | 0.950 | 1.000 | 1.000 | 0.963 | 0.972 |
| hybrid + cross-encoder rerank | 0.950 | 1.000 | 1.000 | 0.963 | 0.972 |

| pipeline | metric | value |
|---|---|---|
| Answers | LLM-judge score vs reference | 0.950 (20 judged) |
| Answers | refusal accuracy, off-topic / unanswerable | 1.000 |
| Answers | answers containing a citation marker | 0.867 |
| Text-to-SQL | execution accuracy vs gold result set | 1.000 (10 questions) |
| Text-to-SQL | mean generation attempts per question | 1.00 |

**Honest reading.** On this set dense retrieval already saturates, so hybrid
fusion and reranking have nothing left to fix: reranking only reorders an
already-correct top list. The set is too easy to demonstrate a reranking gain
because gold labels are single pages and most questions name a distinctive
entity. Proving the reranker would need harder multi-entity questions.

## Architecture

```mermaid
flowchart TB
    subgraph INGESTION["Ingestion"]
        A["<b>64 Wikipedia pages</b>"] --> B["<b>Playwright scraper</b>"]
        B --> C["<b>Token-aware chunker</b>"]
        C --> D["<b>nemotron-3.5-embed-8b</b><br/>4096-d"]
        D --> E["<b>Neon + pgvector</b>"]
    end

    subgraph QUERY["Query"]
        F["<b>Question</b>"] --> G["<b>FastAPI</b><br/>sanitize · rate limit · trace"]
        G --> H{"<b>Router</b>"}
        H -->|trivia| R["<b>Query rewrite</b>"]
        R --> I["<b>Embed</b>"]
        I --> J["<b>BM25 + pgvector</b><br/>RRF fusion"]
        J --> K["<b>Cross-encoder rerank</b><br/>nemotron-3.5-rerank-1b"]
        K --> L["<b>LLM</b><br/>grounded + cited"]
        L --> Z["<b>Answer + sources</b>"]
        H -->|stats| S1["<b>LLM → SQL</b>"]
        S1 --> S2["<b>Validate</b><br/>SELECT-only"]
        S2 --> S3["<b>EXPLAIN cost guard</b>"]
        S3 --> S4["<b>Execute READ ONLY</b><br/>self-correct on error"]
        S4 --> L
        S3 -.->|error / too costly| S1
    end
```

## Stack

- **Backend** — Python, FastAPI, Uvicorn
- **Models** — `nvidia/nemotron-3.5-bolt-e4b` (chat),
  `nvidia/nemotron-3.5-embed-8b` (4096-d embeddings),
  `nvidia/nemotron-3.5-rerank-1b` (cross-encoder) via NVIDIA NIM
- **Data** — PostgreSQL (Neon) with pgvector and `tsvector` full-text search
- **Ingestion** — Playwright for the knowledge base, FastF1 for results
- **Frontend** — React, TypeScript, Vite, Tailwind CSS
- **Deploy** — Vercel (frontend), Render (backend)

## Data coverage

- Knowledge base: 64 Wikipedia pages, 1,466 embedded chunks
- Statistics: seasons 2021–2026, 137 races, 2,784 race results,
  612 sprint results across 30 sprint events, 2,783 qualifying results
- Championship totals come from `championship_points`, a view that unions race
  and sprint points; summing `race_results` alone understates every season
  (for example 411 vs the correct 442 points in 2026).

## Endpoints

| method | path | purpose |
|---|---|---|
| POST | `/api/v1/chat` | answer with route, sources, request ID, latency |
| POST | `/api/v1/chat/stream` | same, streamed as Server-Sent Events |
| POST | `/api/v1/feedback` | thumbs up/down per answer, stored for evaluation |
| GET | `/api/v1/health` | model + status check |
| GET | `/metrics` | Prometheus metrics |

## Reliability

Every upstream call has an explicit timeout (the SDK default is 600s, which pins
a worker thread), bounded exponential-backoff retries, and a per-upstream
circuit breaker that fails fast once a dependency is down. Embeddings and
reranking degrade rather than fail: if the embedding API is unreachable,
retrieval falls back to BM25 only; if the reranker is unreachable, the fused
hybrid order is kept. Reranking is the one optional call, so it runs with a 3s
timeout and no retries — a slow endpoint costs the request a bounded pause, not
a doubled one. Database access runs through a connection pool that discards
connections Neon has reaped.

## Observability

Each request carries a trace: per-stage timings (rewrite, embed, search, rerank,
generate, SQL generate/plan/execute/format), prompt/completion/embedding token
counts, estimated cost, retrieved document IDs, SQL attempt count, and refusals.
One JSON line per request is logged; `/metrics` exposes counters and latency
histograms in Prometheus format.

## Safety

- Prompt-injection detection and input sanitisation on message and history
- Generated SQL must be a single `SELECT`/`WITH`; destructive keywords and
  file/system functions are rejected
- `EXPLAIN` plan cost is capped before execution
- Execution runs in a `READ ONLY` transaction with a statement timeout
- Answers are grounded to retrieved passages and refuse when context is missing
- Nonsense or out-of-scope questions are refused before generation when the
  closest chunk is semantically far and no chunk contains every query term;
  the threshold (`RETRIEVAL_MIN_SIMILARITY`, cosine 0.44) was calibrated on the
  gold set, where on-topic questions scored ≥ 0.478 and off-topic ≤ 0.411

## Limits

- No authentication or per-document access control: the corpus is entirely
  public Wikipedia text, so there is no entitlement to enforce
- Rate limiting is in-process, so it applies per worker, not per deployment
- pgvector's HNSW and IVFFlat indexes cap at 2000 dimensions, so the 4096-d
  vectors are searched with a sequential scan. At 1,466 chunks this is fast;
  it would need half-precision vectors or a sharded index to scale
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
`http://127.0.0.1:8000/api/v1/health`. The Vite dev server proxies `/api/v1`
to port 8000, which is why the frontend needs no base URL of its own.

## Deployment

Frontend on Vercel, backend on Render, database on Neon. `.env` is git-ignored;
secrets belong in the platform dashboards, never in the repository.

| Component | URL |
|-----------|-----|
| Frontend  | https://halos-ai.vercel.app |

### Vercel (frontend)

| setting | value |
|---|---|
| Root directory | `frontend` |
| Build command | `npm run build` |
| Output directory | `dist` |
| Environment variables | none |

The browser calls `/api/v1/*` on the Vercel origin, and `frontend/vercel.json`
rewrites those paths to the Render service. That keeps the app same-origin, so
no CORS configuration is involved and no frontend env var is required. If the
Render URL changes, update `destination` in `frontend/vercel.json`.

If the Vercel project uses the repository root instead, set the root directory
to `frontend` or add the same `rewrites` block to a root `vercel.json` plus
`"buildCommand": "cd frontend && npm install && npm run build"` and
`"outputDirectory": "frontend/dist"`.

### Render (backend)

| setting | value |
|---|---|
| Root directory | repository root |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app:app --app-dir backend --host 0.0.0.0 --port $PORT` |
| Health check path | `/api/v1/health` |

Required environment variables:

| variable | value |
|---|---|
| `NVIDIA_API_KEY` | your NVIDIA NIM key (secret) |
| `DATABASE_URL` | Neon pooled connection string (secret) |
| `CORS_ORIGINS` | your Vercel origin, e.g. `https://halos-ai.vercel.app` |

`CORS_ORIGINS` only matters when the browser calls Render directly; through the
Vercel rewrite the request is same-origin. Optional tuning lives in
`.env.example` (`READONLY_URL`, `FUSION_METHOD`, `RERANK_ENABLED`,
`RETRIEVAL_MIN_SIMILARITY`, …). The schema and data are not created on deploy:
run `backend/db_schema.py`, then the two ingestion scripts once against the
production database.

### GitHub

No repository secrets are required while Vercel and Render deploy through their
GitHub apps: both watch `main` and redeploy on push. Only grant each app access
to this repository. If a GitHub Actions workflow is added later, put
`NVIDIA_API_KEY`, `DATABASE_URL` and a Render deploy hook in
**Settings → Secrets and variables → Actions** rather than in the workflow file.

## Author

**Vinesh**




