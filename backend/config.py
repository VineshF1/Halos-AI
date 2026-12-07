"""
config.py — Single source of configuration for Halos AI.

All values are overridable via environment variables. Empty env values are
treated as unset so an empty line in .env never silently becomes "".
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value else default


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


# ── PostgreSQL — admin (read/write, used by ingestion) ────────────────────
DATABASE_URL = _env("DATABASE_URL", "")
if DATABASE_URL:
    ADMIN_CONN_STR = DATABASE_URL
else:
    DB_HOST = _env("DB_HOST", "localhost")
    DB_PORT = _env_int("DB_PORT", 5432)
    DB_NAME = _env("DB_NAME", "halos_f1")
    DB_USER = _env("DB_USER", "halos_app")
    DB_PASSWORD = _env("DB_PASSWORD", "")
    ADMIN_CONN_STR = (
        f"host={DB_HOST} port={DB_PORT} dbname={DB_NAME} "
        f"user={DB_USER} password={DB_PASSWORD}"
    )

# ── PostgreSQL — SQL agent connection ─────────────────────────────────────
# Every SQL-agent transaction is opened READ ONLY (see sql_pipeline.connect_readonly),
# so query safety does not depend on this role being separately provisioned.
READONLY_URL = _env("READONLY_URL", "")
if READONLY_URL:
    SQL_CONN_STR = READONLY_URL
elif DATABASE_URL:
    SQL_CONN_STR = DATABASE_URL
else:
    SQL_CONN_STR = (
        f"host={DB_HOST} port={DB_PORT} dbname={DB_NAME} "
        f"user={_env('DB_USER_READONLY', 'halos_readonly')} "
        f"password={_env('DB_PASSWORD_READONLY', '')}"
    )

SQL_QUERY_TIMEOUT_SECONDS = _env_int("SQL_QUERY_TIMEOUT_SECONDS", 10)
SQL_MAX_PLAN_COST = _env_float("SQL_MAX_PLAN_COST", 500_000.0)
SQL_MAX_ATTEMPTS = _env_int("SQL_MAX_ATTEMPTS", 2)
SQL_MAX_ROWS_IN_PROMPT = _env_int("SQL_MAX_ROWS_IN_PROMPT", 40)

# ── NVIDIA AI — embeddings ────────────────────────────────────────────────
# nv-embed-v1 reached end of life on 2026-08-25 and now returns HTTP 410.
NVIDIA_API_KEY = _env("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = _env("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
NVIDIA_EMBEDDING_MODEL = _env("NVIDIA_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-8b")
EMBEDDING_DIM = _env_int("EMBEDDING_DIM", 4096)
EMBED_BATCH_SIZE = _env_int("EMBED_BATCH_SIZE", 32)

# ── NVIDIA AI — reranker (hosted cross-encoder) ───────────────────────────
# The 8b variant measured ~32s per 20-passage request against this endpoint,
# which cannot sit in a request path; the 1b answers the same payload in ~0.45s.
NVIDIA_RERANK_MODEL = _env("NVIDIA_RERANK_MODEL", "nvidia/nemotron-3.5-rerank-1b")
NVIDIA_RERANK_URL = _env(
    "NVIDIA_RERANK_URL",
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-1b/reranking",
)

# ── NVIDIA AI — chat / completion ─────────────────────────────────────────
LLM_MODEL = _env("LLM_MODEL", "nvidia/nemotron-3.5-bolt-e4b")
LLM_MAX_TOKENS_RESPONSE = _env_int("LLM_MAX_TOKENS_RESPONSE", 900)
LLM_MAX_TOKENS_SQL = _env_int("LLM_MAX_TOKENS_SQL", 700)
LLM_MAX_TOKENS_REWRITE = _env_int("LLM_MAX_TOKENS_REWRITE", 200)
LLM_TEMPERATURE = _env_float("LLM_TEMPERATURE", 0.2)

# ── Upstream resilience ───────────────────────────────────────────────────
LLM_TIMEOUT_SECONDS = _env_float("LLM_TIMEOUT_SECONDS", 60.0)
EMBED_TIMEOUT_SECONDS = _env_float("EMBED_TIMEOUT_SECONDS", 30.0)
RERANK_TIMEOUT_SECONDS = _env_float("RERANK_TIMEOUT_SECONDS", 3.0)
UPSTREAM_MAX_RETRIES = _env_int("UPSTREAM_MAX_RETRIES", 2)
CIRCUIT_BREAKER_THRESHOLD = _env_int("CIRCUIT_BREAKER_THRESHOLD", 4)
CIRCUIT_BREAKER_COOLDOWN_SECONDS = _env_float("CIRCUIT_BREAKER_COOLDOWN_SECONDS", 30.0)

# ── Cost accounting (USD per 1M tokens) ───────────────────────────────────
# NVIDIA NIM hosted endpoints are free during this project; set these if that
# changes so cost-per-query reporting stays truthful.
LLM_PRICE_INPUT_PER_1M = _env_float("LLM_PRICE_INPUT_PER_1M", 0.0)
LLM_PRICE_OUTPUT_PER_1M = _env_float("LLM_PRICE_OUTPUT_PER_1M", 0.0)
EMBED_PRICE_PER_1M = _env_float("EMBED_PRICE_PER_1M", 0.0)

# ── RAG chunking ──────────────────────────────────────────────────────────
CHUNK_SIZE = _env_int("CHUNK_SIZE", 1000)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 200)

# ── Retrieval ─────────────────────────────────────────────────────────────
RERANK_ENABLED = _env_bool("RERANK_ENABLED", True)
RERANK_TOP_K = _env_int("RERANK_TOP_K", 20)
FINAL_TOP_K = _env_int("FINAL_TOP_K", 5)
HYBRID_ALPHA = _env_float("HYBRID_ALPHA", 0.5)
FUSION_METHOD = _env("FUSION_METHOD", "rrf")  # "rrf" | "weighted"
RRF_K = _env_int("RRF_K", 60)
CONTEXT_MAX_CHARS = _env_int("CONTEXT_MAX_CHARS", 1200)

# Refuse to answer when the best reranked passage scores below this logit.
# Tuned on backend/eval (see eval/report.md); -100 disables the gate.
RERANK_MIN_LOGIT = _env_float("RERANK_MIN_LOGIT", -100.0)

# Refuse when the closest chunk is semantically far AND no chunk contains every
# content word of the question. Calibrated on the 36-question gold set: on-topic
# questions scored >= 0.478 cosine similarity, off-topic <= 0.411.
RETRIEVAL_MIN_SIMILARITY = _env_float("RETRIEVAL_MIN_SIMILARITY", 0.44)

QUERY_REWRITE_ENABLED = _env_bool("QUERY_REWRITE_ENABLED", True)

# ── Rate limiting ─────────────────────────────────────────────────────────
RATE_LIMIT_ENABLED = _env_bool("RATE_LIMIT_ENABLED", True)
RATE_LIMIT_REQUESTS = _env_int("RATE_LIMIT_REQUESTS", 30)
RATE_LIMIT_WINDOW = _env_int("RATE_LIMIT_WINDOW", 60)
RATE_LIMIT_BYPASS = [ip.strip() for ip in _env("RATE_LIMIT_BYPASS", "").split(",") if ip.strip()]

# ── Ingestion ─────────────────────────────────────────────────────────────
PLAYWRIGHT_NAV_DELAY = _env_float("PLAYWRIGHT_NAV_DELAY", 0.5)
FASTF1_SEASON_DELAY = _env_float("FASTF1_SEASON_DELAY", 0.5)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FASTF1_CACHE_DIR = os.path.join(_ROOT, "fastf1_cache")
