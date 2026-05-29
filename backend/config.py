import os
from dotenv import load_dotenv

load_dotenv()

# ── PostgreSQL — admin (Neon) ─────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", "")
if DATABASE_URL:
    ADMIN_CONN_STR = DATABASE_URL
else:
    # Fallback to individual params (local dev)
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = int(os.getenv("DB_PORT", "5432"))
    DB_NAME = os.getenv("DB_NAME", "halos_f1")
    DB_USER = os.getenv("DB_USER", "halos_app")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "")
    ADMIN_CONN_STR = (
        f"host={DB_HOST} port={DB_PORT} dbname={DB_NAME} "
        f"user={DB_USER} password={DB_PASSWORD}"
    )

# ── PostgreSQL — read-only (SQL agent safety) ─────────────────────────────
READONLY_URL = os.getenv("READONLY_URL", "")
if READONLY_URL:
    READONLY_CONN_STR = READONLY_URL
else:
    DB_USER_READONLY = os.getenv("DB_USER_READONLY", "halos_readonly")
    DB_PASSWORD_READONLY = os.getenv("DB_PASSWORD_READONLY", "")
    if DATABASE_URL:
        # Derive readonly from admin URL by replacing user/password
        # Readonly user must exist in Neon — create manually if needed
        READONLY_CONN_STR = DATABASE_URL.replace(
            f"/{DB_USER}", f"/{DB_USER_READONLY}"
        ) if DB_USER in DATABASE_URL else DATABASE_URL
    else:
        READONLY_CONN_STR = (
            f"host={DB_HOST} port={DB_PORT} dbname={DB_NAME} "
            f"user={DB_USER_READONLY} password={DB_PASSWORD_READONLY}"
        )

# ── NVIDIA AI — unified provider for embeddings + LLM ─────────────────────
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_EMBEDDING_MODEL = "nvidia/nv-embed-v1"

# LLM model hosted on NVIDIA (replaces OpenRouter / DeepSeek)
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-4-340b-instruct")
LLM_MAX_TOKENS_SQL = 500
LLM_MAX_TOKENS_RESPONSE = 1000

# ── RAG chunking ──────────────────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# ── Hybrid search ─────────────────────────────────────────────────────────
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.5"))  # weight for vector vs BM25
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "20"))      # candidates for reranker
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "5"))         # final results after rerank

# ── Rate limiting ─────────────────────────────────────────────────────────
PLAYWRIGHT_NAV_DELAY = float(os.getenv("PLAYWRIGHT_NAV_DELAY", "0.5"))
FASTF1_SEASON_DELAY = float(os.getenv("FASTF1_SEASON_DELAY", "0.5"))
SQL_QUERY_TIMEOUT_SECONDS = int(os.getenv("SQL_QUERY_TIMEOUT_SECONDS", "10"))

# ── FastF1 cache ──────────────────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.dirname(__file__))
FASTF1_CACHE_DIR = os.path.join(_ROOT, "fastf1_cache")

# ── Query rewriting (optional) ────────────────────────────────────────────
QUERY_REWRITE_ENABLED = os.getenv("QUERY_REWRITE_ENABLED", "true").lower() == "true"

# ── Rate limiting ─────────────────────────────────────────────────────────
RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true"
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "30"))
RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", "60"))
RATE_LIMIT_BYPASS = os.getenv("RATE_LIMIT_BYPASS", "").split(",")

# ── Hallucination prevention ───────────────────────────────────────────────
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.15"))
