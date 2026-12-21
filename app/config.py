import os
from pathlib import Path


DATA_DIR = Path(os.getenv("INSIGHTFORGE_DATA_DIR", "./data")).resolve()
MAX_UPLOAD_BYTES = int(os.getenv("INSIGHTFORGE_MAX_UPLOAD_MB", "25")) * 1024 * 1024
# Public demo: sample data only, nothing can be uploaded, cleaned, edited or deleted.
DEMO_MODE = os.getenv("INSIGHTFORGE_DEMO_MODE", "").strip().lower() in {"1", "true", "yes", "on"}
MAX_ROWS = int(os.getenv("INSIGHTFORGE_MAX_ROWS", "250000"))
MAX_COLUMNS = int(os.getenv("INSIGHTFORGE_MAX_COLUMNS", "250"))
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()

# Retrieval (RAG). With EMBEDDING_MODEL set, texts are embedded through an
# OpenAI-compatible /embeddings endpoint (Ollama serves one at /v1). Without it,
# a local hashing embedder keeps notes and search working offline, matching
# shared words rather than meaning.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "").strip()
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", LLM_BASE_URL).rstrip("/")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", LLM_API_KEY).strip()
EMBEDDING_DIM = 768  # fixed by the pgvector column; nomic-embed-text returns 768 values
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))
RAG_MIN_SCORE = float(os.environ["RAG_MIN_SCORE"]) if os.getenv("RAG_MIN_SCORE") else None
MAX_NOTE_CHARS = int(os.getenv("INSIGHTFORGE_MAX_NOTE_CHARS", "50000"))
