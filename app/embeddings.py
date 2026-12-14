"""Text embeddings for retrieval.

Two providers share one interface and one vector size (768):

* ``openai-compatible``: any /embeddings endpoint, e.g. Ollama with
  ``nomic-embed-text``. This gives semantic matches ("sales dropped" finds
  "revenue declined").
* ``local-hash``: a hashing bag-of-words vector computed in-process. It needs no
  model download, so the app and tests work offline, but it only matches shared
  words and word pairs, not meaning.

Vectors are L2-normalised, so cosine similarity is a dot product.
"""
from __future__ import annotations

import httpx
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from app import config

_hasher = HashingVectorizer(
    n_features=config.EMBEDDING_DIM,
    alternate_sign=False,
    norm="l2",
    ngram_range=(1, 2),
    token_pattern=r"(?u)\b\w+\b",
    stop_words="english",
    lowercase=True,
)


def model_name() -> str:
    """Identifier stored beside each vector; vectors from different models are never compared."""
    return config.EMBEDDING_MODEL or "local-hash"


def default_min_score() -> float:
    """Cosine cut-off below which a chunk is treated as unrelated.

    local-hash: 0.2 separates matches (0.28-0.38) from runner-ups (<0.16) on the
    test notes. Semantic models score everything higher, including unrelated
    text, so they start at 0.45; tune with RAG_MIN_SCORE and
    scripts/eval_retrieval.py for your own notes.
    """
    if config.RAG_MIN_SCORE is not None:
        return config.RAG_MIN_SCORE
    return 0.45 if config.EMBEDDING_MODEL else 0.2


def provider() -> str:
    return "openai-compatible" if config.EMBEDDING_MODEL else "local-hash"


def _prefix(texts: list[str], kind: str) -> list[str]:
    # nomic-embed-text is trained with task prefixes and retrieves noticeably
    # better when queries and documents are marked.
    if "nomic" in config.EMBEDDING_MODEL.casefold():
        tag = "search_query: " if kind == "query" else "search_document: "
        return [tag + t for t in texts]
    return texts


def _remote(texts: list[str]) -> np.ndarray:
    headers = {"Authorization": f"Bearer {config.EMBEDDING_API_KEY}"} if config.EMBEDDING_API_KEY else {}
    timeout = httpx.Timeout(config.LLM_TIMEOUT_SECONDS, connect=10.0)
    vectors: list[list[float]] = []
    with httpx.Client(timeout=timeout) as client:
        for start in range(0, len(texts), 64):
            batch = texts[start:start + 64]
            response = client.post(f"{config.EMBEDDING_BASE_URL}/embeddings", headers=headers,
                                   json={"model": config.EMBEDDING_MODEL, "input": batch})
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors.extend(item["embedding"] for item in data)
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != config.EMBEDDING_DIM:
        raise ValueError(
            f"Embedding model {config.EMBEDDING_MODEL!r} returned {matrix.shape[-1] if matrix.ndim == 2 else '?'} "
            f"dimensions; InsightForge stores {config.EMBEDDING_DIM}. Use a {config.EMBEDDING_DIM}-dimension model "
            "such as nomic-embed-text.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _local(texts: list[str]) -> np.ndarray:
    return _hasher.transform(texts).toarray().astype(np.float32)


def embed(texts: list[str], kind: str = "document") -> np.ndarray:
    """Return an (n, EMBEDDING_DIM) array of unit vectors. ``kind`` is "document" or "query"."""
    if not texts:
        return np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)
    if config.EMBEDDING_MODEL:
        return _remote(_prefix(texts, kind))
    return _local(texts)
