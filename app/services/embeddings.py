from __future__ import annotations

import logging

from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding

from app.api.config import settings

logger = logging.getLogger(__name__)

# ── Dense model (SentenceTransformer) ────────────────────

_dense_model: SentenceTransformer | None = None


def _get_dense_model() -> SentenceTransformer:
    global _dense_model
    if _dense_model is None:
        _dense_model = SentenceTransformer(settings.embedding_model)
    return _dense_model


def get_embedding_dimension() -> int:
    model = _get_dense_model()
    return model.get_sentence_embedding_dimension()


def embed_texts(texts: list[str], *, batch_size: int = 64) -> list[list[float]]:
    model = _get_dense_model()
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True)
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    model = _get_dense_model()
    embedding = model.encode(query)
    return embedding.tolist()


# ── Sparse model (fastembed BM25) ────────────────────────

_sparse_model: SparseTextEmbedding | None = None


def _get_sparse_model() -> SparseTextEmbedding:
    """Lazy-load the sparse BM25 embedding model (singleton)."""
    global _sparse_model
    if _sparse_model is None:
        _sparse_model = SparseTextEmbedding(model_name=settings.sparse_embedding_model)
        logger.info("Loaded sparse model: %s", settings.sparse_embedding_model)
    return _sparse_model


def sparse_embed_texts(texts: list[str]) -> list[dict]:
    """
    Encode a batch of texts into sparse vectors (BM25 / SPLADE).

    Returns a list of dicts, each with ``indices`` and ``values`` keys.
    """
    model = _get_sparse_model()
    results = list(model.embed(texts))
    return [
        {
            "indices": r.indices.tolist(),
            "values": r.values.tolist(),
        }
        for r in results
    ]


def sparse_embed_query(query: str) -> dict:
    """Encode a single query into a sparse vector."""
    model = _get_sparse_model()
    result = list(model.embed([query]))[0]
    return {
        "indices": result.indices.tolist(),
        "values": result.values.tolist(),
    }
