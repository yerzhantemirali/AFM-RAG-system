from __future__ import annotations

import logging

from sentence_transformers import CrossEncoder

from app.api.config import settings

logger = logging.getLogger(__name__)

_reranker: CrossEncoder | None = None


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(settings.rerank_model)
        logger.info("Loaded reranking model: %s", settings.rerank_model)
    return _reranker


def rerank(
    query: str,
    hits: list[dict],
    top_k: int | None = None,
) -> list[dict]:

    top_k = top_k or settings.rerank_k

    if not hits:
        return []

    model = _get_reranker()

    pairs = [(query, hit["text"]) for hit in hits]
    scores = model.predict(pairs)

    for hit, score in zip(hits, scores):
        hit["rerank_score"] = round(float(score), 4)


    reranked = sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_k]

    logger.info(
        "Reranked %d → %d hits (top rerank_score=%.4f)",
        len(hits),
        len(reranked),
        reranked[0]["rerank_score"] if reranked else 0.0,
    )
    return reranked
