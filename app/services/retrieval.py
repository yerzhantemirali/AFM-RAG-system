from __future__ import annotations

import logging

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Fusion,
    FusionQuery,
    Prefetch,
    SparseVector,
)

from app.api.config import settings

logger = logging.getLogger(__name__)

_client: QdrantClient | None = None


def _get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
        )
    return _client


def search_hybrid(
    dense_vector: list[float],
    sparse_vector: dict,
    top_k: int = 5,
    prefetch_limit: int | None = None,
) -> list[dict]:
    client = _get_client()
    prefetch_limit = prefetch_limit or top_k * 4

    results = client.query_points(
        collection_name=settings.qdrant_collection,
        prefetch=[
            Prefetch(
                query=dense_vector,
                using="dense",
                limit=prefetch_limit,
            ),
            Prefetch(
                query=SparseVector(
                    indices=sparse_vector["indices"],
                    values=sparse_vector["values"],
                ),
                using="sparse",
                limit=prefetch_limit,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
    )

    hits: list[dict] = []
    for point in results.points:
        payload = point.payload or {}
        hits.append(
            {
                "chunk_id": payload.get("chunk_id", ""),
                "text": payload.get("text", ""),
                "score": round(point.score, 4),
                "metadata": {
                    "document_id": payload.get("document_id", ""),
                    "url": payload.get("url", ""),
                    "title": payload.get("title", ""),
                    "chunk_index": payload.get("chunk_index", 0),
                    "total_chunks": payload.get("total_chunks", 0),
                },
            }
        )

    logger.info(
        "Hybrid search returned %d results (top_k=%d, prefetch=%d)",
        len(hits),
        top_k,
        prefetch_limit,
    )
    return hits
