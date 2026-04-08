from __future__ import annotations

import logging

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from app.api.config import settings

logger = logging.getLogger(__name__)

_client: QdrantClient | None = None


def _get_client() -> QdrantClient:
    """Lazy-initialise and return a Qdrant client (singleton)."""
    global _client
    if _client is None:
        _client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
        )
    return _client


def ensure_collection(vector_size: int) -> None:
    client = _get_client()
    collection_name = settings.qdrant_collection

    collections = [c.name for c in client.get_collections().collections]

    if collection_name not in collections:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(on_disk=False),
                ),
            },
        )
        logger.info(
            "Created hybrid collection '%s' (dense dim=%d + sparse)",
            collection_name,
            vector_size,
        )
    else:
        logger.info("Qdrant collection '%s' already exists", collection_name)


def upsert_chunks(
    chunks: list[dict],
    dense_vectors: list[list[float]],
    sparse_vectors: list[dict],
    *,
    batch_size: int = 100,
) -> int:
    client = _get_client()
    collection_name = settings.qdrant_collection
    total = 0

    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        batch_chunks = chunks[start:end]
        batch_dense = dense_vectors[start:end]
        batch_sparse = sparse_vectors[start:end]

        points = [
            PointStruct(
                id=idx + start,
                vector={
                    "dense": d_vec,
                    "sparse": SparseVector(
                        indices=s_vec["indices"],
                        values=s_vec["values"],
                    ),
                },
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    **chunk.get("metadata", {}),
                },
            )
            for idx, (chunk, d_vec, s_vec) in enumerate(
                zip(batch_chunks, batch_dense, batch_sparse)
            )
        ]

        client.upsert(collection_name=collection_name, points=points)
        total += len(points)
        logger.info(
            "Upserted batch %d–%d (%d points)", start, start + len(points), len(points)
        )

    return total
