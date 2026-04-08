from __future__ import annotations

import json
import logging
from pathlib import Path

from app.db.repositories import bulk_upsert_documents
from app.services.chunking import chunk_text
from app.services.embeddings import (
    embed_texts,
    get_embedding_dimension,
    sparse_embed_texts,
)
from app.services.indexing import ensure_collection, upsert_chunks

logger = logging.getLogger(__name__)

DEFAULT_DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"


def load_documents(docs_dir: str | Path | None = None) -> list[dict]:
    docs_path = Path(docs_dir) if docs_dir else DEFAULT_DOCS_DIR
    documents: list[dict] = []

    for json_file in sorted(docs_path.glob("*.json")):
        with open(json_file, "r", encoding="utf-8") as f:
            raw = json.load(f)

        content = raw.get("contents", "") or raw.get("content", "")
        if not content or not content.strip():
            logger.warning("Skipping %s — empty content", json_file.name)
            continue

        documents.append(
            {
                "doc_id": raw.get("id", json_file.stem),
                "content": content,
                "metadata": {
                    "title": raw.get("title", ""),
                    "url": raw.get("url", ""),
                    "article_type": raw.get("article_type", ""),
                    "source_file": json_file.name,
                },
            }
        )

    logger.info("Loaded %d documents from %s", len(documents), docs_path)
    return documents


def run_ingestion_pipeline(docs_dir: str | Path | None = None) -> dict:

    resolved_dir = Path(docs_dir) if docs_dir else DEFAULT_DOCS_DIR

 
    documents = load_documents(resolved_dir)
    if not documents:
        return {"status": "no_documents", "document_count": 0, "chunk_count": 0}


    pg_count = bulk_upsert_documents(resolved_dir, documents)
    logger.info("Stored %d documents in Postgres", pg_count)


    all_chunks: list[dict] = []
    for doc in documents:
        doc_chunks = chunk_text(
            text=doc["content"],
            doc_id=doc["doc_id"],
            metadata=doc["metadata"],
        )
        all_chunks.extend(doc_chunks)

    logger.info("Total chunks created: %d from %d documents", len(all_chunks), len(documents))

    texts = [chunk["text"] for chunk in all_chunks]
    dense_vectors = embed_texts(texts)
    logger.info("Generated %d dense embeddings", len(dense_vectors))


    sparse_vectors = sparse_embed_texts(texts)
    logger.info("Generated %d sparse embeddings", len(sparse_vectors))


    dim = get_embedding_dimension()
    ensure_collection(vector_size=dim)


    total_upserted = upsert_chunks(all_chunks, dense_vectors, sparse_vectors)

    summary = {
        "status": "completed",
        "document_count": len(documents),
        "chunk_count": len(all_chunks),
        "vectors_stored": total_upserted,
        "pg_documents": pg_count,
    }
    logger.info("Ingestion complete: %s", summary)
    return summary

