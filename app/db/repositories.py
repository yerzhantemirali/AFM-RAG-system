from __future__ import annotations

import json
import logging
from pathlib import Path

from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.db.session import get_session
from app.models.document import Document
from app.models.query import ChatHistory

logger = logging.getLogger(__name__)


# ── Documents ────────────────────────────────────────────


def bulk_upsert_documents(docs_dir: str | Path, documents: list[dict]) -> int:
    docs_path = Path(docs_dir)

    with get_session() as session:
        count = 0
        for doc in documents:
            # Read the original raw JSON
            source_file = doc["metadata"].get("source_file", "")
            raw = {}
            if source_file:
                json_path = docs_path / source_file
                if json_path.exists():
                    with open(json_path, "r", encoding="utf-8") as f:
                        raw = json.load(f)

            stmt = pg_insert(Document).values(
                id=doc["doc_id"],
                title=doc["metadata"].get("title", ""),
                url=doc["metadata"].get("url", ""),
                contents=doc["content"],
                article_type=doc["metadata"].get("article_type", ""),
                raw_json=raw,
            ).on_conflict_do_update(
                index_elements=["id"],
                set_={
                    "title": doc["metadata"].get("title", ""),
                    "url": doc["metadata"].get("url", ""),
                    "contents": doc["content"],
                    "article_type": doc["metadata"].get("article_type", ""),
                    "raw_json": raw,
                },
            )
            session.execute(stmt)
            count += 1

        logger.info("Upserted %d documents into Postgres", count)
        return count


def save_chat_history(
    user_query: str,
    answer: str,
    document_ids: list[str],
    chunk_ids: list[str],
    raw_json_answer: dict,
) -> None:
    """
    Insert a new row into ``chat_history``.

    Called after every /query request.
    """
    with get_session() as session:
        entry = ChatHistory(
            user_query=user_query,
            answer=answer,
            top_k_document_ids=document_ids,
            top_k_chunk_ids=chunk_ids,
            raw_json_answer=raw_json_answer,
        )
        session.add(entry)

    logger.info("Saved chat history for query: %s", user_query[:80])
