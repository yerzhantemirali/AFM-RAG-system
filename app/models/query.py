from __future__ import annotations

import uuid

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

from app.models.base import Base


class ChatHistory(Base):
    __tablename__ = "chat_history"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        comment="Unique chat entry ID",
    )
    user_query = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    top_k_document_ids = Column(ARRAY(String), nullable=True, comment="Document IDs of top-k results")
    top_k_chunk_ids = Column(ARRAY(String), nullable=True, comment="Chunk IDs of top-k results")
    raw_json_answer = Column(JSONB, nullable=True, comment="Full JSON response from the endpoint")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    def __repr__(self) -> str:
        return f"<ChatHistory id={self.id!r} query={self.user_query[:50]!r}>"
