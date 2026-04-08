from __future__ import annotations

from datetime import datetime

from sqlalchemy import Column, DateTime, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB

from app.models.base import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True, comment="Original document ID from the JSON")
    title = Column(String, nullable=True)
    url = Column(String, nullable=True)
    contents = Column(Text, nullable=True)
    article_type = Column(String, nullable=True)
    raw_json = Column(JSONB, nullable=True, comment="Full original JSON payload")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id!r} title={self.title!r}>"
