from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.api.config import settings


def chunk_text(
    text: str,
    doc_id: str,
    metadata: dict | None = None,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict]:
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap
    metadata = metadata or {}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    splits = splitter.split_text(text)

    chunks: list[dict] = []
    for idx, split_text in enumerate(splits):
        chunks.append(
            {
                "chunk_id": f"{doc_id}_{idx:03d}",
                "text": split_text,
                "metadata": {
                    **metadata,
                    "document_id": doc_id,
                    "chunk_index": idx,
                    "total_chunks": len(splits),
                },
            }
        )

    return chunks
