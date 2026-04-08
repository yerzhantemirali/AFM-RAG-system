from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question in plain text")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of chunks to retrieve")


class SourceInfo(BaseModel):
    document_id: str = Field(..., description="Source document identifier")
    chunk_id: str = Field(..., description="Chunk identifier")
    text_preview: str = Field(default="", description="Short text preview of the source chunk")


class ChunkResult(BaseModel):
    chunk_id: str = Field(..., description="Unique chunk identifier")
    retrieval_score: float = Field(..., description="Cosine similarity score from vector search")
    rerank_score: float | None = Field(default=None, description="Score after reranking (if applied)")


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Generated answer")
    sources: list[SourceInfo] = Field(default_factory=list, description="Source documents used")
    retrieved_chunks: list[ChunkResult] = Field(
        default_factory=list, description="Retrieved chunks with scores"
    )



class IngestResponse(BaseModel):
    status: str = Field(..., description="Ingestion status")
    message: str = Field(..., description="Human-readable message")
    document_id: str | None = Field(default=None, description="Created document ID")


class IngestBulkResponse(BaseModel):
    status: str = Field(..., description="Ingestion status")
    document_count: int = Field(default=0, description="Number of documents processed")
    chunk_count: int = Field(default=0, description="Total chunks created")
    vectors_stored: int = Field(default=0, description="Vectors stored in Qdrant")




class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "0.1.0"
