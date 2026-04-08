from fastapi import APIRouter

from app.api.schemas import IngestBulkResponse, IngestResponse
from app.services.pipeline import run_ingestion_pipeline

router = APIRouter(prefix="/api/v1", tags=["ingest"])


@router.post("/ingest/bulk", response_model=IngestBulkResponse)
async def ingest_bulk() -> IngestBulkResponse:
    result = run_ingestion_pipeline()

    return IngestBulkResponse(
        status=result.get("status", "completed"),
        document_count=result.get("document_count", 0),
        chunk_count=result.get("chunk_count", 0),
        vectors_stored=result.get("vectors_stored", 0),
    )
