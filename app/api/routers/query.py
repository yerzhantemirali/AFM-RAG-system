from fastapi import APIRouter

from app.api.config import settings
from app.api.schemas import ChunkResult, QueryRequest, QueryResponse, SourceInfo
from app.db.repositories import save_chat_history
from app.services.embeddings import embed_query, sparse_embed_query
from app.services.generation import generate_answer
from app.services.reranking import rerank
from app.services.retrieval import search_hybrid

router = APIRouter(prefix="/api/v1", tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def query(payload: QueryRequest) -> QueryResponse:


    dense_vector = embed_query(payload.question)
    sparse_vector = sparse_embed_query(payload.question)


    hits = search_hybrid(
        dense_vector,
        sparse_vector,
        top_k=settings.retrieval_k,
    )
    reranked_hits = rerank(
        query=payload.question,
        hits=hits,
        top_k=settings.rerank_k,
    )


    retrieved_chunks = [
        ChunkResult(
            chunk_id=hit["chunk_id"],
            retrieval_score=hit["score"],
            rerank_score=hit.get("rerank_score"),
        )
        for hit in reranked_hits
    ]


    sources = [
        SourceInfo(
            document_id=hit["metadata"].get("document_id", ""),
            chunk_id=hit["chunk_id"],
            text_preview=hit["text"][:150] + "..." if len(hit["text"]) > 150 else hit["text"],
        )
        for hit in reranked_hits
    ]

    context_for_llm = [
        {
            "text": hit["text"],
            "metadata": {
                "source": hit["metadata"].get("title", "")
                or hit["metadata"].get("url", "unknown"),
            },
        }
        for hit in reranked_hits
    ]


    answer = await generate_answer(payload.question, context_for_llm)


    response = QueryResponse(
        answer=answer,
        sources=sources,
        retrieved_chunks=retrieved_chunks,
    )

    document_ids = list({hit["metadata"].get("document_id", "") for hit in reranked_hits})
    chunk_ids = [hit["chunk_id"] for hit in reranked_hits]
    save_chat_history(
        user_query=payload.question,
        answer=answer,
        document_ids=document_ids,
        chunk_ids=chunk_ids,
        raw_json_answer=response.model_dump(),
    )

    return response
