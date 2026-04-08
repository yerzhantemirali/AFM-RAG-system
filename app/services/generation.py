from __future__ import annotations

from openai import AsyncOpenAI

from app.api.config import settings

_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


SYSTEM_PROMPT = (
    "You are a helpful assistant for the AFM RAG system. "
    "Answer the user's question based ONLY on the provided context chunks. "
    "If the context does not contain enough information, say so honestly. "
    "Cite the chunk numbers you used in your answer."
)


def _build_context_block(chunks: list[dict]) -> str:
    """Format retrieved chunks into a numbered context block."""
    parts: list[str] = []
    for idx, chunk in enumerate(chunks, 1):
        text = chunk.get("text", "")
        source = chunk.get("metadata", {}).get("source", "unknown")
        parts.append(f"[Chunk {idx} | source: {source}]\n{text}")
    return "\n\n".join(parts)


async def generate_answer(
    question: str,
    context_chunks: list[dict],
    *,
    model: str = "gpt-4o-mini",
    temperature: float = 0.3,
    max_tokens: int = 1024,
) -> str:
    client = _get_client()
    context_block = _build_context_block(context_chunks)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context:\n{context_block}\n\n"
                f"Question: {question}\n\n"
                "Answer:"
            ),
        },
    ]

    response = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return response.choices[0].message.content.strip()
