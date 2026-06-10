from __future__ import annotations

import re
from typing import Any

from app.core.config import settings
from app.graph import runtime


def vector_search(question: str) -> list[dict[str, Any]]:
    """Vector similarity search using Chroma."""

    if runtime.VECTORSTORE is None:
        return []

    results = runtime.VECTORSTORE.similarity_search_with_score(
        question,
        k=settings.TOP_K,
    )

    chunks = []

    for doc, distance in results:
        similarity = 1 / (1 + float(distance))

        chunks.append(
            {
                "source": doc.metadata.get("source", "unknown"),
                "text": doc.page_content,
                "score": round(similarity, 4),
                "method": "vector",
            }
        )

    return chunks


def keyword_search(question: str) -> list[dict[str, Any]]:
    """Simple keyword search over stored Chroma documents."""

    if runtime.VECTORSTORE is None:
        return []

    try:
        data = runtime.VECTORSTORE.get(include=["documents", "metadatas"])
    except Exception:
        return []

    query_words = set(re.findall(r"\w+", question.lower()))
    scored = []

    documents = data.get("documents", [])
    metadatas = data.get("metadatas", [])

    for text, metadata in zip(documents, metadatas):
        text_words = set(re.findall(r"\w+", text.lower()))
        overlap = len(query_words.intersection(text_words))

        if overlap > 0:
            scored.append((overlap, text, metadata))

    scored.sort(key=lambda item: item[0], reverse=True)

    chunks = []

    for overlap, text, metadata in scored[: settings.TOP_K]:
        chunks.append(
            {
                "source": metadata.get("source", "unknown"),
                "text": text,
                "score": overlap,
                "method": "keyword",
            }
        )

    return chunks


def merge_retrieval_results(
    vector_results: list[dict[str, Any]],
    keyword_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge vector and keyword retrieval results without duplicates."""

    merged = []
    seen = set()

    for item in vector_results + keyword_results:
        key = (item.get("source"), item.get("text", "")[:120])

        if key not in seen:
            seen.add(key)
            merged.append(item)

    return merged[: settings.TOP_K]


def get_sources(chunks: list[dict[str, Any]]) -> list[str]:
    """Return unique source file names."""

    sources = []

    for chunk in chunks:
        source = chunk.get("source", "")

        if source and source not in sources:
            sources.append(source)

    return sources


def format_chunks(chunks: list[dict[str, Any]]) -> str:
    """Format chunks for LLM prompts."""

    if not chunks:
        return "No chunks retrieved."

    parts = []

    for index, chunk in enumerate(chunks, start=1):
        parts.append(
            f"""
[Chunk {index}]
Source: {chunk.get("source")}
Score: {chunk.get("score")}
Method: {chunk.get("method")}
Text:
{chunk.get("text")}
""".strip()
        )

    return "\n\n".join(parts)
