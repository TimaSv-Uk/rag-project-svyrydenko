# src/lab4_search/generator.py
from __future__ import annotations

from typing import Any

import ollama

from src.config import DEFAULT_OLLAMA_MODEL

SYSTEM_PROMPT = """You are a strict RAG assistant. Answer ONLY from the provided chunks [1]..[N].

CRITICAL CITATION RULE:
- Every sentence with a fact MUST end with a chunk tag like [1] or [2].
- Do NOT write any factual sentence without [1], [2], etc.
- Use ONLY numbers present in the context chunks.
- Example of valid output:
  Kurt Vonnegut wrote Slaughterhouse-Five after surviving the Dresden bombing [1]. The novel uses nonlinear time travel [2].
- If the context does not contain the answer, say clearly that the provided context does not contain enough information to answer.
"""


def build_rag_prompt(query: str, chunks: list[dict[str, Any]], max_chunks: int = 5) -> str:
    """Формує промпт із 3–5 знайдених чанків з нумерацією джерел [1]..[N]."""
    selected_chunks = chunks[:max_chunks]
    context_blocks: list[str] = []

    for idx, chunk in enumerate(selected_chunks, start=1):
        chunk_id = chunk.get("chunk_id", f"unknown_{idx}")
        title = chunk.get("title") or "Unknown Title"
        text = (chunk.get("text") or "").strip()
        context_blocks.append(
            f"[{idx}] Title: {title} | Chunk ID: {chunk_id}\n{text}"
        )

    formatted_context = "\n\n".join(context_blocks) if context_blocks else "(No context chunks provided.)"
    allowed_tags = ", ".join(f"[{i}]" for i in range(1, len(selected_chunks) + 1))

    return (
            f"Context chunks:\n{formatted_context}\n\n"
            f"Question: {query.strip()}\n"
            f"Allowed citation tags: {allowed_tags}\n"
            f"Write your answer with {allowed_tags} at the end of each factual sentence:"
        )


def generate_answer(
    query: str,
    chunks: list[dict[str, Any]],
    max_chunks: int = 5,
    temperature: float = 0.1,
    extra_instruction: str | None = None,
) -> dict[str, Any]:
    """Викликає локальну модель `DEFAULT_OLLAMA_MODEL` через Ollama та повертає відповідь."""
    used_chunks = chunks[:max_chunks]
    prompt = build_rag_prompt(query=query, chunks=used_chunks, max_chunks=max_chunks)

    system_content = SYSTEM_PROMPT
    if extra_instruction:
        system_content = f"{SYSTEM_PROMPT}\nAdditional instruction: {extra_instruction.strip()}"

    response = ollama.chat(
        model=DEFAULT_OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": temperature},
    )

    message = response.get("message") or {}
    answer_text = (message.get("content") or "").strip()

    return {
        "model": DEFAULT_OLLAMA_MODEL,
        "answer": answer_text,
        "prompt": prompt,
        "used_chunk_ids": [str(c.get("chunk_id")) for c in used_chunks],
        "num_chunks_used": len(used_chunks),
    }
