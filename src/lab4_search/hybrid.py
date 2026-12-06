# src/lab4_search/hybrid.py
from __future__ import annotations

from typing import Any

from src.lab4_search.bm25 import bm25_search
from src.lab4_search.dense import dense_search


def reciprocal_rank_fusion(
    dense_hits: list[dict[str, Any]],
    bm25_hits: list[dict[str, Any]],
    top_k: int = 5,
    k: int = 60,
) -> list[dict[str, Any]]:
    """
    Об'єднує два ранжовані списки чанків за алгоритмом Reciprocal Rank Fusion.

    Args:
        dense_hits: Результати щільного пошуку (впорядковані від найрелевантнішого).
        bm25_hits: Результати BM25 (впорядковані від найрелевантнішого).
        top_k: Кількість фінальних чанків у результаті.
        k: Константа згладжування RRF (типово 60).

    Returns:
        Список top-K чанків, відсортований за спаданням `rrf_score`.
    """
    if top_k <= 0 or k <= 0:
        return []

    fused: dict[str, dict[str, Any]] = {}

    # 1. Внесок від щільного пошуку
    for rank_idx, hit in enumerate(dense_hits, start=1):
        chunk_id = str(hit["chunk_id"])
        rrf_contrib = 1.0 / (k + rank_idx)

        if chunk_id not in fused:
            fused[chunk_id] = {
                "chunk_id": chunk_id,
                "title": hit.get("title", ""),
                "text": hit.get("text", ""),
                "snippet": hit.get("snippet", ""),
                "metadata": hit.get("metadata", {}),
                "rrf_score": 0.0,
                "dense_rank": None,
                "dense_score": None,
                "bm25_rank": None,
                "bm25_score": None,
            }

        fused[chunk_id]["rrf_score"] += rrf_contrib
        fused[chunk_id]["dense_rank"] = rank_idx
        fused[chunk_id]["dense_score"] = hit.get("score")

    # 2. Внесок від розрідженого пошуку BM25
    for rank_idx, hit in enumerate(bm25_hits, start=1):
        chunk_id = str(hit["chunk_id"])
        rrf_contrib = 1.0 / (k + rank_idx)

        if chunk_id not in fused:
            fused[chunk_id] = {
                "chunk_id": chunk_id,
                "title": hit.get("title", ""),
                "text": hit.get("text", ""),
                "snippet": hit.get("snippet", ""),
                "metadata": hit.get("metadata", {}),
                "rrf_score": 0.0,
                "dense_rank": None,
                "dense_score": None,
                "bm25_rank": None,
                "bm25_score": None,
            }

        fused[chunk_id]["rrf_score"] += rrf_contrib
        fused[chunk_id]["bm25_rank"] = rank_idx
        fused[chunk_id]["bm25_score"] = hit.get("score")

    ranked_items = sorted(
        fused.values(),
        key=lambda item: float(item["rrf_score"]),
        reverse=True,
    )[:top_k]

    for final_rank, item in enumerate(ranked_items, start=1):
        item["rank"] = final_rank
        # Уніфіковане поле score для сумісності з наступними етапами пайплайну
        item["score"] = item["rrf_score"]

    return ranked_items


def hybrid_search(
    query: str,
    top_k: int = 5,
    k: int = 60,
    candidate_k: int | None = None,
    space: str = "cosine",
    ef_search: int | None = 200,
) -> list[dict[str, Any]]:
    """
    Виконує гібридний пошук (Dense + BM25) з ранжуванням через RRF (k=60).

    Args:
        query: Пошуковий запит користувача.
        top_k: Кількість фінальних чанків.
        k: Параметр RRF (за замовчуванням 60).
        candidate_k: Скільки кандидатів брати з кожного методу перед RRF.
        space: Метрика простору для щільного пошуку.
        ef_search: Параметр HNSW ef_search для щільного пошуку.

    Returns:
        Список top-K чанків з об'єднаним рангом RRF.
    """
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return []

    pool_size = candidate_k if candidate_k is not None else max(top_k * 3, 20)

    dense_hits = dense_search(
        cleaned_query,
        top_k=pool_size,
        space=space,
        ef_search=ef_search,
    )
    bm25_hits = bm25_search(
        cleaned_query,
        top_k=pool_size,
    )

    return reciprocal_rank_fusion(
        dense_hits=dense_hits,
        bm25_hits=bm25_hits,
        top_k=top_k,
        k=k,
    )
