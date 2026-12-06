from __future__ import annotations

from functools import lru_cache
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import CHROMA_DIR, COLLECTION, MODEL_NAME


@lru_cache(maxsize=1)
def _get_embedding_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Завантажує та кешує модель ембедингів."""
    return SentenceTransformer(model_name)


@lru_cache(maxsize=1)
def _get_chroma_collection(
    chroma_dir: str = str(CHROMA_DIR),
    collection_name: str = COLLECTION,
) -> chromadb.Collection:
    """Підключається до локального індексу Chroma та повертає колекцію."""
    client = chromadb.PersistentClient(path=chroma_dir)
    return client.get_collection(name=collection_name)


def distance_to_similarity(distance: float, space: str = "cosine") -> float:
    """Переводить відстань Chroma у оцінку подібності (вище = краще)."""
    if space == "cosine":
        return 1.0 - distance
    if space == "ip":
        return -distance
    return 1.0 / (1.0 + distance)


def dense_search(
    query: str,
    top_k: int = 5,
    space: str = "cosine",
    ef_search: int | None = 200,
    title_filter: str | None = None,
) -> list[dict[str, Any]]:
    """
    Виконує щільний векторний пошук top-K найрелевантніших чанків у індексі Chroma.

    Args:
        query: Пошуковий запит користувача.
        top_k: Кількість чанків, які потрібно повернути.
        space: Метрика простору ('cosine', 'l2' або 'ip').
        ef_search: Параметр HNSW ef_search для точності пошуку (якщо задано).
        title_filter: Опціональний фільтр за метаданим полем `title`.

    Returns:
        Список словників із полями chunk_id, score, distance, title, text, metadata.
    """
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return []

    model = _get_embedding_model(MODEL_NAME)
    query_embedding = model.encode(
        [cleaned_query],
        normalize_embeddings=(space == "cosine"),
    ).tolist()

    collection = _get_chroma_collection(str(CHROMA_DIR), COLLECTION)
    if ef_search is not None:
        try:
            collection.modify(metadata={"hnsw:ef_search": ef_search})
        except Exception:
            # Якщо колекція вже ініціалізована або модифікація не потрібна, продовжуємо запит
            pass

    where_clause = {"title": title_filter} if title_filter else None

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]

    chunks: list[dict[str, Any]] = []
    for rank, (chunk_id, dist, doc, meta) in enumerate(
        zip(ids, distances, documents, metadatas), start=1
    ):
        safe_meta = meta or {}
        dist_val = float(dist)
        score_val = distance_to_similarity(dist_val, space=space)
        title = safe_meta.get("title") or safe_meta.get("source_title") or ""
        text = doc or ""

        chunks.append({
            "chunk_id": str(chunk_id),
            "rank": rank,
            "score": score_val,
            "distance": dist_val,
            "title": title,
            "text": text,
            "snippet": " ".join(text.split())[:220],
            "metadata": safe_meta,
        })

    return chunks
