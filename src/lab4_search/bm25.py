from __future__ import annotations

import pickle
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from src.config import CHROMA_DIR, COLLECTION
from src.lab4_search.dense import _get_chroma_collection

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_CACHE_PATH = Path(CHROMA_DIR) / f"bm25_{COLLECTION}.pkl"
_DEFAULT_BATCH_SIZE = 5000


def tokenize(text: str) -> list[str]:
    """Розбиває текст на токени у нижньому регістрі для BM25Okapi."""
    return _TOKEN_RE.findall((text or "").lower())


def _build_corpus_from_chroma(
    chroma_dir: str = str(CHROMA_DIR),
    collection_name: str = COLLECTION,
    batch_size: int = _DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    """Вивантажує всі чанки з Chroma батчами (щоб не перевищити ліміт SQLite змінних)."""
    collection = _get_chroma_collection(chroma_dir, collection_name)
    total = collection.count()

    records: list[dict[str, Any]] = []
    tokenized_corpus: list[list[str]] = []

    for offset in range(0, total, batch_size):
        raw = collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )
        ids = raw.get("ids") or []
        if not ids:
            break

        documents = raw.get("documents") or [""] * len(ids)
        metadatas = raw.get("metadatas") or [{}] * len(ids)

        for chunk_id, doc, meta in zip(ids, documents, metadatas):
            safe_meta = meta or {}
            text = doc or ""
            title = safe_meta.get("title") or safe_meta.get("source_title") or ""
            tokens = tokenize(f"{title} {text}")

            records.append({
                "chunk_id": str(chunk_id),
                "title": title,
                "text": text,
                "snippet": " ".join(text.split())[:220],
                "metadata": safe_meta,
            })
            tokenized_corpus.append(tokens)

    return {
        "records": records,
        "tokenized_corpus": tokenized_corpus,
    }


@lru_cache(maxsize=1)
def _load_bm25(
    chroma_dir: str = str(CHROMA_DIR),
    collection_name: str = COLLECTION,
    cache_path: Path = _CACHE_PATH,
    use_disk_cache: bool = True,
) -> tuple[BM25Okapi, list[dict[str, Any]]]:
    """Створює або завантажує з кешу індекс rank_bm25.BM25Okapi."""
    if use_disk_cache and cache_path.exists():
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
        records = payload["records"]
        tokenized_corpus = payload["tokenized_corpus"]
    else:
        payload = _build_corpus_from_chroma(chroma_dir, collection_name)
        records = payload["records"]
        tokenized_corpus = payload["tokenized_corpus"]
        if use_disk_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, records


def bm25_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """
    Виконує розріджений пошук BM25 за допомогою rank_bm25.BM25Okapi.

    Args:
        query: Пошуковий запит.
        top_k: Кількість найкращих чанків у відповіді.

    Returns:
        Список чанків із полями chunk_id, rank, score, title, text, snippet, metadata.
    """
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return []

    query_tokens = tokenize(cleaned_query)
    if not query_tokens:
        return []

    bm25, records = _load_bm25()
    scores = bm25.get_scores(query_tokens)

    top_indices = sorted(
        range(len(scores)),
        key=lambda idx: float(scores[idx]),
        reverse=True,
    )[:top_k]

    return [
        {
            "chunk_id": records[idx]["chunk_id"],
            "rank": rank,
            "score": float(scores[idx]),
            "title": records[idx]["title"],
            "text": records[idx]["text"],
            "snippet": records[idx]["snippet"],
            "metadata": records[idx]["metadata"],
        }
        for rank, idx in enumerate(top_indices, start=1)
    ]
