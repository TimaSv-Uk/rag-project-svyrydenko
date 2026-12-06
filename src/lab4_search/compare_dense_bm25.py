from __future__ import annotations

from src.lab4_search.bm25 import bm25_search
from src.lab4_search.dense import dense_search

SAMPLE_QUERIES = [
    "Mark Twain Mississippi river steamboat",
    "Ernest Hemingway Lost Generation Paris bullfighting",
    "Edgar Allan Poe gothic short stories raven",
    "Toni Morrison Beloved Nobel Prize literature",
]


def main() -> None:
    for q in SAMPLE_QUERIES:
        dense_hits = dense_search(q, top_k=5)
        bm25_hits = bm25_search(q, top_k=5)

        print("=" * 80)
        print(f"ЗАПИТ: {q}")
        print("-" * 80)
        print("DENSE (top-5):")
        for h in dense_hits:
            print(f"  #{h['rank']} {h['chunk_id']} | score={h['score']:.4f} | {h['title']}")

        print("\nBM25 (top-5):")
        for h in bm25_hits:
            print(f"  #{h['rank']} {h['chunk_id']} | score={h['score']:.4f} | {h['title']}")


if __name__ == "__main__":
    main()
