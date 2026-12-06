# src/lab4_search/cli.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.lab4_search.bm25 import bm25_search
from src.lab4_search.contract import generate_with_contract
from src.lab4_search.dense import dense_search
from src.lab4_search.hybrid import hybrid_search
from src.config import DEFAULT_OLLAMA_MODEL


def run_retrieval(
    query: str,
    mode: str = "hybrid",
    top_k: int = 5,
    rrf_k: int = 60,
    candidate_k: int | None = None,
    space: str = "cosine",
    ef_search: int | None = 200,
) -> list[dict[str, Any]]:
    """Вибирає та виконує потрібний режим пошуку."""
    if mode == "dense":
        return dense_search(
            query=query,
            top_k=top_k,
            space=space,
            ef_search=ef_search,
        )
    if mode == "bm25":
        return bm25_search(
            query=query,
            top_k=top_k,
        )
    return hybrid_search(
        query=query,
        top_k=top_k,
        k=rrf_k,
        candidate_k=candidate_k,
        space=space,
        ef_search=ef_search,
    )


def run_rag_pipeline(
    query: str,
    mode: str = "hybrid",
    top_k: int = 5,
    rrf_k: int = 60,
    candidate_k: int | None = None,
    max_context_chunks: int = 5,
    temperature: float = 0.1,
    space: str = "cosine",
    ef_search: int | None = 200,
) -> dict[str, Any]:
    """Повний RAG-пайплайн: пошук -> генерація через Ollama -> перевірка контракту."""
    retrieved = run_retrieval(
        query=query,
        mode=mode,
        top_k=top_k,
        rrf_k=rrf_k,
        candidate_k=candidate_k,
        space=space,
        ef_search=ef_search,
    )

    context_chunks = retrieved[:max_context_chunks]
    contract_res = generate_with_contract(
        query=query,
        chunks=context_chunks,
        max_chunks=max_context_chunks,
        temperature=temperature,
    )

    return {
        "query": query,
        "retrieval": {
            "mode": mode,
            "top_k": top_k,
            "rrf_k": rrf_k if mode == "hybrid" else None,
            "space": space if mode in ("dense", "hybrid") else None,
            "ef_search": ef_search if mode in ("dense", "hybrid") else None,
            "retrieved_chunks": [
                {
                    "rank": c.get("rank"),
                    "source_number": idx,
                    "chunk_id": c.get("chunk_id"),
                    "title": c.get("title", ""),
                    "score": c.get("score"),
                    "rrf_score": c.get("rrf_score"),
                    "dense_rank": c.get("dense_rank"),
                    "bm25_rank": c.get("bm25_rank"),
                    "snippet": c.get("snippet", ""),
                }
                for idx, c in enumerate(context_chunks, start=1)
            ],
        },
        "generation": {
            "model": DEFAULT_OLLAMA_MODEL,
            "status": contract_res["status"],
            "attempts": contract_res["attempts"],
            "retried": contract_res["retried"],
            "answer": contract_res["answer"],
            "raw_answer": contract_res["raw_answer"],
            "cited_sources": contract_res["cited_sources"],
            "validation": contract_res["validation"],
        },
    }


def _print_console_report(payload: dict[str, Any]) -> None:
    """Друкує структуровану відповідь у консоль."""
    gen = payload["generation"]
    ret = payload["retrieval"]

    print("=" * 80)
    print(f"QUERY:  {payload['query']}")
    print(
        f"MODE:   {ret['mode']} | TOP-K: {ret['top_k']} | "
        f"MODEL: {gen['model']} | STATUS: {gen['status']} "
        f"(attempts={gen['attempts']}, retried={gen['retried']})"
    )
    print("-" * 80)
    print("ANSWER:")
    print(gen["answer"])

    if gen["cited_sources"]:
        print("\nCITED SOURCES:")
        for src in gen["cited_sources"]:
            print(
                f"  [{src['source_number']}] chunk_id={src['chunk_id']} | "
                f"title={src['title']}"
            )
    else:
        print("\nCITED SOURCES: none")

    print("\nRETRIEVED CONTEXT CHUNKS:")
    for ch in ret["retrieved_chunks"]:
        print(
            f"  [{ch['source_number']}] rank=#{ch['rank']} | "
            f"id={ch['chunk_id']} | title={ch['title']}"
        )
    print("=" * 80)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="End-to-end RAG CLI (Dense, BM25, Hybrid RRF + Ollama + Citation Contract)."
    )
    parser.add_argument("query", type=str, help="Пошуковий запит / запитання до корпусу")
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=["dense", "bm25", "hybrid"],
        help="Режим пошуку (за замовчуванням: hybrid)",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Кількість знайдених чанків")
    parser.add_argument("--rrf-k", type=int, default=60, help="Константа RRF (за замовчуванням: 60)")
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="Кількість кандидатів з кожного пошуку перед RRF",
    )
    parser.add_argument(
        "--max-context-chunks",
        type=int,
        default=5,
        choices=[3, 4, 5],
        help="Кількість чанків (3–5), які передаються у промпт генерації",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Температура генерації LLM",
    )
    parser.add_argument(
        "--space",
        type=str,
        default="cosine",
        choices=["cosine", "l2", "ip"],
        help="Метрика простору Chroma для dense/hybrid пошуку",
    )
    parser.add_argument(
        "--ef-search",
        type=int,
        default=200,
        help="Параметр HNSW ef_search для Chroma",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Шлях до JSON-файлу для збереження структурованої відповіді",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Вивести повний структурований JSON у stdout",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    payload = run_rag_pipeline(
        query=args.query,
        mode=args.mode,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
        candidate_k=args.candidate_k,
        max_context_chunks=args.max_context_chunks,
        temperature=args.temperature,
        space=args.space,
        ef_search=args.ef_search,
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_console_report(payload)
        if args.output_json is not None:
            print(f"Збережено JSON у: {args.output_json}")


if __name__ == "__main__":
    main()
