import argparse
import json
from pathlib import Path
from typing import Any

from src.lab4_search.cli import run_rag_pipeline
from src.lab4_search.contract import is_refusal_response

GOLD_SET_PATH = Path("tests/gold-set.jsonl")
RETRIEVAL_MODE = "hybrid"
OUTPUT_JSON_PATH = Path("reports/eval_hybrid.json")


def evaluate_gold_set(
    top_k: int = 5,
    rrf_k: int = 60,
    max_context_chunks: int = 5,
) -> dict[str, Any]:
    records = [
        json.loads(line)
        for line in GOLD_SET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    recall_scores: list[float] = []
    valid_citation_flags: list[int] = []
    negative_refusal_flags: list[int] = []
    per_query_results: list[dict[str, Any]] = []

    for row in records:
        qid = row["id"]
        qtype = row.get("type", "simple")
        query = row["query"]
        gold_ids = set(row.get("relevant_chunk_id", []))

        payload = run_rag_pipeline(
            query=query,
            mode=RETRIEVAL_MODE,
            top_k=top_k,
            rrf_k=rrf_k,
            max_context_chunks=max_context_chunks,
        )

        ret_chunks = payload["retrieval"]["retrieved_chunks"][:top_k]
        retrieved_ids = [c["chunk_id"] for c in ret_chunks if c.get("chunk_id")]
        retrieved_set = set(retrieved_ids)

        gen = payload["generation"]
        answer: str = gen["answer"]
        val: dict[str, Any] = gen["validation"]

        if qtype == "negative" or len(gold_ids) == 0:
            refused = int(is_refusal_response(answer))
            negative_refusal_flags.append(refused)
            per_query_results.append({
                "id": qid,
                "type": "negative",
                "query": query,
                "refused": bool(refused),
                "contract_status": gen["status"],
                "answer": answer,
            })
        else:
            hits = len(gold_ids.intersection(retrieved_set))
            recall = hits / len(gold_ids)
            recall_scores.append(recall)

            has_cited_sources = len(gen.get("cited_sources", [])) > 0
            contract_ok = bool(
                val.get("is_valid")
                and val.get("status") == "ok"
                and has_cited_sources
            )
            valid_citation_flags.append(int(contract_ok))

            per_query_results.append({
                "id": qid,
                "type": qtype,
                "query": query,
                "recall_at_k": round(recall, 4),
                "gold_chunks": sorted(gold_ids),
                "retrieved_chunks": retrieved_ids,
                "contract_valid": contract_ok,
                "contract_status": gen["status"],
                "attempts": gen["attempts"],
                "cited_sources": gen.get("cited_sources", []),
                "validation_reason": val.get("reason"),
            })

    mean_recall = (
        sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    )
    valid_citation_rate = (
        sum(valid_citation_flags) / len(valid_citation_flags)
        if valid_citation_flags
        else 0.0
    )
    negative_refusal_rate = (
        sum(negative_refusal_flags) / len(negative_refusal_flags)
        if negative_refusal_flags
        else 0.0
    )

    summary = {
        "mode": RETRIEVAL_MODE,
        "top_k": top_k,
        "total_queries": len(records),
        "positive_queries": len(recall_scores),
        "negative_queries": len(negative_refusal_flags),
        f"recall_at_{top_k}": round(mean_recall, 4),
        "valid_citation_rate": round(valid_citation_rate, 4),
        "negative_refusal_rate": round(negative_refusal_rate, 4),
    }

    print("=" * 72)
    print(f"MODE: {RETRIEVAL_MODE} | TOP-K: {top_k} | QUERIES: {len(records)}")
    print("-" * 72)
    print(f"Recall@{top_k} (retriever):           {mean_recall:.2%}")
    print(f"Valid citations rate (Lab 4):    {valid_citation_rate:.2%}")
    print(f"Negative refusal rate:           {negative_refusal_rate:.2%}")
    print("=" * 72)

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON_PATH.write_text(
        json.dumps(
            {"summary": summary, "results": per_query_results},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Збережено звіт у: {OUTPUT_JSON_PATH}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Оцінювання RAG-системи на золотому наборі.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--top-k", type=int, default=5, help="K для Recall@K")
    parser.add_argument("--rrf-k", type=int, default=60, help="Константа RRF")
    parser.add_argument(
        "--max-context-chunks",
        type=int,
        default=5,
        choices=[3, 4, 5],
        help="Кількість чанків у генераторі",
    )
    args = parser.parse_args()

    evaluate_gold_set(
        top_k=args.top_k,
        rrf_k=args.rrf_k,
        max_context_chunks=args.max_context_chunks,
    )


if __name__ == "__main__":
    main()
