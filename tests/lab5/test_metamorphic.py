from src.lab4_search.cli import run_rag_pipeline

PARAPHRASE_PAIRS: list[tuple[str, str, str, list[str]]] = [
    (
        "e01",
        "What is the main theme of John Steinbeck's The Grapes of Wrath?",
        "Describe the central themes of John Steinbeck's novel The Grapes of Wrath.",
        ["15825_c0007", "15825_c0008", "15825_c0040"],
    ),
    (
        "e08",
        "Which novel by F. Scott Fitzgerald portrays the American Dream through Jay Gatsby?",
        "In what book does F. Scott Fitzgerald examine the American Dream via Jay Gatsby?",
        ["12505972_c0016", "12505972_c0047"],
    ),
    (
        "e10",
        "What is the Cthulhu Mythos created by H. P. Lovecraft?",
        "Explain H. P. Lovecraft's fictional universe known as the Cthulhu Mythos.",
        ["13509_c0015", "13509_c0035", "13509_c0000"],
    ),
    (
        "e13",
        "What is Toni Morrison's novel Beloved about?",
        "Give an overview of the plot and themes in Toni Morrison's Beloved.",
        ["43165_c0010", "43165_c0011"],
    ),
    (
        "e20",
        "What is The Wheel of Time series by Robert Jordan?",
        "Describe Robert Jordan's epic fantasy book series The Wheel of Time.",
        ["26370_c0000", "26370_c0007"],
    ),
]


def _jaccard(set_a: set[str], set_b: set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _cited_chunk_ids(payload: dict) -> set[str]:
    return {
        src["chunk_id"]
        for src in payload["generation"].get("cited_sources", [])
        if src.get("chunk_id")
    }


def _retrieved_chunk_ids(payload: dict, top_k: int = 5) -> set[str]:
    return {
        ch["chunk_id"]
        for ch in payload["retrieval"]["retrieved_chunks"][:top_k]
        if ch.get("chunk_id")
    }


# MR-1: Інваріантність Recall@5 до перефразування запитів
def test_mr1_recall_at_5_paraphrase_invariance() -> None:
    diffs: list[float] = []
    exact_matches = 0

    print("\n[MR-1] Recall@5 paraphrase invariance:")
    for qid, q_orig, q_para, gold_ids in PARAPHRASE_PAIRS:
        gold_set = set(gold_ids)
        rec_orig = len(gold_set & _retrieved_chunk_ids(run_rag_pipeline(q_orig, top_k=5), 5)) / len(gold_set)
        rec_para = len(gold_set & _retrieved_chunk_ids(run_rag_pipeline(q_para, top_k=5), 5)) / len(gold_set)
        diff = abs(rec_orig - rec_para)
        diffs.append(diff)
        if diff == 0.0:
            exact_matches += 1
        print(f"  {qid}: orig={rec_orig:.4f}, para={rec_para:.4f}, |delta|={diff:.4f}")

    mean_diff = sum(diffs) / len(diffs)
    invariance_rate = exact_matches / len(PARAPHRASE_PAIRS)
    print(f"  Mean |delta Recall@5| = {mean_diff:.4f} | Exact invariance = {invariance_rate:.2%}")

    assert mean_diff <= 0.25, f"Recall@5 drifted too much across paraphrases: mean |delta|={mean_diff:.4f}"


# MR-2: Перетин множин цитованих чанків між парами перефразованих запитів
def test_mr2_cited_chunks_overlap() -> None:
    jaccards: list[float] = []
    non_empty_overlaps = 0

    print("\n[MR-2] Cited chunk_id overlap (Jaccard) across paraphrases:")
    for qid, q_orig, q_para, _ in PARAPHRASE_PAIRS:
        cit_orig = _cited_chunk_ids(run_rag_pipeline(q_orig, top_k=5))
        cit_para = _cited_chunk_ids(run_rag_pipeline(q_para, top_k=5))
        jac = _jaccard(cit_orig, cit_para)
        jaccards.append(jac)
        if cit_orig & cit_para:
            non_empty_overlaps += 1
        print(
            f"  {qid}: cited_orig={sorted(cit_orig)}, cited_para={sorted(cit_para)}, "
            f"intersection={sorted(cit_orig & cit_para)}, jaccard={jac:.4f}"
        )

    mean_jaccard = sum(jaccards) / len(jaccards)
    overlap_rate = non_empty_overlaps / len(PARAPHRASE_PAIRS)
    print(f"  Mean Cited Jaccard = {mean_jaccard:.4f} | Pairs with >=1 shared citation = {overlap_rate:.2%}")

    assert overlap_rate >= 0.40, f"Too few pairs share cited chunks: {overlap_rate:.2%}"


# MR-3: Перетин множин топ-5 знайдених чанків ретривера між перефразованими запитами
def test_mr3_retrieved_chunks_overlap() -> None:
    jaccards: list[float] = []

    print("\n[MR-3] Retrieved top-5 chunk_id overlap (Jaccard) across paraphrases:")
    for qid, q_orig, q_para, _ in PARAPHRASE_PAIRS:
        ret_orig = _retrieved_chunk_ids(run_rag_pipeline(q_orig, top_k=5), 5)
        ret_para = _retrieved_chunk_ids(run_rag_pipeline(q_para, top_k=5), 5)
        jac = _jaccard(ret_orig, ret_para)
        jaccards.append(jac)
        print(f"  {qid}: jaccard={jac:.4f} (shared={len(ret_orig & ret_para)}/5)")

    mean_jaccard = sum(jaccards) / len(jaccards)
    print(f"  Mean Retrieved Top-5 Jaccard = {mean_jaccard:.4f}")

    assert mean_jaccard >= 0.35, f"Retriever top-5 overlap too low: {mean_jaccard:.4f}"
