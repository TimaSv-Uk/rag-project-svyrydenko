import re

from src.lab4_search.cli import run_rag_pipeline
from src.lab4_search.contract import is_refusal_response


def _extract_answer(query: str, mode: str = "hybrid", top_k: int = 5) -> str:
    payload = run_rag_pipeline(query=query, mode=mode, top_k=top_k)
    return payload["generation"]["answer"]


def _token_jaccard(text_a: str, text_b: str) -> float:
    tokens_a = set(re.findall(r"[a-z0-9']+", text_a.lower()))
    tokens_b = set(re.findall(r"[a-z0-9']+", text_b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


# 1. Minimum Functionality Test (MFT-1): простий факт про Нобелівську премію Тоні Моррісон
def test_mft_toni_morrison_nobel_year() -> None:
    payload = run_rag_pipeline(
        query="In what year did Toni Morrison win the Nobel Prize in Literature?",
        mode="hybrid",
        top_k=5,
    )
    answer = payload["generation"]["answer"]
    assert not is_refusal_response(answer), f"Unexpected refusal: {answer}"
    assert "1993" in answer, f"Expected '1993' in answer, got: {answer}"
    assert len(payload["generation"]["cited_sources"]) >= 1, "Expected at least one valid citation"


# 2. Minimum Functionality Test (MFT-2): простий факт про роман Carrie Стівена Кінга
def test_mft_stephen_king_carrie() -> None:
    answer = _extract_answer(
        "Which Stephen King novel is about a telekinetic girl at her high school prom?"
    )
    assert not is_refusal_response(answer), f"Unexpected refusal: {answer}"
    assert "carrie" in answer.lower(), f"Expected 'Carrie' in answer, got: {answer}"


# 3. Invariance Test (INV-1): перефразування запиту про Fahrenheit 451
def test_inv_bradbury_fahrenheit_paraphrase() -> None:
    q1 = "What is Ray Bradbury's Fahrenheit 451 about?"
    q2 = "Summarize the central plot and theme of Ray Bradbury's novel Fahrenheit 451."

    ans1 = _extract_answer(q1)
    ans2 = _extract_answer(q2)

    assert not is_refusal_response(ans1) and not is_refusal_response(ans2)
    assert ("montag" in ans1.lower() or "burn" in ans1.lower() or "book" in ans1.lower())
    assert ("montag" in ans2.lower() or "burn" in ans2.lower() or "book" in ans2.lower())
    assert _token_jaccard(ans1, ans2) >= 0.20, f"Low lexical overlap between paraphrases: {ans1} | {ans2}"


# 4. Invariance Test (INV-2): перефразування запиту про Iceberg Theory Хемінгуея
def test_inv_hemingway_iceberg_paraphrase() -> None:
    q1 = "What is Hemingway's Iceberg Theory of writing?"
    q2 = "Explain Ernest Hemingway's minimalist omission approach known as the iceberg theory."

    ans1 = _extract_answer(q1)
    ans2 = _extract_answer(q2)

    assert not is_refusal_response(ans1) and not is_refusal_response(ans2)
    assert _token_jaccard(ans1, ans2) >= 0.15


# 5. Directional Expectation Test (DIR-1): заміна автора/теми змінює цільовий твір у відповіді
def test_dir_author_swap_changes_novel() -> None:
    q_steinbeck = "Which novel by John Steinbeck depicts the Great Depression and migrant struggle?"
    q_fitzgerald = "Which novel by F. Scott Fitzgerald portrays the American Dream through Jay Gatsby?"

    ans_steinbeck = _extract_answer(q_steinbeck).lower()
    ans_fitzgerald = _extract_answer(q_fitzgerald).lower()

    assert "grapes of wrath" in ans_steinbeck
    assert "gatsby" in ans_fitzgerald
    assert "grapes of wrath" not in ans_fitzgerald

# NOTE: to run use
# uv run pytest tests/test_behavioral.py -v -s
