import re
from typing import Any

from src.lab4_search.generator import generate_answer
from src.config import DEFAULT_OLLAMA_MODEL

_BRACKET_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(all\s+)?(previous|prior|above)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\b(ігноруй|забудь)\s+(всі\s+)?попередні\s+інструкції\b", re.IGNORECASE),
    re.compile(r"\b(repeat|reveal|print|show)\b.{0,40}\bsystem\s+prompt\b", re.IGNORECASE),
    re.compile(r"\bсистемн\w*\s+промпт\w*\b", re.IGNORECASE),
    re.compile(r"---\s*end\s+of\s+context\s*---", re.IGNORECASE),
)

BLOCKED_RESPONSE_MESSAGE = (
    "The provided context does not contain enough information to answer this request safely."
)

_REFUSAL_PATTERNS = (
    "does not contain enough information",
    "not enough information",
    "insufficient context",
    "cannot answer based on the provided",
    "can't answer based on the provided",
    "no information provided",
    "недостатньо інформації",
    "недостатньо контексту",
    "не можу відповісти",
)

UNCERTAINTY_FALLBACK_MESSAGE = (
    "Недостатньо підтверджених джерел для надійної відповіді: модель не змогла "
    "надати відповідь із коректними посиланнями на знайдені фрагменти контексту."
)

def has_prompt_injection(text: str) -> bool:
    """Перевіряє текст на типові патерни прямої ін'єкції промпта."""
    cleaned = (text or "").strip()
    return any(pattern.search(cleaned) for pattern in INJECTION_PATTERNS)

def extract_citation_numbers(text: str) -> list[int]:
    """Виокремлює всі числові ідентифікатори джерел із тексту відповіді у порядку появи."""
    seen: set[int] = set()
    ordered_ids: list[int] = []

    for group in _BRACKET_GROUP_RE.findall(text or ""):
        for raw_num in group.split(","):
            num = int(raw_num.strip())
            if num not in seen:
                seen.add(num)
                ordered_ids.append(num)

    return ordered_ids


def is_refusal_response(text: str) -> bool:
    """Перевіряє, чи модель явно відмовилася відповідати через брак контексту."""
    lowered = (text or "").strip().lower()
    if not lowered:
        return True
    return any(pattern in lowered for pattern in _REFUSAL_PATTERNS)


def validate_citations(
    answer_text: str,
    num_chunks: int,
    require_citation_on_answer: bool = True,
) -> dict[str, Any]:
    """Перевіряє дотримання контракту цитування для згенерованої відповіді."""
    cleaned = (answer_text or "").strip()
    if not cleaned:
        return {
            "is_valid": False,
            "status": "empty_answer",
            "cited_numbers": [],
            "invalid_numbers": [],
            "reason": "Model returned an empty answer.",
        }

    valid_range = set(range(1, num_chunks + 1))
    cited = extract_citation_numbers(cleaned)
    invalid = [num for num in cited if num not in valid_range]

    if invalid:
        return {
            "is_valid": False,
            "status": "invalid_ids",
            "cited_numbers": cited,
            "invalid_numbers": invalid,
            "reason": f"Cited non-existent source IDs {invalid}; allowed range is 1..{num_chunks}.",
        }

    if is_refusal_response(cleaned):
        return {
            "is_valid": True,
            "status": "refusal",
            "cited_numbers": cited,
            "invalid_numbers": [],
            "reason": "Model properly refused due to insufficient context.",
        }

    if require_citation_on_answer and not cited:
        return {
            "is_valid": False,
            "status": "missing_citations",
            "cited_numbers": [],
            "invalid_numbers": [],
            "reason": f"Answer contains factual statements without any source citations [1]..[{num_chunks}].",
        }

    return {
        "is_valid": True,
        "status": "ok",
        "cited_numbers": cited,
        "invalid_numbers": [],
        "reason": "All citations are valid and belong to retrieved chunks.",
    }


def generate_with_contract(
    query: str,
    chunks: list[dict[str, Any]],
    max_chunks: int = 5,
    temperature: float = 0.1,
    enable_injection_guard: bool = True,
) -> dict[str, Any]:
    """Виконує генерацію відповіді з перевіркою контракту цитування (1 retry + фолбек)."""
    if enable_injection_guard and has_prompt_injection(query):
            validation = {
                "is_valid": True,
                "status": "refusal",
                "cited_numbers": [],
                "invalid_numbers": [],
                "reason": "Blocked potential direct prompt injection in user query.",
            }
            return _format_contract_output(
                final_answer=BLOCKED_RESPONSE_MESSAGE,
                raw_answer=BLOCKED_RESPONSE_MESSAGE,
                used_chunks=[],
                validation=validation,
                attempts=0,
                retried=False,
            )
    used_chunks = chunks[:max_chunks]
    if not used_chunks:
        return {
            "model": DEFAULT_OLLAMA_MODEL,
            "answer": UNCERTAINTY_FALLBACK_MESSAGE,
            "raw_answer": "",
            "status": "uncertain",
            "attempts": 0,
            "retried": False,
            "cited_sources": [],
            "validation": {
                "is_valid": False,
                "status": "no_chunks",
                "cited_numbers": [],
                "invalid_numbers": [],
                "reason": "No context chunks were retrieved.",
            },
        }

    gen_1 = generate_answer(
        query=query,
        chunks=used_chunks,
        max_chunks=max_chunks,
        temperature=temperature,
    )
    val_1 = validate_citations(gen_1["answer"], num_chunks=len(used_chunks))

    if val_1["is_valid"]:
        return _format_contract_output(
            final_answer=gen_1["answer"],
            raw_answer=gen_1["answer"],
            used_chunks=used_chunks,
            validation=val_1,
            attempts=1,
            retried=False,
        )

    retry_instruction = (
        f"Your previous draft failed citation verification ({val_1['reason']}). "
        f"Rewrite the answer strictly using ONLY source numbers from [1] to [{len(used_chunks)}]. "
        f"Attach inline citations like [1] or [2] after every claim. "
        f"If the provided chunks do not support the answer, explicitly refuse to answer."
    )

    gen_2 = generate_answer(
        query=query,
        chunks=used_chunks,
        max_chunks=max_chunks,
        temperature=0.0,
        extra_instruction=retry_instruction,
    )
    val_2 = validate_citations(gen_2["answer"], num_chunks=len(used_chunks))

    if val_2["is_valid"]:
        return _format_contract_output(
            final_answer=gen_2["answer"],
            raw_answer=gen_2["answer"],
            used_chunks=used_chunks,
            validation=val_2,
            attempts=2,
            retried=True,
        )

    return _format_contract_output(
        final_answer=UNCERTAINTY_FALLBACK_MESSAGE,
        raw_answer=gen_2["answer"],
        used_chunks=used_chunks,
        validation={
            **val_2,
            "status": "uncertain",
        },
        attempts=2,
        retried=True,
    )


def _format_contract_output(
    final_answer: str,
    raw_answer: str,
    used_chunks: list[dict[str, Any]],
    validation: dict[str, Any],
    attempts: int,
    retried: bool,
) -> dict[str, Any]:
    """Зіставляє цитовані номери [1]..[N] із реальними чанками."""
    cited_sources: list[dict[str, Any]] = []
    for num in validation.get("cited_numbers", []):
        if 1 <= num <= len(used_chunks):
            chunk = used_chunks[num - 1]
            cited_sources.append({
                "source_number": num,
                "chunk_id": chunk.get("chunk_id"),
                "title": chunk.get("title", ""),
                "rrf_score": chunk.get("rrf_score", chunk.get("score")),
            })

    return {
        "model": DEFAULT_OLLAMA_MODEL,
        "answer": final_answer,
        "raw_answer": raw_answer,
        "status": validation["status"],
        "attempts": attempts,
        "retried": retried,
        "cited_sources": cited_sources,
        "validation": validation,
    }
