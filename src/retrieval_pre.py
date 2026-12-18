import re
from typing import Final, Literal, Protocol, runtime_checkable

from src.schemas import BlockType

CANONICAL_MODULES: tuple[str, ...] = (
    "emerging_technologies",
    "history",
    "logic",
    "physics",
)

VALID_BLOCK_TYPES: tuple[BlockType, ...] = (
    "prose",
    "table",
    "math",
    "code",
    "list",
    "mixed",
)

_MODULE_ALIAS_MAP: Final[dict[str, str]] = {
    "emerging_technologies": "emerging_technologies",
    "emerging_technology": "emerging_technologies",
    "emerging_tech": "emerging_technologies",
    "emtech": "emerging_technologies",
    "history": "history",
    "history_of_ethiopia": "history",
    "history_of_ethiopia_and_the_horn": "history",
    "ethiopian_history": "history",
    "logic": "logic",
    "logic_and_critical_thinking": "logic",
    "critical_thinking": "logic",
    "physics": "physics",
    "general_physics": "physics",
}

_EXPLICIT_MODULE_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "emerging_technologies",
        re.compile(
            r"\b(?:emerging[- ]technolog(?:y|ies)|in\s+(?:the\s+)?emerging[- ]tech|"
            r"emerging[- ]tech\s+(?:module|course|textbook|book))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "history",
        re.compile(
            r"\b(?:history\s+(?:module|course|textbook|book)|"
            r"history\s+of\s+ethiopia(?:\s+and\s+the\s+horn)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "logic",
        re.compile(
            r"\b(?:logic\s+(?:module|course|textbook|book)|"
            r"logic\s+and\s+critical\s+thinking)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "physics",
        re.compile(
            r"\b(?:physics\s+(?:module|course|textbook|book)|general\s+physics)\b",
            re.IGNORECASE,
        ),
    ),
)

_UNICODE_PUNCT_TRANSLATION: Final[dict[int, str]] = str.maketrans(
    {
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2212": "-",  # minus sign
        "\u2018": "'",  # left single curly quote
        "\u2019": "'",  # right single curly quote
        "\u201c": '"',  # left double curly quote
        "\u201d": '"',  # right double curly quote
    }
)

_STOPWORDS_AND_QUESTION_WORDS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "about",
        "am",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "compare",
        "could",
        "define",
        "describe",
        "did",
        "discuss",
        "do",
        "does",
        "for",
        "from",
        "give",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "into",
        "is",
        "it",
        "its",
        "list",
        "me",
        "of",
        "on",
        "or",
        "please",
        "should",
        "tell",
        "that",
        "the",
        "these",
        "this",
        "those",
        "to",
        "us",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "with",
        "would",
    }
)

QueryEnhancementMode = Literal["none", "gated_multi_query"]


def normalize_query(query: str) -> str:
    """Trim outer space, collapse internal whitespace, and normalize unicode dashes/quotes."""
    translated = query.translate(_UNICODE_PUNCT_TRANSLATION)
    return re.sub(r"\s+", " ", translated).strip()


def normalize_module_filter(module: str | None) -> str | None:
    """Normalize display/alias module filters to canonical `doc_id` keys."""
    if module is None:
        return None
    cleaned = normalize_query(module).lower()
    if not cleaned:
        return None
    key = re.sub(r"[\s_-]+", "_", cleaned).strip("_")
    if not key:
        return None
    return _MODULE_ALIAS_MAP.get(key, key)


def detect_explicit_module(query: str) -> str | None:
    """Conservatively detect an unambiguous course/module reference in `query`."""
    normalized = normalize_query(query)
    if not normalized:
        return None
    matches: list[str] = []
    for canonical, pattern in _EXPLICIT_MODULE_PATTERNS:
        if pattern.search(normalized):
            matches.append(canonical)
    if len(matches) == 1:
        return matches[0]
    return None


def validate_block_type_filter(block_type: str | None) -> BlockType | None:
    """Validate optional `block_type` filter against `BlockType` literals."""
    if block_type is None:
        return None
    cleaned = block_type.strip().lower()
    if not cleaned:
        return None
    for candidate in VALID_BLOCK_TYPES:
        if cleaned == candidate:
            return candidate
    raise ValueError(
        f"Unsupported block_type '{block_type}'. Expected one of: {', '.join(VALID_BLOCK_TYPES)}."
    )


def build_relaxed_or_tsquery(query: str) -> str | None:
    """Build a safe OR `to_tsquery` expression from normalized alphanumeric terms."""
    normalized = normalize_query(query)
    raw_tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9]+", normalized)]
    if not raw_tokens:
        return None
    filtered = [tok for tok in raw_tokens if tok not in _STOPWORDS_AND_QUESTION_WORDS]
    chosen = filtered if filtered else raw_tokens
    deduped = list(dict.fromkeys(chosen))
    return " | ".join(deduped) if deduped else None


@runtime_checkable
class QueryEnhancerProtocol(Protocol):
    """Hook for optional query expansion without paying LLM latency on the default path."""

    async def enhance(
        self,
        query: str,
        *,
        mode: QueryEnhancementMode = "none",
    ) -> list[str]: ...


class NoOpQueryEnhancer:
    """Zero-latency default query enhancer returning only the normalized input query."""

    async def enhance(
        self,
        query: str,
        *,
        mode: QueryEnhancementMode = "none",
    ) -> list[str]:
        _ = mode
        return [query]
