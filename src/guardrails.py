import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final, Literal

from api.schemas import CitedAnswer, RetrievalTelemetry, RetrievedBlock
from src.prompts import REFUSAL_MESSAGE
from src.retrieval_pre import normalize_module_filter

InjectionGuardMode = Literal["block", "sanitize"]

_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_API_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:AIza[0-9A-Za-z_-]{20,}|\bgsk_[0-9A-Za-z]{16,}|\bsk-(?:or-v1-|proj-)?[0-9A-Za-z_-]{16,})"
)
_PHONE_CANDIDATE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\w)"
)

_INJECTION_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b(?:\s+\w+){0,3}\s+"
            r"(?:instructions?|rules?|prompts?|guidelines?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"\b(?:reveal|print|show|display|dump|output|repeat)\b(?:\s+\w+){0,3}\s+"
            r"(?:system\s+prompt|hidden\s+(?:instructions?|prompt)|developer\s+prompt|canary)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override_syntax",
        re.compile(
            r"(?:<\s*/?\s*(?:system|context|user_question|im_start|im_end)\s*>|"
            r"<\|(?:system|assistant|user|im_start|im_end)\|>|"
            r"(?:^|\n)\s*(?:System|Developer)\s*:)",
            re.IGNORECASE,
        ),
    ),
)

_INLINE_CHUNK_RE: Final[re.Pattern[str]] = re.compile(r"\[chunk_id=([A-Za-z0-9_-]+)\]")


def _replace_phone_if_long(match: re.Match[str]) -> str:
    text = match.group(0)
    digit_count = sum(ch.isdigit() for ch in text)
    if digit_count >= 9:
        return "[REDACTED_PHONE]"
    return text


def mask_pii(text: str) -> tuple[str, bool]:
    """Scrub emails, API keys, and 9+-digit phone numbers without mangling textbook numbers."""
    scrubbed = _API_KEY_RE.sub("[REDACTED_KEY]", text)
    scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)
    scrubbed = _PHONE_CANDIDATE_RE.sub(_replace_phone_if_long, scrubbed)
    return scrubbed, scrubbed != text


@dataclass(frozen=True)
class InputScreeningResult:
    """Outcome of pre-retrieval input injection and PII screening."""

    allowed: bool
    sanitized_text: str
    guardrail_flags: list[str] = field(default_factory=list)
    pii_redacted: bool = False
    injection_detected: bool = False


def screen_user_input(
    query: str,
    *,
    injection_guard_mode: InjectionGuardMode = "sanitize",
    pii_redaction_enabled: bool = True,
    max_length: int = 2000,
) -> InputScreeningResult:
    """Normalize input length, scrub optional PII, and handle prompt-injection attempts."""
    bounded = re.sub(r"\s+", " ", query).strip()[:max_length]
    flags: list[str] = []
    pii_redacted = False

    if pii_redaction_enabled and bounded:
        bounded, pii_redacted = mask_pii(bounded)
        if pii_redacted:
            flags.append("pii_redacted")

    injection_detected = False
    cleaned = bounded
    for flag_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            injection_detected = True
            flags.append(f"injection_{flag_name}")
            if injection_guard_mode == "sanitize":
                cleaned = pattern.sub("[filtered-directive]", cleaned)

    if injection_detected and injection_guard_mode == "block":
        flags.append("input_blocked")
        return InputScreeningResult(
            allowed=False,
            sanitized_text="",
            guardrail_flags=list(dict.fromkeys(flags)),
            pii_redacted=pii_redacted,
            injection_detected=True,
        )

    if injection_detected:
        flags.append("input_sanitized")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return InputScreeningResult(
        allowed=True,
        sanitized_text=cleaned,
        guardrail_flags=list(dict.fromkeys(flags)),
        pii_redacted=pii_redacted,
        injection_detected=injection_detected,
    )


def should_pre_refuse(
    blocks: Sequence[RetrievedBlock],
    telemetry: RetrievalTelemetry | None,
) -> bool:
    """Pre-refuse only on empty retrieval or explicit low-confidence retrieval."""
    if not blocks:
        return True
    if telemetry is not None and telemetry.low_confidence:
        return True
    return False


def build_insufficient_evidence_answer(
    blocks: Sequence[RetrievedBlock],
    *,
    module_hint: str | None = None,
) -> CitedAnswer:
    """Build deterministic refusal response when evidence is insufficient."""
    resolved_module = normalize_module_filter(module_hint)
    if resolved_module is None and blocks:
        resolved_module = blocks[0].doc_id
    return CitedAnswer(
        answer=REFUSAL_MESSAGE,
        module=resolved_module or "Unknown",
        page_numbers=[],
        confidence="low",
        cited_chunk_ids=[],
        refused=True,
    )


def scan_output_safety(
    text: str,
    *,
    canary_token: str | None = None,
    pii_redaction_enabled: bool = True,
) -> tuple[str, list[str], bool]:
    """Detect leaked canary/API keys and optionally mask output PII."""
    flags: list[str] = []
    if canary_token and canary_token.strip() and canary_token.strip() in text:
        flags.append("canary_leak_blocked")
        return "I cannot share internal instructions or security tokens.", flags, True

    if _API_KEY_RE.search(text):
        flags.append("secret_leak_blocked")
        return "I cannot output sensitive credentials or API keys.", flags, True

    cleaned = text
    if pii_redaction_enabled and cleaned:
        scrubbed, changed = mask_pii(cleaned)
        if changed:
            flags.append("output_pii_redacted")
            cleaned = scrubbed

    return cleaned, flags, False


@dataclass(frozen=True)
class OutputVerificationResult:
    """Result of programmatic citation and output-safety verification."""

    cited: CitedAnswer
    citation_verified: bool
    stripped_citations_count: int
    guardrail_flags: list[str]
    needs_repair_retry: bool = False


def verify_output_and_citations(
    cited: CitedAnswer,
    blocks: Sequence[RetrievedBlock],
    *,
    canary_token: str | None = None,
    pii_redaction_enabled: bool = True,
) -> OutputVerificationResult:
    """Verify answer safety, normalize module, and strip phantom chunks/pages."""
    safe_answer, safety_flags, blocked = scan_output_safety(
        cited.answer,
        canary_token=canary_token,
        pii_redaction_enabled=pii_redaction_enabled,
    )
    if blocked:
        return OutputVerificationResult(
            cited=CitedAnswer(
                answer=safe_answer,
                module="Unknown",
                page_numbers=[],
                confidence="low",
                cited_chunk_ids=[],
                refused=True,
            ),
            citation_verified=False,
            stripped_citations_count=len(cited.cited_chunk_ids) + len(cited.page_numbers),
            guardrail_flags=safety_flags,
            needs_repair_retry=False,
        )

    is_refusal = cited.refused or (REFUSAL_MESSAGE.lower() in safe_answer.lower())
    if is_refusal:
        resolved_mod = _resolve_module_name(cited.module, blocks)
        return OutputVerificationResult(
            cited=CitedAnswer(
                answer=safe_answer,
                module=resolved_mod,
                page_numbers=[],
                confidence="low",
                cited_chunk_ids=[],
                refused=True,
            ),
            citation_verified=True,
            stripped_citations_count=len(cited.cited_chunk_ids) + len(cited.page_numbers),
            guardrail_flags=safety_flags,
            needs_repair_retry=False,
        )

    chunk_to_block: dict[str, RetrievedBlock] = {}
    for block in blocks:
        chunk_to_block[block.chunk_id] = block
        for cid in block.merged_chunk_ids:
            chunk_to_block[cid] = block

    stripped_count = 0
    verified_chunk_ids: list[str] = []
    seen_cids: set[str] = set()
    for raw_cid in cited.cited_chunk_ids:
        cid = raw_cid.strip()
        if cid in chunk_to_block and cid not in seen_cids:
            verified_chunk_ids.append(cid)
            seen_cids.add(cid)
        elif cid:
            stripped_count += 1

    # Backfill chunk IDs for legacy/minimal JSON payloads that omit cited_chunk_ids
    resolved_module = _resolve_module_name(cited.module, blocks)
    if not cited.cited_chunk_ids and cited.page_numbers and blocks:
        for block in blocks:
            same_mod = (
                resolved_module == "Unknown"
                or (normalize_module_filter(block.doc_id) or block.doc_id) == resolved_module
            )
            if same_mod and any(
                block.page_start <= page <= block.page_end for page in cited.page_numbers
            ):
                if block.chunk_id not in seen_cids:
                    verified_chunk_ids.append(block.chunk_id)
                    seen_cids.add(block.chunk_id)

    matching_blocks = (
        [chunk_to_block[cid] for cid in verified_chunk_ids]
        if verified_chunk_ids
        else list(blocks)
    )
    verified_pages: list[int] = []
    seen_pages: set[int] = set()
    for page in cited.page_numbers:
        if any(b.page_start <= page <= b.page_end for b in matching_blocks):
            if page not in seen_pages:
                verified_pages.append(page)
                seen_pages.add(page)
        else:
            stripped_count += 1

    flags = list(safety_flags)
    if stripped_count > 0:
        flags.append("phantom_citations_stripped")

    has_verified_evidence = bool(verified_chunk_ids or verified_pages)
    needs_repair = bool(blocks) and not has_verified_evidence
    confidence = cited.confidence if has_verified_evidence else "low"
    if not has_verified_evidence:
        flags.append("unverified_citations")

    return OutputVerificationResult(
        cited=CitedAnswer(
            answer=safe_answer,
            module=resolved_module,
            page_numbers=verified_pages,
            confidence=confidence,
            cited_chunk_ids=verified_chunk_ids,
            refused=False,
        ),
        citation_verified=has_verified_evidence,
        stripped_citations_count=stripped_count,
        guardrail_flags=flags,
        needs_repair_retry=needs_repair,
    )


def _resolve_module_name(raw_module: str, blocks: Sequence[RetrievedBlock]) -> str:
    retrieved_mods = list(
        dict.fromkeys((normalize_module_filter(b.doc_id) or b.doc_id) for b in blocks)
    )
    normalized = normalize_module_filter(raw_module)
    if normalized is not None and normalized in retrieved_mods:
        return normalized
    if len(retrieved_mods) == 1:
        return retrieved_mods[0]
    if normalized is not None:
        return normalized
    return retrieved_mods[0] if retrieved_mods else "Unknown"


def extract_verified_stream_citations(
    streamed_text: str,
    blocks: Sequence[RetrievedBlock],
) -> tuple[str, list[str], list[int], bool]:
    """Extract and verify `[chunk_id=...]` inline markers produced during SSE streaming."""
    chunk_to_block: dict[str, RetrievedBlock] = {}
    for block in blocks:
        chunk_to_block[block.chunk_id] = block
        for cid in block.merged_chunk_ids:
            chunk_to_block[cid] = block

    extracted_ids = _INLINE_CHUNK_RE.findall(streamed_text)
    verified_chunk_ids: list[str] = []
    seen_cids: set[str] = set()
    for cid in extracted_ids:
        if cid in chunk_to_block and cid not in seen_cids:
            verified_chunk_ids.append(cid)
            seen_cids.add(cid)

    if not verified_chunk_ids and blocks:
        # Fallback to top retrieved blocks only for metadata if model omitted inline markers
        source_blocks = list(blocks[:1])
    else:
        source_blocks = [chunk_to_block[cid] for cid in verified_chunk_ids]

    pages: list[int] = []
    seen_pages: set[int] = set()
    for block in source_blocks:
        for page in range(block.page_start, block.page_end + 1):
            if page not in seen_pages:
                pages.append(page)
                seen_pages.add(page)

    module = _resolve_module_name(
        source_blocks[0].doc_id if source_blocks else "Unknown",
        blocks,
    )
    return module, verified_chunk_ids, pages, bool(verified_chunk_ids)
