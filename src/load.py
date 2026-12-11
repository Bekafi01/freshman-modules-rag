import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pymupdf
from langchain_core.documents import Document

from src.schemas import (
    DEFAULT_PROCESSED_DIR,
    CleanedDocument,
    CleanedPage,
    PageQualityFlags,
    save_cleaned_document,
)

PARSER_VERSION = "2.0.0"

_MATH_FONT_TOKENS = (
    "math",
    "mt extra",
    "cmr",
    "cmsy",
    "cmmi",
    "cmex",
    "msam",
    "msbm",
    "euclid",
)

_PUA_BULLET_REPLACEMENTS: dict[int, str] = {
    0xF0A7: "•",
    0xF0B7: "•",
    0xF0D8: "➢",
    0xF0FC: "✓",
    0xF076: "❖",
    0xF0E0: "→",
    0xF0AA: "•",
    0xF097: "•",
}

_ROMAN_NUMERAL_RE = re.compile(r"^(?:[ivxlcdm]{1,6})$", re.IGNORECASE)
_ARABIC_PAGE_RE = re.compile(r"^(?:Page\s+)?(\d{1,4})$", re.IGNORECASE)
_TRAILING_PAGE_RE = re.compile(r"(?:^|\s)Page\s+(\d{1,4})\s*$|\)\s+(\d{1,4})\s*$")

_CHAPTER_UNIT_RE = re.compile(
    r"^(?:CHAPTER|Chapter|UNIT|Unit)\s+"
    r"(?:\d+|One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Eleven|Twelve|[IVXLCDM]+)"
    r"(?:\s*[:.\-]\s*.*)?$",
    re.IGNORECASE,
)
_CHAPTER_PROSE_REJECT_RE = re.compile(
    r"^(?:Chapter|Unit)\s+(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?:is|was|will|are|were|has|have|discusses|deals|covers|presents|focuses)\b",
    re.IGNORECASE,
)
_LESSON_RE = re.compile(r"^Lesson\s+\d+\s*[:.\-]\s*\S.*$", re.IGNORECASE)
_SECTION_NUMBER_ONLY_RE = re.compile(r"^\d+(?:\.\d+)+\.?$")
_NUMBERED_SECTION_RE = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+([A-Z\"'(\[].*)$")
_FRONTMATTER_HEADINGS = {
    "module overview",
    "module preface",
    "table of contents",
    "table of figures",
    "acknowledgement",
    "acknowledgements",
    "course introduction",
    "course objectives",
    "organization of the module",
    "references",
    "reference books",
}
_SUBTITLE_SKIP = {
    "unit objectives",
    "unit starters",
    "chapter overview",
    "chapter objectives",
    "introduction",
}

_LOW_CHAR_REMEDIATION_THRESHOLD = 100


@dataclass(frozen=True)
class _LineRecord:
    text: str
    y0: float
    y1: float
    x0: float
    max_font_size: float
    is_bold: bool
    is_italic: bool


def _is_pua_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0xE000 <= cp <= 0xF8FF)
        or (0xF0000 <= cp <= 0xFFFFD)
        or (0x100000 <= cp <= 0x10FFFD)
    )


def _is_math_font(font_name: str) -> bool:
    lowered = font_name.lower()
    return any(token in lowered for token in _MATH_FONT_TOKENS)


def _is_bold_span(span: dict[str, Any]) -> bool:
    flags = int(span.get("flags", 0))
    font = str(span.get("font", "")).lower()
    return bool(flags & 16) or "bold" in font


def _is_italic_span(span: dict[str, Any]) -> bool:
    flags = int(span.get("flags", 0))
    font = str(span.get("font", "")).lower()
    return bool(flags & 2) or "italic" in font or "oblique" in font


def compute_doc_hash(pdf_path: Path) -> str:
    """Compute the lowercase SHA-256 hex digest of a PDF file."""
    with pdf_path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def clean_text(text: str) -> str:
    """Normalize extracted page text by fixing PUA bullets, line wraps, and whitespace."""
    cleaned = text.translate(_PUA_BULLET_REPLACEMENTS)
    cleaned = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", cleaned)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n\s*\n+", "\n\n", cleaned)
    return cleaned.strip()


def _extract_page_lines_and_metrics(
    page: pymupdf.Page,
) -> tuple[list[list[_LineRecord]], int, int, int, int]:
    """Extract visually ordered block lines and raw span quality metrics for a page."""
    raw_page = cast(Any, page)
    page_dict = cast(dict[str, Any], raw_page.get_text("dict"))
    raw_blocks: list[dict[str, Any]] = page_dict.get("blocks", [])

    dict_image_count = sum(1 for blk in raw_blocks if blk.get("type") == 1)
    image_count = max(len(raw_page.get_images(full=False)), dict_image_count)

    blank_math_spans = 0
    pua_glyph_count = 0
    unmapped_pua_count = 0

    text_blocks = [blk for blk in raw_blocks if blk.get("type") == 0]
    text_blocks.sort(key=lambda blk: (round(float(blk["bbox"][1]), 1), round(float(blk["bbox"][0]), 1)))

    parsed_blocks: list[list[_LineRecord]] = []
    for blk in text_blocks:
        blk_lines: list[_LineRecord] = []
        for line in blk.get("lines", []):
            spans: list[dict[str, Any]] = line.get("spans", [])
            parts: list[str] = []
            max_size = 0.0
            non_empty_spans: list[dict[str, Any]] = []

            for span in spans:
                span_text = str(span.get("text", ""))
                font_name = str(span.get("font", ""))
                if _is_math_font(font_name) and not span_text.strip():
                    blank_math_spans += 1
                for ch in span_text:
                    if _is_pua_char(ch):
                        pua_glyph_count += 1
                        if ord(ch) not in _PUA_BULLET_REPLACEMENTS:
                            unmapped_pua_count += 1
                parts.append(span_text)
                if span_text.strip():
                    non_empty_spans.append(span)
                    max_size = max(max_size, float(span.get("size", 0.0)))

            raw_line = "".join(parts).strip()
            if not raw_line:
                continue

            bbox = line.get("bbox", blk["bbox"])
            is_bold = bool(non_empty_spans) and all(_is_bold_span(s) for s in non_empty_spans)
            is_italic = bool(non_empty_spans) and all(_is_italic_span(s) for s in non_empty_spans)
            blk_lines.append(
                _LineRecord(
                    text=raw_line,
                    y0=float(bbox[1]),
                    y1=float(bbox[3]),
                    x0=float(bbox[0]),
                    max_font_size=max_size,
                    is_bold=is_bold,
                    is_italic=is_italic,
                )
            )
        if blk_lines:
            parsed_blocks.append(blk_lines)

    return parsed_blocks, image_count, blank_math_spans, pua_glyph_count, unmapped_pua_count


def _normalize_margin_signature(line_text: str) -> str:
    stripped = re.sub(r"\s+", " ", line_text).strip()
    stripped = re.sub(r"\bPage\s+\d{1,4}\b", "", stripped, flags=re.IGNORECASE).strip()
    stripped = re.sub(r"\s+\d{1,4}$", "", stripped).strip()
    return stripped


def _detect_repeating_margin_signatures(
    pages_blocks: list[tuple[float, list[list[_LineRecord]]]],
) -> set[str]:
    """Identify recurring header/footer text appearing across multiple pages."""
    if len(pages_blocks) < 3:
        return set()

    counts: Counter[str] = Counter()
    for page_height, blocks in pages_blocks:
        seen_on_page: set[str] = set()
        for blk in blocks:
            for line in blk:
                if line.y0 >= page_height * 0.90 or line.y1 <= page_height * 0.10:
                    sig = _normalize_margin_signature(line.text)
                    if sig and len(sig) > 3 and not sig.isdigit():
                        seen_on_page.add(sig)
        counts.update(seen_on_page)

    min_pages = max(3, len(pages_blocks) // 10)
    return {sig for sig, count in counts.items() if count >= min_pages}


def _match_page_number_token(text: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return None
    arabic = _ARABIC_PAGE_RE.fullmatch(cleaned)
    if arabic:
        return arabic.group(1)
    if _ROMAN_NUMERAL_RE.fullmatch(cleaned):
        return cleaned.lower()
    trailing = _TRAILING_PAGE_RE.search(cleaned)
    if trailing:
        return trailing.group(1) or trailing.group(2)
    return None


def _extract_printed_page_and_strip_margins(
    blocks: list[list[_LineRecord]],
    page_height: float,
    repeating_margins: set[str],
) -> tuple[str | None, list[list[_LineRecord]]]:
    """Extract printed page number from outer margins and strip header/footer lines."""
    footer_candidates: list[str] = []
    header_candidates: list[str] = []
    cleaned_blocks: list[list[_LineRecord]] = []

    for blk in blocks:
        kept_lines: list[_LineRecord] = []
        for line in blk:
            in_footer = line.y0 >= page_height * 0.90
            in_header = line.y1 <= page_height * 0.08
            in_margin = in_footer or in_header
            in_repeating_zone = line.y0 >= page_height * 0.90 or line.y1 <= page_height * 0.10

            token = _match_page_number_token(line.text) if in_margin else None
            if token is not None:
                if in_footer:
                    footer_candidates.append(token)
                else:
                    header_candidates.append(token)
                continue

            if in_repeating_zone and _normalize_margin_signature(line.text) in repeating_margins:
                continue

            kept_lines.append(line)

        if kept_lines:
            cleaned_blocks.append(kept_lines)

    printed = (
        footer_candidates[-1]
        if footer_candidates
        else (header_candidates[0] if header_candidates else None)
    )
    return printed, cleaned_blocks


def _merge_split_section_numbers(blocks: list[list[_LineRecord]]) -> list[list[_LineRecord]]:
    """Merge standalone section numbers (e.g. '3.3.') with same-row heading text."""
    # Flatten lines with (blk_idx, line_idx) coordinates so split number lines can merge across blocks
    indexed: list[tuple[int, int, _LineRecord]] = [
        (b_idx, l_idx, line)
        for b_idx, blk in enumerate(blocks)
        for l_idx, line in enumerate(blk)
    ]
    removed: set[tuple[int, int]] = set()
    replaced: dict[tuple[int, int], _LineRecord] = {}

    for b_idx, l_idx, num_line in indexed:
        if (b_idx, l_idx) in removed:
            continue
        if not _SECTION_NUMBER_ONLY_RE.fullmatch(num_line.text.strip()):
            continue

        best_key: tuple[int, int] | None = None
        best_target: _LineRecord | None = None
        best_dx = float("inf")
        for cb_idx, cl_idx, cand_line in indexed:
            if (cb_idx, cl_idx) == (b_idx, l_idx) or (cb_idx, cl_idx) in removed:
                continue
            if (
                abs(cand_line.y0 - num_line.y0) <= 5.0
                and cand_line.x0 > num_line.x0
                and not _SECTION_NUMBER_ONLY_RE.fullmatch(cand_line.text.strip())
            ):
                dx = cand_line.x0 - num_line.x0
                if dx < best_dx:
                    best_dx = dx
                    best_key = (cb_idx, cl_idx)
                    best_target = cand_line

        if best_key is not None and best_target is not None:
            replaced[best_key] = _LineRecord(
                text=f"{num_line.text.strip()} {best_target.text.strip()}",
                y0=min(num_line.y0, best_target.y0),
                y1=max(num_line.y1, best_target.y1),
                x0=num_line.x0,
                max_font_size=max(num_line.max_font_size, best_target.max_font_size),
                is_bold=num_line.is_bold or best_target.is_bold,
                is_italic=num_line.is_italic or best_target.is_italic,
            )
            removed.add((b_idx, l_idx))

    rebuilt: list[list[_LineRecord]] = []
    for b_idx, blk in enumerate(blocks):
        new_blk = [
            replaced.get((b_idx, l_idx), line)
            for l_idx, line in enumerate(blk)
            if (b_idx, l_idx) not in removed
        ]
        if new_blk:
            rebuilt.append(new_blk)

    rebuilt.sort(key=lambda blk: (round(blk[0].y0, 1), round(blk[0].x0, 1)))
    return rebuilt


class _SectionTracker:
    """Tracks hierarchical section_path breadcrumbs sequentially across textbook pages."""

    def __init__(self) -> None:
        self._stack: list[tuple[int, str]] = []

    def _push(self, level: int, heading: str) -> None:
        self._stack = [(lvl, title) for lvl, title in self._stack if lvl < level]
        self._stack.append((level, heading))

    def _current_path(self) -> list[str]:
        return [title for _, title in self._stack]

    def update_for_page(self, blocks: list[list[_LineRecord]]) -> list[str]:
        flat_lines = [line for blk in blocks for line in blk]
        if not flat_lines:
            return self._current_path()

        # Skip TOC / Table of Figures / Organization pages from polluting active section headings
        early_text = " ".join(line.text.lower() for line in flat_lines[:6])
        for special in ("table of contents", "table of figures", "organization of the module"):
            if special in early_text:
                title = next(
                    (line.text for line in flat_lines[:6] if special in line.text.lower()),
                    special.title(),
                )
                self._stack = [(0, re.sub(r"\s+", " ", title).strip())]
                return self._current_path()

        idx = 0
        while idx < len(flat_lines):
            line = flat_lines[idx]
            text = re.sub(r"\s+", " ", line.text).strip()
            idx += 1

            if not text or len(text) > 110 or "...." in text or "…." in text:
                continue

            lower = text.lower().rstrip(":")
            if lower in _FRONTMATTER_HEADINGS and (not self._stack or lower.startswith("reference")):
                self._stack = [(0, text.rstrip(":"))]
                continue

            if _CHAPTER_UNIT_RE.fullmatch(text) and not _CHAPTER_PROSE_REJECT_RE.match(text):
                if line.is_bold or line.max_font_size >= 13.0:
                    heading = text
                    prev_line = line
                    while idx < len(flat_lines):
                        nxt = flat_lines[idx]
                        nxt_text = re.sub(r"\s+", " ", nxt.text).strip()
                        nxt_lower = nxt_text.lower().rstrip(":")
                        if (
                            not nxt_text
                            or len(nxt_text) > 90
                            or nxt_lower in _SUBTITLE_SKIP
                            or _NUMBERED_SECTION_RE.match(nxt_text)
                            or _LESSON_RE.match(nxt_text)
                            or _CHAPTER_UNIT_RE.fullmatch(nxt_text)
                        ):
                            break
                        same_heading_style = (
                            abs(nxt.max_font_size - prev_line.max_font_size) <= 0.5
                            and (nxt.is_bold == prev_line.is_bold)
                            and (nxt.max_font_size >= 13.0 or nxt.is_bold)
                        )
                        first_subtitle_line = ":" not in heading and (
                            nxt.is_bold or nxt.max_font_size >= 13.0 or nxt_text.isupper()
                        )
                        if not (same_heading_style or first_subtitle_line):
                            break
                        sep = " " if ":" in heading else ": "
                        heading = f"{heading}{sep}{nxt_text}"
                        prev_line = nxt
                        idx += 1
                    self._push(0, heading)
                    continue

            if _LESSON_RE.fullmatch(text) and (line.is_bold or line.max_font_size >= 12.5):
                self._push(1, text)
                continue

            sec_match = _NUMBERED_SECTION_RE.fullmatch(text)
            if sec_match:
                num_prefix = sec_match.group(1)
                if text.endswith(("?", ",", ";", "=")):
                    continue
                if not (line.is_bold or line.is_italic or line.max_font_size >= 12.0):
                    continue
                if text.endswith(".") and len(text.split()) > 9:
                    continue
                level = max(2, len(num_prefix.split(".")))
                self._push(level, text)

        return self._current_path()


def _starts_with_bullet_or_list(text: str) -> bool:
    stripped = text.translate(_PUA_BULLET_REPLACEMENTS).lstrip()
    return stripped.startswith(("•", "➢", "✓", "❖", "→", "-", "*")) or bool(
        re.match(r"^(?:\d+\.|[A-Z]\.|[ivx]+\.)\s+", stripped)
    )


def _blocks_to_raw_text(blocks: list[list[_LineRecord]]) -> str:
    """Join visually ordered blocks while preserving real paragraphs over soft line wraps."""
    if not blocks:
        return ""

    parts: list[str] = ["\n".join(line.text for line in blocks[0])]
    for prev_blk, curr_blk in zip(blocks, blocks[1:], strict=False):
        prev_last = prev_blk[-1]
        curr_first = curr_blk[0]
        gap = curr_first.y0 - prev_last.y1
        line_height = max(prev_last.y1 - prev_last.y0, curr_first.y1 - curr_first.y0, 8.0)

        is_soft_wrap = (
            -2.0 <= gap <= line_height * 0.85
            and not _starts_with_bullet_or_list(curr_first.text)
            and not prev_last.is_bold
            and not curr_first.is_bold
            and abs(curr_first.max_font_size - prev_last.max_font_size) <= 1.0
        )
        separator = "\n" if is_soft_wrap else "\n\n"
        parts.append(separator + "\n".join(line.text for line in curr_blk))

    return "".join(parts)


def parse_pdf(pdf_path: Path, parser_version: str = PARSER_VERSION) -> CleanedDocument:
    """Parse a raw PDF textbook into a validated CleanedDocument contract."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    doc_hash = compute_doc_hash(pdf_path)
    module = pdf_path.stem

    pages_raw: list[tuple[int, float, list[list[_LineRecord]], int, int, int, int]] = []
    with cast(Any, pymupdf).open(pdf_path) as pdf_doc:
        for page_index, page in enumerate(pdf_doc, start=1):
            blocks, image_count, blank_math_spans, pua_glyph_count, unmapped_pua_count = (
                _extract_page_lines_and_metrics(page)
            )
            pages_raw.append(
                (
                    page_index,
                    float(page.rect.height),
                    blocks,
                    image_count,
                    blank_math_spans,
                    pua_glyph_count,
                    unmapped_pua_count,
                )
            )

    repeating_margins = _detect_repeating_margin_signatures(
        [(height, blocks) for _, height, blocks, *_ in pages_raw]
    )
    tracker = _SectionTracker()
    cleaned_pages: list[CleanedPage] = []

    for (
        pdf_page_number,
        page_height,
        blocks,
        image_count,
        blank_math_spans,
        pua_glyph_count,
        unmapped_pua_count,
    ) in pages_raw:
        printed_page_number, body_blocks = _extract_printed_page_and_strip_margins(
            blocks,
            page_height=page_height,
            repeating_margins=repeating_margins,
        )
        body_blocks = _merge_split_section_numbers(body_blocks)
        section_path = tracker.update_for_page(body_blocks)

        raw_text = _blocks_to_raw_text(body_blocks)
        content = clean_text(raw_text)
        char_count = len(content)

        needs_remediation = (
            blank_math_spans > 0
            or unmapped_pua_count > 0
            or (char_count < _LOW_CHAR_REMEDIATION_THRESHOLD and image_count > 0)
        )

        cleaned_pages.append(
            CleanedPage(
                pdf_page_number=pdf_page_number,
                printed_page_number=printed_page_number,
                section_path=section_path,
                content=content,
                flags=PageQualityFlags(
                    char_count=char_count,
                    image_count=image_count,
                    blank_math_spans=blank_math_spans,
                    pua_glyph_count=pua_glyph_count,
                    needs_remediation=needs_remediation,
                ),
                source_mode="native",
            )
        )

    return CleanedDocument(
        module=module,
        file_name=pdf_path.name,
        doc_hash=doc_hash,
        parser_version=parser_version,
        pages=cleaned_pages,
    )


def process_and_save_pdf(
    pdf_path: Path,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
    parser_version: str = PARSER_VERSION,
) -> tuple[CleanedDocument, Path]:
    """Parse a PDF textbook and persist its CleanedDocument snapshot to output_dir."""
    document = parse_pdf(pdf_path, parser_version=parser_version)
    snapshot_path = save_cleaned_document(document, output_dir=output_dir)
    return document, snapshot_path


def process_all_textbooks(
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    parser_version: str = PARSER_VERSION,
) -> list[tuple[CleanedDocument, Path]]:
    """Parse all PDF textbooks in raw_dir and persist snapshots in processed_dir."""
    results: list[tuple[CleanedDocument, Path]] = []
    for pdf_path in sorted(raw_dir.glob("*.pdf")):
        document, snapshot_path = process_and_save_pdf(
            pdf_path,
            output_dir=processed_dir,
            parser_version=parser_version,
        )
        results.append((document, snapshot_path))
    return results


def to_langchain_documents(document: CleanedDocument) -> list[Document]:
    """Convert a CleanedDocument into LangChain Document pages for downstream chunking."""
    docs: list[Document] = []
    for page in document.pages:
        docs.append(
            Document(
                page_content=page.content,
                metadata={
                    "module": document.module,
                    "file_name": document.file_name,
                    "doc_hash": document.doc_hash,
                    "parser_version": document.parser_version,
                    "page": page.pdf_page_number - 1,
                    "page_number": page.pdf_page_number,
                    "printed_page_number": page.printed_page_number,
                    "section_path": page.section_path,
                    "source_mode": page.source_mode,
                    "needs_remediation": page.flags.needs_remediation,
                },
            )
        )
    return docs


def load_single_pdf(pdf_path: Path) -> list[Document]:
    """Backward-compatible helper returning cleaned LangChain Documents for one PDF."""
    return to_langchain_documents(parse_pdf(pdf_path))


def load_all_textbooks(data_dir: Path) -> list[Document]:
    """Backward-compatible helper returning cleaned LangChain Documents for all PDFs."""
    all_docs: list[Document] = []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        docs = load_single_pdf(pdf_path)
        all_docs.extend(docs)
        print(f"Loaded {len(docs)} pages from {pdf_path.name}")
    print(f"Total pages loaded across all modules: {len(all_docs)}")
    return all_docs


if __name__ == "__main__":
    processed = process_all_textbooks()
    for doc, snap_path in processed:
        flagged = len(doc.remediation_page_numbers)
        print(
            f"Saved {snap_path}: {doc.page_count} pages, "
            f"needs_remediation={flagged}, hash={doc.doc_hash[:12]}..."
        )
