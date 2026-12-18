import base64
import hashlib
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pymupdf
from google import genai
from langchain_core.documents import Document
from pydantic import ValidationError

from api.config import Settings, resolve_gemini_api_key
from src.schemas import (
    DEFAULT_PROCESSED_DIR,
    CleanedDocument,
    CleanedPage,
    PageQualityFlags,
    get_snapshot_path,
    load_all_cleaned_documents,
    load_cleaned_document,
    save_cleaned_document,
)

PARSER_VERSION = "2.1.0"
DEFAULT_VISION_MODEL = "gemini-3.5-flash-lite"
DEFAULT_RENDER_DPI = 200
DEFAULT_MAX_REMEDIATION_RETRIES = 4
DEFAULT_RETRY_BASE_SECONDS = 2.0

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
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_RETRYABLE_ERROR_NAMES = {
    "RateLimitError",
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
}


@dataclass(frozen=True)
class _LineRecord:
    text: str
    y0: float
    y1: float
    x0: float
    x1: float
    max_font_size: float
    is_bold: bool
    is_italic: bool


@dataclass(frozen=True)
class _ExtractedPageData:
    pdf_page_number: int
    page_height: float
    page_width: float
    blocks: list[list[_LineRecord]]
    image_count: int
    blank_math_spans: int
    pua_glyph_count: int
    unmapped_pua_count: int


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


def _has_side_by_side_lines(blocks: list[list[_LineRecord]], page_height: float) -> bool:
    """Detect whether a page contains horizontally separated lines sharing a vertical band."""
    body_lines = [
        line
        for blk in blocks
        for line in blk
        if (
            line.y0 > page_height * 0.08
            and line.y1 < page_height * 0.90
            and len(line.text.strip()) > 1
            and not _SECTION_NUMBER_ONLY_RE.fullmatch(line.text.strip())
        )
    ]
    for idx, line_a in enumerate(body_lines):
        for line_b in body_lines[idx + 1 :]:
            y_overlap = min(line_a.y1, line_b.y1) - max(line_a.y0, line_b.y0)
            x_gap = max(line_b.x0 - line_a.x1, line_a.x0 - line_b.x1)
            if y_overlap > 2.0 and x_gap > 10.0:
                return True
    return False


def _merge_table_logical_rows(raw_rows: list[Any]) -> list[list[list[float] | None]]:
    """Collapse vertically merged sub-rows (where column 0 is None) into logical rows."""
    logical_rows: list[list[list[float] | None]] = []
    for row in raw_rows:
        cells = list(row.cells)
        if cells and cells[0] is None and logical_rows:
            prev = logical_rows[-1]
            for col_idx, cell in enumerate(cells):
                if cell is None:
                    continue
                if prev[col_idx] is None:
                    prev[col_idx] = [float(v) for v in cell]
                else:
                    existing = prev[col_idx]
                    assert existing is not None
                    prev[col_idx] = [
                        min(existing[0], float(cell[0])),
                        min(existing[1], float(cell[1])),
                        max(existing[2], float(cell[2])),
                        max(existing[3], float(cell[3])),
                    ]
        else:
            logical_rows.append([[float(v) for v in cell] if cell is not None else None for cell in cells])
    return logical_rows


def _format_markdown_table(raw_page: Any, table: Any) -> list[_LineRecord] | None:
    """Convert a PyMuPDF table into clean Markdown row records preserving word spacing."""
    raw_rows = list(table.rows)
    if len(raw_rows) < 2:
        return None

    populated_rows = sum(1 for row in raw_rows if sum(1 for c in row.cells if c is not None) >= 2)
    if populated_rows < 2:
        return None

    logical_rows = _merge_table_logical_rows(raw_rows)
    if len(logical_rows) < 2:
        return None

    num_cols = max(len(row) for row in logical_rows)
    if num_cols < 2:
        return None

    mu = cast(Any, pymupdf)
    grid: list[list[str]] = []
    for row in logical_rows:
        row_texts: list[str] = []
        for col_idx in range(num_cols):
            bbox = row[col_idx] if col_idx < len(row) else None
            if bbox is None:
                row_texts.append("")
                continue
            words = raw_page.get_text("words", clip=mu.Rect(bbox))
            cell_text = " ".join(str(w[4]) for w in words).strip()
            cell_text = re.sub(r"\s+", " ", cell_text).replace("|", "\\|")
            row_texts.append(cell_text)
        grid.append(row_texts)

    # Shift single-cell header text across empty left spacer columns when body rows align right
    if len(grid) >= 2:
        for col_idx in range(num_cols - 1):
            body_empty = all(not grid[r][col_idx] for r in range(1, len(grid)))
            if body_empty and grid[0][col_idx] and not grid[0][col_idx + 1]:
                grid[0][col_idx + 1] = grid[0][col_idx]
                grid[0][col_idx] = ""

    active_cols = [col_idx for col_idx in range(num_cols) if any(row[col_idx] for row in grid)]
    if len(active_cols) < 2:
        return None

    compact_rows = [[row[col_idx] for col_idx in active_cols] for row in grid]
    header = "| " + " | ".join(compact_rows[0]) + " |"
    divider = "| " + " | ".join("---" for _ in active_cols) + " |"
    md_lines = [header, divider, *("| " + " | ".join(r) + " |" for r in compact_rows[1:] if any(r))]
    if len(md_lines) < 3:
        return None

    bx0, by0, bx1, by1 = (float(v) for v in table.bbox)
    return [
        _LineRecord(
            text=md_line,
            y0=by0,
            y1=by1,
            x0=bx0,
            x1=bx1,
            max_font_size=11.0,
            is_bold=False,
            is_italic=False,
        )
        for md_line in md_lines
    ]


def _rewrite_bordered_tables(
    page: pymupdf.Page,
    blocks: list[list[_LineRecord]],
    page_height: float,
    blank_math_spans: int,
) -> list[list[_LineRecord]]:
    """Detect bordered tables on clean pages and rewrite their cell text in reading order."""
    if blank_math_spans > 0 or not _has_side_by_side_lines(blocks, page_height):
        return blocks

    early_text = " ".join(line.text.lower() for blk in blocks[:6] for line in blk)
    if "table of contents" in early_text or "table of figures" in early_text:
        return blocks

    raw_page = cast(Any, page)
    drawings = raw_page.get_drawings()
    drawing_items = sum(len(d.get("items", [])) for d in drawings)
    if drawing_items < 3 or len(drawings) > 250:
        return blocks

    tabs = raw_page.find_tables(strategy="lines_strict")
    if not tabs or not tabs.tables:
        return blocks

    replaced_tables: list[tuple[tuple[float, float, float, float], list[_LineRecord]]] = []
    for table in tabs.tables:
        md_lines = _format_markdown_table(raw_page, table)
        if md_lines is not None:
            bx0, by0, bx1, by1 = (float(v) for v in table.bbox)
            replaced_tables.append(((bx0, by0, bx1, by1), md_lines))

    if not replaced_tables:
        return blocks

    remaining_blocks: list[list[_LineRecord]] = []
    for blk in blocks:
        kept: list[_LineRecord] = []
        for line in blk:
            cx = (line.x0 + line.x1) / 2.0
            cy = (line.y0 + line.y1) / 2.0
            inside_table = any(
                (bx0 - 2.0 <= cx <= bx1 + 2.0) and (by0 - 2.0 <= cy <= by1 + 2.0)
                for (bx0, by0, bx1, by1), _ in replaced_tables
            )
            if not inside_table:
                kept.append(line)
        if kept:
            remaining_blocks.append(kept)

    for _, md_lines in replaced_tables:
        remaining_blocks.append(md_lines)

    remaining_blocks.sort(key=lambda blk: (round(blk[0].y0, 1), round(blk[0].x0, 1)))
    return remaining_blocks


def _block_bounds(blk: list[_LineRecord]) -> tuple[float, float, float, float]:
    return (
        min(line.x0 for line in blk),
        min(line.y0 for line in blk),
        max(line.x1 for line in blk),
        max(line.y1 for line in blk),
    )


def _reorder_two_column_runs(
    blocks: list[list[_LineRecord]],
    page_width: float,
) -> list[list[_LineRecord]]:
    """Read side-by-side two-column regions column-by-column instead of interleaving rows."""
    if not blocks or page_width <= 0:
        return blocks

    mid_x = page_width * 0.48

    # Unpack blocks that merged left-column and right-column lines into one PyMuPDF block
    normalized_blocks: list[list[_LineRecord]] = []
    for blk in blocks:
        if len(blk) > 1 and not blk[0].text.startswith("| "):
            has_left_line = any(line.x1 <= mid_x + 15.0 for line in blk)
            has_right_line = any(line.x0 >= mid_x - 15.0 for line in blk)
            if has_left_line and has_right_line:
                for line in sorted(blk, key=lambda item: (round(item.y0, 1), round(item.x0, 1))):
                    normalized_blocks.append([line])
                continue
        normalized_blocks.append(blk)

    if len(normalized_blocks) < 4:
        return blocks

    reordered: list[list[_LineRecord]] = []
    run: list[list[_LineRecord]] = []

    def _flush_run() -> None:
        if not run:
            return
        left = [b for b in run if _block_bounds(b)[2] <= mid_x + 15.0]
        right = [b for b in run if _block_bounds(b)[0] >= mid_x - 15.0]
        if len(left) >= 2 and len(right) >= 2 and len(left) + len(right) == len(run):
            left_min_y = min(_block_bounds(b)[1] for b in left)
            left_max_y = max(_block_bounds(b)[3] for b in left)
            right_min_y = min(_block_bounds(b)[1] for b in right)
            right_max_y = max(_block_bounds(b)[3] for b in right)

            # Separate leading/trailing blocks outside the opposite column's vertical span
            overlap_top = max(left_min_y, right_min_y) - 4.0
            overlap_bottom = min(left_max_y, right_max_y) + 4.0
            leading: list[list[_LineRecord]] = []
            trailing: list[list[_LineRecord]] = []
            core_left: list[list[_LineRecord]] = []
            core_right: list[list[_LineRecord]] = []

            for b in run:
                _, by0, bx1, by1 = _block_bounds(b)
                if by1 < overlap_top:
                    leading.append(b)
                elif by0 > overlap_bottom:
                    trailing.append(b)
                elif bx1 <= mid_x + 15.0:
                    core_left.append(b)
                else:
                    core_right.append(b)

            if len(core_left) >= 2 and len(core_right) >= 2:
                left_x0_span = max(_block_bounds(b)[0] for b in core_left) - min(
                    _block_bounds(b)[0] for b in core_left
                )
                right_x0_span = max(_block_bounds(b)[0] for b in core_right) - min(
                    _block_bounds(b)[0] for b in core_right
                )
                # Reject 3+ column layouts where two columns fall on one side of mid_x
                if overlap_bottom > overlap_top and left_x0_span < 75.0 and right_x0_span < 75.0:
                    reordered.extend(leading)
                    reordered.extend(core_left)
                    reordered.extend(core_right)
                    reordered.extend(trailing)
                    run.clear()
                    return
        reordered.extend(run)
        run.clear()

    for blk in normalized_blocks:
        bx0, _, bx1, _ = _block_bounds(blk)
        is_table_blk = bool(blk) and blk[0].text.startswith("| ")
        is_left = not is_table_blk and bx1 <= mid_x + 15.0
        is_right = not is_table_blk and bx0 >= mid_x - 15.0
        if is_left ^ is_right:
            run.append(blk)
        else:
            _flush_run()
            reordered.append(blk)

    _flush_run()
    return reordered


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
                    x1=float(bbox[2]),
                    max_font_size=max_size,
                    is_bold=is_bold,
                    is_italic=is_italic,
                )
            )
        if blk_lines:
            parsed_blocks.append(blk_lines)

    page_height = float(getattr(page.rect, "height", 842.0))
    parsed_blocks = _rewrite_bordered_tables(page, parsed_blocks, page_height, blank_math_spans)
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
                x1=best_target.x1,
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

        is_table_row = prev_last.text.startswith("| ") and curr_first.text.startswith("| ")
        is_table_boundary = prev_last.text.startswith("| ") != curr_first.text.startswith("| ")
        is_soft_wrap = (
            not is_table_row
            and not is_table_boundary
            and -2.0 <= gap <= line_height * 0.85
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

    pages_raw: list[_ExtractedPageData] = []
    with cast(Any, pymupdf).open(pdf_path) as pdf_doc:
        for page_index, page in enumerate(pdf_doc, start=1):
            blocks, image_count, blank_math_spans, pua_glyph_count, unmapped_pua_count = (
                _extract_page_lines_and_metrics(page)
            )
            pages_raw.append(
                _ExtractedPageData(
                    pdf_page_number=page_index,
                    page_height=float(getattr(page.rect, "height", 842.0)),
                    page_width=float(getattr(page.rect, "width", 595.0)),
                    blocks=blocks,
                    image_count=image_count,
                    blank_math_spans=blank_math_spans,
                    pua_glyph_count=pua_glyph_count,
                    unmapped_pua_count=unmapped_pua_count,
                )
            )

    repeating_margins = _detect_repeating_margin_signatures(
        [(item.page_height, item.blocks) for item in pages_raw]
    )
    tracker = _SectionTracker()
    cleaned_pages: list[CleanedPage] = []

    for item in pages_raw:
        printed_page_number, body_blocks = _extract_printed_page_and_strip_margins(
            item.blocks,
            page_height=item.page_height,
            repeating_margins=repeating_margins,
        )
        body_blocks = _merge_split_section_numbers(body_blocks)
        body_blocks = _reorder_two_column_runs(body_blocks, page_width=item.page_width)
        section_path = tracker.update_for_page(body_blocks)

        raw_text = _blocks_to_raw_text(body_blocks)
        content = clean_text(raw_text)
        char_count = len(content)

        needs_remediation = (
            item.blank_math_spans > 0
            or item.unmapped_pua_count > 0
            or (char_count < _LOW_CHAR_REMEDIATION_THRESHOLD and item.image_count > 0)
        )

        cleaned_pages.append(
            CleanedPage(
                pdf_page_number=item.pdf_page_number,
                printed_page_number=printed_page_number,
                section_path=section_path,
                content=content,
                flags=PageQualityFlags(
                    char_count=char_count,
                    image_count=item.image_count,
                    blank_math_spans=item.blank_math_spans,
                    pua_glyph_count=item.pua_glyph_count,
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


def render_page_png_bytes(page: pymupdf.Page, dpi: int = DEFAULT_RENDER_DPI) -> bytes:
    """Render a PyMuPDF page to PNG bytes at the specified DPI."""
    pixmap = cast(Any, page).get_pixmap(dpi=dpi)
    return bytes(pixmap.tobytes("png"))


def _create_genai_client(
    api_key: str | None = None,
    settings: Settings | None = None,
) -> genai.Client:
    return genai.Client(api_key=resolve_gemini_api_key(api_key=api_key, settings=settings))


def _is_retryable_gemini_error(exc: Exception) -> bool:
    if type(exc).__name__ in _RETRYABLE_ERROR_NAMES:
        return True
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and val in _RETRYABLE_STATUS_CODES:
            return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("429", "rate limit", "resource_exhausted", "temporarily unavailable", "503")
    )


def _extract_interaction_text(interaction: Any) -> str:
    text = getattr(interaction, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    fallback = getattr(interaction, "text", None)
    if isinstance(fallback, str) and fallback.strip():
        return fallback.strip()
    raise ValueError("Gemini Vision response did not contain output text.")


def _build_remediation_prompt(page: CleanedPage, module: str) -> str:
    section = " > ".join(page.section_path) if page.section_path else "N/A"
    return (
        f"You are transcribing page {page.pdf_page_number} of an Ethiopian university freshman "
        f"textbook module ({module}, section: {section}).\n"
        "Native PDF extraction failed on equations, math symbols, or diagram labels on this page.\n"
        "Transcribe ALL content visible in the page image into clean, accurate Markdown:\n"
        "- Convert every mathematical formula, fraction, vector, subscript, superscript, and Greek "
        "symbol accurately into LaTeX ($...$ inline, $$...$$ display equations).\n"
        "- Preserve headings, numbered items, bullet lists, and tables in Markdown.\n"
        "- For any embedded diagram, figure, or circuit, include a concise searchable description "
        "in `[Figure Description: ...]` right below its caption or location.\n"
        "- Omit running page headers/footers and standalone page numbers.\n"
        "- Output ONLY the cleaned Markdown transcription with no preamble.\n\n"
        f"Reference native text (may have blank math gaps or corrupted glyphs):\n{page.content}"
    )


def _build_diagram_caption_prompt(page: CleanedPage, module: str) -> str:
    section = " > ".join(page.section_path) if page.section_path else "N/A"
    return (
        f"Inspect page {page.pdf_page_number} of the freshman textbook module ({module}, "
        f"section: {section}).\n"
        "The body prose on this page is already extracted cleanly. Provide concise, accurate "
        "Markdown descriptions ONLY for any figures, diagrams, graphs, or illustrations visible "
        "on the page (include figure labels if shown and any key values/equations inside diagrams).\n"
        "If there are no meaningful educational diagrams (only decorative logos/borders), reply "
        "with NONE."
    )


def _call_vision_with_retry(
    client: Any,
    *,
    model: str,
    prompt: str,
    png_bytes: bytes,
    max_retries: int = DEFAULT_MAX_REMEDIATION_RETRIES,
    retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    encoded_image = base64.b64encode(png_bytes).decode("utf-8")
    for attempt in range(max_retries + 1):
        try:
            interaction = client.interactions.create(
                model=model,
                input=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "image",
                        "data": encoded_image,
                        "mime_type": "image/png",
                    },
                ],
                store=False,
            )
            return _extract_interaction_text(interaction)
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable_gemini_error(exc):
                raise
            delay = retry_base_seconds * (2**attempt)
            sleep_fn(delay)
    raise RuntimeError("Unreachable retry loop exit.")


def remediate_document(
    document: CleanedDocument,
    pdf_path: Path,
    *,
    output_dir: Path | None = DEFAULT_PROCESSED_DIR,
    caption_diagrams: bool = False,
    client: Any | None = None,
    api_key: str | None = None,
    model: str | None = None,
    settings: Settings | None = None,
    dpi: int = DEFAULT_RENDER_DPI,
    max_retries: int = DEFAULT_MAX_REMEDIATION_RETRIES,
    retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> CleanedDocument:
    """Remediate flagged pages (and optionally caption images) with per-page checkpointing."""
    target_indices = [
        idx
        for idx, page in enumerate(document.pages)
        if page.source_mode != "remediated"
        and (page.flags.needs_remediation or (caption_diagrams and page.flags.image_count > 0))
    ]
    if not target_indices:
        return document

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found for remediation: {pdf_path}")

    resolved_client = client if client is not None else _create_genai_client(api_key=api_key, settings=settings)
    resolved_model = model or (settings.gemini_model if settings is not None else DEFAULT_VISION_MODEL)
    pages = list(document.pages)

    with cast(Any, pymupdf).open(pdf_path) as pdf_doc:
        for idx in target_indices:
            page = pages[idx]
            pdf_page = pdf_doc[page.pdf_page_number - 1]
            png_bytes = render_page_png_bytes(pdf_page, dpi=dpi)

            if page.flags.needs_remediation:
                prompt = _build_remediation_prompt(page, document.module)
                raw_vision = _call_vision_with_retry(
                    resolved_client,
                    model=resolved_model,
                    prompt=prompt,
                    png_bytes=png_bytes,
                    max_retries=max_retries,
                    retry_base_seconds=retry_base_seconds,
                    sleep_fn=sleep_fn,
                )
                new_content = clean_text(raw_vision)
                updated_flags = page.flags.model_copy(
                    update={
                        "char_count": len(new_content),
                        "needs_remediation": False,
                    }
                )
            else:
                prompt = _build_diagram_caption_prompt(page, document.module)
                raw_caption = _call_vision_with_retry(
                    resolved_client,
                    model=resolved_model,
                    prompt=prompt,
                    png_bytes=png_bytes,
                    max_retries=max_retries,
                    retry_base_seconds=retry_base_seconds,
                    sleep_fn=sleep_fn,
                )
                cleaned_caption = clean_text(raw_caption)
                if cleaned_caption and cleaned_caption.upper() != "NONE":
                    prefix = f"{page.content}\n\n" if page.content else ""
                    new_content = f"{prefix}[Diagram Descriptions]\n{cleaned_caption}"
                else:
                    new_content = page.content
                updated_flags = page.flags.model_copy(update={"char_count": len(new_content)})

            pages[idx] = page.model_copy(
                update={
                    "content": new_content,
                    "flags": updated_flags,
                    "source_mode": "remediated",
                }
            )
            document = document.model_copy(update={"pages": list(pages)})
            if output_dir is not None:
                save_cleaned_document(document, output_dir=output_dir)

    return document


def _load_cached_snapshot(
    pdf_path: Path,
    processed_dir: Path,
    parser_version: str = PARSER_VERSION,
) -> CleanedDocument | None:
    """Return cached CleanedDocument if snapshot exists and matches (doc_hash, parser_version)."""
    try:
        snapshot_path = get_snapshot_path(pdf_path.stem, output_dir=processed_dir)
    except ValueError:
        return None

    if not snapshot_path.is_file():
        return None

    try:
        cached = load_cleaned_document(snapshot_path)
    except (OSError, ValidationError, ValueError):
        return None

    current_hash = compute_doc_hash(pdf_path)
    if (
        cached.doc_hash == current_hash
        and cached.parser_version == parser_version
        and cached.file_name == pdf_path.name
    ):
        return cached
    return None


def process_and_save_pdf(
    pdf_path: Path,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
    parser_version: str = PARSER_VERSION,
    *,
    remediate: bool = False,
    caption_diagrams: bool = False,
    force_reparse: bool = False,
    client: Any | None = None,
    api_key: str | None = None,
    model: str | None = None,
    settings: Settings | None = None,
    dpi: int = DEFAULT_RENDER_DPI,
    max_retries: int = DEFAULT_MAX_REMEDIATION_RETRIES,
    retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[CleanedDocument, Path]:
    """Load cached snapshot or parse PDF, optionally remediate pages, and save snapshot."""
    cached = (
        None
        if force_reparse
        else _load_cached_snapshot(pdf_path, processed_dir=output_dir, parser_version=parser_version)
    )
    if cached is not None:
        document = cached
        snapshot_path = get_snapshot_path(document.module, output_dir=output_dir)
    else:
        document = parse_pdf(pdf_path, parser_version=parser_version)
        snapshot_path = save_cleaned_document(document, output_dir=output_dir)

    if remediate:
        document = remediate_document(
            document,
            pdf_path,
            output_dir=output_dir,
            caption_diagrams=caption_diagrams,
            client=client,
            api_key=api_key,
            model=model,
            settings=settings,
            dpi=dpi,
            max_retries=max_retries,
            retry_base_seconds=retry_base_seconds,
            sleep_fn=sleep_fn,
        )

    return document, snapshot_path


def process_all_textbooks(
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    parser_version: str = PARSER_VERSION,
    *,
    remediate: bool = False,
    caption_diagrams: bool = False,
    force_reparse: bool = False,
    client: Any | None = None,
    api_key: str | None = None,
    model: str | None = None,
    settings: Settings | None = None,
) -> list[tuple[CleanedDocument, Path]]:
    """Process all PDF textbooks in raw_dir and persist snapshots in processed_dir."""
    results: list[tuple[CleanedDocument, Path]] = []
    for pdf_path in sorted(raw_dir.glob("*.pdf")):
        document, snapshot_path = process_and_save_pdf(
            pdf_path,
            output_dir=processed_dir,
            parser_version=parser_version,
            remediate=remediate,
            caption_diagrams=caption_diagrams,
            force_reparse=force_reparse,
            client=client,
            api_key=api_key,
            model=model,
            settings=settings,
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


def load_or_parse_pdf(
    pdf_path: Path,
    processed_dir: Path | None = DEFAULT_PROCESSED_DIR,
    parser_version: str = PARSER_VERSION,
) -> CleanedDocument:
    """Return a valid cached CleanedDocument snapshot or parse pdf_path natively."""
    if processed_dir is not None:
        cached = _load_cached_snapshot(
            pdf_path,
            processed_dir=processed_dir,
            parser_version=parser_version,
        )
        if cached is not None:
            return cached
    return parse_pdf(pdf_path, parser_version=parser_version)


def load_single_pdf(
    pdf_path: Path,
    processed_dir: Path | None = DEFAULT_PROCESSED_DIR,
    parser_version: str = PARSER_VERSION,
) -> list[Document]:
    """Load cleaned LangChain Documents from a valid snapshot cache or parse the PDF."""
    return to_langchain_documents(
        load_or_parse_pdf(
            pdf_path,
            processed_dir=processed_dir,
            parser_version=parser_version,
        )
    )


def load_all_textbooks(
    data_dir: Path,
    processed_dir: Path | None = DEFAULT_PROCESSED_DIR,
    parser_version: str = PARSER_VERSION,
) -> list[Document]:
    """Load cleaned LangChain Documents for all textbooks, using valid cached snapshots."""
    all_docs: list[Document] = []
    pdf_files = sorted(data_dir.glob("*.pdf"))

    if pdf_files:
        for pdf_path in pdf_files:
            docs = load_single_pdf(
                pdf_path,
                processed_dir=processed_dir,
                parser_version=parser_version,
            )
            all_docs.extend(docs)
            print(f"Loaded {len(docs)} pages from {pdf_path.name}")
    elif processed_dir is not None:
        for cleaned_doc in load_all_cleaned_documents(processed_dir):
            docs = to_langchain_documents(cleaned_doc)
            all_docs.extend(docs)
            print(f"Loaded {len(docs)} pages from cached snapshot {cleaned_doc.file_name}")

    print(f"Total pages loaded across all modules: {len(all_docs)}")
    return all_docs


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Parse and optionally remediate textbook PDFs.")
    parser.add_argument(
        "--remediate",
        action="store_true",
        help="Run Gemini Vision remediation on pages flagged with needs_remediation=True.",
    )
    parser.add_argument(
        "--caption-diagrams",
        action="store_true",
        help="Also generate searchable Vision descriptions for clean pages containing images.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-parsing raw PDFs even if matching snapshots exist.",
    )
    args = parser.parse_args()

    processed = process_all_textbooks(
        remediate=args.remediate,
        caption_diagrams=args.caption_diagrams,
        force_reparse=args.force,
    )
    for doc, snap_path in processed:
        flagged = len(doc.remediation_page_numbers)
        print(
            f"Saved {snap_path}: {doc.page_count} pages, "
            f"needs_remediation={flagged}, hash={doc.doc_hash[:12]}..."
        )
