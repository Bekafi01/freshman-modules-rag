import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import tiktoken
from langchain_core.documents import Document

from src.schemas import (
    CHUNKER_VERSION,
    DEFAULT_PROCESSED_DIR,
    BlockType,
    ChunkingStats,
    ChunkRecord,
    ChunkSourceMode,
    CleanedDocument,
    CleanedPage,
    PageQualityFlags,
    SourceMode,
    compute_text_sha256,
    derive_chunk_id,
    load_all_cleaned_documents,
)

TARGET_CHUNK_TOKENS = 600
MIN_CHUNK_TOKENS = 80
MAX_CONTENT_TOKENS = 750
MAX_SEARCH_TOKENS = 900

_TOC_SECTION_TITLES = {"table of contents", "table of figures"}
_DOT_LEADER_RE = re.compile(r"\.{5,}")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_DIVIDER_RE = re.compile(r"^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$")
_CONT_NUMERIC_OR_BULLET_RE = re.compile(r"^(?:\d+\.?|[•➢✓❖\-*+])$")
_WHERE_LEGEND_RE = re.compile(r"^where(?:\b|,)", re.IGNORECASE)
_LIST_ITEM_RE = re.compile(r"^(?:[•➢✓❖→\-*]|\d+[.)]|[A-Za-z][.)])\s+")
_FENCE_RE = re.compile(r"^\s*```")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'`$])")
_ABBREV_END_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|fig|figs|eq|eqs|dr|mr|mrs|ms|prof|vs|etc|no|nos|vol|vols|p|pp|b\.c|a\.d|st|al)|"
    r"\b[A-Za-z])\.$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _PageSpan:
    start_char: int
    end_char: int
    pdf_page_number: int
    printed_page_number: str | None
    section_path: list[str]
    source_mode: SourceMode


@dataclass(frozen=True)
class _RawBlock:
    start_char: int
    end_char: int
    text: str
    block_type: BlockType


@dataclass(frozen=True)
class _DraftChunk:
    start_char: int
    end_char: int
    content: str
    block_type: BlockType
    section_path: list[str]
    page_start: int
    page_end: int
    printed_page_start: str | None
    printed_page_end: str | None
    source_mode: ChunkSourceMode
    content_tokens: int


@lru_cache(maxsize=1)
def _get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count cl100k_base tokens deterministically offline."""
    if not text:
        return 0
    return len(_get_encoding().encode(text, disallowed_special=()))


def _is_dot_leader_page(content: str) -> bool:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return True
    in_math = False
    dot_lines = 0
    checked = 0
    for line in lines:
        if line.startswith("$$") and line.endswith("$$") and len(line) > 4:
            continue
        if line.startswith("$$"):
            in_math = not in_math
            continue
        if in_math or "\\dots" in line:
            continue
        checked += 1
        if _DOT_LEADER_RE.search(line):
            dot_lines += 1
    return checked > 0 and dot_lines >= 3 and (dot_lines / checked) >= 0.35


def _should_skip_page(page: CleanedPage) -> bool:
    if not page.content.strip():
        return True
    if page.section_path and page.section_path[0].strip().lower() in _TOC_SECTION_TITLES:
        return True
    return _is_dot_leader_page(page.content)


def _split_table_cells(row_line: str) -> list[str]:
    stripped = row_line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def _extract_leading_table(lines: list[str]) -> tuple[list[str], int] | None:
    if len(lines) < 2:
        return None
    if not _TABLE_ROW_RE.match(lines[0]) or not _TABLE_DIVIDER_RE.match(lines[1]):
        return None
    end_idx = 2
    while end_idx < len(lines) and _TABLE_ROW_RE.match(lines[end_idx]):
        end_idx += 1
    return lines[:end_idx], end_idx


def _extract_trailing_table(lines: list[str]) -> tuple[list[str], int] | None:
    if len(lines) < 2 or not _TABLE_ROW_RE.match(lines[-1]):
        return None
    start_idx = len(lines) - 1
    while start_idx > 0 and _TABLE_ROW_RE.match(lines[start_idx - 1]):
        start_idx -= 1
    table_lines = lines[start_idx:]
    if len(table_lines) >= 2 and _TABLE_DIVIDER_RE.match(table_lines[1]):
        return table_lines, start_idx
    return None


def _looks_like_continuation_row(
    prev_header_cells: list[str],
    curr_first_cells: list[str],
) -> bool:
    if len(prev_header_cells) != len(curr_first_cells):
        return False
    if [c.lower() for c in curr_first_cells] == [c.lower() for c in prev_header_cells]:
        return True
    first_cell = curr_first_cells[0].strip()
    if not first_cell:
        return True
    if _CONT_NUMERIC_OR_BULLET_RE.match(first_cell):
        return True
    if any(cell.startswith(("-", "•", "➢")) for cell in curr_first_cells):
        return True
    if any(len(cell) > 60 for cell in curr_first_cells):
        return True
    return False


def _merge_multipage_table_continuation(
    prev_content: str,
    curr_content: str,
) -> tuple[bool, str]:
    """Strip synthetic table header/divider on curr_content when continuing prev_content's table."""
    prev_lines = [line for line in prev_content.splitlines() if line.strip()]
    curr_lines = curr_content.splitlines()
    while curr_lines and not curr_lines[0].strip():
        curr_lines.pop(0)

    trailing = _extract_trailing_table(prev_lines)
    leading = _extract_leading_table(curr_lines)
    if trailing is None or leading is None:
        return False, "\n".join(curr_lines)

    prev_table_lines, _ = trailing
    curr_table_lines, lead_end = leading
    prev_header = _split_table_cells(prev_table_lines[0])
    curr_first = _split_table_cells(curr_table_lines[0])
    if not _looks_like_continuation_row(prev_header, curr_first):
        return False, "\n".join(curr_lines)

    # Drop repeated header if identical; always drop synthetic | --- | divider row
    if [c.lower() for c in curr_first] == [c.lower() for c in prev_header]:
        kept_table_rows = curr_table_lines[2:]
    else:
        kept_table_rows = [curr_table_lines[0], *curr_table_lines[2:]]

    remainder = curr_lines[lead_end:]
    merged_lines = [*kept_table_rows, *remainder]
    return True, "\n".join(merged_lines).strip()


def _should_join_mid_sentence(prev_text: str, curr_text: str, same_section: bool) -> bool:
    if not same_section or not prev_text or not curr_text:
        return False
    prev_tail = prev_text.rstrip()
    curr_head = curr_text.lstrip()
    if prev_tail.endswith((".", "?", "!", ":", "|", "$$", "```")):
        return False
    first_char = curr_head[0]
    return first_char.islower() or first_char in ",;)]"


def _stitch_chapter_pages(pages: Sequence[CleanedPage]) -> tuple[str, list[_PageSpan]]:
    """Stitch pages inside one chapter run while tracking exact character page spans."""
    parts: list[str] = []
    spans: list[_PageSpan] = []
    cursor = 0
    prev_content = ""
    prev_section: list[str] = []

    for page in pages:
        curr_content = page.content.strip()
        if not curr_content:
            continue

        if parts:
            is_table_cont, adjusted_content = _merge_multipage_table_continuation(
                prev_content, curr_content
            )
            if is_table_cont:
                sep = "\n"
                curr_content = adjusted_content
            elif _should_join_mid_sentence(
                prev_content,
                curr_content,
                same_section=(page.section_path == prev_section),
            ):
                sep = " "
            else:
                sep = "\n\n"
            parts.append(sep)
            cursor += len(sep)

        start = cursor
        parts.append(curr_content)
        cursor += len(curr_content)
        spans.append(
            _PageSpan(
                start_char=start,
                end_char=cursor,
                pdf_page_number=page.pdf_page_number,
                printed_page_number=page.printed_page_number,
                section_path=list(page.section_path),
                source_mode=page.source_mode,
            )
        )
        prev_content = curr_content
        prev_section = list(page.section_path)

    return "".join(parts), spans


def _classify_paragraph(text: str) -> BlockType:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "prose"
    if _FENCE_RE.match(lines[0]):
        return "code"
    if len(lines) >= 2 and all(_TABLE_ROW_RE.match(line) for line in lines):
        if any(_TABLE_DIVIDER_RE.match(line) for line in lines[1:3]):
            return "table"
    if lines[0].startswith("$$") or (lines[0].startswith("$") and lines[-1].endswith("$")):
        return "math"
    list_lines = sum(1 for line in lines if _LIST_ITEM_RE.match(line))
    if list_lines == len(lines) or (list_lines >= 2 and list_lines / len(lines) >= 0.6):
        return "list"
    return "prose"


def _extract_atomic_blocks(stitched_text: str) -> list[_RawBlock]:
    """Split stitched chapter text into atomic blocks with exact [start_char, end_char) offsets."""
    lines = stitched_text.splitlines(keepends=True)
    line_offsets: list[tuple[int, int, str]] = []
    pos = 0
    for raw_line in lines:
        stripped = raw_line.rstrip("\r\n")
        line_offsets.append((pos, pos + len(stripped), stripped))
        pos += len(raw_line)

    raw_blocks: list[_RawBlock] = []
    idx = 0
    total = len(line_offsets)

    while idx < total:
        start_char, end_char, text = line_offsets[idx]
        stripped = text.strip()
        if not stripped:
            idx += 1
            continue

        # 1. Fenced code block
        if _FENCE_RE.match(stripped):
            end_idx = idx + 1
            while end_idx < total and not _FENCE_RE.match(line_offsets[end_idx][2].strip()):
                end_idx += 1
            if end_idx < total:
                end_idx += 1
            b_start = line_offsets[idx][0]
            b_end = line_offsets[end_idx - 1][1]
            raw_blocks.append(
                _RawBlock(b_start, b_end, stitched_text[b_start:b_end], "code")
            )
            idx = end_idx
            continue

        # 2. Markdown table block
        if (
            idx + 1 < total
            and _TABLE_ROW_RE.match(stripped)
            and _TABLE_DIVIDER_RE.match(line_offsets[idx + 1][2].strip())
        ):
            end_idx = idx + 2
            while end_idx < total and _TABLE_ROW_RE.match(line_offsets[end_idx][2].strip()):
                end_idx += 1
            b_start = line_offsets[idx][0]
            b_end = line_offsets[end_idx - 1][1]
            raw_blocks.append(
                _RawBlock(b_start, b_end, stitched_text[b_start:b_end], "table")
            )
            idx = end_idx
            continue

        # 3. Display math block ($$...$$), optionally keeping trailing "Where..." legend
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                end_idx = idx + 1
            else:
                end_idx = idx + 1
                while end_idx < total and not line_offsets[end_idx][2].strip().endswith("$$"):
                    end_idx += 1
                if end_idx < total:
                    end_idx += 1
            b_start = line_offsets[idx][0]
            b_end = line_offsets[end_idx - 1][1]
            math_text = stitched_text[b_start:b_end]

            # Look ahead past blank lines for a "Where..." variable definition paragraph
            look_idx = end_idx
            while look_idx < total and not line_offsets[look_idx][2].strip():
                look_idx += 1
            if look_idx < total and _WHERE_LEGEND_RE.match(line_offsets[look_idx][2].strip()):
                para_end = look_idx + 1
                while para_end < total and line_offsets[para_end][2].strip():
                    next_line = line_offsets[para_end][2].strip()
                    if next_line.startswith("$$") or _TABLE_ROW_RE.match(next_line):
                        break
                    para_end += 1
                cand_end = line_offsets[para_end - 1][1]
                cand_text = stitched_text[b_start:cand_end]
                if count_tokens(cand_text) <= MAX_CONTENT_TOKENS:
                    b_end = cand_end
                    math_text = cand_text
                    end_idx = para_end

            raw_blocks.append(_RawBlock(b_start, b_end, math_text, "math"))
            idx = end_idx
            continue

        # 4. General paragraph / list / diagram description block up to blank line or atomic boundary
        end_idx = idx + 1
        while end_idx < total:
            nxt = line_offsets[end_idx][2].strip()
            if not nxt or nxt.startswith("$$") or _FENCE_RE.match(nxt):
                break
            if (
                end_idx + 1 < total
                and _TABLE_ROW_RE.match(nxt)
                and _TABLE_DIVIDER_RE.match(line_offsets[end_idx + 1][2].strip())
            ):
                break
            end_idx += 1

        b_start = line_offsets[idx][0]
        b_end = line_offsets[end_idx - 1][1]
        block_text = stitched_text[b_start:b_end]
        raw_blocks.append(
            _RawBlock(b_start, b_end, block_text, _classify_paragraph(block_text))
        )
        idx = end_idx

    return raw_blocks


def _split_sentences_safely(text: str) -> list[str]:
    """Split prose into sentences without breaking on abbreviations or decimals."""
    pieces: list[str] = []
    last = 0
    for match in _SENTENCE_END_RE.finditer(text):
        candidate = text[last : match.start()]
        if _ABBREV_END_RE.search(candidate):
            continue
        pieces.append(candidate)
        last = match.end()
    if last < len(text):
        pieces.append(text[last:])
    return [piece for piece in pieces if piece.strip()]


def _hard_split_tokens(text: str, max_tokens: int) -> list[str]:
    enc = _get_encoding()
    token_ids = enc.encode(text, disallowed_special=())
    if len(token_ids) <= max_tokens:
        return [text]
    return [
        enc.decode(token_ids[i : i + max_tokens]).strip()
        for i in range(0, len(token_ids), max_tokens)
        if enc.decode(token_ids[i : i + max_tokens]).strip()
    ]


def _subdivide_text_to_token_limit(text: str, max_tokens: int) -> list[str]:
    """Recursively split oversized text along paragraphs, lines, sentences, spaces, or tokens."""
    stripped = text.strip()
    if not stripped:
        return []
    if count_tokens(stripped) <= max_tokens:
        return [stripped]

    # Try progressively finer natural boundaries
    splitters: list[tuple[str, list[str]]] = [
        ("\n\n", stripped.split("\n\n")),
        ("\n", stripped.split("\n")),
        (" ", _split_sentences_safely(stripped)),
        (" ", stripped.split(" ")),
    ]
    for joiner, segments in splitters:
        clean_segs = [seg.strip() for seg in segments if seg.strip()]
        if len(clean_segs) <= 1:
            continue
        packed: list[str] = []
        current = ""
        for seg in clean_segs:
            if count_tokens(seg) > max_tokens:
                if current:
                    packed.append(current)
                    current = ""
                packed.extend(_subdivide_text_to_token_limit(seg, max_tokens))
                continue
            candidate = f"{current}{joiner}{seg}" if current else seg
            if count_tokens(candidate) <= max_tokens:
                current = candidate
            else:
                if current:
                    packed.append(current)
                current = seg
        if current:
            packed.append(current)
        if packed:
            return packed

    return _hard_split_tokens(stripped, max_tokens)


def _format_page_label(page_start: int, page_end: int) -> str:
    return str(page_start) if page_start == page_end else f"{page_start}-{page_end}"


def _build_search_prefix(
    module: str,
    section_path: list[str],
    page_start: int,
    page_end: int,
    block_type: BlockType,
    content: str,
) -> str:
    section_label = " > ".join(section_path) if section_path else "General"
    page_label = _format_page_label(page_start, page_end)
    extras = ""
    if block_type == "table":
        for line in content.splitlines():
            if _TABLE_ROW_RE.match(line):
                cols = [c for c in _split_table_cells(line) if c]
                if cols:
                    extras = f" | Columns: {', '.join(cols)}"
                break
    return f"[Module: {module} | Section: {section_label} | Pages: {page_label}{extras}]\n"


def _build_search_text(
    module: str,
    section_path: list[str],
    page_start: int,
    page_end: int,
    block_type: BlockType,
    content: str,
) -> str:
    prefix = _build_search_prefix(module, section_path, page_start, page_end, block_type, content)
    return f"{prefix}{content}"


def _span_metadata_for_range(
    spans: Sequence[_PageSpan],
    start_char: int,
    end_char: int,
) -> tuple[int, int, str | None, str | None, list[str], ChunkSourceMode]:
    overlapping = [
        span for span in spans if span.end_char > start_char and span.start_char < end_char
    ]
    if not overlapping:
        overlapping = [spans[0]]

    page_start = overlapping[0].pdf_page_number
    page_end = overlapping[-1].pdf_page_number
    printed_vals = [s.printed_page_number for s in overlapping if s.printed_page_number is not None]
    printed_start = overlapping[0].printed_page_number or (printed_vals[0] if printed_vals else None)
    printed_end = overlapping[-1].printed_page_number or (printed_vals[-1] if printed_vals else None)

    section_path = list(overlapping[0].section_path)
    if not section_path:
        for span in overlapping:
            if span.section_path:
                section_path = list(span.section_path)
                break

    modes = {span.source_mode for span in overlapping}
    source_mode: ChunkSourceMode
    if modes == {"native"}:
        source_mode = "native"
    elif modes == {"remediated"}:
        source_mode = "remediated"
    else:
        source_mode = "mixed"

    return page_start, page_end, printed_start, printed_end, section_path, source_mode


def _content_budget_for_span(
    module: str,
    spans: Sequence[_PageSpan],
    start_char: int,
    end_char: int,
    block_type: BlockType,
    sample_content: str,
) -> int:
    p_start, p_end, _, _, sec_path, _ = _span_metadata_for_range(spans, start_char, end_char)
    prefix = _build_search_prefix(module, sec_path, p_start, p_end, block_type, sample_content)
    prefix_tokens = count_tokens(prefix)
    return max(1, min(MAX_CONTENT_TOKENS, MAX_SEARCH_TOKENS - prefix_tokens))


def _make_draft_chunk(
    spans: Sequence[_PageSpan],
    start_char: int,
    end_char: int,
    content: str,
    block_type: BlockType,
) -> _DraftChunk:
    p_start, p_end, pr_start, pr_end, sec_path, source_mode = _span_metadata_for_range(
        spans, start_char, end_char
    )
    return _DraftChunk(
        start_char=start_char,
        end_char=end_char,
        content=content,
        block_type=block_type,
        section_path=sec_path,
        page_start=p_start,
        page_end=p_end,
        printed_page_start=pr_start,
        printed_page_end=pr_end,
        source_mode=source_mode,
        content_tokens=count_tokens(content),
    )


def _split_oversized_table(
    block: _RawBlock,
    module: str,
    spans: Sequence[_PageSpan],
) -> list[_DraftChunk]:
    lines = [line for line in block.text.splitlines() if line.strip()]
    header_prefix = f"{lines[0]}\n{lines[1]}"
    data_rows = lines[2:]
    row_budget = _content_budget_for_span(
        module, spans, block.start_char, block.end_char, "table", header_prefix
    )

    chunks: list[_DraftChunk] = []
    current_rows: list[str] = []

    for row in data_rows:
        candidate = f"{header_prefix}\n" + "\n".join([*current_rows, row])
        if count_tokens(candidate) <= row_budget:
            current_rows.append(row)
            continue

        if current_rows:
            chunk_text = f"{header_prefix}\n" + "\n".join(current_rows)
            chunks.append(
                _make_draft_chunk(spans, block.start_char, block.end_char, chunk_text, "table")
            )
            current_rows = []

        single_candidate = f"{header_prefix}\n{row}"
        if count_tokens(single_candidate) <= row_budget:
            current_rows = [row]
        else:
            # Extremely wide single row fallback: keep header and split row cells safely
            sub_row_budget = max(40, row_budget - count_tokens(header_prefix) - 4)
            for piece in _subdivide_text_to_token_limit(row, sub_row_budget):
                chunks.append(
                    _make_draft_chunk(
                        spans,
                        block.start_char,
                        block.end_char,
                        f"{header_prefix}\n{piece}",
                        "table",
                    )
                )

    if current_rows:
        chunk_text = f"{header_prefix}\n" + "\n".join(current_rows)
        chunks.append(
            _make_draft_chunk(spans, block.start_char, block.end_char, chunk_text, "table")
        )

    return chunks


def _pack_chapter_blocks(
    blocks: Sequence[_RawBlock],
    spans: Sequence[_PageSpan],
    module: str,
) -> tuple[list[_DraftChunk], int, int]:
    """Emit atomic tables and pack prose/list/math blocks toward TARGET_CHUNK_TOKENS."""
    drafts: list[_DraftChunk] = []
    tables_atomic = 0
    tables_split = 0

    buf_blocks: list[_RawBlock] = []

    def _flush_buffer() -> None:
        if not buf_blocks:
            return
        combined = "\n\n".join(b.text for b in buf_blocks)
        types = {b.block_type for b in buf_blocks}
        b_type: BlockType = buf_blocks[0].block_type if len(types) == 1 else "mixed"
        drafts.append(
            _make_draft_chunk(
                spans,
                buf_blocks[0].start_char,
                buf_blocks[-1].end_char,
                combined,
                b_type,
            )
        )
        buf_blocks.clear()

    for block in blocks:
        if block.block_type == "table":
            _flush_buffer()
            budget = _content_budget_for_span(
                module, spans, block.start_char, block.end_char, "table", block.text
            )
            if count_tokens(block.text) <= budget:
                drafts.append(
                    _make_draft_chunk(spans, block.start_char, block.end_char, block.text, "table")
                )
                tables_atomic += 1
            else:
                drafts.extend(_split_oversized_table(block, module, spans))
                tables_split += 1
            continue

        block_budget = _content_budget_for_span(
            module, spans, block.start_char, block.end_char, block.block_type, ""
        )
        if count_tokens(block.text) > block_budget:
            _flush_buffer()
            # Map sub-pieces proportionally back inside block span for accurate page attribution
            pieces = _subdivide_text_to_token_limit(block.text, block_budget)
            search_pos = 0
            span_len = max(1, block.end_char - block.start_char)
            text_len = max(1, len(block.text))
            for piece in pieces:
                found_at = block.text.find(piece[: min(40, len(piece))], search_pos)
                rel_start = found_at if found_at >= 0 else search_pos
                rel_end = min(len(block.text), rel_start + len(piece))
                search_pos = rel_end
                abs_start = block.start_char + int(rel_start / text_len * span_len)
                abs_end = max(abs_start + 1, block.start_char + int(rel_end / text_len * span_len))
                drafts.append(
                    _make_draft_chunk(spans, abs_start, abs_end, piece, block.block_type)
                )
            continue

        if not buf_blocks:
            buf_blocks.append(block)
            continue

        candidate_text = "\n\n".join([*(b.text for b in buf_blocks), block.text])
        cand_budget = min(
            TARGET_CHUNK_TOKENS,
            _content_budget_for_span(
                module, spans, buf_blocks[0].start_char, block.end_char, "mixed", ""
            ),
        )
        if count_tokens(candidate_text) <= cand_budget:
            buf_blocks.append(block)
        else:
            _flush_buffer()
            buf_blocks.append(block)

    _flush_buffer()
    return drafts, tables_atomic, tables_split


def _can_merge_drafts(
    left: _DraftChunk,
    right: _DraftChunk,
    module: str,
    spans: Sequence[_PageSpan],
    *,
    allow_caption_into_table: bool = False,
) -> bool:
    if left.block_type == "table":
        return False
    if right.block_type == "table" and not (
        allow_caption_into_table and left.content_tokens < MIN_CHUNK_TOKENS
    ):
        return False
    combined = f"{left.content}\n\n{right.content}"
    merged_type: BlockType = left.block_type if left.block_type == right.block_type else "mixed"
    budget = _content_budget_for_span(
        module, spans, left.start_char, right.end_char, merged_type, ""
    )
    return count_tokens(combined) <= budget


def _combine_drafts(
    left: _DraftChunk,
    right: _DraftChunk,
    spans: Sequence[_PageSpan],
) -> _DraftChunk:
    merged_type: BlockType = left.block_type if left.block_type == right.block_type else "mixed"
    return _make_draft_chunk(
        spans,
        left.start_char,
        right.end_char,
        f"{left.content}\n\n{right.content}",
        merged_type,
    )


def _merge_orphans_in_chapter(
    drafts: list[_DraftChunk],
    module: str,
    spans: Sequence[_PageSpan],
) -> tuple[list[_DraftChunk], int]:
    """Merge micro-chunks (< MIN_CHUNK_TOKENS) directionally within one chapter run."""
    if len(drafts) <= 1:
        return drafts, 0

    items = list(drafts)
    merges = 0
    idx = 0

    while idx < len(items):
        curr = items[idx]
        if curr.block_type == "table" or curr.content_tokens >= MIN_CHUNK_TOKENS:
            idx += 1
            continue

        # Opening chunk or short heading line merges forward first; trailing stubs merge backward
        prefer_forward = idx == 0 or (len(curr.content.splitlines()) == 1 and idx + 1 < len(items))
        merged = False

        if prefer_forward and idx + 1 < len(items) and _can_merge_drafts(curr, items[idx + 1], module, spans):
            items[idx : idx + 2] = [_combine_drafts(curr, items[idx + 1], spans)]
            merges += 1
            merged = True
        elif idx > 0 and _can_merge_drafts(items[idx - 1], curr, module, spans):
            items[idx - 1 : idx + 1] = [_combine_drafts(items[idx - 1], curr, spans)]
            merges += 1
            idx = max(0, idx - 1)
            merged = True
        elif idx + 1 < len(items) and _can_merge_drafts(curr, items[idx + 1], module, spans):
            items[idx : idx + 2] = [_combine_drafts(curr, items[idx + 1], spans)]
            merges += 1
            merged = True
        elif idx + 1 < len(items) and _can_merge_drafts(
            curr, items[idx + 1], module, spans, allow_caption_into_table=True
        ):
            items[idx : idx + 2] = [_combine_drafts(curr, items[idx + 1], spans)]
            merges += 1
            merged = True

        if not merged:
            idx += 1

    return items, merges


def _group_contiguous_chapters(pages: Sequence[CleanedPage]) -> list[list[CleanedPage]]:
    runs: list[list[CleanedPage]] = []
    current_key: str | None = None

    for page in pages:
        top_section = page.section_path[0] if page.section_path else ""
        if current_key is None or top_section != current_key:
            runs.append([page])
            current_key = top_section
        else:
            runs[-1].append(page)

    return runs


def _chunk_document_with_telemetry(
    doc: CleanedDocument,
    chunker_version: str = CHUNKER_VERSION,
) -> tuple[list[ChunkRecord], int, int, int, int]:
    retained_pages: list[CleanedPage] = []
    skipped_pages = 0
    for page in doc.pages:
        if _should_skip_page(page):
            skipped_pages += 1
        else:
            retained_pages.append(page)

    if not retained_pages:
        return [], skipped_pages, 0, 0, 0

    chapter_runs = _group_contiguous_chapters(retained_pages)
    chapter_drafts: list[list[_DraftChunk]] = []
    total_orphan_merges = 0
    total_tables_atomic = 0
    total_tables_split = 0

    for chapter_pages in chapter_runs:
        stitched, spans = _stitch_chapter_pages(chapter_pages)
        if not stitched.strip() or not spans:
            continue
        blocks = _extract_atomic_blocks(stitched)
        drafts, t_atomic, t_split = _pack_chapter_blocks(blocks, spans, doc.module)
        merged_drafts, o_merges = _merge_orphans_in_chapter(drafts, doc.module, spans)
        if merged_drafts:
            chapter_drafts.append(merged_drafts)
        total_tables_atomic += t_atomic
        total_tables_split += t_split
        total_orphan_merges += o_merges

    # Materialize deterministic ChunkRecords with contiguous chunk_index and chapter-bounded links
    all_records: list[ChunkRecord] = []
    chapter_slices: list[tuple[int, int]] = []
    global_idx = 0

    for drafts in chapter_drafts:
        chap_start = len(all_records)
        for draft in drafts:
            search_text = _build_search_text(
                doc.module,
                draft.section_path,
                draft.page_start,
                draft.page_end,
                draft.block_type,
                draft.content,
            )
            chunk_hash = compute_text_sha256(search_text)
            chunk_id = derive_chunk_id(doc.module, chunker_version, global_idx, chunk_hash)
            all_records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=doc.module,
                    file_name=doc.file_name,
                    doc_hash=doc.doc_hash,
                    parser_version=doc.parser_version,
                    chunker_version=chunker_version,
                    chunk_hash=chunk_hash,
                    content=draft.content,
                    search_text=search_text,
                    chunk_index=global_idx,
                    prev_chunk_id=None,
                    next_chunk_id=None,
                    section_path=draft.section_path,
                    block_type=draft.block_type,
                    token_count=count_tokens(search_text),
                    content_token_count=draft.content_tokens,
                    page_number=draft.page_start,
                    page_start=draft.page_start,
                    page_end=draft.page_end,
                    printed_page_start=draft.printed_page_start,
                    printed_page_end=draft.printed_page_end,
                    source_mode=draft.source_mode,
                )
            )
            global_idx += 1
        chapter_slices.append((chap_start, len(all_records)))

    # Populate chapter-bounded prev_chunk_id / next_chunk_id (None at chapter boundaries)
    for chap_start, chap_end in chapter_slices:
        for pos in range(chap_start, chap_end):
            prev_id = all_records[pos - 1].chunk_id if pos > chap_start else None
            next_id = all_records[pos + 1].chunk_id if pos + 1 < chap_end else None
            all_records[pos] = all_records[pos].model_copy(
                update={"prev_chunk_id": prev_id, "next_chunk_id": next_id}
            )

    return (
        all_records,
        skipped_pages,
        total_orphan_merges,
        total_tables_atomic,
        total_tables_split,
    )


def chunk_document(
    doc: CleanedDocument,
    chunker_version: str = CHUNKER_VERSION,
) -> list[ChunkRecord]:
    """Chunk one CleanedDocument into hybrid-ready, token-bounded ChunkRecords."""
    records, *_ = _chunk_document_with_telemetry(doc, chunker_version=chunker_version)
    return records


def _percentile(sorted_values: list[int], pct: float) -> int:
    if not sorted_values:
        return 0
    pos = min(len(sorted_values) - 1, max(0, int(round((len(sorted_values) - 1) * pct))))
    return sorted_values[pos]


def chunk_documents(
    docs: Sequence[CleanedDocument],
    chunker_version: str = CHUNKER_VERSION,
) -> tuple[list[ChunkRecord], ChunkingStats]:
    """Chunk multiple CleanedDocuments and return all ChunkRecords plus aggregate stats."""
    all_records: list[ChunkRecord] = []
    skipped_pages = 0
    orphan_merges = 0
    tables_atomic = 0
    tables_split = 0

    for doc in docs:
        records, skipped, merges, t_atomic, t_split = _chunk_document_with_telemetry(
            doc, chunker_version=chunker_version
        )
        all_records.extend(records)
        skipped_pages += skipped
        orphan_merges += merges
        tables_atomic += t_atomic
        tables_split += t_split

    token_counts = sorted(record.content_token_count for record in all_records)
    stats = ChunkingStats(
        docs_in=len(docs),
        chunks_out=len(all_records),
        skipped_pages=skipped_pages,
        orphan_merges=orphan_merges,
        tables_atomic=tables_atomic,
        tables_split=tables_split,
        min_tokens=token_counts[0] if token_counts else 0,
        p50_tokens=_percentile(token_counts, 0.50),
        p95_tokens=_percentile(token_counts, 0.95),
        max_tokens=token_counts[-1] if token_counts else 0,
    )
    return all_records, stats


def split_textbooks(
    docs: Sequence[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Backward-compatible wrapper converting LangChain page Documents into ChunkRecord Documents."""
    _ = (chunk_size, chunk_overlap)
    if not docs:
        return []

    grouped: dict[tuple[str, str, str, str], list[CleanedPage]] = defaultdict(list)
    for idx, doc in enumerate(docs):
        meta: dict[str, Any] = dict(doc.metadata)
        module = str(meta.get("module") or "module")
        file_name = str(meta.get("file_name") or f"{module}.pdf")
        doc_hash = str(meta.get("doc_hash") or ("0" * 64))
        parser_version = str(meta.get("parser_version") or "2.1.0")
        raw_page = meta.get("page_number")
        page_num = int(raw_page) if isinstance(raw_page, (int, float)) else (idx + 1)
        printed = meta.get("printed_page_number")
        printed_str = str(printed) if printed is not None else None
        raw_section = meta.get("section_path")
        if isinstance(raw_section, list):
            section_path = [str(item) for item in raw_section if str(item).strip()]
        elif isinstance(raw_section, str) and raw_section.strip():
            section_path = [part.strip() for part in raw_section.split(">") if part.strip()]
        else:
            section_path = []
        raw_mode = str(meta.get("source_mode") or "native")
        source_mode: SourceMode = "remediated" if raw_mode == "remediated" else "native"

        grouped[(module, file_name, doc_hash, parser_version)].append(
            CleanedPage(
                pdf_page_number=page_num,
                printed_page_number=printed_str,
                section_path=section_path,
                content=doc.page_content,
                flags=PageQualityFlags(
                    char_count=len(doc.page_content),
                    image_count=0,
                    blank_math_spans=0,
                    pua_glyph_count=0,
                    needs_remediation=bool(meta.get("needs_remediation", False)),
                ),
                source_mode=source_mode,
            )
        )

    cleaned_docs: list[CleanedDocument] = []
    for (module, file_name, doc_hash, parser_version), pages in grouped.items():
        ordered_pages = sorted(pages, key=lambda page: page.pdf_page_number)
        cleaned_docs.append(
            CleanedDocument(
                module=module,
                file_name=file_name,
                doc_hash=doc_hash,
                parser_version=parser_version,
                pages=ordered_pages,
            )
        )

    records, _ = chunk_documents(cleaned_docs)
    return [record.to_langchain_document() for record in records]


if __name__ == "__main__":
    snapshots = load_all_cleaned_documents(DEFAULT_PROCESSED_DIR)
    records, stats = chunk_documents(snapshots)
    print(f"Chunked {stats.docs_in} documents -> {stats.chunks_out} chunks (CHUNKER_VERSION={CHUNKER_VERSION})")
    print(stats.model_dump_json(indent=2))
