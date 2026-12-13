from pathlib import Path

import pytest

from src.chunk import (
    MAX_CONTENT_TOKENS,
    MAX_SEARCH_TOKENS,
    MIN_CHUNK_TOKENS,
    chunk_document,
    chunk_documents,
    count_tokens,
    split_textbooks,
)
from src.schemas import (
    CHUNKER_VERSION,
    CleanedDocument,
    CleanedPage,
    PageQualityFlags,
    SourceMode,
    load_all_cleaned_documents,
)

VALID_HASH = "a" * 64


def _page(
    pdf_page_number: int,
    content: str,
    *,
    printed_page_number: str | None = None,
    section_path: list[str] | None = None,
    source_mode: SourceMode = "native",
) -> CleanedPage:
    return CleanedPage(
        pdf_page_number=pdf_page_number,
        printed_page_number=printed_page_number,
        section_path=section_path if section_path is not None else ["Chapter 1: Intro"],
        content=content,
        flags=PageQualityFlags(
            char_count=len(content),
            image_count=0,
            blank_math_spans=0,
            pua_glyph_count=0,
            needs_remediation=False,
        ),
        source_mode=source_mode,
    )


def _doc(pages: list[CleanedPage], *, module: str = "physics") -> CleanedDocument:
    return CleanedDocument(
        module=module,
        file_name=f"{module}.pdf",
        doc_hash=VALID_HASH,
        parser_version="2.1.0",
        pages=pages,
    )


def test_cross_page_mid_sentence_stitching_and_page_spans() -> None:
    p1 = _page(
        1,
        "Newton discovered that gravitational attraction between two massive bodies",
        printed_page_number="i",
        section_path=["Chapter 1: Mechanics", "1.1 Gravity"],
        source_mode="native",
    )
    p2 = _page(
        2,
        "depends inversely on the square of their separation distance.",
        printed_page_number="1",
        section_path=["Chapter 1: Mechanics", "1.1 Gravity"],
        source_mode="remediated",
    )
    records = chunk_document(_doc([p1, p2]))
    assert len(records) == 1
    rec = records[0]
    assert (
        rec.content
        == "Newton discovered that gravitational attraction between two massive bodies "
        "depends inversely on the square of their separation distance."
    )
    assert rec.page_number == 1
    assert rec.page_start == 1
    assert rec.page_end == 2
    assert rec.printed_page_start == "i"
    assert rec.printed_page_end == "1"
    assert rec.source_mode == "mixed"


def test_skips_empty_and_toc_pages_but_keeps_math_dots() -> None:
    empty_p = _page(1, "   ", section_path=["Frontmatter"])
    toc_p = _page(2, "1.1 Intro ........... 1", section_path=["Table of Contents"])
    dot_leader_p = _page(
        3,
        "Chapter One .............. 1\n1.1 Overview ............. 3\n1.2 Units ................ 5\n1.3 Vectors .............. 8",
        section_path=["Frontmatter"],
    )
    math_p = _page(
        4,
        "Archimedes' principle states:\n\n"
        "$$F_b = \\rho g V \\dots\\dots\\dots\\dots (3.19)$$\n\n"
        "Where $F_b$ is buoyant force and $V$ is displaced volume.",
        printed_page_number="72",
        section_path=["CHAPTER THREE: FLUIDS"],
        source_mode="remediated",
    )
    records, stats = chunk_documents([_doc([empty_p, toc_p, dot_leader_p, math_p])])
    assert stats.skipped_pages == 3
    assert len(records) == 1
    assert records[0].page_start == 4
    assert "F_b" in records[0].content


def test_multipage_table_continuation_compact_atomic_and_oversized_split() -> None:
    # Multi-page continuation table (like history.json pp. 95-96)
    p1 = _page(
        95,
        "| s.n | Grade | Age |\n| --- | --- | --- |\n| 1 | Dabballee | 0-8 |\n| 2 | Gaammee | 9-16 |",
        section_path=["Unit Five"],
    )
    p2 = _page(
        96,
        "| 3 | Foollee | 17-24 |\n| --- | --- | --- |\n| 4 | Qondaala | 25-32 |",
        section_path=["Unit Five"],
    )
    compact_records, compact_stats = chunk_documents([_doc([p1, p2], module="history")])
    assert compact_stats.tables_atomic == 1
    assert compact_stats.tables_split == 0
    assert len(compact_records) == 1
    assert compact_records[0].block_type == "table"
    assert compact_records[0].page_start == 95
    assert compact_records[0].page_end == 96
    divider_rows = [
        line for line in compact_records[0].content.splitlines() if line.strip().startswith("| ---")
    ]
    assert len(divider_rows) == 1
    assert "| 3 | Foollee | 17-24 |" in compact_records[0].content
    assert "Columns: s.n, Grade, Age" in compact_records[0].search_text

    # Oversized table (> MAX_CONTENT_TOKENS) splits strictly on row boundaries with repeated header
    many_rows = "\n".join(
        f"| {i} | Concept number {i} in thermodynamic physics | Detailed explanation of physical behavior for entry {i} across state variables. |"
        for i in range(1, 55)
    )
    big_table = f"| ID | Concept | Description |\n| --- | --- | --- |\n{many_rows}"
    split_records, split_stats = chunk_documents([_doc([_page(10, big_table)])])
    assert split_stats.tables_split == 1
    assert len(split_records) >= 2
    for rec in split_records:
        assert rec.block_type == "table"
        assert rec.content.startswith("| ID | Concept | Description |\n| --- | --- | --- |")
        assert rec.content_token_count <= MAX_CONTENT_TOKENS
        assert rec.token_count <= MAX_SEARCH_TOKENS


def test_display_math_keeps_where_legend_attached() -> None:
    filler = " ".join(f"background_sentence_{i}." for i in range(420))
    content = (
        f"{filler}\n\n"
        "$$F_{\\text{buoyant}} = \\rho_{\\text{fluid}} V_{\\text{displaced}} g$$\n\n"
        "Where, $F_{\\text{buoyant}}$ is the magnitude of the buoyant force and $V_{\\text{displaced}}$ is displaced volume."
    )
    records = chunk_document(_doc([_page(80, content)]))
    math_chunks = [r for r in records if "F_{\\text{buoyant}}" in r.content]
    assert len(math_chunks) == 1
    assert "Where, $F_{\\text{buoyant}}$ is the magnitude" in math_chunks[0].content


def test_tiktoken_caps_and_chapter_bounded_orphan_merging() -> None:
    # Build two chapters with long prose + a short trailing orphan in chapter 1 and short opening in chapter 2
    long_para_1 = " ".join(f"word{i}" for i in range(620)) + "."
    short_tail_ch1 = "Brief closing summary note for chapter one."
    short_head_ch2 = "Chapter two opening remark."
    long_para_2 = " ".join(f"term{i}" for i in range(250)) + "."

    pages = [
        _page(1, f"{long_para_1}\n\n{short_tail_ch1}", section_path=["Chapter One"]),
        _page(2, f"{short_head_ch2}\n\n{long_para_2}", section_path=["Chapter Two"]),
    ]
    records, stats = chunk_documents([_doc(pages)])

    for rec in records:
        assert rec.content_token_count == count_tokens(rec.content)
        assert rec.token_count == count_tokens(rec.search_text)
        assert rec.content_token_count <= MAX_CONTENT_TOKENS
        assert rec.token_count <= MAX_SEARCH_TOKENS

    ch1 = [r for r in records if r.section_path == ["Chapter One"]]
    ch2 = [r for r in records if r.section_path == ["Chapter Two"]]
    assert ch1
    assert ch2
    assert stats.orphan_merges >= 1

    # Chapter boundaries must never merge across chapters or link prev/next across chapters
    assert "Chapter two" not in ch1[-1].content
    assert "chapter one" not in ch2[0].content
    assert ch1[-1].next_chunk_id is None
    assert ch2[0].prev_chunk_id is None
    if len(ch1) > 1:
        assert ch1[0].next_chunk_id == ch1[1].chunk_id
        assert ch1[1].prev_chunk_id == ch1[0].chunk_id

    # Deterministic chunk_id and chunk_index 0..N-1
    assert [r.chunk_index for r in records] == list(range(len(records)))
    assert all(r.chunker_version == CHUNKER_VERSION for r in records)
    assert records == chunk_document(_doc(pages))


def test_chunk_record_to_langchain_document_exports_chroma_safe_metadata() -> None:
    rec = chunk_document(_doc([_page(5, "Simple physics text.", printed_page_number="1")]))[0]
    lc_doc = rec.to_langchain_document()
    assert lc_doc.id == rec.chunk_id
    assert lc_doc.page_content == rec.search_text
    assert lc_doc.metadata["display_content"] == rec.content
    assert lc_doc.metadata["chunk_id"] == rec.chunk_id
    assert lc_doc.metadata["chunker_version"] == CHUNKER_VERSION
    assert lc_doc.metadata["section_path"] == "Chapter 1: Intro"
    assert lc_doc.metadata["page_number"] == 5
    assert "prev_chunk_id" not in lc_doc.metadata  # None omitted for Chroma safety
    assert all(isinstance(v, (str, int, float, bool)) for v in lc_doc.metadata.values())

    # Backward-compatible split_textbooks wrapper works cleanly
    compat = split_textbooks([lc_doc])
    assert len(compat) == 1
    assert compat[0].metadata["chunker_version"] == CHUNKER_VERSION


def test_real_processed_snapshots_chunk_invariants_if_present() -> None:
    processed_dir = Path("data/processed")
    snapshots = load_all_cleaned_documents(processed_dir)
    if not snapshots:
        pytest.skip("No processed snapshots present in workspace.")

    records, stats = chunk_documents(snapshots)
    assert stats.docs_in == len(snapshots)
    assert stats.chunks_out == len(records)
    assert stats.max_tokens <= MAX_CONTENT_TOKENS
    for rec in records:
        assert rec.content_token_count <= MAX_CONTENT_TOKENS
        assert rec.token_count <= MAX_SEARCH_TOKENS
        assert rec.content_token_count >= MIN_CHUNK_TOKENS or rec.block_type == "table" or rec.next_chunk_id is None
