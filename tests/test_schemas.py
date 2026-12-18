from pathlib import Path

import pytest
from pydantic import ValidationError

from src.schemas import (
    CleanedDocument,
    CleanedPage,
    PageQualityFlags,
    get_snapshot_path,
    load_all_cleaned_documents,
    load_cleaned_document,
    save_cleaned_document,
)

VALID_SHA256 = "a" * 64


def _make_flags(
    *,
    char_count: int = 120,
    image_count: int = 0,
    blank_math_spans: int = 0,
    pua_glyph_count: int = 0,
    needs_remediation: bool = False,
) -> PageQualityFlags:
    return PageQualityFlags(
        char_count=char_count,
        image_count=image_count,
        blank_math_spans=blank_math_spans,
        pua_glyph_count=pua_glyph_count,
        needs_remediation=needs_remediation,
    )


def test_cleaned_document_contract_and_properties() -> None:
    page1 = CleanedPage(
        pdf_page_number=1,
        printed_page_number="ii",
        section_path=["MODULE OVERVIEW"],
        content="Overview content",
        flags=_make_flags(char_count=16),
        source_mode="native",
    )
    page2 = CleanedPage(
        pdf_page_number=2,
        printed_page_number=72,  # type: ignore[arg-type]
        section_path=["CHAPTER THREE: FLUIDS", "3.3.1. Archimedes' principle"],
        content="Buoyant force equals displaced fluid weight.",
        flags=_make_flags(char_count=44, blank_math_spans=12, needs_remediation=True),
        source_mode="remediated",
    )
    doc = CleanedDocument(
        module="physics",
        file_name="physics.pdf",
        doc_hash=VALID_SHA256.upper(),
        parser_version="2.0.0",
        pages=[page1, page2],
    )

    assert doc.doc_hash == VALID_SHA256
    assert doc.page_count == 2
    assert doc.remediation_page_numbers == [2]
    assert page2.printed_page_number == "72"
    assert page2.source_mode == "remediated"


def test_validation_rejects_bad_hash_source_mode_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        CleanedDocument(
            module="physics",
            file_name="physics.pdf",
            doc_hash="not-a-sha256",
            parser_version="2.0.0",
            pages=[],
        )

    with pytest.raises(ValidationError):
        CleanedPage(
            pdf_page_number=1,
            content="text",
            flags=_make_flags(char_count=4),
            source_mode="ocr",  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError):
        PageQualityFlags(
            char_count=-1,
            image_count=0,
            blank_math_spans=0,
            pua_glyph_count=0,
            needs_remediation=False,
        )

    with pytest.raises(ValidationError):
        PageQualityFlags(
            char_count=10,
            image_count=0,
            blank_math_spans=0,
            pua_glyph_count=0,
            needs_remediation=False,
            unexpected=True,  # type: ignore[call-arg]
        )


def test_cleaned_document_rejects_duplicate_or_unsorted_pages() -> None:
    flags = _make_flags(char_count=5)
    p2 = CleanedPage(pdf_page_number=2, content="two", flags=flags)
    p1 = CleanedPage(pdf_page_number=1, content="one", flags=flags)

    with pytest.raises(ValidationError):
        CleanedDocument(
            module="logic",
            file_name="logic.pdf",
            doc_hash=VALID_SHA256,
            parser_version="2.0.0",
            pages=[p2, p1],
        )

    with pytest.raises(ValidationError):
        CleanedDocument(
            module="logic",
            file_name="logic.pdf",
            doc_hash=VALID_SHA256,
            parser_version="2.0.0",
            pages=[p1, p1],
        )


def test_printed_page_number_blank_normalizes_to_none() -> None:
    page = CleanedPage(
        pdf_page_number=1,
        printed_page_number="   ",
        section_path=["  Chapter 1  ", "   "],
        content="",
        flags=_make_flags(char_count=0),
    )
    assert page.printed_page_number is None
    assert page.section_path == ["Chapter 1"]


def test_snapshot_roundtrip_persistence(tmp_path: Path) -> None:
    doc = CleanedDocument(
        module="history",
        file_name="history.pdf",
        doc_hash=VALID_SHA256,
        parser_version="2.0.0",
        pages=[
            CleanedPage(
                pdf_page_number=1,
                printed_page_number="1",
                section_path=["Unit One", "1.1. The Nature and Uses of History"],
                content="History is a systematic study of the past.",
                flags=_make_flags(char_count=42, pua_glyph_count=2),
                source_mode="native",
            )
        ],
    )

    saved_path = save_cleaned_document(doc, output_dir=tmp_path)
    assert saved_path == tmp_path / "history.json"
    assert saved_path.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    loaded = load_cleaned_document(saved_path)
    assert loaded == doc

    all_docs = load_all_cleaned_documents(tmp_path)
    assert all_docs == [doc]


def test_get_snapshot_path_rejects_unsafe_module_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        get_snapshot_path("../evil", output_dir=tmp_path)
    with pytest.raises(ValueError):
        get_snapshot_path("sub/module", output_dir=tmp_path)
    with pytest.raises(ValueError):
        get_snapshot_path("   ", output_dir=tmp_path)
