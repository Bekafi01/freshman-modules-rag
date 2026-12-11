import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pymupdf
import pytest

from src.load import (
    PARSER_VERSION,
    clean_text,
    compute_doc_hash,
    load_single_pdf,
    parse_pdf,
    process_and_save_pdf,
    to_langchain_documents,
)
from src.schemas import load_cleaned_document


def _build_synthetic_pdf(
    pdf_path: Path,
    pages_spec: list[dict[str, object]],
) -> Path:
    """Create a minimal multi-page PDF with controlled headings, footers, and anomalies."""
    mu = cast(Any, pymupdf)
    doc = mu.open()
    for spec in pages_spec:
        page = doc.new_page(width=595, height=842)
        header = spec.get("header")
        if isinstance(header, str):
            page.insert_text((72, 35), header, fontsize=10)

        footer = spec.get("footer")
        if isinstance(footer, str):
            page.insert_text((290, 800), footer, fontsize=10)

        y = 90.0
        headings = spec.get("headings", [])
        if isinstance(headings, list):
            for text, size, fontname in headings:
                page.insert_text((72, y), str(text), fontsize=float(size), fontname=str(fontname))
                y += 24.0

        body = spec.get("body")
        if isinstance(body, str):
            page.insert_text((72, y), body, fontsize=11, fontname="helv")
            y += 24.0

        extra_spans = spec.get("extra_spans", [])
        if isinstance(extra_spans, list):
            for text, fontname in extra_spans:
                page.insert_text((72, y), str(text), fontsize=11, fontname=str(fontname))
                y += 18.0

        if spec.get("with_image"):
            pix = mu.Pixmap(mu.csRGB, mu.IRect(0, 0, 8, 8), False)
            pix.clear_with(128)
            page.insert_image(mu.Rect(72, y, 140, y + 60), pixmap=pix)

    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_clean_text_normalizes_bullets_hyphens_and_whitespace() -> None:
    raw = "\uf0d8 First   item\n\n\n\nSecond intro-\nduction\t\there."
    cleaned = clean_text(raw)
    assert cleaned == "➢ First item\n\nSecond introduction here."


def test_parse_pdf_extracts_contract_metadata_sections_and_flags(tmp_path: Path) -> None:
    pdf_path = _build_synthetic_pdf(
        tmp_path / "sample_physics.pdf",
        [
            {
                "footer": "ii",
                "headings": [("MODULE OVERVIEW", 16, "hebo")],
                "body": "Welcome to the course.",
            },
            {
                "footer": "1",
                "headings": [
                    ("CHAPTER ONE", 16, "hebo"),
                    ("PRELIMINARIES", 16, "hebo"),
                    ("1.1. Units and Measurement", 14, "hebo"),
                ],
                "body": "Physical quantities are measured in SI units.",
            },
            {
                "footer": "2",
                "body": "Continuation page inheriting active section path.",
            },
            {
                "footer": "3",
                "with_image": True,
                "body": "Fig 1",
            },
        ],
    )

    expected_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    assert compute_doc_hash(pdf_path) == expected_hash

    doc = parse_pdf(pdf_path)
    assert doc.module == "sample_physics"
    assert doc.file_name == "sample_physics.pdf"
    assert doc.doc_hash == expected_hash
    assert doc.parser_version == PARSER_VERSION
    assert doc.page_count == 4

    p1, p2, p3, p4 = doc.pages
    assert p1.pdf_page_number == 1
    assert p1.printed_page_number == "ii"
    assert p1.section_path == ["MODULE OVERVIEW"]
    assert p1.flags.needs_remediation is False
    assert p1.source_mode == "native"

    assert p2.pdf_page_number == 2
    assert p2.printed_page_number == "1"
    assert p2.section_path == [
        "CHAPTER ONE: PRELIMINARIES",
        "1.1. Units and Measurement",
    ]
    assert "Physical quantities are measured in SI units." in p2.content
    assert p2.flags.char_count == len(p2.content)

    assert p3.printed_page_number == "2"
    assert p3.section_path == p2.section_path

    # Low character count combined with an image triggers remediation
    assert p4.flags.image_count == 1
    assert p4.flags.char_count < 100
    assert p4.flags.needs_remediation is True
    assert doc.remediation_page_numbers == [4]


def test_parse_pdf_strips_repeating_running_headers(tmp_path: Path) -> None:
    banner = "By: Teklay G. (AkU), Adane T. (MU)"
    pages: list[dict[str, object]] = [
        {
            "header": banner,
            "footer": f"Page {i}",
            "body": f"Body paragraph on page {i}.",
        }
        for i in range(1, 5)
    ]
    pdf_path = _build_synthetic_pdf(tmp_path / "sample_logic.pdf", pages)
    doc = parse_pdf(pdf_path)

    for idx, page in enumerate(doc.pages, start=1):
        assert page.printed_page_number == str(idx)
        assert banner not in page.content
        assert f"Page {idx}" not in page.content
        assert f"Body paragraph on page {idx}." in page.content


def test_process_and_save_pdf_and_langchain_conversion(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    pdf_path = _build_synthetic_pdf(
        raw_dir / "mini_module.pdf",
        [
            {
                "footer": "1",
                "headings": [("Chapter 1: Intro", 16, "hebo")],
                "body": "Hello textbook world.",
            }
        ],
    )

    doc, snapshot_path = process_and_save_pdf(pdf_path, output_dir=processed_dir)
    assert snapshot_path == processed_dir / "mini_module.json"
    reloaded = load_cleaned_document(snapshot_path)
    assert reloaded == doc

    lc_docs = to_langchain_documents(doc)
    assert len(lc_docs) == 1
    assert lc_docs[0].metadata["module"] == "mini_module"
    assert lc_docs[0].metadata["page_number"] == 1
    assert lc_docs[0].metadata["printed_page_number"] == "1"
    assert lc_docs[0].metadata["doc_hash"] == doc.doc_hash
    assert lc_docs[0].metadata["source_mode"] == "native"

    compat_docs = load_single_pdf(pdf_path)
    assert len(compat_docs) == 1
    assert compat_docs[0].page_content == lc_docs[0].page_content


def test_blank_math_spans_and_pua_glyphs_remediation_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "stub_math.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%stub\n")

    class _FakePage:
        def __init__(self, page_dict: dict[str, Any]) -> None:
            self._page_dict = page_dict
            self.rect = SimpleNamespace(height=842.0)

        def get_text(self, mode: str) -> dict[str, Any]:
            assert mode == "dict"
            return self._page_dict

        def get_images(self, full: bool = False) -> list[object]:
            return []

    class _FakeDoc:
        def __init__(self, pages: list[_FakePage]) -> None:
            self._pages = pages

        def __enter__(self) -> "_FakeDoc":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def __iter__(self) -> Any:
            return iter(self._pages)

    def _span(text: str, font: str) -> dict[str, Any]:
        return {"text": text, "font": font, "size": 12.0, "flags": 0}

    def _line(spans: list[dict[str, Any]], y: float) -> dict[str, Any]:
        return {"bbox": [72.0, y, 400.0, y + 14.0], "spans": spans}

    def _block(lines: list[dict[str, Any]], y: float) -> dict[str, Any]:
        return {"type": 0, "bbox": [72.0, y, 400.0, y + 20.0], "lines": lines}

    bullet_only_page = _FakePage(
        {
            "blocks": [
                _block(
                    [_line([_span("\uf0d8", "Wingdings"), _span(" Regular bullet prose", "Times New Roman")], 100.0)],
                    100.0,
                )
            ]
        }
    )
    blank_math_page = _FakePage(
        {
            "blocks": [
                _block(
                    [_line([_span("Where ", "Times New Roman"), _span("      ", "Cambria Math"), _span(" is force.", "Times New Roman")], 100.0)],
                    100.0,
                )
            ]
        }
    )
    unmapped_pua_page = _FakePage(
        {
            "blocks": [
                _block(
                    [_line([_span("F ", "Times New Roman"), _span("\uf03d", "Symbol"), _span(" ma", "Times New Roman")], 100.0)],
                    100.0,
                )
            ]
        }
    )

    monkeypatch.setattr(
        pymupdf,
        "open",
        lambda _path: _FakeDoc([bullet_only_page, blank_math_page, unmapped_pua_page]),
    )

    doc = parse_pdf(pdf_path)
    p1, p2, p3 = doc.pages

    # Known Wingdings bullet PUA glyph is normalized and does not require remediation
    assert p1.flags.pua_glyph_count == 1
    assert p1.flags.blank_math_spans == 0
    assert p1.flags.needs_remediation is False
    assert p1.content.startswith("➢")

    # Whitespace-only Cambria Math span triggers remediation
    assert p2.flags.blank_math_spans == 1
    assert p2.flags.needs_remediation is True

    # Unmapped math/operator PUA glyph triggers remediation
    assert p3.flags.pua_glyph_count == 1
    assert p3.flags.needs_remediation is True


def test_real_physics_pdf_flags_blank_math_and_pua_if_present() -> None:
    physics_pdf = Path("data/raw/physics.pdf")
    if not physics_pdf.is_file():
        pytest.skip("Raw physics.pdf not available in workspace.")

    doc = parse_pdf(physics_pdf)
    assert doc.page_count == 201
    assert doc.pages[0].printed_page_number is None
    assert doc.pages[1].printed_page_number == "ii"
    archimedes_page = doc.pages[79]
    assert archimedes_page.pdf_page_number == 80
    assert archimedes_page.printed_page_number == "72"
    assert archimedes_page.flags.blank_math_spans > 0
    assert archimedes_page.flags.needs_remediation is True
    assert archimedes_page.source_mode == "native"
