import os
import re
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SourceMode = Literal["native", "remediated"]

DEFAULT_PROCESSED_DIR = Path("data/processed")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_MODULE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class PageQualityFlags(BaseModel):
    """Quality diagnostics and remediation trigger flags for an extracted PDF page."""

    model_config = ConfigDict(extra="forbid")

    char_count: int = Field(
        ge=0,
        description="Character count of the cleaned page content.",
    )
    image_count: int = Field(
        ge=0,
        description="Count of embedded images detected on the page.",
    )
    blank_math_spans: int = Field(
        ge=0,
        description="Count of whitespace-only spans rendered in math fonts.",
    )
    pua_glyph_count: int = Field(
        ge=0,
        description="Count of Unicode Private Use Area characters in raw page spans.",
    )
    needs_remediation: bool = Field(
        description="True when native extraction signals degraded text or missing equations.",
    )


class CleanedPage(BaseModel):
    """Normalized page-level extraction record inside a cleaned textbook snapshot."""

    model_config = ConfigDict(extra="forbid")

    pdf_page_number: int = Field(
        ge=1,
        description="1-based page number within the source PDF.",
    )
    printed_page_number: str | None = Field(
        default=None,
        description="Printed page label from the textbook page (e.g. '72', 'ii'), or None.",
    )
    section_path: list[str] = Field(
        default_factory=list,
        description="Hierarchical section breadcrumbs active on this page.",
    )
    content: str = Field(
        description="Cleaned page text with headers/footers stripped.",
    )
    flags: PageQualityFlags = Field(
        description="Page extraction quality metrics and remediation status.",
    )
    source_mode: SourceMode = Field(
        default="native",
        description="Origin of page content: 'native' parser output or 'remediated' output.",
    )

    @field_validator("printed_page_number", mode="before")
    @classmethod
    def _normalize_printed_page_number(cls, value: object) -> str | None:
        if value is None:
            return None
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        raise ValueError("printed_page_number must be a string, integer, or None.")

    @field_validator("section_path")
    @classmethod
    def _clean_section_path(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item.strip()]


class CleanedDocument(BaseModel):
    """Complete cleaned textbook snapshot persisted to data/processed/."""

    model_config = ConfigDict(extra="forbid")

    module: str = Field(
        min_length=1,
        description="Normalized textbook module identifier (e.g. 'physics', 'history').",
    )
    file_name: str = Field(
        min_length=1,
        description="Source PDF filename (e.g. 'physics.pdf').",
    )
    doc_hash: str = Field(
        description="Lowercase SHA-256 hex digest of the source PDF file.",
    )
    parser_version: str = Field(
        min_length=1,
        description="Version string of the parser that produced this snapshot.",
    )
    pages: list[CleanedPage] = Field(
        default_factory=list,
        description="Ordered page records for the document.",
    )

    @field_validator("module", "file_name", "parser_version")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank.")
        return stripped

    @field_validator("doc_hash")
    @classmethod
    def _validate_sha256_hex(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not _SHA256_HEX_RE.fullmatch(normalized):
            raise ValueError("doc_hash must be a valid 64-character SHA-256 hexadecimal digest.")
        return normalized

    @model_validator(mode="after")
    def _validate_page_order(self) -> "CleanedDocument":
        prev_page = 0
        for page in self.pages:
            if page.pdf_page_number <= prev_page:
                raise ValueError(
                    "pages must have strictly increasing, unique pdf_page_number values."
                )
            prev_page = page.pdf_page_number
        return self

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def remediation_page_numbers(self) -> list[int]:
        return [page.pdf_page_number for page in self.pages if page.flags.needs_remediation]


def get_snapshot_path(module: str, output_dir: Path = DEFAULT_PROCESSED_DIR) -> Path:
    """Return the canonical snapshot JSON path for a module inside output_dir."""
    normalized = module.strip()
    if not _SAFE_MODULE_RE.fullmatch(normalized) or ".." in normalized:
        raise ValueError(f"Unsafe or invalid module name for snapshot path: {module!r}")
    return output_dir / f"{normalized}.json"


def save_cleaned_document(
    document: CleanedDocument,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
) -> Path:
    """Persist a CleanedDocument snapshot atomically as JSON in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = get_snapshot_path(document.module, output_dir=output_dir)
    payload = document.model_dump_json(indent=2) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{document.module}-",
        suffix=".tmp",
        dir=output_dir,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
        tmp_path.replace(target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return target_path


def load_cleaned_document(snapshot_path: Path) -> CleanedDocument:
    """Load and validate a CleanedDocument snapshot from disk."""
    raw = snapshot_path.read_text(encoding="utf-8")
    return CleanedDocument.model_validate_json(raw)


def load_all_cleaned_documents(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> list[CleanedDocument]:
    """Load and validate all JSON snapshots from processed_dir sorted by filename."""
    if not processed_dir.exists():
        return []
    return [
        load_cleaned_document(snapshot_path)
        for snapshot_path in sorted(processed_dir.glob("*.json"))
    ]
