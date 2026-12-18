import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SourceMode = Literal["native", "remediated"]
BlockType = Literal["prose", "table", "math", "code", "list", "mixed"]
ChunkSourceMode = Literal["native", "remediated", "mixed"]

CHUNKER_VERSION = "2.0.0"

DEFAULT_PROCESSED_DIR = Path("data/processed")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_MODULE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def compute_text_sha256(text: str) -> str:
    """Return the lowercase SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def derive_chunk_id(
    doc_id: str,
    chunker_version: str,
    chunk_index: int,
    chunk_hash: str,
) -> str:
    """Derive a deterministic 24-hex-character chunk ID."""
    payload = f"{doc_id}:{chunker_version}:{chunk_index}:{chunk_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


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


class ChunkRecord(BaseModel):
    """Hybrid-ready, token-bounded chunk record with dual text views and neighbor links."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1, description="Deterministic 24-char SHA-256 chunk ID.")
    doc_id: str = Field(min_length=1, description="Normalized module identifier.")
    file_name: str = Field(min_length=1, description="Original PDF filename.")
    doc_hash: str = Field(description="Lowercase SHA-256 hex digest of source PDF.")
    parser_version: str = Field(min_length=1, description="Stage 1 parser version.")
    chunker_version: str = Field(default=CHUNKER_VERSION, min_length=1)
    chunk_hash: str = Field(description="Lowercase SHA-256 hex digest of search_text.")

    content: str = Field(min_length=1, description="Clean body text for prompt stitching & UI.")
    search_text: str = Field(min_length=1, description="Context-enriched text for dense & BM25 indexing.")

    chunk_index: int = Field(ge=0, description="0-based contiguous chunk index within doc_id.")
    prev_chunk_id: str | None = Field(default=None)
    next_chunk_id: str | None = Field(default=None)

    section_path: list[str] = Field(default_factory=list)
    block_type: BlockType
    token_count: int = Field(ge=1, description="Token count of search_text (cl100k_base).")
    content_token_count: int = Field(ge=1, description="Token count of content (cl100k_base).")

    page_number: int = Field(ge=1, description="Compatibility alias equal to page_start.")
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    printed_page_start: str | None = Field(default=None)
    printed_page_end: str | None = Field(default=None)
    source_mode: ChunkSourceMode

    @field_validator(
        "chunk_id",
        "doc_id",
        "file_name",
        "parser_version",
        "chunker_version",
        "content",
        "search_text",
    )
    @classmethod
    def _require_non_blank_chunk_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be blank.")
        return value

    @field_validator("doc_hash", "chunk_hash")
    @classmethod
    def _validate_chunk_sha256(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not _SHA256_HEX_RE.fullmatch(normalized):
            raise ValueError("Hash must be a valid 64-character SHA-256 hexadecimal digest.")
        return normalized

    @field_validator("printed_page_start", "printed_page_end", mode="before")
    @classmethod
    def _normalize_optional_printed_page(cls, value: object) -> str | None:
        if value is None:
            return None
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        raise ValueError("printed_page must be a string, integer, or None.")

    @field_validator("section_path")
    @classmethod
    def _clean_chunk_section_path(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item.strip()]

    @model_validator(mode="after")
    def _validate_page_bounds(self) -> "ChunkRecord":
        if self.page_end < self.page_start:
            raise ValueError("page_end must be >= page_start.")
        if self.page_number != self.page_start:
            raise ValueError("page_number must equal page_start.")
        return self

    def to_langchain_document(self) -> Document:
        """Convert to a LangChain Document with Chroma-safe scalar metadata."""
        metadata: dict[str, str | int | float | bool] = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "module": self.doc_id,
            "file_name": self.file_name,
            "doc_hash": self.doc_hash,
            "parser_version": self.parser_version,
            "chunker_version": self.chunker_version,
            "chunk_hash": self.chunk_hash,
            "chunk_index": self.chunk_index,
            "section_path": " > ".join(self.section_path),
            "block_type": self.block_type,
            "token_count": self.token_count,
            "content_token_count": self.content_token_count,
            "page": self.page_start - 1,
            "page_number": self.page_number,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "source_mode": self.source_mode,
            "display_content": self.content,
        }
        if self.prev_chunk_id is not None:
            metadata["prev_chunk_id"] = self.prev_chunk_id
        if self.next_chunk_id is not None:
            metadata["next_chunk_id"] = self.next_chunk_id
        if self.printed_page_start is not None:
            metadata["printed_page_start"] = self.printed_page_start
        if self.printed_page_end is not None:
            metadata["printed_page_end"] = self.printed_page_end

        return Document(
            page_content=self.search_text,
            metadata=metadata,
            id=self.chunk_id,
        )


class ChunkingStats(BaseModel):
    """Aggregate telemetry produced by chunking one or more CleanedDocuments."""

    model_config = ConfigDict(extra="forbid")

    docs_in: int = Field(ge=0)
    chunks_out: int = Field(ge=0)
    skipped_pages: int = Field(ge=0)
    orphan_merges: int = Field(ge=0)
    tables_atomic: int = Field(ge=0)
    tables_split: int = Field(ge=0)
    min_tokens: int = Field(ge=0)
    p50_tokens: int = Field(ge=0)
    p95_tokens: int = Field(ge=0)
    max_tokens: int = Field(ge=0)
