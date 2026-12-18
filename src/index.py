import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from api.config import get_settings
from src.chunk import chunk_document
from src.embeddings import EmbeddingClient, GeminiEmbeddingClient, verify_embedding_canary
from src.load import PARSER_VERSION, load_or_parse_pdf
from src.pg_store import ChunkStoreProtocol, PgChunkStore
from src.schemas import (
    CHUNKER_VERSION,
    DEFAULT_PROCESSED_DIR,
    CleanedDocument,
    load_all_cleaned_documents,
)


@dataclass
class IndexSyncStats:
    """Structured summary produced by Stage 3 textbook indexing."""

    docs_checked: int = 0
    docs_skipped: int = 0
    docs_reindexed: int = 0
    docs_deleted: int = 0
    chunks_embedded: int = 0
    total_chunks: int = 0
    embedding_model: str = ""
    embedding_dim: int = 0
    norm_min: float | None = None
    norm_max: float | None = None
    reindexed_modules: list[str] = field(default_factory=list)
    skipped_modules: list[str] = field(default_factory=list)
    deleted_doc_ids: list[str] = field(default_factory=list)


def _load_cleaned_documents_for_sync(
    raw_dir: Path,
    processed_dir: Path | None,
    parser_version: str = PARSER_VERSION,
) -> list[CleanedDocument]:
    pdf_files = sorted(raw_dir.glob("*.pdf")) if raw_dir.exists() else []
    if pdf_files:
        return [
            load_or_parse_pdf(
                pdf_path,
                processed_dir=processed_dir,
                parser_version=parser_version,
            )
            for pdf_path in pdf_files
        ]
    if processed_dir is not None:
        return load_all_cleaned_documents(processed_dir)
    return []


def _normalize_module_name(value: str) -> str:
    return value.strip().lower().replace(" ", "_")


def _update_norm_bounds(
    vectors: Sequence[Sequence[float]],
    norm_min: float | None,
    norm_max: float | None,
) -> tuple[float | None, float | None]:
    for vec in vectors:
        norm = math.sqrt(sum(float(val) * float(val) for val in vec))
        norm_min = norm if norm_min is None else min(norm_min, norm)
        norm_max = norm if norm_max is None else max(norm_max, norm)
    return norm_min, norm_max


def sync_textbooks_to_store(
    store: ChunkStoreProtocol,
    embedder: EmbeddingClient,
    *,
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path | None = DEFAULT_PROCESSED_DIR,
    modules: Sequence[str] | None = None,
    parser_version: str = PARSER_VERSION,
    chunker_version: str = CHUNKER_VERSION,
    delete_removed: bool = True,
    init_schema: bool = False,
    verify_canary: bool = False,
) -> IndexSyncStats:
    """Chunk cleaned documents and sync to Postgres using strict embed-before-delete."""
    if init_schema:
        store.ensure_schema()

    store.verify_embedding_compatibility(
        embedding_model=embedder.model_name,
        embedding_dim=embedder.dimensionality,
    )
    if verify_canary:
        verify_embedding_canary(embedder)

    cleaned_docs = _load_cleaned_documents_for_sync(
        raw_dir,
        processed_dir,
        parser_version=parser_version,
    )
    active_doc_ids = {doc.module for doc in cleaned_docs}

    deleted_doc_ids: list[str] = []
    if delete_removed and not modules:
        deleted_doc_ids = store.delete_removed_docs(active_doc_ids)

    if modules:
        allowed = {_normalize_module_name(mod) for mod in modules if mod.strip()}
        cleaned_docs = [
            doc for doc in cleaned_docs if _normalize_module_name(doc.module) in allowed
        ]

    existing_states = store.get_index_states()

    docs_skipped = 0
    docs_reindexed = 0
    chunks_embedded = 0
    norm_min: float | None = None
    norm_max: float | None = None
    reindexed_modules: list[str] = []
    skipped_modules: list[str] = []

    for cleaned_doc in cleaned_docs:
        records = chunk_document(cleaned_doc, chunker_version=chunker_version)
        existing = existing_states.get(cleaned_doc.module)
        if existing is not None and existing.matches(
            doc_hash=cleaned_doc.doc_hash,
            parser_version=cleaned_doc.parser_version,
            chunker_version=chunker_version,
            embedding_model=embedder.model_name,
            embedding_dim=embedder.dimensionality,
            chunk_count=len(records),
        ):
            docs_skipped += 1
            skipped_modules.append(cleaned_doc.module)
            continue

        # Embed all chunks BEFORE deleting/replacing the module's existing DB rows.
        print(f"Embedding {cleaned_doc.module} ({len(records)} chunks)...", flush=True)
        vectors = embedder.embed_documents([record.search_text for record in records]) if records else []
        norm_min, norm_max = _update_norm_bounds(vectors, norm_min, norm_max)

        store.replace_document_chunks(
            cleaned_doc.module,
            records,
            vectors,
            file_name=cleaned_doc.file_name,
            doc_hash=cleaned_doc.doc_hash,
            parser_version=cleaned_doc.parser_version,
            chunker_version=chunker_version,
            embedding_model=embedder.model_name,
            embedding_dim=embedder.dimensionality,
        )
        print(f"Indexed {cleaned_doc.module}: {len(records)} chunks stored.", flush=True)
        chunks_embedded += len(records)
        docs_reindexed += 1
        reindexed_modules.append(cleaned_doc.module)

    total_chunks = store.count_chunks()
    return IndexSyncStats(
        docs_checked=len(cleaned_docs),
        docs_skipped=docs_skipped,
        docs_reindexed=docs_reindexed,
        docs_deleted=len(deleted_doc_ids),
        chunks_embedded=chunks_embedded,
        total_chunks=total_chunks,
        embedding_model=embedder.model_name,
        embedding_dim=embedder.dimensionality,
        norm_min=norm_min,
        norm_max=norm_max,
        reindexed_modules=reindexed_modules,
        skipped_modules=skipped_modules,
        deleted_doc_ids=deleted_doc_ids,
    )


def main(argv: Sequence[str] | None = None) -> IndexSyncStats:
    parser = argparse.ArgumentParser(
        description="Index cleaned Stage 2 chunks into Neon Postgres (pgvector + tsvector)."
    )
    parser.add_argument(
        "--module",
        action="append",
        dest="modules",
        help="Optional module name(s) to index (e.g. --module physics). Preserves other modules.",
    )
    parser.add_argument(
        "--init-schema",
        action="store_true",
        help="Apply idempotent Postgres schema migration before syncing.",
    )
    parser.add_argument(
        "--verify-canary",
        action="store_true",
        help="Run an embedding canary check verifying dimensionality and L2 unit norms first.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    settings = get_settings()
    store = PgChunkStore(settings=settings)
    embedder = GeminiEmbeddingClient(settings=settings)
    stats = sync_textbooks_to_store(
        store,
        embedder,
        modules=args.modules,
        init_schema=bool(args.init_schema),
        verify_canary=bool(args.verify_canary),
    )
    print(
        f"Sync complete: checked={stats.docs_checked}, reindexed={stats.docs_reindexed}, "
        f"skipped={stats.docs_skipped}, deleted={stats.docs_deleted}, "
        f"chunks_embedded={stats.chunks_embedded}, total_chunks={stats.total_chunks}"
    )
    return stats


if __name__ == "__main__":
    main()
