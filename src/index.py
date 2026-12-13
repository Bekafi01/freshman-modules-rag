import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from api.config import Settings, resolve_gemini_api_key
from src.chunk import chunk_document
from src.load import PARSER_VERSION, load_or_parse_pdf
from src.schemas import (
    CHUNKER_VERSION,
    DEFAULT_PROCESSED_DIR,
    CleanedDocument,
    load_all_cleaned_documents,
)

DEFAULT_BATCH_SIZE = 100
DEFAULT_RATE_LIMIT_SECONDS = 62.0
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_CHROMA_DIR = Path("./chroma_db")
DEFAULT_COLLECTION_NAME = "freshman_modules"


class VectorStoreProtocol(Protocol):
    """Minimal vectorstore contract implemented by Chroma and in-memory test doubles."""

    def get(
        self,
        *,
        include: list[str] | None = None,
    ) -> dict[str, Any]: ...

    def delete(
        self,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> None: ...

    def add_documents(
        self,
        documents: list[Document],
        **kwargs: Any,
    ) -> list[str]: ...

    @property
    def _collection(self) -> Any: ...


@dataclass
class _IndexedFileState:
    ids: set[str] = field(default_factory=set)
    fingerprints: set[tuple[str | None, str | None, str | None]] = field(default_factory=set)
    source_modes_by_id: dict[str, str | None] = field(default_factory=dict)


def get_vectorstore(
    settings: Settings | None = None,
    *,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
) -> Chroma:
    """Create a Chroma vectorstore configured from Settings or default environment values."""
    embedding_model = (
        settings.gemini_embedding_model if settings is not None else DEFAULT_EMBEDDING_MODEL
    )
    resolved_dir = (
        persist_directory
        if persist_directory is not None
        else (settings.chroma_persist_dir if settings is not None else DEFAULT_CHROMA_DIR)
    )
    resolved_collection = (
        collection_name
        if collection_name is not None
        else (
            settings.chroma_collection_name
            if settings is not None
            else DEFAULT_COLLECTION_NAME
        )
    )
    api_key = resolve_gemini_api_key(settings=settings)
    embeddings = cast(Any, GoogleGenerativeAIEmbeddings)(
        model=embedding_model,
        google_api_key=api_key,
    )
    return Chroma(
        collection_name=resolved_collection,
        embedding_function=embeddings,
        persist_directory=str(resolved_dir),
    )


def sanitize_metadata_for_chroma(
    metadata: dict[str, Any],
) -> dict[str, str | int | float | bool]:
    """Convert Document metadata into Chroma-compatible scalar values."""
    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        elif isinstance(value, (list, tuple)):
            sanitized[key] = " > ".join(str(item) for item in value if str(item).strip())
        else:
            sanitized[key] = str(value)
    return sanitized


def _prepare_chunks_and_ids(chunks: Sequence[Document]) -> tuple[list[Document], list[str]]:
    """Sanitize chunk metadata and prefer Stage 2 chunk_id over legacy coordinate IDs."""
    prepared: list[Document] = []
    ids: list[str] = []
    module_counters: dict[str, int] = defaultdict(int)

    for fallback_idx, chunk in enumerate(chunks):
        clean_meta = sanitize_metadata_for_chroma(dict(chunk.metadata))
        module = str(clean_meta.get("module", "module")).lower()
        chunk_idx = module_counters[module]
        module_counters[module] = chunk_idx + 1

        explicit_chunk_id = clean_meta.get("chunk_id")
        if isinstance(explicit_chunk_id, str) and explicit_chunk_id.strip():
            doc_id = explicit_chunk_id.strip()
        else:
            page_number = int(clean_meta.get("page_number", 1))
            raw_start = clean_meta.get("start_index", fallback_idx)
            start_index = max(0, int(raw_start) if isinstance(raw_start, (int, float, str)) else 0)
            doc_id = f"{module}_p{page_number}_{start_index}_c{chunk_idx}"

        prepared.append(Document(page_content=chunk.page_content, metadata=clean_meta, id=doc_id))
        ids.append(doc_id)

    return prepared, ids


def _inspect_existing_files(vectorstore: VectorStoreProtocol) -> dict[str, _IndexedFileState]:
    """Read existing chunk IDs and document fingerprints grouped by stored file_name."""
    existing = vectorstore.get(include=["metadatas"])
    raw_ids = existing.get("ids") or []
    raw_metas = existing.get("metadatas") or []

    by_file: dict[str, _IndexedFileState] = defaultdict(_IndexedFileState)
    for doc_id, raw_meta in zip(raw_ids, raw_metas, strict=False):
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        stored_file = meta.get("file_name")
        if not isinstance(stored_file, str) or not stored_file.strip():
            module = meta.get("module")
            stored_file = f"{module}.pdf" if isinstance(module, str) and module.strip() else "__unknown__"

        state = by_file[stored_file]
        state.ids.add(str(doc_id))
        doc_hash = meta.get("doc_hash")
        parser_version = meta.get("parser_version")
        chunker_version = meta.get("chunker_version")
        source_mode = meta.get("source_mode")
        state.fingerprints.add(
            (
                str(doc_hash) if isinstance(doc_hash, str) and doc_hash else None,
                str(parser_version) if isinstance(parser_version, str) and parser_version else None,
                (
                    str(chunker_version)
                    if isinstance(chunker_version, str) and chunker_version
                    else None
                ),
            )
        )
        state.source_modes_by_id[str(doc_id)] = (
            str(source_mode) if isinstance(source_mode, str) and source_mode else None
        )

    return dict(by_file)


def _file_key_for_chunk(chunk: Document) -> str:
    file_name = chunk.metadata.get("file_name")
    if isinstance(file_name, str) and file_name.strip():
        return file_name
    module = chunk.metadata.get("module", "module")
    return f"{module}.pdf"


def _embed_chunks_in_batches(
    embedder: Any,
    chunks: Sequence[Document],
    batch_size: int,
    *,
    sleep_fn: Callable[[float], None],
    rate_limit_seconds: float,
) -> list[list[float]]:
    """Compute embeddings in rate-limited batches before mutating the vectorstore."""
    all_embeddings: list[list[float]] = []
    total = len(chunks)
    for start_idx in range(0, total, batch_size):
        end_idx = start_idx + batch_size
        batch_texts = [doc.page_content for doc in chunks[start_idx:end_idx]]
        batch_embeddings = embedder.embed_documents(batch_texts)
        all_embeddings.extend(batch_embeddings)
        print(f"Embedded {min(end_idx, total)}/{total} chunks")

        if end_idx < total and rate_limit_seconds > 0:
            sleep_fn(rate_limit_seconds)

    return all_embeddings


def _upsert_module_chunks(
    vectorstore: VectorStoreProtocol,
    file_name: str,
    matched_keys: list[str],
    file_chunks: list[Document],
    file_ids: list[str],
    batch_size: int,
    *,
    sleep_fn: Callable[[float], None],
    rate_limit_seconds: float,
) -> None:
    """Atomically replace one module's vectors, embedding before deleting when supported."""
    embedder = getattr(vectorstore, "_embedding_function", None)
    if embedder is not None and hasattr(embedder, "embed_documents"):
        embeddings = _embed_chunks_in_batches(
            embedder,
            file_chunks,
            batch_size=batch_size,
            sleep_fn=sleep_fn,
            rate_limit_seconds=rate_limit_seconds,
        )
        for stale_file_name in sorted(matched_keys):
            vectorstore.delete(where={"file_name": stale_file_name})
        collection = vectorstore._collection
        collection.add(
            ids=file_ids,
            embeddings=embeddings,
            documents=[doc.page_content for doc in file_chunks],
            metadatas=[dict(doc.metadata) for doc in file_chunks],
        )
        print(f"Indexed {len(file_chunks)}/{len(file_chunks)} chunks for {file_name}")
        return

    for stale_file_name in sorted(matched_keys):
        vectorstore.delete(where={"file_name": stale_file_name})

    total = len(file_chunks)
    for start_idx in range(0, total, batch_size):
        end_idx = start_idx + batch_size
        batch_chunks = file_chunks[start_idx:end_idx]
        batch_ids = file_ids[start_idx:end_idx]

        vectorstore.add_documents(documents=batch_chunks, ids=batch_ids)
        print(f"Indexed {min(end_idx, total)}/{total} chunks for {file_name}")

        if end_idx < total and rate_limit_seconds > 0:
            sleep_fn(rate_limit_seconds)


def index_documents(
    vectorstore: VectorStoreProtocol,
    chunks: Sequence[Document],
    batch_size: int = DEFAULT_BATCH_SIZE,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    rate_limit_seconds: float = DEFAULT_RATE_LIMIT_SECONDS,
) -> int:
    """Idempotently index chunks per module using embed-before-delete when fingerprints change."""
    if not chunks:
        return int(vectorstore._collection.count())

    prepared_chunks, all_ids = _prepare_chunks_and_ids(chunks)
    existing_by_file = _inspect_existing_files(vectorstore)

    grouped: dict[str, list[tuple[Document, str]]] = defaultdict(list)
    for chunk, doc_id in zip(prepared_chunks, all_ids, strict=True):
        grouped[_file_key_for_chunk(chunk)].append((chunk, doc_id))

    indexed_any = False
    for file_name, items in grouped.items():
        file_chunks = [item[0] for item in items]
        file_ids = [item[1] for item in items]
        first_meta = file_chunks[0].metadata
        target_hash = first_meta.get("doc_hash")
        target_parser = first_meta.get("parser_version")
        target_chunker = first_meta.get("chunker_version")
        target_fingerprint = (
            str(target_hash) if isinstance(target_hash, str) and target_hash else None,
            str(target_parser) if isinstance(target_parser, str) and target_parser else None,
            str(target_chunker) if isinstance(target_chunker, str) and target_chunker else None,
        )
        target_modes_by_id = {
            doc_id: (
                str(chunk.metadata["source_mode"])
                if isinstance(chunk.metadata.get("source_mode"), str)
                else None
            )
            for chunk, doc_id in items
        }

        matched_keys = [
            existing_name
            for existing_name in existing_by_file
            if existing_name.lower() == file_name.lower()
        ]
        is_unchanged = False
        if (
            matched_keys == [file_name]
            and target_fingerprint[0] is not None
            and target_fingerprint[1] is not None
            and target_fingerprint[2] is not None
        ):
            state = existing_by_file[file_name]
            is_unchanged = (
                state.fingerprints == {target_fingerprint}
                and state.ids == set(file_ids)
                and state.source_modes_by_id == target_modes_by_id
            )

        if is_unchanged:
            continue

        if indexed_any and rate_limit_seconds > 0:
            sleep_fn(rate_limit_seconds)

        _upsert_module_chunks(
            vectorstore,
            file_name,
            matched_keys,
            file_chunks,
            file_ids,
            batch_size=batch_size,
            sleep_fn=sleep_fn,
            rate_limit_seconds=rate_limit_seconds,
        )
        indexed_any = True

    if not indexed_any:
        print(
            "All chunks already indexed with matching doc_hash, parser_version, "
            "and chunker_version! Skipping API calls."
        )

    return int(vectorstore._collection.count())


def delete_removed_files(
    vectorstore: VectorStoreProtocol,
    active_file_names: set[str],
) -> list[str]:
    """Delete any indexed files whose file_name is no longer present in active_file_names."""
    existing_by_file = _inspect_existing_files(vectorstore)
    active_lower = {name.lower() for name in active_file_names}
    removed: list[str] = []

    for existing_file_name in sorted(existing_by_file):
        if existing_file_name == "__unknown__":
            continue
        if existing_file_name.lower() not in active_lower:
            vectorstore.delete(where={"file_name": existing_file_name})
            removed.append(existing_file_name)

    return removed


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


def sync_textbooks_to_vectorstore(
    vectorstore: VectorStoreProtocol,
    *,
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path | None = DEFAULT_PROCESSED_DIR,
    modules: Sequence[str] | None = None,
    chunker_version: str = CHUNKER_VERSION,
    batch_size: int = DEFAULT_BATCH_SIZE,
    delete_removed: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    rate_limit_seconds: float = DEFAULT_RATE_LIMIT_SECONDS,
) -> int:
    """Load CleanedDocument snapshots, delete removed PDFs, and upsert changed modules."""
    cleaned_docs = _load_cleaned_documents_for_sync(raw_dir, processed_dir)
    active_file_names = {doc.file_name for doc in cleaned_docs}

    if delete_removed and not modules:
        removed = delete_removed_files(vectorstore, active_file_names)
        for name in removed:
            print(f"Deleted stale chunks for removed textbook: {name}")

    if modules:
        allowed = {m.strip().lower() for m in modules if m.strip()}
        cleaned_docs = [doc for doc in cleaned_docs if doc.module.lower() in allowed]

    chunks: list[Document] = []
    for cleaned_doc in cleaned_docs:
        records = chunk_document(cleaned_doc, chunker_version=chunker_version)
        chunks.extend(record.to_langchain_document() for record in records)

    return index_documents(
        vectorstore,
        chunks,
        batch_size=batch_size,
        sleep_fn=sleep_fn,
        rate_limit_seconds=rate_limit_seconds,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Index cleaned textbook chunks into ChromaDB.")
    parser.add_argument(
        "--module",
        action="append",
        dest="modules",
        help="Optional module name(s) to index (e.g. --module physics). Preserves other modules.",
    )
    args = parser.parse_args()

    store = get_vectorstore()
    total_indexed = sync_textbooks_to_vectorstore(store, modules=args.modules)
    print(f"Total chunks in database: {total_indexed}")
