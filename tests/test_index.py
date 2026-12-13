from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document

from src.index import (
    delete_removed_files,
    index_documents,
    sanitize_metadata_for_chroma,
    sync_textbooks_to_vectorstore,
)
from src.schemas import CleanedDocument, CleanedPage, PageQualityFlags, save_cleaned_document


@dataclass
class _FakeCollection:
    store: "_FakeVectorStore"

    def count(self) -> int:
        return len(self.store.records)

    def add(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        self.store.calls.append(("collection_add", list(ids)))
        for doc_id, text, meta in zip(ids, documents, metadatas, strict=True):
            self.store.records[doc_id] = Document(page_content=text, metadata=meta)


@dataclass
class _FakeVectorStore:
    records: dict[str, Document] = field(default_factory=dict)
    calls: list[tuple[str, Any]] = field(default_factory=list)

    @property
    def _collection(self) -> _FakeCollection:
        return _FakeCollection(self)

    def get(
        self,
        ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        selected_ids = list(self.records) if ids is None else [i for i in ids if i in self.records]
        if where:
            selected_ids = [
                doc_id
                for doc_id in selected_ids
                if all(self.records[doc_id].metadata.get(k) == v for k, v in where.items())
            ]
        return {
            "ids": selected_ids,
            "documents": [self.records[i].page_content for i in selected_ids],
            "metadatas": [dict(self.records[i].metadata) for i in selected_ids],
        }

    def delete(
        self,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        where = kwargs.get("where")
        self.calls.append(("delete", {"ids": ids, "where": where}))
        if ids is not None:
            for doc_id in ids:
                self.records.pop(doc_id, None)
        if isinstance(where, dict):
            to_remove = [
                doc_id
                for doc_id, doc in self.records.items()
                if all(doc.metadata.get(k) == v for k, v in where.items())
            ]
            for doc_id in to_remove:
                self.records.pop(doc_id, None)

    def add_documents(
        self,
        documents: list[Document],
        **kwargs: Any,
    ) -> list[str]:
        ids = kwargs.get("ids")
        assert isinstance(ids, list)
        self.calls.append(("add_documents", list(ids)))
        for doc_id, doc in zip(ids, documents, strict=True):
            self.records[doc_id] = doc
        return list(ids)


def _chunk(
    text: str,
    *,
    module: str = "physics",
    file_name: str = "physics.pdf",
    doc_hash: str = "a" * 64,
    parser_version: str = "2.1.0",
    chunker_version: str = "2.0.0",
    page_number: int = 1,
    start_index: int = 0,
    source_mode: str = "native",
    chunk_id: str | None = None,
) -> Document:
    meta: dict[str, Any] = {
        "module": module,
        "file_name": file_name,
        "doc_hash": doc_hash,
        "parser_version": parser_version,
        "chunker_version": chunker_version,
        "page": page_number - 1,
        "page_number": page_number,
        "printed_page_number": None,
        "section_path": ["Chapter 1", "1.1 Intro"],
        "source_mode": source_mode,
        "needs_remediation": False,
        "start_index": start_index,
    }
    if chunk_id is not None:
        meta["chunk_id"] = chunk_id
    return Document(page_content=text, metadata=meta)


def test_sanitize_metadata_converts_lists_and_drops_none() -> None:
    cleaned = sanitize_metadata_for_chroma(
        {
            "module": "physics",
            "printed_page_number": None,
            "section_path": ["CHAPTER ONE", "1.1. Units"],
            "page_number": 1,
        }
    )
    assert cleaned == {
        "module": "physics",
        "section_path": "CHAPTER ONE > 1.1. Units",
        "page_number": 1,
    }


def test_index_documents_is_idempotent_and_deletes_before_upsert_on_change() -> None:
    store = _FakeVectorStore()
    chunks_v1 = [
        _chunk("Chunk one content", doc_hash="a" * 64, page_number=1, start_index=0),
        _chunk("Chunk two content", doc_hash="a" * 64, page_number=2, start_index=0),
    ]

    # 1. Initial index: inserts without delete
    count1 = index_documents(store, chunks_v1, rate_limit_seconds=0)
    assert count1 == 2
    assert [op for op, _ in store.calls] == ["add_documents"]
    first_meta = store.records["physics_p1_0_c0"].metadata
    assert first_meta["doc_hash"] == "a" * 64
    assert first_meta["parser_version"] == "2.1.0"
    assert first_meta["section_path"] == "Chapter 1 > 1.1 Intro"

    # 2. Re-run with identical doc_hash and parser_version: zero deletes or embeds
    store.calls.clear()
    count2 = index_documents(store, chunks_v1, rate_limit_seconds=0)
    assert count2 == 2
    assert store.calls == []

    # 3. Hash changed (and fewer chunks produced): deletes old file_name BEFORE upserting new chunk
    store.calls.clear()
    chunks_v2 = [
        _chunk("Updated single chunk", doc_hash="b" * 64, page_number=1, start_index=0),
    ]
    count3 = index_documents(store, chunks_v2, rate_limit_seconds=0)
    assert count3 == 1
    assert store.calls == [
        ("delete", {"ids": None, "where": {"file_name": "physics.pdf"}}),
        ("add_documents", ["physics_p1_0_c0"]),
    ]
    assert store.records["physics_p1_0_c0"].metadata["doc_hash"] == "b" * 64


def test_index_documents_purges_case_variant_and_legacy_chunks() -> None:
    store = _FakeVectorStore(
        records={
            "physics_p1_0_c0": Document(
                page_content="Legacy chunk without doc_hash",
                metadata={"module": "Physics", "file_name": "Physics.pdf", "page_number": 1},
            ),
            "physics_p99_0_c99": Document(
                page_content="Extra legacy chunk",
                metadata={"module": "Physics", "file_name": "Physics.pdf", "page_number": 99},
            ),
        }
    )

    new_chunks = [_chunk("Fresh physics chunk", doc_hash="c" * 64)]
    count = index_documents(store, new_chunks, rate_limit_seconds=0)
    assert count == 1
    assert store.calls[0] == ("delete", {"ids": None, "where": {"file_name": "Physics.pdf"}})
    assert "physics_p99_0_c99" not in store.records


def test_delete_removed_files_and_sync_from_snapshots(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    processed_dir.mkdir()

    snap = CleanedDocument(
        module="history",
        file_name="history.pdf",
        doc_hash="d" * 64,
        parser_version="2.1.0",
        pages=[
            CleanedPage(
                pdf_page_number=1,
                printed_page_number="1",
                section_path=["Unit One"],
                content="Ethiopian history overview.",
                flags=PageQualityFlags(
                    char_count=27,
                    image_count=0,
                    blank_math_spans=0,
                    pua_glyph_count=0,
                    needs_remediation=False,
                ),
                source_mode="native",
            )
        ],
    )
    save_cleaned_document(snap, output_dir=processed_dir)

    store = _FakeVectorStore(
        records={
            "removed_p1_0_c0": Document(
                page_content="Old removed book",
                metadata={"module": "removed", "file_name": "removed.pdf", "doc_hash": "e" * 64},
            )
        }
    )

    removed = delete_removed_files(store, {"history.pdf"})
    assert removed == ["removed.pdf"]
    assert "removed_p1_0_c0" not in store.records

    # Sync directly from processed_dir snapshots when raw_dir has no PDFs
    store.records["stale_p1_0_c0"] = Document(
        page_content="Stale PDF chunk",
        metadata={"module": "stale", "file_name": "stale.pdf"},
    )
    total = sync_textbooks_to_vectorstore(
        store,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        rate_limit_seconds=0,
    )
    assert total == 1
    assert "stale_p1_0_c0" not in store.records
    synced_id = next(iter(store.records))
    synced_doc = store.records[synced_id]
    assert synced_doc.metadata["doc_hash"] == "d" * 64
    assert synced_doc.metadata["chunker_version"] == "2.0.0"
    assert synced_doc.metadata["chunk_id"] == synced_id
    assert synced_doc.metadata["display_content"] == "Ethiopian history overview."


def test_chunker_version_bump_triggers_delete_before_upsert(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    processed_dir.mkdir()

    snap = CleanedDocument(
        module="physics",
        file_name="physics.pdf",
        doc_hash="f" * 64,
        parser_version="2.1.0",
        pages=[
            CleanedPage(
                pdf_page_number=1,
                content="Thermodynamics deals with heat and work.",
                flags=PageQualityFlags(
                    char_count=40,
                    image_count=0,
                    blank_math_spans=0,
                    pua_glyph_count=0,
                    needs_remediation=False,
                ),
            )
        ],
    )
    save_cleaned_document(snap, output_dir=processed_dir)
    store = _FakeVectorStore()

    count1 = sync_textbooks_to_vectorstore(
        store,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        chunker_version="2.0.0",
        rate_limit_seconds=0,
    )
    assert count1 == 1
    old_id = next(iter(store.records))

    # Re-sync with same chunker_version -> no-op
    store.calls.clear()
    sync_textbooks_to_vectorstore(
        store,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        chunker_version="2.0.0",
        rate_limit_seconds=0,
    )
    assert store.calls == []

    # Bump chunker_version -> deletes old physics.pdf chunks before upserting new ones
    count2 = sync_textbooks_to_vectorstore(
        store,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        chunker_version="2.1.0",
        rate_limit_seconds=0,
    )
    assert count2 == 1
    new_id = next(iter(store.records))
    assert new_id != old_id
    assert store.calls == [
        ("delete", {"ids": None, "where": {"file_name": "physics.pdf"}}),
        ("add_documents", [new_id]),
    ]
    assert store.records[new_id].metadata["chunker_version"] == "2.1.0"


def test_embed_before_delete_preserves_vectors_on_quota_failure() -> None:
    class _FailingEmbedder:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    @dataclass
    class _EmbedderBackedStore(_FakeVectorStore):
        _embedding_function: Any = field(default_factory=_FailingEmbedder)

    store = _EmbedderBackedStore(
        records={
            "physics_p1_0_c0": _chunk("Existing physics chunk", doc_hash="1" * 64),
            "history_p1_0_c0": _chunk(
                "Existing history chunk",
                module="history",
                file_name="history.pdf",
                doc_hash="2" * 64,
            ),
        }
    )

    with pytest.raises(RuntimeError, match="429 RESOURCE_EXHAUSTED"):
        index_documents(
            store,
            [_chunk("Updated physics chunk", doc_hash="3" * 64)],
            rate_limit_seconds=0,
        )

    assert "physics_p1_0_c0" in store.records
    assert "history_p1_0_c0" in store.records
    assert store.calls == []


def test_sync_single_module_preserves_other_modules(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    processed_dir.mkdir()

    for mod, h in (("physics", "a" * 64), ("history", "b" * 64)):
        save_cleaned_document(
            CleanedDocument(
                module=mod,
                file_name=f"{mod}.pdf",
                doc_hash=h,
                parser_version="2.1.0",
                pages=[
                    CleanedPage(
                        pdf_page_number=1,
                        content=f"Content for {mod}",
                        flags=PageQualityFlags(
                            char_count=20,
                            image_count=0,
                            blank_math_spans=0,
                            pua_glyph_count=0,
                            needs_remediation=False,
                        ),
                    )
                ],
            ),
            output_dir=processed_dir,
        )

    store = _FakeVectorStore(
        records={
            "logic_p1_0_c0": _chunk(
                "Existing logic chunk",
                module="logic",
                file_name="logic.pdf",
                doc_hash="c" * 64,
            )
        }
    )

    total = sync_textbooks_to_vectorstore(
        store,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        modules=["physics"],
        rate_limit_seconds=0,
    )
    assert total == 2
    assert any(doc.metadata.get("module") == "physics" for doc in store.records.values())
    assert "logic_p1_0_c0" in store.records
    assert not any(doc.metadata.get("module") == "history" for doc in store.records.values())
