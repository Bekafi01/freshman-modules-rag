from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from src.embeddings import normalize_l2
from src.index import IndexSyncStats, sync_textbooks_to_store
from src.pg_store import IndexedDocumentState, check_embedding_compatibility
from src.schemas import (
    ChunkRecord,
    CleanedDocument,
    CleanedPage,
    PageQualityFlags,
    save_cleaned_document,
)


@dataclass
class _FakeEmbedder:
    model_name: str = "models/gemini-embedding-001"
    dimensionality: int = 128
    fail_on_call: int | None = None
    embed_calls: list[list[str]] = field(default_factory=list)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        call_num = len(self.embed_calls) + 1
        self.embed_calls.append(list(texts))
        if self.fail_on_call == call_num:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        vectors: list[list[float]] = []
        for idx, _ in enumerate(texts):
            raw = [0.0] * self.dimensionality
            raw[0] = float(idx + 1)
            raw[1] = 1.0
            vectors.append(normalize_l2(raw))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        _ = text
        return normalize_l2([1.0] + [0.0] * (self.dimensionality - 1))

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


@dataclass
class _FakeChunkStore:
    chunks_by_doc: dict[str, list[ChunkRecord]] = field(default_factory=dict)
    vectors_by_doc: dict[str, list[list[float]]] = field(default_factory=dict)
    states: dict[str, IndexedDocumentState] = field(default_factory=dict)
    ops: list[tuple[str, Any]] = field(default_factory=list)

    def ensure_schema(self) -> None:
        self.ops.append(("ensure_schema", None))

    def get_index_states(self) -> dict[str, IndexedDocumentState]:
        return dict(self.states)

    def replace_document_chunks(
        self,
        doc_id: str,
        records: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
        *,
        file_name: str,
        doc_hash: str,
        parser_version: str,
        chunker_version: str,
        embedding_model: str,
        embedding_dim: int,
    ) -> None:
        self.ops.append(("replace", doc_id))
        self.chunks_by_doc[doc_id] = list(records)
        self.vectors_by_doc[doc_id] = [list(vec) for vec in embeddings]
        self.states[doc_id] = IndexedDocumentState(
            doc_id=doc_id,
            file_name=file_name,
            doc_hash=doc_hash,
            parser_version=parser_version,
            chunker_version=chunker_version,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            chunk_count=len(records),
        )

    def delete_removed_docs(self, active_doc_ids: set[str]) -> list[str]:
        active_lower = {doc_id.lower() for doc_id in active_doc_ids}
        removed = sorted(doc_id for doc_id in self.states if doc_id.lower() not in active_lower)
        for doc_id in removed:
            self.states.pop(doc_id, None)
            self.chunks_by_doc.pop(doc_id, None)
            self.vectors_by_doc.pop(doc_id, None)
        if removed:
            self.ops.append(("delete_removed", removed))
        return removed

    def count_chunks(self) -> int:
        return sum(len(records) for records in self.chunks_by_doc.values())

    def verify_embedding_compatibility(
        self,
        *,
        embedding_model: str,
        embedding_dim: int,
    ) -> None:
        pairs = [(s.embedding_model, s.embedding_dim) for s in self.states.values()]
        check_embedding_compatibility(
            pairs,
            expected_model=embedding_model,
            expected_dim=embedding_dim,
        )


def _save_snapshot(
    processed_dir: Path,
    *,
    module: str,
    doc_hash: str,
    content: str = "Kinematics describes motion in one and two dimensions.",
) -> None:
    save_cleaned_document(
        CleanedDocument(
            module=module,
            file_name=f"{module}.pdf",
            doc_hash=doc_hash,
            parser_version="2.1.0",
            pages=[
                CleanedPage(
                    pdf_page_number=1,
                    printed_page_number="1",
                    section_path=["Chapter 1"],
                    content=content,
                    flags=PageQualityFlags(
                        char_count=len(content),
                        image_count=0,
                        blank_math_spans=0,
                        pua_glyph_count=0,
                        needs_remediation=False,
                    ),
                    source_mode="native",
                )
            ],
        ),
        output_dir=processed_dir,
    )


def test_sync_textbooks_idempotent_version_bump_and_removed_docs(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    processed_dir.mkdir()

    _save_snapshot(processed_dir, module="physics", doc_hash="a" * 64)
    _save_snapshot(processed_dir, module="history", doc_hash="b" * 64)

    store = _FakeChunkStore()
    store.states["stale_book"] = IndexedDocumentState(
        doc_id="stale_book",
        file_name="stale_book.pdf",
        doc_hash="z" * 64,
        parser_version="2.1.0",
        chunker_version="2.0.0",
        embedding_model="models/gemini-embedding-001",
        embedding_dim=128,
        chunk_count=3,
    )
    store.chunks_by_doc["stale_book"] = []
    embedder = _FakeEmbedder()

    stats1: IndexSyncStats = sync_textbooks_to_store(
        store,
        embedder,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        init_schema=True,
        verify_canary=True,
    )
    assert stats1.docs_checked == 2
    assert stats1.docs_reindexed == 2
    assert stats1.docs_skipped == 0
    assert stats1.docs_deleted == 1
    assert stats1.deleted_doc_ids == ["stale_book"]
    assert stats1.total_chunks == 2
    assert stats1.norm_min is not None and stats1.norm_max is not None
    assert pytest.approx(stats1.norm_min, abs=1e-5) == 1.0
    assert pytest.approx(stats1.norm_max, abs=1e-5) == 1.0
    assert ("ensure_schema", None) in store.ops
    assert "stale_book" not in store.states

    # Re-run unchanged -> zero embeddings, zero DB writes
    store.ops.clear()
    embedder.embed_calls.clear()
    stats2 = sync_textbooks_to_store(
        store,
        embedder,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
    )
    assert stats2.docs_skipped == 2
    assert stats2.docs_reindexed == 0
    assert stats2.chunks_embedded == 0
    assert embedder.embed_calls == []
    assert store.ops == []

    # Bump chunker_version -> reindexes both cleanly
    stats3 = sync_textbooks_to_store(
        store,
        embedder,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        chunker_version="2.1.0",
    )
    assert stats3.docs_reindexed == 2
    assert store.states["physics"].chunker_version == "2.1.0"


def test_embed_before_delete_preserves_existing_rows_on_failure_and_filters_module(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    processed_dir.mkdir()

    _save_snapshot(processed_dir, module="physics", doc_hash="1" * 64)
    _save_snapshot(processed_dir, module="logic", doc_hash="2" * 64)

    store = _FakeChunkStore()
    ok_embedder = _FakeEmbedder()
    sync_textbooks_to_store(store, ok_embedder, raw_dir=raw_dir, processed_dir=processed_dir)
    old_physics_id = store.chunks_by_doc["physics"][0].chunk_id

    # Update physics hash, but simulate 429 during embed_documents -> existing rows untouched!
    _save_snapshot(
        processed_dir,
        module="physics",
        doc_hash="9" * 64,
        content="Updated physics kinematics chapter.",
    )
    failing_embedder = _FakeEmbedder(fail_on_call=1)
    store.ops.clear()

    with pytest.raises(RuntimeError, match="429 RESOURCE_EXHAUSTED"):
        sync_textbooks_to_store(
            store,
            failing_embedder,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            modules=["physics"],
        )

    assert store.ops == []
    assert store.chunks_by_doc["physics"][0].chunk_id == old_physics_id
    assert "logic" in store.states

    # Incompatible embedding_dim fails fast before calling embedder
    mismatch_embedder = _FakeEmbedder(dimensionality=768)
    with pytest.raises(RuntimeError, match="mismatch"):
        sync_textbooks_to_store(
            store,
            mismatch_embedder,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
        )
    assert mismatch_embedder.embed_calls == []
