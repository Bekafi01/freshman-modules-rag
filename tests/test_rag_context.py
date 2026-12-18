from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document

from src.rag_context import (
    expand_neighbor_chunks,
    expand_neighbor_chunks_async,
    format_assembled_blocks,
    format_context_docs,
    merge_contiguous_docs,
    prune_near_duplicates,
)


@dataclass
class _StubAsyncLookupStore:
    docs_by_id: dict[str, Document]
    get_calls: list[list[str]] = field(default_factory=list)

    async def get(
        self,
        *,
        ids: list[str] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        _ = include
        requested = ids or []
        self.get_calls.append(list(requested))
        found_ids = [cid for cid in requested if cid in self.docs_by_id]
        return {
            "ids": found_ids,
            "documents": [self.docs_by_id[cid].page_content for cid in found_ids],
            "metadatas": [dict(self.docs_by_id[cid].metadata) for cid in found_ids],
        }


@dataclass
class _StubLookupStore:
    docs_by_id: dict[str, Document]
    get_calls: list[list[str]] = field(default_factory=list)

    def get(
        self,
        *,
        ids: list[str] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        _ = include
        requested = ids or []
        self.get_calls.append(list(requested))
        found_ids = [cid for cid in requested if cid in self.docs_by_id]
        return {
            "ids": found_ids,
            "documents": [self.docs_by_id[cid].page_content for cid in found_ids],
            "metadatas": [dict(self.docs_by_id[cid].metadata) for cid in found_ids],
        }


def _make_linked_doc(
    chunk_id: str,
    chunk_index: int,
    *,
    module: str = "physics",
    section: str = "Chapter 1 > 1.1 Kinematics",
    page_start: int = 10,
    page_end: int = 10,
    display_content: str = "Body text.",
    prev_chunk_id: str | None = None,
    next_chunk_id: str | None = None,
) -> Document:
    search_text = f"[Module: {module} | Section: {section} | Pages: {page_start}]\n{display_content}"
    meta: dict[str, Any] = {
        "chunk_id": chunk_id,
        "doc_id": module,
        "module": module,
        "chunk_index": chunk_index,
        "section_path": section,
        "page_number": page_start,
        "page_start": page_start,
        "page_end": page_end,
        "display_content": display_content,
    }
    if prev_chunk_id is not None:
        meta["prev_chunk_id"] = prev_chunk_id
    if next_chunk_id is not None:
        meta["next_chunk_id"] = next_chunk_id
    return Document(page_content=search_text, metadata=meta, id=chunk_id)


def test_bidirectional_expansion_chapter_boundary_and_reading_order() -> None:
    # Chapter 1 has chunks c0, c1, c2; Chapter 2 starts at c3 (c2.next is None, c3.prev is None)
    c0 = _make_linked_doc("c0", 0, page_start=9, page_end=9, display_content="Ch1 start", next_chunk_id="c1")
    c1 = _make_linked_doc("c1", 1, page_start=10, page_end=10, display_content="Ch1 middle", prev_chunk_id="c0", next_chunk_id="c2")
    c2 = _make_linked_doc("c2", 2, page_start=10, page_end=11, display_content="Ch1 end", prev_chunk_id="c1", next_chunk_id=None)
    c3 = _make_linked_doc("c3", 3, section="Chapter 2", page_start=12, page_end=12, display_content="Ch2 start", prev_chunk_id=None)

    store = _StubLookupStore({"c0": c0, "c1": c1, "c2": c2, "c3": c3})

    # Primary hits returned out of order [c2, c1]; default (-1, +1) expands c0, deduplicates, stops at c2->None
    expanded = expand_neighbor_chunks([c2, c1], store)
    assert [doc.id for doc in expanded] == ["c0", "c1", "c2"]
    assert all(doc.id != "c3" for doc in expanded)

    # Multi-hop backward=2 from c2 reaches c0 without crossing into c3
    store.get_calls.clear()
    multi = expand_neighbor_chunks([c2], store, forward_steps=2, backward_steps=2)
    assert [doc.id for doc in multi] == ["c0", "c1", "c2"]
    assert store.get_calls == [["c1"], ["c0"]]


def test_max_context_tokens_prioritizes_primary_hits_before_neighbors() -> None:
    primary_1 = _make_linked_doc(
        "p1",
        1,
        display_content=" ".join(["alpha"] * 40),
        prev_chunk_id="n0",
        next_chunk_id="n2",
    )
    primary_2 = _make_linked_doc(
        "p2",
        5,
        display_content=" ".join(["beta"] * 40),
    )
    neighbor_0 = _make_linked_doc("n0", 0, display_content=" ".join(["prev"] * 60), next_chunk_id="p1")
    neighbor_2 = _make_linked_doc("n2", 2, display_content=" ".join(["next"] * 60), prev_chunk_id="p1")

    store = _StubLookupStore({"n0": neighbor_0, "p1": primary_1, "n2": neighbor_2, "p2": primary_2})

    # Budget fits both primary hits (~55 tokens each = ~110 tokens) but excludes ~75-token neighbors
    retained = expand_neighbor_chunks([primary_1, primary_2], store, max_context_tokens=140)
    assert [doc.id for doc in retained] == ["p1", "p2"]


def test_format_context_docs_uses_display_content_and_page_ranges() -> None:
    doc_span = _make_linked_doc(
        "c1",
        0,
        module="history",
        section="Unit Five > 5.3 Gadaa System",
        page_start=95,
        page_end=96,
        display_content="Table III rows...",
    )
    legacy_doc = Document(
        page_content="Legacy plain content.",
        metadata={"module": "logic", "page_number": 41},
        id="logic_p41_0_c0",
    )

    rendered = format_context_docs([doc_span, legacy_doc])
    assert "[history | Unit Five > 5.3 Gadaa System | Pages 95-96]\nTable III rows..." in rendered
    assert "[Module: history" not in rendered
    assert "[logic | Page 41]\nLegacy plain content." in rendered


async def test_async_neighbor_expansion_mirrors_sync_behavior() -> None:
    c0 = _make_linked_doc("c0", 0, page_start=9, page_end=9, display_content="Ch1 start", next_chunk_id="c1")
    c1 = _make_linked_doc("c1", 1, page_start=10, page_end=10, display_content="Ch1 middle", prev_chunk_id="c0", next_chunk_id="c2")
    c2 = _make_linked_doc("c2", 2, page_start=10, page_end=11, display_content="Ch1 end", prev_chunk_id="c1", next_chunk_id=None)
    c3 = _make_linked_doc("c3", 3, section="Chapter 2", page_start=12, page_end=12, display_content="Ch2 start", prev_chunk_id=None)

    store = _StubAsyncLookupStore({"c0": c0, "c1": c1, "c2": c2, "c3": c3})
    expanded = await expand_neighbor_chunks_async([c2, c1], store)
    assert [doc.id for doc in expanded] == ["c0", "c1", "c2"]
    assert all(doc.id != "c3" for doc in expanded)

    store.get_calls.clear()
    multi = await expand_neighbor_chunks_async([c2], store, forward_steps=2, backward_steps=2)
    assert [doc.id for doc in multi] == ["c0", "c1", "c2"]
    assert store.get_calls == [["c1"], ["c0"]]


def test_prune_near_duplicates_preserves_neighbors_and_caps_per_doc() -> None:
    repeated_text = (
        "Newton second law states that net external force equals mass multiplied by acceleration in SI units."
    )
    c0 = _make_linked_doc("c0", 0, display_content=repeated_text, next_chunk_id="c1")
    # Adjacent neighbor c1 has nearly identical phrasing -> MUST NOT be pruned
    c1 = _make_linked_doc(
        "c1",
        1,
        display_content=repeated_text + " Extra sentence.",
        prev_chunk_id="c0",
    )
    # Non-adjacent duplicate chunk c5 in same doc -> MUST be pruned by Jaccard
    c5 = _make_linked_doc("c5", 5, display_content=repeated_text)
    # Distinct chunk c6 and c7 to test max_per_doc=2
    c6 = _make_linked_doc("c6", 6, display_content="Thermodynamics deals with heat and work cycles.")
    other = _make_linked_doc("h0", 0, module="history", display_content="Axumite civilization trade routes.")

    pruned_unfiltered = prune_near_duplicates(
        [c0, c1, c5, c6, other],
        jaccard_threshold=0.80,
        max_per_doc=2,
    )
    assert [d.id for d in pruned_unfiltered] == ["c0", "c1", "h0"]

    pruned_no_cap = prune_near_duplicates(
        [c0, c1, c5, c6],
        jaccard_threshold=0.80,
        max_per_doc=None,
    )
    assert [d.id for d in pruned_no_cap] == ["c0", "c1", "c6"]


def test_merge_contiguous_docs_and_format_assembled_blocks() -> None:
    d0 = _make_linked_doc(
        "p0",
        0,
        module="physics",
        section="Chapter 2 > 2.1 Force",
        page_start=12,
        page_end=12,
        display_content="First paragraph.",
        next_chunk_id="p1",
    )
    d0.metadata["is_expanded"] = True
    d0.metadata["printed_page_start"] = "12"
    d0.metadata["printed_page_end"] = "12"
    d0.metadata["block_type"] = "prose"

    d1 = _make_linked_doc(
        "p1",
        1,
        module="physics",
        section="Chapter 2 > 2.2 Mass",
        page_start=12,
        page_end=13,
        display_content="Second paragraph.",
        prev_chunk_id="p0",
    )
    d1.metadata["dense_score"] = 0.89
    d1.metadata["dense_rank"] = 1
    d1.metadata["rrf_score"] = 0.032
    d1.metadata["printed_page_start"] = "12"
    d1.metadata["printed_page_end"] = "13"
    d1.metadata["block_type"] = "prose"

    # Non-adjacent chunk stays separate
    d4 = _make_linked_doc(
        "p4",
        4,
        module="physics",
        section="Chapter 2 > 2.4 Friction",
        page_start=15,
        page_end=15,
        display_content="Friction opposes motion.",
    )
    d4.metadata["block_type"] = "prose"

    blocks = merge_contiguous_docs([d0, d1, d4])
    assert len(blocks) == 2

    merged = blocks[0]
    assert merged.chunk_id == "p0"
    assert merged.merged_chunk_ids == ["p0", "p1"]
    assert merged.page_start == 12
    assert merged.page_end == 13
    assert merged.printed_page_start == "12"
    assert merged.printed_page_end == "13"
    assert merged.section_path == "Chapter 2 > 2.1 Force; Chapter 2 > 2.2 Mass"
    assert merged.content == "First paragraph.\n\nSecond paragraph."
    assert merged.is_expanded is True
    assert merged.dense_score == 0.89
    assert merged.dense_rank == 1
    assert merged.rrf_score == 0.032

    rendered = format_assembled_blocks(blocks)
    assert "[physics | Chapter 2 > 2.1 Force; Chapter 2 > 2.2 Mass | Pages 12-13]" in rendered
    assert "First paragraph.\n\nSecond paragraph." in rendered
    assert "---" in rendered
    assert "[physics | Chapter 2 > 2.4 Friction | Page 15]\nFriction opposes motion." in rendered
