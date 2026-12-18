import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.documents import Document

from src.chunk import count_tokens

DEFAULT_MAX_CONTEXT_TOKENS = 6000


class ChunkLookupStore(Protocol):
    """Minimal synchronous read interface implemented by Chroma and in-memory test doubles."""

    def get(
        self,
        *,
        ids: list[str] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]: ...


class AsyncChunkLookupStore(Protocol):
    """Minimal asynchronous read interface implemented by Postgres and async test doubles."""

    async def get(
        self,
        *,
        ids: list[str] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]: ...


def _doc_identifier(doc: Document, fallback_idx: int) -> str:
    if isinstance(doc.id, str) and doc.id.strip():
        return doc.id.strip()
    meta_id = doc.metadata.get("chunk_id")
    if isinstance(meta_id, str) and meta_id.strip():
        return meta_id.strip()
    return f"__anon_{fallback_idx}"


def _reading_order_key(doc: Document, seen_order: int) -> tuple[str, int, int]:
    module = str(doc.metadata.get("module") or doc.metadata.get("doc_id") or "").lower()
    raw_chunk_index = doc.metadata.get("chunk_index")
    if isinstance(raw_chunk_index, int) and not isinstance(raw_chunk_index, bool):
        return (module, raw_chunk_index, seen_order)
    raw_page = doc.metadata.get("page_start") or doc.metadata.get("page_number")
    page_num = int(raw_page) if isinstance(raw_page, (int, float)) else 0
    return (module, page_num * 10000 + seen_order, seen_order)


def format_context_doc(doc: Document) -> str:
    """Format a single Document using display_content and clean module/section/page citations."""
    meta = doc.metadata
    body = str(meta.get("display_content") or doc.page_content).strip()
    module = str(meta.get("module") or meta.get("doc_id") or "Module")
    section = str(meta.get("section_path") or "").strip()

    raw_start = meta.get("page_start") or meta.get("page_number")
    raw_end = meta.get("page_end") or raw_start
    if raw_start is not None:
        page_label = (
            f"Page {raw_start}"
            if raw_end is None or raw_end == raw_start
            else f"Pages {raw_start}-{raw_end}"
        )
    else:
        page_label = "Page Unknown"

    header = (
        f"[{module} | {section} | {page_label}]"
        if section
        else f"[{module} | {page_label}]"
    )
    return f"{header}\n{body}"


def format_context_docs(docs: Sequence[Document]) -> str:
    """Render retrieved/expanded chunks as separator-delimited grounded context."""
    return "\n\n---\n\n".join(format_context_doc(doc) for doc in docs)


def _init_expansion_state(
    docs: Sequence[Document],
) -> tuple[
    dict[str, Document],
    dict[str, tuple[int, int, int]],
    dict[str, int],
    int,
    list[tuple[str, int]],
    list[tuple[str, int]],
]:
    known_docs: dict[str, Document] = {}
    priorities: dict[str, tuple[int, int, int]] = {}
    seen_order: dict[str, int] = {}
    order_counter = 0
    backward_frontier: list[tuple[str, int]] = []
    forward_frontier: list[tuple[str, int]] = []

    for rank, doc in enumerate(docs):
        doc_id = _doc_identifier(doc, rank)
        if doc_id not in known_docs:
            known_docs[doc_id] = doc
            priorities[doc_id] = (0, rank, 0)
            seen_order[doc_id] = order_counter
            order_counter += 1
            backward_frontier.append((doc_id, rank))
            forward_frontier.append((doc_id, rank))

    return (
        known_docs,
        priorities,
        seen_order,
        order_counter,
        backward_frontier,
        forward_frontier,
    )


def _plan_frontier_hop(
    *,
    hop: int,
    backward_frontier: Sequence[tuple[str, int]],
    forward_frontier: Sequence[tuple[str, int]],
    known_docs: dict[str, Document],
    backward_steps: int,
    forward_steps: int,
) -> tuple[list[str], dict[str, tuple[int, int, int]]]:
    pending_ids: list[str] = []
    pending_dirs: dict[str, tuple[int, int, int]] = {}

    if hop <= backward_steps:
        for src_id, primary_rank in backward_frontier:
            src_doc = known_docs.get(src_id)
            if src_doc is None:
                continue
            prev_id = src_doc.metadata.get("prev_chunk_id")
            if isinstance(prev_id, str) and prev_id.strip() and prev_id not in known_docs:
                if prev_id not in pending_dirs:
                    pending_ids.append(prev_id)
                    pending_dirs[prev_id] = (hop, primary_rank, 0)

    if hop <= forward_steps:
        for src_id, primary_rank in forward_frontier:
            src_doc = known_docs.get(src_id)
            if src_doc is None:
                continue
            next_id = src_doc.metadata.get("next_chunk_id")
            if isinstance(next_id, str) and next_id.strip() and next_id not in known_docs:
                if next_id not in pending_dirs:
                    pending_ids.append(next_id)
                    pending_dirs[next_id] = (hop, primary_rank, 1)

    return pending_ids, pending_dirs


def _apply_fetched_neighbors(
    *,
    fetched: dict[str, Any],
    pending_dirs: dict[str, tuple[int, int, int]],
    hop: int,
    num_primary: int,
    known_docs: dict[str, Document],
    priorities: dict[str, tuple[int, int, int]],
    seen_order: dict[str, int],
    order_counter: int,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], int]:
    fetched_ids = fetched.get("ids") or []
    fetched_texts = fetched.get("documents") or []
    fetched_metas = fetched.get("metadatas") or []

    next_backward_frontier: list[tuple[str, int]] = []
    next_forward_frontier: list[tuple[str, int]] = []

    for fetched_id, text, meta in zip(fetched_ids, fetched_texts, fetched_metas, strict=False):
        if not isinstance(fetched_id, str):
            continue
        meta_dict = dict(meta) if isinstance(meta, dict) else {}
        meta_dict["is_expanded"] = True
        doc_obj = Document(page_content=str(text), metadata=meta_dict, id=fetched_id)
        known_docs[fetched_id] = doc_obj
        prio = pending_dirs.get(fetched_id, (hop, num_primary, 2))
        priorities[fetched_id] = prio
        if fetched_id not in seen_order:
            seen_order[fetched_id] = order_counter
            order_counter += 1

        if prio[2] == 0:
            next_backward_frontier.append((fetched_id, prio[1]))
        else:
            next_forward_frontier.append((fetched_id, prio[1]))

    return next_backward_frontier, next_forward_frontier, order_counter


def _select_and_order_expanded_docs(
    *,
    known_docs: dict[str, Document],
    priorities: dict[str, tuple[int, int, int]],
    seen_order: dict[str, int],
    max_context_tokens: int,
) -> list[Document]:
    # Enforce token budget prioritizing primary hits (hop=0) before neighbor expansions
    ordered_candidates = sorted(known_docs, key=lambda cid: priorities[cid])
    retained_ids: list[str] = []
    used_tokens = 0

    for cid in ordered_candidates:
        doc_tokens = count_tokens(format_context_doc(known_docs[cid]))
        if not retained_ids or used_tokens + doc_tokens <= max_context_tokens:
            retained_ids.append(cid)
            used_tokens += doc_tokens

    retained_ids.sort(key=lambda cid: _reading_order_key(known_docs[cid], seen_order[cid]))
    return [known_docs[cid] for cid in retained_ids]


def expand_neighbor_chunks(
    docs: Sequence[Document],
    vectorstore: ChunkLookupStore,
    *,
    forward_steps: int = 1,
    backward_steps: int = 1,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
) -> list[Document]:
    """Expand retrieved chunks bidirectionally via prev_chunk_id/next_chunk_id links."""
    if not docs:
        return []

    (
        known_docs,
        priorities,
        seen_order,
        order_counter,
        backward_frontier,
        forward_frontier,
    ) = _init_expansion_state(docs)

    max_hops = max(0, forward_steps, backward_steps)
    for hop in range(1, max_hops + 1):
        pending_ids, pending_dirs = _plan_frontier_hop(
            hop=hop,
            backward_frontier=backward_frontier,
            forward_frontier=forward_frontier,
            known_docs=known_docs,
            backward_steps=backward_steps,
            forward_steps=forward_steps,
        )
        if not pending_ids:
            break

        fetched = vectorstore.get(ids=pending_ids, include=["documents", "metadatas"])
        backward_frontier, forward_frontier, order_counter = _apply_fetched_neighbors(
            fetched=fetched,
            pending_dirs=pending_dirs,
            hop=hop,
            num_primary=len(docs),
            known_docs=known_docs,
            priorities=priorities,
            seen_order=seen_order,
            order_counter=order_counter,
        )

    return _select_and_order_expanded_docs(
        known_docs=known_docs,
        priorities=priorities,
        seen_order=seen_order,
        max_context_tokens=max_context_tokens,
    )


async def expand_neighbor_chunks_async(
    docs: Sequence[Document],
    vectorstore: AsyncChunkLookupStore,
    *,
    forward_steps: int = 1,
    backward_steps: int = 1,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
) -> list[Document]:
    """Async mirror of expand_neighbor_chunks sharing identical selection and ordering logic."""
    if not docs:
        return []

    (
        known_docs,
        priorities,
        seen_order,
        order_counter,
        backward_frontier,
        forward_frontier,
    ) = _init_expansion_state(docs)

    max_hops = max(0, forward_steps, backward_steps)
    for hop in range(1, max_hops + 1):
        pending_ids, pending_dirs = _plan_frontier_hop(
            hop=hop,
            backward_frontier=backward_frontier,
            forward_frontier=forward_frontier,
            known_docs=known_docs,
            backward_steps=backward_steps,
            forward_steps=forward_steps,
        )
        if not pending_ids:
            break

        fetched = await vectorstore.get(ids=pending_ids, include=["documents", "metadatas"])
        backward_frontier, forward_frontier, order_counter = _apply_fetched_neighbors(
            fetched=fetched,
            pending_dirs=pending_dirs,
            hop=hop,
            num_primary=len(docs),
            known_docs=known_docs,
            priorities=priorities,
            seen_order=seen_order,
            order_counter=order_counter,
        )

    return _select_and_order_expanded_docs(
        known_docs=known_docs,
        priorities=priorities,
        seen_order=seen_order,
        max_context_tokens=max_context_tokens,
    )


@dataclass(frozen=True)
class AssembledContextBlock:
    """Cohesive retrieved context span formed by merging contiguous reading-order chunks."""

    chunk_id: str
    merged_chunk_ids: list[str]
    doc_id: str
    section_path: str
    block_type: str
    content: str
    page_start: int
    page_end: int
    printed_page_start: str | None
    printed_page_end: str | None
    token_count: int
    is_expanded: bool = False
    dense_score: float | None = None
    dense_rank: int | None = None
    lexical_score: float | None = None
    lexical_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


def _normalized_word_shingles(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if not words:
        return set()
    if len(words) < 3:
        return {(w,) for w in words}
    return {(words[idx], words[idx + 1], words[idx + 2]) for idx in range(len(words) - 2)}


def _jaccard_similarity(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    union_len = len(a | b)
    return len(a & b) / union_len if union_len > 0 else 0.0


def _are_direct_neighbors(doc_a: Document, doc_b: Document, id_a: str, id_b: str) -> bool:
    meta_a = doc_a.metadata
    meta_b = doc_b.metadata
    if id_a in (meta_b.get("prev_chunk_id"), meta_b.get("next_chunk_id")):
        return True
    if id_b in (meta_a.get("prev_chunk_id"), meta_a.get("next_chunk_id")):
        return True
    mod_a = str(meta_a.get("doc_id") or meta_a.get("module") or "").lower()
    mod_b = str(meta_b.get("doc_id") or meta_b.get("module") or "").lower()
    idx_a = meta_a.get("chunk_index")
    idx_b = meta_b.get("chunk_index")
    if (
        mod_a
        and mod_a == mod_b
        and isinstance(idx_a, int)
        and not isinstance(idx_a, bool)
        and isinstance(idx_b, int)
        and not isinstance(idx_b, bool)
        and abs(idx_a - idx_b) <= 1
    ):
        return True
    return False


def prune_near_duplicates(
    docs: Sequence[Document],
    *,
    jaccard_threshold: float = 0.85,
    max_per_doc: int | None = None,
) -> list[Document]:
    """Prune redundant high-overlap non-adjacent chunks and optionally cap per-doc hits."""
    if not docs:
        return []

    kept: list[Document] = []
    kept_ids: list[str] = []
    kept_shingles: list[set[tuple[str, ...]]] = []
    per_doc_counts: dict[str, int] = {}

    for rank, doc in enumerate(docs):
        doc_key = str(doc.metadata.get("doc_id") or doc.metadata.get("module") or "module").lower()
        if max_per_doc is not None and per_doc_counts.get(doc_key, 0) >= max_per_doc:
            continue

        cid = _doc_identifier(doc, rank)
        body = str(doc.metadata.get("display_content") or doc.page_content)
        shingles = _normalized_word_shingles(body)

        is_near_dup = False
        for kept_doc, kept_cid, kept_set in zip(kept, kept_ids, kept_shingles, strict=True):
            if _are_direct_neighbors(doc, kept_doc, cid, kept_cid):
                continue
            if _jaccard_similarity(shingles, kept_set) >= jaccard_threshold:
                is_near_dup = True
                break

        if is_near_dup:
            continue

        kept.append(doc)
        kept_ids.append(cid)
        kept_shingles.append(shingles)
        per_doc_counts[doc_key] = per_doc_counts.get(doc_key, 0) + 1

    return kept


def _opt_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _opt_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _opt_str(val: Any) -> str | None:
    if isinstance(val, str):
        stripped = val.strip()
        return stripped or None
    return None


def _section_str(meta: dict[str, Any]) -> str:
    raw = meta.get("section_path")
    if isinstance(raw, (list, tuple)):
        return " > ".join(str(part).strip() for part in raw if str(part).strip())
    return str(raw or "").strip()


def _max_opt_float(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


def _min_opt_int(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _should_merge_adjacent(prev_doc: Document, next_doc: Document, prev_id: str, next_id: str) -> bool:
    meta_a = prev_doc.metadata
    meta_b = next_doc.metadata
    mod_a = str(meta_a.get("doc_id") or meta_a.get("module") or "").lower()
    mod_b = str(meta_b.get("doc_id") or meta_b.get("module") or "").lower()
    if not mod_a or mod_a != mod_b:
        return False

    idx_a = _opt_int(meta_a.get("chunk_index"))
    idx_b = _opt_int(meta_b.get("chunk_index"))
    if idx_a is None or idx_b is None or idx_a + 1 != idx_b:
        return False

    return meta_a.get("next_chunk_id") == next_id or meta_b.get("prev_chunk_id") == prev_id


def merge_contiguous_docs(docs: Sequence[Document]) -> list[AssembledContextBlock]:
    """Merge consecutive linked chunks from the same module into cohesive context blocks."""
    if not docs:
        return []

    groups: list[list[tuple[str, Document]]] = []
    for idx, doc in enumerate(docs):
        cid = _doc_identifier(doc, idx)
        if not groups:
            groups.append([(cid, doc)])
            continue
        prev_cid, prev_doc = groups[-1][-1]
        if _should_merge_adjacent(prev_doc, doc, prev_cid, cid):
            groups[-1].append((cid, doc))
        else:
            groups.append([(cid, doc)])

    blocks: list[AssembledContextBlock] = []
    for group in groups:
        first_cid, first_doc = group[0]
        first_meta = first_doc.metadata
        doc_id = str(first_meta.get("doc_id") or first_meta.get("module") or "module")

        merged_ids = [cid for cid, _ in group]
        sections = list(
            dict.fromkeys(_section_str(doc.metadata) for _, doc in group if _section_str(doc.metadata))
        )
        section_joined = "; ".join(sections)

        block_types = {
            str(doc.metadata.get("block_type") or "prose").strip() or "prose"
            for _, doc in group
        }
        block_type = next(iter(block_types)) if len(block_types) == 1 else "mixed"

        contents = [
            str(doc.metadata.get("display_content") or doc.page_content).strip()
            for _, doc in group
        ]
        merged_content = "\n\n".join(part for part in contents if part)

        page_starts = [
            int(p)
            for _, doc in group
            if isinstance((p := doc.metadata.get("page_start") or doc.metadata.get("page_number")), (int, float))
        ]
        page_ends = [
            int(p)
            for _, doc in group
            if isinstance(
                (p := doc.metadata.get("page_end") or doc.metadata.get("page_start") or doc.metadata.get("page_number")),
                (int, float),
            )
        ]
        page_start = min(page_starts) if page_starts else 1
        page_end = max(page_ends) if page_ends else page_start

        printed_starts = [_opt_str(doc.metadata.get("printed_page_start")) for _, doc in group]
        printed_ends = [_opt_str(doc.metadata.get("printed_page_end")) for _, doc in group]
        printed_page_start = next((p for p in printed_starts if p is not None), None)
        printed_page_end = next((p for p in reversed(printed_ends) if p is not None), None)

        is_expanded = any(bool(doc.metadata.get("is_expanded", False)) for _, doc in group)
        dense_score: float | None = None
        dense_rank: int | None = None
        lexical_score: float | None = None
        lexical_rank: int | None = None
        rrf_score: float | None = None
        rerank_score: float | None = None

        for _, doc in group:
            meta = doc.metadata
            dense_score = _max_opt_float(dense_score, _opt_float(meta.get("dense_score")))
            dense_rank = _min_opt_int(dense_rank, _opt_int(meta.get("dense_rank")))
            lexical_score = _max_opt_float(lexical_score, _opt_float(meta.get("lexical_score")))
            lexical_rank = _min_opt_int(lexical_rank, _opt_int(meta.get("lexical_rank")))
            rrf_score = _max_opt_float(rrf_score, _opt_float(meta.get("rrf_score")))
            rerank_score = _max_opt_float(rerank_score, _opt_float(meta.get("rerank_score")))

        blocks.append(
            AssembledContextBlock(
                chunk_id=first_cid,
                merged_chunk_ids=merged_ids,
                doc_id=doc_id,
                section_path=section_joined,
                block_type=block_type,
                content=merged_content,
                page_start=page_start,
                page_end=page_end,
                printed_page_start=printed_page_start,
                printed_page_end=printed_page_end,
                token_count=count_tokens(merged_content),
                is_expanded=is_expanded,
                dense_score=dense_score,
                dense_rank=dense_rank,
                lexical_score=lexical_score,
                lexical_rank=lexical_rank,
                rrf_score=rrf_score,
                rerank_score=rerank_score,
            )
        )

    return blocks


def format_assembled_blocks(blocks: Sequence[AssembledContextBlock]) -> str:
    """Render assembled contiguous blocks cleanly with module, section, and page spans."""
    rendered: list[str] = []
    for block in blocks:
        page_label = (
            f"Page {block.page_start}"
            if block.page_end == block.page_start
            else f"Pages {block.page_start}-{block.page_end}"
        )
        header = (
            f"[{block.doc_id} | {block.section_path} | {page_label}]"
            if block.section_path
            else f"[{block.doc_id} | {page_label}]"
        )
        rendered.append(f"{header}\n{block.content}")
    return "\n\n---\n\n".join(rendered)
