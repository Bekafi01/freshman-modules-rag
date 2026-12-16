from collections.abc import Sequence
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
