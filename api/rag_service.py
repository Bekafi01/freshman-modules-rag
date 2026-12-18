import hashlib
import inspect
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any, Literal, Protocol, cast, runtime_checkable

import httpx
from fastapi import HTTPException, status
from langchain_core.documents import Document
from pgvector import Vector

from api.config import Settings
from api.schemas import (
    GenerationTelemetry,
    QueryResponse,
    RetrievalTelemetry,
    RetrievedBlock,
    RetrieveResponse,
)
from src.auth import AuthenticatedUser, resolve_allowed_roles
from src.embeddings import EmbeddingClient
from src.guardrails import (
    build_insufficient_evidence_answer,
    extract_verified_stream_citations,
    mask_pii,
    scan_output_safety,
    screen_user_input,
    should_pre_refuse,
    verify_output_and_citations,
)
from src.hybrid_sql import (
    SELECT_CHUNK_COLUMNS as _SELECT_CHUNK_COLUMNS,
)
from src.hybrid_sql import (
    build_search_sql_and_params as _build_search_sql_and_params,
)
from src.hybrid_sql import (
    row_to_document as _row_to_document,
)
from src.llm_gateway import ContextualizerProtocol, LLMGateway, LLMGatewayProtocol
from src.observability import LangfuseObserver, log_query_telemetry
from src.pg_store import check_embedding_compatibility
from src.prompts import (
    DEFAULT_PROMPT_REGISTRY,
    DEFAULT_SYSTEM_PROMPT,
    PromptRegistry,
    PromptTemplate,
)
from src.rag_context import (
    AssembledContextBlock,
    expand_neighbor_chunks_async,
    format_context_docs,
    merge_contiguous_docs,
    prune_near_duplicates,
)
from src.reranker import (
    NoOpReranker,
    RerankCandidate,
    RerankerProtocol,
    is_low_confidence,
)
from src.response_cache import (
    InMemoryTTLCache,
    ResponseCacheProtocol,
    build_response_cache_key,
)
from src.retrieval_pre import (
    NoOpQueryEnhancer,
    QueryEnhancerProtocol,
    build_relaxed_or_tsquery,
    detect_explicit_module,
    normalize_module_filter,
    normalize_query,
    validate_block_type_filter,
)
from src.schemas import BlockType
from src.session_store import SessionStoreProtocol

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT


class AsyncCursorProtocol(Protocol):
    async def fetchall(self) -> list[Any]: ...
    async def fetchone(self) -> Any: ...


class AsyncConnectionProtocol(Protocol):
    async def execute(
        self,
        query: Any,
        params: Sequence[Any] | None = None,
    ) -> AsyncCursorProtocol: ...


class AsyncPoolProtocol(Protocol):
    def connection(self) -> AbstractAsyncContextManager[AsyncConnectionProtocol]: ...


class RetrieverProtocol(Protocol):
    async def retrieve(self, query: str, module: str | None, top_k: int) -> list[Document]: ...
    async def count(self) -> int: ...


@runtime_checkable
class TelemetryRetrieverProtocol(RetrieverProtocol, Protocol):
    async def retrieve_with_telemetry(
        self,
        query: str,
        module: str | None = None,
        block_type: BlockType | None = None,
        top_k: int = 4,
    ) -> RetrieveResponse: ...


@runtime_checkable
class ACLRetrieverProtocol(RetrieverProtocol, Protocol):
    async def retrieve_with_telemetry(
        self,
        query: str,
        module: str | None = None,
        block_type: BlockType | None = None,
        top_k: int = 4,
        *,
        allowed_roles: Sequence[str] | None = None,
    ) -> RetrieveResponse: ...


async def execute_telemetry_retrieve(
    retriever: TelemetryRetrieverProtocol,
    *,
    query: str,
    module: str | None = None,
    block_type: BlockType | None = None,
    top_k: int = 4,
    allowed_roles: Sequence[str] | None = None,
) -> RetrieveResponse:
    """Invoke `retrieve_with_telemetry`, passing `allowed_roles` only when supported."""
    if allowed_roles is not None and "allowed_roles" in inspect.signature(
        retriever.retrieve_with_telemetry
    ).parameters:
        acl_retriever = cast(ACLRetrieverProtocol, retriever)
        return await acl_retriever.retrieve_with_telemetry(
            query=query,
            module=module,
            block_type=block_type,
            top_k=top_k,
            allowed_roles=allowed_roles,
        )
    return await retriever.retrieve_with_telemetry(
        query=query,
        module=module,
        block_type=block_type,
        top_k=top_k,
    )


def _opt_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _opt_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


class _PostgresChunkLookupStore:
    """Async chunk lookup adapter implementing `AsyncChunkLookupStore` over Postgres."""

    def __init__(self, pool: AsyncPoolProtocol) -> None:
        self._pool = pool

    async def get(
        self,
        *,
        ids: list[str] | None = None,
        include: list[str] | None = None,
        allowed_roles: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        _ = include
        if not ids:
            return {"ids": [], "documents": [], "metadatas": []}

        if allowed_roles is not None:
            sql = (
                f"{_SELECT_CHUNK_COLUMNS}\n"
                "WHERE chunk_id = ANY(%s) AND allowed_roles && %s::text[]"
            )
            params: tuple[Any, ...] = (list(ids), list(allowed_roles))
        else:
            sql = f"{_SELECT_CHUNK_COLUMNS}\nWHERE chunk_id = ANY(%s)"
            params = (list(ids),)
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()

        docs = [_row_to_document(row) for row in rows]
        return {
            "ids": [str(doc.id) for doc in docs],
            "documents": [doc.page_content for doc in docs],
            "metadatas": [dict(doc.metadata) for doc in docs],
        }


class _ScopedChunkLookupStore:
    """Per-request ACL view wrapping `_PostgresChunkLookupStore` for neighbor expansion."""

    def __init__(
        self,
        base_store: _PostgresChunkLookupStore,
        *,
        allowed_roles: Sequence[str] | None = None,
    ) -> None:
        self._base_store = base_store
        self._allowed_roles = allowed_roles

    async def get(
        self,
        *,
        ids: list[str] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        return await self._base_store.get(
            ids=ids,
            include=include,
            allowed_roles=self._allowed_roles,
        )


class PostgresRetriever:
    """Async Stage 4 hybrid pgvector + FTS + RRF + hosted reranker + span assembler."""

    def __init__(
        self,
        *,
        pool: AsyncPoolProtocol,
        embedder: EmbeddingClient,
        settings: Settings,
        reranker: RerankerProtocol | None = None,
        query_enhancer: QueryEnhancerProtocol | None = None,
        max_context_tokens: int | None = None,
    ) -> None:
        self._pool = pool
        self._embedder = embedder
        self._settings = settings
        self._reranker: RerankerProtocol = reranker if reranker is not None else NoOpReranker()
        self._query_enhancer: QueryEnhancerProtocol = (
            query_enhancer if query_enhancer is not None else NoOpQueryEnhancer()
        )
        self._max_context_tokens = (
            max_context_tokens if max_context_tokens is not None else settings.max_context_tokens
        )
        self._lookup_store = _PostgresChunkLookupStore(pool)
        self._supports_iterative_scan = False
        self._index_version = "default"

    @property
    def index_version(self) -> str:
        return self._index_version

    async def verify_startup(self) -> None:
        """Fail fast on missing tables, check embedding compatibility, and compute index_version."""
        async with self._pool.connection() as conn:
            state_cur = await conn.execute(
                "SELECT DISTINCT embedding_model, embedding_dim FROM index_state"
            )
            rows = await state_cur.fetchall()
            if not rows:
                chunk_cur = await conn.execute(
                    "SELECT DISTINCT embedding_model, embedding_dim FROM chunks"
                )
                rows = await chunk_cur.fetchall()

            try:
                probe_cur = await conn.execute(
                    "SELECT 1 FROM pg_settings WHERE name = 'hnsw.iterative_scan'"
                )
                probe_row = await probe_cur.fetchone()
                self._supports_iterative_scan = probe_row is not None
            except Exception:
                self._supports_iterative_scan = False

            try:
                ver_cur = await conn.execute(
                    "SELECT doc_id, doc_hash, parser_version, chunker_version, chunk_count "
                    "FROM index_state ORDER BY doc_id ASC"
                )
                ver_rows = await ver_cur.fetchall()
                if ver_rows:
                    payload = "|".join(
                        f"{r[0]}:{r[1]}:{r[2]}:{r[3]}:{r[4]}" for r in ver_rows
                    )
                    self._index_version = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
                else:
                    self._index_version = "default"
            except Exception:
                self._index_version = "default"

        pairs = [(str(row[0]), int(row[1])) for row in rows]
        check_embedding_compatibility(
            pairs,
            expected_model=self._embedder.model_name,
            expected_dim=self._embedder.dimensionality,
        )

    async def count(self) -> int:
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT COUNT(*) FROM chunks")
            row = await cur.fetchone()
        return int(row[0]) if row is not None else 0

    async def _execute_search_query(
        self,
        sql: str,
        params: tuple[Any, ...],
        *,
        use_iterative_scan: bool,
    ) -> list[Any]:
        async with self._pool.connection() as conn:
            if use_iterative_scan:
                tx_factory = getattr(conn, "transaction", None)
                if callable(tx_factory):
                    async with tx_factory():
                        await conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
                        cur = await conn.execute(sql, params)
                        return await cur.fetchall()
                await conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
            cur = await conn.execute(sql, params)
            return await cur.fetchall()

    async def _run_pipeline(
        self,
        query: str,
        module: str | None = None,
        block_type: BlockType | None = None,
        top_k: int = 4,
        *,
        allowed_roles: Sequence[str] | None = None,
    ) -> tuple[list[Document], list[AssembledContextBlock], RetrievalTelemetry]:
        started_total = time.perf_counter()
        normalized_query = normalize_query(query)
        validated_block_type = validate_block_type_filter(block_type)

        if module is not None and module.strip():
            effective_module = normalize_module_filter(module)
            auto_detected_module: str | None = None
        else:
            auto_detected_module = detect_explicit_module(normalized_query)
            effective_module = auto_detected_module

        if top_k <= 0 or not normalized_query:
            empty_telemetry = RetrievalTelemetry(
                normalized_query=normalized_query,
                effective_module=effective_module,
                auto_detected_module=auto_detected_module,
                block_type=validated_block_type,
                low_confidence=True,
                total_ms=round((time.perf_counter() - started_total) * 1000, 2),
            )
            return [], [], empty_telemetry

        enhanced_queries = await self._query_enhancer.enhance(
            normalized_query,
            mode=self._settings.query_enhancement_mode,
        )
        effective_query = enhanced_queries[0] if enhanced_queries else normalized_query
        relaxed_tsquery = build_relaxed_or_tsquery(effective_query)

        # 1. Query Embedding with graceful lexical fallback on outage
        retrieval_mode: Literal["hybrid", "lexical_fallback"] = "hybrid"
        degraded = False
        degraded_reason: str | None = None
        query_vector: Vector | None = None

        t_embed = time.perf_counter()
        try:
            vec = await self._embedder.aembed_query(effective_query)
            query_vector = Vector(vec)
        except Exception as exc:
            retrieval_mode = "lexical_fallback"
            degraded = True
            degraded_reason = f"embedding_unavailable:{type(exc).__name__}"
            logger.warning("Embedding failed; falling back to lexical Postgres search: %s", exc)
        embed_ms = round((time.perf_counter() - t_embed) * 1000, 2)

        # 2. Single-round-trip CTE SQL search
        t_db = time.perf_counter()
        sql, params = _build_search_sql_and_params(
            normalized_query=effective_query,
            relaxed_tsquery=relaxed_tsquery,
            query_vector=query_vector,
            effective_module=effective_module,
            block_type=validated_block_type,
            candidate_k=self._settings.retrieval_candidate_k,
            rrf_k=self._settings.rrf_k,
            rrf_dense_weight=self._settings.rrf_dense_weight,
            rrf_lexical_weight=self._settings.rrf_lexical_weight,
            rrf_relaxed_lexical_weight=self._settings.rrf_relaxed_lexical_weight,
            min_strict_lexical_hits=self._settings.min_strict_lexical_hits,
            allowed_roles=allowed_roles,
        )
        is_filtered = (
            effective_module is not None
            or validated_block_type is not None
            or allowed_roles is not None
        )
        rows = await self._execute_search_query(
            sql,
            params,
            use_iterative_scan=(
                is_filtered and query_vector is not None and self._supports_iterative_scan
            ),
        )
        db_ms = round((time.perf_counter() - t_db) * 1000, 2)

        # Parse candidate rows & score lineage
        candidate_docs: list[Document] = []
        rerank_candidates: list[RerankCandidate] = []
        dense_hits = 0
        strict_lexical_hits = 0
        relaxed_lexical_hits = 0

        for idx, row in enumerate(rows):
            dense_score = _opt_float(row[13]) if len(row) > 13 else None
            dense_rank = _opt_int(row[14]) if len(row) > 14 else None
            lexical_score = _opt_float(row[15]) if len(row) > 15 else None
            strict_rank = _opt_int(row[16]) if len(row) > 16 else None
            relaxed_rank = _opt_int(row[17]) if len(row) > 17 else None
            row_strict_cnt = _opt_int(row[18]) if len(row) > 18 else None
            rrf_score = _opt_float(row[19]) if len(row) > 19 else 0.0

            if dense_rank is not None:
                dense_hits += 1
            if strict_rank is not None:
                strict_lexical_hits += 1
            if relaxed_rank is not None:
                relaxed_lexical_hits += 1
            if row_strict_cnt is not None:
                strict_lexical_hits = max(strict_lexical_hits, row_strict_cnt)

            effective_lex_rank = strict_rank if strict_rank is not None else relaxed_rank
            doc = _row_to_document(
                row,
                extra_metadata={
                    "dense_score": dense_score,
                    "dense_rank": dense_rank,
                    "lexical_score": lexical_score,
                    "lexical_rank": effective_lex_rank,
                    "rrf_score": rrf_score,
                },
            )
            candidate_docs.append(doc)
            rerank_candidates.append(
                RerankCandidate(
                    index=idx,
                    chunk_id=str(doc.id),
                    text=str(doc.metadata.get("display_content") or doc.page_content),
                    dense_score=dense_score,
                    dense_rank=dense_rank,
                    lexical_score=lexical_score,
                    lexical_rank=strict_rank,
                    rrf_score=rrf_score if rrf_score is not None else 0.0,
                )
            )

        relaxed_lexical_used = relaxed_lexical_hits > 0

        # 3. Rerank with confidence skip gate & HTTP timeout fallback
        t_rerank = time.perf_counter()
        rerank_outcome = await self._reranker.rerank(
            effective_query,
            rerank_candidates,
            top_k=top_k,
        )
        rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 2)

        if rerank_outcome.degraded:
            degraded = True
            if degraded_reason is None:
                degraded_reason = rerank_outcome.degraded_reason

        reordered_docs: list[Document] = []
        for cand_idx, rerank_score in rerank_outcome.ordered_scores:
            doc = candidate_docs[cand_idx]
            meta = dict(doc.metadata)
            meta["rerank_score"] = rerank_score
            reordered_docs.append(Document(page_content=doc.page_content, metadata=meta, id=doc.id))

        low_conf = is_low_confidence(
            rerank_candidates,
            rerank_outcome,
            reranker_min_score=self._settings.reranker_min_score,
            dense_min_score=self._settings.dense_min_score,
            strict_lexical_hits=strict_lexical_hits,
        )

        # 4. Near-duplicate pruning -> Top-K -> Bidirectional neighbor expansion -> Span merge
        t_expand = time.perf_counter()
        max_per_doc = (
            None
            if effective_module is not None
            else self._settings.max_chunks_per_doc_unfiltered
        )
        deduped_docs = prune_near_duplicates(
            reordered_docs,
            jaccard_threshold=self._settings.near_dup_jaccard_threshold,
            max_per_doc=max_per_doc,
        )
        selected_primary = deduped_docs[:top_k]
        scoped_lookup = _ScopedChunkLookupStore(
            self._lookup_store,
            allowed_roles=allowed_roles,
        )
        expanded_docs = await expand_neighbor_chunks_async(
            selected_primary,
            scoped_lookup,
            forward_steps=self._settings.neighbor_forward_steps,
            backward_steps=self._settings.neighbor_backward_steps,
            max_context_tokens=self._max_context_tokens,
        )
        assembled_blocks = merge_contiguous_docs(expanded_docs)
        expand_ms = round((time.perf_counter() - t_expand) * 1000, 2)

        total_tokens = sum(block.token_count for block in assembled_blocks)
        telemetry = RetrievalTelemetry(
            normalized_query=normalized_query,
            effective_module=effective_module,
            auto_detected_module=auto_detected_module,
            block_type=validated_block_type,
            retrieval_mode=retrieval_mode,
            candidate_count=len(candidate_docs),
            dense_hits=dense_hits,
            strict_lexical_hits=strict_lexical_hits,
            relaxed_lexical_used=relaxed_lexical_used,
            relaxed_lexical_hits=relaxed_lexical_hits,
            rerank_applied=rerank_outcome.rerank_applied,
            rerank_skipped_reason=rerank_outcome.skipped_reason,
            low_confidence=low_conf,
            degraded=degraded,
            degraded_reason=degraded_reason,
            expanded_blocks_count=len(assembled_blocks),
            total_context_tokens=total_tokens,
            embed_ms=embed_ms,
            db_ms=db_ms,
            rerank_ms=rerank_ms,
            expand_ms=expand_ms,
            total_ms=round((time.perf_counter() - started_total) * 1000, 2),
        )
        return expanded_docs, assembled_blocks, telemetry

    async def retrieve_with_telemetry(
        self,
        query: str,
        module: str | None = None,
        block_type: BlockType | None = None,
        top_k: int = 4,
        *,
        allowed_roles: Sequence[str] | None = None,
    ) -> RetrieveResponse:
        _, assembled_blocks, telemetry = await self._run_pipeline(
            query=query,
            module=module,
            block_type=block_type,
            top_k=top_k,
            allowed_roles=allowed_roles,
        )
        blocks = [
            RetrievedBlock(
                chunk_id=b.chunk_id,
                merged_chunk_ids=b.merged_chunk_ids,
                doc_id=b.doc_id,
                section_path=b.section_path,
                block_type=b.block_type,
                content=b.content,
                page_start=b.page_start,
                page_end=b.page_end,
                printed_page_start=b.printed_page_start,
                printed_page_end=b.printed_page_end,
                token_count=b.token_count,
                is_expanded=b.is_expanded,
                dense_score=b.dense_score,
                dense_rank=b.dense_rank,
                lexical_score=b.lexical_score,
                lexical_rank=b.lexical_rank,
                rrf_score=b.rrf_score,
                rerank_score=b.rerank_score,
            )
            for b in assembled_blocks
        ]
        return RetrieveResponse(blocks=blocks, telemetry=telemetry)

    async def retrieve(self, query: str, module: str | None, top_k: int) -> list[Document]:
        expanded_docs, _, _ = await self._run_pipeline(
            query=query,
            module=module,
            block_type=None,
            top_k=top_k,
        )
        return expanded_docs


def format_docs(docs: Sequence[Document]) -> str:
    """Format context chunks with module, section path, and page numbers."""
    return format_context_docs(docs)


def _docs_to_retrieved_blocks(docs: Sequence[Document]) -> list[RetrievedBlock]:
    blocks: list[RetrievedBlock] = []
    for idx, doc in enumerate(docs):
        meta = doc.metadata
        cid = str(doc.id or meta.get("chunk_id") or f"doc_{idx}")
        page_start = int(meta.get("page_start") or meta.get("page_number") or 1)
        page_end = int(meta.get("page_end") or page_start)
        content = str(meta.get("display_content") or doc.page_content).strip()
        blocks.append(
            RetrievedBlock(
                chunk_id=cid,
                merged_chunk_ids=[cid],
                doc_id=str(meta.get("doc_id") or meta.get("module") or "Unknown"),
                section_path=str(meta.get("section_path") or ""),
                block_type=str(meta.get("block_type") or "prose"),
                content=content,
                page_start=page_start,
                page_end=page_end,
                printed_page_start=meta.get("printed_page_start"),
                printed_page_end=meta.get("printed_page_end"),
                token_count=max(1, len(content.split())),
                is_expanded=bool(meta.get("is_expanded", False)),
            )
        )
    return blocks


def _format_sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class RAGService:
    """Async Stage 5 orchestrator: guardrails -> retrieval -> cache -> gateway -> verifier -> telemetry."""

    def __init__(
        self,
        settings: Settings,
        retriever: RetrieverProtocol,
        http_client: httpx.AsyncClient,
        *,
        prompt_registry: PromptRegistry | None = None,
        gateway: LLMGatewayProtocol | None = None,
        cache: ResponseCacheProtocol | None = None,
        observer: LangfuseObserver | None = None,
        session_store: SessionStoreProtocol | None = None,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._http_client = http_client
        self._prompt_registry = prompt_registry or DEFAULT_PROMPT_REGISTRY
        self._gateway: LLMGatewayProtocol = (
            gateway if gateway is not None else LLMGateway(settings=settings, http_client=http_client)
        )
        self._cache: ResponseCacheProtocol = (
            cache
            if cache is not None
            else InMemoryTTLCache(
                enabled=settings.response_cache_enabled,
                ttl_seconds=settings.response_cache_ttl_seconds,
                max_entries=settings.response_cache_max_entries,
            )
        )
        self._observer = (
            observer
            if observer is not None
            else LangfuseObserver(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
                http_client=http_client,
            )
        )
        self._session_store = session_store

    def _canary_value(self) -> str | None:
        if self._settings.canary_token is None:
            return None
        val = self._settings.canary_token.get_secret_value().strip()
        return val or None

    def _cache_key(
        self,
        *,
        normalized_query: str,
        effective_module: str | None,
        block_type: BlockType | None,
        top_k: int,
        prompt_tpl: PromptTemplate,
        scope_key: str,
    ) -> str:
        index_version = str(getattr(self._retriever, "index_version", "default"))
        return build_response_cache_key(
            normalized_query=normalized_query,
            effective_module=effective_module,
            block_type=block_type,
            top_k=top_k,
            index_version=index_version,
            prompt_version=prompt_tpl.prompt_version,
            model_chain_sig=self._gateway.model_chain_signature,
            scope_key=scope_key,
        )

    async def _enforce_token_budget(self, user: AuthenticatedUser | None) -> None:
        if user is None or self._session_store is None:
            return
        used_today = await self._session_store.get_tokens_used_today(user.user_id)
        if used_today >= user.daily_token_limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Daily token budget exceeded. Please try again tomorrow.",
            )

    async def _prepare_session_context(
        self,
        *,
        user: AuthenticatedUser | None,
        session_id: str | None,
    ) -> tuple[list[tuple[str, str]], str]:
        if session_id is None or self._session_store is None:
            return [], "none"
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication is required for session access.",
            )
        history = await self._session_store.get_recent_history(
            session_id,
            user.user_id,
            limit=6,
        )
        if history is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Chat session not found.",
            )
        pairs: list[tuple[str, str]] = [(str(msg.role), msg.content) for msg in history]
        if not pairs:
            return [], "none"
        digest = hashlib.sha256(
            json.dumps(pairs, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:12]
        return pairs, digest

    def _build_scope_key(
        self,
        *,
        user: AuthenticatedUser | None,
        history_hash: str,
        stream: bool = False,
    ) -> str:
        prefix = "stream:" if stream else ""
        if user is not None:
            return f"{prefix}user:{user.user_id}:role:{user.role}:hist:{history_hash}"
        return f"{prefix}public:hist:{history_hash}"

    async def _persist_turn_and_usage(
        self,
        *,
        user: AuthenticatedUser | None,
        session_id: str | None,
        user_text: str,
        assistant_text: str,
        trace_id: str,
        module_val: str,
        page_numbers: list[int],
        cited_chunk_ids: list[str],
        confidence: str,
        refused: bool,
        tokens_delta: int,
    ) -> None:
        if self._session_store is None or user is None:
            return
        if session_id is not None:
            await self._session_store.append_message(
                session_id,
                user.user_id,
                role="user",
                content=user_text,
            )
            citations_payload = json.dumps(
                {
                    "module": module_val,
                    "page_numbers": page_numbers,
                    "cited_chunk_ids": cited_chunk_ids,
                    "confidence": confidence,
                    "refused": refused,
                },
                ensure_ascii=False,
            )
            await self._session_store.append_message(
                session_id,
                user.user_id,
                role="assistant",
                content=assistant_text,
                trace_id=trace_id,
                citations_json=citations_payload,
            )
        if tokens_delta > 0:
            await self._session_store.add_tokens_used(user.user_id, tokens_delta)

    async def _retrieve_blocks(
        self,
        *,
        question: str,
        module: str | None,
        block_type: BlockType | None,
        top_k: int,
        allowed_roles: Sequence[str] | None = None,
    ) -> tuple[list[RetrievedBlock], RetrievalTelemetry | None]:
        if isinstance(self._retriever, TelemetryRetrieverProtocol):
            res = await execute_telemetry_retrieve(
                self._retriever,
                query=question,
                module=module,
                block_type=block_type,
                top_k=top_k,
                allowed_roles=allowed_roles,
            )
            return res.blocks, res.telemetry
        docs = await self._retriever.retrieve(question, module, top_k)
        return _docs_to_retrieved_blocks(docs), None

    async def answer(
        self,
        question: str,
        module: str | None,
        top_k: int,
        *,
        block_type: BlockType | None = None,
        request_id: str | None = None,
        user: AuthenticatedUser | None = None,
        session_id: str | None = None,
    ) -> QueryResponse:
        started_at = time.perf_counter()
        trace_id = request_id or uuid.uuid4().hex[:24]
        prompt_tpl = self._prompt_registry.from_settings(self._settings)
        await self._enforce_token_budget(user)
        history_pairs, history_hash = await self._prepare_session_context(
            user=user,
            session_id=session_id,
        )
        allowed_roles = resolve_allowed_roles(user.role) if user is not None else None

        screening = screen_user_input(
            question,
            injection_guard_mode=self._settings.injection_guard_mode,
            pii_redaction_enabled=self._settings.pii_redaction_enabled,
        )
        if not screening.allowed:
            elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
            gen_tel = GenerationTelemetry(
                trace_id=trace_id,
                prompt_version=prompt_tpl.prompt_version,
                provider_used="guardrail_blocked",
                model_used="none",
                citation_verified=True,
                guardrail_flags=screening.guardrail_flags,
            )
            resp = QueryResponse(
                answer=(
                    "I cannot process requests that attempt to override system instructions."
                ),
                module="Unknown",
                page_numbers=[],
                confidence="low",
                cited_chunk_ids=[],
                refused=True,
                latency_ms=elapsed_ms,
                retrieval_telemetry=None,
                generation_telemetry=gen_tel,
            )
            log_query_telemetry(
                logger,
                request_id=trace_id,
                retrieval=None,
                generation=gen_tel,
                latency_ms=elapsed_ms,
            )
            await self._observer.emit_trace(
                trace_id=trace_id,
                query=question,
                answer=resp.answer,
                retrieval=None,
                generation=gen_tel,
                latency_ms=elapsed_ms,
            )
            return resp

        retrieval_question = screening.sanitized_text
        if history_pairs and isinstance(self._gateway, ContextualizerProtocol):
            retrieval_question = await self._gateway.contextualize_query(
                screening.sanitized_text,
                history_pairs,
            )

        blocks, telemetry = await self._retrieve_blocks(
            question=retrieval_question,
            module=module,
            block_type=block_type,
            top_k=top_k,
            allowed_roles=allowed_roles,
        )

        # Two-stage pre-refusal gate (skips LLM when blocks empty or low_confidence=True)
        if should_pre_refuse(blocks, telemetry):
            refusal = build_insufficient_evidence_answer(
                blocks,
                module_hint=(telemetry.effective_module if telemetry else module),
            )
            elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
            gen_tel = GenerationTelemetry(
                trace_id=trace_id,
                prompt_version=prompt_tpl.prompt_version,
                provider_used="pre_refusal",
                model_used="none",
                citation_verified=True,
                guardrail_flags=screening.guardrail_flags,
            )
            resp = QueryResponse(
                **refusal.model_dump(),
                latency_ms=elapsed_ms,
                retrieval_telemetry=telemetry,
                generation_telemetry=gen_tel,
            )
            await self._persist_turn_and_usage(
                user=user,
                session_id=session_id,
                user_text=screening.sanitized_text,
                assistant_text=resp.answer,
                trace_id=trace_id,
                module_val=resp.module,
                page_numbers=resp.page_numbers,
                cited_chunk_ids=resp.cited_chunk_ids,
                confidence=resp.confidence,
                refused=resp.refused,
                tokens_delta=0,
            )
            log_query_telemetry(
                logger,
                request_id=trace_id,
                retrieval=telemetry,
                generation=gen_tel,
                latency_ms=elapsed_ms,
            )
            await self._observer.emit_trace(
                trace_id=trace_id,
                query=screening.sanitized_text,
                answer=resp.answer,
                retrieval=telemetry,
                generation=gen_tel,
                latency_ms=elapsed_ms,
            )
            return resp

        norm_query = (
            telemetry.normalized_query if telemetry else normalize_query(retrieval_question)
        )
        effective_mod = (
            telemetry.effective_module if telemetry else normalize_module_filter(module)
        )
        effective_bt = telemetry.block_type if telemetry else block_type
        scope_key = self._build_scope_key(user=user, history_hash=history_hash, stream=False)
        cache_key = self._cache_key(
            normalized_query=norm_query,
            effective_module=effective_mod,
            block_type=effective_bt,
            top_k=top_k,
            prompt_tpl=prompt_tpl,
            scope_key=scope_key,
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
            cached_gen = (
                cached.generation_telemetry.model_copy(
                    update={
                        "trace_id": trace_id,
                        "cache_hit": True,
                        "generation_ms": 0.0,
                        "ttft_ms": 0.0,
                        "guardrail_flags": list(
                            dict.fromkeys(
                                [*screening.guardrail_flags, *cached.generation_telemetry.guardrail_flags]
                            )
                        ),
                    }
                )
                if cached.generation_telemetry is not None
                else GenerationTelemetry(
                    trace_id=trace_id,
                    prompt_version=prompt_tpl.prompt_version,
                    provider_used="cache",
                    model_used="cache",
                    cache_hit=True,
                )
            )
            hit_resp = cached.model_copy(
                update={
                    "latency_ms": elapsed_ms,
                    "retrieval_telemetry": telemetry,
                    "generation_telemetry": cached_gen,
                }
            )
            await self._persist_turn_and_usage(
                user=user,
                session_id=session_id,
                user_text=screening.sanitized_text,
                assistant_text=hit_resp.answer,
                trace_id=trace_id,
                module_val=hit_resp.module,
                page_numbers=hit_resp.page_numbers,
                cited_chunk_ids=hit_resp.cited_chunk_ids,
                confidence=hit_resp.confidence,
                refused=hit_resp.refused,
                tokens_delta=0,
            )
            log_query_telemetry(
                logger,
                request_id=trace_id,
                retrieval=telemetry,
                generation=cached_gen,
                latency_ms=elapsed_ms,
            )
            await self._observer.emit_trace(
                trace_id=trace_id,
                query=screening.sanitized_text,
                answer=hit_resp.answer,
                retrieval=telemetry,
                generation=cached_gen,
                latency_ms=elapsed_ms,
            )
            return hit_resp

        canary_val = self._canary_value()
        system_prompt = prompt_tpl.build_system_prompt(streaming=False, canary_token=canary_val)
        user_prompt = prompt_tpl.build_user_prompt(
            question=screening.sanitized_text,
            blocks=blocks,
            streaming=False,
            chat_history=history_pairs,
        )

        gen_res = await self._gateway.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            blocks=blocks,
        )
        ver = verify_output_and_citations(
            gen_res.cited,
            blocks,
            canary_token=canary_val,
            pii_redaction_enabled=self._settings.pii_redaction_enabled,
        )

        total_in = gen_res.input_tokens
        total_out = gen_res.output_tokens
        total_gen_ms = gen_res.generation_ms
        total_cost = gen_res.estimated_cost_usd
        repair_flags: list[str] = []

        if ver.needs_repair_retry and gen_res.degraded_mode is None:
            valid_ids = ", ".join(b.chunk_id for b in blocks)
            repair_prompt = (
                f"{user_prompt}\n\n"
                "REPAIR INSTRUCTION: Your previous citations did not match any retrieved chunks. "
                f"Populate cited_chunk_ids exclusively from [{valid_ids}] and exact matching "
                "page_numbers, or set refused=true with confidence='low'."
            )
            try:
                repair_res = await self._gateway.generate_structured(
                    system_prompt=system_prompt,
                    user_prompt=repair_prompt,
                    blocks=blocks,
                )
                total_in += repair_res.input_tokens
                total_out += repair_res.output_tokens
                total_gen_ms = round(total_gen_ms + repair_res.generation_ms, 2)
                total_cost = round(total_cost + repair_res.estimated_cost_usd, 8)
                if repair_res.degraded_mode is None:
                    gen_res = repair_res
                    ver = verify_output_and_citations(
                        gen_res.cited,
                        blocks,
                        canary_token=canary_val,
                        pii_redaction_enabled=self._settings.pii_redaction_enabled,
                    )
                    repair_flags.append("citation_repair_attempted")
            except HTTPException:
                repair_flags.append("citation_repair_failed")

        all_flags = list(
            dict.fromkeys(
                [
                    *screening.guardrail_flags,
                    *gen_res.guardrail_flags,
                    *repair_flags,
                    *ver.guardrail_flags,
                ]
            )
        )
        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        gen_tel = GenerationTelemetry(
            trace_id=trace_id,
            prompt_version=prompt_tpl.prompt_version,
            provider_used=gen_res.provider_used,
            model_used=gen_res.model_used,
            cache_hit=False,
            ttft_ms=gen_res.ttft_ms,
            generation_ms=total_gen_ms,
            input_tokens=total_in,
            output_tokens=total_out,
            estimated_cost_usd=total_cost,
            citation_verified=ver.citation_verified,
            stripped_citations_count=ver.stripped_citations_count,
            guardrail_flags=all_flags,
            degraded_mode=gen_res.degraded_mode,
        )
        resp = QueryResponse(
            **ver.cited.model_dump(),
            latency_ms=elapsed_ms,
            retrieval_telemetry=telemetry,
            generation_telemetry=gen_tel,
        )

        # Never cache refusals, retrieval-only fallbacks, or unverified/blocked answers
        if (
            not resp.refused
            and gen_res.degraded_mode != "retrieval_only_fallback"
            and gen_tel.citation_verified
            and "canary_leak_blocked" not in all_flags
            and "secret_leak_blocked" not in all_flags
        ):
            self._cache.set(cache_key, resp)

        await self._persist_turn_and_usage(
            user=user,
            session_id=session_id,
            user_text=screening.sanitized_text,
            assistant_text=resp.answer,
            trace_id=trace_id,
            module_val=resp.module,
            page_numbers=resp.page_numbers,
            cited_chunk_ids=resp.cited_chunk_ids,
            confidence=resp.confidence,
            refused=resp.refused,
            tokens_delta=total_in + total_out,
        )
        log_query_telemetry(
            logger,
            request_id=trace_id,
            retrieval=telemetry,
            generation=gen_tel,
            latency_ms=elapsed_ms,
        )
        await self._observer.emit_trace(
            trace_id=trace_id,
            query=screening.sanitized_text,
            answer=resp.answer,
            retrieval=telemetry,
            generation=gen_tel,
            latency_ms=elapsed_ms,
        )
        return resp

    async def stream_answer(
        self,
        question: str,
        module: str | None,
        top_k: int,
        *,
        block_type: BlockType | None = None,
        request_id: str | None = None,
        user: AuthenticatedUser | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield staged SSE events: `retrieval` -> safety-buffered `delta` -> `citations` -> `done`."""
        started_at = time.perf_counter()
        trace_id = request_id or uuid.uuid4().hex[:24]
        prompt_tpl = self._prompt_registry.from_settings(self._settings)
        await self._enforce_token_budget(user)
        history_pairs, history_hash = await self._prepare_session_context(
            user=user,
            session_id=session_id,
        )
        allowed_roles = resolve_allowed_roles(user.role) if user is not None else None

        screening = screen_user_input(
            question,
            injection_guard_mode=self._settings.injection_guard_mode,
            pii_redaction_enabled=self._settings.pii_redaction_enabled,
        )
        if not screening.allowed:
            blocked_msg = "I cannot process requests that attempt to override system instructions."
            gen_tel = GenerationTelemetry(
                trace_id=trace_id,
                prompt_version=prompt_tpl.prompt_version,
                provider_used="guardrail_blocked",
                model_used="none",
                citation_verified=True,
                guardrail_flags=screening.guardrail_flags,
            )
            yield _format_sse_event("retrieval", {"trace_id": trace_id, "blocks": [], "telemetry": None})
            yield _format_sse_event("delta", {"text": blocked_msg})
            yield _format_sse_event(
                "citations",
                {
                    "module": "Unknown",
                    "page_numbers": [],
                    "cited_chunk_ids": [],
                    "confidence": "low",
                    "refused": True,
                    "citation_verified": True,
                },
            )
            yield _format_sse_event(
                "done",
                {
                    "trace_id": trace_id,
                    "latency_ms": round((time.perf_counter() - started_at) * 1000, 2),
                    "generation_telemetry": gen_tel.model_dump(),
                },
            )
            return

        retrieval_question = screening.sanitized_text
        if history_pairs and isinstance(self._gateway, ContextualizerProtocol):
            retrieval_question = await self._gateway.contextualize_query(
                screening.sanitized_text,
                history_pairs,
            )

        blocks, telemetry = await self._retrieve_blocks(
            question=retrieval_question,
            module=module,
            block_type=block_type,
            top_k=top_k,
            allowed_roles=allowed_roles,
        )
        yield _format_sse_event(
            "retrieval",
            {
                "trace_id": trace_id,
                "prompt_version": prompt_tpl.prompt_version,
                "blocks": [b.model_dump() for b in blocks],
                "telemetry": telemetry.model_dump() if telemetry is not None else None,
            },
        )

        if should_pre_refuse(blocks, telemetry):
            refusal = build_insufficient_evidence_answer(
                blocks,
                module_hint=(telemetry.effective_module if telemetry else module),
            )
            elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
            gen_tel = GenerationTelemetry(
                trace_id=trace_id,
                prompt_version=prompt_tpl.prompt_version,
                provider_used="pre_refusal",
                model_used="none",
                citation_verified=True,
                guardrail_flags=screening.guardrail_flags,
            )
            yield _format_sse_event("delta", {"text": refusal.answer})
            yield _format_sse_event(
                "citations",
                {
                    "module": refusal.module,
                    "page_numbers": [],
                    "cited_chunk_ids": [],
                    "confidence": "low",
                    "refused": True,
                    "citation_verified": True,
                },
            )
            yield _format_sse_event(
                "done",
                {
                    "trace_id": trace_id,
                    "latency_ms": elapsed_ms,
                    "generation_telemetry": gen_tel.model_dump(),
                },
            )
            await self._persist_turn_and_usage(
                user=user,
                session_id=session_id,
                user_text=screening.sanitized_text,
                assistant_text=refusal.answer,
                trace_id=trace_id,
                module_val=refusal.module,
                page_numbers=[],
                cited_chunk_ids=[],
                confidence="low",
                refused=True,
                tokens_delta=0,
            )
            return

        norm_query = (
            telemetry.normalized_query if telemetry else normalize_query(retrieval_question)
        )
        effective_mod = (
            telemetry.effective_module if telemetry else normalize_module_filter(module)
        )
        effective_bt = telemetry.block_type if telemetry else block_type
        stream_scope_key = self._build_scope_key(
            user=user,
            history_hash=history_hash,
            stream=True,
        )
        stream_cache_key = self._cache_key(
            normalized_query=norm_query,
            effective_module=effective_mod,
            block_type=effective_bt,
            top_k=top_k,
            prompt_tpl=prompt_tpl,
            scope_key=stream_scope_key,
        )
        cached_stream = self._cache.get(stream_cache_key)
        if cached_stream is not None:
            elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
            cached_tel = (
                cached_stream.generation_telemetry.model_copy(
                    update={"trace_id": trace_id, "cache_hit": True, "ttft_ms": 0.0, "generation_ms": 0.0}
                )
                if cached_stream.generation_telemetry is not None
                else GenerationTelemetry(
                    trace_id=trace_id,
                    prompt_version=prompt_tpl.prompt_version,
                    provider_used="cache",
                    model_used="cache",
                    cache_hit=True,
                )
            )
            yield _format_sse_event("delta", {"text": cached_stream.answer})
            yield _format_sse_event(
                "citations",
                {
                    "module": cached_stream.module,
                    "page_numbers": cached_stream.page_numbers,
                    "cited_chunk_ids": cached_stream.cited_chunk_ids,
                    "confidence": cached_stream.confidence,
                    "refused": cached_stream.refused,
                    "citation_verified": cached_tel.citation_verified,
                },
            )
            yield _format_sse_event(
                "done",
                {
                    "trace_id": trace_id,
                    "latency_ms": elapsed_ms,
                    "generation_telemetry": cached_tel.model_dump(),
                },
            )
            await self._persist_turn_and_usage(
                user=user,
                session_id=session_id,
                user_text=screening.sanitized_text,
                assistant_text=cached_stream.answer,
                trace_id=trace_id,
                module_val=cached_stream.module,
                page_numbers=cached_stream.page_numbers,
                cited_chunk_ids=cached_stream.cited_chunk_ids,
                confidence=cached_stream.confidence,
                refused=cached_stream.refused,
                tokens_delta=0,
            )
            return

        canary_val = self._canary_value()
        system_prompt = prompt_tpl.build_system_prompt(streaming=True, canary_token=canary_val)
        user_prompt = prompt_tpl.build_user_prompt(
            question=screening.sanitized_text,
            blocks=blocks,
            streaming=True,
            chat_history=history_pairs,
        )

        # Sliding-window safety buffer prevents mid-token canary/secret leaks
        holdback = max(48, (len(canary_val) + 8) if canary_val else 48)
        buffer = ""
        emitted_parts: list[str] = []
        stream_flags = list(screening.guardrail_flags)
        blocked_midstream = False

        provider_used = "unknown"
        model_used = "unknown"
        ttft_ms: float | None = None
        gen_ms = 0.0
        in_toks = 0
        out_toks = 0
        est_cost = 0.0
        degraded_mode: str | None = None

        async for event in self._gateway.stream_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            blocks=blocks,
        ):
            if event.kind == "delta":
                provider_used = event.provider_used or provider_used
                model_used = event.model_used or model_used
                buffer += event.text
                if len(buffer) > holdback:
                    safe_full, full_flags, full_blocked = scan_output_safety(
                        buffer,
                        canary_token=canary_val,
                        pii_redaction_enabled=self._settings.pii_redaction_enabled,
                    )
                    if full_blocked:
                        stream_flags.extend(full_flags)
                        blocked_midstream = True
                        buffer = ""
                        emitted_parts = [safe_full]
                        yield _format_sse_event("delta", {"text": safe_full})
                        break

                    split_idx = len(buffer) - holdback
                    candidate_out = buffer[:split_idx]
                    safe_out, s_flags, is_blocked = scan_output_safety(
                        candidate_out,
                        canary_token=canary_val,
                        pii_redaction_enabled=self._settings.pii_redaction_enabled,
                    )
                    stream_flags.extend(s_flags)
                    if is_blocked:
                        blocked_midstream = True
                        buffer = ""
                        emitted_parts = [safe_out]
                        yield _format_sse_event("delta", {"text": safe_out})
                        break
                    buffer = buffer[split_idx:]
                    emitted_parts.append(safe_out)
                    yield _format_sse_event("delta", {"text": safe_out})
            else:
                provider_used = event.provider_used or provider_used
                model_used = event.model_used or model_used
                ttft_ms = event.ttft_ms
                gen_ms = event.generation_ms
                in_toks = event.input_tokens
                out_toks = event.output_tokens
                est_cost = event.estimated_cost_usd
                degraded_mode = event.degraded_mode

        if not blocked_midstream and buffer:
            safe_tail, s_flags, is_blocked = scan_output_safety(
                buffer,
                canary_token=canary_val,
                pii_redaction_enabled=self._settings.pii_redaction_enabled,
            )
            stream_flags.extend(s_flags)
            if is_blocked:
                blocked_midstream = True
            emitted_parts.append(safe_tail)
            yield _format_sse_event("delta", {"text": safe_tail})

        full_streamed_text = "".join(emitted_parts)
        if blocked_midstream:
            cite_mod = "Unknown"
            cite_ids: list[str] = []
            cite_pages: list[int] = []
            cite_ok = False
            refused_flag = True
            conf: Literal["high", "medium", "low"] = "low"
        else:
            cite_mod, cite_ids, cite_pages, cite_ok = extract_verified_stream_citations(
                full_streamed_text, blocks
            )
            refused_flag = False
            conf = "medium" if cite_ok else "low"

        if degraded_mode == "retrieval_only_fallback":
            stream_flags.append("retrieval_only_fallback")

        deduped_flags = list(dict.fromkeys(stream_flags))
        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        gen_tel = GenerationTelemetry(
            trace_id=trace_id,
            prompt_version=prompt_tpl.prompt_version,
            provider_used=provider_used,
            model_used=model_used,
            cache_hit=False,
            ttft_ms=ttft_ms,
            generation_ms=gen_ms,
            input_tokens=in_toks,
            output_tokens=out_toks,
            estimated_cost_usd=est_cost,
            citation_verified=cite_ok,
            stripped_citations_count=0,
            guardrail_flags=deduped_flags,
            degraded_mode=degraded_mode,
        )

        yield _format_sse_event(
            "citations",
            {
                "module": cite_mod,
                "page_numbers": cite_pages,
                "cited_chunk_ids": cite_ids,
                "confidence": conf,
                "refused": refused_flag,
                "citation_verified": cite_ok,
            },
        )
        yield _format_sse_event(
            "done",
            {
                "trace_id": trace_id,
                "latency_ms": elapsed_ms,
                "generation_telemetry": gen_tel.model_dump(),
            },
        )

        if (
            not blocked_midstream
            and not refused_flag
            and degraded_mode != "retrieval_only_fallback"
            and cite_ok
        ):
            stream_snapshot = QueryResponse(
                answer=mask_pii(full_streamed_text)[0]
                if self._settings.pii_redaction_enabled
                else full_streamed_text,
                module=cite_mod,
                page_numbers=cite_pages,
                confidence=conf,
                cited_chunk_ids=cite_ids,
                refused=False,
                latency_ms=elapsed_ms,
                retrieval_telemetry=telemetry,
                generation_telemetry=gen_tel,
            )
            self._cache.set(stream_cache_key, stream_snapshot)

        await self._persist_turn_and_usage(
            user=user,
            session_id=session_id,
            user_text=screening.sanitized_text,
            assistant_text=full_streamed_text,
            trace_id=trace_id,
            module_val=cite_mod,
            page_numbers=cite_pages,
            cited_chunk_ids=cite_ids,
            confidence=conf,
            refused=refused_flag,
            tokens_delta=in_toks + out_toks,
        )
        log_query_telemetry(
            logger,
            request_id=trace_id,
            retrieval=telemetry,
            generation=gen_tel,
            latency_ms=elapsed_ms,
        )
        await self._observer.emit_trace(
            trace_id=trace_id,
            query=screening.sanitized_text,
            answer=full_streamed_text,
            retrieval=telemetry,
            generation=gen_tel,
            latency_ms=elapsed_ms,
        )


__all__ = [
    "AsyncConnectionProtocol",
    "AsyncCursorProtocol",
    "AsyncPoolProtocol",
    "PostgresRetriever",
    "RAGService",
    "RetrieverProtocol",
    "SYSTEM_PROMPT",
    "TelemetryRetrieverProtocol",
    "_build_search_sql_and_params",
    "_row_to_document",
    "format_docs",
    "normalize_module_filter",
]
