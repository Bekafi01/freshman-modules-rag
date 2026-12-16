import asyncio
import logging
import time
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from fastapi import HTTPException, status
from langchain_core.documents import Document
from pgvector import Vector
from pydantic import ValidationError

from api.config import Settings
from api.schemas import (
    CitedAnswer,
    QueryResponse,
    RetrievalTelemetry,
    RetrievedBlock,
    RetrieveResponse,
)
from src.embeddings import EmbeddingClient
from src.hybrid_sql import (
    SELECT_CHUNK_COLUMNS as _SELECT_CHUNK_COLUMNS,
)
from src.hybrid_sql import (
    build_search_sql_and_params as _build_search_sql_and_params,
)
from src.hybrid_sql import (
    row_to_document as _row_to_document,
)
from src.pg_store import check_embedding_compatibility
from src.rag_context import (
    AssembledContextBlock,
    expand_neighbor_chunks_async,
    format_assembled_blocks,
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

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an academic tutor for Ethiopian university freshman students. "
    "Answer clearly and concisely based ONLY on the provided textbook context. "
    "Always cite the module and page numbers where you found the evidence. "
    'If the answer cannot be found in the context, reply with: '
    '"I cannot find this information in the provided textbook." and set confidence to "low".'
)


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
    ) -> dict[str, Any]:
        _ = include
        if not ids:
            return {"ids": [], "documents": [], "metadatas": []}

        sql = f"{_SELECT_CHUNK_COLUMNS}\nWHERE chunk_id = ANY(%s)"
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (list(ids),))
            rows = await cur.fetchall()

        docs = [_row_to_document(row) for row in rows]
        return {
            "ids": [str(doc.id) for doc in docs],
            "documents": [doc.page_content for doc in docs],
            "metadatas": [dict(doc.metadata) for doc in docs],
        }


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

    async def verify_startup(self) -> None:
        """Fail fast on missing tables or incompatible stored embedding model/dim."""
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
        )
        is_filtered = effective_module is not None or validated_block_type is not None
        rows = await self._execute_search_query(
            sql,
            params,
            use_iterative_scan=is_filtered and query_vector is not None and self._supports_iterative_scan,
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
        expanded_docs = await expand_neighbor_chunks_async(
            selected_primary,
            self._lookup_store,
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
    ) -> RetrieveResponse:
        _, assembled_blocks, telemetry = await self._run_pipeline(
            query=query,
            module=module,
            block_type=block_type,
            top_k=top_k,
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


def _format_retrieved_blocks_for_llm(blocks: Sequence[RetrievedBlock]) -> str:
    assembled = [
        AssembledContextBlock(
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
        for b in blocks
    ]
    return format_assembled_blocks(assembled)


class RAGService:
    """Async RAG orchestrator enforcing concurrency limits and HTTP error boundaries."""

    def __init__(
        self,
        settings: Settings,
        retriever: RetrieverProtocol,
        http_client: httpx.AsyncClient,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._http_client = http_client
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_llm_calls)

    async def answer(
        self,
        question: str,
        module: str | None,
        top_k: int,
        *,
        block_type: BlockType | None = None,
    ) -> QueryResponse:
        started_at = time.perf_counter()
        telemetry: RetrievalTelemetry | None = None

        if isinstance(self._retriever, TelemetryRetrieverProtocol):
            retrieve_result = await self._retriever.retrieve_with_telemetry(
                query=question,
                module=module,
                block_type=block_type,
                top_k=top_k,
            )
            context = _format_retrieved_blocks_for_llm(retrieve_result.blocks)
            telemetry = retrieve_result.telemetry
        else:
            docs = await self._retriever.retrieve(question, module, top_k)
            context = format_docs(docs)

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._settings.gemini_model}:generateContent"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": f"Context:\n{context}\n\nQuestion: {question}"}],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": CitedAnswer.model_json_schema(),
            },
        }
        headers = {"x-goog-api-key": self._settings.gemini_api_key.get_secret_value()}

        async with self._semaphore:
            try:
                resp = await self._http_client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self._settings.llm_timeout_seconds,
                )
                resp.raise_for_status()
            except httpx.TimeoutException as exc:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Upstream LLM request timed out.",
                ) from exc
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Upstream LLM rate limit exceeded. Please retry shortly.",
                    ) from exc
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Upstream LLM HTTP error: {exc.response.status_code}.",
                ) from exc
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Upstream LLM transport failure.",
                ) from exc

        try:
            body = resp.json()
            raw_json = body["candidates"][0]["content"]["parts"][0]["text"]
            cited = CitedAnswer.model_validate_json(raw_json)
        except (KeyError, IndexError, TypeError, ValidationError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Malformed structured output from upstream LLM.",
            ) from exc

        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        return QueryResponse(
            **cited.model_dump(),
            latency_ms=elapsed_ms,
            retrieval_telemetry=telemetry,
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
    "format_docs",
    "normalize_module_filter",
]
