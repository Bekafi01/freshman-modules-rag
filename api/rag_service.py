import asyncio
import time
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol

import httpx
from fastapi import HTTPException, status
from langchain_core.documents import Document
from pgvector import Vector
from pydantic import ValidationError

from api.config import Settings
from api.schemas import CitedAnswer, QueryResponse
from src.embeddings import EmbeddingClient
from src.pg_store import check_embedding_compatibility
from src.rag_context import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    expand_neighbor_chunks_async,
    format_context_docs,
)

SYSTEM_PROMPT = (
    "You are an academic tutor for Ethiopian university freshman students. "
    "Answer clearly and concisely based ONLY on the provided textbook context. "
    "Always cite the module and page numbers where you found the evidence. "
    'If the answer cannot be found in the context, reply with: '
    '"I cannot find this information in the provided textbook." and set confidence to "low".'
)

_SELECT_CHUNK_COLUMNS = """
SELECT
    chunk_id,
    doc_id,
    chunk_index,
    prev_chunk_id,
    next_chunk_id,
    search_text,
    content,
    section_path,
    block_type,
    page_start,
    page_end,
    printed_page_start,
    printed_page_end
FROM chunks
"""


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


def normalize_module_filter(module: str | None) -> str | None:
    """Normalize display module names (e.g. 'Emerging Technologies') to `doc_id` keys."""
    if module is None:
        return None
    cleaned = module.strip()
    if not cleaned:
        return None
    return cleaned.lower().replace(" ", "_")


def _row_to_document(row: Sequence[Any]) -> Document:
    (
        chunk_id,
        doc_id,
        chunk_index,
        prev_chunk_id,
        next_chunk_id,
        search_text,
        content,
        section_path,
        block_type,
        page_start,
        page_end,
        printed_page_start,
        printed_page_end,
    ) = row

    if isinstance(section_path, (list, tuple)):
        section_str = " > ".join(str(part) for part in section_path if str(part).strip())
    else:
        section_str = str(section_path or "").strip()

    page_start_int = int(page_start)
    page_end_int = int(page_end)
    metadata: dict[str, Any] = {
        "chunk_id": str(chunk_id),
        "doc_id": str(doc_id),
        "module": str(doc_id),
        "chunk_index": int(chunk_index),
        "prev_chunk_id": str(prev_chunk_id) if prev_chunk_id is not None else None,
        "next_chunk_id": str(next_chunk_id) if next_chunk_id is not None else None,
        "section_path": section_str,
        "block_type": str(block_type),
        "page_start": page_start_int,
        "page_end": page_end_int,
        "page_number": page_start_int,
        "printed_page_start": (
            str(printed_page_start) if printed_page_start is not None else None
        ),
        "printed_page_end": (
            str(printed_page_end) if printed_page_end is not None else None
        ),
        "display_content": str(content),
    }
    return Document(page_content=str(search_text), metadata=metadata, id=str(chunk_id))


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
    """Async pgvector retriever with metadata-driven bidirectional neighbor expansion."""

    def __init__(
        self,
        *,
        pool: AsyncPoolProtocol,
        embedder: EmbeddingClient,
        settings: Settings,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    ) -> None:
        self._pool = pool
        self._embedder = embedder
        self._settings = settings
        self._max_context_tokens = max_context_tokens
        self._lookup_store = _PostgresChunkLookupStore(pool)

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

    async def retrieve(self, query: str, module: str | None, top_k: int) -> list[Document]:
        if top_k <= 0:
            return []

        query_vector = Vector(await self._embedder.aembed_query(query))
        normalized_module = normalize_module_filter(module)

        if normalized_module is not None:
            sql = (
                f"{_SELECT_CHUNK_COLUMNS}\n"
                "WHERE LOWER(doc_id) = LOWER(%s)\n"
                "ORDER BY embedding <=> %s\n"
                "LIMIT %s"
            )
            params: tuple[Any, ...] = (normalized_module, query_vector, top_k)
        else:
            sql = f"{_SELECT_CHUNK_COLUMNS}\nORDER BY embedding <=> %s\nLIMIT %s"
            params = (query_vector, top_k)

        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()

        primary_docs = [_row_to_document(row) for row in rows]
        return await expand_neighbor_chunks_async(
            primary_docs,
            self._lookup_store,
            forward_steps=1,
            backward_steps=1,
            max_context_tokens=self._max_context_tokens,
        )


def format_docs(docs: Sequence[Document]) -> str:
    """Format context chunks with module, section path, and page numbers."""
    return format_context_docs(docs)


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

    async def answer(self, question: str, module: str | None, top_k: int) -> QueryResponse:
        started_at = time.perf_counter()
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
        return QueryResponse(**cited.model_dump(), latency_ms=elapsed_ms)


__all__ = [
    "AsyncConnectionProtocol",
    "AsyncCursorProtocol",
    "AsyncPoolProtocol",
    "PostgresRetriever",
    "RAGService",
    "RetrieverProtocol",
    "SYSTEM_PROMPT",
    "format_docs",
    "normalize_module_filter",
]
