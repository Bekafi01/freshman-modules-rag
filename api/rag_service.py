import asyncio
import time
from collections.abc import Sequence
from typing import Any, Protocol

import httpx
from fastapi import HTTPException, status
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import ValidationError

from api.config import Settings
from api.schemas import CitedAnswer, QueryResponse
from src.rag_context import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    expand_neighbor_chunks,
    format_context_docs,
)

SYSTEM_PROMPT = (
    "You are an academic tutor for Ethiopian university freshman students. "
    "Answer clearly and concisely based ONLY on the provided textbook context. "
    "Always cite the module and page numbers where you found the evidence. "
    'If the answer cannot be found in the context, reply with: '
    '"I cannot find this information in the provided textbook." and set confidence to "low".'
)


class RetrieverProtocol(Protocol):
    async def retrieve(self, query: str, module: str | None, top_k: int) -> list[Document]: ...
    def count(self) -> int: ...


class ChromaNeighborRetriever:
    """Thread-offloaded ChromaDB retriever with metadata-driven bidirectional neighbor expansion."""

    def __init__(self, settings: Settings) -> None:
        embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.gemini_api_key,
        )
        self._vectorstore = Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=embeddings,
            persist_directory=str(settings.chroma_persist_dir),
        )
        all_ids = self._vectorstore.get(include=[]).get("ids") or []
        self._total_chunks = len(all_ids)

    def count(self) -> int:
        return self._total_chunks

    def _sync_retrieve(
        self,
        query: str,
        module: str | None,
        top_k: int,
        forward_steps: int = 1,
        backward_steps: int = 1,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    ) -> list[Document]:
        search_kwargs: dict[str, Any] = {"k": top_k}
        if module:
            variants = [
                module,
                module.lower(),
                module.replace(" ", "_"),
                module.lower().replace(" ", "_"),
            ]
            search_kwargs["filter"] = {"module": {"$in": variants}}

        raw_docs = self._vectorstore.similarity_search(query, **search_kwargs)
        if not raw_docs:
            return []

        return expand_neighbor_chunks(
            raw_docs,
            self._vectorstore,
            forward_steps=forward_steps,
            backward_steps=backward_steps,
            max_context_tokens=max_context_tokens,
        )

    async def retrieve(self, query: str, module: str | None, top_k: int) -> list[Document]:
        return await asyncio.to_thread(self._sync_retrieve, query, module, top_k)


def format_docs(docs: Sequence[Document]) -> str:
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