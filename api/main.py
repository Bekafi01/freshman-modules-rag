from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, cast

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, status

from api.config import Settings, get_settings
from api.rag_service import (
    PostgresRetriever,
    RAGService,
    RetrieverProtocol,
    TelemetryRetrieverProtocol,
)
from api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from src.embeddings import GeminiEmbeddingClient
from src.pg_store import create_async_pool
from src.reranker import build_reranker


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    http_client = httpx.AsyncClient()
    pool = create_async_pool(settings=settings)
    embedder = GeminiEmbeddingClient(settings=settings)
    reranker = build_reranker(settings=settings, http_client=http_client)
    retriever = PostgresRetriever(
        pool=pool,
        embedder=embedder,
        settings=settings,
        reranker=reranker,
    )

    await pool.open(wait=True)
    try:
        await retriever.verify_startup()
        app.state.settings = settings
        app.state.http_client = http_client
        app.state.pool = pool
        app.state.retriever = retriever
        yield
    finally:
        await http_client.aclose()
        await pool.close()


app = FastAPI(title="Freshman Modules RAG API", version="0.2.0", lifespan=lifespan)


def get_retriever(request: Request) -> RetrieverProtocol:
    return cast(RetrieverProtocol, request.app.state.retriever)


def get_http_client(request: Request) -> httpx.AsyncClient:
    return cast(httpx.AsyncClient, request.app.state.http_client)


def get_rag_service(
    settings: Annotated[Settings, Depends(get_settings)],
    retriever: Annotated[RetrieverProtocol, Depends(get_retriever)],
    http_client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
) -> RAGService:
    return RAGService(settings=settings, retriever=retriever, http_client=http_client)


@app.get("/health", response_model=HealthResponse)
async def health(
    settings: Annotated[Settings, Depends(get_settings)],
    retriever: Annotated[RetrieverProtocol, Depends(get_retriever)],
) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
        vector_count=await retriever.count(),
    )


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_textbooks(
    payload: RetrieveRequest,
    retriever: Annotated[RetrieverProtocol, Depends(get_retriever)],
) -> RetrieveResponse:
    if not isinstance(retriever, TelemetryRetrieverProtocol):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Configured retriever does not support telemetry retrieval responses.",
        )
    return await retriever.retrieve_with_telemetry(
        query=payload.question,
        module=payload.module,
        block_type=payload.block_type,
        top_k=payload.top_k,
    )


@app.post("/query", response_model=QueryResponse)
async def query_textbooks(
    payload: QueryRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> QueryResponse:
    return await service.answer(
        question=payload.question,
        module=payload.module,
        top_k=payload.top_k,
        block_type=payload.block_type,
    )