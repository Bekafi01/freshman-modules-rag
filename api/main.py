import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, cast

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse

from api.config import Settings, get_settings
from api.rag_service import (
    PostgresRetriever,
    RAGService,
    RetrieverProtocol,
    TelemetryRetrieverProtocol,
)
from api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from src.embeddings import GeminiEmbeddingClient
from src.llm_gateway import LLMGateway, LLMGatewayProtocol
from src.observability import (
    AsyncPostgresFeedbackStore,
    FeedbackStoreProtocol,
    InMemoryFeedbackStore,
    LangfuseObserver,
    TokenBucketRateLimiter,
)
from src.pg_store import create_async_pool
from src.prompts import DEFAULT_PROMPT_REGISTRY
from src.reranker import build_reranker
from src.response_cache import InMemoryTTLCache, ResponseCacheProtocol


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
    gateway = LLMGateway(settings=settings, http_client=http_client)
    cache = InMemoryTTLCache(
        enabled=settings.response_cache_enabled,
        ttl_seconds=settings.response_cache_ttl_seconds,
        max_entries=settings.response_cache_max_entries,
    )
    observer = LangfuseObserver(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
        http_client=http_client,
    )
    rate_limiter = TokenBucketRateLimiter(rate_limit_rpm=settings.rate_limit_rpm)
    feedback_store = AsyncPostgresFeedbackStore(pool)

    await pool.open(wait=True)
    try:
        await retriever.verify_startup()
        app.state.settings = settings
        app.state.http_client = http_client
        app.state.pool = pool
        app.state.retriever = retriever
        app.state.gateway = gateway
        app.state.cache = cache
        app.state.observer = observer
        app.state.rate_limiter = rate_limiter
        app.state.feedback_store = feedback_store
        yield
    finally:
        await http_client.aclose()
        await pool.close()


app = FastAPI(title="Freshman Modules RAG API", version="0.3.0", lifespan=lifespan)


@app.middleware("http")
async def attach_request_id(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    request_id = (request.headers.get("X-Request-ID") or "").strip() or uuid.uuid4().hex[:24]
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


def get_retriever(request: Request) -> RetrieverProtocol:
    return cast(RetrieverProtocol, request.app.state.retriever)


def get_http_client(request: Request) -> httpx.AsyncClient:
    return cast(httpx.AsyncClient, request.app.state.http_client)


def get_request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", uuid.uuid4().hex[:24]))


def enforce_rate_limit(request: Request) -> None:
    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        return
    forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    client_host = request.client.host if request.client is not None else "local"
    client_key = forwarded or client_host
    allowed, retry_after = cast(TokenBucketRateLimiter, limiter).check(client_key)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )


def get_feedback_store(request: Request) -> FeedbackStoreProtocol:
    store = getattr(request.app.state, "feedback_store", None)
    if store is None:
        return InMemoryFeedbackStore()
    return cast(FeedbackStoreProtocol, store)


def get_rag_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    retriever: Annotated[RetrieverProtocol, Depends(get_retriever)],
    http_client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
) -> RAGService:
    gateway = cast(LLMGatewayProtocol | None, getattr(request.app.state, "gateway", None))
    cache = cast(ResponseCacheProtocol | None, getattr(request.app.state, "cache", None))
    observer = cast(LangfuseObserver | None, getattr(request.app.state, "observer", None))
    return RAGService(
        settings=settings,
        retriever=retriever,
        http_client=http_client,
        prompt_registry=DEFAULT_PROMPT_REGISTRY,
        gateway=gateway,
        cache=cache,
        observer=observer,
    )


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


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(enforce_rate_limit)])
async def query_textbooks(
    payload: QueryRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
    request_id: Annotated[str, Depends(get_request_id)],
) -> QueryResponse:
    return await service.answer(
        question=payload.question,
        module=payload.module,
        top_k=payload.top_k,
        block_type=payload.block_type,
        request_id=request_id,
    )


@app.post("/query/stream", dependencies=[Depends(enforce_rate_limit)])
async def query_textbooks_stream(
    payload: QueryRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
    request_id: Annotated[str, Depends(get_request_id)],
) -> StreamingResponse:
    return StreamingResponse(
        service.stream_answer(
            question=payload.question,
            module=payload.module,
            top_k=payload.top_k,
            block_type=payload.block_type,
            request_id=request_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def submit_feedback(
    payload: FeedbackRequest,
    store: Annotated[FeedbackStoreProtocol, Depends(get_feedback_store)],
) -> FeedbackResponse:
    return await store.save_feedback(payload)
