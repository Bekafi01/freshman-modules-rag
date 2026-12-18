import json
import os
import sys
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, cast

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from api.config import Settings, get_settings, resolve_jwt_secret
from api.rag_service import (
    PostgresRetriever,
    RAGService,
    RetrieverProtocol,
    TelemetryRetrieverProtocol,
    execute_telemetry_retrieve,
)
from api.schemas import (
    ChatMessageItem,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    LoginRequest,
    QueryRequest,
    QueryResponse,
    RegisterRequest,
    RetrieveRequest,
    RetrieveResponse,
    SessionCreateRequest,
    SessionDetailResponse,
    SessionSummary,
    TokenResponse,
    UserProfileResponse,
)
from src.auth import (
    AsyncPostgresUserStore,
    AuthenticatedUser,
    AuthError,
    DuplicateEmailError,
    InMemoryUserStore,
    UserAuthStoreProtocol,
    create_access_token,
    decode_access_token,
    resolve_allowed_roles,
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
from src.session_store import (
    AsyncPostgresSessionStore,
    InMemorySessionStore,
    SessionStoreProtocol,
)


def _initial_cors_origins() -> list[str]:
    """Read CORS origins from environment/.env without forcing full Settings validation at import."""
    load_dotenv()
    raw = os.getenv("CORS_ALLOW_ORIGINS", "").strip()
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(origin).strip() for origin in parsed if str(origin).strip()]
        except json.JSONDecodeError:
            pass
    if raw:
        return [part.strip() for part in raw.split(",") if part.strip()]
    return ["http://localhost:3000"]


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
    user_rate_limiter = TokenBucketRateLimiter(rate_limit_rpm=settings.user_rate_limit_rpm)
    feedback_store = AsyncPostgresFeedbackStore(pool)
    user_store = AsyncPostgresUserStore(pool)
    session_store = AsyncPostgresSessionStore(pool)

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
        app.state.user_rate_limiter = user_rate_limiter
        app.state.feedback_store = feedback_store
        app.state.user_store = user_store
        app.state.session_store = session_store
        yield
    finally:
        await http_client.aclose()
        await pool.close()


app = FastAPI(title="Freshman Modules RAG API", version="0.4.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_initial_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "Retry-After"],
)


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


def get_user_store(request: Request) -> UserAuthStoreProtocol:
    store = getattr(request.app.state, "user_store", None)
    if store is None:
        store = InMemoryUserStore()
        request.app.state.user_store = store
    return cast(UserAuthStoreProtocol, store)


def get_session_store(request: Request) -> SessionStoreProtocol:
    store = getattr(request.app.state, "session_store", None)
    if store is None:
        store = InMemorySessionStore()
        request.app.state.session_store = store
    return cast(SessionStoreProtocol, store)


def get_feedback_store(request: Request) -> FeedbackStoreProtocol:
    store = getattr(request.app.state, "feedback_store", None)
    if store is None:
        store = InMemoryFeedbackStore()
        request.app.state.feedback_store = store
    return cast(FeedbackStoreProtocol, store)


async def get_current_user(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    user_store: Annotated[UserAuthStoreProtocol, Depends(get_user_store)],
) -> AuthenticatedUser | None:
    auth_header = (request.headers.get("Authorization") or "").strip()
    if not auth_header:
        if settings.auth_required:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return None

    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        claims = decode_access_token(token.strip(), secret=resolve_jwt_secret(settings))
    except (AuthError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    stored_user = await user_store.get_user_by_id(claims.sub)
    if stored_user is not None:
        return stored_user
    return AuthenticatedUser(
        user_id=claims.sub,
        email=claims.email,
        role=claims.role,
        daily_token_limit=settings.daily_user_token_limit,
    )


async def require_authenticated_user(
    user: Annotated[AuthenticatedUser | None, Depends(get_current_user)],
) -> AuthenticatedUser:
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def enforce_rate_limit(
    request: Request,
    user: Annotated[AuthenticatedUser | None, Depends(get_current_user)],
) -> None:
    if user is not None:
        limiter = getattr(request.app.state, "user_rate_limiter", None) or getattr(
            request.app.state, "rate_limiter", None
        )
        client_key = f"user:{user.user_id}"
    else:
        limiter = getattr(request.app.state, "rate_limiter", None)
        forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        client_host = request.client.host if request.client is not None else "local"
        client_key = forwarded or client_host

    if limiter is None:
        return
    allowed, retry_after = cast(TokenBucketRateLimiter, limiter).check(client_key)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )


def get_rag_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    retriever: Annotated[RetrieverProtocol, Depends(get_retriever)],
    http_client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
    session_store: Annotated[SessionStoreProtocol, Depends(get_session_store)],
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
        session_store=session_store,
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


@app.post("/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register_user(
    payload: RegisterRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    user_store: Annotated[UserAuthStoreProtocol, Depends(get_user_store)],
) -> TokenResponse:
    if payload.role not in ("student", "guest"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Self-registration is restricted to student or guest roles.",
        )
    try:
        user = await user_store.register_user(
            email=payload.email,
            password=payload.password,
            role=payload.role,
            daily_token_limit=settings.daily_user_token_limit,
        )
    except DuplicateEmailError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    token = create_access_token(
        user,
        secret=resolve_jwt_secret(settings),
        expires_minutes=settings.jwt_expire_minutes,
    )
    return TokenResponse(
        access_token=token,
        user=UserProfileResponse(
            user_id=user.user_id,
            email=user.email,
            role=user.role,
            daily_token_limit=user.daily_token_limit,
            tokens_used_today=0,
        ),
    )


@app.post("/auth/login", response_model=TokenResponse)
async def login_user(
    payload: LoginRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    user_store: Annotated[UserAuthStoreProtocol, Depends(get_user_store)],
    session_store: Annotated[SessionStoreProtocol, Depends(get_session_store)],
) -> TokenResponse:
    user = await user_store.authenticate_user(email=payload.email, password=payload.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    used_today = await session_store.get_tokens_used_today(user.user_id)
    token = create_access_token(
        user,
        secret=resolve_jwt_secret(settings),
        expires_minutes=settings.jwt_expire_minutes,
    )
    return TokenResponse(
        access_token=token,
        user=UserProfileResponse(
            user_id=user.user_id,
            email=user.email,
            role=user.role,
            daily_token_limit=user.daily_token_limit,
            tokens_used_today=used_today,
        ),
    )


@app.get("/auth/me", response_model=UserProfileResponse)
async def read_current_user(
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    session_store: Annotated[SessionStoreProtocol, Depends(get_session_store)],
) -> UserProfileResponse:
    used_today = await session_store.get_tokens_used_today(user.user_id)
    return UserProfileResponse(
        user_id=user.user_id,
        email=user.email,
        role=user.role,
        daily_token_limit=user.daily_token_limit,
        tokens_used_today=used_today,
    )


@app.get("/sessions", response_model=list[SessionSummary])
async def list_chat_sessions(
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    session_store: Annotated[SessionStoreProtocol, Depends(get_session_store)],
) -> list[SessionSummary]:
    sessions = await session_store.list_sessions(user.user_id)
    return [
        SessionSummary(
            session_id=sess.session_id,
            title=sess.title,
            module_filter=sess.module_filter,
            created_at=sess.created_at,
            updated_at=sess.updated_at,
        )
        for sess in sessions
    ]


@app.post("/sessions", response_model=SessionSummary, status_code=status.HTTP_201_CREATED)
async def create_chat_session(
    payload: SessionCreateRequest,
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    session_store: Annotated[SessionStoreProtocol, Depends(get_session_store)],
) -> SessionSummary:
    sess = await session_store.create_session(
        user.user_id,
        title=payload.title,
        module_filter=payload.module_filter,
    )
    return SessionSummary(
        session_id=sess.session_id,
        title=sess.title,
        module_filter=sess.module_filter,
        created_at=sess.created_at,
        updated_at=sess.updated_at,
    )


@app.get("/sessions/{session_id}", response_model=SessionDetailResponse)
async def get_chat_session_detail(
    session_id: str,
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    session_store: Annotated[SessionStoreProtocol, Depends(get_session_store)],
) -> SessionDetailResponse:
    found = await session_store.get_session_with_messages(session_id, user.user_id)
    if found is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    sess, msgs = found
    items: list[ChatMessageItem] = []
    for msg in msgs:
        parsed_citations: dict[str, object] | None = None
        if msg.citations_json:
            try:
                loaded = json.loads(msg.citations_json)
                if isinstance(loaded, dict):
                    parsed_citations = loaded
            except json.JSONDecodeError:
                parsed_citations = None
        items.append(
            ChatMessageItem(
                message_id=msg.message_id,
                role=msg.role,
                content=msg.content,
                trace_id=msg.trace_id,
                citations=parsed_citations,
                created_at=msg.created_at,
            )
        )
    return SessionDetailResponse(
        session=SessionSummary(
            session_id=sess.session_id,
            title=sess.title,
            module_filter=sess.module_filter,
            created_at=sess.created_at,
            updated_at=sess.updated_at,
        ),
        messages=items,
    )


@app.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat_session(
    session_id: str,
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    session_store: Annotated[SessionStoreProtocol, Depends(get_session_store)],
) -> Response:
    deleted = await session_store.delete_session(session_id, user.user_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_textbooks(
    payload: RetrieveRequest,
    retriever: Annotated[RetrieverProtocol, Depends(get_retriever)],
    user: Annotated[AuthenticatedUser | None, Depends(get_current_user)],
) -> RetrieveResponse:
    if not isinstance(retriever, TelemetryRetrieverProtocol):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Configured retriever does not support telemetry retrieval responses.",
        )
    allowed_roles = resolve_allowed_roles(user.role) if user is not None else None
    return await execute_telemetry_retrieve(
        retriever,
        query=payload.question,
        module=payload.module,
        block_type=payload.block_type,
        top_k=payload.top_k,
        allowed_roles=allowed_roles,
    )


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(enforce_rate_limit)])
async def query_textbooks(
    payload: QueryRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
    request_id: Annotated[str, Depends(get_request_id)],
    user: Annotated[AuthenticatedUser | None, Depends(get_current_user)],
) -> QueryResponse:
    return await service.answer(
        question=payload.question,
        module=payload.module,
        top_k=payload.top_k,
        block_type=payload.block_type,
        request_id=request_id,
        user=user,
        session_id=payload.session_id,
    )


@app.post("/query/stream", dependencies=[Depends(enforce_rate_limit)])
async def query_textbooks_stream(
    payload: QueryRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
    request_id: Annotated[str, Depends(get_request_id)],
    user: Annotated[AuthenticatedUser | None, Depends(get_current_user)],
) -> StreamingResponse:
    # Validate budget & session ownership before emitting SSE HTTP 200 headers
    await service._enforce_token_budget(user)
    await service._prepare_session_context(user=user, session_id=payload.session_id)
    return StreamingResponse(
        service.stream_answer(
            question=payload.question,
            module=payload.module,
            top_k=payload.top_k,
            block_type=payload.block_type,
            request_id=request_id,
            user=user,
            session_id=payload.session_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def submit_feedback(
    payload: FeedbackRequest,
    store: Annotated[FeedbackStoreProtocol, Depends(get_feedback_store)],
    user: Annotated[AuthenticatedUser | None, Depends(get_current_user)],
) -> FeedbackResponse:
    return await store.save_feedback(
        payload,
        user_id=user.user_id if user is not None else None,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        loop="src.pg_store:create_selector_event_loop" if sys.platform == "win32" else "auto",
    )
