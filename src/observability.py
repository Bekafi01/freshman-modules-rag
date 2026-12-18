import base64
import json
import logging
import math
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import SecretStr

from api.schemas import FeedbackRequest, FeedbackResponse, GenerationTelemetry, RetrievalTelemetry
from src.guardrails import mask_pii


class _FeedbackCursorProtocol(Protocol):
    async def fetchone(self) -> Any: ...


class _FeedbackConnProtocol(Protocol):
    async def execute(
        self,
        query: Any,
        params: Sequence[Any] | None = None,
    ) -> _FeedbackCursorProtocol: ...


class _FeedbackPoolProtocol(Protocol):
    def connection(self) -> AbstractAsyncContextManager[_FeedbackConnProtocol]: ...


def log_query_telemetry(
    logger: logging.Logger,
    *,
    request_id: str,
    retrieval: RetrievalTelemetry | None,
    generation: GenerationTelemetry,
    latency_ms: float,
) -> None:
    """Emit a single-line JSON log containing zero secrets or unredacted PII."""
    payload: dict[str, Any] = {
        "event": "query_completed",
        "request_id": request_id,
        "trace_id": generation.trace_id,
        "prompt_version": generation.prompt_version,
        "provider_used": generation.provider_used,
        "model_used": generation.model_used,
        "cache_hit": generation.cache_hit,
        "ttft_ms": generation.ttft_ms,
        "generation_ms": generation.generation_ms,
        "latency_ms": latency_ms,
        "input_tokens": generation.input_tokens,
        "output_tokens": generation.output_tokens,
        "estimated_cost_usd": generation.estimated_cost_usd,
        "citation_verified": generation.citation_verified,
        "stripped_citations_count": generation.stripped_citations_count,
        "guardrail_flags": generation.guardrail_flags,
        "degraded_mode": generation.degraded_mode,
        "retrieval_mode": retrieval.retrieval_mode if retrieval else None,
        "effective_module": retrieval.effective_module if retrieval else None,
        "db_ms": retrieval.db_ms if retrieval else 0.0,
        "embed_ms": retrieval.embed_ms if retrieval else 0.0,
        "rerank_ms": retrieval.rerank_ms if retrieval else 0.0,
        "expand_ms": retrieval.expand_ms if retrieval else 0.0,
    }
    logger.info(json.dumps(payload, sort_keys=True, ensure_ascii=False))


@dataclass
class _Bucket:
    tokens: float
    last_refill: float


class TokenBucketRateLimiter:
    """Lightweight per-IP in-memory token bucket returning `(allowed, retry_after_s)`."""

    def __init__(
        self,
        *,
        rate_limit_rpm: int = 60,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._capacity = float(max(1, rate_limit_rpm))
        self._refill_per_sec = self._capacity / 60.0
        self._clock_fn = clock_fn
        self._buckets: dict[str, _Bucket] = {}

    def check(self, client_key: str) -> tuple[bool, int]:
        now = self._clock_fn()
        bucket = self._buckets.get(client_key)
        if bucket is None:
            self._buckets[client_key] = _Bucket(tokens=self._capacity - 1.0, last_refill=now)
            return True, 0

        elapsed = max(0.0, now - bucket.last_refill)
        bucket.tokens = min(self._capacity, bucket.tokens + elapsed * self._refill_per_sec)
        bucket.last_refill = now

        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return True, 0

        missing = 1.0 - bucket.tokens
        retry_after = max(1, math.ceil(missing / self._refill_per_sec))
        return False, retry_after


class LangfuseObserver:
    """Non-blocking HTTP trace/span reporter posting batches to Langfuse when configured."""

    def __init__(
        self,
        *,
        public_key: SecretStr | None,
        secret_key: SecretStr | None,
        host: str = "https://cloud.langfuse.com",
        http_client: httpx.AsyncClient,
        timeout_seconds: float = 2.0,
    ) -> None:
        pub = public_key.get_secret_value().strip() if public_key is not None else ""
        sec = secret_key.get_secret_value().strip() if secret_key is not None else ""
        self._public_key = pub
        self._secret_key = sec
        self._host = host.rstrip("/")
        self._http_client = http_client
        self._timeout_seconds = timeout_seconds

    @property
    def enabled(self) -> bool:
        return bool(self._public_key and self._secret_key)

    def build_ingestion_batch(
        self,
        *,
        trace_id: str,
        query: str,
        answer: str,
        retrieval: RetrievalTelemetry | None,
        generation: GenerationTelemetry,
        latency_ms: float,
    ) -> dict[str, Any]:
        safe_query, _ = mask_pii(query)
        safe_answer, _ = mask_pii(answer)
        batch: list[dict[str, Any]] = [
            {
                "id": uuid.uuid4().hex,
                "type": "trace-create",
                "body": {
                    "id": trace_id,
                    "name": "freshman-rag-query",
                    "input": safe_query,
                    "output": safe_answer,
                    "metadata": {
                        "prompt_version": generation.prompt_version,
                        "provider_used": generation.provider_used,
                        "model_used": generation.model_used,
                        "cache_hit": generation.cache_hit,
                        "citation_verified": generation.citation_verified,
                        "guardrail_flags": generation.guardrail_flags,
                        "degraded_mode": generation.degraded_mode,
                        "latency_ms": latency_ms,
                    },
                },
            },
            {
                "id": uuid.uuid4().hex,
                "type": "span-create",
                "body": {
                    "id": f"{trace_id}-input-guardrail",
                    "traceId": trace_id,
                    "name": "input_guardrail",
                    "metadata": {"flags": generation.guardrail_flags},
                },
            },
            {
                "id": uuid.uuid4().hex,
                "type": "span-create",
                "body": {
                    "id": f"{trace_id}-stage4-retrieval",
                    "traceId": trace_id,
                    "name": "stage4_retrieval",
                    "metadata": retrieval.model_dump() if retrieval is not None else {},
                },
            },
            {
                "id": uuid.uuid4().hex,
                "type": "span-create",
                "body": {
                    "id": f"{trace_id}-cache-lookup",
                    "traceId": trace_id,
                    "name": "cache_lookup",
                    "metadata": {"cache_hit": generation.cache_hit},
                },
            },
            {
                "id": uuid.uuid4().hex,
                "type": "generation-create",
                "body": {
                    "id": f"{trace_id}-llm-generate",
                    "traceId": trace_id,
                    "name": "llm_generate",
                    "model": generation.model_used,
                    "usage": {
                        "input": generation.input_tokens,
                        "output": generation.output_tokens,
                        "total": generation.input_tokens + generation.output_tokens,
                    },
                    "metadata": {
                        "provider_used": generation.provider_used,
                        "generation_ms": generation.generation_ms,
                        "ttft_ms": generation.ttft_ms,
                        "estimated_cost_usd": generation.estimated_cost_usd,
                    },
                },
            },
            {
                "id": uuid.uuid4().hex,
                "type": "span-create",
                "body": {
                    "id": f"{trace_id}-output-guardrail",
                    "traceId": trace_id,
                    "name": "output_guardrail",
                    "metadata": {
                        "citation_verified": generation.citation_verified,
                        "stripped_citations_count": generation.stripped_citations_count,
                        "flags": generation.guardrail_flags,
                    },
                },
            },
        ]
        return {"batch": batch}

    async def emit_trace(
        self,
        *,
        trace_id: str,
        query: str,
        answer: str,
        retrieval: RetrievalTelemetry | None,
        generation: GenerationTelemetry,
        latency_ms: float,
    ) -> bool:
        if not self.enabled:
            return False
        token = base64.b64encode(f"{self._public_key}:{self._secret_key}".encode()).decode("ascii")
        headers = {
            "Authorization": f"Basic {token}",
            "Content-Type": "application/json",
        }
        payload = self.build_ingestion_batch(
            trace_id=trace_id,
            query=query,
            answer=answer,
            retrieval=retrieval,
            generation=generation,
            latency_ms=latency_ms,
        )
        try:
            resp = await self._http_client.post(
                f"{self._host}/api/public/ingestion",
                json=payload,
                headers=headers,
                timeout=self._timeout_seconds,
            )
            resp.raise_for_status()
            return True
        except Exception as exc:
            logging.getLogger(__name__).debug("Langfuse trace emission skipped: %s", exc)
            return False


@runtime_checkable
class FeedbackStoreProtocol(Protocol):
    async def save_feedback(
        self,
        payload: FeedbackRequest,
        *,
        user_id: str | None = None,
    ) -> FeedbackResponse: ...


class AsyncPostgresFeedbackStore:
    """Async feedback store persisting user ratings to Postgres `query_feedback`."""

    def __init__(self, pool: _FeedbackPoolProtocol) -> None:
        self._pool = pool

    async def save_feedback(
        self,
        payload: FeedbackRequest,
        *,
        user_id: str | None = None,
    ) -> FeedbackResponse:
        feedback_id = uuid.uuid4().hex[:24]
        safe_comment = mask_pii(payload.comment)[0] if payload.comment else None
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO query_feedback (
                    feedback_id, trace_id, rating, category, comment, user_id, session_id
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    feedback_id,
                    payload.trace_id,
                    payload.rating,
                    payload.category,
                    safe_comment,
                    user_id,
                    payload.session_id,
                ),
            )
        return FeedbackResponse(
            feedback_id=feedback_id,
            trace_id=payload.trace_id,
            rating=payload.rating,
        )


class InMemoryFeedbackStore:
    """Offline in-memory fallback feedback store used when DB pool is omitted in tests."""

    def __init__(self) -> None:
        self.items: list[FeedbackResponse] = []
        self.metadata: list[tuple[str, str | None, str | None]] = []

    async def save_feedback(
        self,
        payload: FeedbackRequest,
        *,
        user_id: str | None = None,
    ) -> FeedbackResponse:
        record = FeedbackResponse(
            feedback_id=uuid.uuid4().hex[:24],
            trace_id=payload.trace_id,
            rating=payload.rating,
        )
        self.items.append(record)
        self.metadata.append((record.feedback_id, user_id, payload.session_id))
        return record
