from __future__ import annotations

import asyncio
import math
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import httpx
from google import genai
from google.genai import errors, types

if TYPE_CHECKING:
    from PIL import Image

from api.config import Settings, resolve_gemini_api_key
from src.chunk import count_tokens

DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"

TRANSIENT_EMBEDDING_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
DEFAULT_CANARY_PROBES: tuple[str, ...] = (
    "Newton's second law states that force equals mass times acceleration.",
    "Deductive reasoning derives valid conclusions from general premises.",
)


def canonical_embedding_model(model: str) -> str:
    """Normalize Gemini embedding model names to a canonical `models/...` identifier."""
    cleaned = model.strip()
    if not cleaned:
        raise ValueError("Embedding model name must not be empty.")
    if cleaned.startswith("models/"):
        return cleaned
    return f"models/{cleaned}"


def normalize_l2(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized float copy of `vector`, rejecting empty or zero-norm vectors."""
    if not vector:
        raise ValueError("Cannot L2-normalize an empty vector.")
    floats = [float(value) for value in vector]
    norm_sq = sum(value * value for value in floats)
    if not math.isfinite(norm_sq) or norm_sq <= 0.0:
        raise ValueError("Cannot L2-normalize a zero-norm or non-finite vector.")
    norm = math.sqrt(norm_sq)
    return [value / norm for value in floats]


@runtime_checkable
class EmbeddingClient(Protocol):
    """Protocol for sync document/query and async query embedding clients."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimensionality(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    async def aembed_query(self, text: str) -> list[float]: ...


def _plan_embedding_batches(
    texts: Sequence[str],
    *,
    batch_size: int,
    max_batch_tokens: int,
) -> list[list[str]]:
    """Split texts into batches respecting both item count and total token limits."""
    batches: list[list[str]] = []
    current_batch: list[str] = []
    current_tokens = 0

    for text in texts:
        text_tokens = count_tokens(text)
        exceeds_count = len(current_batch) >= batch_size
        exceeds_tokens = bool(current_batch) and (current_tokens + text_tokens > max_batch_tokens)
        if exceeds_count or exceeds_tokens:
            batches.append(current_batch)
            current_batch = [text]
            current_tokens = text_tokens
        else:
            current_batch.append(text)
            current_tokens += text_tokens

    if current_batch:
        batches.append(current_batch)
    return batches


def _is_retryable_embedding_error(exc: Exception) -> bool:
    """Retry only transient HTTP status codes and transport failures, never 4xx client errors."""
    if isinstance(exc, errors.APIError):
        return exc.code in TRANSIENT_EMBEDDING_STATUS_CODES
    return isinstance(exc, (httpx.TransportError, TimeoutError, ConnectionError))


def _compute_backoff_delay(
    attempt: int,
    *,
    initial_backoff_seconds: float,
    max_backoff_seconds: float,
    rng_fn: Callable[[float, float], float],
) -> float:
    base_delay = float(min(max_backoff_seconds, initial_backoff_seconds * (2**attempt)))
    jitter = max(0.0, float(rng_fn(0.0, base_delay * 0.25)))
    return float(base_delay + jitter)


def _extract_normalized_vectors(
    response: types.EmbedContentResponse,
    *,
    expected_count: int,
    expected_dim: int,
) -> list[list[float]]:
    raw_embeddings = response.embeddings or []
    if len(raw_embeddings) != expected_count:
        raise ValueError(
            f"Expected {expected_count} embeddings from Gemini API, got {len(raw_embeddings)}."
        )
    normalized: list[list[float]] = []
    for item in raw_embeddings:
        values = item.values
        if values is None:
            raise ValueError("Gemini embedding response entry contained no vector values.")
        if len(values) != expected_dim:
            raise ValueError(
                f"Expected embedding dimensionality {expected_dim}, got {len(values)}."
            )
        normalized.append(normalize_l2(values))
    return normalized


class GeminiEmbeddingClient:
    """Direct `google-genai` embedding client with dual batching, L2 norm, and bounded retries."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        api_key: str | None = None,
        model: str | None = None,
        dimensionality: int | None = None,
        batch_size: int | None = None,
        max_batch_tokens: int | None = None,
        max_retries: int = 4,
        initial_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
        client: genai.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        async_sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        raw_model = (
            model
            if model is not None
            else (
                settings.gemini_embedding_model
                if settings is not None
                else DEFAULT_EMBEDDING_MODEL
            )
        )
        self._model_name = canonical_embedding_model(raw_model)
        self._dimensionality = (
            dimensionality
            if dimensionality is not None
            else (settings.embedding_dimensionality if settings is not None else 1536)
        )
        if not 128 <= self._dimensionality <= 2000:
            raise ValueError(
                f"embedding_dimensionality must be between 128 and 2000, got {self._dimensionality}."
            )

        self._batch_size = (
            batch_size
            if batch_size is not None
            else (settings.embedding_batch_size if settings is not None else 64)
        )
        if self._batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self._batch_size}.")

        self._max_batch_tokens = (
            max_batch_tokens
            if max_batch_tokens is not None
            else (settings.embedding_max_batch_tokens if settings is not None else 20000)
        )
        if self._max_batch_tokens < 1:
            raise ValueError(f"max_batch_tokens must be >= 1, got {self._max_batch_tokens}.")

        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}.")
        self._max_retries = max_retries
        self._initial_backoff_seconds = initial_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._sleep_fn = sleep_fn
        self._async_sleep_fn = async_sleep_fn
        self._rng_fn = rng_fn

        if client is not None:
            self._client = client
        else:
            resolved_key = resolve_gemini_api_key(api_key=api_key, settings=settings)
            self._client = genai.Client(api_key=resolved_key)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensionality(self) -> int:
        return self._dimensionality

    def _build_config(self, task_type: str) -> types.EmbedContentConfig:
        return types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._dimensionality,
        )

    def _call_with_retry_sync(
        self,
        contents: types.ContentListUnion,
        *,
        task_type: str,
    ) -> types.EmbedContentResponse:
        config = self._build_config(task_type)
        for attempt in range(self._max_retries + 1):
            try:
                return self._client.models.embed_content(
                    model=self._model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                if not _is_retryable_embedding_error(exc) or attempt >= self._max_retries:
                    raise
                delay = _compute_backoff_delay(
                    attempt,
                    initial_backoff_seconds=self._initial_backoff_seconds,
                    max_backoff_seconds=self._max_backoff_seconds,
                    rng_fn=self._rng_fn,
                )
                self._sleep_fn(delay)
        raise RuntimeError("Unreachable retry loop termination.")

    async def _call_with_retry_async(
        self,
        contents: str,
        *,
        task_type: str,
    ) -> types.EmbedContentResponse:
        config = self._build_config(task_type)
        for attempt in range(self._max_retries + 1):
            try:
                return await self._client.aio.models.embed_content(
                    model=self._model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                if not _is_retryable_embedding_error(exc) or attempt >= self._max_retries:
                    raise
                delay = _compute_backoff_delay(
                    attempt,
                    initial_backoff_seconds=self._initial_backoff_seconds,
                    max_backoff_seconds=self._max_backoff_seconds,
                    rng_fn=self._rng_fn,
                )
                await self._async_sleep_fn(delay)
        raise RuntimeError("Unreachable retry loop termination.")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks in count- and token-bounded batches with L2 normalization."""
        if not texts:
            return []
        batches = _plan_embedding_batches(
            texts,
            batch_size=self._batch_size,
            max_batch_tokens=self._max_batch_tokens,
        )
        all_vectors: list[list[float]] = []
        for batch in batches:
            contents: list[str | Image.Image | types.File | types.Part] = [
                text for text in batch
            ]
            response = self._call_with_retry_sync(contents, task_type="RETRIEVAL_DOCUMENT")
            all_vectors.extend(
                _extract_normalized_vectors(
                    response,
                    expected_count=len(batch),
                    expected_dim=self._dimensionality,
                )
            )
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query synchronously using RETRIEVAL_QUERY + L2 normalization."""
        response = self._call_with_retry_sync(text, task_type="RETRIEVAL_QUERY")
        return _extract_normalized_vectors(
            response,
            expected_count=1,
            expected_dim=self._dimensionality,
        )[0]

    async def aembed_query(self, text: str) -> list[float]:
        """Embed a search query asynchronously using RETRIEVAL_QUERY + L2 normalization."""
        response = await self._call_with_retry_async(text, task_type="RETRIEVAL_QUERY")
        return _extract_normalized_vectors(
            response,
            expected_count=1,
            expected_dim=self._dimensionality,
        )[0]


def verify_embedding_canary(
    client: EmbeddingClient,
    probe_texts: Sequence[str] = DEFAULT_CANARY_PROBES,
) -> list[list[float]]:
    """Run a tiny canary embed check asserting exact dimensionality and unit L2 norms."""
    vectors = client.embed_documents(probe_texts)
    if len(vectors) != len(probe_texts):
        raise ValueError(
            f"Canary returned {len(vectors)} vectors for {len(probe_texts)} probes."
        )
    for idx, vec in enumerate(vectors):
        if len(vec) != client.dimensionality:
            raise ValueError(
                f"Canary vector {idx} dimensionality {len(vec)} != {client.dimensionality}."
            )
        norm = math.sqrt(sum(val * val for val in vec))
        if abs(norm - 1.0) > 1e-5:
            raise ValueError(f"Canary vector {idx} is not unit L2-normalized (norm={norm}).")
    return vectors
