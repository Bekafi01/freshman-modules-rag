from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest
from google.genai import errors, types
from pydantic import SecretStr

from api.config import Settings
from src.embeddings import (
    GeminiEmbeddingClient,
    canonical_embedding_model,
    normalize_l2,
    verify_embedding_canary,
)


def _dummy_response(vectors: list[list[float]]) -> types.EmbedContentResponse:
    return types.EmbedContentResponse(
        embeddings=[types.ContentEmbedding(values=vec) for vec in vectors]
    )


@dataclass
class _FakeSyncModels:
    outcomes: list[Any]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def embed_content(self, *, model: str, contents: Any, config: Any) -> types.EmbedContentResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[no-any-return]


@dataclass
class _FakeAsyncModels:
    outcomes: list[Any]
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def embed_content(
        self, *, model: str, contents: Any, config: Any
    ) -> types.EmbedContentResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[no-any-return]


@dataclass
class _FakeAio:
    models: _FakeAsyncModels


@dataclass
class _FakeGenaiClient:
    models: _FakeSyncModels
    aio: _FakeAio


def test_canonical_embedding_model_and_normalize_l2() -> None:
    assert canonical_embedding_model("gemini-embedding-001") == "models/gemini-embedding-001"
    assert canonical_embedding_model(" models/gemini-embedding-001 ") == "models/gemini-embedding-001"
    with pytest.raises(ValueError, match="empty"):
        canonical_embedding_model("   ")

    normed = normalize_l2([3.0, 4.0])
    assert pytest.approx(normed[0], abs=1e-7) == 0.6
    assert pytest.approx(normed[1], abs=1e-7) == 0.8

    with pytest.raises(ValueError, match="empty"):
        normalize_l2([])
    with pytest.raises(ValueError, match="zero-norm"):
        normalize_l2([0.0, 0.0, 0.0])


def test_embed_documents_dual_batching_and_normalization() -> None:
    dim = 128
    vec_a = [3.0] + [0.0] * (dim - 1)
    vec_b = [0.0, 4.0] + [0.0] * (dim - 2)
    vec_c = [1.0, 1.0] + [0.0] * (dim - 2)

    sync_models = _FakeSyncModels(
        outcomes=[
            _dummy_response([vec_a, vec_b]),
            _dummy_response([vec_c]),
        ]
    )
    fake_client = _FakeGenaiClient(
        models=sync_models,
        aio=_FakeAio(models=_FakeAsyncModels(outcomes=[])),
    )
    embedder = GeminiEmbeddingClient(
        settings=Settings(
            _env_file=None,
            gemini_api_key=SecretStr("test-key"),
            embedding_dimensionality=dim,
        ),
        batch_size=5,
        max_batch_tokens=6,
        client=fake_client,  # type: ignore[arg-type]
    )

    # First two short texts fit together (<= 6 tokens), third overflows token cap -> 2 batches
    vectors = embedder.embed_documents(["alpha", "beta", "gamma delta epsilon zeta"])
    assert len(vectors) == 3
    assert len(sync_models.calls) == 2
    assert len(sync_models.calls[0]["contents"]) == 2
    assert len(sync_models.calls[1]["contents"]) == 1
    assert sync_models.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert sync_models.calls[0]["config"].output_dimensionality == dim
    assert pytest.approx(sum(v * v for v in vectors[2]), abs=1e-6) == 1.0


def test_embed_query_sync_and_async_use_retrieval_query_and_retry_transient() -> None:
    dim = 128
    raw_vec = [2.0, 2.0] + [0.0] * (dim - 2)
    slept_sync: list[float] = []
    slept_async: list[float] = []

    sync_models = _FakeSyncModels(
        outcomes=[
            errors.APIError(429, {"error": {"message": "rate limit"}}),
            _dummy_response([raw_vec]),
        ]
    )
    async_models = _FakeAsyncModels(
        outcomes=[
            errors.APIError(503, {"error": {"message": "unavailable"}}),
            _dummy_response([raw_vec]),
        ]
    )
    fake_client = _FakeGenaiClient(models=sync_models, aio=_FakeAio(models=async_models))

    async def _fake_async_sleep(delay: float) -> None:
        slept_async.append(delay)

    embedder = GeminiEmbeddingClient(
        api_key="test-key",
        dimensionality=dim,
        max_retries=2,
        initial_backoff_seconds=1.0,
        max_backoff_seconds=10.0,
        client=fake_client,  # type: ignore[arg-type]
        sleep_fn=slept_sync.append,
        async_sleep_fn=_fake_async_sleep,
        rng_fn=lambda lo, hi: (lo + hi) / 2.0,
    )

    q_sync = embedder.embed_query("What is velocity?")
    assert len(sync_models.calls) == 2
    assert len(slept_sync) == 1
    assert slept_sync[0] > 1.0
    assert sync_models.calls[0]["config"].task_type == "RETRIEVAL_QUERY"
    assert pytest.approx(sum(v * v for v in q_sync), abs=1e-6) == 1.0

    import asyncio

    q_async = asyncio.run(embedder.aembed_query("What is logic?"))
    assert len(async_models.calls) == 2
    assert len(slept_async) == 1
    assert async_models.calls[0]["config"].task_type == "RETRIEVAL_QUERY"
    assert pytest.approx(sum(v * v for v in q_async), abs=1e-6) == 1.0


def test_embed_does_not_retry_400_and_canary_validates_dim_and_norm() -> None:
    dim = 128
    slept: list[float] = []
    sync_models = _FakeSyncModels(
        outcomes=[errors.APIError(400, {"error": {"message": "invalid arg"}})]
    )
    fake_client = _FakeGenaiClient(
        models=sync_models,
        aio=_FakeAio(models=_FakeAsyncModels(outcomes=[])),
    )
    embedder = GeminiEmbeddingClient(
        api_key="test-key",
        dimensionality=dim,
        max_retries=3,
        client=fake_client,  # type: ignore[arg-type]
        sleep_fn=slept.append,
    )

    with pytest.raises(errors.APIError):
        embedder.embed_query("bad")
    assert len(sync_models.calls) == 1
    assert slept == []

    class _BadNormEmbedder:
        model_name = "models/gemini-embedding-001"
        dimensionality = 128

        def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return [[2.0] + [0.0] * 127 for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0] + [0.0] * 127

        async def aembed_query(self, text: str) -> list[float]:
            return [1.0] + [0.0] * 127

    with pytest.raises(ValueError, match="not unit L2-normalized"):
        verify_embedding_canary(_BadNormEmbedder())


def test_embed_honors_per_minute_retry_delay_and_fails_fast_on_daily_quota() -> None:
    dim = 128
    raw_vec = [1.0, 0.0] + [0.0] * (dim - 2)
    slept: list[float] = []

    per_minute_429 = errors.APIError(
        429,
        {
            "error": {
                "code": 429,
                "message": "Rate limit hit. Please retry in 10.2s.",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": "EmbedContentRequestsPerMinute-FreeTier"}],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "10s",
                    },
                ],
            }
        },
    )
    sync_models = _FakeSyncModels(outcomes=[per_minute_429, _dummy_response([raw_vec])])
    fake_client = _FakeGenaiClient(
        models=sync_models,
        aio=_FakeAio(models=_FakeAsyncModels(outcomes=[])),
    )
    embedder = GeminiEmbeddingClient(
        api_key="test-key",
        dimensionality=dim,
        max_retries=2,
        initial_backoff_seconds=1.0,
        max_backoff_seconds=5.0,
        client=fake_client,  # type: ignore[arg-type]
        sleep_fn=slept.append,
        rng_fn=lambda lo, _hi: lo,
    )
    result = embedder.embed_query("rate limit probe")
    assert len(result) == dim
    assert len(sync_models.calls) == 2
    assert len(slept) == 1
    assert slept[0] >= 10.2

    slept_daily: list[float] = []
    per_day_429 = errors.APIError(
        429,
        {
            "error": {
                "code": 429,
                "message": "Embed content requests per day limit exceeded. Please retry in 60000s.",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": "EmbedContentRequestsPerDay-FreeTier"}],
                    }
                ],
            }
        },
    )
    daily_models = _FakeSyncModels(outcomes=[per_day_429])
    daily_client = _FakeGenaiClient(
        models=daily_models,
        aio=_FakeAio(models=_FakeAsyncModels(outcomes=[])),
    )
    daily_embedder = GeminiEmbeddingClient(
        api_key="test-key",
        dimensionality=dim,
        max_retries=3,
        client=daily_client,  # type: ignore[arg-type]
        sleep_fn=slept_daily.append,
    )
    with pytest.raises(errors.APIError):
        daily_embedder.embed_query("daily quota probe")
    assert len(daily_models.calls) == 1
    assert slept_daily == []

