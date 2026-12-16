from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from pgvector import Vector
from pydantic import SecretStr

from api import main as api_main
from api.config import Settings, get_settings
from api.main import app
from api.rag_service import PostgresRetriever, normalize_module_filter
from src.embeddings import normalize_l2


@dataclass
class _FakeAsyncCursor:
    rows: list[Any] = field(default_factory=list)

    async def fetchall(self) -> list[Any]:
        return list(self.rows)

    async def fetchone(self) -> Any:
        return self.rows[0] if self.rows else None


@dataclass
class _FakeAsyncConnection:
    pool: "_FakeAsyncPool"

    async def execute(
        self,
        query: Any,
        params: Sequence[Any] | None = None,
    ) -> _FakeAsyncCursor:
        sql = " ".join(str(query).split())
        self.pool.queries.append((sql, params))
        if "SELECT DISTINCT embedding_model, embedding_dim FROM index_state" in sql:
            return _FakeAsyncCursor(rows=self.pool.state_distinct_rows)
        if "SELECT DISTINCT embedding_model, embedding_dim FROM chunks" in sql:
            return _FakeAsyncCursor(rows=self.pool.chunk_distinct_rows)
        if "SELECT COUNT(*) FROM chunks" in sql:
            return _FakeAsyncCursor(rows=[(len(self.pool.chunk_rows_by_id),)])
        if "WHERE chunk_id = ANY(%s)" in sql:
            assert params is not None
            requested = set(params[0])
            rows = [
                row
                for cid, row in self.pool.chunk_rows_by_id.items()
                if cid in requested
            ]
            return _FakeAsyncCursor(rows=rows)
        if "ORDER BY embedding <=>" in sql:
            assert params is not None
            if "WHERE LOWER(doc_id) = LOWER(%s)" in sql:
                target_doc = str(params[0]).lower()
                limit = int(params[2])
                rows = [
                    row
                    for row in self.pool.chunk_rows_by_id.values()
                    if str(row[1]).lower() == target_doc
                ][:limit]
                return _FakeAsyncCursor(rows=rows)
            limit = int(params[1])
            return _FakeAsyncCursor(rows=list(self.pool.chunk_rows_by_id.values())[:limit])
        return _FakeAsyncCursor(rows=[])


@dataclass
class _FakeAsyncPool:
    chunk_rows_by_id: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    state_distinct_rows: list[tuple[str, int]] = field(default_factory=list)
    chunk_distinct_rows: list[tuple[str, int]] = field(default_factory=list)
    queries: list[tuple[str, Any]] = field(default_factory=list)
    opened: bool = False
    closed: bool = False

    async def open(self, *, wait: bool = True) -> None:
        _ = wait
        self.opened = True

    async def close(self) -> None:
        self.closed = True

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_FakeAsyncConnection]:
        yield _FakeAsyncConnection(self)


@dataclass
class _FakeQueryEmbedder:
    model_name: str = "models/gemini-embedding-001"
    dimensionality: int = 128

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [normalize_l2([1.0] + [0.0] * (self.dimensionality - 1)) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        _ = text
        return normalize_l2([1.0] + [0.0] * (self.dimensionality - 1))

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


def _chunk_row(
    chunk_id: str,
    doc_id: str,
    chunk_index: int,
    *,
    prev_chunk_id: str | None = None,
    next_chunk_id: str | None = None,
    content: str = "Body text",
) -> tuple[Any, ...]:
    section_path = ["Unit 1", "1.1 Overview"]
    search_text = f"[Module: {doc_id} | Section: Unit 1 > 1.1 Overview | Pages: 5]\n{content}"
    return (
        chunk_id,
        doc_id,
        chunk_index,
        prev_chunk_id,
        next_chunk_id,
        search_text,
        content,
        section_path,
        "prose",
        5,
        5,
        "5",
        "5",
    )


def test_normalize_module_filter_and_postgres_retriever() -> None:
    assert normalize_module_filter(None) is None
    assert normalize_module_filter("   ") is None
    assert normalize_module_filter("Emerging Technologies") == "emerging_technologies"

    pool = _FakeAsyncPool(
        state_distinct_rows=[("models/gemini-embedding-001", 128)],
        chunk_rows_by_id={
            "c0": _chunk_row("c0", "emerging_technologies", 0, next_chunk_id="c1", content="Intro context"),
            "c1": _chunk_row("c1", "emerging_technologies", 1, prev_chunk_id="c0", content="Primary hit"),
        },
    )
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("test-key"),
        embedding_dimensionality=128,
    )
    retriever = PostgresRetriever(pool=pool, embedder=_FakeQueryEmbedder(), settings=settings)

    import asyncio

    asyncio.run(retriever.verify_startup())
    assert asyncio.run(retriever.count()) == 2

    # When primary query returns c1, neighbor expansion pulls c0 and sorts reading order [c0, c1]
    # Note: fake returns slice from insertion order, so pass c1 alone first or verify module SQL params
    pool.chunk_rows_by_id = {
        "c1": _chunk_row("c1", "emerging_technologies", 1, prev_chunk_id="c0", content="Primary hit"),
        "c0": _chunk_row("c0", "emerging_technologies", 0, next_chunk_id="c1", content="Intro context"),
    }
    docs = asyncio.run(retriever.retrieve("What is AI?", module="Emerging Technologies", top_k=1))
    assert [doc.id for doc in docs] == ["c0", "c1"]
    assert docs[0].metadata["display_content"] == "Intro context"
    assert docs[1].metadata["module"] == "emerging_technologies"

    search_sql, search_params = next(
        (sql, params) for sql, params in pool.queries if "ORDER BY embedding <=>" in sql
    )
    assert "WHERE LOWER(doc_id) = LOWER(%s)" in search_sql
    assert search_params[0] == "emerging_technologies"
    assert isinstance(search_params[1], Vector)
    assert search_params[2] == 1


def test_retriever_verify_startup_fails_on_dimension_mismatch() -> None:
    pool = _FakeAsyncPool(state_distinct_rows=[("models/gemini-embedding-001", 768)])
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("test-key"),
        embedding_dimensionality=1536,
    )
    retriever = PostgresRetriever(
        pool=pool,
        embedder=_FakeQueryEmbedder(dimensionality=1536),
        settings=settings,
    )

    import asyncio

    with pytest.raises(RuntimeError, match="mismatch"):
        asyncio.run(retriever.verify_startup())


@respx.mock
def test_fastapi_lifespan_health_and_query_endpoints(monkeypatch: Any) -> None:
    fake_pool = _FakeAsyncPool(
        state_distinct_rows=[("models/gemini-embedding-001", 128)],
        chunk_rows_by_id={
            "p1": _chunk_row("p1", "physics", 0, content="Force equals mass times acceleration.")
        },
    )
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("test-key"),
        database_url=SecretStr("postgresql://user:pass@ep-pooler/db"),
        embedding_dimensionality=128,
    )

    monkeypatch.setattr(api_main, "get_settings", lambda: settings)
    monkeypatch.setattr(api_main, "create_async_pool", lambda settings: fake_pool)
    monkeypatch.setattr(api_main, "GeminiEmbeddingClient", lambda settings: _FakeQueryEmbedder())
    app.dependency_overrides[get_settings] = lambda: settings

    route = respx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '{"answer": "F = ma.", '
                                        '"module": "physics", '
                                        '"page_numbers": [5], '
                                        '"confidence": "high"}'
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )
    )

    try:
        with TestClient(app) as client:
            assert fake_pool.opened is True

            health_resp = client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json()["vector_count"] == 1

            query_resp = client.post(
                "/query",
                json={"question": "What is Newton's second law?", "module": "physics", "top_k": 3},
            )
            assert query_resp.status_code == 200
            payload = query_resp.json()
            assert payload["answer"] == "F = ma."
            assert payload["module"] == "physics"
            assert payload["page_numbers"] == [5]
            assert payload["confidence"] == "high"
            assert route.called
        assert fake_pool.closed is True
    finally:
        app.dependency_overrides.clear()
