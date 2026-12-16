import asyncio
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

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        self.pool.transactions_entered += 1
        yield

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
        if "SELECT 1 FROM pg_settings WHERE name = 'hnsw.iterative_scan'" in sql:
            return _FakeAsyncCursor(rows=[(1,)] if self.pool.supports_iterative_scan else [])
        if "SET LOCAL hnsw.iterative_scan" in sql:
            return _FakeAsyncCursor(rows=[])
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
        if "FROM fused f JOIN chunks c" in sql:
            assert params is not None
            target_doc: str | None = None
            target_block: str | None = None
            idx = 1
            if "doc_id = %s" in sql:
                target_doc = str(params[idx])
                idx += 1
            if "block_type = %s" in sql:
                target_block = str(params[idx])

            is_lexical_only = "NULL::text AS chunk_id" in sql
            limit = int(params[-1])
            matched: list[tuple[Any, ...]] = []
            for rank, row in enumerate(self.pool.chunk_rows_by_id.values(), start=1):
                if target_doc is not None and str(row[1]) != target_doc:
                    continue
                if target_block is not None and str(row[8]) != target_block:
                    continue
                dense_score = None if is_lexical_only else 0.85
                dense_rank = None if is_lexical_only else rank
                matched.append(
                    (
                        *row[:13],
                        dense_score,
                        dense_rank,
                        0.45,
                        rank,
                        None,
                        len(self.pool.chunk_rows_by_id),
                        (0.032 if not is_lexical_only else 0.016) / rank,
                    )
                )
            return _FakeAsyncCursor(rows=matched[:limit])
        return _FakeAsyncCursor(rows=[])


@dataclass
class _FakeAsyncPool:
    chunk_rows_by_id: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    state_distinct_rows: list[tuple[str, int]] = field(default_factory=list)
    chunk_distinct_rows: list[tuple[str, int]] = field(default_factory=list)
    supports_iterative_scan: bool = True
    transactions_entered: int = 0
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
    fail_async: bool = False

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [normalize_l2([1.0] + [0.0] * (self.dimensionality - 1)) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        _ = text
        return normalize_l2([1.0] + [0.0] * (self.dimensionality - 1))

    async def aembed_query(self, text: str) -> list[float]:
        if self.fail_async:
            raise RuntimeError("Embedding upstream unavailable")
        return self.embed_query(text)


def _chunk_row(
    chunk_id: str,
    doc_id: str,
    chunk_index: int,
    *,
    prev_chunk_id: str | None = None,
    next_chunk_id: str | None = None,
    content: str = "Body text",
    block_type: str = "prose",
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
        block_type,
        5,
        5,
        "5",
        "5",
    )


def test_normalize_module_filter_and_hybrid_postgres_retriever() -> None:
    assert normalize_module_filter(None) is None
    assert normalize_module_filter("   ") is None
    assert normalize_module_filter("Emerging Tech") == "emerging_technologies"

    pool = _FakeAsyncPool(
        state_distinct_rows=[("models/gemini-embedding-001", 128)],
        chunk_rows_by_id={
            "c1": _chunk_row("c1", "emerging_technologies", 1, prev_chunk_id="c0", content="Primary AI hit"),
            "c0": _chunk_row("c0", "emerging_technologies", 0, next_chunk_id="c1", content="Intro context"),
        },
        supports_iterative_scan=True,
    )
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("test-key"),
        embedding_dimensionality=128,
    )
    retriever = PostgresRetriever(pool=pool, embedder=_FakeQueryEmbedder(), settings=settings)

    asyncio.run(retriever.verify_startup())
    assert asyncio.run(retriever.count()) == 2

    res = asyncio.run(
        retriever.retrieve_with_telemetry(
            "What is AI?",
            module="Emerging Tech",
            block_type="prose",
            top_k=1,
        )
    )
    # Expand pulls c0 (-1 neighbor of c1) and merges contiguous [c0, c1] into 1 cohesive block
    assert len(res.blocks) == 1
    block = res.blocks[0]
    assert block.merged_chunk_ids == ["c0", "c1"]
    assert block.content == "Intro context\n\nPrimary AI hit"
    assert block.doc_id == "emerging_technologies"
    assert block.is_expanded is True

    assert res.telemetry.effective_module == "emerging_technologies"
    assert res.telemetry.block_type == "prose"
    assert res.telemetry.retrieval_mode == "hybrid"
    assert res.telemetry.degraded is False
    assert pool.transactions_entered == 1

    sql_strings = [sql for sql, _ in pool.queries]
    assert any("SET LOCAL hnsw.iterative_scan = 'relaxed_order'" in sql for sql in sql_strings)
    search_sql, search_params = next(
        (sql, params) for sql, params in pool.queries if "FROM fused f JOIN chunks c" in sql
    )
    assert "doc_id = %s" in search_sql
    assert "block_type = %s" in search_sql
    assert "LOWER(doc_id)" not in search_sql
    assert isinstance(search_params[0], Vector)
    assert search_params[1] == "emerging_technologies"
    assert search_params[2] == "prose"


def test_retriever_auto_module_detection_and_embedding_outage_fallback() -> None:
    pool = _FakeAsyncPool(
        state_distinct_rows=[("models/gemini-embedding-001", 128)],
        chunk_rows_by_id={
            "l1": _chunk_row("l1", "logic", 0, content="Deductive validity definition."),
            "h1": _chunk_row("h1", "history", 0, content="History of Aksum."),
        },
        supports_iterative_scan=False,
    )
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("test-key"),
        embedding_dimensionality=128,
    )
    failing_embedder = _FakeQueryEmbedder(fail_async=True)
    retriever = PostgresRetriever(pool=pool, embedder=failing_embedder, settings=settings)
    asyncio.run(retriever.verify_startup())

    res = asyncio.run(
        retriever.retrieve_with_telemetry("In logic module what is validity?", top_k=2)
    )
    assert res.telemetry.auto_detected_module == "logic"
    assert res.telemetry.effective_module == "logic"
    assert res.telemetry.retrieval_mode == "lexical_fallback"
    assert res.telemetry.degraded is True
    assert res.telemetry.degraded_reason == "embedding_unavailable:RuntimeError"
    assert [b.chunk_id for b in res.blocks] == ["l1"]

    # Ambiguous query must NOT trigger module filtering
    ambiguous = asyncio.run(
        retriever.retrieve_with_telemetry("What is the history of computing?", top_k=2)
    )
    assert ambiguous.telemetry.auto_detected_module is None
    assert ambiguous.telemetry.effective_module is None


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

    with pytest.raises(RuntimeError, match="mismatch"):
        asyncio.run(retriever.verify_startup())


@respx.mock
def test_fastapi_lifespan_health_retrieve_and_query_endpoints(monkeypatch: Any) -> None:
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

            retrieve_resp = client.post(
                "/retrieve",
                json={"question": "What is Newton's second law?", "module": "physics", "top_k": 3},
            )
            assert retrieve_resp.status_code == 200
            ret_payload = retrieve_resp.json()
            assert len(ret_payload["blocks"]) == 1
            assert ret_payload["blocks"][0]["chunk_id"] == "p1"
            assert ret_payload["telemetry"]["retrieval_mode"] == "hybrid"
            assert ret_payload["telemetry"]["effective_module"] == "physics"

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
            assert payload["retrieval_telemetry"]["effective_module"] == "physics"
            assert route.called
        assert fake_pool.closed is True
    finally:
        app.dependency_overrides.clear()
