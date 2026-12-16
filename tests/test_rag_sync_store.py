import os
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import pytest
from pgvector import Vector

from api.config import Settings
from api.schemas import RetrievalTelemetry, RetrievedBlock, RetrieveResponse
from src.embeddings import normalize_l2
from src.hybrid_sql import build_search_sql_and_params
from src.rag import PostgresSyncVectorStore, expand_with_neighbors, format_docs
from src.retrieve import format_cli_report


@dataclass
class _FakeSyncCursor:
    rows: list[Any] = field(default_factory=list)

    def fetchall(self) -> list[Any]:
        return list(self.rows)

    def fetchone(self) -> Any:
        return self.rows[0] if self.rows else None


@dataclass
class _FakeSyncConnection:
    store: "_FakeSyncDB"

    def __enter__(self) -> "_FakeSyncConnection":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    @contextmanager
    def transaction(self) -> Any:
        self.store.transactions += 1
        yield

    def execute(self, query: Any, params: Sequence[Any] | None = None) -> _FakeSyncCursor:
        sql = " ".join(str(query).split())
        self.store.queries.append((sql, params))
        if "SELECT 1 FROM pg_settings WHERE name = 'hnsw.iterative_scan'" in sql:
            return _FakeSyncCursor(rows=[(1,)] if self.store.supports_iterative_scan else [])
        if "SET LOCAL hnsw.iterative_scan" in sql:
            return _FakeSyncCursor(rows=[])
        if "SELECT COUNT(*) FROM chunks" in sql:
            return _FakeSyncCursor(rows=[(len(self.store.rows_by_id),)])
        if "WHERE chunk_id = ANY(%s)" in sql:
            assert params is not None
            requested = set(params[0])
            rows = [r for cid, r in self.store.rows_by_id.items() if cid in requested]
            return _FakeSyncCursor(rows=rows)
        if "FROM fused f JOIN chunks c" in sql:
            assert params is not None
            target_doc: str | None = None
            if "doc_id = %s" in sql:
                target_doc = str(params[1])
            is_lexical_only = "NULL::text AS chunk_id" in sql
            limit = int(params[-1])
            matched: list[tuple[Any, ...]] = []
            for rank, row in enumerate(self.store.rows_by_id.values(), start=1):
                if target_doc is not None and str(row[1]) != target_doc:
                    continue
                matched.append(
                    (
                        *row[:13],
                        None if is_lexical_only else 0.88,
                        None if is_lexical_only else rank,
                        0.40,
                        rank,
                        None,
                        len(self.store.rows_by_id),
                        (0.032 if not is_lexical_only else 0.016) / rank,
                    )
                )
            return _FakeSyncCursor(rows=matched[:limit])
        return _FakeSyncCursor(rows=[])


@dataclass
class _FakeSyncDB:
    rows_by_id: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    supports_iterative_scan: bool = True
    transactions: int = 0
    queries: list[tuple[str, Any]] = field(default_factory=list)

    def connect(self, dsn: str) -> _FakeSyncConnection:
        _ = dsn
        return _FakeSyncConnection(self)


@dataclass
class _FakeSyncEmbedder:
    model_name: str = "models/gemini-embedding-001"
    dimensionality: int = 128
    fail: bool = False

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        _ = text
        if self.fail:
            raise RuntimeError("Embedding error")
        return normalize_l2([1.0] + [0.0] * (self.dimensionality - 1))

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


def _row(
    chunk_id: str,
    doc_id: str,
    chunk_index: int,
    *,
    prev_chunk_id: str | None = None,
    next_chunk_id: str | None = None,
    content: str = "Sample body",
) -> tuple[Any, ...]:
    return (
        chunk_id,
        doc_id,
        chunk_index,
        prev_chunk_id,
        next_chunk_id,
        f"[Module: {doc_id} | Section: Unit 1 | Pages: 3]\n{content}",
        content,
        ["Unit 1"],
        "prose",
        3,
        3,
        "3",
        "3",
    )


def test_rrf_sql_avoids_lexical_double_counting() -> None:
    sql, _ = build_search_sql_and_params(
        normalized_query="newton second law",
        relaxed_tsquery="newton | second | law",
        query_vector=Vector([1.0, 0.0]),
        effective_module="physics",
        block_type=None,
        candidate_k=20,
        rrf_k=60,
        rrf_dense_weight=1.0,
        rrf_lexical_weight=1.0,
        rrf_relaxed_lexical_weight=0.65,
        min_strict_lexical_hits=3,
    )
    compact = " ".join(sql.split())
    assert "COALESCE(%s / (%s + ls.lexical_rank), %s / (%s + lr.relaxed_rank), 0.0)" in compact
    assert "+ COALESCE(%s / (%s + lr.relaxed_rank), 0.0)" not in compact

    # Evaluate the exact COALESCE expression in SQLite to verify zero double-counting
    conn = sqlite3.connect(":memory:")
    # Both strict_rank=1 AND relaxed_rank=1 -> uses strict term (1.0 / 61), NOT 1.0/61 + 0.65/61
    both_score = conn.execute(
        "SELECT COALESCE(?, 0.0) + COALESCE(? / (? + ?), ? / (? + ?), 0.0)",
        (1.0 / 61, 1.0, 60.0, 1, 0.65, 60.0, 1),
    ).fetchone()[0]
    assert both_score == pytest.approx((1.0 / 61) + (1.0 / 61), abs=1e-9)

    # Strict rank is NULL, relaxed_rank=2 -> falls back cleanly to relaxed term (0.65 / 62)
    relaxed_only = conn.execute(
        "SELECT COALESCE(?, 0.0) + COALESCE(? / (? + ?), ? / (? + ?), 0.0)",
        (None, 1.0, 60.0, None, 0.65, 60.0, 2),
    ).fetchone()[0]
    assert relaxed_only == pytest.approx(0.65 / 62, abs=1e-9)
    conn.close()


def test_postgres_sync_store_retriever_get_count_and_fallback() -> None:
    db = _FakeSyncDB(
        rows_by_id={
            "c1": _row("c1", "emerging_technologies", 1, prev_chunk_id="c0", content="AI sensors."),
            "c0": _row("c0", "emerging_technologies", 0, next_chunk_id="c1", content="Intro AI."),
        }
    )
    from pydantic import SecretStr

    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("k"),
        database_url=SecretStr("postgresql://user:pass@pooler/db"),
        embedding_dimensionality=128,
    )
    store = PostgresSyncVectorStore(
        settings=settings,
        embedder=_FakeSyncEmbedder(),
        connect_fn=db.connect,
    )

    assert store.count() == 2

    ret = store.as_retriever(search_kwargs={"k": 1, "filter": {"module": "Emerging Tech"}})
    docs = ret.invoke("AI sensors")
    assert [d.id for d in docs] == ["c1"]

    expanded = expand_with_neighbors(docs, store)
    assert [d.id for d in expanded] == ["c0", "c1"]
    rendered = format_docs(expanded)
    assert "[emerging_technologies | Unit 1 | Page 3]" in rendered

    sql_strings = [sql for sql, _ in db.queries]
    assert db.transactions == 1
    assert any("SET LOCAL hnsw.iterative_scan = 'relaxed_order'" in sql for sql in sql_strings)
    search_sql = next(sql for sql in sql_strings if "FROM fused f JOIN chunks c" in sql)
    assert "doc_id = %s" in search_sql
    assert "LOWER(doc_id)" not in search_sql

    # Lexical-only fallback when sync embedder fails
    fallback_store = PostgresSyncVectorStore(
        settings=settings,
        embedder=_FakeSyncEmbedder(fail=True),
        connect_fn=db.connect,
    )
    fallback_docs = fallback_store.similarity_search("sensors", k=1, module="emerging_technologies")
    assert [d.id for d in fallback_docs] == ["c1"]
    assert fallback_docs[0].metadata["dense_score"] is None


def test_src_rag_import_is_lazy_without_keys_or_db_url() -> None:
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"GEMINI_API_KEY", "GOOGLE_API_KEY", "DATABASE_URL", "DIRECT_DATABASE_URL"}
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import src.rag; assert hasattr(src.rag, 'vectorstore') and hasattr(src.rag, 'get_rag_chain'); src.rag.get_rag_chain('physics')",
        ],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_format_cli_report() -> None:
    resp = RetrieveResponse(
        blocks=[
            RetrievedBlock(
                chunk_id="p1",
                merged_chunk_ids=["p1"],
                doc_id="history",
                section_path="Unit 4 > Solomonic Dynasty",
                block_type="prose",
                content="Yekuno-Amlak sent an embassy to Cairo.",
                page_start=55,
                page_end=55,
                token_count=9,
                dense_score=0.81,
                lexical_score=0.42,
                rrf_score=0.031,
            )
        ],
        telemetry=RetrievalTelemetry(
            normalized_query="Yekuno-Amlak embassy",
            effective_module="history",
            candidate_count=5,
            dense_hits=4,
            strict_lexical_hits=3,
            expanded_blocks_count=1,
            total_context_tokens=9,
        ),
    )
    report = format_cli_report(resp, raw=False)
    assert "Stage 4 Hybrid Retrieval Telemetry" in report
    assert "history | Unit 4 > Solomonic Dynasty | Page 55" in report
    assert "Yekuno-Amlak sent an embassy to Cairo." in report
