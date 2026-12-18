from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import pytest
from pgvector import Vector

from src.pg_store import (
    IndexedDocumentState,
    PgChunkStore,
    check_embedding_compatibility,
    load_migration_sql,
)
from src.schemas import ChunkRecord


@dataclass
class _FakeCursor:
    conn: "_FakePgConnection"
    rows: list[Any] = field(default_factory=list)

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def executemany(self, query: str, params_seq: list[tuple[Any, ...]]) -> None:
        self.conn.executed.append((query.strip(), params_seq))

    def fetchall(self) -> list[Any]:
        return list(self.rows)

    def fetchone(self) -> Any:
        return self.rows[0] if self.rows else None


@dataclass
class _FakePgConnection:
    state_rows: list[Any] = field(default_factory=list)
    chunk_distinct_rows: list[Any] = field(default_factory=list)
    count_value: int = 0
    executed: list[tuple[str, Any]] = field(default_factory=list)
    committed: bool = False
    transactions_entered: int = 0

    def __enter__(self) -> "_FakePgConnection":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def transaction(self) -> Any:
        self.transactions_entered += 1
        return nullcontext()

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.committed = True

    def execute(self, query: str, params: Any = None) -> _FakeCursor:
        sql = " ".join(query.split())
        self.executed.append((sql, params))
        if "SELECT DISTINCT embedding_model, embedding_dim FROM index_state" in sql:
            return _FakeCursor(self, rows=self.state_rows)
        if "SELECT DISTINCT embedding_model, embedding_dim FROM chunks" in sql:
            return _FakeCursor(self, rows=self.chunk_distinct_rows)
        if "FROM index_state" in sql and "SELECT doc_id," in sql:
            return _FakeCursor(self, rows=self.state_rows)
        if "SELECT doc_id FROM index_state" in sql:
            return _FakeCursor(self, rows=[(r[0],) for r in self.state_rows])
        if "SELECT DISTINCT doc_id FROM chunks" in sql:
            return _FakeCursor(self, rows=[])
        if "SELECT COUNT(*) FROM chunks" in sql:
            return _FakeCursor(self, rows=[(self.count_value,)])
        return _FakeCursor(self, rows=[])


def _make_record(doc_id: str = "physics", idx: int = 0) -> ChunkRecord:
    content = "Force equals mass times acceleration."
    search_text = f"[Module: {doc_id} | Section: Chapter 1 > 1.1 Intro | Pages: 1]\n{content}"
    return ChunkRecord(
        chunk_id="0123456789abcdef01234567",
        doc_id=doc_id,
        file_name=f"{doc_id}.pdf",
        doc_hash="a" * 64,
        parser_version="2.1.0",
        chunker_version="2.0.0",
        chunk_hash="b" * 64,
        chunk_index=idx,
        prev_chunk_id=None,
        next_chunk_id=None,
        section_path=["Chapter 1", "1.1 Intro"],
        block_type="prose",
        content=content,
        search_text=search_text,
        token_count=18,
        content_token_count=7,
        page_number=1,
        page_start=1,
        page_end=1,
        source_mode="native",
    )


def test_load_migration_sql_has_hybrid_schema_and_validates_dim() -> None:
    sql_default = load_migration_sql()
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql_default
    assert "CREATE TABLE IF NOT EXISTS index_state" in sql_default
    assert "CREATE TABLE IF NOT EXISTS chunks" in sql_default
    assert "embedding vector(1536) NOT NULL" in sql_default
    assert "GENERATED ALWAYS AS (to_tsvector('english', search_text)) STORED" in sql_default
    assert "USING gin (search_tsv)" in sql_default
    assert "USING hnsw (embedding vector_cosine_ops)" in sql_default

    sql_custom = load_migration_sql(embedding_dim=768)
    assert "embedding vector(768) NOT NULL" in sql_custom

    with pytest.raises(ValueError, match="between 128 and 2000"):
        load_migration_sql(embedding_dim=3072)


def test_pg_store_ensure_schema_replace_chunks_and_delete(monkeypatch: Any) -> None:
    fake_conn = _FakePgConnection(
        state_rows=[
            (
                "removed_doc",
                "removed_doc.pdf",
                "r" * 64,
                "2.1.0",
                "2.0.0",
                "models/gemini-embedding-001",
                128,
                2,
            )
        ],
        count_value=1,
    )
    register_calls: list[Any] = []

    monkeypatch.setattr("src.pg_store.psycopg.connect", lambda dsn, **kw: fake_conn)
    monkeypatch.setattr("src.pg_store.register_vector", lambda conn: register_calls.append(conn))

    store = PgChunkStore(dsn="postgresql://user:pass@host/db", embedding_dim=128)
    store.ensure_schema()
    assert fake_conn.committed is True
    assert register_calls == []  # DDL executes before register_vector in case extension was just created

    record = _make_record("physics", 0)
    vec = [1.0] + [0.0] * 127
    store.replace_document_chunks(
        "physics",
        [record],
        [vec],
        file_name="physics.pdf",
        doc_hash="a" * 64,
        parser_version="2.1.0",
        chunker_version="2.0.0",
        embedding_model="gemini-embedding-001",
        embedding_dim=128,
    )
    assert fake_conn.transactions_entered == 1
    assert len(register_calls) == 1
    ops = [sql for sql, _ in fake_conn.executed]
    assert any(sql.startswith("DELETE FROM chunks WHERE doc_id = %s") for sql in ops)
    insert_entry = next((params for sql, params in fake_conn.executed if sql.startswith("INSERT INTO chunks")), None)
    assert insert_entry is not None
    inserted_row = insert_entry[0]
    assert inserted_row[12] == ["Chapter 1", "1.1 Intro"]
    assert isinstance(inserted_row[23], Vector)
    assert any(sql.startswith("INSERT INTO index_state") for sql in ops)

    deleted = store.delete_removed_docs({"physics"})
    assert deleted == ["removed_doc"]
    assert store.count_chunks() == 1


def test_embedding_compatibility_checks_model_dim_and_mixed_state() -> None:
    check_embedding_compatibility([], expected_model="models/gemini-embedding-001", expected_dim=1536)
    check_embedding_compatibility(
        [("gemini-embedding-001", 1536)],
        expected_model="models/gemini-embedding-001",
        expected_dim=1536,
    )

    with pytest.raises(RuntimeError, match="mismatch"):
        check_embedding_compatibility(
            [("models/gemini-embedding-001", 768)],
            expected_model="models/gemini-embedding-001",
            expected_dim=1536,
        )

    with pytest.raises(RuntimeError, match="Mixed embedding configurations"):
        check_embedding_compatibility(
            [("models/gemini-embedding-001", 1536), ("models/text-embedding-004", 768)],
            expected_model="models/gemini-embedding-001",
            expected_dim=1536,
        )

    state = IndexedDocumentState(
        doc_id="physics",
        file_name="physics.pdf",
        doc_hash="a" * 64,
        parser_version="2.1.0",
        chunker_version="2.0.0",
        embedding_model="gemini-embedding-001",
        embedding_dim=1536,
        chunk_count=10,
    )
    assert state.matches(
        doc_hash="a" * 64,
        parser_version="2.1.0",
        chunker_version="2.0.0",
        embedding_model="models/gemini-embedding-001",
        embedding_dim=1536,
        chunk_count=10,
    )
    assert not state.matches(
        doc_hash="a" * 64,
        parser_version="2.1.0",
        chunker_version="2.0.0",
        embedding_model="models/gemini-embedding-001",
        embedding_dim=768,
        chunk_count=10,
    )


def test_resolve_database_url_and_pool_validation(monkeypatch: Any) -> None:
    from pydantic import SecretStr

    from api.config import Settings, resolve_database_url

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("DIRECT_DATABASE_URL", raising=False)

    settings_pooled_only = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("k"),
        database_url=SecretStr("postgresql://pooler/db"),
    )
    assert resolve_database_url(settings=settings_pooled_only, direct=False) == "postgresql://pooler/db"
    assert resolve_database_url(settings=settings_pooled_only, direct=True) == "postgresql://pooler/db"

    settings_both = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("k"),
        database_url=SecretStr("postgresql://pooler/db"),
        direct_database_url=SecretStr("postgresql://direct/db"),
    )
    assert resolve_database_url(settings=settings_both, direct=False) == "postgresql://pooler/db"
    assert resolve_database_url(settings=settings_both, direct=True) == "postgresql://direct/db"

    with pytest.raises(ValueError, match="DATABASE_URL is required"):
        resolve_database_url(settings=Settings(_env_file=None, gemini_api_key=SecretStr("k")))

    with pytest.raises(ValueError, match="pg_pool_max_size"):
        Settings(
            _env_file=None,
            gemini_api_key=SecretStr("k"),
            pg_pool_min_size=5,
            pg_pool_max_size=2,
        )


def test_ensure_schema_runs_all_ordered_migrations_by_default(
    monkeypatch: Any,
    tmp_path: Any,
) -> None:
    fake_conn = _FakePgConnection()
    monkeypatch.setattr("src.pg_store.psycopg.connect", lambda dsn, **kw: fake_conn)

    store = PgChunkStore(dsn="postgresql://user:pass@host/db", embedding_dim=1536)
    store.ensure_schema()

    assert fake_conn.committed is True
    executed_sqls = [sql for sql, _ in fake_conn.executed]
    assert len(executed_sqls) >= 2
    chunks_idx = next(i for i, sql in enumerate(executed_sqls) if "CREATE TABLE IF NOT EXISTS chunks" in sql)
    feedback_idx = next(
        i for i, sql in enumerate(executed_sqls) if "CREATE TABLE IF NOT EXISTS query_feedback" in sql
    )
    assert chunks_idx < feedback_idx

    # Explicit custom migration_path override remains backward-compatible (runs only that file)
    custom_sql = tmp_path / "custom.sql"
    custom_sql.write_text("CREATE TABLE IF NOT EXISTS custom_only (id INT);", encoding="utf-8")
    fake_conn_custom = _FakePgConnection()
    monkeypatch.setattr("src.pg_store.psycopg.connect", lambda dsn, **kw: fake_conn_custom)
    custom_store = PgChunkStore(
        dsn="postgresql://user:pass@host/db",
        migration_path=custom_sql,
    )
    custom_store.ensure_schema()
    assert len(fake_conn_custom.executed) == 1
    assert "CREATE TABLE IF NOT EXISTS custom_only" in fake_conn_custom.executed[0][0]


def test_run_async_compat_uses_selector_loop_on_win32(monkeypatch: Any) -> None:
    import asyncio

    from src.pg_store import run_async_compat

    captured: dict[str, Any] = {}

    async def _sample() -> str:
        return "ok"

    monkeypatch.setattr("src.pg_store.sys.platform", "win32")
    real_run = asyncio.run

    def _spy_run(coro: Any, *, loop_factory: Any = None) -> Any:
        captured["has_loop_factory"] = loop_factory is not None
        return real_run(coro, loop_factory=loop_factory)

    monkeypatch.setattr("src.pg_store.asyncio.run", _spy_run)
    assert run_async_compat(_sample()) == "ok"
    assert captured["has_loop_factory"] is True

