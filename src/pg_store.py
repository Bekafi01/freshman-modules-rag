import asyncio
import selectors
import sys
from collections.abc import Coroutine, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector, register_vector_async
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from api.config import Settings, resolve_database_url
from src.embeddings import canonical_embedding_model
from src.schemas import ChunkRecord

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"
DEFAULT_MIGRATION_PATH = DEFAULT_MIGRATIONS_DIR / "001_stage3_pgvector.sql"

_INSERT_CHUNK_SQL = """
INSERT INTO chunks (
    chunk_id,
    doc_id,
    file_name,
    doc_hash,
    parser_version,
    chunker_version,
    chunk_hash,
    chunk_index,
    prev_chunk_id,
    next_chunk_id,
    content,
    search_text,
    section_path,
    block_type,
    token_count,
    content_token_count,
    page_start,
    page_end,
    printed_page_start,
    printed_page_end,
    source_mode,
    embedding_model,
    embedding_dim,
    embedding
)
VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
)
"""

_UPSERT_INDEX_STATE_SQL = """
INSERT INTO index_state (
    doc_id,
    file_name,
    doc_hash,
    parser_version,
    chunker_version,
    embedding_model,
    embedding_dim,
    chunk_count,
    indexed_at
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, now())
ON CONFLICT (doc_id) DO UPDATE SET
    file_name = EXCLUDED.file_name,
    doc_hash = EXCLUDED.doc_hash,
    parser_version = EXCLUDED.parser_version,
    chunker_version = EXCLUDED.chunker_version,
    embedding_model = EXCLUDED.embedding_model,
    embedding_dim = EXCLUDED.embedding_dim,
    chunk_count = EXCLUDED.chunk_count,
    indexed_at = now()
"""


@dataclass(frozen=True)
class IndexedDocumentState:
    """Stored fingerprint for an indexed textbook module in Postgres `index_state`."""

    doc_id: str
    file_name: str
    doc_hash: str
    parser_version: str
    chunker_version: str
    embedding_model: str
    embedding_dim: int
    chunk_count: int

    def matches(
        self,
        *,
        doc_hash: str,
        parser_version: str,
        chunker_version: str,
        embedding_model: str,
        embedding_dim: int,
        chunk_count: int,
    ) -> bool:
        return (
            self.doc_hash == doc_hash
            and self.parser_version == parser_version
            and self.chunker_version == chunker_version
            and canonical_embedding_model(self.embedding_model)
            == canonical_embedding_model(embedding_model)
            and self.embedding_dim == embedding_dim
            and self.chunk_count == chunk_count
        )


@runtime_checkable
class ChunkStoreProtocol(Protocol):
    """Sync transactional storage interface implemented by PgChunkStore and offline fakes."""

    def ensure_schema(self) -> None: ...

    def get_index_states(self) -> dict[str, IndexedDocumentState]: ...

    def replace_document_chunks(
        self,
        doc_id: str,
        records: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
        *,
        file_name: str,
        doc_hash: str,
        parser_version: str,
        chunker_version: str,
        embedding_model: str,
        embedding_dim: int,
    ) -> None: ...

    def delete_removed_docs(self, active_doc_ids: set[str]) -> list[str]: ...

    def count_chunks(self) -> int: ...

    def verify_embedding_compatibility(
        self,
        *,
        embedding_model: str,
        embedding_dim: int,
    ) -> None: ...


def load_migration_sql(
    migration_path: Path = DEFAULT_MIGRATION_PATH,
    *,
    embedding_dim: int = 1536,
) -> str:
    """Read idempotent DDL migration SQL and align vector dimensionality if customized."""
    if not 128 <= embedding_dim <= 2000:
        raise ValueError(
            f"embedding_dim must be between 128 and 2000 for pgvector HNSW, got {embedding_dim}."
        )
    sql = migration_path.read_text(encoding="utf-8")
    target = "embedding vector(1536) NOT NULL"
    if embedding_dim != 1536 and target in sql:
        sql = sql.replace(target, f"embedding vector({int(embedding_dim)}) NOT NULL", 1)
    return sql


def list_migration_files(migrations_dir: Path = DEFAULT_MIGRATIONS_DIR) -> list[Path]:
    """Return ordered `.sql` migration scripts under `migrations_dir`."""
    files = sorted(migrations_dir.glob("*.sql"))
    if not files:
        raise FileNotFoundError(f"No .sql migration files found in {migrations_dir}.")
    return files


def _build_chunk_insert_rows(
    doc_id: str,
    records: Sequence[ChunkRecord],
    embeddings: Sequence[Sequence[float]],
    *,
    embedding_model: str,
    embedding_dim: int,
) -> list[tuple[Any, ...]]:
    if len(records) != len(embeddings):
        raise ValueError(
            f"Chunk count ({len(records)}) does not match embedding count ({len(embeddings)})."
        )
    canonical_model = canonical_embedding_model(embedding_model)
    rows: list[tuple[Any, ...]] = []
    for record, vector in zip(records, embeddings, strict=True):
        if record.doc_id != doc_id:
            raise ValueError(
                f"Chunk `{record.chunk_id}` belongs to `{record.doc_id}`, expected `{doc_id}`."
            )
        if len(vector) != embedding_dim:
            raise ValueError(
                f"Embedding length ({len(vector)}) does not match expected {embedding_dim}."
            )
        rows.append(
            (
                record.chunk_id,
                record.doc_id,
                record.file_name,
                record.doc_hash,
                record.parser_version,
                record.chunker_version,
                record.chunk_hash,
                record.chunk_index,
                record.prev_chunk_id,
                record.next_chunk_id,
                record.content,
                record.search_text,
                list(record.section_path),
                record.block_type,
                record.token_count,
                record.content_token_count,
                record.page_start,
                record.page_end,
                record.printed_page_start,
                record.printed_page_end,
                record.source_mode,
                canonical_model,
                embedding_dim,
                Vector(list(vector)),
            )
        )
    return rows


def check_embedding_compatibility(
    stored_pairs: Sequence[tuple[str, int]],
    *,
    expected_model: str,
    expected_dim: int,
) -> None:
    """Validate stored `(embedding_model, embedding_dim)` pairs against active configuration."""
    if not stored_pairs:
        return

    canonical_expected = canonical_embedding_model(expected_model)
    normalized_pairs = {
        (canonical_embedding_model(model), int(dim)) for model, dim in stored_pairs
    }
    if len(normalized_pairs) > 1:
        raise RuntimeError(
            f"Mixed embedding configurations found in Postgres: {sorted(normalized_pairs)}. "
            "Re-index or truncate chunks before serving queries."
        )
    stored_model, stored_dim = next(iter(normalized_pairs))
    if stored_model != canonical_expected or stored_dim != expected_dim:
        raise RuntimeError(
            "Postgres embedding configuration mismatch: "
            f"stored=({stored_model}, {stored_dim}), "
            f"configured=({canonical_expected}, {expected_dim}). "
            "Re-index all modules or update settings to match."
        )


class PgChunkStore:
    """Synchronous Neon Postgres chunk store for ACID indexing and schema management."""

    def __init__(
        self,
        *,
        dsn: str | None = None,
        settings: Settings | None = None,
        embedding_dim: int | None = None,
        migration_path: Path | None = None,
        migrations_dir: Path = DEFAULT_MIGRATIONS_DIR,
        connect_timeout: float | None = None,
    ) -> None:
        self._dsn = resolve_database_url(database_url=dsn, settings=settings, direct=True)
        self._embedding_dim = (
            embedding_dim
            if embedding_dim is not None
            else (settings.embedding_dimensionality if settings is not None else 1536)
        )
        if not 128 <= self._embedding_dim <= 2000:
            raise ValueError(
                f"embedding_dim must be between 128 and 2000, got {self._embedding_dim}."
            )
        self._migration_path = migration_path
        self._migrations_dir = migrations_dir
        self._connect_timeout = (
            connect_timeout
            if connect_timeout is not None
            else (settings.pg_connect_timeout if settings is not None else 10.0)
        )

    def _connect(self, *, with_vector: bool = True) -> psycopg.Connection[Any]:
        conn = psycopg.connect(self._dsn, connect_timeout=int(max(1, self._connect_timeout)))
        if with_vector:
            register_vector(conn)
        return conn

    def ensure_schema(self) -> None:
        paths = (
            [self._migration_path]
            if self._migration_path is not None
            else list_migration_files(self._migrations_dir)
        )
        ddls = [load_migration_sql(path, embedding_dim=self._embedding_dim) for path in paths]
        with self._connect(with_vector=False) as conn:
            for ddl in ddls:
                conn.execute(ddl)
            conn.commit()

    def get_index_states(self) -> dict[str, IndexedDocumentState]:
        with self._connect(with_vector=False) as conn:
            rows = conn.execute(
                """
                SELECT
                    doc_id,
                    file_name,
                    doc_hash,
                    parser_version,
                    chunker_version,
                    embedding_model,
                    embedding_dim,
                    chunk_count
                FROM index_state
                """
            ).fetchall()
        states: dict[str, IndexedDocumentState] = {}
        for row in rows:
            state = IndexedDocumentState(
                doc_id=str(row[0]),
                file_name=str(row[1]),
                doc_hash=str(row[2]),
                parser_version=str(row[3]),
                chunker_version=str(row[4]),
                embedding_model=canonical_embedding_model(str(row[5])),
                embedding_dim=int(row[6]),
                chunk_count=int(row[7]),
            )
            states[state.doc_id] = state
        return states

    def replace_document_chunks(
        self,
        doc_id: str,
        records: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
        *,
        file_name: str,
        doc_hash: str,
        parser_version: str,
        chunker_version: str,
        embedding_model: str,
        embedding_dim: int,
    ) -> None:
        canonical_model = canonical_embedding_model(embedding_model)
        rows = _build_chunk_insert_rows(
            doc_id,
            records,
            embeddings,
            embedding_model=canonical_model,
            embedding_dim=embedding_dim,
        )
        with self._connect(with_vector=True) as conn:
            with conn.transaction():
                conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
                if rows:
                    with conn.cursor() as cur:
                        cur.executemany(_INSERT_CHUNK_SQL, rows)
                conn.execute(
                    _UPSERT_INDEX_STATE_SQL,
                    (
                        doc_id,
                        file_name,
                        doc_hash,
                        parser_version,
                        chunker_version,
                        canonical_model,
                        embedding_dim,
                        len(records),
                    ),
                )

    def delete_removed_docs(self, active_doc_ids: set[str]) -> list[str]:
        active_lower = {doc_id.strip().lower() for doc_id in active_doc_ids if doc_id.strip()}
        with self._connect(with_vector=False) as conn:
            with conn.transaction():
                state_rows = conn.execute("SELECT doc_id FROM index_state").fetchall()
                chunk_rows = conn.execute("SELECT DISTINCT doc_id FROM chunks").fetchall()
                existing_ids = {str(row[0]) for row in state_rows} | {
                    str(row[0]) for row in chunk_rows
                }
                to_delete = sorted(
                    doc_id for doc_id in existing_ids if doc_id.lower() not in active_lower
                )
                if to_delete:
                    conn.execute("DELETE FROM chunks WHERE doc_id = ANY(%s)", (to_delete,))
                    conn.execute("DELETE FROM index_state WHERE doc_id = ANY(%s)", (to_delete,))
        return to_delete

    def count_chunks(self) -> int:
        with self._connect(with_vector=False) as conn:
            row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row is not None else 0

    def verify_embedding_compatibility(
        self,
        *,
        embedding_model: str,
        embedding_dim: int,
    ) -> None:
        with self._connect(with_vector=False) as conn:
            rows = conn.execute(
                "SELECT DISTINCT embedding_model, embedding_dim FROM index_state"
            ).fetchall()
            if not rows:
                rows = conn.execute(
                    "SELECT DISTINCT embedding_model, embedding_dim FROM chunks"
                ).fetchall()
        pairs = [(str(row[0]), int(row[1])) for row in rows]
        check_embedding_compatibility(
            pairs,
            expected_model=embedding_model,
            expected_dim=embedding_dim,
        )


async def _configure_async_pg_connection(conn: AsyncConnection[Any]) -> None:
    await register_vector_async(conn)


def create_async_pool(
    settings: Settings | None = None,
    *,
    dsn: str | None = None,
) -> AsyncConnectionPool[AsyncConnection[Any]]:
    """Create a lazy async pgvector-enabled Postgres pool safe for PgBouncer pooling."""
    conninfo = resolve_database_url(database_url=dsn, settings=settings, direct=False)
    min_size = settings.pg_pool_min_size if settings is not None else 0
    max_size = settings.pg_pool_max_size if settings is not None else 10
    timeout = settings.pg_connect_timeout if settings is not None else 10.0

    return AsyncConnectionPool(
        conninfo=conninfo,
        min_size=min_size,
        max_size=max_size,
        timeout=timeout,
        open=False,
        configure=_configure_async_pg_connection,
        kwargs={"prepare_threshold": None},
    )


def create_selector_event_loop() -> asyncio.AbstractEventLoop:
    """Create a SelectorEventLoop required by psycopg3 async connections on Windows."""
    return asyncio.SelectorEventLoop(selectors.SelectSelector())


def run_async_compat[T](coro: Coroutine[Any, Any, T]) -> T:
    """Execute a coroutine with SelectorEventLoop on Windows for psycopg3 async mode."""
    if sys.platform == "win32":
        return asyncio.run(coro, loop_factory=create_selector_event_loop)
    return asyncio.run(coro)

