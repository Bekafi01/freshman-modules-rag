import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from api import main as api_main
from api.config import Settings, get_settings
from api.main import app
from src.auth import (
    AuthenticatedUser,
    AuthError,
    create_access_token,
    decode_access_token,
    hash_password,
    resolve_allowed_roles,
    verify_password,
)
from src.hybrid_sql import build_search_sql_and_params
from src.pg_store import PgChunkStore
from src.session_store import InMemorySessionStore
from tests.test_api import _FakeQueryEmbedder


@dataclass
class _ACLAsyncCursor:
    rows: list[Any] = field(default_factory=list)
    rowcount: int = 0

    async def fetchall(self) -> list[Any]:
        return list(self.rows)

    async def fetchone(self) -> Any:
        return self.rows[0] if self.rows else None


@dataclass
class _ACLAsyncConnection:
    pool: "_ACLAsyncPool"

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        yield

    async def execute(
        self,
        query: Any,
        params: Sequence[Any] | None = None,
    ) -> _ACLAsyncCursor:
        sql = " ".join(str(query).split())
        self.pool.queries.append((sql, params))
        if "SELECT DISTINCT embedding_model, embedding_dim FROM index_state" in sql:
            return _ACLAsyncCursor(rows=[("models/gemini-embedding-001", 128)])
        if "SELECT 1 FROM pg_settings WHERE name = 'hnsw.iterative_scan'" in sql:
            return _ACLAsyncCursor(rows=[])
        if "SELECT doc_id, doc_hash" in sql:
            return _ACLAsyncCursor(rows=[("physics", "h" * 64, "2.1.0", "2.0.0", 3)])
        if "SELECT COUNT(*) FROM chunks" in sql:
            return _ACLAsyncCursor(rows=[(len(self.pool.rows_by_id),)])

        if "WHERE chunk_id = ANY(%s)" in sql:
            assert params is not None
            requested_ids = set(params[0])
            roles_filter: set[str] | None = set(params[1]) if "allowed_roles &&" in sql else None
            out: list[tuple[Any, ...]] = []
            for cid, (row, row_roles) in self.pool.rows_by_id.items():
                if cid not in requested_ids:
                    continue
                if roles_filter is not None and not (roles_filter & row_roles):
                    continue
                out.append(row)
            return _ACLAsyncCursor(rows=out)

        if "FROM fused f JOIN chunks c" in sql:
            assert params is not None
            roles_set: set[str] | None = None
            target_doc: str | None = None
            # base_params start at index 1 in dense_raw (after first query_vector)
            idx = 1
            if "doc_id = %s" in sql:
                target_doc = str(params[idx])
                idx += 1
            if "block_type = %s" in sql:
                idx += 1
            if "allowed_roles && %s::text[]" in sql:
                roles_set = set(params[idx])

            matched: list[tuple[Any, ...]] = []
            rank = 0
            for row, row_roles in self.pool.rows_by_id.values():
                if target_doc is not None and str(row[1]) != target_doc:
                    continue
                if roles_set is not None and not (roles_set & row_roles):
                    continue
                rank += 1
                matched.append(
                    (
                        *row[:13],
                        0.90,
                        rank,
                        0.50,
                        rank,
                        None,
                        3,
                        0.032 / rank,
                    )
                )
            return _ACLAsyncCursor(rows=matched)

        return _ACLAsyncCursor(rows=[])


@dataclass
class _ACLAsyncPool:
    rows_by_id: dict[str, tuple[tuple[Any, ...], set[str]]] = field(default_factory=dict)
    queries: list[tuple[str, Any]] = field(default_factory=list)

    async def open(self, *, wait: bool = True) -> None:
        _ = wait

    async def close(self) -> None:
        return None

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_ACLAsyncConnection]:
        yield _ACLAsyncConnection(self)


def _acl_row(
    chunk_id: str,
    doc_id: str,
    chunk_index: int,
    content: str,
    *,
    prev_chunk_id: str | None = None,
    next_chunk_id: str | None = None,
) -> tuple[Any, ...]:
    search_text = f"[Module: {doc_id} | Section: Unit 1 | Pages: 4]\n{content}"
    return (
        chunk_id,
        doc_id,
        chunk_index,
        prev_chunk_id,
        next_chunk_id,
        search_text,
        content,
        ["Unit 1"],
        "prose",
        4,
        4,
        "4",
        "4",
    )


def test_password_hashing_jwt_claims_and_settings_validation() -> None:
    h1 = hash_password("StrongPass123!")
    h2 = hash_password("StrongPass123!")
    assert h1 != h2
    assert verify_password("StrongPass123!", h1) is True
    assert verify_password("WrongPass!", h1) is False
    assert verify_password("StrongPass123!", "bad-format") is False

    now = [1_700_000_000.0]
    user = AuthenticatedUser(
        user_id="usr_1",
        email="student@aau.edu.et",
        role="student",
        daily_token_limit=50000,
    )
    token = create_access_token(
        user,
        secret="unit-test-secret",
        expires_minutes=10,
        clock_fn=lambda: now[0],
    )
    claims = decode_access_token(token, secret="unit-test-secret", clock_fn=lambda: now[0])
    assert claims.sub == "usr_1"
    assert claims.role == "student"

    with pytest.raises(AuthError, match="signature"):
        decode_access_token(token, secret="wrong-secret", clock_fn=lambda: now[0])

    with pytest.raises(AuthError, match="expired"):
        decode_access_token(token, secret="unit-test-secret", clock_fn=lambda: now[0] + 601.0)

    # Tampered payload fails signature check
    parts = token.split(".")
    tampered = f"{parts[0]}.eyJyb2xlIjoiYWRtaW4ifQ.{parts[2]}"
    with pytest.raises(AuthError):
        decode_access_token(tampered, secret="unit-test-secret", clock_fn=lambda: now[0])

    # Production/auth_required enforces non-blank jwt_secret_key
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(_env_file=None, gemini_api_key=SecretStr("k"), auth_required=True)

    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(_env_file=None, gemini_api_key=SecretStr("k"), app_env="production")

    prod_settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("k"),
        app_env="production",
        jwt_secret_key=SecretStr("prod-secret"),
    )
    assert prod_settings.auth_required is True
    assert resolve_allowed_roles("guest") == ["guest"]
    assert resolve_allowed_roles("instructor") == ["instructor", "student"]


def test_migration_003_executes_after_001_and_002(monkeypatch: Any) -> None:
    executed: list[str] = []

    class _FakeCur:
        def fetchall(self) -> list[Any]:
            return []

        def fetchone(self) -> Any:
            return None

    class _FakeTx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: Any) -> None:
            return None

    class _FakeConn:
        def __enter__(self) -> "_FakeConn":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def transaction(self) -> _FakeTx:
            return _FakeTx()

        def execute(self, sql: Any, params: Any = None) -> _FakeCur:
            _ = params
            executed.append(str(sql))
            return _FakeCur()

        def commit(self) -> None:
            return None

    monkeypatch.setattr("src.pg_store.psycopg.connect", lambda dsn, **kw: _FakeConn())
    store = PgChunkStore(dsn="postgresql://user:pass@host/db", embedding_dim=1536)
    store.ensure_schema()

    idx_chunks = next(i for i, s in enumerate(executed) if "CREATE TABLE IF NOT EXISTS chunks" in s)
    idx_fb = next(
        i for i, s in enumerate(executed) if "CREATE TABLE IF NOT EXISTS query_feedback" in s
    )
    idx_users = next(i for i, s in enumerate(executed) if "CREATE TABLE IF NOT EXISTS users" in s)
    assert idx_chunks < idx_fb < idx_users
    assert any("ADD COLUMN IF NOT EXISTS allowed_roles" in s for s in executed)
    assert any("CREATE TABLE IF NOT EXISTS chat_sessions" in s for s in executed)
    assert any("CREATE TABLE IF NOT EXISTS user_token_usage" in s for s in executed)


def test_build_search_sql_acl_compatibility() -> None:
    from pgvector import Vector

    vec = Vector([1.0] + [0.0] * 127)
    sql_no_acl, params_no_acl = build_search_sql_and_params(
        normalized_query="physics",
        relaxed_tsquery="physics",
        query_vector=vec,
        effective_module="physics",
        block_type=None,
        candidate_k=10,
        rrf_k=60,
        rrf_dense_weight=1.0,
        rrf_lexical_weight=1.0,
        rrf_relaxed_lexical_weight=0.65,
        min_strict_lexical_hits=3,
    )
    assert "allowed_roles" not in sql_no_acl
    assert "physics" in params_no_acl

    sql_acl, params_acl = build_search_sql_and_params(
        normalized_query="physics",
        relaxed_tsquery="physics",
        query_vector=vec,
        effective_module="physics",
        block_type=None,
        candidate_k=10,
        rrf_k=60,
        rrf_dense_weight=1.0,
        rrf_lexical_weight=1.0,
        rrf_relaxed_lexical_weight=0.65,
        min_strict_lexical_hits=3,
        allowed_roles=["student"],
    )
    assert "allowed_roles && %s::text[]" in sql_acl
    assert ["student"] in params_acl


@respx.mock
def test_auth_required_acls_cache_isolation_sessions_and_budgets(monkeypatch: Any) -> None:
    from src.auth import InMemoryUserStore

    fake_pool = _ACLAsyncPool(
        rows_by_id={
            "g1": (
                _acl_row("g1", "physics", 0, "Public physics syllabus overview."),
                {"guest", "student", "instructor"},
            ),
            "s1": (
                _acl_row(
                    "s1",
                    "physics",
                    1,
                    "Confidential student lab formula F = ma.",
                    next_chunk_id="inst1",
                ),
                {"student", "instructor"},
            ),
            "inst1": (
                _acl_row(
                    "inst1",
                    "physics",
                    2,
                    "Instructor exam key solution 42.",
                    prev_chunk_id="s1",
                ),
                {"instructor", "admin"},
            ),
        }
    )
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("test-key"),
        database_url=SecretStr("postgresql://user:pass@ep-pooler/db"),
        embedding_dimensionality=128,
        auth_required=True,
        jwt_secret_key=SecretStr("phase2-test-secret"),
        user_rate_limit_rpm=4,
        daily_user_token_limit=100,
    )
    session_store = InMemorySessionStore()
    user_store = InMemoryUserStore()

    monkeypatch.setattr(api_main, "get_settings", lambda: settings)
    monkeypatch.setattr(api_main, "create_async_pool", lambda settings: fake_pool)
    monkeypatch.setattr(api_main, "GeminiEmbeddingClient", lambda settings: _FakeQueryEmbedder())
    monkeypatch.setattr(api_main, "AsyncPostgresUserStore", lambda pool: user_store)
    monkeypatch.setattr(api_main, "AsyncPostgresSessionStore", lambda pool: session_store)
    app.dependency_overrides[get_settings] = lambda: settings

    # Mock Gemini structured + plain-text contextualizer calls
    json_url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    )
    llm_calls = 0

    def _gemini_handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_calls
        llm_calls += 1
        body = request.content.decode("utf-8")
        if "responseJsonSchema" in body:
            if "Confidential student lab" in body:
                text = (
                    '{"answer": "F = ma.", "module": "physics", '
                    '"page_numbers": [4], "confidence": "high", '
                    '"cited_chunk_ids": ["s1"], "refused": false}'
                )
            else:
                text = (
                    '{"answer": "Public syllabus overview.", "module": "physics", '
                    '"page_numbers": [4], "confidence": "high", '
                    '"cited_chunk_ids": ["g1"], "refused": false}'
                )
            usage = {"promptTokenCount": 40, "candidatesTokenCount": 20}
        else:
            # Query contextualizer plain-text response
            text = "Newton second law F = ma lab formula"
            usage = {"promptTokenCount": 5, "candidatesTokenCount": 3}
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": text}]}}],
                "usageMetadata": usage,
            },
        )

    respx.post(json_url).mock(side_effect=_gemini_handler)

    try:
        with TestClient(app) as client:
            # 1. auth_required=True rejects unauthenticated callers with 401
            assert client.post("/retrieve", json={"question": "q"}).status_code == 401
            assert client.post("/query", json={"question": "q"}).status_code == 401
            assert client.post("/query/stream", json={"question": "q"}).status_code == 401
            assert client.get("/sessions").status_code == 401
            assert client.get("/auth/me").status_code == 401

            # Invalid token -> 401
            bad_headers = {"Authorization": "Bearer not.a.jwt"}
            assert client.get("/auth/me", headers=bad_headers).status_code == 401

            # CORS headers for localhost:3000 origin
            preflight = client.options(
                "/auth/login",
                headers={
                    "Origin": "http://localhost:3000",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers.get("access-control-allow-origin") == "http://localhost:3000"

            # 2. Register student, guest, and instructor (+ duplicate email -> 409)
            reg_student = client.post(
                "/auth/register",
                json={"email": "Student@AAU.edu.et", "password": "Password123!", "role": "student"},
            )
            assert reg_student.status_code == 201
            student_token = reg_student.json()["access_token"]
            assert reg_student.json()["user"]["email"] == "student@aau.edu.et"

            dup_reg = client.post(
                "/auth/register",
                json={"email": "student@aau.edu.et", "password": "Password123!", "role": "student"},
            )
            assert dup_reg.status_code == 409

            login_bad = client.post(
                "/auth/login",
                json={"email": "student@aau.edu.et", "password": "WrongPassword!"},
            )
            assert login_bad.status_code == 401

            login_ok = client.post(
                "/auth/login",
                json={"email": "student@aau.edu.et", "password": "Password123!"},
            )
            assert login_ok.status_code == 200
            student_hdrs = {"Authorization": f"Bearer {login_ok.json()['access_token']}"}

            reg_guest = client.post(
                "/auth/register",
                json={"email": "guest@aau.edu.et", "password": "Password123!", "role": "guest"},
            )
            guest_hdrs = {"Authorization": f"Bearer {reg_guest.json()['access_token']}"}

            # Public self-escalation to instructor or admin MUST be rejected (403)
            for privileged_role in ("instructor", "admin"):
                esc_resp = client.post(
                    "/auth/register",
                    json={
                        "email": f"{privileged_role}@aau.edu.et",
                        "password": "Password123!",
                        "role": privileged_role,
                    },
                )
                assert esc_resp.status_code == 403

            # Seed privileged instructor account server-side, then log in
            asyncio.run(
                user_store.register_user(
                    email="inst@aau.edu.et",
                    password="Password123!",
                    role="instructor",
                    daily_token_limit=settings.daily_user_token_limit,
                )
            )
            login_inst = client.post(
                "/auth/login",
                json={"email": "inst@aau.edu.et", "password": "Password123!"},
            )
            assert login_inst.status_code == 200
            inst_hdrs = {"Authorization": f"Bearer {login_inst.json()['access_token']}"}

            # Verify /auth/me works
            me_resp = client.get("/auth/me", headers=student_hdrs)
            assert me_resp.status_code == 200
            assert me_resp.json()["role"] == "student"

            # 3. Document ACL enforcement in search + neighbor expansion
            r_guest = client.post(
                "/retrieve",
                headers=guest_hdrs,
                json={"question": "What is lab formula?", "module": "physics", "top_k": 4},
            )
            assert r_guest.status_code == 200
            guest_ids = [b["chunk_id"] for b in r_guest.json()["blocks"]]
            assert guest_ids == ["g1"]  # guest NEVER sees s1 or inst1

            r_student = client.post(
                "/retrieve",
                headers=student_hdrs,
                json={"question": "What is lab formula?", "module": "physics", "top_k": 4},
            )
            assert r_student.status_code == 200
            student_merged = {
                cid for b in r_student.json()["blocks"] for cid in b["merged_chunk_ids"]
            }
            assert "s1" in student_merged
            assert "inst1" not in student_merged  # neighbor expansion blocked by SQL ACL!

            r_inst = client.post(
                "/retrieve",
                headers=inst_hdrs,
                json={"question": "What is lab formula?", "module": "physics", "top_k": 4},
            )
            assert r_inst.status_code == 200
            inst_merged = {cid for b in r_inst.json()["blocks"] for cid in b["merged_chunk_ids"]}
            assert {"s1", "inst1"}.issubset(inst_merged)

            # Assert BOTH CTE SQL and neighbor lookup SQL contained ACL predicate
            assert any(
                "FROM fused f JOIN chunks c" in sql and "allowed_roles && %s::text[]" in sql
                for sql, _ in fake_pool.queries
            )
            assert any(
                "WHERE chunk_id = ANY(%s) AND allowed_roles && %s::text[]" in sql
                for sql, _ in fake_pool.queries
            )

            # 4. Persistent session ownership & multi-turn contextualization
            sess_create = client.post(
                "/sessions",
                headers=student_hdrs,
                json={"title": "New Chat", "module_filter": "physics"},
            )
            assert sess_create.status_code == 201
            session_id = sess_create.json()["session_id"]

            # Guest cannot read, delete, or query inside student's session
            assert client.get(f"/sessions/{session_id}", headers=guest_hdrs).status_code == 404
            assert client.delete(f"/sessions/{session_id}", headers=guest_hdrs).status_code == 404
            assert (
                client.post(
                    "/query",
                    headers=guest_hdrs,
                    json={"question": "Explain?", "session_id": session_id},
                ).status_code
                == 404
            )

            # Turn 1 as student (uses 20 tokens out of daily_token_limit=25)
            q_turn1 = client.post(
                "/query",
                headers=student_hdrs,
                json={
                    "question": "What is lab formula?",
                    "module": "physics",
                    "session_id": session_id,
                },
            )
            assert q_turn1.status_code == 200
            assert q_turn1.json()["answer"] == "F = ma."
            assert q_turn1.json()["cited_chunk_ids"] == ["s1"]

            # 5. Cache isolation: identical question asked by guest MUST NOT get student's cached answer!
            calls_before_guest = llm_calls
            q_guest_same = client.post(
                "/query",
                headers=guest_hdrs,
                json={"question": "What is lab formula?", "module": "physics"},
            )
            assert q_guest_same.status_code == 200
            assert q_guest_same.json()["generation_telemetry"]["cache_hit"] is False
            assert q_guest_same.json()["cited_chunk_ids"] == ["g1"]
            assert llm_calls == calls_before_guest + 1

            # Turn 2 in student's session runs query contextualizer + history, pushes usage over 25 -> next query 429
            q_turn2 = client.post(
                "/query",
                headers=student_hdrs,
                json={"question": "How is it applied?", "module": "physics", "session_id": session_id},
            )
            assert q_turn2.status_code == 200

            detail = client.get(f"/sessions/{session_id}", headers=student_hdrs)
            assert detail.status_code == 200
            detail_json = detail.json()
            assert len(detail_json["messages"]) == 4
            assert detail_json["messages"][0]["role"] == "user"
            assert detail_json["messages"][1]["role"] == "assistant"
            assert detail_json["messages"][1]["citations"]["cited_chunk_ids"] == ["s1"]

            # Student now used 40 tokens >= daily_token_limit (25) -> 429 BEFORE LLM generation
            calls_before_budget = llm_calls
            q_budget = client.post(
                "/query",
                headers=student_hdrs,
                json={"question": "Another question?", "module": "physics"},
            )
            assert q_budget.status_code == 429
            assert "Daily token budget" in q_budget.json()["detail"]
            assert llm_calls == calls_before_budget

            # Streaming also enforces daily token budget BEFORE SSE 200 headers
            q_stream_budget = client.post(
                "/query/stream",
                headers=student_hdrs,
                json={"question": "Another stream?", "module": "physics"},
            )
            assert q_stream_budget.status_code == 429

            # Instructor has separate per-user rate-limit bucket & budget, hits 429 at 5th request
            for _ in range(4):
                ok = client.post("/query", headers=inst_hdrs, json={"question": "What is lab formula?", "module": "physics"})
                assert ok.status_code == 200
            limited = client.post("/query", headers=inst_hdrs, json={"question": "Rate check", "module": "physics"})
            assert limited.status_code == 429
            assert int(limited.headers["Retry-After"]) >= 1

            # Student can delete own session (204)
            assert client.delete(f"/sessions/{session_id}", headers=student_hdrs).status_code == 204
            assert student_token
    finally:
        app.dependency_overrides.clear()
