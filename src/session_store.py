import uuid
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from datetime import UTC, date, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel


class ChatSessionRecord(BaseModel):
    """Persistent chat session metadata owned by a single user."""

    session_id: str
    user_id: str
    title: str
    module_filter: str | None = None
    created_at: datetime
    updated_at: datetime


class ChatMessageRecord(BaseModel):
    """Single persisted turn belonging to a chat session."""

    message_id: str
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    trace_id: str | None = None
    citations_json: str | None = None
    created_at: datetime


class _SessionCursorProtocol(Protocol):
    @property
    def rowcount(self) -> int: ...

    async def fetchone(self) -> Any: ...
    async def fetchall(self) -> list[Any]: ...


class _SessionConnectionProtocol(Protocol):
    async def execute(
        self,
        query: Any,
        params: Sequence[Any] | None = None,
    ) -> _SessionCursorProtocol: ...


class _SessionPoolProtocol(Protocol):
    def connection(self) -> AbstractAsyncContextManager[_SessionConnectionProtocol]: ...


@runtime_checkable
class SessionStoreProtocol(Protocol):
    """Contract for ownership-enforced multi-turn sessions and daily token budgets."""

    async def create_session(
        self,
        user_id: str,
        *,
        title: str = "New Chat",
        module_filter: str | None = None,
    ) -> ChatSessionRecord: ...

    async def list_sessions(
        self,
        user_id: str,
        *,
        limit: int = 50,
    ) -> list[ChatSessionRecord]: ...

    async def get_session_with_messages(
        self,
        session_id: str,
        user_id: str,
    ) -> tuple[ChatSessionRecord, list[ChatMessageRecord]] | None: ...

    async def delete_session(self, session_id: str, user_id: str) -> bool: ...

    async def append_message(
        self,
        session_id: str,
        user_id: str,
        *,
        role: Literal["user", "assistant"],
        content: str,
        trace_id: str | None = None,
        citations_json: str | None = None,
    ) -> ChatMessageRecord | None: ...

    async def get_recent_history(
        self,
        session_id: str,
        user_id: str,
        *,
        limit: int = 6,
    ) -> list[ChatMessageRecord] | None: ...

    async def get_tokens_used_today(self, user_id: str) -> int: ...

    async def add_tokens_used(self, user_id: str, delta_tokens: int) -> int: ...


def _derive_session_title(content: str) -> str:
    cleaned = " ".join(content.split()).strip()
    if not cleaned:
        return "New Chat"
    return cleaned[:60] + ("..." if len(cleaned) > 60 else "")


def _row_to_session(row: Sequence[Any]) -> ChatSessionRecord:
    return ChatSessionRecord(
        session_id=str(row[0]),
        user_id=str(row[1]),
        title=str(row[2]),
        module_filter=str(row[3]) if row[3] is not None else None,
        created_at=row[4],
        updated_at=row[5],
    )


def _row_to_message(row: Sequence[Any]) -> ChatMessageRecord:
    return ChatMessageRecord(
        message_id=str(row[0]),
        session_id=str(row[1]),
        role=row[2],
        content=str(row[3]),
        trace_id=str(row[4]) if row[4] is not None else None,
        citations_json=str(row[5]) if row[5] is not None else None,
        created_at=row[6],
    )


class AsyncPostgresSessionStore:
    """Async Postgres-backed store for `chat_sessions`, `chat_messages`, and `user_token_usage`."""

    def __init__(self, pool: _SessionPoolProtocol) -> None:
        self._pool = pool

    async def create_session(
        self,
        user_id: str,
        *,
        title: str = "New Chat",
        module_filter: str | None = None,
    ) -> ChatSessionRecord:
        session_id = f"sess_{uuid.uuid4().hex[:20]}"
        clean_title = title.strip() or "New Chat"
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                INSERT INTO chat_sessions (session_id, user_id, title, module_filter)
                VALUES (%s, %s, %s, %s)
                RETURNING session_id, user_id, title, module_filter, created_at, updated_at
                """,
                (session_id, user_id, clean_title, module_filter),
            )
            row = await cur.fetchone()
        if row is not None:
            return _row_to_session(row)
        now = datetime.now(UTC)
        return ChatSessionRecord(
            session_id=session_id,
            user_id=user_id,
            title=clean_title,
            module_filter=module_filter,
            created_at=now,
            updated_at=now,
        )

    async def list_sessions(
        self,
        user_id: str,
        *,
        limit: int = 50,
    ) -> list[ChatSessionRecord]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT session_id, user_id, title, module_filter, created_at, updated_at
                FROM chat_sessions
                WHERE user_id = %s
                ORDER BY updated_at DESC
                LIMIT %s
                """,
                (user_id, max(1, int(limit))),
            )
            rows = await cur.fetchall()
        return [_row_to_session(row) for row in rows]

    async def get_session_with_messages(
        self,
        session_id: str,
        user_id: str,
    ) -> tuple[ChatSessionRecord, list[ChatMessageRecord]] | None:
        async with self._pool.connection() as conn:
            sess_cur = await conn.execute(
                """
                SELECT session_id, user_id, title, module_filter, created_at, updated_at
                FROM chat_sessions
                WHERE session_id = %s AND user_id = %s
                """,
                (session_id, user_id),
            )
            sess_row = await sess_cur.fetchone()
            if sess_row is None:
                return None
            msg_cur = await conn.execute(
                """
                SELECT message_id, session_id, role, content, trace_id, citations_json, created_at
                FROM chat_messages
                WHERE session_id = %s
                ORDER BY created_at ASC
                """,
                (session_id,),
            )
            msg_rows = await msg_cur.fetchall()
        return _row_to_session(sess_row), [_row_to_message(row) for row in msg_rows]

    async def delete_session(self, session_id: str, user_id: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM chat_sessions WHERE session_id = %s AND user_id = %s",
                (session_id, user_id),
            )
            return int(getattr(cur, "rowcount", 0) or 0) > 0

    async def append_message(
        self,
        session_id: str,
        user_id: str,
        *,
        role: Literal["user", "assistant"],
        content: str,
        trace_id: str | None = None,
        citations_json: str | None = None,
    ) -> ChatMessageRecord | None:
        message_id = f"msg_{uuid.uuid4().hex[:20]}"
        async with self._pool.connection() as conn:
            sess_cur = await conn.execute(
                "SELECT title FROM chat_sessions WHERE session_id = %s AND user_id = %s",
                (session_id, user_id),
            )
            sess_row = await sess_cur.fetchone()
            if sess_row is None:
                return None

            msg_cur = await conn.execute(
                """
                INSERT INTO chat_messages (
                    message_id, session_id, role, content, trace_id, citations_json
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING message_id, session_id, role, content, trace_id, citations_json, created_at
                """,
                (message_id, session_id, role, content, trace_id, citations_json),
            )
            msg_row = await msg_cur.fetchone()
            current_title = str(sess_row[0] or "New Chat")
            new_title = (
                _derive_session_title(content)
                if role == "user" and current_title == "New Chat"
                else current_title
            )
            await conn.execute(
                """
                UPDATE chat_sessions
                SET title = %s, updated_at = now()
                WHERE session_id = %s AND user_id = %s
                """,
                (new_title, session_id, user_id),
            )
        if msg_row is not None:
            return _row_to_message(msg_row)
        return ChatMessageRecord(
            message_id=message_id,
            session_id=session_id,
            role=role,
            content=content,
            trace_id=trace_id,
            citations_json=citations_json,
            created_at=datetime.now(UTC),
        )

    async def get_recent_history(
        self,
        session_id: str,
        user_id: str,
        *,
        limit: int = 6,
    ) -> list[ChatMessageRecord] | None:
        async with self._pool.connection() as conn:
            sess_cur = await conn.execute(
                "SELECT 1 FROM chat_sessions WHERE session_id = %s AND user_id = %s",
                (session_id, user_id),
            )
            if await sess_cur.fetchone() is None:
                return None
            msg_cur = await conn.execute(
                """
                SELECT message_id, session_id, role, content, trace_id, citations_json, created_at
                FROM chat_messages
                WHERE session_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (session_id, max(1, int(limit))),
            )
            rows = await msg_cur.fetchall()
        messages = [_row_to_message(row) for row in rows]
        messages.reverse()
        return messages

    async def get_tokens_used_today(self, user_id: str) -> int:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT tokens_used
                FROM user_token_usage
                WHERE user_id = %s AND usage_date = CURRENT_DATE
                """,
                (user_id,),
            )
            row = await cur.fetchone()
        return int(row[0]) if row is not None else 0

    async def add_tokens_used(self, user_id: str, delta_tokens: int) -> int:
        delta = max(0, int(delta_tokens))
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                INSERT INTO user_token_usage (user_id, usage_date, tokens_used)
                VALUES (%s, CURRENT_DATE, %s)
                ON CONFLICT (user_id, usage_date)
                DO UPDATE SET tokens_used = user_token_usage.tokens_used + EXCLUDED.tokens_used
                RETURNING tokens_used
                """,
                (user_id, delta),
            )
            row = await cur.fetchone()
        return int(row[0]) if row is not None else delta


class InMemorySessionStore:
    """In-memory session & token-budget store for deterministic offline testing."""

    def __init__(self) -> None:
        self._sessions: dict[str, ChatSessionRecord] = {}
        self._messages: dict[str, list[ChatMessageRecord]] = {}
        self._token_usage: dict[tuple[str, date], int] = {}

    async def create_session(
        self,
        user_id: str,
        *,
        title: str = "New Chat",
        module_filter: str | None = None,
    ) -> ChatSessionRecord:
        now = datetime.now(UTC)
        session = ChatSessionRecord(
            session_id=f"sess_{uuid.uuid4().hex[:20]}",
            user_id=user_id,
            title=title.strip() or "New Chat",
            module_filter=module_filter,
            created_at=now,
            updated_at=now,
        )
        self._sessions[session.session_id] = session
        self._messages[session.session_id] = []
        return session.model_copy(deep=True)

    async def list_sessions(
        self,
        user_id: str,
        *,
        limit: int = 50,
    ) -> list[ChatSessionRecord]:
        owned = [s.model_copy(deep=True) for s in self._sessions.values() if s.user_id == user_id]
        owned.sort(key=lambda s: s.updated_at, reverse=True)
        return owned[: max(1, int(limit))]

    async def get_session_with_messages(
        self,
        session_id: str,
        user_id: str,
    ) -> tuple[ChatSessionRecord, list[ChatMessageRecord]] | None:
        sess = self._sessions.get(session_id)
        if sess is None or sess.user_id != user_id:
            return None
        msgs = [m.model_copy(deep=True) for m in self._messages.get(session_id, [])]
        return sess.model_copy(deep=True), msgs

    async def delete_session(self, session_id: str, user_id: str) -> bool:
        sess = self._sessions.get(session_id)
        if sess is None or sess.user_id != user_id:
            return False
        self._sessions.pop(session_id, None)
        self._messages.pop(session_id, None)
        return True

    async def append_message(
        self,
        session_id: str,
        user_id: str,
        *,
        role: Literal["user", "assistant"],
        content: str,
        trace_id: str | None = None,
        citations_json: str | None = None,
    ) -> ChatMessageRecord | None:
        sess = self._sessions.get(session_id)
        if sess is None or sess.user_id != user_id:
            return None
        now = datetime.now(UTC)
        msg = ChatMessageRecord(
            message_id=f"msg_{uuid.uuid4().hex[:20]}",
            session_id=session_id,
            role=role,
            content=content,
            trace_id=trace_id,
            citations_json=citations_json,
            created_at=now,
        )
        self._messages.setdefault(session_id, []).append(msg)
        new_title = (
            _derive_session_title(content)
            if role == "user" and sess.title == "New Chat"
            else sess.title
        )
        self._sessions[session_id] = sess.model_copy(
            update={"title": new_title, "updated_at": now}
        )
        return msg.model_copy(deep=True)

    async def get_recent_history(
        self,
        session_id: str,
        user_id: str,
        *,
        limit: int = 6,
    ) -> list[ChatMessageRecord] | None:
        sess = self._sessions.get(session_id)
        if sess is None or sess.user_id != user_id:
            return None
        msgs = self._messages.get(session_id, [])
        return [m.model_copy(deep=True) for m in msgs[-max(1, int(limit)) :]]

    async def get_tokens_used_today(self, user_id: str) -> int:
        return self._token_usage.get((user_id, date.today()), 0)

    async def add_tokens_used(self, user_id: str, delta_tokens: int) -> int:
        key = (user_id, date.today())
        updated = self._token_usage.get(key, 0) + max(0, int(delta_tokens))
        self._token_usage[key] = updated
        return updated
