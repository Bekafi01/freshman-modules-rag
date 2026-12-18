import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any, Literal, Protocol, runtime_checkable

import psycopg.errors
from pydantic import BaseModel, Field, ValidationError

UserRole = Literal["guest", "student", "instructor", "admin"]
VALID_USER_ROLES: tuple[UserRole, ...] = ("guest", "student", "instructor", "admin")

_ROLE_ACCESS_HIERARCHY: dict[UserRole, tuple[str, ...]] = {
    "guest": ("guest",),
    "student": ("student",),
    "instructor": ("instructor", "student"),
    "admin": ("admin", "instructor", "student"),
}

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32


class AuthError(Exception):
    """Raised when JWT decoding, signature verification, or validation fails."""


class DuplicateEmailError(Exception):
    """Raised when registering an email address that already exists."""


class AuthenticatedUser(BaseModel):
    """Authenticated caller identity attached to FastAPI dependencies and RAG requests."""

    user_id: str
    email: str
    role: UserRole = "student"
    daily_token_limit: int = Field(default=50000, ge=0)


class TokenClaims(BaseModel):
    """Validated HS256 JWT payload claims."""

    sub: str
    email: str
    role: UserRole
    exp: int
    iat: int


class _AuthCursorProtocol(Protocol):
    async def fetchone(self) -> Any: ...
    async def fetchall(self) -> list[Any]: ...


class _AuthConnectionProtocol(Protocol):
    async def execute(
        self,
        query: Any,
        params: Sequence[Any] | None = None,
    ) -> _AuthCursorProtocol: ...


class _AuthPoolProtocol(Protocol):
    def connection(self) -> AbstractAsyncContextManager[_AuthConnectionProtocol]: ...


def resolve_allowed_roles(role: UserRole) -> list[str]:
    """Return all chunk ACL labels readable by the given user role."""
    return list(_ROLE_ACCESS_HIERARCHY[role])


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    """Hash a plaintext password using salted stdlib `hashlib.scrypt`."""
    if not password:
        raise ValueError("Password must not be empty.")
    resolved_salt = salt if salt is not None else os.urandom(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=resolved_salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    salt_b64 = base64.urlsafe_b64encode(resolved_salt).decode("ascii")
    digest_b64 = base64.urlsafe_b64encode(digest).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${digest_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored salted scrypt hash in constant time."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n_val = int(parts[1])
        r_val = int(parts[2])
        p_val = int(parts[3])
        salt = base64.urlsafe_b64decode(parts[4].encode("ascii"))
        expected_digest = base64.urlsafe_b64decode(parts[5].encode("ascii"))
    except (ValueError, TypeError):
        return False
    if n_val <= 1 or r_val <= 0 or p_val <= 0 or not salt or not expected_digest:
        return False
    try:
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n_val,
            r=r_val,
            p=p_val,
            dklen=len(expected_digest),
        )
    except ValueError:
        return False
    return hmac.compare_digest(derived, expected_digest)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode((segment + padding).encode("ascii"))


def create_access_token(
    user: AuthenticatedUser,
    *,
    secret: str,
    expires_minutes: int = 1440,
    clock_fn: Callable[[], float] = time.time,
) -> str:
    """Mint a signed HS256 JWT containing user identity and role claims."""
    if not secret.strip():
        raise ValueError("JWT secret must not be blank.")
    now_sec = int(clock_fn())
    exp_sec = now_sec + max(1, int(expires_minutes)) * 60
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user.user_id,
        "email": user.email,
        "role": user.role,
        "iat": now_sec,
        "exp": exp_sec,
    }
    header_b64 = _b64url_encode(
        json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def decode_access_token(
    token: str,
    *,
    secret: str,
    clock_fn: Callable[[], float] = time.time,
) -> TokenClaims:
    """Verify signature, algorithm, and expiration of an HS256 JWT."""
    if not secret.strip():
        raise AuthError("JWT secret is not configured.")
    parts = token.strip().split(".")
    if len(parts) != 3 or any(not part for part in parts):
        raise AuthError("Malformed authentication token.")

    header_b64, payload_b64, sig_b64 = parts
    try:
        header_obj = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload_obj = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        provided_sig = _b64url_decode(sig_b64)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuthError("Malformed authentication token encoding.") from exc

    if not isinstance(header_obj, dict) or header_obj.get("alg") != "HS256":
        raise AuthError("Unsupported token algorithm.")
    if not isinstance(payload_obj, dict):
        raise AuthError("Invalid token payload.")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise AuthError("Invalid token signature.")

    try:
        claims = TokenClaims.model_validate(payload_obj)
    except ValidationError as exc:
        raise AuthError("Invalid token claims.") from exc

    if int(clock_fn()) >= claims.exp:
        raise AuthError("Authentication token has expired.")
    return claims


@runtime_checkable
class UserAuthStoreProtocol(Protocol):
    """Contract implemented by Postgres and in-memory user credential stores."""

    async def register_user(
        self,
        *,
        email: str,
        password: str,
        role: UserRole = "student",
        daily_token_limit: int = 50000,
    ) -> AuthenticatedUser: ...

    async def authenticate_user(self, *, email: str, password: str) -> AuthenticatedUser | None: ...

    async def get_user_by_id(self, user_id: str) -> AuthenticatedUser | None: ...

    async def get_user_by_email(self, email: str) -> AuthenticatedUser | None: ...


def _row_to_user(row: Sequence[Any]) -> tuple[AuthenticatedUser, str]:
    user = AuthenticatedUser(
        user_id=str(row[0]),
        email=str(row[1]),
        role=row[3],
        daily_token_limit=int(row[4]),
    )
    return user, str(row[2])


class AsyncPostgresUserStore:
    """Async Postgres-backed user credential store over the `users` table."""

    def __init__(self, pool: _AuthPoolProtocol) -> None:
        self._pool = pool

    async def register_user(
        self,
        *,
        email: str,
        password: str,
        role: UserRole = "student",
        daily_token_limit: int = 50000,
    ) -> AuthenticatedUser:
        norm_email = email.strip().lower()
        user_id = f"usr_{uuid.uuid4().hex[:20]}"
        pw_hash = hash_password(password)
        async with self._pool.connection() as conn:
            existing_cur = await conn.execute(
                "SELECT 1 FROM users WHERE email = %s",
                (norm_email,),
            )
            if await existing_cur.fetchone() is not None:
                raise DuplicateEmailError(f"Email {norm_email!r} is already registered.")
            try:
                await conn.execute(
                    """
                    INSERT INTO users (user_id, email, password_hash, role, daily_token_limit)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (user_id, norm_email, pw_hash, role, int(daily_token_limit)),
                )
            except psycopg.errors.UniqueViolation as exc:
                raise DuplicateEmailError(f"Email {norm_email!r} is already registered.") from exc
        return AuthenticatedUser(
            user_id=user_id,
            email=norm_email,
            role=role,
            daily_token_limit=int(daily_token_limit),
        )

    async def authenticate_user(self, *, email: str, password: str) -> AuthenticatedUser | None:
        norm_email = email.strip().lower()
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT user_id, email, password_hash, role, daily_token_limit
                FROM users
                WHERE email = %s
                """,
                (norm_email,),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        user, stored_hash = _row_to_user(row)
        if not verify_password(password, stored_hash):
            return None
        return user

    async def get_user_by_id(self, user_id: str) -> AuthenticatedUser | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT user_id, email, password_hash, role, daily_token_limit
                FROM users
                WHERE user_id = %s
                """,
                (user_id,),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        user, _ = _row_to_user(row)
        return user

    async def get_user_by_email(self, email: str) -> AuthenticatedUser | None:
        norm_email = email.strip().lower()
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT user_id, email, password_hash, role, daily_token_limit
                FROM users
                WHERE email = %s
                """,
                (norm_email,),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        user, _ = _row_to_user(row)
        return user


class InMemoryUserStore:
    """In-memory user auth store for deterministic offline unit/API tests."""

    def __init__(self) -> None:
        self._users_by_id: dict[str, tuple[AuthenticatedUser, str]] = {}
        self._user_ids_by_email: dict[str, str] = {}

    async def register_user(
        self,
        *,
        email: str,
        password: str,
        role: UserRole = "student",
        daily_token_limit: int = 50000,
    ) -> AuthenticatedUser:
        norm_email = email.strip().lower()
        if norm_email in self._user_ids_by_email:
            raise DuplicateEmailError(f"Email {norm_email!r} is already registered.")
        user = AuthenticatedUser(
            user_id=f"usr_{uuid.uuid4().hex[:20]}",
            email=norm_email,
            role=role,
            daily_token_limit=int(daily_token_limit),
        )
        pw_hash = hash_password(password)
        self._users_by_id[user.user_id] = (user, pw_hash)
        self._user_ids_by_email[norm_email] = user.user_id
        return user.model_copy(deep=True)

    async def authenticate_user(self, *, email: str, password: str) -> AuthenticatedUser | None:
        norm_email = email.strip().lower()
        uid = self._user_ids_by_email.get(norm_email)
        if uid is None:
            return None
        entry = self._users_by_id.get(uid)
        if entry is None:
            return None
        user, stored_hash = entry
        if not verify_password(password, stored_hash):
            return None
        return user.model_copy(deep=True)

    async def get_user_by_id(self, user_id: str) -> AuthenticatedUser | None:
        entry = self._users_by_id.get(user_id)
        return entry[0].model_copy(deep=True) if entry is not None else None

    async def get_user_by_email(self, email: str) -> AuthenticatedUser | None:
        uid = self._user_ids_by_email.get(email.strip().lower())
        if uid is None:
            return None
        return await self.get_user_by_id(uid)
