import hashlib
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from api.schemas import QueryResponse


def build_response_cache_key(
    *,
    normalized_query: str,
    effective_module: str | None,
    block_type: str | None,
    top_k: int,
    index_version: str,
    prompt_version: str,
    model_chain_sig: str,
    scope_key: str = "public",
) -> str:
    """Compute a deterministic SHA-256 cache key isolating versions, filters, and scope."""
    canonical = "|".join(
        [
            normalized_query,
            effective_module or "",
            block_type or "",
            str(top_k),
            index_version,
            prompt_version,
            model_chain_sig,
            scope_key,
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@runtime_checkable
class ResponseCacheProtocol(Protocol):
    """Cache contract implemented by InMemoryTTLCache and test doubles."""

    def get(self, key: str) -> QueryResponse | None: ...

    def set(self, key: str, value: QueryResponse) -> None: ...

    def clear(self) -> None: ...


class InMemoryTTLCache:
    """Bounded LRU + TTL response cache keeping zero state growth past `max_entries`."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        ttl_seconds: int = 3600,
        max_entries: int = 512,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._enabled = enabled and ttl_seconds > 0 and max_entries > 0
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._clock_fn = clock_fn
        self._entries: OrderedDict[str, tuple[float, QueryResponse]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> QueryResponse | None:
        if not self._enabled:
            return None
        record = self._entries.get(key)
        if record is None:
            return None
        expires_at, response = record
        if self._clock_fn() >= expires_at:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return response.model_copy(deep=True)

    def set(self, key: str, value: QueryResponse) -> None:
        if not self._enabled:
            return
        expires_at = self._clock_fn() + float(self._ttl_seconds)
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = (expires_at, value.model_copy(deep=True))
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()
