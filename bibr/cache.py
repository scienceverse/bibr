"""Best-effort Redis caches for serialized responses and Crossref metadata.

The byte and JSON caches share the Redis transport and lease operations.
Each implements its own get/set interface for the values it accepts.
"""

import inspect
import logging
import uuid
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

logger = logging.getLogger(__name__)

# Sentinel distinguishing "Redis raised (already logged + swallowed)" from a
# genuine cache miss (``None``), so subclasses that track hit/miss stats can
# tell the two apart without re-implementing the error handling below.
_REDIS_ERROR = object()

_RENEW_LEASE_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('expire', KEYS[1], ARGV[2])
end
return 0
"""

_RELEASE_LEASE_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('del', KEYS[1])
end
return 0
"""


_Raw = TypeVar("_Raw", bytes, str)


class _LeaseClient(Protocol):
    async def eval(self, script: str, numkeys: int, /, *args: str | int) -> object: ...


class _LeaseScript(Protocol):
    async def __call__(self, *, keys: list[str], args: list[str | int]) -> object: ...


@dataclass(frozen=True)
class RedisLease:
    redis: _LeaseClient
    key: str
    token: str
    ttl_seconds: int
    renew_script: _LeaseScript | None = None
    release_script: _LeaseScript | None = None

    async def renew(self) -> bool:
        if self.renew_script is not None:
            result = await self.renew_script(keys=[self.key], args=[self.token, self.ttl_seconds])
        else:
            result = await self.redis.eval(
                _RENEW_LEASE_SCRIPT, 1, self.key, self.token, self.ttl_seconds
            )
        return bool(result)

    async def release(self) -> bool:
        if self.release_script is not None:
            result = await self.release_script(keys=[self.key], args=[self.token])
        else:
            result = await self.redis.eval(_RELEASE_LEASE_SCRIPT, 1, self.key, self.token)
        return bool(result)


class _RedisCache(Generic[_Raw]):
    """Redis operations shared by raw-byte and decoded-text clients."""

    _decode_responses: bool = False

    #: Connection-establishment and per-command socket budgets. Without them
    #: redis-py waits forever on a Redis that accepts the TCP connection but
    #: never answers (fsync stall, blackholed route), and every serve request
    #: that touches the cache hangs while holding its admission slot.
    DEFAULT_CONNECT_TIMEOUT: float = 2.0
    DEFAULT_SOCKET_TIMEOUT: float = 5.0

    def __init__(
        self,
        redis_url: str,
        ttl_seconds: int,
        prefix: str,
        *,
        connect_timeout: float | None = None,
        socket_timeout: float | None = None,
    ):
        self._connect_timeout = (
            self.DEFAULT_CONNECT_TIMEOUT if connect_timeout is None else float(connect_timeout)
        )
        self._socket_timeout = (
            self.DEFAULT_SOCKET_TIMEOUT if socket_timeout is None else float(socket_timeout)
        )
        self._redis = self._connect(redis_url)
        self._ttl = ttl_seconds
        self._prefix = prefix
        self._renew_script: _LeaseScript | None = None
        self._release_script: _LeaseScript | None = None
        self._scripts_registered = False

    def _ensure_lease_scripts(self, redis) -> tuple[_LeaseScript | None, _LeaseScript | None]:
        if not getattr(self, "_scripts_registered", False):
            self._scripts_registered = True
            self._renew_script = None
            self._release_script = None
            register = getattr(redis, "register_script", None)
            if callable(register) and not inspect.iscoroutinefunction(register):
                renew = register(_RENEW_LEASE_SCRIPT)
                release = register(_RELEASE_LEASE_SCRIPT)
                if inspect.iscoroutine(renew):
                    renew.close()
                elif callable(renew):
                    self._renew_script = renew
                if inspect.iscoroutine(release):
                    release.close()
                elif callable(release):
                    self._release_script = release
        return getattr(self, "_renew_script", None), getattr(self, "_release_script", None)

    def _redis_client_kwargs(self) -> dict:
        """Keyword arguments every Redis client built by this cache must carry."""
        return {
            "decode_responses": self._decode_responses,
            "socket_connect_timeout": self._connect_timeout,
            "socket_timeout": self._socket_timeout,
            "socket_keepalive": True,
            # Ping idle pooled connections before reuse so a half-open socket
            # left behind by a Redis restart fails fast, not on the first command.
            "health_check_interval": 30,
        }

    def _connect(self, redis_url: str):
        import redis.asyncio as aioredis

        return aioredis.from_url(redis_url, **self._redis_client_kwargs())

    def _client(self):
        """The Redis client for the running event loop."""
        return self._redis

    def _full_key(self, key: str) -> str:
        return f"{self._prefix}:{key}"

    def _log_get_error(self, key: str, exc: Exception) -> None:  # noqa: ARG002
        logger.warning("Cache get error: %s", exc)

    def _log_set_error(self, key: str, exc: Exception) -> None:  # noqa: ARG002
        logger.warning("Cache set error: %s", exc)

    def _log_close_error(self, exc: Exception) -> None:
        pass  # ResponseCache silently swallows close errors.

    async def _get_raw(self, key: str) -> object:
        """Fetch the raw value stored for ``key``.

        Returns the stored value, ``None`` on a genuine cache miss, or the
        ``_REDIS_ERROR`` sentinel if Redis raised (already logged via
        ``_log_get_error``).
        """
        try:
            return await self._client().get(self._full_key(key))
        except Exception as e:
            self._log_get_error(key, e)
            return _REDIS_ERROR

    async def _set_raw(self, key: str, raw: _Raw, *, ttl_seconds: int | None = None) -> None:
        """Store ``raw`` for ``key`` with TTL (the cache's own unless *ttl_seconds*).

        A non-positive TTL means "no expiry" and is sent without ``ex`` —
        Redis rejects ``EX 0`` with "invalid expire time", which used to fail
        every SET and silently disable the cache. Errors are logged and
        swallowed.
        """
        ttl = self._ttl if ttl_seconds is None else ttl_seconds
        try:
            await self._client().set(self._full_key(key), raw, ex=ttl if ttl > 0 else None)
        except Exception as e:
            self._log_set_error(key, e)

    async def delete(self, key: str) -> None:
        """Delete cached bytes. Silently ignores errors."""
        try:
            await self._client().delete(self._full_key(key))
        except Exception as e:
            logger.warning("Cache delete error: %s", e)

    async def try_acquire_lease(
        self, key: str, *, ttl_seconds: int, ownership_id: str | None = None
    ) -> RedisLease | None:
        """Atomically acquire a token-owned flight lease, or return ``None``."""
        token = ownership_id or uuid.uuid4().hex
        lease_key = self._flight_key(key)
        redis = self._client()
        acquired = await redis.set(lease_key, token, nx=True, ex=ttl_seconds)
        if not acquired:
            return None
        renew_script, release_script = self._ensure_lease_scripts(redis)
        return RedisLease(
            redis,
            lease_key,
            token,
            ttl_seconds,
            renew_script=renew_script,
            release_script=release_script,
        )

    def _flight_key(self, key: str) -> str:
        return f"{self._prefix}:flight:{key}"

    async def lease_alive(self, key: str) -> bool:
        """Whether another replica still holds the flight lease for ``key``.

        Raises on Redis errors — waiters treat that as fail-open (extract
        normally) rather than as an owner death.
        """
        return bool(await self._client().exists(self._flight_key(key)))

    async def get_and_lease_alive(self, key: str) -> tuple[_Raw | None, bool]:
        """Fetch the raw value and flight-lease liveness in a single Redis RTT."""
        client = self._client()
        pipeline_fn = getattr(client, "pipeline", None)
        if callable(pipeline_fn):
            async with pipeline_fn(transaction=False) as pipe:
                pipe.get(self._full_key(key))
                pipe.exists(self._flight_key(key))
                raw, alive = await pipe.execute()
            return raw, bool(alive)
        raw = await client.get(self._full_key(key))
        alive = bool(await client.exists(self._flight_key(key)))
        return raw, alive

    async def close(self) -> None:
        """Shut down the Redis connection."""
        try:
            await self._client().aclose()
        except Exception as e:
            self._log_close_error(e)


class ResponseCache(_RedisCache[bytes]):
    """Async Redis wrapper for serialized API responses."""

    async def get(self, key: str) -> bytes | None:
        """Return cached bytes, or None on miss / error."""
        raw = await self._get_raw(key)
        return raw if isinstance(raw, bytes) else None

    async def set(self, key: str, value: bytes) -> None:
        """Store bytes with TTL. Silently ignores errors."""
        await self._set_raw(key, value)
