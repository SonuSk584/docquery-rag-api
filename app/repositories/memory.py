"""Redis-backed chat memory with an owner-checked session lock."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from redis.asyncio import Redis
from redis.exceptions import WatchError

from app.core.errors import SessionBusyError
from app.schemas.api import SessionState

_BUSY = "A message for this session is still being processed. Please retry."


class ChatMemory:
    def __init__(
        self, redis: Redis, ttl_seconds: int, max_turns: int, lock_seconds: int = 180
    ) -> None:
        self._redis = redis
        self._ttl = ttl_seconds
        self._max_messages = max_turns * 2
        self._lock_seconds = lock_seconds

    async def load(self, key: str) -> SessionState:
        raw = await self._redis.get(f"chat:{key}")
        return SessionState.model_validate_json(raw) if raw else SessionState()

    async def save(self, key: str, state: SessionState, token: str) -> None:
        """Write state only if this request still owns the lock."""
        state.history = state.history[-self._max_messages :]
        async with self._redis.pipeline() as pipe:
            try:
                await pipe.watch(f"lock:{key}")
                if await pipe.get(f"lock:{key}") != token:
                    raise SessionBusyError(_BUSY)
                pipe.multi()
                pipe.set(f"chat:{key}", state.model_dump_json(), ex=self._ttl)
                await pipe.execute()
            except WatchError as exc:
                raise SessionBusyError(_BUSY) from exc

    async def _release(self, key: str, token: str) -> None:
        """Compare-and-delete: never remove a lock that another request holds."""
        async with self._redis.pipeline() as pipe:
            try:
                await pipe.watch(f"lock:{key}")
                if await pipe.get(f"lock:{key}") == token:
                    pipe.multi()
                    pipe.delete(f"lock:{key}")
                    await pipe.execute()
            except WatchError:
                pass  # ownership changed; leave the new owner's lock alone

    @asynccontextmanager
    async def lock(self, key: str) -> AsyncIterator[str]:
        token = uuid.uuid4().hex
        if not await self._redis.set(f"lock:{key}", token, nx=True, ex=self._lock_seconds):
            raise SessionBusyError(_BUSY)
        try:
            # Abort the request before the lock can expire under it.
            async with asyncio.timeout(self._lock_seconds * 0.9):
                yield token
        except TimeoutError as exc:
            raise SessionBusyError("The request took too long. Please retry.") from exc
        finally:
            await self._release(key, token)
