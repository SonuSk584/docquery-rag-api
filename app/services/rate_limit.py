"""Fixed-window request limiting, shared across app instances through Redis."""

from redis.asyncio import Redis


class RateLimiter:
    def __init__(self, redis: Redis, window_seconds: int = 60) -> None:
        self._redis = redis
        self._window = window_seconds

    async def retry_after(self, key: str, limit: int) -> int | None:
        """Count one request. Return seconds to wait if over the limit, else None."""
        name = f"rate:{key}"
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.set(name, 0, ex=self._window, nx=True)
            pipe.incr(name)
            pipe.ttl(name)
            _, count, ttl = await pipe.execute()
        return max(int(ttl), 1) if count > limit else None
