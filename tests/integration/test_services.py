"""Against real PostgreSQL, Redis and Qdrant. Run with INTEGRATION=1 after migrations."""

import asyncio
import datetime as dt
import os
import uuid

import pytest
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis

from app.core.config import get_settings
from app.core.errors import SessionBusyError, SlotTakenError
from app.models.db import Booking
from app.repositories.database import Database
from app.repositories.memory import ChatMemory
from app.repositories.vector import VectorStore
from app.services.rate_limit import RateLimiter

pytestmark = pytest.mark.skipif(not os.getenv("INTEGRATION"), reason="needs real services")


def test_concurrent_bookings_reserve_one_slot() -> None:
    async def scenario() -> None:
        db = Database(get_settings().database_url)
        day = dt.date(2100, 1, 1) + dt.timedelta(days=uuid.uuid4().int % 100_000)

        def booking(n: int) -> Booking:
            return Booking(
                owner_id="it",
                session_id=f"s{n}",
                name="n",
                email=f"{n}@example.com",
                date=day,
                time=dt.time(11),
            )

        results = await asyncio.gather(
            *(db.save_booking(booking(n)) for n in range(5)), return_exceptions=True
        )
        assert sum(isinstance(r, Booking) for r in results) == 1
        assert sum(isinstance(r, SlotTakenError) for r in results) == 4
        await db.close()

    asyncio.run(scenario())


def test_redis_lock_and_rate_limit() -> None:
    async def scenario() -> None:
        redis = Redis.from_url(get_settings().redis_url, decode_responses=True)
        memory, key = ChatMemory(redis, 60, 6), uuid.uuid4().hex
        async with memory.lock(key):
            with pytest.raises(SessionBusyError):
                async with memory.lock(key):
                    pass
        limiter = RateLimiter(redis)
        assert await limiter.retry_after(key, 1) is None
        assert await limiter.retry_after(key, 1)
        await redis.aclose()

    asyncio.run(scenario())


def test_qdrant_tenant_filter() -> None:
    async def scenario() -> None:
        client = AsyncQdrantClient(url=get_settings().qdrant_url)
        name = f"it-{uuid.uuid4().hex}"
        store = VectorStore(client, name, 4)
        await store.ensure_collection()
        await store.upsert("alice", str(uuid.uuid4()), "a", ["secret"], [[1, 0, 0, 0]])
        assert await store.search([1, 0, 0, 0], 5, 0.0, "bob") == []
        assert len(await store.search([1, 0, 0, 0], 5, 0.0, "alice")) == 1
        await client.delete_collection(name)
        await store.close()

    asyncio.run(scenario())
