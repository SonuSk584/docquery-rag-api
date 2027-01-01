"""Relational persistence for document metadata and bookings."""

import datetime as dt

from sqlalchemy import and_, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.errors import SlotTakenError
from app.models.db import Base, Booking, Document


class Database:
    def __init__(self, url: str) -> None:
        self._engine = create_async_engine(url, pool_pre_ping=True)
        self._session = async_sessionmaker(self._engine, expire_on_commit=False)

    async def create_tables(self) -> None:
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        await self._engine.dispose()

    async def find_document(
        self, owner_id: str, content_hash: str, strategy: str
    ) -> Document | None:
        query = select(Document).where(
            Document.owner_id == owner_id,
            Document.content_hash == content_hash,
            Document.strategy == strategy,
        )
        async with self._session() as session:
            return (await session.execute(query)).scalar_one_or_none()

    async def add_document(self, document: Document) -> Document:
        async with self._session() as session:
            session.add(document)
            await session.commit()
        return document

    async def claim_document(self, document_id: str, stale_before: dt.datetime) -> bool:
        """Atomically take over a failed or abandoned upload."""
        query = (
            update(Document)
            .where(
                Document.id == document_id,
                or_(
                    Document.status == "failed",
                    and_(Document.status == "processing", Document.updated_at < stale_before),
                ),
            )
            .values(status="processing", updated_at=dt.datetime.now(dt.UTC))
        )
        async with self._session() as session:
            result = await session.execute(query)
            await session.commit()
        return result.rowcount == 1  # type: ignore[attr-defined]

    async def set_document_status(self, document_id: str, status: str, chunks: int = 0) -> None:
        query = (
            update(Document)
            .where(Document.id == document_id)
            .values(status=status, chunk_count=chunks)
        )
        async with self._session() as session:
            await session.execute(query)
            await session.commit()

    async def stale_documents(self, before: dt.datetime) -> list[str]:
        query = select(Document.id).where(
            Document.status == "processing", Document.updated_at < before
        )
        async with self._session() as session:
            return list((await session.execute(query)).scalars())

    async def ready_ids(self, document_ids: set[str]) -> set[str]:
        query = select(Document.id).where(Document.id.in_(document_ids), Document.status == "ready")
        async with self._session() as session:
            return set((await session.execute(query)).scalars())

    async def booked_times(self, date: dt.date) -> set[dt.time]:
        query = select(Booking.time).where(Booking.date == date)
        async with self._session() as session:
            return set((await session.execute(query)).scalars())

    async def find_booking(self, date: dt.date, time: dt.time) -> Booking | None:
        query = select(Booking).where(Booking.date == date, Booking.time == time)
        async with self._session() as session:
            return (await session.execute(query)).scalar_one_or_none()

    async def save_booking(self, booking: Booking) -> Booking:
        """Reserve a slot. The unique constraint settles races between requests."""
        async with self._session() as session:
            session.add(booking)
            try:
                await session.commit()
                return booking
            except IntegrityError as exc:
                await session.rollback()
                existing = await self.find_booking(booking.date, booking.time)
                if existing and (existing.owner_id, existing.email) == (
                    booking.owner_id,
                    booking.email,
                ):
                    return existing  # a retry of the same booking
                raise SlotTakenError("That slot has just been taken.") from exc
