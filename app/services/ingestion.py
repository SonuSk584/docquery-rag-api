"""Extract -> chunk -> embed -> store."""

import asyncio
import datetime as dt
import hashlib
import logging
import uuid
from collections.abc import Callable

from sqlalchemy.exc import IntegrityError

from app.core.errors import DocumentBusyError
from app.models.db import Document
from app.repositories.database import Database
from app.repositories.vector import VectorStore
from app.schemas.api import ChunkingStrategy
from app.services.chunking import CHUNKERS
from app.services.embedding import Embedder
from app.services.extraction import extract_text

logger = logging.getLogger(__name__)
STALE_AFTER = dt.timedelta(minutes=10)


def _stale_before() -> dt.datetime:
    return dt.datetime.now(dt.UTC) - STALE_AFTER


class IngestionService:
    def __init__(
        self,
        db: Database,
        vectors: VectorStore,
        embedder: Embedder,
        embedding_model: str,
        chunk_size: int,
        overlap: int,
        extract: Callable[[str, bytes], str] = extract_text,
    ) -> None:
        self._extract = extract
        self._db = db
        self._vectors = vectors
        self._embedder = embedder
        self._model = embedding_model
        self._size = chunk_size
        self._overlap = overlap

    async def ingest(
        self, owner_id: str, filename: str, data: bytes, strategy: ChunkingStrategy
    ) -> Document:
        """Index a file, tracking progress so partial failures can be retried."""
        content_hash = hashlib.sha256(data).hexdigest()
        document = await self._db.find_document(owner_id, content_hash, strategy)
        if document and document.status == "ready":
            return document
        if document:
            if not await self._db.claim_document(document.id, _stale_before()):
                raise DocumentBusyError("This file is already being processed.")
        else:
            try:
                document = await self._db.add_document(
                    Document(
                        id=str(uuid.uuid4()),
                        owner_id=owner_id,
                        filename=filename,
                        content_hash=content_hash,
                        strategy=strategy,
                        size_bytes=len(data),
                        chunk_count=0,
                        embedding_model=self._model,
                        status="processing",
                    )
                )
            except IntegrityError as exc:
                raise DocumentBusyError("This file is already being processed.") from exc

        try:
            await self._vectors.delete_document(document.id)  # leftovers of an old attempt
            text = await asyncio.to_thread(self._extract, filename, data)
            chunks = CHUNKERS[strategy](text, self._size, self._overlap)
            vectors = await self._embedder.embed_documents(chunks)
            await self._vectors.upsert(owner_id, document.id, filename, chunks, vectors)
            await self._db.set_document_status(document.id, "ready", len(chunks))
        except BaseException:  # includes cancellation when a client disconnects
            await self._discard(document.id)
            raise
        document.status, document.chunk_count = "ready", len(chunks)
        logger.info("ingested document=%s chunks=%d", document.id, len(chunks))
        return document

    async def reconcile(self) -> int:
        """Clean up uploads abandoned by a crash. Run at startup."""
        stale = await self._db.stale_documents(_stale_before())
        for document_id in stale:
            await self._discard(document_id)
        return len(stale)

    async def _discard(self, document_id: str) -> None:
        """Best effort: a failure here is repaired by a retry or the next startup."""
        try:
            await self._vectors.delete_document(document_id)
            await self._db.set_document_status(document_id, "failed")
        except Exception:
            logger.exception("cleanup failed document=%s", document_id)
