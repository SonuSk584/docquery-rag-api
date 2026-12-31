"""Extract -> chunk -> embed -> store."""

import asyncio
import hashlib
import logging
import uuid
from collections.abc import Callable

from sqlalchemy.exc import IntegrityError

from app.models.db import Document
from app.repositories.database import Database
from app.repositories.vector import VectorStore
from app.schemas.api import ChunkingStrategy
from app.services.chunking import CHUNKERS
from app.services.embedding import Embedder
from app.services.extraction import extract_text

logger = logging.getLogger(__name__)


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
        """Index a file. Identical content with the same strategy is not re-indexed."""
        content_hash = hashlib.sha256(data).hexdigest()
        if existing := await self._db.find_document(owner_id, content_hash, strategy):
            return existing

        text = await asyncio.to_thread(self._extract, filename, data)
        chunks = CHUNKERS[strategy](text, self._size, self._overlap)
        vectors = await self._embedder.embed_documents(chunks)
        document_id = str(uuid.uuid4())
        try:
            await self._vectors.upsert(owner_id, document_id, filename, chunks, vectors)
            document = await self._db.add_document(
                Document(
                    id=document_id,
                    owner_id=owner_id,
                    filename=filename,
                    content_hash=content_hash,
                    strategy=strategy,
                    size_bytes=len(data),
                    chunk_count=len(chunks),
                    embedding_model=self._model,
                )
            )
        except IntegrityError:
            # A concurrent upload of the same file won the race.
            await self._vectors.delete_document(document_id)
            if winner := await self._db.find_document(owner_id, content_hash, strategy):
                return winner
            raise
        except Exception:
            # Keep the two stores consistent: no vectors without metadata.
            await self._vectors.delete_document(document_id)
            raise
        logger.info("ingested document=%s chunks=%d", document_id, len(chunks))
        return document
