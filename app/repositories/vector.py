"""Qdrant vector store."""

import uuid
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient, models


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float


class VectorStore:
    def __init__(self, client: AsyncQdrantClient, collection: str, dim: int) -> None:
        self._client = client
        self._collection = collection
        self._dim = dim

    async def ensure_collection(self) -> None:
        if not await self._client.collection_exists(self._collection):
            await self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(size=self._dim, distance=models.Distance.COSINE),
            )

    async def upsert(
        self,
        owner_id: str,
        document_id: str,
        filename: str,
        chunks: list[str],
        vectors: list[list[float]],
    ) -> None:
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.UUID(document_id), str(index))),
                vector=vector,
                payload={
                    "owner_id": owner_id,
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": index,
                    "text": text,
                },
            )
            for index, (text, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        for start in range(0, len(points), 128):
            await self._client.upsert(self._collection, points[start : start + 128])

    async def delete_document(self, document_id: str) -> None:
        match = models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
        await self._client.delete(
            self._collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=[match])),
        )

    async def search(
        self,
        vector: list[float],
        limit: int,
        min_score: float,
        owner_id: str,
        document_ids: list[str] | None = None,
    ) -> list[ScoredChunk]:
        """Search only the owner's chunks, optionally within chosen documents."""
        must = [models.FieldCondition(key="owner_id", match=models.MatchValue(value=owner_id))]
        if document_ids:
            must.append(
                models.FieldCondition(key="document_id", match=models.MatchAny(any=document_ids))
            )
        result = await self._client.query_points(
            self._collection,
            query=vector,
            query_filter=models.Filter(must=must),
            limit=limit,
            score_threshold=min_score,
        )
        chunks = []
        for point in result.points:
            payload = dict(point.payload or {})
            payload.pop("owner_id", None)
            chunks.append(ScoredChunk(score=point.score, **payload))
        return chunks

    async def close(self) -> None:
        await self._client.close()
