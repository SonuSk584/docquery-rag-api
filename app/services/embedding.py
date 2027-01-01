"""Local, free embeddings via FastEmbed (ONNX, CPU)."""

import asyncio
from typing import Protocol

from fastembed import TextEmbedding

from app.core.errors import EmbeddingError


class Embedder(Protocol):
    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    def __init__(self, model_name: str) -> None:
        self._model = TextEmbedding(model_name=model_name)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return await asyncio.to_thread(
                lambda: [v.tolist() for v in self._model.passage_embed(texts)]
            )
        except Exception as exc:  # the ONNX runtime raises many unrelated types
            raise EmbeddingError("Embedding failed.") from exc

    async def embed_query(self, text: str) -> list[float]:
        try:
            return await asyncio.to_thread(
                lambda: next(iter(self._model.query_embed(text))).tolist()
            )
        except Exception as exc:
            raise EmbeddingError("Embedding failed.") from exc
