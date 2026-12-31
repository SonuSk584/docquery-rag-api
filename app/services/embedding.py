"""Local, free embeddings via FastEmbed (ONNX, CPU)."""

import asyncio
from typing import Protocol

from fastembed import TextEmbedding


class Embedder(Protocol):
    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    def __init__(self, model_name: str) -> None:
        self._model = TextEmbedding(model_name=model_name)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(
            lambda: [v.tolist() for v in self._model.passage_embed(texts)]
        )

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(lambda: next(iter(self._model.query_embed(text))).tolist())
