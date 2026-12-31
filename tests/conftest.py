"""In-process fakes: no network, Docker or model downloads needed."""

import hashlib
import json
import re
from collections.abc import Iterator

import pytest
from fakeredis import FakeAsyncRedis
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.main import build_container, create_app
from app.repositories.database import Database
from app.repositories.vector import VectorStore
from app.schemas.api import Message

DIM = 64


class FakeEmbedder:
    """Bag-of-words hashing: similar words give similar vectors."""

    async def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * DIM
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        return vector

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed_query(t) for t in texts]


class FakeLLM:
    """Router replies are queued by each test; answers are fixed."""

    def __init__(self) -> None:
        self.routes: list[dict[str, object]] = []

    async def complete(self, messages: list[Message], *, json_mode: bool = False) -> str:
        return json.dumps(self.routes.pop(0)) if json_mode else "grounded answer [1]"


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def client(llm: FakeLLM, tmp_path) -> Iterator[TestClient]:
    settings = Settings(_env_file=None, min_score=0.0, max_upload_bytes=10_000)
    db = Database(f"sqlite+aiosqlite:///{tmp_path}/test.db")
    vectors = VectorStore(AsyncQdrantClient(":memory:"), "test", DIM)
    redis = FakeAsyncRedis(decode_responses=True)
    container = build_container(settings, db, vectors, redis, FakeEmbedder(), llm)
    with TestClient(create_app(container)) as test_client:
        test_client.portal.call(db.create_tables)
        test_client.portal.call(vectors.ensure_collection)
        yield test_client
        test_client.portal.call(db.close)
