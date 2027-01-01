"""Application factory."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from app.api import chat, documents
from app.api.deps import Container
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.repositories.database import Database
from app.repositories.memory import ChatMemory
from app.repositories.vector import VectorStore
from app.services.chat import ChatService
from app.services.embedding import Embedder, FastEmbedder
from app.services.extraction import extract_text
from app.services.ingestion import IngestionService
from app.services.llm import LLM, OpenAICompatibleLLM
from app.services.ocr import OCR
from app.services.rag import RAGService
from app.services.rate_limit import RateLimiter
from app.services.schedule import Schedule

logger = logging.getLogger(__name__)


def build_container(
    settings: Settings,
    db: Database,
    vectors: VectorStore,
    redis: Redis,
    embedder: Embedder,
    llm: LLM,
) -> Container:
    rag = RAGService(vectors, embedder, llm, settings.top_k, settings.min_score)
    memory = ChatMemory(redis, settings.session_ttl_seconds, settings.history_turns)
    return Container(
        settings=settings,
        limiter=RateLimiter(redis),
        db=db,
        ingestion=IngestionService(
            db,
            vectors,
            embedder,
            settings.embedding_model,
            settings.chunk_size,
            settings.chunk_overlap,
            partial(
                extract_text,
                ocr=OCR(settings.ocr_language, settings.ocr_max_pages)
                if settings.ocr_enabled
                else None,
            ),
        ),
        chat=ChatService(
            memory,
            rag,
            llm,
            db,
            settings.timezone,
            Schedule(
                tuple(settings.interview_days),
                settings.interview_open,
                settings.interview_close,
                settings.slot_minutes,
            ),
        ),
    )


def create_app(container: Container | None = None) -> FastAPI:
    """Pass a prebuilt container in tests; otherwise real services are created."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if container:
            app.state.container = container
            yield
            return
        settings = get_settings()
        logging.basicConfig(
            level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
        )
        db = Database(settings.database_url)
        vectors = VectorStore(
            AsyncQdrantClient(url=settings.qdrant_url),
            settings.qdrant_collection,
            settings.embedding_dim,
        )
        redis = Redis.from_url(settings.redis_url, decode_responses=True)
        llm = OpenAICompatibleLLM(
            settings.llm_base_url, settings.llm_api_key, settings.llm_model, settings.llm_timeout
        )
        await vectors.ensure_collection()
        built = build_container(
            settings, db, vectors, redis, FastEmbedder(settings.embedding_model), llm
        )
        await built.ingestion.reconcile()
        app.state.container = built
        try:
            yield
        finally:
            await llm.close()
            await redis.aclose()
            await vectors.close()
            await db.close()

    app = FastAPI(title="RAG Backend", version="1.0.0", lifespan=lifespan)
    app.include_router(documents.router)
    app.include_router(chat.router)

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    async def unavailable(_: Request, exc: Exception) -> JSONResponse:
        logger.error("dependency failure: %r", exc)
        return JSONResponse(
            status_code=503,
            content={"detail": "A backing service is unavailable. Please retry."},
            headers={"Retry-After": "5"},
        )

    for error in (
        RedisError,
        SQLAlchemyError,
        ResponseHandlingException,
        UnexpectedResponse,
        ConnectionError,
    ):
        app.add_exception_handler(error, unavailable)

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
