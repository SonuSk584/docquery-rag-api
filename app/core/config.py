"""Application settings, loaded from the environment or `.env`."""

import datetime as dt
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    log_level: str = "INFO"
    # "tenant:key,tenant2:key2". Empty means no auth and a single "public" tenant.
    api_keys: str = ""

    # Requests per minute, per tenant (per IP without API keys). 0 disables.
    chat_rate_limit: int = 30
    upload_rate_limit: int = 10

    interview_days: list[int] = [6, 0, 1, 2, 3]  # Sunday-Thursday (Monday is 0)
    interview_open: dt.time = dt.time(11, 0)
    interview_close: dt.time = dt.time(16, 0)
    slot_minutes: int = 60

    ocr_enabled: bool = True
    ocr_language: str = "eng"
    ocr_max_pages: int = 20
    timezone: str = "Asia/Kathmandu"

    database_url: str = "sqlite+aiosqlite:///./app.db"
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Any OpenAI-compatible endpoint (Groq free tier, local Ollama, ...)
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "openai/gpt-oss-20b"
    llm_timeout: float = 60.0

    max_upload_bytes: int = 10 * 1024 * 1024
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    min_score: float = 0.3
    history_turns: int = 6
    session_ttl_seconds: int = 24 * 3600


@lru_cache
def get_settings() -> Settings:
    return Settings()
