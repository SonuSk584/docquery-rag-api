"""Request, response and internal data contracts."""

import datetime as dt
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChunkingStrategy(StrEnum):
    FIXED = "fixed"
    RECURSIVE = "recursive"


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    strategy: ChunkingStrategy
    chunk_count: int
    size_bytes: int
    created_at: dt.datetime


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=4000)
    # Restrict retrieval to these documents. Omit to search all of your documents.
    document_ids: list[str] | None = Field(default=None, min_length=1, max_length=20)


class Source(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float


class BookingSlots(BaseModel):
    """Partially collected booking details (unvalidated strings)."""

    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None


class BookingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    email: str
    date: dt.date
    time: dt.time


class ChatResponse(BaseModel):
    answer: str
    intent: Literal["question", "booking"]
    sources: list[Source] = []
    booking: BookingOut | None = None


class Route(BaseModel):
    """Structured output of the router LLM call."""

    intent: Literal["question", "booking", "confirm", "cancel"] = "question"
    standalone_question: str | None = None
    slots: BookingSlots = BookingSlots()


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class SessionState(BaseModel):
    history: list[Message] = []
    slots: BookingSlots = BookingSlots()
    awaiting_confirmation: bool = False
    booking_active: bool = False
