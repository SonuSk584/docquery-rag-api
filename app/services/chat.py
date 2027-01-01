"""Conversation orchestration: route each turn to RAG or the booking flow."""

import datetime as dt
import logging
from zoneinfo import ZoneInfo

from app.core.errors import SlotTakenError
from app.models.db import Booking
from app.repositories.database import Database
from app.repositories.memory import ChatMemory
from app.schemas.api import (
    BookingOut,
    BookingSlots,
    ChatResponse,
    Message,
    Route,
    SessionState,
    Source,
)
from app.services.booking import merge_slots, missing_fields, validate_slots
from app.services.llm import LLM, parse_json
from app.services.rag import RAGService
from app.services.schedule import Schedule

logger = logging.getLogger(__name__)

ROUTER_PROMPT = """You analyse the latest user message of a chat. Reply with JSON only:
{{"intent": "question|booking|confirm|cancel",
  "standalone_question": string or null,
  "slots": {{"name": null, "email": null, "date": null, "time": null}}}}

- booking: the user wants to book an interview, or gives or corrects booking details.
- confirm: the user clearly agrees to the pending booking summary, with no changes.
- cancel: the user abandons the booking.
- question: anything else. Set standalone_question to the message rewritten so it is
  understandable without the history (resolve "it", "that", etc.).
- slots: only values the USER stated. Never invent them. date is YYYY-MM-DD, time is 24h HH:MM.

Now: {now}. Booking in progress: {active}. Awaiting confirmation: {awaiting}.
Details so far: {slots}"""


class ChatService:
    def __init__(
        self,
        memory: ChatMemory,
        rag: RAGService,
        llm: LLM,
        db: Database,
        timezone: str,
        schedule: Schedule,
    ) -> None:
        self._schedule = schedule
        self._memory = memory
        self._rag = rag
        self._llm = llm
        self._db = db
        self._tz = ZoneInfo(timezone)

    async def handle(
        self,
        owner_id: str,
        session_id: str,
        message: str,
        document_ids: list[str] | None = None,
    ) -> ChatResponse:
        key = f"{owner_id}:{session_id}"  # sessions are private to a tenant
        async with self._memory.lock(key) as token:
            state = await self._memory.load(key)
            now = dt.datetime.now(self._tz)
            route = await self.route(message, state, now)

            if route.intent == "question":
                response = await self._answer(
                    owner_id, route.standalone_question or message, state, document_ids
                )
            else:
                response = await self._book(owner_id, session_id, route, state, now)

            state.history += [
                Message(role="user", content=message),
                Message(role="assistant", content=response.answer),
            ]
            await self._memory.save(key, state, token)
            return response

    async def route(self, message: str, state: SessionState, now: dt.datetime) -> Route:
        system = ROUTER_PROMPT.format(
            now=now.strftime("%A %Y-%m-%d %H:%M"),
            active=state.booking_active,
            awaiting=state.awaiting_confirmation,
            slots=state.slots.model_dump_json(),
        )
        raw = await self._llm.complete(
            [
                Message(role="system", content=system),
                *state.history[-6:],
                Message(role="user", content=message),
            ],
            json_mode=True,
        )
        try:
            return Route.model_validate(parse_json(raw))
        except ValueError:  # includes JSON and Pydantic errors
            logger.warning("router returned invalid output; treating as a question")
            return Route(intent="question", standalone_question=message)

    async def _answer(
        self,
        owner_id: str,
        question: str,
        state: SessionState,
        document_ids: list[str] | None,
    ) -> ChatResponse:
        found = await self._rag.retrieve(question, owner_id, document_ids)
        ready = await self._db.ready_ids({c.document_id for c in found}) if found else set()
        chunks = [c for c in found if c.document_id in ready]
        answer = await self._rag.generate(question, chunks, state.history)
        # A detour question keeps collected details but voids a pending "yes".
        state.awaiting_confirmation = False
        sources = [
            Source(
                document_id=c.document_id,
                filename=c.filename,
                chunk_index=c.chunk_index,
                score=round(c.score, 4),
            )
            for c in chunks
        ]
        return ChatResponse(answer=answer, intent="question", sources=sources)

    async def _book(
        self, owner_id: str, session_id: str, route: Route, state: SessionState, now: dt.datetime
    ) -> ChatResponse:
        def reply(text: str, booking: BookingOut | None = None) -> ChatResponse:
            return ChatResponse(answer=text, intent="booking", booking=booking)

        if route.intent == "cancel":
            self._reset(state)
            return reply("Okay, I've cancelled the booking request.")

        slots, errors = validate_slots(merge_slots(state.slots, route.slots), now)
        changed = slots != state.slots
        state.slots, state.booking_active = slots, True

        if missing := missing_fields(slots):
            state.awaiting_confirmation = False
            prefix = " ".join(errors) + " " if errors else ""
            return reply(f"{prefix}Please share your {', '.join(missing)}.")

        date = dt.date.fromisoformat(slots.date or "")
        time = dt.time.fromisoformat(slots.time or "")
        if problem := await self._unavailable(owner_id, slots, date, time, now):
            state.awaiting_confirmation = False
            state.slots.time = None
            return reply(problem)

        if route.intent == "confirm" and state.awaiting_confirmation and not changed:
            try:
                saved = await self._db.save_booking(
                    Booking(
                        owner_id=owner_id,
                        session_id=session_id,
                        name=slots.name,
                        email=slots.email,
                        date=date,
                        time=time,
                    )
                )
            except SlotTakenError as exc:
                state.awaiting_confirmation = False
                state.slots.time = None
                return reply(f"{exc} Please choose another time.")
            self._reset(state)
            booking = BookingOut.model_validate(saved)
            return reply(
                f"Your interview is booked for {booking.date} at {booking.time:%H:%M}.", booking
            )

        state.awaiting_confirmation = True
        return reply(
            f"Please confirm: {slots.name}, {slots.email}, {slots.date} at {slots.time} "
            f"({self._tz.key}). Reply 'yes' to book, or tell me what to change."
        )

    async def _unavailable(
        self,
        owner_id: str,
        slots: BookingSlots,
        date: dt.date,
        time: dt.time,
        now: dt.datetime,
    ) -> str | None:
        """Explain why the slot cannot be booked, or return None if it can."""
        existing = await self._db.find_booking(date, time)
        if existing and (existing.owner_id, existing.email) == (owner_id, slots.email):
            return None
        free = self._schedule.free_slots(date, await self._db.booked_times(date), now)
        if time in free:
            return None
        if free:
            options = ", ".join(f"{s:%H:%M}" for s in free)
            return f"{time:%H:%M} on {date} isn't available. Free times that day: {options}."
        return f"There are no free slots on {date}. Please choose another date."

    @staticmethod
    def _reset(state: SessionState) -> None:
        state.slots = BookingSlots()
        state.booking_active = state.awaiting_confirmation = False
