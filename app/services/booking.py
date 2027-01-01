"""Booking validation. The LLM extracts values; code decides if they are acceptable."""

import datetime as dt

from pydantic import EmailStr, TypeAdapter, ValidationError

from app.schemas.api import BookingSlots

_EMAIL: TypeAdapter[str] = TypeAdapter(EmailStr)
FIELDS = ("name", "email", "date", "time")


def merge_slots(current: BookingSlots, new: BookingSlots) -> BookingSlots:
    updates = {k: v.strip() for k, v in new.model_dump().items() if v and v.strip()}
    return current.model_copy(update=updates)


def validate_slots(slots: BookingSlots, now: dt.datetime) -> tuple[BookingSlots, list[str]]:
    """Drop invalid values and explain why. `now` must be timezone-aware."""
    clean = slots.model_copy()
    errors: list[str] = []

    if clean.name and len(clean.name) > 100:
        clean.name = None
        errors.append("That name is too long.")
    if clean.email:
        try:
            clean.email = _EMAIL.validate_python(clean.email).lower()
        except ValidationError:
            errors.append(f"'{clean.email}' is not a valid email address.")
            clean.email = None

    date: dt.date | None = None
    if clean.date:
        try:
            date = dt.date.fromisoformat(clean.date)
        except ValueError:
            errors.append("I couldn't understand the date.")
            clean.date = None
        if date and date < now.date():
            errors.append("The date is in the past.")
            clean.date, date = None, None

    if clean.time:
        try:
            parsed = dt.time.fromisoformat(clean.time)
            if parsed.tzinfo:
                raise ValueError("offsets are not supported")
            time = parsed.replace(second=0, microsecond=0)
            clean.time = time.strftime("%H:%M")
            if date == now.date() and time <= now.time():
                errors.append("That time has already passed today.")
                clean.time = None
        except ValueError:
            errors.append("I couldn't understand the time.")
            clean.time = None

    return clean, errors


def missing_fields(slots: BookingSlots) -> list[str]:
    return [f for f in FIELDS if not getattr(slots, f)]
