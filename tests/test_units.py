import datetime as dt

import pytest

from app.schemas.api import BookingSlots
from app.services.booking import validate_slots
from app.services.chunking import fixed_chunks, recursive_chunks
from evals.metrics import precision, reciprocal_rank

NOW = dt.datetime(2026, 12, 31, 12, 0, tzinfo=dt.UTC)


@pytest.mark.parametrize("chunker", [fixed_chunks, recursive_chunks])
def test_chunks_respect_size_and_keep_all_words(chunker) -> None:
    text = "\n\n".join(f"Paragraph {i} has several words. And a second one." for i in range(30))
    chunks = chunker(text, 120, 30)
    assert all(len(c) <= 120 for c in chunks)
    assert set(text.split()) <= set(" ".join(chunks).split())


def test_unbroken_text_is_still_split() -> None:
    assert all(len(c) <= 50 for c in recursive_chunks("x" * 500, 50, 10))


def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError):
        fixed_chunks("abc", 10, 10)


def test_booking_validation() -> None:
    bad = BookingSlots(name="A", email="nope", date="2020-01-01", time="25:00")
    clean, errors = validate_slots(bad, NOW)
    assert (clean.email, clean.date, clean.time) == (None, None, None)
    assert len(errors) == 3
    _, errors = validate_slots(BookingSlots(date="2026-12-31", time="09:00"), NOW)
    assert errors == ["That time has already passed today."]


def test_metrics() -> None:
    assert reciprocal_rank([False, True]) == 0.5
    assert precision([True, False]) == 0.5
