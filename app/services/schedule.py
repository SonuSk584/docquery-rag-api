"""The interviewer's weekly schedule: which slots exist and which are free."""

import datetime as dt
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Schedule:
    days: tuple[int, ...]  # weekday numbers, Monday is 0
    opens: dt.time
    closes: dt.time
    slot_minutes: int

    def slots(self, date: dt.date) -> list[dt.time]:
        if date.weekday() not in self.days:
            return []
        current = dt.datetime.combine(date, self.opens)
        end = dt.datetime.combine(date, self.closes)
        step = dt.timedelta(minutes=self.slot_minutes)
        result: list[dt.time] = []
        while current + step <= end:
            result.append(current.time())
            current += step
        return result

    def free_slots(self, date: dt.date, booked: set[dt.time], now: dt.datetime) -> list[dt.time]:
        return [
            s for s in self.slots(date) if s not in booked and (date, s) > (now.date(), now.time())
        ]
