"""Reminders — "remind me to drink water in 20 minutes".

`parse_when` turns everyday time phrases into a timezone-aware datetime,
`ReminderStore` keeps reminders in ~/.newgen/reminders.json so they survive a
restart, `ReminderTools` exposes remind.set / remind.list / remind.cancel to
the model, and `ReminderScheduler` is an asyncio loop that fires each due
reminder once (including ones that came due while the app was closed).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import threading
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]


def local_now() -> datetime:
    """The current local time, timezone-aware."""
    return datetime.now().astimezone()


def _aware(dt: datetime) -> datetime:
    """Naive datetimes are taken to be local time."""
    return dt if dt.tzinfo is not None else dt.astimezone()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class Reminder(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    text: str
    due: datetime
    created: datetime = Field(default_factory=lambda: datetime.now(UTC))
    done: bool = False

    @field_validator("due", "created")
    @classmethod
    def _tz_aware(cls, v: datetime) -> datetime:
        return _aware(v)


# ---------------------------------------------------------------------------
# Time parsing
# ---------------------------------------------------------------------------

_NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20,
    "thirty": 30, "forty-five": 45, "forty five": 45, "sixty": 60, "ninety": 90,
}
_UNIT_SECONDS = {
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
    "d": 86400, "day": 86400, "days": 86400,
    "w": 604800, "wk": 604800, "wks": 604800, "week": 604800, "weeks": 604800,
}
# Longest alternatives first so "forty five" beats "five" and "minutes" beats "m".
_NUM = "|".join(sorted((re.escape(w) for w in _NUMBER_WORDS), key=len, reverse=True))
_UNIT = "|".join(sorted(_UNIT_SECONDS, key=len, reverse=True))
_DURATION_PART = re.compile(rf"(?P<num>\d+(?:\.\d+)?|{_NUM})\s*(?P<unit>{_UNIT})(?![a-z])")
_AND_A_HALF = re.compile(rf"(?P<num>\d+(?:\.\d+)?|{_NUM})\s*(?P<unit>{_UNIT})\s+and\s+a\s+half\b")
_SEPARATOR = re.compile(r"[\s,]*(?:and\b)?[\s,]*")
_CLOCK = re.compile(r"(?P<h>\d{1,2})(?:[:.](?P<m>\d{2}))?\s*(?P<ampm>am|pm)?")
_DAY_WORD = re.compile(
    r"\b(today|tonight|tomorrow|tmrw|tmr|this morning|this afternoon|this evening)\b"
)
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}[t ]\d{1,2}:\d{2}")


def _number(token: str) -> float:
    return float(token) if token[0].isdigit() else float(_NUMBER_WORDS[token])


def _parse_duration(text: str) -> timedelta | None:
    """'20 minutes', '1h30m', 'an hour and a half', '2 hours, 15 min' -> timedelta."""
    text = re.sub(r"\bhalf an? hour\b", "30 minutes", text)
    text = _AND_A_HALF.sub(lambda m: f"{_number(m['num']) + 0.5} {m['unit']}", text)
    total, pos, found = 0.0, 0, False
    while True:
        sep = _SEPARATOR.match(text, pos)  # all-optional pattern: always matches
        pos = sep.end() if sep else pos
        if pos >= len(text):
            break
        m = _DURATION_PART.match(text, pos)
        if not m:
            return None
        total += _number(m["num"]) * _UNIT_SECONDS[m["unit"]]
        pos, found = m.end(), True
    return timedelta(seconds=total) if found and total > 0 else None


def _parse_clock_time(text: str, now: datetime) -> datetime | None:
    """'at 5pm', '17:30', 'tomorrow at 9', 'tonight at 8', 'noon' -> datetime."""
    day = None
    m = _DAY_WORD.search(text)
    if m:
        day = {"tmrw": "tomorrow", "tmr": "tomorrow", "this evening": "tonight"}.get(m[1], m[1])
        text = text[: m.start()] + " " + text[m.end():]
    text = re.sub(r"\b(?:at|by|around|on|o'?clock)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if text in ("noon", "midday"):
        candidates = [(12, 0)]
    elif text == "midnight":
        candidates = [(0, 0)]
        if day in ("today", "tonight"):  # "midnight tonight" is the coming midnight
            day = None
    else:
        m = _CLOCK.fullmatch(text)
        if not m:
            return None
        hour, minute, ampm = int(m["h"]), int(m["m"] or 0), m["ampm"]
        if minute > 59:
            return None
        if ampm:
            if not 1 <= hour <= 12:
                return None
            hours = [hour % 12 + (12 if ampm == "pm" else 0)]
        elif hour > 23:
            return None
        elif hour == 0 or hour >= 13 or m["h"].startswith("0"):
            hours = [hour]  # unambiguous 24-hour clock ("17:30", "09:00")
        elif day == "tonight" and hour == 12:
            hours, day = [0], None  # "tonight at 12" is the coming midnight
        elif day in ("tonight", "this afternoon"):
            hours = [hour + 12 if hour < 12 else hour]
        elif day == "this morning":
            hours = [hour % 12]
        elif hour <= 5:
            hours = [hour + 12]  # a bare 1-5 means afternoon: nobody sets "at 3" for 3am
        elif day == "tomorrow":
            hours = [hour]  # "tomorrow at 9" = 9am
        else:
            hours = [hour, (hour + 12) % 24]  # "at 9": whichever 9 o'clock comes next
        candidates = [(h, minute) for h in hours]

    base = now.date() + timedelta(days=1 if day == "tomorrow" else 0)
    days = [base] if day else [base, base + timedelta(days=1)]  # no day word: today or tomorrow
    options = sorted(
        datetime(d.year, d.month, d.day, h, mi, tzinfo=now.tzinfo)
        for d in days
        for h, mi in candidates
    )
    future = [o for o in options if o > now]
    # An explicit "today at 9am" that already passed comes back in the past; the caller decides.
    return future[0] if future else options[-1]


def parse_when(text: str, now: datetime) -> datetime | None:
    """Parse a reminder time relative to `now`; None if it can't be understood.

    Handles "in 20 minutes", "in an hour", "in 1h30m", "at 5pm", "at 17:30",
    "at 9:15 am", "tomorrow at 9", "tomorrow 9am", "tonight at 8", "noon" and
    ISO-8601 datetimes. "at 5pm" after 5pm today means tomorrow at 5pm.
    """
    now = _aware(now)
    raw = (text or "").strip()
    if not raw:
        return None

    if _ISO.match(raw.lower()):
        try:
            dt = datetime.fromisoformat(raw.replace("z", "Z"))
        except ValueError:
            return None
        return dt.replace(tzinfo=now.tzinfo) if dt.tzinfo is None else dt.astimezone(now.tzinfo)

    s = raw.lower().replace("a.m.", "am").replace("p.m.", "pm")
    s = re.sub(r"\s+", " ", s).strip(" .!?")

    relative = re.sub(r"^(?:in|after|within)\s+", "", s)
    relative = re.sub(r"\s+(?:from now|later|time)$", "", relative)
    delta = _parse_duration(relative)
    if delta is not None:
        return now + delta
    return _parse_clock_time(s, now)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def humanize_delta(delta: timedelta) -> str:
    """timedelta(minutes=20) -> 'in 20 minutes'; past deltas -> '5 minutes ago'."""
    secs = round(delta.total_seconds())
    suffix_past = secs < 0
    secs = abs(secs)
    if secs < 60:
        text = _plural(secs, "second")
    else:
        mins = (secs + 30) // 60
        days, rem = divmod(mins, 1440)
        hours, minutes = divmod(rem, 60)
        parts = []
        if days:
            parts.append(_plural(days, "day"))
        if hours:
            parts.append(_plural(hours, "hour"))
        if minutes and not days:
            parts.append(_plural(minutes, "minute"))
        text = " ".join(parts)
    return f"{text} ago" if suffix_past else f"in {text}"


def format_due(due: datetime, now: datetime) -> str:
    """'14:35', 'tomorrow 09:00', 'Mon 09:00' or 'Sat 24 Oct 09:00' in now's timezone."""
    local = due.astimezone(now.tzinfo)
    clock = "%H:%M:%S" if abs((due - now).total_seconds()) < 120 and local.second else "%H:%M"
    days_ahead = (local.date() - now.date()).days
    if days_ahead == 0:
        return local.strftime(clock)
    if days_ahead == 1:
        return "tomorrow " + local.strftime(clock)
    if 1 < days_ahead < 7:
        return local.strftime(f"%a {clock}")
    fmt = f"%a %d %b {clock}" if local.year == now.year else f"%a %d %b %Y {clock}"
    return local.strftime(fmt)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class AmbiguousReminderError(ValueError):
    def __init__(self, query: str, matches: list[Reminder]) -> None:
        super().__init__(f"{len(matches)} reminders match '{query}'")
        self.matches = matches


_MATCH_STOP_WORDS = frozenset(
    {"the", "a", "an", "my", "to", "reminder", "reminders", "about", "for", "me"}
)


class ReminderStore:
    """Reminders persisted as JSON (atomic writes; safe to use from several threads)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else Path.home() / ".newgen" / "reminders.json"
        self._lock = threading.RLock()
        self._items: dict[str, Reminder] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            for raw in payload.get("reminders", []):
                r = Reminder.model_validate(raw)
                self._items[r.id] = r
        except Exception as e:
            bad = self.path.with_suffix(self.path.suffix + ".bad")
            logger.warning("Reminders file unreadable (%s); moving it to %s", e, bad)
            self._items.clear()
            try:
                os.replace(self.path, bad)
            except OSError:
                pass

    def _flush(self) -> None:
        payload = {"reminders": [r.model_dump(mode="json") for r in self._items.values()]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, text: str, due: datetime) -> Reminder:
        reminder = Reminder(text=text.strip(), due=due)
        with self._lock:
            while reminder.id in self._items:  # 8 hex chars: collisions are rare but possible
                reminder.id = uuid.uuid4().hex[:8]
            self._items[reminder.id] = reminder
            self._flush()
        logger.info("Reminder %s set for %s: %s", reminder.id, reminder.due.isoformat(),
                    reminder.text)
        return reminder

    def get(self, reminder_id: str) -> Reminder | None:
        with self._lock:
            return self._items.get((reminder_id or "").strip().lower())

    def find(self, query: str) -> list[Reminder]:
        """Pending reminders matching an id, a text substring, or all the query's words."""
        q = re.sub(r"\s+", " ", (query or "").strip().lower())
        if not q:
            return []
        with self._lock:
            pending = [r for r in self._items.values() if not r.done]
        by_id = [r for r in pending if r.id == q]
        if by_id:
            return by_id
        by_substring = [r for r in pending if q in r.text.lower()]
        if by_substring:
            return sorted(by_substring, key=lambda r: r.due)
        words = [w for w in re.findall(r"\w+", q) if w not in _MATCH_STOP_WORDS]
        if not words:
            return []
        hits = [r for r in pending if all(w in r.text.lower() for w in words)]
        return sorted(hits, key=lambda r: r.due)

    def cancel(self, query: str) -> Reminder | None:
        """Remove the one pending reminder matching `query` (id or words from its text).

        Returns None when nothing matches; raises AmbiguousReminderError when several do.
        """
        with self._lock:
            matches = self.find(query)
            if not matches:
                return None
            if len(matches) > 1:
                raise AmbiguousReminderError(query, matches)
            removed = self._items.pop(matches[0].id)
            self._flush()
        logger.info("Reminder %s cancelled", removed.id)
        return removed

    def mark_done(self, reminder_id: str) -> bool:
        with self._lock:
            r = self._items.get(reminder_id)
            if r is None or r.done:
                return False
            r.done = True
            self._flush()
            return True

    def due(self, now: datetime) -> list[Reminder]:
        """Pending reminders whose time has come, oldest first."""
        now = _aware(now)
        with self._lock:
            hits = [r for r in self._items.values() if not r.done and r.due <= now]
        return sorted(hits, key=lambda r: r.due)

    def list(self, include_done: bool = False) -> list[Reminder]:
        """Reminders sorted by due time; pending only unless include_done."""
        with self._lock:
            items = [r for r in self._items.values() if include_done or not r.done]
        return sorted(items, key=lambda r: r.due)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class ReminderTools:
    """remind.set / remind.list / remind.cancel handlers (sync, quick file I/O)."""

    def __init__(self, store: ReminderStore, clock: Clock | None = None) -> None:
        self.store = store
        self._clock = clock or local_now

    def _now(self) -> datetime:
        return _aware(self._clock())

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(
                name="remind.set",
                description=(
                    "Set a reminder that pops up at a given time, even after a restart "
                    "(target = what to remind about, value = when: 'in 20 minutes', 'in 1h30m', "
                    "'at 5pm', 'tomorrow at 9am', 'tonight at 8', or an ISO datetime like "
                    "2026-10-24T09:00)."
                ),
                risk_tier=RiskTier.LOW,
                inputs=["target", "value"],
                required_inputs=["target", "value"],
                expected_postcondition="reminder saved",
            ),
            ToolDescriptor(
                name="remind.list",
                description="List the pending reminders with their times and ids.",
                risk_tier=RiskTier.LOW,
                inputs=[],
                required_inputs=[],
                expected_postcondition="reminders listed",
            ),
            ToolDescriptor(
                name="remind.cancel",
                description=(
                    "Cancel a pending reminder (target = its id or words from the reminder)."
                ),
                risk_tier=RiskTier.LOW,
                inputs=["target"],
                required_inputs=["target"],
                expected_postcondition="reminder removed",
            ),
        ]

    def handlers(self) -> dict[str, Callable[..., ToolResult]]:
        return {
            "remind.set": self.set_reminder,
            "remind.list": self.list_reminders,
            "remind.cancel": self.cancel_reminder,
        }

    def _line(self, r: Reminder, now: datetime) -> str:
        return f"{format_due(r.due, now)} ({humanize_delta(r.due - now)}) — {r.text} [id {r.id}]"

    @staticmethod
    def _as_dict(r: Reminder) -> dict[str, Any]:
        return {"id": r.id, "text": r.text, "due": r.due.isoformat()}

    def set_reminder(self, target: str = "", value: str = "") -> ToolResult:
        text = re.sub(r"^(?:to|that)\s+", "", (target or "").strip(), flags=re.IGNORECASE).strip()
        when = (value or "").strip()
        if not text:
            raise ToolError("Nothing to remind about (target = what the reminder should say).")
        if not when:
            raise ToolError(
                "No time given. Ask the user when to remind them, e.g. 'in 20 minutes' or 'at 5pm'."
            )
        now = self._now()
        due = parse_when(when, now)
        if due is None:
            raise ToolError(
                f"Couldn't understand the time '{when}'. Ask the user for a specific time "
                "like 'in 20 minutes' or 'at 5pm'."
            )
        if due <= now:
            raise ToolError(
                f"{format_due(due, now)} is already in the past. Ask the user for a future time."
            )
        reminder = self.store.add(text, due)
        return ToolResult(
            kind=ResultKind.TEXT,
            title="Reminder set",
            text=(
                f"Reminder set for {format_due(due, now)} ({humanize_delta(due - now)}): "
                f"{reminder.text}"
            ),
            data=self._as_dict(reminder),
        )

    def list_reminders(self, target: str = "", value: str = "") -> ToolResult:
        now = self._now()
        pending = self.store.list()
        if not pending:
            return ToolResult(kind=ResultKind.TEXT, title="Reminders", text="No pending reminders.",
                              data={"reminders": []})
        lines = [f"{i}. {self._line(r, now)}" for i, r in enumerate(pending, 1)]
        return ToolResult(
            kind=ResultKind.TEXT,
            title=f"{len(pending)} reminder{'s' if len(pending) != 1 else ''}",
            text="\n".join(lines),
            data={"reminders": [self._as_dict(r) for r in pending]},
        )

    def cancel_reminder(self, target: str = "", value: str = "") -> ToolResult:
        query = (target or value or "").strip()
        if not query:
            raise ToolError("Which reminder? (target = its id or words from the reminder)")
        now = self._now()
        try:
            removed = self.store.cancel(query)
        except AmbiguousReminderError as e:
            options = "\n".join(f"- {self._line(r, now)}" for r in e.matches)
            raise ToolError(
                f"Several reminders match '{query}':\n{options}\n"
                "Call remind.cancel again with the id, or ask the user which one."
            ) from e
        if removed is None:
            raise ToolError(f"No pending reminder matches '{query}'. Use remind.list to see them.")
        return ToolResult(
            kind=ResultKind.TEXT,
            title="Reminder cancelled",
            text=f"Cancelled the reminder for {format_due(removed.due, now)}: {removed.text}",
            data=self._as_dict(removed),
        )


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class ReminderScheduler:
    """Fires `on_due` once for every reminder whose time has come.

    Reminders are marked done *before* `on_due` runs, so a failing callback or a
    crash mid-notification never re-fires the same reminder (at-most-once). A
    stopped scheduler can't be restarted; create a new one.
    """

    def __init__(
        self,
        store: ReminderStore,
        on_due: Callable[[Reminder], Awaitable[None]],
        interval: float = 5.0,
        clock: Clock | None = None,
    ) -> None:
        self.store = store
        self.on_due = on_due
        self.interval = interval
        self._clock = clock or local_now
        self._stopped = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None

    async def check(self) -> list[Reminder]:
        """Fire everything that is due now; returns the reminders fired."""
        fired: list[Reminder] = []
        for reminder in self.store.due(self._clock()):
            if not self.store.mark_done(reminder.id):
                continue  # cancelled or fired elsewhere in the meantime
            fired.append(reminder)
            try:
                result = self.on_due(reminder)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                logger.exception("Reminder callback failed for %s", reminder.id)
        return fired

    async def run(self) -> None:
        """Check every `interval` seconds until stop(). Due-while-closed reminders fire at once."""
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        logger.info("Reminder scheduler started (%d pending)", len(self.store.list()))
        while not self._stopped:
            try:
                await self.check()
            except Exception:
                logger.exception("Reminder check failed")
            if self._stopped:
                break
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self.interval)
            except TimeoutError:
                pass
        logger.info("Reminder scheduler stopped")

    def stop(self) -> None:
        """End the run() loop (safe to call from any thread)."""
        self._stopped = True
        loop, wake = self._loop, self._wake
        if loop is None or wake is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(wake.set)
        except RuntimeError:  # loop already shut down
            pass
