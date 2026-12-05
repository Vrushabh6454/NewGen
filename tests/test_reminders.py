"""Reminders: time parsing, persistence, tools and the due-reminder scheduler."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from newgen.core.contracts import RiskTier
from newgen.core.tool_registry import ToolError
from newgen.skills.reminders import (
    AmbiguousReminderError,
    Reminder,
    ReminderScheduler,
    ReminderStore,
    ReminderTools,
    humanize_delta,
    parse_when,
)

TZ = timezone(timedelta(hours=5, minutes=30))
NOW = datetime(2026, 10, 23, 14, 15, 0, tzinfo=TZ)  # Friday 14:15


def at(day_offset: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 10, 23 + day_offset, hour, minute, tzinfo=TZ)


class FakeClock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


@pytest.fixture
def store(tmp_path: Path) -> ReminderStore:
    return ReminderStore(path=tmp_path / "reminders.json")


# ---------------------------------------------------------------------------
# parse_when
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("in 20 minutes", NOW + timedelta(minutes=20)),
        ("in 2 hours", NOW + timedelta(hours=2)),
        ("in 30 seconds", NOW + timedelta(seconds=30)),
        ("in an hour", NOW + timedelta(hours=1)),
        ("in a minute", NOW + timedelta(minutes=1)),
        ("in 1h30m", NOW + timedelta(minutes=90)),
        ("in 90 min", NOW + timedelta(minutes=90)),
        ("in 1 hour and 15 minutes", NOW + timedelta(minutes=75)),
        ("in half an hour", NOW + timedelta(minutes=30)),
        ("in an hour and a half", NOW + timedelta(minutes=90)),
        ("20 mins from now", NOW + timedelta(minutes=20)),
        ("10 minutes", NOW + timedelta(minutes=10)),
        ("In 5 Minutes.", NOW + timedelta(minutes=5)),
        ("at 5pm", at(0, 17)),
        ("at 5 PM", at(0, 17)),
        ("5pm", at(0, 17)),
        ("at 17:30", at(0, 17, 30)),
        ("at 9:15 am", at(1, 9, 15)),  # 9:15 already passed today
        ("at 9:15 a.m.", at(1, 9, 15)),
        ("at 2pm", at(1, 14)),  # 14:00 already passed -> tomorrow
        ("at 3", at(0, 15)),  # bare 1-5 means afternoon
        ("at 9", at(0, 21)),  # next 9 o'clock after 14:15
        ("tomorrow at 9", at(1, 9)),
        ("tomorrow 9am", at(1, 9)),
        ("9am tomorrow", at(1, 9)),
        ("tomorrow at 5", at(1, 17)),
        ("tomorrow at 17:45", at(1, 17, 45)),
        ("tonight at 8", at(0, 20)),
        ("this evening at 7:30", at(0, 19, 30)),
        ("tonight at 12", at(1, 0)),
        ("at noon", at(1, 12)),
        ("midnight", at(1, 0)),
        ("5 o'clock", at(0, 17)),
        ("2026-10-24T09:00", at(1, 9)),
        ("2026-10-24 09:00:00", at(1, 9)),
        ("2026-10-24T03:30:00+00:00", at(1, 9)),
        ("2026-10-24T03:30:00Z", at(1, 9)),
    ],
)
def test_parse_when(phrase: str, expected: datetime) -> None:
    assert parse_when(phrase, NOW) == expected


@pytest.mark.parametrize(
    "phrase",
    ["", "   ", "soon", "whenever", "next week sometime", "in 20", "tomorrow", "in a bit",
     "2026-10-24", "25:00", "at 13pm", "at 9:75", "in -5 minutes"],
)
def test_parse_when_unparseable(phrase: str) -> None:
    assert parse_when(phrase, NOW) is None


def test_morning_clock_times_stay_today() -> None:
    morning = datetime(2026, 10, 23, 8, 0, tzinfo=TZ)
    assert parse_when("at 5pm", morning) == at(0, 17)
    assert parse_when("at 9", morning) == at(0, 9)
    assert parse_when("at 9:15 am", morning) == at(0, 9, 15)


def test_late_evening_bare_hour_rolls_to_tomorrow_morning() -> None:
    late = datetime(2026, 10, 23, 22, 0, tzinfo=TZ)
    assert parse_when("at 9", late) == at(1, 9)


def test_explicit_today_in_the_past_is_returned_as_is() -> None:
    assert parse_when("today at 9am", NOW) == at(0, 9)  # caller rejects past times


def test_results_are_timezone_aware_even_with_naive_now() -> None:
    naive = datetime(2026, 10, 23, 14, 15)
    result = parse_when("in 5 minutes", naive)
    assert result is not None and result.tzinfo is not None
    assert result.replace(tzinfo=None) == naive + timedelta(minutes=5)


def test_humanize_delta() -> None:
    assert humanize_delta(timedelta(minutes=20)) == "in 20 minutes"
    assert humanize_delta(timedelta(seconds=30)) == "in 30 seconds"
    assert humanize_delta(timedelta(hours=1, minutes=1)) == "in 1 hour 1 minute"
    assert humanize_delta(timedelta(days=2, hours=3, minutes=10)) == "in 2 days 3 hours"
    assert humanize_delta(timedelta(minutes=-5)) == "5 minutes ago"


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class TestStore:
    def test_round_trip(self, store: ReminderStore, tmp_path: Path) -> None:
        later = store.add("call mum", NOW + timedelta(hours=3))
        sooner = store.add("drink water", NOW + timedelta(minutes=20))
        assert len(sooner.id) == 8 and sooner.id != later.id

        reloaded = ReminderStore(path=tmp_path / "reminders.json")
        items = reloaded.list()
        assert [r.text for r in items] == ["drink water", "call mum"]  # sorted by due
        assert items[0].due == NOW + timedelta(minutes=20)
        assert items[0].due.tzinfo is not None and items[0].created.tzinfo is not None
        assert items[0].done is False

        raw = json.loads((tmp_path / "reminders.json").read_text(encoding="utf-8"))
        assert {r["text"] for r in raw["reminders"]} == {"drink water", "call mum"}
        assert not (tmp_path / "reminders.json.tmp").exists()

    def test_missing_file_is_empty(self, store: ReminderStore) -> None:
        assert store.list() == []
        assert not store.path.exists()  # nothing written until something is added

    def test_corrupt_file_is_set_aside(self, tmp_path: Path) -> None:
        path = tmp_path / "reminders.json"
        path.write_text("{not json", encoding="utf-8")
        assert ReminderStore(path=path).list() == []
        assert (tmp_path / "reminders.json.bad").exists()

    def test_mark_done_hides_from_list(self, store: ReminderStore) -> None:
        r = store.add("stretch", NOW)
        assert store.mark_done(r.id) is True
        assert store.mark_done(r.id) is False  # already done
        assert store.list() == []
        assert [x.id for x in store.list(include_done=True)] == [r.id]
        assert ReminderStore(path=store.path).list(include_done=True)[0].done is True

    def test_due(self, store: ReminderStore) -> None:
        past = store.add("overdue", NOW - timedelta(hours=1))
        exact = store.add("right now", NOW)
        store.add("later", NOW + timedelta(minutes=1))
        done = store.add("already fired", NOW - timedelta(hours=2))
        store.mark_done(done.id)
        assert [r.id for r in store.due(NOW)] == [past.id, exact.id]

    def test_cancel_by_id_substring_and_words(self, store: ReminderStore) -> None:
        a = store.add("drink a glass of water", NOW + timedelta(minutes=5))
        b = store.add("call the dentist", NOW + timedelta(minutes=10))
        c = store.add("submit the tax form", NOW + timedelta(minutes=15))

        assert store.cancel(a.id.upper()) == a
        assert store.cancel("Dentist") == b
        assert store.cancel("tax form reminder") == c  # all words present, extra filler ignored
        assert store.list() == []
        assert ReminderStore(path=store.path).list() == []

    def test_cancel_no_match_or_ambiguous(self, store: ReminderStore) -> None:
        store.add("water the plants", NOW + timedelta(minutes=5))
        store.add("drink water", NOW + timedelta(minutes=10))
        assert store.cancel("feed the cat") is None
        with pytest.raises(AmbiguousReminderError) as exc:
            store.cancel("water")
        assert [r.text for r in exc.value.matches] == ["water the plants", "drink water"]
        assert len(store.list()) == 2

    def test_naive_due_is_made_aware(self) -> None:
        r = Reminder(text="x", due=datetime(2026, 10, 23, 15, 0))
        assert r.due.tzinfo is not None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@pytest.fixture
def tools(store: ReminderStore) -> ReminderTools:
    return ReminderTools(store, clock=lambda: NOW)


class TestTools:
    def test_descriptors(self, tools: ReminderTools) -> None:
        descs = {d.name: d for d in tools.get_tool_descriptors()}
        assert set(descs) == {"remind.set", "remind.list", "remind.cancel"}
        assert all(d.risk_tier == RiskTier.LOW for d in descs.values())
        assert descs["remind.set"].required_inputs == ["target", "value"]
        assert descs["remind.list"].inputs == []
        assert descs["remind.cancel"].required_inputs == ["target"]
        assert set(tools.handlers()) == set(descs)

    def test_set(self, tools: ReminderTools, store: ReminderStore) -> None:
        result = tools.set_reminder("drink water", "in 20 minutes")
        assert result.text == "Reminder set for 14:35 (in 20 minutes): drink water"
        [saved] = store.list()
        assert saved.text == "drink water" and saved.due == NOW + timedelta(minutes=20)
        assert result.data == {"id": saved.id, "text": "drink water", "due": saved.due.isoformat()}

    def test_set_tomorrow_and_strips_leading_to(self, tools: ReminderTools) -> None:
        result = tools.set_reminder("to call mum", "tomorrow at 9am")
        assert result.text == "Reminder set for tomorrow 09:00 (in 18 hours 45 minutes): call mum"

    def test_set_bad_time(self, tools: ReminderTools, store: ReminderStore) -> None:
        with pytest.raises(ToolError) as exc:
            tools.set_reminder("drink water", "whenever")
        assert str(exc.value) == (
            "Couldn't understand the time 'whenever'. Ask the user for a specific time "
            "like 'in 20 minutes' or 'at 5pm'."
        )
        assert store.list() == []

    def test_set_past_time(self, tools: ReminderTools) -> None:
        with pytest.raises(ToolError, match="already in the past"):
            tools.set_reminder("stand up", "today at 9am")

    def test_set_missing_parts(self, tools: ReminderTools) -> None:
        with pytest.raises(ToolError, match="No time given"):
            tools.set_reminder("drink water", "")
        with pytest.raises(ToolError, match="Nothing to remind"):
            tools.set_reminder("", "in 5 minutes")

    def test_list(self, tools: ReminderTools) -> None:
        assert tools.list_reminders().text == "No pending reminders."
        tools.set_reminder("call mum", "at 5pm")
        water = tools.set_reminder("drink water", "in 20 minutes")
        result = tools.list_reminders()
        lines = result.text.splitlines()
        assert lines[0] == f"1. 14:35 (in 20 minutes) — drink water [id {water.data['id']}]"
        assert lines[1].startswith("2. 17:00 (in 2 hours 45 minutes) — call mum [id ")
        assert result.title == "2 reminders"
        assert [r["text"] for r in result.data["reminders"]] == ["drink water", "call mum"]

    def test_cancel(self, tools: ReminderTools, store: ReminderStore) -> None:
        tools.set_reminder("water the plants", "in 1 hour")
        tools.set_reminder("drink water", "in 20 minutes")

        with pytest.raises(ToolError, match="Several reminders match 'water'") as exc:
            tools.cancel_reminder("water")
        assert "[id " in str(exc.value)

        result = tools.cancel_reminder("plants")
        assert result.text == "Cancelled the reminder for 15:15: water the plants"
        assert [r.text for r in store.list()] == ["drink water"]

        with pytest.raises(ToolError, match="No pending reminder matches 'plants'"):
            tools.cancel_reminder("plants")


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class TestScheduler:
    async def test_fires_due_reminders_exactly_once(self, store: ReminderStore) -> None:
        clock = FakeClock(NOW)
        fired: list[str] = []

        async def on_due(r: Reminder) -> None:
            fired.append(r.text)

        store.add("first", NOW + timedelta(minutes=1))
        store.add("second", NOW + timedelta(minutes=10))
        scheduler = ReminderScheduler(store, on_due, clock=clock)

        assert await scheduler.check() == []
        clock.advance(minutes=2)
        assert [r.text for r in await scheduler.check()] == ["first"]
        assert await scheduler.check() == []
        clock.advance(minutes=10)
        await scheduler.check()
        await scheduler.check()
        assert fired == ["first", "second"]
        assert store.list() == []
        assert all(r.done for r in ReminderStore(path=store.path).list(include_done=True))

    async def test_reminders_due_while_closed_fire_on_first_check(self, tmp_path: Path) -> None:
        path = tmp_path / "reminders.json"
        ReminderStore(path=path).add("missed while closed", NOW - timedelta(hours=2))

        fired: list[Reminder] = []

        async def on_due(r: Reminder) -> None:
            fired.append(r)

        scheduler = ReminderScheduler(ReminderStore(path=path), on_due, clock=FakeClock(NOW))
        await scheduler.check()
        assert [r.text for r in fired] == ["missed while closed"]

    async def test_cancelled_reminder_never_fires(self, store: ReminderStore) -> None:
        fired: list[str] = []

        async def on_due(r: Reminder) -> None:
            fired.append(r.text)

        store.add("never mind", NOW + timedelta(minutes=1))
        store.cancel("never mind")
        clock = FakeClock(NOW + timedelta(minutes=5))
        await ReminderScheduler(store, on_due, clock=clock).check()
        assert fired == []

    async def test_failing_callback_does_not_refire_or_block_others(self, store: ReminderStore) -> None:
        fired: list[str] = []

        async def on_due(r: Reminder) -> None:
            fired.append(r.text)
            if r.text == "boom":
                raise RuntimeError("notification failed")

        store.add("boom", NOW - timedelta(minutes=2))
        store.add("fine", NOW - timedelta(minutes=1))
        scheduler = ReminderScheduler(store, on_due, clock=FakeClock(NOW))
        await scheduler.check()
        await scheduler.check()
        assert fired == ["boom", "fine"]

    async def test_run_loop_and_stop(self, store: ReminderStore) -> None:
        clock = FakeClock(NOW)
        got_one = asyncio.Event()
        fired: list[str] = []

        async def on_due(r: Reminder) -> None:
            fired.append(r.text)
            got_one.set()

        store.add("tea is ready", NOW + timedelta(minutes=3))
        scheduler = ReminderScheduler(store, on_due, interval=0.01, clock=clock)
        task = asyncio.create_task(scheduler.run())
        await asyncio.sleep(0.05)
        assert fired == []  # not due yet
        clock.advance(minutes=5)
        await asyncio.wait_for(got_one.wait(), timeout=2)
        scheduler.stop()
        await asyncio.wait_for(task, timeout=2)
        assert fired == ["tea is ready"]

    async def test_stop_wakes_a_long_sleep(self, store: ReminderStore) -> None:
        async def on_due(r: Reminder) -> None:
            pass

        scheduler = ReminderScheduler(store, on_due, interval=3600, clock=FakeClock(NOW))
        task = asyncio.create_task(scheduler.run())
        await asyncio.sleep(0.02)
        scheduler.stop()
        await asyncio.wait_for(task, timeout=2)  # doesn't wait out the hour

    async def test_stop_before_run(self, store: ReminderStore) -> None:
        async def on_due(r: Reminder) -> None:
            pass

        scheduler = ReminderScheduler(store, on_due, interval=3600)
        scheduler.stop()
        await asyncio.wait_for(scheduler.run(), timeout=2)
