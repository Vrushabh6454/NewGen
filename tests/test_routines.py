"""Routines: persistence, matching, recording and replay steps."""

from __future__ import annotations

import json

import pytest

from newgen.core.contracts import PlanStep
from newgen.skills import Routine, RoutineRecorder, RoutineStore, from_plan, to_plan_steps

STEPS = [
    {"action": "app.launch", "target": "Notepad", "value": "", "expect": "Notepad open"},
    {"action": "respond", "target": "done", "value": "", "expect": ""},
    {"action": "file.write", "target": "notes.txt", "value": "hi", "expect": "file created"},
]


@pytest.fixture
def store(tmp_path):
    return RoutineStore(path=tmp_path / "routines.json")


class TestRoutineModel:
    def test_steps_drop_non_tool_actions_and_normalise_keys(self):
        r = Routine(name="Morning", steps=STEPS + [{"action": "verify"}, {"action": "ask_user", "target": "?"}])
        assert [s["action"] for s in r.steps] == ["app.launch", "file.write"]
        assert set(r.steps[0]) == {"action", "target", "value", "expect"}
        assert r.run_count == 0 and r.last_run is None and r.created_at is not None

    def test_name_validation(self):
        with pytest.raises(ValueError):
            Routine(name="   ")
        with pytest.raises(ValueError):
            Routine(name="x" * 41)
        assert Routine(name="  'Daily  standup'. ").name == "Daily standup"

    def test_phrases_are_normalised(self):
        r = Routine(name="x", phrases=["  Good Morning!", "good morning", "Start My Day"])
        assert r.phrases == ["good morning", "start my day"]

    def test_from_plan_accepts_plan_steps_and_dicts(self):
        plan_steps = [PlanStep(step=i + 1, **s) for i, s in enumerate(STEPS)]
        r = from_plan("setup", plan_steps, phrases=["Set Up"])
        assert len(r.steps) == 2 and r.phrases == ["set up"]
        assert r.steps[1] == {"action": "file.write", "target": "notes.txt", "value": "hi", "expect": "file created"}
        r2 = from_plan("setup2", STEPS)
        assert r2.steps == r.steps

    def test_to_plan_steps_returns_copies_with_only_plan_keys(self):
        r = Routine(name="x", steps=STEPS)
        steps = to_plan_steps(r)
        assert steps == [s for s in STEPS if s["action"] != "respond"]
        steps[0]["target"] = "changed"
        assert r.steps[0]["target"] == "Notepad"
        # Deterministic replay: every dict builds a PlanStep without an LLM
        built = [PlanStep(step=i + 1, **s) for i, s in enumerate(steps)]
        assert built[0].action == "app.launch"
        assert RoutineStore.to_plan_steps(r) == to_plan_steps(r)


class TestRoutineStore:
    def test_save_get_list_delete_roundtrip(self, store, tmp_path):
        r = store.save(Routine(name="Morning Setup", steps=STEPS, phrases=["good morning"]))
        assert store.get("morning setup") is r
        assert store.get("MORNING SETUP") is not None
        assert [x.name for x in store.list()] == ["Morning Setup"]

        raw = json.loads((tmp_path / "routines.json").read_text(encoding="utf-8"))
        assert raw["routines"][0]["name"] == "Morning Setup"

        reloaded = RoutineStore(path=tmp_path / "routines.json")
        got = reloaded.get("Morning Setup")
        assert got is not None
        assert got.steps == r.steps and got.phrases == ["good morning"]
        assert got.created_at == r.created_at

        assert reloaded.delete("morning setup") is True
        assert reloaded.delete("morning setup") is False
        assert reloaded.list() == []
        assert RoutineStore(path=tmp_path / "routines.json").list() == []

    def test_save_overwrites_same_name_case_insensitively(self, store):
        store.save(Routine(name="Build", steps=STEPS[:1]))
        store.save(Routine(name="build", steps=STEPS))
        assert len(store) == 1 and len(store.get("BUILD").steps) == 2

    def test_missing_file_is_fine_and_not_created_until_save(self, tmp_path):
        path = tmp_path / "nested" / "routines.json"
        s = RoutineStore(path=path)
        assert s.list() == [] and not path.exists()
        s.save(Routine(name="a", steps=STEPS))
        assert path.exists()

    def test_corrupt_file_is_ignored(self, tmp_path):
        path = tmp_path / "routines.json"
        path.write_text("{not json", encoding="utf-8")
        assert RoutineStore(path=path).list() == []

    def test_from_plan_method_and_mark_run(self, store):
        r = store.from_plan("deploy", [PlanStep(step=1, action="terminal.run", target="pytest")])
        store.save(r)
        updated = store.mark_run("deploy")
        assert updated.run_count == 1 and updated.last_run is not None
        assert RoutineStore(path=store.path).get("deploy").run_count == 1
        assert store.mark_run("nope") is None

    def test_mutating_counters_then_save_persists(self, store):
        r = store.save(Routine(name="x", steps=STEPS))
        r.run_count += 3
        store.save(r)
        assert RoutineStore(path=store.path).get("x").run_count == 3


class TestMatch:
    @pytest.fixture
    def filled(self, store):
        store.save(Routine(name="Morning Setup", steps=STEPS, phrases=["good morning", "start my day"]))
        store.save(Routine(name="Deploy", steps=STEPS[:1]))
        return store

    @pytest.mark.parametrize("text", [
        "run morning setup", "Run Morning Setup", "start morning setup", "do morning setup",
        "run the morning setup routine", "play my morning setup", "morning setup", "Morning Setup!",
        "good morning", "Good Morning!", "start my day", "run morning setuo", "mornng setup",
        "run routine morning setup",
    ])
    def test_matches(self, filled, text):
        r = filled.match(text)
        assert r is not None and r.name == "Morning Setup", text

    @pytest.mark.parametrize("text", [
        "", "   ", "open chrome", "run tests", "create hello.txt in the sandbox", "good evening",
        "what is the weather", "deploy the app to production", "morning",
    ])
    def test_no_match(self, filled, text):
        assert filled.match(text) is None, text

    def test_exact_beats_fuzzy_and_empty_store_is_none(self, store):
        assert store.match("run anything") is None
        store.save(Routine(name="build", steps=STEPS))
        store.save(Routine(name="builds", steps=STEPS))
        assert store.match("run builds").name == "builds"
        assert store.match("build").name == "build"


class TestRecorder:
    def test_lifecycle_skips_non_tool_steps(self):
        rec = RoutineRecorder()
        assert not rec.is_recording
        assert rec.add_steps(STEPS) == 0  # ignored while not recording

        rec.start("  Weekly Report ")
        assert rec.is_recording and rec.name == "Weekly Report"
        assert rec.add_steps([PlanStep(step=i + 1, **s) for i, s in enumerate(STEPS)]) == 2
        assert rec.add_steps([{"action": "respond", "target": "x"}, {"action": "verify"}]) == 0
        assert rec.add_steps([{"action": "terminal.run", "target": "dir"}]) == 1

        routine = rec.stop()
        assert not rec.is_recording and rec.steps == []
        assert routine.name == "Weekly Report"
        assert [s["action"] for s in routine.steps] == ["app.launch", "file.write", "terminal.run"]

    def test_stop_without_start_raises_and_restart_resets(self):
        rec = RoutineRecorder()
        with pytest.raises(RuntimeError):
            rec.stop()
        rec.start("a")
        rec.add_steps(STEPS)
        rec.start("b")  # restarting clears collected steps
        assert rec.steps == []
        rec.cancel()
        assert not rec.is_recording

    def test_invalid_name_rejected(self):
        with pytest.raises(ValueError):
            RoutineRecorder().start("")

    def test_recorded_routine_roundtrips_through_store(self, tmp_path):
        rec = RoutineRecorder()
        rec.start("combo")
        rec.add_steps(STEPS)
        routine = rec.stop()
        store = RoutineStore(path=tmp_path / "r.json")
        store.save(routine)
        assert store.match("run combo").steps == to_plan_steps(routine)
