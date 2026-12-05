"""Routines — named, replayable sequences of tool steps.

A routine is saved from a finished plan ("save that as morning setup") or
recorded across several tasks ("record routine X" ... "stop recording").
Replaying is deterministic: the stored steps are fed straight to the executor,
no LLM involved. Persisted as JSON at ~/.newgen/routines.json.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field, field_validator

from newgen.core.contracts import PlanStep

logger = logging.getLogger(__name__)

NAME_MIN, NAME_MAX = 1, 40
FUZZY_THRESHOLD = 0.85

# Steps that are not tool calls and therefore never belong in a routine.
NON_TOOL_ACTIONS = frozenset({"respond", "verify", "ask_user", "question", "noop", ""})

_STEP_KEYS = ("action", "target", "value", "expect")
_RUN_PREFIX = re.compile(
    r"^(?:run|start|do|play|execute|launch|replay)\s+(?:the\s+|my\s+)?(?:routine\s+)?(.+?)(?:\s+routine)?$"
)


def _norm(text: str) -> str:
    text = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", text).strip()


def _step_dict(step: PlanStep | dict[str, Any]) -> dict[str, str]:
    raw = step.model_dump() if isinstance(step, PlanStep) else dict(step)
    return {k: str(raw.get(k, "") or "") for k in _STEP_KEYS}


def is_tool_step(step: PlanStep | dict[str, Any]) -> bool:
    action = step.action if isinstance(step, PlanStep) else str(step.get("action", "") or "")
    return action.strip().lower() not in NON_TOOL_ACTIONS


def validate_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", (name or "").strip().strip("\"'."))
    if not (NAME_MIN <= len(cleaned) <= NAME_MAX):
        raise ValueError(f"Routine name must be {NAME_MIN}-{NAME_MAX} characters, got {len(cleaned)}.")
    return cleaned


class Routine(BaseModel):
    """A saved sequence of tool steps."""

    name: str
    phrases: list[str] = Field(default_factory=list, description="Lowercase trigger phrases")
    steps: list[dict[str, str]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    run_count: int = 0
    last_run: datetime | None = None

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        return validate_name(v)

    @field_validator("phrases", mode="before")
    @classmethod
    def _norm_phrases(cls, v: Any) -> list[str]:
        if not v:
            return []
        out: list[str] = []
        for p in v:
            n = _norm(str(p))
            if n and n not in out:
                out.append(n)
        return out

    @field_validator("steps", mode="before")
    @classmethod
    def _norm_steps(cls, v: Any) -> list[dict[str, str]]:
        return [_step_dict(s) for s in (v or []) if is_tool_step(s)]

    @property
    def key(self) -> str:
        return self.name.lower()


def to_plan_steps(routine: Routine) -> list[dict[str, str]]:
    """Fresh copies of the steps as `{action, target, value, expect}` dicts."""
    return [dict(s) for s in routine.steps]


def from_plan(
    name: str,
    steps: Iterable[PlanStep | dict[str, Any]],
    phrases: list[str] | None = None,
) -> Routine:
    """Build a routine from plan steps, dropping respond/verify/ask_user."""
    return Routine(name=name, steps=list(steps), phrases=list(phrases or []))


class RoutineStore:
    """JSON-backed routine collection (thread-safe)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else Path.home() / ".newgen" / "routines.json"
        self._items: dict[str, Routine] = {}
        self._lock = threading.RLock()
        self._load()

    # ------------------------------------------------------------ persistence

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("routines", []) if isinstance(raw, dict) else raw
            for item in items:
                try:
                    r = Routine.model_validate(item)
                    self._items[r.key] = r
                except Exception as e:
                    label = item.get("name") if isinstance(item, dict) else item
                    logger.warning("Skipping invalid routine %r: %s", label, e)
        except Exception as e:
            logger.warning("Could not read routines from %s: %s", self.path, e)

    def _flush(self) -> None:
        payload = {
            "version": 1,
            "routines": [r.model_dump(mode="json") for r in self._items.values()],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ CRUD

    def save(self, routine: Routine) -> Routine:
        with self._lock:
            self._items[routine.key] = routine
            self._flush()
        logger.info("Routine saved: %s (%d steps)", routine.name, len(routine.steps))
        return routine

    def get(self, name: str) -> Routine | None:
        key = (name or "").strip().strip("\"'.").lower()
        if not key:
            return None
        with self._lock:
            return self._items.get(key)

    def delete(self, name: str) -> bool:
        key = (name or "").strip().strip("\"'.").lower()
        with self._lock:
            removed = self._items.pop(key, None)
            if removed is not None:
                self._flush()
            return removed is not None

    def list(self) -> list[Routine]:
        with self._lock:
            return sorted(self._items.values(), key=lambda r: r.key)

    def __len__(self) -> int:
        return len(self._items)

    def mark_run(self, name: str) -> Routine | None:
        with self._lock:
            r = self.get(name)
            if r is None:
                return None
            r.run_count += 1
            r.last_run = datetime.now(timezone.utc)
            self._flush()
            return r

    # --------------------------------------------------------------- helpers

    def from_plan(
        self,
        name: str,
        steps: Iterable[PlanStep | dict[str, Any]],
        phrases: list[str] | None = None,
    ) -> Routine:
        return from_plan(name, steps, phrases)

    @staticmethod
    def to_plan_steps(routine: Routine) -> list[dict[str, str]]:
        return to_plan_steps(routine)

    # --------------------------------------------------------------- matching

    def match(self, text: str) -> Routine | None:
        """Find the routine a command refers to.

        Matches "run/start/do <name>", the bare name, or any trigger phrase;
        case-insensitive, with difflib fuzziness (ratio >= 0.85).
        """
        norm = _norm(text)
        with self._lock:
            routines = list(self._items.values())
        if not norm or not routines:
            return None

        candidates = [norm]
        m = _RUN_PREFIX.match(norm)
        if m:
            candidates.append(m.group(1).strip())

        best: Routine | None = None
        best_ratio = 0.0
        for routine in routines:
            keys = [routine.key] + list(routine.phrases)
            for cand in candidates:
                for key in keys:
                    if cand == key:
                        return routine
                    ratio = difflib.SequenceMatcher(None, cand, key).ratio()
                    if ratio >= FUZZY_THRESHOLD and ratio > best_ratio:
                        best, best_ratio = routine, ratio
        return best


class RoutineRecorder:
    """Collects tool steps from tasks finished while recording."""

    def __init__(self) -> None:
        self._name: str | None = None
        self._steps: list[dict[str, str]] = []
        self._lock = threading.Lock()

    @property
    def is_recording(self) -> bool:
        return self._name is not None

    @property
    def name(self) -> str | None:
        return self._name

    @property
    def steps(self) -> list[dict[str, str]]:
        return [dict(s) for s in self._steps]

    def start(self, name: str) -> None:
        cleaned = validate_name(name)
        with self._lock:
            self._name = cleaned
            self._steps = []
        logger.info("Recording routine '%s'", cleaned)

    def add_steps(self, steps: Iterable[PlanStep | dict[str, Any]]) -> int:
        """Append the tool steps of a completed task; returns how many were kept."""
        if not self.is_recording:
            return 0
        kept = [_step_dict(s) for s in steps if is_tool_step(s)]
        with self._lock:
            self._steps.extend(kept)
        return len(kept)

    def cancel(self) -> None:
        with self._lock:
            self._name, self._steps = None, []

    def stop(self) -> Routine:
        with self._lock:
            if self._name is None:
                raise RuntimeError("Not recording a routine.")
            routine = Routine(name=self._name, steps=self._steps)
            self._name, self._steps = None, []
        logger.info("Recorded routine '%s' with %d steps", routine.name, len(routine.steps))
        return routine
