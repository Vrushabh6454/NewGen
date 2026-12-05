"""The tasks NewGen is working on: one in front, up to two in the background.

Only the front job drives the notch (steps, cards, the reply, approvals). Background jobs keep
running; their progress is recorded here, they never show an approval card or a question over
the front task, and they wait ("needs you") until the user opens them.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import dataclass, field
from typing import Any

MAX_BACKGROUND = 2
SLOW_SECONDS = 20.0

_ids = itertools.count(1)


@dataclass
class Job:
    text: str
    id: str = field(default_factory=lambda: f"j{next(_ids)}")
    task_id: str = ""
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None
    status: str = "running"            # running | needs_you | done | failed | cancelled
    steps: int = 0
    step: str = ""                     # what it's doing now, e.g. "browser_click → Search"
    waiting: str = ""                  # "" | "approval" | "question"
    question: str = ""
    result: str = ""
    cards: list[str] = field(default_factory=list)  # result cards (JSON) seen while in the background
    offered: bool = False              # the "keep waiting / do something else" offer was shown
    quick: bool = False                # a writing action on selected text: offer "Replace selection"
    atask: asyncio.Task[Any] | None = None
    opened: asyncio.Event = field(default_factory=asyncio.Event)  # set when the user brings it to the front

    @property
    def title(self) -> str:
        text = " ".join(self.text.split())
        return text if len(text) <= 48 else text[:47].rstrip() + "…"

    @property
    def active(self) -> bool:
        return self.status in ("running", "needs_you")

    def elapsed(self) -> float:
        return (self.finished or time.monotonic()) - self.started

    def to_dict(self, foreground: bool) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "status": self.status, "steps": self.steps,
                "step": self.step, "waiting": self.waiting, "question": self.question,
                "elapsed": round(self.elapsed(), 1), "foreground": foreground}


class JobBoard:
    def __init__(self, keep_finished: int = 5) -> None:
        self.jobs: list[Job] = []
        self.front: Job | None = None
        self._keep = keep_finished

    def add(self, text: str) -> Job:
        job = Job(text=text)
        self.jobs.append(job)
        self._trim()
        return job

    def by_task(self, task_id: str | None) -> Job | None:
        if not task_id:
            return None
        return next((j for j in self.jobs if j.task_id == task_id), None)

    def get(self, job_id: str) -> Job | None:
        return next((j for j in self.jobs if j.id == job_id), None)

    def assign_task(self, task_id: str) -> Job | None:
        """Fallback when the kernel can't report the task directly: the oldest job without one."""
        job = next((j for j in self.jobs if not j.task_id and j.active), None)
        if job is not None:
            job.task_id = task_id
        return job

    def background(self) -> list[Job]:
        return [j for j in self.jobs if j is not self.front and j.active]

    def can_background(self) -> bool:
        return len(self.background()) < MAX_BACKGROUND

    def needs_you(self) -> list[Job]:
        return [j for j in self.background() if j.status == "needs_you"]

    def visible(self) -> list[Job]:
        """Active jobs first (front one first), then the most recent finished ones."""
        active = sorted((j for j in self.jobs if j.active), key=lambda j: (j is not self.front, j.started))
        done = [j for j in reversed(self.jobs) if not j.active][: self._keep]
        return active + done

    def to_list(self) -> list[dict[str, Any]]:
        return [j.to_dict(j is self.front) for j in self.visible()]

    def summary(self) -> dict[str, int]:
        bg = self.background()
        return {"running": len(bg), "needs_you": sum(1 for j in bg if j.status == "needs_you")}

    def _trim(self) -> None:
        finished = [j for j in self.jobs if not j.active]
        for j in finished[: max(0, len(finished) - self._keep)]:
            self.jobs.remove(j)
