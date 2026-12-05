"""Several tasks: the slow-task offer, background jobs, their approvals and questions, the tasks panel."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from newgen.core.contracts import ConfirmationRequest, TaskStatus
from newgen.events.event_bus import Event, EventType
from newgen.experience.desktop import jobs as jobs_mod
from newgen.experience.desktop.jobs import MAX_BACKGROUND, JobBoard
from tests.test_bridge import FakeKernel, FakeTask, bridge, settle  # noqa: F401 (fixture)


@pytest.fixture(autouse=True)
def quick_offer(monkeypatch):
    monkeypatch.setattr(jobs_mod, "SLOW_SECONDS", 0.05)


async def wait_for(cond, timeout: float = 2.0) -> None:
    end = asyncio.get_event_loop().time() + timeout
    while not cond() and asyncio.get_event_loop().time() < end:
        await asyncio.sleep(0.01)
    assert cond(), "condition not met in time"


def offer_shown(b) -> bool:
    return any(btn.get("action") == "job_background" for btn in (b.states[-1].get("buttons") or []))


# ------------------------------------------------------------------ the board


def test_board_limits_and_order():
    board = JobBoard(keep_finished=2)
    a, b, c = board.add("a"), board.add("b"), board.add("c")
    board.front = c
    assert board.background() == [a, b] and not board.can_background() and MAX_BACKGROUND == 2
    a.status = "done"
    assert board.can_background()
    assert [j["title"] for j in board.to_list()] == ["c", "b", "a"]  # front first, finished last
    assert board.to_list()[0]["foreground"] is True
    for i in range(4):
        board.add(f"x{i}").status = "done"
    board.add("y")  # adding trims the old finished ones
    assert sum(1 for j in board.jobs if not j.active) == 2


# ------------------------------------------------------------------ the offer


@pytest.mark.asyncio
async def test_slow_task_offer_then_background_then_new_task(bridge):
    b, kernel, _ = bridge
    chunks: list[str] = []
    b.responseChunk.connect(chunks.append)
    kernel.delay = 0.4
    b.submitCommand("open youtube and search trailers")
    await wait_for(lambda: offer_shown(b))
    assert "Still working on “open youtube and search trailers”" in b.states[-1]["headline"]

    b.handleAction("job_background")
    assert b.states[-1]["state"] == "activated" and "continues in the background" in b.states[-1]["headline"]
    assert not b._busy()
    jobs = json.loads(b.getJobs())
    assert jobs["running"] == 1 and jobs["jobs"][0]["foreground"] is False

    kernel.delay = 0.0
    b.submitCommand("what time is it")  # starts right away: nothing is in front
    await wait_for(lambda: len(kernel.calls) == 2 and not b._busy())
    await wait_for(lambda: any(t["title"].startswith("Done: open youtube") for t in b.toasts))
    assert all(c in "".join(chunks) for c in ("Hi",))  # the front task's reply streamed...
    assert "".join(chunks).count("Hi") == 1          # ...the background one's didn't
    statuses = {j["title"]: j["status"] for j in json.loads(b.getJobs())["jobs"]}
    assert statuses == {"open youtube and search trailers": "done", "what time is it": "done"}


@pytest.mark.asyncio
async def test_wait_keeps_it_in_front(bridge):
    b, kernel, _ = bridge
    kernel.delay = 0.3
    b.submitCommand("slow thing")
    await wait_for(lambda: offer_shown(b))
    b.handleAction("job_wait")
    assert not offer_shown(b) and b.states[-1]["state"] == "executing"
    await settle(b)
    assert b.states[-1]["state"] == "completed"


# ------------------------------------------------------------------ background approvals


@pytest.mark.asyncio
async def test_background_approval_waits_until_opened(bridge):
    b, kernel, _ = bridge
    kernel.delay = 0.6
    b.submitCommand("sign me up on the form")
    await wait_for(lambda: offer_shown(b))
    b.handleAction("job_background")
    job = b._jobs.jobs[0]
    await wait_for(lambda: bool(job.task_id))

    request = ConfirmationRequest(action="browser.submit", target="e7", details={"task_id": job.task_id})
    pending = asyncio.create_task(b.request_confirmation(request))
    await wait_for(lambda: job.status == "needs_you")
    assert all(s["state"] != "confirmation" for s in b.states)  # no card over the front
    assert json.loads(b.getJobs())["needs_you"] == 1
    assert any("needs your approval" in t["title"] for t in b.toasts)

    b.handleAction(f"job_open:{job.id}")
    await wait_for(lambda: b.states[-1]["state"] == "confirmation")
    b.handleAction("confirm")
    assert (await pending).allowed is True
    assert job.status == "running"


@pytest.mark.asyncio
async def test_cancelled_background_approval_is_denied(bridge):
    b, kernel, _ = bridge
    kernel.delay = 0.6
    b.submitCommand("delete my account")
    await wait_for(lambda: offer_shown(b))
    b.handleAction("job_background")
    job = b._jobs.jobs[0]
    await wait_for(lambda: bool(job.task_id))
    pending = asyncio.create_task(b.request_confirmation(
        ConfirmationRequest(action="browser.click", details={"task_id": job.task_id})))
    await wait_for(lambda: job.status == "needs_you")
    b.handleAction(f"job_cancel:{job.id}")
    assert (await pending).allowed is False and job.status == "cancelled"


# ------------------------------------------------------------------ background questions


class AskingKernel(FakeKernel):
    """Reports its task directly (on_task) and asks a question after a delay."""

    def __init__(self) -> None:
        super().__init__()
        self.agent_loop = FakeLoop()

    async def process_stream(self, text: str, context_text: str | None = None, on_task: Any = None):
        self.calls.append((text, context_text))
        if self.agent_loop.answering:
            self.agent_loop.answering = False
            for word in "Saved it there.".split(" "):
                yield word + " "
            return
        task = FakeTask(text).state
        task.update_status(TaskStatus.RUNNING)
        self.tasks[task.id] = task
        if on_task:
            on_task(task)
        await self._event_bus.publish(Event(type=EventType.TOOL_EXECUTING,
                                            data={"action": "file.write", "target": "x", "task_id": task.id}))
        await asyncio.sleep(self.delay)
        self.agent_loop.has_pending = True
        self.has_pending_question = True
        yield "[QUESTION] Where should I save it?"


class FakeLoop:
    def __init__(self) -> None:
        self.has_pending = False
        self.parked: list[str] = []
        self.answering = False

    def park_pending(self) -> None:
        self.has_pending = False
        self.parked.append("waiting")

    def resume_parked(self, task_id: str) -> bool:
        self.parked.clear()
        self.has_pending = self.answering = True
        return True


@pytest.mark.asyncio
async def test_background_question_is_parked_then_answered(qapp):
    from tests.test_bridge import FakeOverlay, Settings
    from newgen.experience.desktop.bridge import WebBridge

    kernel = AskingKernel()
    kernel.delay = 0.3
    b = WebBridge(kernel, FakeOverlay(), settings=Settings(), audio_manager=None)
    b._context_timer.stop()
    states: list[dict] = []
    b.stateChanged.connect(lambda s: states.append(json.loads(s)))
    b.submitCommand("write a poem and save it")
    await wait_for(lambda: any(btn.get("action") == "job_background" for btn in (states[-1].get("buttons") or [])))
    b.handleAction("job_background")
    job = b._jobs.jobs[0]
    assert job.steps == 1 and job.task_id
    await wait_for(lambda: job.status == "needs_you")
    assert kernel.agent_loop.parked == ["waiting"] and not kernel.agent_loop.has_pending
    assert all(s["state"] != "awaiting_input" for s in states)
    kernel.has_pending_question = False

    b.handleAction(f"job_open:{job.id}")
    assert states[-1]["state"] == "awaiting_input" and "Where should I save it?" in json.dumps(states[-1])
    kernel.has_pending_question = True
    b.submitCommand("on my desktop")
    await wait_for(lambda: job.status == "done")
    assert len(b._jobs.jobs) == 1  # the answer continued the same task
    assert kernel.calls[-1][0] == "on my desktop"


# ------------------------------------------------------------------ opening a finished task


@pytest.mark.asyncio
async def test_open_finished_background_task_shows_its_reply(bridge):
    b, kernel, _ = bridge
    chunks: list[str] = []
    b.responseChunk.connect(chunks.append)
    kernel.delay = 0.3
    b.submitCommand("check disk space")
    await wait_for(lambda: offer_shown(b))
    b.handleAction("job_background")
    job = b._jobs.jobs[0]
    await wait_for(lambda: job.status == "done")
    assert chunks == []
    b.handleAction(f"job_open:{job.id}")
    assert "Hi there." in "".join(chunks)
    assert b.states[-1]["state"] == "completed"


# ------------------------------------------------------------------ the notch


def test_notch_chip_and_tasks_panel(qapp):
    from newgen.experience.desktop.notch import NotchWindow
    from tests.test_notch import FakeBridge

    bridge_ = FakeBridge()
    actions: list[str] = []
    bridge_.handleAction = actions.append
    data = {"jobs": [{"id": "j1", "title": "open youtube", "status": "running", "steps": 4,
                      "step": "browser.click → e4", "waiting": "", "elapsed": 42.0, "foreground": False},
                     {"id": "j2", "title": "sign me up", "status": "needs_you", "steps": 2, "step": "",
                      "waiting": "approval", "elapsed": 70.0, "foreground": False}],
            "running": 2, "needs_you": 1}
    bridge_.getJobs = lambda: json.dumps(data)
    win = NotchWindow()
    win.attach_bridge(bridge_)
    win.show()
    win.expand_by_user()
    win.on_jobs_json(json.dumps(data))
    assert win.jobs_chip.isVisibleTo(win) and win.jobs_chip.text() == "1 needs you"
    win.jobs_chip.click()
    assert win.view == "tasks"
    rows = win.tasks_view.visible_rows()
    assert [r.status.text() for r in rows] == ["step 4 · browser_click · in the background", "needs your approval"]
    assert rows[0].elapsed.text() == "0:42" and rows[1].open_btn.text() == "Answer"
    rows[1].open_btn.click()
    assert actions[-1] == "job_open:j2" and win.view == "main"
    rows[0].cancel_btn.click()
    assert actions[-1] == "job_cancel:j1"
    win.close()


# ------------------------------------------------------------------ the real kernel, two tasks at once


@pytest.mark.asyncio
async def test_kernel_runs_two_tasks_concurrently(make_kernel, tmp_path):
    from tests.test_agent_loop import FakeChat, call

    slow_file = tmp_path / "sandbox" / "slow.txt"

    def reply(messages, tools):
        last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        done = any(m["role"] == "tool" for m in messages[messages.index(
            next(m for m in reversed(messages) if m["role"] == "user")):])
        if "write the slow file" in last_user:
            return "Wrote it." if done else [call("file_write", path=str(slow_file), content="x")]
        return "Tokyo."

    model = FakeChat([reply] * 6)
    kernel = make_kernel()
    kernel.configure_chat_models(local=model)
    seen: list[str] = []

    async def run(text: str) -> str:
        out = ""
        async for chunk in kernel.process_stream(text, on_task=lambda t: seen.append(t.raw_input)):
            out += chunk
            await asyncio.sleep(0.01)
        return out

    first, second = await asyncio.gather(run("write the slow file"), run("what's the capital of japan"))
    assert "Wrote it." in first and "Tokyo." in second
    assert slow_file.read_text() == "x"
    assert sorted(seen) == ["what's the capital of japan", "write the slow file"]
    statuses = {e["input"]: e["status"] for e in kernel.get_history()}
    assert statuses == {"write the slow file": "completed", "what's the capital of japan": "completed"}
