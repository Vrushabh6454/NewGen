"""No loops: an action done once isn't repeated; power and quit always ask first."""

from __future__ import annotations

import pytest

from newgen.core.contracts import ConfirmationResult
from tests.test_agent_loop import FakeChat, call
from tests.test_system_controls import FakeSystem


@pytest.fixture
def pc_kernel(make_kernel, tmp_path):
    asked: list = []
    answers: list[bool] = []

    async def confirm(request):
        asked.append(request)
        return ConfirmationResult(allowed=answers.pop(0) if answers else False)

    def _make(script):
        kernel = make_kernel(confirm=confirm)
        controls = kernel._system_controls
        controls.system = FakeSystem()
        controls.screenshots_dir = tmp_path / "shots"
        model = FakeChat(script)
        kernel.configure_chat_models(local=model)
        return kernel, model, controls.system, asked, answers

    return _make


@pytest.mark.asyncio
async def test_screenshot_lock_loop_is_stopped(pc_kernel):
    """The real failure: 'Shut down, Eugen.' led to screenshot, lock, screenshot, lock... ×5."""
    loop = [[call("system_screenshot", what="screen")], [call("system_lock")]] * 5
    kernel, model, system, _, _ = pc_kernel(loop + ["(never reached)"])
    out = await kernel.process("Shut down, Eugen.")
    assert system.locked is True
    assert len(system.shots) == 1  # one screenshot, not five
    locks = [s for s in kernel.get_history()[0]["steps"] if s["tool"] == "system.lock"]
    assert len(locks) == 1
    assert "step limit" not in out and len(model.calls) < 6


@pytest.mark.asyncio
async def test_repeatable_actions_still_repeat(pc_kernel):
    kernel, model, system, _, _ = pc_kernel([[call("system_volume", level="up")]] * 3 + ["Louder now."])
    out = await kernel.process("louder, louder, louder")
    assert system.volume == 70 and "Louder now." in out


@pytest.mark.asyncio
async def test_power_asks_and_deny_does_nothing(pc_kernel):
    calls: list[str] = []
    kernel, model, system, asked, answers = pc_kernel([[call("system_power", action="shutdown")], "Okay, I won't."])
    system.power = calls.append
    answers.append(False)
    await kernel.process("shut down my pc")
    assert [r.action for r in asked] == ["system.power"] and asked[0].allow_session is False
    assert "Unsaved work" in asked[0].reason and calls == []


@pytest.mark.asyncio
async def test_power_approved(pc_kernel):
    calls: list[str] = []
    kernel, model, system, asked, answers = pc_kernel([[call("system_power", action="restart")], "Restarting."])
    system.power = calls.append
    answers.append(True)
    await kernel.process("restart the computer")
    assert calls == ["restart"]


@pytest.mark.asyncio
async def test_quit_newgen_asks_then_closes(pc_kernel):
    quits: list[bool] = []
    kernel, model, system, asked, answers = pc_kernel([[call("newgen_quit")], "Bye!"])
    kernel._system_controls.quit_newgen = lambda: quits.append(True)
    answers.append(True)
    await kernel.process("close newgen")
    assert [r.action for r in asked] == ["newgen.quit"] and quits == [True]


def test_power_words(tmp_path):
    from newgen.executor.system_controls import SystemControls

    calls: list[str] = []
    system = FakeSystem()
    system.power = calls.append
    controls = SystemControls(system=system, screenshots_dir=tmp_path)
    assert "30 seconds" in controls.power("shut down")
    controls.power("reboot")
    controls.power("log out")
    controls.power("cancel")
    assert calls == ["shutdown", "restart", "sign_out", "cancel"]


def test_shut_down_eugen_is_the_shutdown_phrase():
    from newgen.experience.voice.replies import strip_wake_phrase, system_phrase

    assert system_phrase("Shut down, Eugen.") == "shutdown"
    assert system_phrase("Shut down NewGen") == "shutdown"
    assert system_phrase("Sleep, Yugen") == "sleep"
    assert system_phrase("shut down the computer") is None
    assert strip_wake_phrase("Eugen open notepad") == "Eugen open notepad"  # the wake phrase stays strict
