"""Write anywhere: reading the selection safely, replacing it, and the quick-action flow."""

from __future__ import annotations

import asyncio
import json
import os
import time
from types import SimpleNamespace

import pytest

from newgen.core.tool_registry import ToolError

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows only")

import newgen.executor.desktop_agent as desktop_mod  # noqa: E402
from newgen.executor.text_selection import TextSelection  # noqa: E402


class FakeClipboard:
    def __init__(self, text: str = "user's clipboard") -> None:
        self.text, self.seq, self.history = text, 1, []

    def get(self) -> str:
        return self.text

    def set(self, text: str) -> None:
        self.text = text
        self.seq += 1
        self.history.append(text)

    def sequence(self) -> int:
        return self.seq


class FakeDesktop:
    def __init__(self) -> None:
        self.tracker = SimpleNamespace(current=lambda: 4242)

    def _automation(self):
        raise RuntimeError("no UI Automation in this test")

    async def _run(self, fn, *args):
        return fn(*args)


@pytest.fixture
def selection(monkeypatch):
    monkeypatch.setattr(desktop_mod, "activate", lambda hwnd: None)
    monkeypatch.setattr(desktop_mod, "_title", lambda hwnd: "notes.txt - Notepad")
    clip = FakeClipboard()
    pressed: list[str] = []
    app_selection = {"text": "helo wrold"}

    def keys(combo: str) -> None:
        pressed.append(combo)
        if combo == "ctrl+c" and app_selection["text"]:
            clip.set(app_selection["text"])

    sel = TextSelection(FakeDesktop(), clipboard=clip, keys=keys)
    monkeypatch.setattr(TextSelection, "is_terminal", staticmethod(lambda hwnd: False))
    sel.pressed, sel.clip, sel.app = pressed, clip, app_selection  # type: ignore[attr-defined]
    return sel


async def test_copy_fallback_restores_the_clipboard(selection):
    result = await selection.get_selection()
    assert 'Selected text in "notes.txt - Notepad"' in result.text and "helo wrold" in result.text
    assert selection.pressed == ["ctrl+c"]
    assert selection.clip.text == "user's clipboard"  # put back


async def test_nothing_selected(selection):
    selection.app["text"] = ""
    with pytest.raises(ToolError, match="No text is selected"):
        await selection.get_selection()


async def test_never_ctrl_c_in_a_terminal(selection, monkeypatch):
    monkeypatch.setattr(TextSelection, "is_terminal", staticmethod(lambda hwnd: True))
    with pytest.raises(ToolError, match="No text is selected"):
        await selection.get_selection()
    assert selection.pressed == []  # Ctrl+C would have stopped the running program
    with pytest.raises(ToolError, match="terminal"):
        await selection.replace_selection("ls -la")


async def test_replace_pastes_and_restores(selection):
    await selection.get_selection()
    message = await selection.replace_selection("hello world")
    assert message == 'Replaced the selected text in "notes.txt - Notepad" (Ctrl+Z there undoes it).'
    assert selection.pressed[-1] == "ctrl+v"
    assert "hello world" in selection.clip.history and selection.clip.text == "user's clipboard"


# ------------------------------------------------------------------ the quick-action flow in the bridge


@pytest.mark.asyncio
async def test_quick_action_offers_replace(qapp):
    from newgen.experience.desktop.bridge import WebBridge, result_text
    from tests.test_bridge import FakeKernel, FakeOverlay, Settings

    kernel = FakeKernel()
    kernel.reply = "<speak>Hello world, how are you?</speak>"
    replaced: list[str] = []

    async def read_text() -> str:
        return "helo wrold, how r u"

    async def replace_selection(text: str) -> str:
        replaced.append(text)
        return 'Replaced the selected text in "Notepad".'

    kernel._text_selection = SimpleNamespace(read_text=read_text, replace_selection=replace_selection)
    b = WebBridge(kernel, FakeOverlay(), settings=Settings(), audio_manager=None)
    b._context_timer.stop()
    states: list[dict] = []
    b.stateChanged.connect(lambda s: states.append(json.loads(s)))

    b.quickActionHotkey()
    for _ in range(50):
        if states and "helo wrold" in states[-1].get("headline", ""):
            break
        await asyncio.sleep(0.01)
    actions = [btn["action"] for btn in states[-1]["buttons"]]
    assert "quick:grammar" in actions and "quick:shorter" in actions

    b.handleAction("quick:grammar")
    for _ in range(50):
        if kernel.calls:
            break
        await asyncio.sleep(0.01)
    assert "Fix the spelling and grammar" in kernel.calls[-1][0] and kernel.calls[-1][1] == "helo wrold, how r u"
    for _ in range(100):
        if states[-1]["state"] == "completed":
            break
        await asyncio.sleep(0.01)
    assert [btn["action"] for btn in states[-1]["buttons"]] == ["quick_replace", "dismiss"]

    b.handleAction("quick_replace")
    for _ in range(50):
        if replaced:
            break
        await asyncio.sleep(0.01)
    assert replaced == ["Hello world, how are you?"]
    assert result_text("<speak>Sure.</speak>") == "Sure."
    assert result_text("```\nnew text\n```") == "new text"


@pytest.mark.asyncio
async def test_typed_instruction_uses_the_selection(qapp):
    from newgen.experience.desktop.bridge import WebBridge
    from tests.test_bridge import FakeKernel, FakeOverlay, Settings

    kernel = FakeKernel()

    async def read_text() -> str:
        return "the meeting is at 5"

    kernel._text_selection = SimpleNamespace(read_text=read_text, replace_selection=None)
    b = WebBridge(kernel, FakeOverlay(), settings=Settings(), audio_manager=None)
    b._context_timer.stop()
    b.quickActionHotkey()
    for _ in range(50):
        if b._quick_mode:
            break
        await asyncio.sleep(0.01)
    b.submitCommand("make it sound friendlier")
    for _ in range(50):
        if kernel.calls:
            break
        await asyncio.sleep(0.01)
    assert kernel.calls[-1][0].startswith("make it sound friendlier")
    assert kernel.calls[-1][1] == "the meeting is at 5"
    assert b._jobs.front.quick


# ------------------------------------------------------------------ live (opt-in): the test window


async def test_live_select_and_replace_in_test_window():
    if os.environ.get("NEWGEN_DESKTOP_TESTS") != "1":
        pytest.skip("set NEWGEN_DESKTOP_TESTS=1 (takes focus briefly)")
    import subprocess
    from pathlib import Path

    from newgen.executor.desktop_agent import DesktopAgent, list_user_windows, press_keys

    app = Path(__file__).parent / "fixtures" / "desktop_test_app.ps1"
    proc = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(app)],
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        hwnd = 0
        for _ in range(100):
            hwnd = next((h for h, t in list_user_windows() if t == "NewGen Test App"), 0)
            if hwnd:
                break
            time.sleep(0.1)
        desktop = DesktopAgent()
        desktop.highlight_delay = 0
        desktop.tracker.last_hwnd = hwnd
        desktop.tracker.note = lambda: desktop.tracker.last_hwnd
        text = await desktop.read()
        name = next(ln for ln in text.splitlines() if 'textbox "Your name"' in ln).split("]")[0].lstrip("[")
        await desktop.type_text(name, "helo wrold")
        await desktop.click(name)  # put the cursor in the box, then select everything in it
        await desktop._run(lambda: (press_keys("end"), press_keys("shift+home")))  # (this box has no ctrl+a)
        selection = TextSelection(desktop)
        got = await selection.get_selection()
        assert "helo wrold" in got.text
        await selection.replace_selection("hello world")
        assert 'value="hello world"' in await desktop.read()
    finally:
        proc.kill()
