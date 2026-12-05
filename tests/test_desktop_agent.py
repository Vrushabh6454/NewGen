"""Desktop agent: rules and parsing always; a real test window when NEWGEN_DESKTOP_TESTS=1.

The live tests open a small Windows Forms app (tests/fixtures/desktop_test_app.ps1) in its own
process and bring it to the front, so they're opt-in: they take keyboard focus for a moment.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from pathlib import Path

import pytest

from newgen.core.contracts import RiskTier
from newgen.core.tool_registry import ToolError

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows only")

from newgen.executor.desktop_agent import DesktopAgent, format_item, list_user_windows, parse_keys  # noqa: E402

APP = Path(__file__).parent / "fixtures" / "desktop_test_app.ps1"
LIVE = os.environ.get("NEWGEN_DESKTOP_TESTS") == "1"


# ------------------------------------------------------------------ always


def test_parse_keys():
    assert parse_keys("ctrl+s") == [0x11, ord("S")]
    assert parse_keys("Ctrl + Shift + Delete") == [0x11, 0x10, 0x2E]
    assert parse_keys("f5") == [0x74]
    with pytest.raises(ToolError, match="Unknown key"):
        parse_keys("ctrl+banana")


def test_format_item():
    assert format_item({"ref": "d3", "role": "checkbox", "name": "Subscribe", "state": "checked"}) == \
        '[d3] checkbox "Subscribe" checked'
    assert format_item({"ref": "d4", "role": "textbox", "name": "Password", "value": "x", "password": True}) == \
        '[d4] textbox "Password" value="(hidden)" (password: only the user types this)'


def test_risk_rules():
    agent = DesktopAgent()
    agent._items = {"d1": {"ref": "d1", "role": "button", "name": "Place order"},
                    "d2": {"ref": "d2", "role": "button", "name": "Delete everything"},
                    "d3": {"ref": "d3", "role": "button", "name": "Apply"},
                    "d4": {"ref": "d4", "role": "textbox", "name": "Message", "focused": True},
                    "d5": {"ref": "d5", "role": "document", "name": "Text editor"}}
    assert agent.risk("screen.click", "d1")[0] == RiskTier.CRITICAL
    assert agent.risk("screen.click", "d2")[0] == RiskTier.HIGH
    assert agent.risk("screen.click", "d3") is None              # "Apply" in settings is ordinary
    assert agent.risk("screen.click", "Send")[0] == RiskTier.HIGH  # by description too
    assert agent.risk("screen.press", "alt+f4")[0] == RiskTier.HIGH
    assert agent.risk("screen.press", "ctrl+s") is None
    assert agent.risk("screen.press", "enter")[0] == RiskTier.HIGH  # focused message box
    assert agent.risk("screen.type", "d4", "hi\n")[0] == RiskTier.HIGH
    assert agent.risk("screen.type", "d5", "line one\nline two") is None  # a document: a new line


# ------------------------------------------------------------------ live (opt-in)


@pytest.fixture
def test_app():
    if not LIVE:
        pytest.skip("set NEWGEN_DESKTOP_TESTS=1 to run desktop tests (they take focus briefly)")
    proc = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(APP)],
                            creationflags=subprocess.CREATE_NO_WINDOW)
    hwnd = 0
    for _ in range(100):
        hwnd = next((h for h, t in list_user_windows() if t == "NewGen Test App"), 0)
        if hwnd:
            break
        time.sleep(0.1)
    assert hwnd, "test app didn't open"
    agent = DesktopAgent()
    agent.highlight_delay = 0
    agent.tracker.last_hwnd = hwnd
    agent.tracker.note = lambda: agent.tracker.last_hwnd  # don't follow the real foreground
    yield agent, hwnd
    proc.kill()


def ref(text: str, needle: str) -> str:
    line = next(ln for ln in text.splitlines() if needle in ln)
    return line.split("]", 1)[0].lstrip("[")


async def test_read_click_type_and_dialog(test_app):
    agent, hwnd = test_app
    text = await agent.read()
    assert text.splitlines()[0].startswith("[window] NewGen Test App")
    assert 'textbox "Your name"' in text and 'button "Show greeting"' in text
    assert 'checkbox "Subscribe to news" unchecked' in text
    assert "(password: only the user types this)" in text

    report = await agent.type_text(ref(text, 'textbox "Your name"'), "Asha")
    assert report.startswith('Set textbox "Your name"')
    report = await agent.click(ref(text, "Show greeting"))
    assert report.startswith('Clicked button "Show greeting"')
    assert 'text "Hello, Asha!"' in await agent.read()

    await agent.click(ref(text, "Subscribe to news"))
    assert 'checkbox "Subscribe to news" checked' in await agent.read()

    with pytest.raises(ToolError, match="never types passwords"):
        await agent.type_text(ref(text, 'textbox "Password"'), "hunter2")

    report = await agent.click("Open dialog")  # by description
    assert "A window is now in front: Test Dialog" in report or "Test Dialog" in await agent.read()
    report = await agent.click("Close dialog")
    assert "NewGen Test App" in report or "NewGen Test App" in await agent.read()


async def test_stale_and_missing(test_app):
    agent, _ = test_app
    await agent.read()
    with pytest.raises(ToolError, match="isn't in the current window list"):
        await agent.click("d999")
    with pytest.raises(ToolError, match="Nothing in the window matches"):
        await agent.click("a button that does not exist")


async def test_switch_window_lists_and_focuses(test_app):
    agent, hwnd = test_app
    text = await agent.read()
    assert "other windows:" in text or "[window]" in text
    report = await agent.switch_window("NewGen Test App")
    assert report.startswith("[window] NewGen Test App")


def test_text_from_image_is_acted_on_by_position(monkeypatch):
    import newgen.executor.desktop_agent as mod

    agent = DesktopAgent()
    agent._items = {"o3": {"ref": "o3", "role": "text (from image)", "name": "Play", "ocr": True,
                           "rect": (100, 200, 40, 20)}}
    el, item = agent._element("o3")
    assert el is None and item["name"] == "Play"
    clicks: list[tuple[int, int]] = []
    monkeypatch.setattr(mod, "mouse_click", lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(mod, "activate", lambda hwnd: None)
    monkeypatch.setattr(agent, "_report", lambda verb, before: verb)
    monkeypatch.setattr(agent, "_state", lambda: {})
    assert agent._click("o3") == 'Clicked text (from image) "Play".'
    assert clicks == [(120, 210)]


async def test_a_hung_app_does_not_block_forever(monkeypatch):
    import newgen.executor.desktop_agent as mod

    monkeypatch.setattr(mod, "CALL_TIMEOUT", 0.2)
    agent = DesktopAgent()
    old_pool = agent._pool
    with pytest.raises(ToolError, match="isn't responding"):
        await agent._run(time.sleep, 2)
    assert agent._pool is not old_pool
    assert await agent._run(lambda: "fresh worker") == "fresh worker"
