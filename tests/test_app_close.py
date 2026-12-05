"""app.close closes matching windows gracefully; app-launch no longer 'launches' non-apps."""

from __future__ import annotations

import os

import pytest

from newgen.core.tool_registry import ToolError
from newgen.executor.app_close import AppCloser

WINDOWS = [
    {"hwnd": 1, "title": "demo.txt - Notepad", "process": "notepad", "pid": 100},
    {"hwnd": 2, "title": "notes.txt - Notepad", "process": "notepad", "pid": 101},
    {"hwnd": 3, "title": "Downloads - File Explorer", "process": "explorer", "pid": 102, "class": "CabinetWClass"},
    {"hwnd": 6, "title": "Program Manager", "process": "explorer", "pid": 102, "class": "Progman"},
    {"hwnd": 4, "title": "NewGen", "process": "python", "pid": os.getpid()},
    {"hwnd": 5, "title": "YouTube - Microsoft Edge", "process": "msedge", "pid": 103},
]


def make() -> tuple[AppCloser, list[int]]:
    closed: list[int] = []
    return AppCloser(lister=lambda: WINDOWS, closer=closed.append), closed


def test_closes_every_matching_window():
    tool, closed = make()
    result = tool.close("Notepad")
    assert closed == [1, 2] and result.data["closed"] == 2
    assert "demo.txt - Notepad" in result.text


def test_matches_titles_and_skips_protected_and_self():
    tool, closed = make()
    tool.close("youtube")
    assert closed == [5]
    closed.clear()
    tool.close("explorer")  # folder windows close; the desktop (Program Manager) never does
    assert closed == [3]
    with pytest.raises(ToolError, match="No open window"):
        tool.close("program manager")
    with pytest.raises(ToolError, match="No open window"):
        tool.close("newgen")    # nor NewGen itself


def test_refuses_vague_targets():
    tool, closed = make()
    for vague in ("", "all", "everything"):
        with pytest.raises(ToolError, match="Say which app"):
            tool.close(vague)
    assert closed == []


def test_launch_of_unknown_name_fails_instead_of_pretending(monkeypatch):
    from newgen.executor.screen_actions import ScreenExecutor

    executor = ScreenExecutor.__new__(ScreenExecutor)
    executor._app_registry = {}
    monkeypatch.setattr(executor, "_smart_find_windows_app", lambda name: None, raising=False)
    result = executor.launch_app("new tab")
    assert not result.success and result.message == "Could not find application: new tab"
