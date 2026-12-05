"""Window tools with a fake Win32 backend: matching, actions, NewGen's own windows."""

from __future__ import annotations

import pytest

from newgen.core.tool_registry import ToolError
from newgen.core.tool_schemas import SPECS
from newgen.executor.window_actions import ACTION_CHOICES, Window, WindowTools, match_windows

OWN_PID = 999


class FakeBackend:
    def __init__(self, windows: list[Window], stubborn: set[int] = frozenset()) -> None:
        self.windows = windows
        self.stubborn = stubborn  # windows that stay open (a "save changes?" prompt)
        self.calls: list[tuple[str, int]] = []

    def list(self) -> list[Window]:
        return list(self.windows)

    def close(self, hwnd: int) -> None:
        self.calls.append(("close", hwnd))
        if hwnd not in self.stubborn:
            self.windows = [w for w in self.windows if w.hwnd != hwnd]

    def exists(self, hwnd: int) -> bool:
        return any(w.hwnd == hwnd for w in self.windows)

    def show(self, hwnd: int, action: str) -> None:
        self.calls.append((action, hwnd))

    def focus(self, hwnd: int) -> None:
        self.calls.append(("focus", hwnd))


def windows() -> list[Window]:
    return [
        Window(1, "notes.txt - Notepad", "notepad", 10),
        Window(2, "Budget 2026.xlsx - Excel", "excel", 11),
        Window(3, "todo.txt - Notepad", "notepad", 12),
        Window(4, "Downloads - File Explorer", "explorer", 13),
        Window(5, "NewGen", "python", OWN_PID),
    ]


def tools(stubborn: set[int] = frozenset()) -> tuple[WindowTools, FakeBackend]:
    backend = FakeBackend(windows(), stubborn)
    return WindowTools(backend=backend, own_pid=OWN_PID, settle=lambda s: None), backend


def test_match_by_program_title_and_alias():
    ws = windows()
    assert [w.hwnd for w in match_windows(ws, "the notepad window")] == [1, 3]  # Z-order kept
    assert [w.hwnd for w in match_windows(ws, "budget")] == [2]
    assert [w.hwnd for w in match_windows(ws, "excel")] == [2]
    assert [w.hwnd for w in match_windows(ws, "file explorer")] == [4]
    assert [w.hwnd for w in match_windows(ws, "todo txt")] == [3]
    assert match_windows(ws, "spotify") == []
    assert match_windows(ws, "window") == []


def test_close_the_most_recent_match_only():
    t, backend = tools()
    result = t.control("notepad", "close")
    assert backend.calls == [("close", 1)]
    assert "Closed: notes.txt - Notepad" in result.text
    assert "1 more matching window" in result.text


def test_close_all_matching():
    t, backend = tools()
    t.control("notepad", "close_all")
    assert backend.calls == [("close", 1), ("close", 3)]


def test_close_reports_a_window_that_stays_open():
    t, _ = tools(stubborn={1})
    result = t.control("notepad", "close")
    assert "still open" in result.text and "notes.txt" in result.text
    assert "Closed:" not in result.text


@pytest.mark.parametrize("action, call", [("minimize", "minimize"), ("maximize", "maximize"),
                                          ("restore", "restore"), ("focus", "focus"),
                                          ("bring to front", "focus")])
def test_other_actions(action, call):
    t, backend = tools()
    t.control("excel", action)
    assert backend.calls == [(call, 2)]


def test_never_touches_newgen_itself():
    t, backend = tools()
    with pytest.raises(ToolError, match="No open window matches"):
        t.control("newgen", "close")
    assert backend.calls == []
    assert "NewGen" not in t.list_windows().text


def test_unknown_action_and_missing_window():
    t, _ = tools()
    with pytest.raises(ToolError, match="Unknown window action"):
        t.control("notepad", "explode")
    with pytest.raises(ToolError, match="Open windows: "):
        t.control("spotify", "close")


def test_schema_offers_exactly_the_supported_actions():
    action_param = SPECS["window.control"].params[1]
    assert action_param.enum == ACTION_CHOICES
    for choice in ACTION_CHOICES:
        t, _ = tools()
        t.control("excel", choice)  # every advertised choice is accepted
