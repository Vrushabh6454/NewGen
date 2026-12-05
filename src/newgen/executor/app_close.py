"""`app.close`: close an app's windows the normal way (as if the user clicked ✕).

Each matching top-level window gets WM_CLOSE, so apps still ask about unsaved work. Windows
match by program name (notepad.exe → "notepad") or by window title. NewGen's own windows,
the Windows shell and system processes are never touched.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

PROTECTED = {"dwm", "csrss", "winlogon", "lsass", "services", "svchost", "taskmgr", "searchhost",
             "startmenuexperiencehost", "shellexperiencehost", "textinputhost", "systemsettings", "lockapp"}
SHELL_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}  # desktop, taskbar
TOO_BROAD = {"", "all", "everything", "all apps", "all windows", "windows", "apps", "every app"}
WM_CLOSE = 0x0010


def list_windows() -> list[dict[str, Any]]:
    """Visible, titled top-level windows: {hwnd, title, process, pid}."""
    import win32api  # type: ignore[import-not-found]
    import win32con  # type: ignore[import-not-found]
    import win32gui  # type: ignore[import-not-found]
    import win32process  # type: ignore[import-not-found]

    out: list[dict[str, Any]] = []

    def visit(hwnd: int, _: Any) -> bool:
        if not win32gui.IsWindowVisible(hwnd) or win32gui.GetWindow(hwnd, win32con.GW_OWNER):
            return True
        title = win32gui.GetWindowText(hwnd)
        if not title:
            return True
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        name = ""
        try:
            handle = win32api.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            try:
                name = Path(win32process.GetModuleFileNameEx(handle, 0)).stem.lower()
            finally:
                win32api.CloseHandle(handle)
        except Exception:
            pass
        out.append({"hwnd": hwnd, "title": title, "process": name, "pid": pid,
                    "class": win32gui.GetClassName(hwnd)})
        return True

    win32gui.EnumWindows(visit, None)
    return out


def _post_close(hwnd: int) -> None:
    import win32gui  # type: ignore[import-not-found]

    win32gui.PostMessage(hwnd, WM_CLOSE, 0, 0)


class AppCloser:
    def __init__(self, lister: Callable[[], list[dict[str, Any]]] | None = None,
                 closer: Callable[[int], None] | None = None) -> None:
        self._list = lister or list_windows
        self._close = closer or _post_close

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [ToolDescriptor(name="app.close", description="Close an app's windows, like clicking ✕ "
                               "(target = app name or window title).", risk_tier=RiskTier.LOW,
                               inputs=["target"], required_inputs=["target"])]

    def handlers(self) -> dict[str, Callable[..., ToolResult]]:
        return {"app.close": self.close}

    def matches(self, name: str) -> list[dict[str, Any]]:
        key = name.strip().lower().removesuffix(".exe")
        own = os.getpid()
        found = []
        for w in self._list():
            if w["pid"] == own or w["process"] in PROTECTED or w.get("class") in SHELL_CLASSES:
                continue
            if key == w["process"] or key in w["process"] or key in w["title"].lower():
                found.append(w)
        return found

    def close(self, target: str = "", value: str = "") -> ToolResult:
        name = target.strip()
        if name.lower() in TOO_BROAD:
            raise ToolError("Say which app to close, e.g. 'notepad'.")
        windows = self.matches(name)
        if not windows:
            raise ToolError(f"No open window matches '{name}'.")
        for w in windows:
            try:
                self._close(w["hwnd"])
            except Exception as e:
                logger.debug("Couldn't close window %s: %s", w["title"], e)
        titles = ", ".join(dict.fromkeys(w["title"] for w in windows))
        n = len(windows)
        return ToolResult(text=f"Asked {n} window{'s' if n != 1 else ''} to close: {titles}. "
                               "An app with unsaved work may ask the user first.",
                          kind=ResultKind.APP, title=name, data={"app": name, "closed": n})
