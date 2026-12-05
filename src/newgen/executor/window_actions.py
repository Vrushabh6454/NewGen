"""Window tools: list the open windows, and close / minimize / maximize / restore / focus one.

Plain Win32 through ctypes (no extra dependencies). Windows are matched by their title or
their program name ("notepad", "chrome", "word"), so "close the Notepad window" works without
the model knowing window handles.

Closing sends WM_CLOSE, the same as clicking the window's X: the app can still ask to save
unsaved work, so nothing is lost silently. NewGen's own windows are never touched.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, Callable

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

ACTIONS = ("close", "minimize", "maximize", "restore", "focus")
# What the model can ask for: an action on the best match, or "_all" for every matching window.
ACTION_CHOICES = ("close", "close_all", "minimize", "minimize_all", "maximize", "restore", "focus")

# Friendly names → program file names, for apps whose window title doesn't contain their name.
_PROGRAM_ALIASES = {
    "file explorer": "explorer", "explorer": "explorer", "files": "explorer", "folder": "explorer",
    "word": "winword", "excel": "excel", "powerpoint": "powerpnt", "edge": "msedge", "vs code": "code",
    "vscode": "code", "visual studio code": "code", "command prompt": "cmd", "terminal": "windowsterminal",
    "task manager": "taskmgr", "paint": "mspaint", "calculator": "calculatorapp",
}
# Desktop/taskbar and other shell windows: never listed, never closed.
_SHELL_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Windows.UI.Core.CoreWindow"}

_SW = {"minimize": 6, "maximize": 3, "restore": 9}
WM_CLOSE = 0x0010
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


@dataclass
class Window:
    hwnd: int
    title: str
    program: str          # e.g. "notepad" (exe name without .exe)
    pid: int
    class_name: str = ""
    minimized: bool = False

    def label(self) -> str:
        return f"{self.title} ({self.program})" if self.program and self.program.lower() not in self.title.lower() \
            else self.title


class WindowBackend:
    """The Win32 calls, separated so tests can use a fake."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("Window control is only available on Windows")
        self.user32 = ctypes.windll.user32
        self.kernel32 = ctypes.windll.kernel32

    def list(self) -> list[Window]:
        user32 = self.user32
        found: list[Window] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def callback(hwnd: int, _lparam: int) -> bool:
            try:
                if not user32.IsWindowVisible(hwnd) or user32.GetWindow(hwnd, 4):  # GW_OWNER: skip dialogs' owners
                    return True
                if user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW:
                    return True
                length = user32.GetWindowTextLengthW(hwnd)
                if length == 0:
                    return True
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                cls = ctypes.create_unicode_buffer(256)
                user32.GetClassNameW(hwnd, cls, 256)
                if cls.value in _SHELL_CLASSES:
                    return True
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                found.append(Window(hwnd=int(hwnd), title=buf.value, program=self._program(pid.value),
                                    pid=int(pid.value), class_name=cls.value,
                                    minimized=bool(user32.IsIconic(hwnd))))
            except Exception as e:  # one odd window must not stop the listing
                logger.debug("Skipping window %s: %s", hwnd, e)
            return True

        user32.EnumWindows(callback, 0)
        return found  # top of the Z-order (most recently used) first

    def _program(self, pid: int) -> str:
        handle = self.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ""
        try:
            size = wintypes.DWORD(1024)
            buf = ctypes.create_unicode_buffer(1024)
            if self.kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return os.path.splitext(os.path.basename(buf.value))[0].lower()
            return ""
        finally:
            self.kernel32.CloseHandle(handle)

    def exists(self, hwnd: int) -> bool:
        return bool(self.user32.IsWindow(hwnd)) and bool(self.user32.IsWindowVisible(hwnd))

    def close(self, hwnd: int) -> None:
        self.user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)

    def show(self, hwnd: int, action: str) -> None:
        self.user32.ShowWindow(hwnd, _SW[action])

    def focus(self, hwnd: int) -> None:
        if self.user32.IsIconic(hwnd):
            self.user32.ShowWindow(hwnd, _SW["restore"])
        # Windows only lets the foreground app hand focus over; a no-op Alt press makes us eligible.
        self.user32.keybd_event(0x12, 0, 0, 0)
        self.user32.keybd_event(0x12, 0, 2, 0)
        self.user32.SetForegroundWindow(hwnd)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def match_windows(windows: list[Window], query: str) -> list[Window]:
    """Windows whose program or title matches `query`, best matches first (Z-order breaks ties)."""
    q = query.strip().lower()
    q = re.sub(r"\b(the|window|windows|app|application)\b", " ", q).strip()
    if not q:
        return []
    program = _PROGRAM_ALIASES.get(q, q.replace(" ", ""))
    scored: list[tuple[int, int, Window]] = []
    qwords = _words(q)
    for order, w in enumerate(windows):
        title = w.title.lower()
        if w.program == program or w.program == q.replace(".exe", ""):
            score = 3
        elif q in title:
            score = 2
        elif qwords and all(word in _words(title) + [w.program] for word in qwords):
            score = 1
        else:
            continue
        scored.append((-score, order, w))
    return [w for _, _, w in sorted(scored, key=lambda t: (t[0], t[1]))]


class WindowTools:
    def __init__(self, backend: Any | None = None, own_pid: int | None = None,
                 settle: Callable[[float], None] = time.sleep) -> None:
        self._backend = backend
        self._own_pid = os.getpid() if own_pid is None else own_pid
        self._settle = settle

    @property
    def backend(self) -> Any:
        if self._backend is None:
            self._backend = WindowBackend()
        return self._backend

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(
                name="window.list",
                description="List the open windows (title and program).",
                risk_tier=RiskTier.LOW,
                inputs=[],
            ),
            ToolDescriptor(
                name="window.control",
                description="Close, minimize, maximize, restore or bring to front an open window, found by its "
                            "program or title (target = window, value = action). Closing works like clicking X: "
                            "the app still asks to save unsaved work.",
                risk_tier=RiskTier.MEDIUM,
                inputs=["target", "value"],
                required_inputs=["target", "value"],
            ),
        ]

    def handlers(self) -> dict[str, Callable[..., Any]]:
        return {"window.list": self.list_windows, "window.control": self.control}

    def _windows(self) -> list[Window]:
        return [w for w in self.backend.list() if w.pid != self._own_pid]

    def list_windows(self, target: str = "", value: str = "") -> ToolResult:
        windows = self._windows()
        if not windows:
            return ToolResult(kind=ResultKind.TEXT, text="No open windows.")
        lines = [f"- {w.label()}{' (minimized)' if w.minimized else ''}" for w in windows[:40]]
        return ToolResult(kind=ResultKind.TEXT, title="Open windows", text="\n".join(lines))

    def control(self, target: str = "", value: str = "") -> ToolResult:
        action, all_matching = self._parse_action(value)
        query = target.strip()
        if not query:
            raise ToolError("Say which window, e.g. 'notepad' or part of its title.")
        windows = self._windows()
        matches = match_windows(windows, query)
        if not matches:
            names = ", ".join(sorted({w.program or w.title for w in windows})[:15])
            raise ToolError(f"No open window matches '{query}'. Open windows: {names or 'none'}.")
        chosen = matches if all_matching else matches[:1]
        done: list[str] = []
        still_open: list[str] = []
        for w in chosen:
            if action == "close":
                self.backend.close(w.hwnd)
            elif action == "focus":
                self.backend.focus(w.hwnd)
            else:
                self.backend.show(w.hwnd, action)
            done.append(w.label())
        if action == "close":
            self._settle(0.8)
            still_open = [w.label() for w in chosen if self.backend.exists(w.hwnd)]
        verb = {"close": "Closed", "minimize": "Minimized", "maximize": "Maximized", "restore": "Restored",
                "focus": "Brought to the front"}[action]
        lines: list[str] = []
        closed = [d for d in done if d not in still_open]
        if closed or action != "close":
            lines.append(f"{verb}: " + "; ".join(closed if action == "close" else done))
        if still_open:
            lines.append("Asked to close, but still open (probably asking to save changes): " + "; ".join(still_open))
        others = len(matches) - len(chosen)
        if others:
            lines.append(f"{others} more matching window(s) left as they are.")
        return ToolResult(kind=ResultKind.TEXT, title=f"{verb} window", text="\n".join(lines))

    @staticmethod
    def _parse_action(value: str) -> tuple[str, bool]:
        """'close' → ('close', False); 'close_all' → every matching window."""
        raw = (value or "").strip().lower().replace("-", "_")
        all_matching = False
        for suffix in ("_all", " all"):
            if raw.endswith(suffix):
                raw, all_matching = raw[: -len(suffix)].strip(), True
        aliases = {"bring to front": "focus", "switch to": "focus", "show": "focus", "activate": "focus",
                   "min": "minimize", "max": "maximize", "quit": "close", "exit": "close"}
        action = aliases.get(raw, raw)
        if action not in ACTIONS:
            raise ToolError(f"Unknown window action '{value}'. Use one of: {', '.join(ACTIONS)}.")
        return action, all_matching
