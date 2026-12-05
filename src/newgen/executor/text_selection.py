"""Write anywhere: read the text selected in the user's app, and put new text back in its place.

* **Reading** uses UI Automation (the app's TextPattern selection) first, so no keys are sent.
  Otherwise it copies with Ctrl+C, but never in a terminal, where Ctrl+C stops a running
  program. The user's clipboard text is put back afterwards.
* **Replacing** brings the user's window back to the front and pastes over the selection
  (clipboard → Ctrl+V → clipboard restored). Ctrl+Z in the app undoes it. Never into a terminal,
  where a pasted line break would run a command.

Runs on the desktop agent's UI Automation worker thread.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

TEXT_PATTERN = 10014
P_TEXT_PATTERN_AVAILABLE = 30040
TERMINAL_CLASSES = {"ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "PseudoConsoleWindow", "mintty",
                    "VirtualConsoleClass"}
# Console windows are recognised by class; these terminal apps draw their own windows.
TERMINAL_PROCESSES = {"windowsterminal", "mintty", "alacritty", "wezterm-gui", "kitty", "hyper", "tabby"}
MAX_CHARS = 20_000


class Clipboard:
    """Text clipboard (win32clipboard). Only text is saved and restored."""

    def get(self) -> str:
        import win32clipboard

        for _ in range(5):
            try:
                win32clipboard.OpenClipboard()
                try:
                    if win32clipboard.IsClipboardFormatAvailable(13):  # CF_UNICODETEXT
                        return str(win32clipboard.GetClipboardData(13))
                    return ""
                finally:
                    win32clipboard.CloseClipboard()
            except Exception:
                time.sleep(0.05)  # another app has it open
        return ""

    def set(self, text: str) -> None:
        import win32clipboard

        for _ in range(5):
            try:
                win32clipboard.OpenClipboard()
                try:
                    win32clipboard.EmptyClipboard()
                    if text:
                        win32clipboard.SetClipboardData(13, text)
                    return
                finally:
                    win32clipboard.CloseClipboard()
            except Exception:
                time.sleep(0.05)
        raise ToolError("The clipboard is busy (another app has it open). Try again.")

    def sequence(self) -> int:
        import win32clipboard

        return int(win32clipboard.GetClipboardSequenceNumber())


class TextSelection:
    def __init__(self, desktop: Any, clipboard: Any | None = None,
                 keys: Callable[[str], None] | None = None) -> None:
        self.desktop = desktop               # executor.desktop_agent.DesktopAgent
        self.clipboard = clipboard or Clipboard()
        self._keys = keys                    # press_keys, replaceable in tests
        self.last_source = 0                 # window the last selection came from

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(name="text.get_selection", description="Get the text the user has selected in their "
                           "app.", risk_tier=RiskTier.LOW, inputs=[], required_inputs=[]),
            ToolDescriptor(name="text.replace_selection", description="Replace the user's selected text in their app "
                           "(target = the new text).", risk_tier=RiskTier.LOW, inputs=["target"],
                           required_inputs=["target"]),
        ]

    def handlers(self) -> dict[str, Callable[..., Any]]:
        return {"text.get_selection": self.get_selection, "text.replace_selection": self.replace_selection}

    # ------------------------------------------------------------------ helpers (worker thread)

    def _press(self, keys: str) -> None:
        if self._keys is not None:
            self._keys(keys)
            return
        from newgen.executor.desktop_agent import press_keys

        press_keys(keys)

    @staticmethod
    def is_terminal(hwnd: int) -> bool:
        from newgen.executor.desktop_agent import _class, _window_pid

        if _class(hwnd) in TERMINAL_CLASSES:
            return True
        try:
            import win32api
            import win32process

            handle = win32api.OpenProcess(0x1000, False, _window_pid(hwnd))
            try:
                from pathlib import Path

                name = Path(win32process.GetModuleFileNameEx(handle, 0)).stem.lower()
            finally:
                win32api.CloseHandle(handle)
            return name in TERMINAL_PROCESSES
        except Exception:
            return False

    def _uia_selection(self, hwnd: int) -> str:
        """The selection through the app's TextPattern: no keystrokes, clipboard untouched."""
        try:
            auto = self.desktop._automation()
            uia = self.desktop._uia
            root = auto.ElementFromHandle(hwnd)
            cond = auto.CreatePropertyCondition(P_TEXT_PATTERN_AVAILABLE, True)
            found = root.FindAll(uia.TreeScope_Subtree, cond)
        except Exception as e:
            logger.debug("No TextPattern elements: %s", e)
            return ""
        for i in range(min(found.Length, 25)):
            try:
                pattern = found.GetElement(i).GetCurrentPattern(TEXT_PATTERN)
                if not pattern:
                    continue
                text_pattern = pattern.QueryInterface(uia.IUIAutomationTextPattern)
                ranges = text_pattern.GetSelection()
                parts = [ranges.GetElement(j).GetText(MAX_CHARS) for j in range(ranges.Length)]
                text = "".join(parts)
                if text.strip():
                    return text
            except Exception as e:
                logger.debug("TextPattern selection failed: %s", e)
        return ""

    def _copy_selection(self, hwnd: int) -> str:
        from newgen.executor.desktop_agent import activate

        if self.is_terminal(hwnd):
            return ""  # Ctrl+C would stop the program running in the terminal
        saved = self.clipboard.get()
        before = self.clipboard.sequence()
        activate(hwnd)
        text = ""
        for attempt in range(2):  # a busy or just-opened app may miss the first Ctrl+C
            self._press("ctrl+c")
            for _ in range(24):
                time.sleep(0.05)
                if self.clipboard.sequence() != before:
                    text = self.clipboard.get()
                    break
            if text:
                break
        if text:
            self.clipboard.set(saved)  # leave the user's clipboard as it was
        return text

    def read(self) -> tuple[str, int]:
        """(selected text, its window). Runs on the UI Automation worker."""
        hwnd = self.desktop.tracker.current()
        if not hwnd:
            return "", 0
        text = self._uia_selection(hwnd) or self._copy_selection(hwnd)
        self.last_source = hwnd
        return text[:MAX_CHARS], hwnd

    def _replace(self, text: str) -> str:
        from newgen.executor.desktop_agent import _title, activate

        hwnd = self.last_source or self.desktop.tracker.current()
        if not hwnd:
            raise ToolError("No app window to put the text in.")
        if self.is_terminal(hwnd):
            raise ToolError("That's a terminal: pasting there could run commands. Copy the text instead.")
        saved = self.clipboard.get()
        self.clipboard.set(text)
        activate(hwnd)
        self._press("ctrl+v")
        time.sleep(0.3)  # let the app read the clipboard before restoring it
        self.clipboard.set(saved)
        return _title(hwnd)

    # ------------------------------------------------------------------ tools

    async def get_selection(self, target: str = "", value: str = "") -> ToolResult:
        text, hwnd = await self.desktop._run(self.read)
        if not text.strip():
            raise ToolError("No text is selected in the user's window. Ask them to select the text first.")
        from newgen.executor.desktop_agent import _title

        return ToolResult(text=f"Selected text in \"{_title(hwnd)}\":\n\"\"\"\n{text}\n\"\"\"", kind=ResultKind.TEXT,
                          title="Selected text", data={"source": "selection"})

    async def replace_selection(self, target: str = "", value: str = "") -> str:
        text = target or value
        if not text:
            raise ToolError("Give the new text.")
        window = await self.desktop._run(self._replace, text)
        return f"Replaced the selected text in \"{window}\" (Ctrl+Z there undoes it)."

    async def read_text(self) -> str:
        """For the quick-action hotkey."""
        text, _ = await self.desktop._run(self.read)
        return text
