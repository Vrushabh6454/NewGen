"""Seeing and using desktop apps the way the browser agent uses web pages.

* **The right window.** A small watcher remembers the last window the user used that isn't
  NewGen, so "what's on my screen" reads *that* window, not NewGen's own input box.
* **Element ids.** `screen.read` lists the window's controls through UI Automation:
      [window] demo.txt - Notepad · other windows: [w2] Instagram - Brave, [w3] Settings
      [d3] menuitem "File"
      [d9] document "Text editor" value="Artificial intelligence is…"
  One batched UI Automation call (≈0.3 s for 800 elements), only visible elements.
* **Acting by id.** click / type / press / scroll / switch window. Clicks use UI Automation
  actions (Invoke, Toggle, Select, Expand) and fall back to a real mouse click; keys and typing
  always go to the target window, never to NewGen. Each action reports what changed.
* **Same safety rules as the browser.** Pay/buy/order buttons are blocked; send, delete, post,
  submit and confirm need approval; password fields are never typed into; risky shortcuts
  (Alt+F4, Ctrl+W, Delete…) need approval; NewGen's own windows are never touched.

UI Automation runs on one worker thread (multithreaded COM apartment), so a slow app never
freezes the notch.
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from types import SimpleNamespace
from typing import Any, Callable

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError
from newgen.executor.browser_agent import PAYMENT

# Buttons that send, delete or undo something for the user (desktop apps: "Apply" or "OK" in a
# settings dialog are ordinary, so the list is narrower than the browser's).
DESKTOP_CONSEQUENTIAL = re.compile(
    r"\b(send|post|publish|tweet|delete|remove|erase|discard|submit|transfer|unsubscribe|uninstall|format"
    r"|empty recycle bin|sign out|log out|reset|factory reset|don'?t save)\b", re.I)

logger = logging.getLogger(__name__)

PAGE_ITEMS = 50
REPORT_ITEMS = 30
SHELL_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Windows.UI.Core.CoreWindow",
                 "#32768", "tooltips_class32", "SysShadow"}  # desktop, taskbar, menus, tooltips
HIDDEN_TITLES = {"NVIDIA GeForce Overlay", "Program Manager", "Windows Input Experience"}

# UI Automation ids
P_NAME, P_TYPE, P_RECT, P_ENABLED, P_OFFSCREEN, P_PASSWORD, P_FOCUS = 30005, 30003, 30001, 30010, 30022, 30019, 30008
P_AUTOID, P_VALUE, P_READONLY, P_TOGGLE, P_SELECTED, P_EXPAND, P_CLASS = 30011, 30045, 30046, 30086, 30079, 30070, 30012
P_HWND = 30020
PROPS = (P_NAME, P_TYPE, P_RECT, P_ENABLED, P_OFFSCREEN, P_PASSWORD, P_FOCUS, P_AUTOID, P_VALUE, P_READONLY,
         P_TOGGLE, P_SELECTED, P_EXPAND, P_CLASS, P_HWND)
BM_CLICK = 0x00F5
INVOKE, SELECTION_ITEM, VALUE, EXPAND_COLLAPSE, TOGGLE = 10000, 10010, 10002, 10005, 10015

ROLES = {
    50000: "button", 50002: "checkbox", 50003: "combobox", 50004: "textbox", 50005: "link", 50006: "image",
    50007: "listitem", 50011: "menuitem", 50013: "radio", 50015: "slider", 50016: "spinner", 50019: "tab",
    50020: "text", 50024: "treeitem", 50029: "dataitem", 50030: "document", 50031: "splitbutton",
    50035: "headeritem", 50037: "titlebar", 50032: "window", 50033: "pane", 50026: "group",
}
INTERACTIVE = {"button", "checkbox", "combobox", "textbox", "link", "listitem", "menuitem", "radio", "slider",
               "spinner", "tab", "treeitem", "dataitem", "document", "splitbutton", "headeritem"}
TEXT_ROLES = {"text"}
TOGGLE_STATE = {0: "unchecked", 1: "checked", 2: "mixed"}
_REF = re.compile(r"^\[?([dwo]\d+)\]?$", re.I)
CALL_TIMEOUT = 20.0     # seconds before a non-responding app is given up on
DESCRIBE_TIMEOUT = 5.0
OCR_BELOW = 6          # read the window's text from a screenshot when it exposes fewer named controls
OCR_MIN_CONFIDENCE = 55

RISKY_KEYS = {"alt+f4": "closes the window", "ctrl+w": "closes the tab or document", "ctrl+q": "quits the app",
              "delete": "deletes the selection", "shift+delete": "deletes permanently",
              "ctrl+shift+delete": "clears browsing data", "ctrl+d": "may delete or bookmark"}

user32 = ctypes.windll.user32 if os.name == "nt" else None
if os.name == "nt":
    import comtypes  # noqa: F401 - imported here, on the main thread, so its COM set-up happens there

def init_worker_com() -> None:
    """Multithreaded COM for a worker thread, set up directly (not through comtypes' import-time
    initialisation, which would pick the importing thread's mode)."""
    if os.name == "nt":
        ctypes.windll.ole32.CoInitializeEx(None, 0x0)  # S_FALSE / RPC_E_CHANGED_MODE are fine




# ---------------------------------------------------------------- windows


def _own_pid() -> int:
    return os.getpid()


def _window_pid(hwnd: int) -> int:
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


def _title(hwnd: int) -> str:
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def _class(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def _cloaked(hwnd: int) -> bool:
    try:
        value = ctypes.c_int(0)
        ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(value), ctypes.sizeof(value))
        return bool(value.value)
    except Exception:
        return False


def is_user_window(hwnd: int) -> bool:
    """A visible app window the user could be working in (not NewGen, not the shell)."""
    if not hwnd or not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
        return False
    if _window_pid(hwnd) == _own_pid() or _class(hwnd) in SHELL_CLASSES:
        return False
    ex_style = user32.GetWindowLongW(hwnd, -20)
    if ex_style & 0x80:  # WS_EX_TOOLWINDOW
        return False
    title = _title(hwnd)
    return bool(title) and title not in HIDDEN_TITLES and not _cloaked(hwnd)


def list_user_windows() -> list[tuple[int, str]]:
    """Top-level app windows, front to back."""
    out: list[tuple[int, str]] = []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def visit(hwnd: int, _: int) -> bool:
        if is_user_window(hwnd):
            out.append((int(hwnd), _title(hwnd)))
        return True

    user32.EnumWindows(proc(visit), 0)
    return out


class WindowTracker:
    """Remembers the last window the user worked in that isn't NewGen."""

    def __init__(self, interval: float = 0.4) -> None:
        self.interval = interval
        self.last_hwnd = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        if os.name != "nt" or (self._thread is not None and self._thread.is_alive()):
            return
        self._thread = threading.Thread(target=self._run, name="window-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def note(self) -> int:
        hwnd = int(user32.GetForegroundWindow() or 0)
        if is_user_window(hwnd):
            self.last_hwnd = hwnd
        return self.last_hwnd

    def current(self) -> int:
        """The user's window: the foreground one unless that's NewGen, else the last one."""
        self.note()
        if self.last_hwnd and not user32.IsWindow(self.last_hwnd):
            self.last_hwnd = 0
        if not self.last_hwnd:
            windows = list_user_windows()
            self.last_hwnd = windows[0][0] if windows else 0
        return self.last_hwnd

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.note()
            except Exception as e:  # never let the watcher die
                logger.debug("Window tracker: %s", e)


_shared_tracker: WindowTracker | None = None


def shared_tracker() -> WindowTracker:
    """One watcher per process, however many kernels exist (tests make hundreds)."""
    global _shared_tracker
    if _shared_tracker is None:
        _shared_tracker = WindowTracker()
    return _shared_tracker


# ---------------------------------------------------------------- input


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


KEYEVENTF_KEYUP, KEYEVENTF_UNICODE = 0x2, 0x4
VK = {"ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B, "enter": 0x0D, "return": 0x0D,
      "tab": 0x09, "escape": 0x1B, "esc": 0x1B, "space": 0x20, "backspace": 0x08, "delete": 0x2E, "del": 0x2E,
      "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22, "up": 0x26, "down": 0x28, "left": 0x25,
      "right": 0x27, "insert": 0x2D, **{f"f{i}": 0x6F + i for i in range(1, 13)}}


def _send(inputs: list[_INPUT]) -> None:
    arr = (_INPUT * len(inputs))(*inputs)
    user32.SendInput(len(inputs), arr, ctypes.sizeof(_INPUT))


# Navigation keys live on the extended part of the keyboard: without the flag, Windows treats
# them as the number-pad keys and Shift+Home, End or the arrows don't act as expected.
EXTENDED_KEYS = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B}


def _key(vk: int, up: bool = False) -> _INPUT:
    flags = (KEYEVENTF_KEYUP if up else 0) | (0x1 if vk in EXTENDED_KEYS else 0)
    scan = user32.MapVirtualKeyW(vk, 0) if user32 is not None else 0
    return _INPUT(type=1, u=_INPUTUNION(ki=_KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags)))


def parse_keys(keys: str) -> list[int]:
    """"ctrl+shift+s" -> virtual-key codes, modifiers first."""
    codes = []
    for part in keys.lower().replace(" ", "").split("+"):
        if part in VK:
            codes.append(VK[part])
        elif len(part) == 1 and part.isalnum():
            codes.append(ord(part.upper()))
        else:
            raise ToolError(f"Unknown key '{part}'. Use names like ctrl, alt, shift, enter, tab, f5, a-z, 0-9.")
    return codes


def press_keys(keys: str) -> None:
    codes = parse_keys(keys)
    _send([_key(c) for c in codes] + [_key(c, up=True) for c in reversed(codes)])


def type_unicode(text: str) -> None:
    inputs: list[_INPUT] = []
    for ch in text:
        if ch == "\n":
            inputs += [_key(VK["enter"]), _key(VK["enter"], up=True)]
            continue
        data = ch.encode("utf-16-le")
        for i in range(0, len(data), 2):
            unit = int.from_bytes(data[i:i + 2], "little")
            for flags in (KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP):
                inputs.append(_INPUT(type=1, u=_INPUTUNION(ki=_KEYBDINPUT(wVk=0, wScan=unit, dwFlags=flags))))
    for i in range(0, len(inputs), 200):
        _send(inputs[i:i + 200])


def mouse_click(x: int, y: int) -> None:
    user32.SetCursorPos(int(x), int(y))
    for flag in (0x0002, 0x0004):  # left down, left up
        _send([_INPUT(type=0, u=_INPUTUNION(mi=_MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flag)))])


def mouse_wheel(x: int, y: int, clicks: int) -> None:
    user32.SetCursorPos(int(x), int(y))
    delta = ctypes.c_uint32(clicks * 120).value
    _send([_INPUT(type=0, u=_INPUTUNION(mi=_MOUSEINPUT(dx=0, dy=0, mouseData=delta, dwFlags=0x0800)))])


def activate(hwnd: int) -> None:
    """Bring a window to the front so input goes to it (not to NewGen)."""
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    if user32.GetForegroundWindow() != hwnd:
        _send([_key(VK["alt"]), _key(VK["alt"], up=True)])  # lets this process change the foreground
        user32.SetForegroundWindow(hwnd)
        time.sleep(0.15)


# ---------------------------------------------------------------- the agent


def format_item(it: dict[str, Any]) -> str:
    parts = [f"[{it['ref']}] {it['role']}"]
    if it.get("name"):
        parts.append('"' + it["name"].replace('"', "'") + '"')
    if it.get("value"):
        parts.append('value="' + ("(hidden)" if it.get("password") else it["value"].replace('"', "'")) + '"')
    for flag in ("state", "expanded"):
        if it.get(flag):
            parts.append(it[flag])
    if it.get("disabled"):
        parts.append("disabled")
    if it.get("focused"):
        parts.append("(focused)")
    if it.get("password"):
        parts.append("(password: only the user types this)")
    return " ".join(parts)


def _clip(text: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


class DesktopAgent:
    """Screen tools for the agent: read, click, type, press, scroll, switch window."""

    def __init__(self, tracker: WindowTracker | None = None, fallback: dict[str, Callable[..., Any]] | None = None,
                 on_target: Callable[[Any, str], None] | None = None, ocr: Any = None) -> None:
        self.tracker = tracker or shared_tracker()
        self.ocr = ocr  # perception.ocr.OCRPerception, for apps without readable controls
        self.fallback = fallback or {}          # old description-based handlers (grounding, OCR)
        self.on_target = on_target
        self.highlight_delay = 0.35
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="desktop-uia",
                                        initializer=self._init_com)
        self._auto: Any = None
        self._uia: Any = None
        self._refs: dict[str, Any] = {}
        self._items: dict[str, dict[str, Any]] = {}
        self._ids: dict[tuple[int, ...], str] = {}
        self._counter = 0
        self._windows: dict[str, tuple[int, str]] = {}
        self._hwnd = 0
        self._last_keys: list[tuple[str, str]] = []

    # ------------------------------------------------------------- plumbing

    @staticmethod
    def _init_com() -> None:
        """Multithreaded COM, so elements stay usable from the helper thread that runs actions
        which may block (see _call_with_timeout)."""
        init_worker_com()

    def _automation(self) -> Any:
        if self._auto is None:
            import comtypes.client

            self._uia = comtypes.client.GetModule("UIAutomationCore.dll")
            self._auto = comtypes.client.CreateObject("{ff48dba4-60ef-4201-aa87-54103eef594e}",
                                                      interface=self._uia.IUIAutomation)
            try:
                user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # match UIA's physical pixels
            except Exception:
                pass
        return self._auto

    async def _run(self, fn: Callable[..., Any], *args: Any) -> Any:
        if os.name != "nt":
            raise ToolError("Desktop control works on Windows only.")
        future = asyncio.get_running_loop().run_in_executor(self._pool, fn, *args)
        try:
            return await asyncio.wait_for(future, timeout=CALL_TIMEOUT)
        except asyncio.TimeoutError:
            self._reset_worker()
            raise ToolError("The app isn't responding (or Windows is showing a secure prompt). "
                            "Try again in a moment.") from None

    def _reset_worker(self) -> None:
        """A hung app blocked the UI Automation thread: leave it and start a fresh one."""
        logger.warning("Desktop agent: an app stopped responding; starting a new worker")
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="desktop-uia", initializer=self._init_com)
        self._auto = None
        self._refs, self._items, self._ids, self._hwnd = {}, {}, {}, 0

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        def d(name: str, description: str, inputs: list[str], required: list[str]) -> ToolDescriptor:
            return ToolDescriptor(name=name, description=description, risk_tier=RiskTier.LOW, inputs=inputs,
                                  required_inputs=required)

        return [
            d("screen.read", "List the controls in the window the user is working in, with ids like d12, and the "
              "other open windows (target = page number).", ["target"], []),
            d("screen.click", "Click a control (target = its id like d12, or a description).", ["target"], ["target"]),
            d("screen.type", "Type text into a field (target = field id or description, value = text).",
              ["target", "value"], ["value"]),
            d("screen.press", "Press keys in the user's window, e.g. ctrl+s or enter (target = keys).", ["target"],
              ["target"]),
            d("screen.scroll", "Scroll the user's window (target = up or down, value = clicks).", ["target", "value"],
              []),
            d("screen.switch_window", "Bring another window to the front (target = its id like w2, or title).",
              ["target"], ["target"]),
        ]

    def handlers(self) -> dict[str, Callable[..., Any]]:
        return {"screen.read": self.read, "screen.click": self.click, "screen.type": self.type_text,
                "screen.press": self.press, "screen.scroll": self.scroll, "screen.switch_window": self.switch_window}

    # ------------------------------------------------------------- safety

    def risk(self, action: str, target: str, value: str = "") -> tuple[RiskTier, str] | None:
        """Checked before the call runs: CRITICAL blocks it, HIGH asks the user."""
        if action == "screen.press":
            combo = target.lower().replace(" ", "")
            if combo in RISKY_KEYS:
                return RiskTier.HIGH, f"Pressing {target} {RISKY_KEYS[combo]}."
            if combo == "enter":
                focused = next((it for it in self._items.values() if it.get("focused")), None)
                if focused and focused["role"] in ("textbox", "combobox") and "search" not in focused["name"].lower():
                    return RiskTier.HIGH, f'Pressing Enter in "{focused["name"] or "the field"}" may send it.'
            return None
        el = self._items.get(self._ref(target) or "", {})
        name = el.get("name") or ("" if self._ref(target) else target)
        if action == "screen.type":
            if "\n" in value and el.get("role") != "document":
                return RiskTier.HIGH, f'Typing a line break in "{name or "the field"}" may send it.'
            return None
        if action == "screen.click" and name:
            if PAYMENT.search(name):
                return (RiskTier.CRITICAL, f'"{name}" looks like a payment or order button. Payments stay manual: '
                        f'tell the user it is ready and ask them to click "{name}" themselves.')
            if DESKTOP_CONSEQUENTIAL.search(name):
                return RiskTier.HIGH, f'Clicking "{name}" may send, delete or change something.'
        return None

    def approval_details(self, action: str, target: str, value: str = "") -> tuple[str, dict[str, Any]]:
        el = self._items.get(self._ref(target) or "", {})
        window = _title(self._hwnd) if self._hwnd else ""
        lines = [f"Window: {window}"]
        if action == "screen.press":
            lines.append(f"Keys: {target}")
        else:
            lines.append(f"Control: {el.get('name') or target}")
        if action == "screen.type" and value:
            lines.append(f"Text: {value[:300]}")
        return "", {"command": "\n".join(lines), "window": window}

    @staticmethod
    def _ref(target: str) -> str | None:
        m = _REF.match(target.strip())
        return m.group(1).lower() if m else None

    # ------------------------------------------------------------- snapshot (worker thread)

    def _snapshot(self, hwnd: int) -> dict[str, Any]:
        auto = self._automation()
        root = auto.ElementFromHandle(hwnd)
        cache = auto.CreateCacheRequest()
        for pid in PROPS:
            cache.AddProperty(pid)
        array = root.FindAllBuildCache(self._uia.TreeScope_Descendants, auto.ControlViewCondition, cache)
        if hwnd != self._hwnd:  # another window: fresh ids
            self._ids, self._refs, self._counter = {}, {}, 0
            self._hwnd = hwnd
        items: list[dict[str, Any]] = []
        refs: dict[str, Any] = {}
        seen_text: set[str] = set()
        for i in range(array.Length):
            el = array.GetElement(i)
            try:
                get = el.GetCachedPropertyValue
                if get(P_OFFSCREEN):
                    continue
                left, top, width, height = (get(P_RECT) or (0, 0, 0, 0))[:4]
                if width <= 1 or height <= 1:
                    continue
                role = ROLES.get(int(get(P_TYPE) or 0), "")
                name = _clip(get(P_NAME), 80)
                value = _clip(get(P_VALUE), 120)
                if role in TEXT_ROLES:
                    if not name or name in seen_text:
                        continue
                    seen_text.add(name)
                elif role not in INTERACTIVE or (not name and role not in ("textbox", "document", "combobox")):
                    continue
                rid = tuple(el.GetRuntimeId())
                ref = self._ids.get(rid)
                if ref is None:
                    self._counter += 1
                    ref = self._ids[rid] = f"d{self._counter}"
                item: dict[str, Any] = {"ref": ref, "role": role, "name": name,
                                        "rect": (int(left), int(top), int(width), int(height))}
                if value and value != name:
                    item["value"] = value
                native = int(get(P_HWND) or 0)
                if native and role == "button" and "button" in _class(native).lower():
                    item["hwnd"] = native  # a classic Windows button: clicked with BM_CLICK
                if not get(P_ENABLED):
                    item["disabled"] = True
                if get(P_FOCUS):
                    item["focused"] = True
                if get(P_PASSWORD):
                    item["password"] = True
                toggle = get(P_TOGGLE)
                if role in ("checkbox", "radio") and toggle in TOGGLE_STATE:
                    item["state"] = TOGGLE_STATE[toggle]
                if role in ("listitem", "tab", "treeitem", "radio", "dataitem") and get(P_SELECTED):
                    item["state"] = "selected"
                expand = get(P_EXPAND)
                if role in ("combobox", "treeitem", "menuitem", "splitbutton") and expand in (0, 1):
                    item["expanded"] = "expanded" if expand == 1 else "collapsed"
                items.append(item)
                refs[ref] = el
            except Exception as e:
                logger.debug("Skipped an element: %s", e)
        if sum(1 for it in items if it["name"]) < OCR_BELOW:
            items += self._ocr_items(hwnd)
        self._refs.update(refs)
        self._items = {it["ref"]: it for it in items}
        return {"title": _title(hwnd), "items": items}

    def _ocr_items(self, hwnd: int) -> list[dict[str, Any]]:
        """Text lines recognised in a screenshot of the window (Tesseract), as clickable items."""
        if self.ocr is None or not getattr(self.ocr, "is_available", False):
            return []
        try:
            import mss
            import pytesseract  # type: ignore[import-untyped]
            from PIL import Image

            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            box = {"left": rect.left, "top": rect.top, "width": rect.right - rect.left,
                   "height": rect.bottom - rect.top}
            if box["width"] <= 0 or box["height"] <= 0:
                return []
            with mss.mss() as grab:
                shot = grab.grab(box)
            image = Image.frombytes("RGB", shot.size, shot.rgb)
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        except Exception as e:
            logger.debug("OCR skipped: %s", e)
            return []
        lines: dict[tuple[int, int, int], list[int]] = {}
        for i, word in enumerate(data["text"]):
            if word.strip() and float(data["conf"][i]) >= OCR_MIN_CONFIDENCE:
                lines.setdefault((data["block_num"][i], data["par_num"][i], data["line_num"][i]), []).append(i)
        # Split a line where words are far apart: buttons side by side are separate things to click.
        groups: list[list[int]] = []
        for idx in lines.values():
            idx = sorted(idx, key=lambda i: data["left"][i])
            group = [idx[0]]
            for prev, cur in zip(idx, idx[1:]):
                gap = data["left"][cur] - (data["left"][prev] + data["width"][prev])
                if gap > max(12, 1.2 * max(data["height"][prev], data["height"][cur])):
                    groups.append(group)
                    group = []
                group.append(cur)
            groups.append(group)
        items = []
        for n, idx in enumerate(groups, 1):
            text = _clip(" ".join(data["text"][i] for i in idx), 80)
            if len(text) < 2:
                continue
            left = min(data["left"][i] for i in idx)
            top = min(data["top"][i] for i in idx)
            right = max(data["left"][i] + data["width"][i] for i in idx)
            bottom = max(data["top"][i] + data["height"][i] for i in idx)
            items.append({"ref": f"o{n}", "role": "text (from image)", "name": text, "ocr": True,
                          "rect": (rect.left + left, rect.top + top, right - left, bottom - top)})
        return items

    def _window_list(self, active: int) -> list[tuple[str, int, str]]:
        wins = list_user_windows()
        self._windows = {f"w{i}": (h, t) for i, (h, t) in enumerate(wins, 1)}
        return [(wid, h, t) for wid, (h, t) in self._windows.items()]

    def _render(self, snap: dict[str, Any], page: int = 1, limit: int = PAGE_ITEMS, windows: bool = True) -> str:
        items = snap["items"]
        pages = max(1, -(-len(items) // limit))
        page = min(max(1, page), pages)
        head = f"[window] {snap['title'] or '(untitled)'}"
        if windows:
            others = [f"[{wid}] {_clip(t, 40)}" for wid, h, t in self._window_list(self._hwnd) if h != self._hwnd]
            if others:
                head += " · other windows: " + ", ".join(others[:8])
        lines = [head, *(format_item(it) for it in items[(page - 1) * limit: page * limit])]
        if not items:
            lines.append("(this window shows no readable controls; it may be an image, game or custom-drawn app)")
        if page < pages:
            lines.append(f"({len(items) - page * limit} more: screen_read with page {page + 1})")
        return "\n".join(lines)

    def _read(self, page: int) -> str:
        hwnd = self.tracker.current()
        if not hwnd:
            return "No app window is open."
        return self._render(self._snapshot(hwnd), page)

    def describe(self) -> str:
        """Synchronous screen description (for "what's on my screen")."""
        from concurrent.futures import TimeoutError as FutureTimeout

        try:
            return self._pool.submit(self._read, 1).result(timeout=DESCRIBE_TIMEOUT)
        except FutureTimeout:
            self._reset_worker()
            raise

    # ------------------------------------------------------------- actions (worker thread)

    def _element(self, target: str) -> tuple[Any, dict[str, Any]]:
        ref = self._ref(target)
        if ref is None:
            # A description: match it against the current window's controls by name.
            hwnd = self.tracker.current()
            if not self._items or hwnd != self._hwnd:
                self._snapshot(hwnd)
            wanted = target.lower().strip()
            best = None
            for it in self._items.values():
                name = it["name"].lower()
                if not name:
                    continue
                score = 3 if name == wanted else 2 if wanted in name else 1 if name in wanted else 0
                if score and (best is None or score > best[0]):
                    best = (score, it["ref"])
            if best is None:
                raise LookupError(target)
            ref = best[1]
        el, item = self._refs.get(ref), self._items.get(ref)
        if item is not None and item.get("ocr"):
            return None, item  # text seen in a screenshot: acted on by position
        if el is None or item is None:
            raise ToolError(f"Element {ref} isn't in the current window list. Call screen_read for fresh ids.")
        try:
            rect = el.CurrentBoundingRectangle
            item = {**item, "rect": (rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)}
        except Exception as e:
            raise ToolError(f"Element {ref} is gone (the window changed). Call screen_read for fresh ids.") from e
        return el, item

    def _pattern(self, el: Any, pattern_id: int, interface: str) -> Any:
        try:
            unknown = el.GetCurrentPattern(pattern_id)
            return unknown.QueryInterface(getattr(self._uia, interface)) if unknown else None
        except Exception:
            return None

    def _call_with_timeout(self, fn: Callable[[], Any], seconds: float = 1.5) -> bool:
        """Some apps don't return from an action until a dialog it opened closes: don't wait."""
        done = threading.Event()
        error: list[BaseException] = []

        def run() -> None:
            init_worker_com()
            try:
                fn()
            except BaseException as e:  # reported below
                error.append(e)
            finally:
                done.set()

        threading.Thread(target=run, daemon=True).start()
        if done.wait(seconds) and error:
            raise error[0]
        return done.is_set()

    def _state(self) -> dict[str, Any]:
        fg = int(user32.GetForegroundWindow() or 0)
        return {"hwnd": self._hwnd, "title": _title(self._hwnd) if self._hwnd else "", "fg": fg,
                "keys": [(it["role"], it["name"]) for it in self._items.values()]}

    def _report(self, verb: str, before: dict[str, Any]) -> str:
        time.sleep(0.45)
        lines = [verb]
        fg = int(user32.GetForegroundWindow() or 0)
        hwnd = fg if is_user_window(fg) else self._hwnd
        if hwnd and hwnd != before["hwnd"]:
            self.tracker.last_hwnd = hwnd
            lines.append(f"A window is now in front: {_title(hwnd)}")
            try:
                lines.append(self._render(self._snapshot(hwnd), 1, REPORT_ITEMS, windows=False))
            except Exception as e:  # the app is still busy opening it
                logger.debug("New window not readable yet: %s", e)
                lines.append("(its controls aren't readable yet: call screen_read in a moment)")
            return "\n".join(lines)
        if not hwnd or not user32.IsWindow(hwnd):
            lines.append("The window closed.")
            return "\n".join(lines)
        snap = self._snapshot(hwnd)
        if snap["title"] != before["title"]:
            lines.append(f"Window title is now: {snap['title']}")
        keys = [(it["role"], it["name"]) for it in snap["items"]]
        a, b = set(before["keys"]), set(keys)
        if a and len(a ^ b) >= max(3, len(a) // 4):
            lines.append(self._render(snap, 1, REPORT_ITEMS, windows=False))
        return "\n".join(lines)

    def _highlight(self, item: dict[str, Any], action: str) -> None:
        if self.on_target is None:
            return
        x, y, w, h = item["rect"]
        try:
            self.on_target(SimpleNamespace(x=x, y=y, w=w, h=h, label=item.get("name", ""), source="desktop"), action)
            time.sleep(self.highlight_delay)
        except Exception as e:
            logger.debug("Highlight skipped: %s", e)

    def _click(self, target: str) -> str:
        el, item = self._element(target)
        before = self._state()
        activate(self._hwnd)
        self._highlight(item, "click")
        name, role = item["name"] or item["ref"], item["role"]
        how = ""
        if el is None:
            x, y, w, h = item["rect"]
            mouse_click(x + w // 2, y + h // 2)
            how = "clicked"
        elif role in ("checkbox",) and (p := self._pattern(el, TOGGLE, "IUIAutomationTogglePattern")):
            p.Toggle()
            how = "toggled"
        elif role in ("radio", "listitem", "tab", "treeitem", "dataitem") and (
                p := self._pattern(el, SELECTION_ITEM, "IUIAutomationSelectionItemPattern")):
            p.Select()
            how = "selected"
        elif item.get("hwnd"):
            # Classic buttons: a posted click returns at once. (UI Automation's Invoke waits
            # until any dialog the button opens is closed, and the app stops answering meanwhile.)
            user32.PostMessageW(item["hwnd"], BM_CLICK, 0, 0)
            how = "clicked"
        elif p := self._pattern(el, INVOKE, "IUIAutomationInvokePattern"):
            returned = self._call_with_timeout(p.Invoke)
            how = "clicked" if returned else "clicked (a dialog may have opened)"
        elif role in ("combobox", "splitbutton", "menuitem", "treeitem") and (
                p := self._pattern(el, EXPAND_COLLAPSE, "IUIAutomationExpandCollapsePattern")):
            p.Expand()
            how = "opened"
        if not how:
            x, y, w, h = item["rect"]
            mouse_click(x + w // 2, y + h // 2)
            how = "clicked"
        return self._report(f'{how.capitalize()} {role} "{name}".', before)

    def _type(self, target: str, text: str) -> str:
        if target.strip():
            el, item = self._element(target)
        else:
            focused = next((it for it in self._items.values() if it.get("focused")), None)
            if focused is None:
                raise ToolError("Say which field to type into (an id like d12).")
            el, item = self._element(focused["ref"])
        if item.get("password"):
            raise ToolError(f'"{item["name"] or "This field"}" is a password field. NewGen never types passwords: '
                            "ask the user to type it themselves.")
        before = self._state()
        activate(self._hwnd)
        self._highlight(item, "type")
        value = self._pattern(el, VALUE, "IUIAutomationValuePattern") if el is not None else None
        set_ok = False
        if value is not None and "\n" not in text:
            try:
                if not value.CurrentIsReadOnly:
                    value.SetValue(text)
                    set_ok = True
            except Exception as e:
                logger.debug("SetValue failed, typing instead: %s", e)
        if not set_ok:
            try:
                if el is None:
                    raise RuntimeError("no element")
                el.SetFocus()
            except Exception:
                x, y, w, h = item["rect"]
                mouse_click(x + w // 2, y + h // 2)
            time.sleep(0.1)
            type_unicode(text)
        how = "Set" if set_ok else "Typed into"
        return self._report(f'{how} {item["role"]} "{item["name"] or item["ref"]}".', before)

    def _press(self, keys: str) -> str:
        parse_keys(keys)  # validate before touching anything
        hwnd = self.tracker.current()
        if not hwnd:
            raise ToolError("No app window to send keys to.")
        if hwnd != self._hwnd:
            self._snapshot(hwnd)
        before = self._state()
        activate(hwnd)
        press_keys(keys)
        return self._report(f"Pressed {keys}.", before)

    def _scroll(self, direction: str, clicks: int) -> str:
        hwnd = self.tracker.current()
        if not hwnd:
            raise ToolError("No app window to scroll.")
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        activate(hwnd)
        mouse_wheel((rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2,
                    clicks if direction == "up" else -clicks)
        time.sleep(0.35)
        return f"Scrolled {direction}.\n" + self._render(self._snapshot(hwnd), 1, REPORT_ITEMS, windows=False)

    def _switch(self, target: str) -> str:
        self._window_list(self._hwnd)
        ref = self._ref(target)
        hwnd = 0
        if ref and ref in self._windows:
            hwnd = self._windows[ref][0]
        else:
            wanted = target.lower().strip()
            hwnd = next((h for h, t in self._windows.values() if wanted and wanted in t.lower()), 0)
        if not hwnd:
            raise ToolError(f"No open window matches '{target}'. Call screen_read to see the open windows.")
        activate(hwnd)
        self.tracker.last_hwnd = hwnd
        return self._render(self._snapshot(hwnd), 1, REPORT_ITEMS)

    # ------------------------------------------------------------- tools

    async def read(self, target: str = "", value: str = "") -> str:
        page = int(target) if target.strip().isdigit() else 1
        return await self._run(self._read, page)

    async def click(self, target: str = "", value: str = "") -> Any:
        try:
            return await self._run(self._click, target)
        except LookupError:
            return await self._fallback("screen.click", target, value)

    async def type_text(self, target: str = "", value: str = "") -> Any:
        if not value and target and not self._ref(target):
            target, value = "", target  # "type hello" with no field: into the focused field
        try:
            return await self._run(self._type, target, value)
        except LookupError:
            return await self._fallback("screen.type", target, value)

    async def press(self, target: str = "", value: str = "") -> str:
        return await self._run(self._press, target)

    async def scroll(self, target: str = "", value: str = "") -> str:
        direction = "up" if target.strip().lower() == "up" else "down"
        clicks = int(value) if value.strip().isdigit() else 3
        return await self._run(self._scroll, direction, clicks)

    async def switch_window(self, target: str = "", value: str = "") -> str:
        return await self._run(self._switch, target)

    async def _fallback(self, action: str, target: str, value: str) -> Any:
        handler = self.fallback.get(action)
        if handler is None:
            raise ToolError(f"Nothing in the window matches '{target}'. Call screen_read and use an id like d12.")
        result = handler(target, value)
        if asyncio.iscoroutine(result):
            result = await result
        return result
