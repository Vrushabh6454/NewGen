"""Registry tools → function-calling schemas, and the model's arguments → (target, value).

Registry handlers take two strings, `target` and `value`. Models work better with
named, typed parameters, so each built-in tool gets a schema here (`path`,
`content`, `command`, ...) and a mapping back onto target/value. Tools that carry
their own JSON schema (MCP tools, via `ToolDescriptor.parameters`) receive the
arguments as a JSON object in `value`. Unknown tools fall back to a generic
target/value schema built from the descriptor.

Validation happens here too — deterministic rules at the tool boundary, not in
intent detection. Errors go back to the model as the tool's result so it can fix
the call or ask the user.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from newgen.core.contracts import ToolDescriptor


@dataclass(frozen=True)
class Param:
    name: str
    description: str
    maps_to: str = "target"            # "target" or "value"
    type: str = "string"               # JSON schema type
    required: bool = True
    full_path: bool = False            # must be an absolute path (no guessing a folder)
    parent_must_exist: bool = False    # creating something needs an existing parent folder
    enum: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Spec:
    params: tuple[Param, ...] = ()
    description: str = ""              # overrides the descriptor's description when set


_PATH = "Full path, or one starting with a known folder, e.g. Desktop\\notes.txt"
_ASK_FOR_PATH = ("needs a full path, or one starting with a known folder such as Desktop\\file.txt. "
                 "If the user didn't say where, ask them with ask_user instead of choosing a folder.")

SPECS: dict[str, Spec] = {
    "app.launch": Spec((Param("app", "App name as the user would say it, e.g. 'notepad', 'chrome', 'spotify'"),),
                       "Open an application."),
    "window.list": Spec((), "List the open windows (title and program)."),
    "window.control": Spec((Param("window", "Program or part of the window title, e.g. 'notepad', 'chrome', "
                                            "'budget.xlsx'"),
                            Param("action", "close / minimize / maximize / restore / focus (bring to front); "
                                            "close_all or minimize_all for every matching window",
                                  maps_to="value", enum=("close", "close_all", "minimize", "minimize_all",
                                                         "maximize", "restore", "focus"))),
                           "Close, minimize, maximize, restore or bring to front an open window. Closing is like "
                           "clicking X: the app still asks to save unsaved work."),
    "screen.read": Spec((Param("page", "Page of the list (default 1)", type="integer", required=False),),
                        "See the window the user is working in: its controls with ids like d12, and the other "
                        "open windows (w2, w3...). Call it before acting in a desktop app."),
    "screen.click": Spec((Param("element", "Control id from screen_read, e.g. d12 (or its visible name)"),),
                         "Click a control in the user's window."),
    "system.volume": Spec((Param("level", "0-100, or up, down, mute, unmute"),),
                          "Set the speaker volume."),
    "system.media": Spec((Param("action", "play_pause = pause or resume; next = skip to the next song; previous = "
                                "go back a song; stop = stop playing completely",
                                enum=("play_pause", "next", "previous", "stop")),),
                         "Play/pause, skip or go back in whatever music or video is playing."),
    "system.brightness": Spec((Param("level", "0-100, or up, down"),), "Set the screen brightness."),
    "system.dark_mode": Spec((Param("state", "on or off", enum=("on", "off", "toggle")),),
                             "Turn Windows dark mode on or off."),
    "system.radio": Spec((Param("radio", "Which radio", enum=("wifi", "bluetooth")),
                          Param("state", "on or off", maps_to="value", enum=("on", "off"))),
                         "Turn Wi-Fi or Bluetooth on or off."),
    "system.screenshot": Spec((Param("what", "Whole screen or just the user's window", enum=("screen", "window"),
                                     required=False),),
                              "Take a screenshot and save it to Pictures\\Screenshots."),
    "system.lock": Spec((), "Lock the PC."),
    "system.power": Spec((Param("action", "What to do with the PC",
                                enum=("shutdown", "restart", "sleep", "sign_out", "cancel")),),
                         "Shut down, restart, sleep or sign out of the PC (the user approves first; shutdown and "
                         "restart wait 30 s and can be cancelled), or cancel a pending one."),
    "newgen.quit": Spec((), "Close NewGen itself (this assistant), not the PC. The user approves first."),
    "system.status": Spec((), "Battery, volume, brightness, dark mode, Wi-Fi and Bluetooth state."),
    "text.get_selection": Spec((), "Get the text the user has selected in their app (for 'this', 'the selected "
                                   "text')."),
    "text.replace_selection": Spec((Param("text", "The new text that replaces the selection"),),
                                   "Put new text in place of the user's selection, e.g. after rewriting or "
                                   "translating it. Only when the user asked to change the selected text. Keep "
                                   "the meaning, the person (I/you/he) and the facts; change only what was asked."),
    "screen.press": Spec((Param("keys", "Keys to press, e.g. 'ctrl+s', 'enter', 'alt+tab', 'f5'"),),
                         "Press keys in the user's window (the app in front, never NewGen)."),
    "screen.switch_window": Spec((Param("window", "Window id from screen_read, e.g. w2 (or part of its title)"),),
                                 "Bring another open window to the front."),
    "screen.type": Spec((Param("text", "Text to type", maps_to="value"),
                         Param("into", "Field id from screen_read, e.g. d9 (optional: the focused field)",
                               required=False)),
                        "Type text into the focused field (or the named field)."),
    "screen.scroll": Spec((Param("direction", "Scroll direction", enum=("up", "down")),
                           Param("amount", "Mouse-wheel clicks (default 3)", maps_to="value", type="integer",
                                 required=False)),
                          "Scroll the screen."),
    "file.read": Spec((Param("path", _PATH, full_path=True),), "Read a text file."),
    "file.write": Spec((Param("path", _PATH, full_path=True, parent_must_exist=True),
                        Param("content", "The complete file content", maps_to="value", required=False)),
                       "Create a text file, or REPLACE everything in an existing one (the old version is "
                       "backed up). To add to a file, use file_append."),
    "file.append": Spec((Param("path", _PATH, full_path=True, parent_must_exist=True),
                         Param("text", "Text to add at the end", maps_to="value")),
                        "Add text to the end of a file, keeping its existing content."),
    "file.delete": Spec((Param("path", _PATH, full_path=True),), "Delete a file (moved to NewGen's trash, undoable)."),
    "file.list": Spec((Param("path", "Full folder path", full_path=True),),
                      "List a folder's files and subfolders with sizes."),
    "file.mkdir": Spec((Param("path", "Full folder path to create", full_path=True, parent_must_exist=True),),
                       "Create a folder (its parent folder must exist)."),
    "file.move": Spec((Param("source", _PATH, full_path=True),
                       Param("destination", "Full destination path (file or folder)", maps_to="value", full_path=True)),
                      "Move or rename a file or folder."),
    "file.copy": Spec((Param("source", _PATH, full_path=True),
                       Param("destination", "Full destination path (file or folder)", maps_to="value", full_path=True)),
                      "Copy a file."),
    "file.search": Spec((Param("query", "What to look for, e.g. 'invoice pdf from last week'"),),
                        "Find files on this PC by name, type or date."),
    "terminal.run": Spec((Param("command", "A cmd.exe command line (for PowerShell use powershell_run)"),),
                         "Run a cmd.exe command and return its output."),
    "python.run": Spec((Param("code", "Python 3 code that print()s the result. Open files by their path inside "
                                      "the code (e.g. open(r'C:\\...\\data.csv')); never paste a file's content"),),
                       ""),
    "python.run_file": Spec((Param("path", "Full path of the .py file", full_path=True),
                             Param("args", "Command-line arguments (optional)", maps_to="value", required=False)),
                            "Run a saved Python script and show what it prints."),
    "powershell.run": Spec((Param("script", "PowerShell script; output what you need (e.g. with Format-List)"),),
                           ""),
    "memory.remember": Spec((Param("fact", "The fact as a full sentence, e.g. 'The user works as a data analyst.'"),
                             Param("kind", "profile: who the user is (name, family, pets, job, home); preference: "
                                   "how they like things done; note: anything else worth keeping",
                                   maps_to="value", enum=("profile", "preference", "note"), required=False)),
                            "Save a lasting fact or preference about the user for future conversations. "
                            "Not for passing remarks, moods or one-off details."),
    "memory.forget": Spec((Param("which", "Words from the saved fact"),), "Forget a saved fact."),
    "app.close": Spec((Param("app", "App name or window title, e.g. 'notepad'"),),
                      "Close an app's windows, like clicking ✕ (apps still ask about unsaved work)."),
    "file.open": Spec((Param("path", _PATH, full_path=True),),
                      "Open a file in its default app (PDF viewer, Word, photos...), like double-clicking it."),
    "file.search_content": Spec((Param("about", "What the document says, e.g. 'budget for the Goa trip'"),),
                                "Find the user's documents (Documents and Desktop) by what is written inside "
                                "them. Use file_search to find files by name or date."),
    "memory.search": Spec((Param("query", "What to look for, e.g. 'database choice' (empty: everything in the "
                                 "time range)", required=False),
                           Param("when", "Optional time, e.g. 'yesterday', 'last week', 'in September'",
                                 maps_to="value", required=False)),
                          "Search earlier conversations with the user (before this chat): what was discussed, "
                          "decided or done. Use it when the user refers to something from before."),
    "web.search": Spec((Param("query", "Search query"),
                        Param("max_results", "1-10 (default 5)", maps_to="value", type="integer", required=False)),
                       "Search the web; returns titles, links and snippets."),
    "web.fetch": Spec((Param("url", "Page URL"),), "Download a web page and return its main text."),
    "browser.navigate": Spec((Param("url", "Page URL"),),
                             "Open a page in the visible browser (for sites you interact with; it stays signed "
                             "in between tasks). Returns the page's controls with ids like e12."),
    "browser.read_page": Spec((Param("page", "Page of the list (default 1)", type="integer", required=False),),
                              "List the open page's headings, links, buttons and fields with ids like e12."),
    "browser.click": Spec((Param("element", "Element id from the page list, e.g. e12 (or its visible text)"),),
                          "Click a link or button on the browser page."),
    "browser.type": Spec((Param("field", "Field id, e.g. e3 (or its label)"),
                          Param("text", "Text to type (replaces what's there)", maps_to="value")),
                         "Type into one field on the browser page."),
    "browser.select": Spec((Param("field", "Dropdown id, e.g. e5 (or its label)"),
                            Param("option", "The option to choose, as shown", maps_to="value")),
                           "Choose an option in a dropdown."),
    "browser.check": Spec((Param("field", "Checkbox or radio id (or its label)"),
                           Param("checked", "true to tick, false to untick", maps_to="value", type="boolean",
                                 required=False)),
                          "Tick or untick a checkbox or radio button."),
    "browser.press": Spec((Param("key", "Key to press", enum=("enter", "escape", "tab", "pagedown", "pageup",
                                                              "arrowdown", "arrowup", "space")),),
                          "Press a key in the browser page (e.g. Enter to run a search)."),
    "browser.scroll": Spec((Param("direction", "Scroll direction", enum=("up", "down")),),
                           "Scroll the browser page and list what's in view."),
    "browser.back": Spec((), "Go back to the previous page."),
    "browser.tabs": Spec((), "List the browser's open tabs."),
    "browser.switch_tab": Spec((Param("tab", "Tab number from browser_tabs", type="integer"),),
                               "Switch to another browser tab."),
    "browser.fill_form": Spec((Param("fields", "Field id (or label) to value, e.g. {\"e3\": \"Asha Rao\", "
                                     "\"e5\": \"India\", \"e6\": true}", type="object"),),
                              "Fill several form fields at once and get a preview. Nothing is sent: submit "
                              "with browser_submit after checking the preview. Never fills passwords, card "
                              "numbers or security codes (the user types those)."),
    "browser.submit": Spec((Param("button", "The form's submit button id, e.g. e7"),),
                           "Send a filled form. The user is asked to approve first."),
    "browser.extract_text": Spec((), "Get the visible text of the open browser page."),
    "browser.close": Spec((), "Close the browser."),
    "remind.set": Spec((Param("text", "What to remind the user about"),
                        Param("when", "When, e.g. 'in 20 minutes', 'at 5pm', 'tomorrow at 9'", maps_to="value")),
                       "Set a reminder; NewGen notifies the user at that time."),
    "remind.list": Spec((), "List pending reminders."),
    "remind.cancel": Spec((Param("which", "Reminder id or words from it"),), "Cancel a reminder."),
}

_HINT = re.compile(r"\s*\((?:target|value)\s*=.*?\)", re.I)


# Names the model sees for a few tools. Small models pick tools largely by name: asked to
# "create a python file that prints X", they reached for "python_run" and ran the code instead.
FUNCTION_NAMES = {
    "python.run": "compute_with_python",
    "python.run_file": "run_python_file",
}


# Facts appended to a tool's successful result, so the model doesn't misread what happened.
RESULT_NOTES = {
    "python.run": "(This only ran the code in a temporary place; nothing was saved to a file.)",
}


def function_name(tool_name: str) -> str:
    """Registry name → a function name every provider accepts ([A-Za-z0-9_-], ≤ 64)."""
    return FUNCTION_NAMES.get(tool_name) or re.sub(r"[^A-Za-z0-9_-]", "_", tool_name)[:64]


# Extra guidance appended to a tool's own description (the model reads these when choosing tools).
NOTES: dict[str, str] = {
    "python.run": "NOT for requests to create, write or save a script or file (use file_write for those, and "
                  "ask_user first if no folder was given); never run code just to test it. To run a saved "
                  ".py file, use run_python_file. Use only when you need a computed result.",
    "powershell.run": "Not for creating files the user asked for: use file_write.",
}


def _description(desc: ToolDescriptor, spec: Spec | None) -> str:
    text = (spec.description if spec and spec.description else _HINT.sub("", desc.description)).strip()
    if desc.name in NOTES:  # first, where small models pay most attention
        text = NOTES[desc.name] + " " + text
    if desc.requires_confirmation or desc.risk_tier.value == "high":
        text += " The user is asked to approve it first."
    return text


def tool_schema(desc: ToolDescriptor) -> dict[str, Any]:
    """The OpenAI-style function schema for one registry tool."""
    spec = SPECS.get(desc.name)
    parameters: dict[str, Any]
    own = getattr(desc, "parameters", None)
    if own:
        parameters = own
    elif spec is not None:
        props: dict[str, Any] = {}
        for p in spec.params:
            prop: dict[str, Any] = {"type": p.type, "description": p.description}
            if p.enum:
                prop["enum"] = list(p.enum)
            props[p.name] = prop
        parameters = {"type": "object", "properties": props,
                      "required": [p.name for p in spec.params if p.required]}
    else:
        props = {name: {"type": "string"} for name in (desc.inputs or ["target"])}
        required = [r for r in desc.required_inputs if "|" not in r and r in props]
        parameters = {"type": "object", "properties": props, "required": required}
    return {"type": "function",
            "function": {"name": function_name(desc.name), "description": _description(desc, spec),
                         "parameters": parameters}}


_FOLDERS: dict[str, str] | None = None
_FOLDER_GUIDS = {
    "Desktop": "{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}",
    "Documents": "{FDD39AD0-238F-46AF-ADB4-6C85480369C7}",
    "Downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
    "Pictures": "{33E28130-4E1E-4676-835A-98395C3BC3BB}",
    "Music": "{4BD8D571-6D19-48D3-BE97-422220080E43}",
    "Videos": "{18989B1D-99B5-455B-841C-AB7C74E4DDFC}",
}


def known_folders() -> dict[str, str]:
    """The user's real Desktop/Documents/... paths (handles OneDrive redirection), plus Home."""
    global _FOLDERS
    if _FOLDERS is not None:
        return _FOLDERS
    home = Path.home()
    folders = {"Home": str(home)}
    for name, guid in _FOLDER_GUIDS.items():
        path = ""
        if os.name == "nt":
            try:
                import ctypes
                import uuid as _uuid
                from ctypes import wintypes

                class GUID(ctypes.Structure):
                    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                                ("Data4", ctypes.c_ubyte * 8)]

                u = _uuid.UUID(guid)
                g = GUID(u.time_low, u.time_mid, u.time_hi_version, (ctypes.c_ubyte * 8)(*u.bytes[8:]))
                out = ctypes.c_wchar_p()
                if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(g), 0, None, ctypes.byref(out)) == 0:
                    path = out.value or ""
                    ctypes.windll.ole32.CoTaskMemFree(out)
            except Exception:
                path = ""
        folders[name] = path or str(home / name)
    _FOLDERS = folders
    return folders


def _expand(path: str) -> str:
    """Expand ~, %VARS% and a leading known-folder name ("Desktop/x.txt" → the real Desktop)."""
    text = os.path.expandvars(os.path.expanduser(path.strip().strip("\"'")))
    head, _, rest = re.sub(r"^[\\/]+", "", text).partition("\\" if "\\" in text else "/")
    if not Path(text).is_absolute():
        for name, real in known_folders().items():
            if head.lower() in (name.lower(), "my " + name.lower()):
                return str(Path(real) / rest) if rest else real
    return text


def is_full_path(path: str) -> bool:
    p = Path(_expand(path))
    return p.is_absolute() and (os.name != "nt" or bool(p.drive))


@dataclass
class MappedCall:
    tool: str
    target: str = ""
    value: str = ""
    error: str = ""                    # set when the call is invalid; send it back to the model
    args: dict[str, Any] = field(default_factory=dict)


def map_call(desc: ToolDescriptor, args: dict[str, Any]) -> MappedCall:
    """Validate the model's arguments and convert them to the handler's (target, value)."""
    call = MappedCall(tool=desc.name, args=args)
    if getattr(desc, "parameters", None):
        call.value = json.dumps(args, ensure_ascii=False)
        return call
    spec = SPECS.get(desc.name)
    if spec is None:
        call.target = str(args.get("target", "") or "")
        call.value = str(args.get("value", "") or "")
        missing = [r for r in desc.required_inputs if "|" not in r and not str(args.get(r, "")).strip()]
        if missing:
            call.error = f"Missing required argument(s): {', '.join(missing)}."
        return call

    known = {p.name for p in spec.params}
    unknown = [k for k in args if k not in known]
    for p in spec.params:
        raw = args.get(p.name)
        text = "" if raw is None else (json.dumps(raw) if isinstance(raw, (dict, list)) else str(raw))
        if not text.strip():
            if p.required:
                call.error = f"Missing required argument '{p.name}'."
                if p.full_path:
                    call.error += " This tool " + _ASK_FOR_PATH
                return call
            continue
        if p.full_path:
            if not is_full_path(text):
                call.error = f"'{p.name}' was '{text}', but this tool {_ASK_FOR_PATH}"
                return call
            # normpath also fixes doubled separators some models emit (C:\\notes\\a.txt); UNC paths survive
            text = os.path.normpath(_expand(text))
            if p.parent_must_exist and not Path(text).parent.is_dir():
                call.error = (f"The folder {Path(text).parent} doesn't exist. Use a folder that exists, create it "
                              "first with file_mkdir if the user asked for it, or ask the user.")
                return call
        if p.enum and text.lower() not in p.enum:
            call.error = f"'{p.name}' must be one of {', '.join(p.enum)}."
            return call
        if p.maps_to == "value":
            call.value = text
        else:
            call.target = text
    if unknown and not spec.params:
        call.error = ""  # tools without parameters: ignore stray arguments
    return call
