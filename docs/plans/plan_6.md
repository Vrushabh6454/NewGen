# Plan 6: PC controls by voice, and writing anywhere

## Part 1: PC controls

New module `executor/system_controls.py`, tools the model calls (no keyword matching):

| Tool | Examples | How |
|---|---|---|
| `system.volume` | "volume to 30", "louder", "mute" | Windows Core Audio (pycaw): exact level, up/down, mute/unmute |
| `system.media` | "pause the music", "next song" | media keys (play/pause, next, previous, stop) |
| `system.brightness` | "brightness 50", "dimmer" | screen_brightness_control (laptop panel and DDC/CI monitors) |
| `system.dark_mode` | "turn on dark mode" | the Personalize registry values + a settings-change broadcast |
| `system.radio` | "Bluetooth off", "turn Wi-Fi on" | Windows radio API (no admin needed) via PowerShell |
| `system.screenshot` | "take a screenshot" | the screen (or the user's window) saved to Pictures\Screenshots, shown as a file card |
| `system.lock` | "lock my PC" | LockWorkStation |
| `system.status` | "how much battery do I have?", "what's the volume?" | battery, volume, brightness, dark mode, radios |

All LOW risk: they change settings the user can change back in a second. Shutdown and restart are
not included.

## Part 2: Write anywhere

- **Reading the selection without Ctrl+C.** The selected text in the user's window is read
  through UI Automation (TextPattern) where the app supports it; otherwise Ctrl+C is used,
  **except in terminals**, where Ctrl+C would stop a running program. The clipboard is restored
  afterwards.
- **Putting text back.** New tool `text.replace_selection`: brings the user's window back to the
  front and pastes over the selection (clipboard → Ctrl+V → clipboard restored). Ctrl+Z undoes it
  in the app.
- **By voice or typing:** with text selected, "make this more polite", "translate this to Hindi",
  "fix the grammar". The model calls `text.get_selection`, writes the new text, and calls
  `text.replace_selection`.
- **The quick-action hotkey** (Ctrl+Shift+Space) gains Fix grammar, Shorter, Professional, and a
  free box ("make it sound friendlier"). After the result, the notch shows **Replace selection**
  / **Copy**, so a quick action can also write back.

## Tests

Unit tests with fakes for every control and for selection read/replace; live tests against the
Windows Forms test window (opt-in, `NEWGEN_DESKTOP_TESTS=1`); benchmark scenarios with the local
model: volume change, selection rewrite in the test window.

## Status (2026-10-25): built

- **Part 1** `executor/system_controls.py` (+ `radios.ps1`): volume, media, brightness, dark mode,
  Wi-Fi/Bluetooth, screenshot (screen or the user's window), lock, status. Runs on its own COM
  worker thread. Extra `system-controls` (pycaw, screen-brightness-control) installed in .venv.
  Live check on the dev PC: status in 0.7 s (battery, volume, brightness, dark mode, radios);
  a volume change and restore; a screenshot.
- **Part 2** `executor/text_selection.py`: `text.get_selection` (UI Automation TextPattern first;
  Ctrl+C only outside terminals, clipboard restored), `text.replace_selection` (paste over the
  selection, clipboard restored; refused in terminals). The quick-action hotkey uses it, offers
  Rewrite / Fix grammar / Shorter / Professional / Translate / Explain, accepts a typed
  instruction, and shows **Replace selection** after a writing action.
- **Fixes found on the way:** comtypes' import-time COM set-up could leave the main thread
  uninitialised if a worker imported it first (now imported on the main thread; workers call
  CoInitializeEx directly; the accessibility module initialises its own thread). Navigation keys
  (Home, End, arrows, Page Up/Down, Insert, Delete) were sent without the extended-key flag, so
  "press End" or Shift+Home didn't work in some apps.
- **Loop fix (2026-10-25, after a live failure):** "Shut down, Eugen." (misheard "NewGen") made
  the model alternate `system_screenshot` / `system_lock` until the 10-step limit, locking the PC
  five times. Now: a repeat guard in the agent loop (`ONCE_PER_TASK` actions run once per request;
  others at most 3 identical times; A-B-A-B cycles stopped; after two refusals the turn ends with
  a summary); new tools `system.power` (shutdown/restart/sleep/sign out/cancel, HIGH: approval card,
  no "allow for session", 30 s delay) and `newgen.quit` (HIGH); a prompt rule to ask when a
  request is ambiguous; and the "shut down / sleep NewGen" voice phrase now accepts n-less
  spellings like "Eugen" (the wake phrase stays strict). Benchmark `ambiguous_shutdown`: 3/4
  (the first run timed out; all runs were slower than usual, cause not yet checked).
- **Benchmarks** (Qwen3.5-4B): `pc_volume` 2/2, `pc_media_and_dark` 3/3 (after clarifying the media
  options: the model first chose "stop" for "skip this song"), `selection_rewrite` 4/4 (an earlier
  sentence, "i has went…", was ambiguous for the small model, which kept rewriting it to "He has gone").
