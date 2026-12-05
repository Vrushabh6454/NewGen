# Plan 5: Seeing the screen and using desktop apps like the browser

## What's wrong today

- `screen.read` starts from the element that has keyboard focus (`GetFocusedElement`) and
  describes only what's inside it. When the user talks to NewGen, that's NewGen's own input box
  or a single text field: a live check returned 116 characters ("[Edit] 'Message...'").
- The active-window display has the same problem.
- Desktop clicks are by description ("Save button") with a fuzzy name match. There are no element
  ids, no list of open windows, no report of what changed. Tesseract OCR isn't installed, so
  apps without accessibility info can only be seen through cloud vision (quota-limited).

## S1: See the right window

- Remember the last window the user used that isn't NewGen (foreground-window watcher), and read
  that whole window through UI Automation (`ElementFromHandle`), not the focused element.
- Start the page with the open windows: `[w1] Notepad — demo.txt (active)`, `[w2] YouTube — Edge`.
- The notch's "active window" line uses the same watcher.

## S2: Element ids, like the browser

```
[window] demo.txt - Notepad
[d3] menuitem "File"   [d4] menuitem "Edit"
[d9] document "Text editor" value="Artificial intelligence is…"
[d12] button "Close" 
```
Role, name, value (text fields), state (checked, selected, expanded, disabled), and a password
flag. Only visible, on-screen elements; long windows are paginated. Ids stay stable while the
window is unchanged; a stale id says "read the screen again".

## S3: Act by id

- `screen.click(id)` uses UI Automation patterns (Invoke, Toggle, SelectionItem,
  ExpandCollapse), falling back to a real mouse click at the element's centre.
- `screen.type(id, text)` sets the value or focuses and types.
- `screen.press(keys)` for shortcuts like ctrl+s, `screen.scroll`, `screen.switch_window(w2)`.
- After each action, a report of what changed: a new window or dialog, a title change, the new
  value. The glow is drawn around the element before acting (it already exists for screen clicks).

## S4: Apps with little structure (games, images, some custom apps)

When a window exposes few elements, NewGen recognises the text in a screenshot of that window and
lists it with ids (`[o5] text "Submit"`), clickable by position. Engine: see the decisions below.

## S5: Safety (same rules as the browser)

- Pay, buy and place-order buttons are blocked.
- Send, post, delete, submit and confirm need approval, without "allow for session".
- Password fields are never typed into.
- Risky shortcuts (Alt+F4, Ctrl+W, Delete, Shift+Delete) need approval.
- NewGen never acts on its own windows.

## S6: Tests

A small test app (its own window with buttons, fields, a checkbox and a dialog) is opened by the
tests, so nothing real is touched: read it, click by id, type, tick, open and close the dialog,
plus a benchmark scenario with the local model.

## Order

S1 → S2 → S3 + S5 → S4 → S6 (tests along the way).

## Status (2026-10-24): built

User decisions: **Tesseract** for screen text (installed with winget into
`C:\Program Files\Tesseract-OCR`; `perception/ocr.py` now finds it there); whole plan.

- **S1–S3, S5 done** in `executor/desktop_agent.py`: a shared window watcher (last window that
  isn't NewGen; owned dialogs count, menus/tooltips/desktop/taskbar don't), one batched UI
  Automation call per snapshot on a worker thread (≈0.3 s for 800 elements), ids `d12` /
  windows `w2`, click (Toggle/Select/Invoke/Expand; classic buttons get a posted BM_CLICK because
  Invoke blocks while the dialog it opens is up; mouse as last resort), type (SetValue or
  focus + Unicode SendInput), press, scroll, switch window, change reports, glow before acting,
  same risk hook as the browser (`_risk_checks` for screen.click/type/press). The old
  description-based click/type remain as fallbacks. A hung app can't block it: calls time out
  after 20 s (5 s for "what's on my screen") and a fresh worker starts.
- **S4 done:** when a window exposes fewer than 6 named controls, Tesseract reads a screenshot of
  it; lines are split at wide gaps (side-by-side buttons stay separate) and listed as `o5`,
  clicked by position. 8 lines in 0.3 s on the test window.
- **S6 done:** `tests/test_desktop_agent.py` (rules always; a Windows Forms test window when
  `NEWGEN_DESKTOP_TESTS=1`): read, type, click, checkbox, password refusal, open/close dialog,
  stale ids, window switching. Benchmarks `desktop_greeting` and `desktop_whats_on_screen` with
  Qwen3.5-4B: 4/4.
