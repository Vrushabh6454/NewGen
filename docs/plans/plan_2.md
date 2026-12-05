# Plan 2: Advanced features + notch UI upgrade

Scope (from the user's request): the 8 feature items and all notch UI items, then a full test pass.

## Ownership (parallel work, disjoint files)

| Owner | Files | Delivers |
|---|---|---|
| A. Grounding & overlays | `perception/grounding.py`, `executor/screen_actions.py`, `experience/desktop/highlight.py`, `experience/desktop/edge_glow.py`, tests | Element targeting (accessibility → OCR → vision), target-highlight overlay, screen-edge glow |
| B. Routines, undo, search | `skills/*`, `core/undo.py`, `executor/search_actions.py`, `executor/file_actions.py`, `providers/local/llm.py` (search patterns only), tests | Routine store/record/replay, undo registry + trash, Windows file search tool |
| C. MCP | `tools/mcp_client.py`, `pyproject.toml` extras, tests | Connect MCP servers from `~/.newgen/mcp.json`, expose their tools |
| D. Voice | `experience/voice/*`, `experience/audio_manager.py`, tests | Wake word, barge-in, audio level meter, partial transcripts |
| E. Notch UI | `experience/desktop/ui_state.py`, `experience/desktop/notch.py`, `experience/desktop/widgets/*`, `tests/test_notch.py` | Approval cards, result cards, waveform, suggestions, history drawer, settings, toast, polish |
| Lead (integration) | `core/kernel.py`, `experience/desktop/bridge.py`, `app.py`, `hotkey.py`, `tray.py`, `main.py`, `config/settings.py`, docs | Wires everything: events, queue, quick actions, session approvals, MCP startup |

## Shared contracts (already in code)

- `core/contracts.py`: `ToolResult(text, kind: ResultKind, title, data)`, `ConfirmationRequest`, `ConfirmationResult`.
- `events/event_bus.py`: `TARGET_HIGHLIGHT`, `ROUTINE_SAVED`, `ROUTINE_STARTED`, `UNDO_PERFORMED`, `TASK_QUEUED`.
- Tool handlers take `(target: str, value: str)` and may return `str` or `ToolResult`. Failures raise `ToolError`.

## Bridge ↔ notch contract (Qt signals / slots)

Signals from bridge (all JSON strings unless noted):
- `stateChanged(json UISnapshot)` — see snapshot fields below
- `responseChunk(str)`, `streamFinished(str)`
- `audioLevel(float)` 0..1, ~20 Hz while listening or speaking; `speakingChanged(bool)`
- `resultCard(json)` — one card: `{kind, title, body, data, actions:[{label, action}]}`; UI accumulates per task, clears on new command
- `taskFinishedInBackground(json {task_id, title, ok})` — fired when a task ends while the notch is collapsed/unfocused
- `queueChanged(int)` — number of queued commands
- `settingsChanged(json)` — full settings dict (see below)
- `highlightTarget(json {x,y,w,h,label,ms})` — handled by HighlightOverlay (app.py), not the notch

Slots on bridge the UI calls:
- `submitCommand(text)`, `handleAction(action)`, `activate()`, `deactivate()`, `startListening()`, `stopListening()`
- `getSuggestions(prefix) -> json [{text, kind: recent|routine|command, hint}]`
- `getTaskHistory() -> json [{id, input, status, result, created, duration_ms, undoable}]`
- `getSettings() -> json`, `setSetting(key, json_value)`
- `quickAction(kind)` kinds: explain|translate|rewrite|summarize (uses the text captured by the quick-action hotkey)

handleAction strings: `pause resume cancel dismiss restart retry confirm confirm_session deny undo undo:<task_id> rerun:<task_id> open:<path> reveal:<path> copy:<text> mute unmute`

UISnapshot additions (ui_state.py):
- `approval`: `{action, target, value, risk, description, reason, cwd, command, allowSession}` or null (CONFIRMATION state). Buttons for CONFIRMATION: `[{label:"Deny",action:"deny"},{label:"Allow once",action:"confirm",primary},{label:"Allow for session",action:"confirm_session"}]` (last only if allowSession)
- `queued`: int; `unread`: int (background-finished tasks not yet viewed)
- `stepNum`, `totalSteps` (exist)

Settings dict keys: `model, cloudOnline, budgetUsedUsd, budgetLimitUsd, budgetPct, jevAvailable, voiceEnabled, wakeWordEnabled, wakeWord, accent, position (top|bottom), monitor (int), theme (dark|light), reducedMotion (bool), ttsEnabled`.

## Kernel additions (lead)
- `process_stream(raw_input, context_text=None)` — quick actions pass selected text
- Confirmation callback receives `ConfirmationRequest`, returns `bool | ConfirmationResult`; `remember_session` adds the tool to `_session_approvals`
- `TOOL_COMPLETED` event data gains `result: {kind, title, text, data}`
- Fast paths: `undo`, `save that as <name>` / `remember that as <name>`, `run <routine>` (+ fuzzy phrase match), `record routine <name>` … `stop recording`, `find <query>` → `file.search`
- `await kernel.start_services()` — connects MCP servers (never blocks startup)
- `ScreenExecutor.on_target` → `TARGET_HIGHLIGHT` event

## Test pass
Unit tests per module (headless Qt via `QT_QPA_PLATFORM=offscreen`), kernel flow tests with fake LLM, then a live smoke run with real Gemini/Jev/local model, then manual checks on the desktop.
