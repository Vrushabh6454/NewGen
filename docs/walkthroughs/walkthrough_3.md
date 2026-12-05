# Walkthrough 3: Advanced features and the notch UI upgrade

Built from `docs/plans/plan_2.md`. Everything below is tested headless (`pytest -q`) and the
core flows were run live against Gemini, Jev and the local model.

## Features

| Feature | How to use it | Where |
|---|---|---|
| **On-screen targeting + highlight** | "click the Save button", "type hello into the search box". NewGen finds the element via the accessibility tree, then OCR, then Gemini Vision, draws a glowing frame around it for a moment, then acts. | `perception/grounding.py`, `executor/screen_actions.py` (`click_async`, `type_async`), `experience/desktop/highlight.py` |
| **Quick actions on selected text** | Select text in any app, press **Ctrl+Shift+Space**, pick Explain / Translate / Rewrite / Summarize. The text is given to the model as content, never as instructions. | `bridge.quickActionHotkey`, `kernel.process_stream(context_text=…)` |
| **Routines** | After a task: "save that as morning setup". Replay with "run morning setup" (no model call). Record several tasks: "record routine X" … "stop recording". Also "list routines", "delete routine X". Stored in `~/.newgen/routines.json`. | `skills/routines.py`, kernel `_handle_commands`, `_run_routine` |
| **Undo + history** | "undo" reverses the last file write/delete (backups in `~/.newgen/backups`, deletes go to `~/.newgen/trash`). The notch history drawer has Undo / Run again per task. | `core/undo.py`, `executor/file_actions.py`, `kernel.get_history`, `undo_task` |
| **MCP tools** | Put servers in `~/.newgen/mcp.json` (`servers` or `mcpServers` key). Their tools register as `mcp.<server>.<tool>` with a configurable risk tier and go through the same approval cards. Install the SDK with `pip install -e ".[mcp]"`. | `tools/mcp_client.py`, `kernel.start_services()` |
| **Smart file search** | "find the invoice pdf I downloaded last week", "where is my resume". Uses the Windows Search index, falls back to a bounded folder walk. Results come as a card with Open / Reveal. | `executor/search_actions.py` (`file.search` tool) |
| **Background tasks + notifications** | Type another command while one runs: it queues ("+1 queued" chip) and runs next. If the notch is minimised when a task finishes, the pill pulses "Done · click to view" and a Windows tray notification appears. | `bridge` queue + `taskFinishedInBackground`, `tray.notify` |
| **Better voice** | Wake word ("Hey Jarvis" by default; enable in settings; a custom phrase needs a trained openwakeword model), barge-in (talk over NewGen to stop it and be heard), live level meter driving the waveform, mute toggle. | `experience/voice/wake_word.py`, `audio_manager.py` |

## Notch UI

- **Approval cards:** risk badge, tool description, the exact command/path in a code box, working folder, reason ("outside the sandbox"), buttons **Deny / Allow once / Allow for session**. Enter = Allow once, Esc = Deny.
- **Result cards:** file (Open / Show in folder / Undo), command (terminal box, exit code, Copy), web (Open), code (highlighted, Copy), search (hits with Open / Reveal), text. The strip shows a one-line summary ("1 file created · 1 command"); the panel shows the cards above the reply.
- **Waveform:** replaces the orb while listening (pink) or speaking (accent). Click it to interrupt. 🔈/🔇 mutes speech.
- **Suggestions:** recent commands, routines and quick commands appear under the input as you type; Up/Down, Tab to fill, Enter to run.
- **History drawer:** ◷ button or pull the notch down; ✓/✗, time, duration, Run again, Undo.
- **Settings (⚙):** model and cloud status, budget meter, Jev status, voice input, wake word, speech output, reduced motion, theme (dark/light), position (top/bottom), monitor, accent colour. Saved to `~/.newgen/config.json`.
- **Edge glow:** a soft light along the screen edges while a task runs (blue thinking, cyan acting, green flash on done, red on error). Click-through; can be disabled.
- **Polish:** spring easing, completion bounce, hover-peek on the pill, follows the monitor under the cursor, full keyboard control, reduced-motion mode, light theme.

## Contracts added

- `core/contracts.py`: `ToolResult`/`ResultKind` (structured tool results), `ConfirmationRequest`/`ConfirmationResult` (richer approvals, "allow for session").
- Events: `TARGET_HIGHLIGHT`, `ROUTINE_SAVED`, `ROUTINE_STARTED`, `UNDO_PERFORMED`, `TASK_QUEUED`.
- Settings: voice (`voice_enabled`, `wake_word_enabled`, `wake_word`, `tts_enabled`, `barge_in_enabled`) and UI (`accent`, `ui_position`, `ui_monitor`, `theme`, `reduced_motion`, `edge_glow_enabled`, `highlight_enabled`, `hotkey`, `quick_action_hotkey`).

## Tests

`tests/test_bridge.py`, `test_kernel_features.py`, `test_grounding.py`, `test_overlays.py`,
`test_routines.py`, `test_undo.py`, `test_search.py`, `test_mcp.py`, `test_voice.py`,
`test_wake_word.py`, `test_notch.py` (50 UI tests incl. every button after every previous state).

## Test results

- `pytest -q`: **546 passed** in one run (unit + headless UI + kernel flows).
- End-to-end desktop check (real `DesktopApp`, scripted model, simulated clicks): **21/21**: approval card → Allow once → command card; file card with Undo; undo from history; queued commands; routine save + suggestion; quick actions; highlight overlay; background toast + unread; settings saved.
- Live run with Gemini (503 at the time, so the local model answered), Jev and Llama 3.2: file write with approval, save + replay routine, undo, `python --version` and `ipconfig` with session approval, file search (index backend), summarising selected text.

Bugs found and fixed during testing:
- Copy feedback timer could fire on a deleted card button. PyQt then aborted the whole app; the timer is now owned by the button, and the app logs stray UI errors instead of exiting.
- A small local model labelled "show my ip address" a screen query; screen description now requires the request to mention the screen.
- Structured tool results (file written, command exit 0) no longer count as "unverified", which had caused needless replans; identical replans stop early.
- Alt+Space / tray now open an unread background result like clicking the pill.
- Cards and reply clear when any new task starts (voice, queue, Run again), not only typed commands.

## Known limits

- The wake word needs the openwakeword model files; the first start downloads them (needs internet once).
- Barge-in uses mic energy, so a loud room can trigger it; turn it off in settings if so.
- Routines replay exact steps; if a window moved or a file is gone, recovery still applies (retry / ask).
- MCP servers started with `npx` can take several seconds on first launch; they connect in the background.
