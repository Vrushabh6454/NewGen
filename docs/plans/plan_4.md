# Plan 4: Separate tasks, several tasks at once, task progress and history

## What went wrong in the 2026-10-24 session

| What the user saw | Cause in the code |
|---|---|
| "No, I mean in notepad" was answered about a WhatsApp "good morning" message | "Open a notepad" and "Open new tab" went through the deterministic shortcut (`route_raw`), which never adds the turn to the agent's history. The agent only had the restored WhatsApp turns from the previous session. |
| "Write some text about AI" became the answer to "Where should I save the message?" | When a task ends by asking a question, `process_stream` treats **any** next message as the answer (`agent_loop.resume`). |
| Steps from earlier tasks keep coming back | History is one flat list of recent turns. There is no idea of "this is a new task". |
| "Close the notepad windows" → "I don't have a tool" | No tool closes app windows. |
| "Open new tab" launched an executable called "new tab" | The app-launch shortcut falls back to a direct launch when the app isn't found. |
| History shows titles only | `get_history` returns input/result text; the agent's steps are dropped, and nothing survives a restart. |

## Part A: Task boundaries (fixes the mix-ups)

- **A1. Every turn reaches the agent's memory.** Turns handled by the shortcut, routines and
  built-in commands are added to the agent history too, so "No, I mean in notepad" follows
  "Open new tab".
- **A2. Task threads.** Each turn belongs to a thread (one task and its follow-ups). A new
  message starts a new thread when it isn't a short follow-up and it's unrelated to the
  current thread (embedding similarity, the same model as memory), or after 15 minutes of
  quiet. Only the current thread is sent in full; earlier threads become one line each,
  e.g. `Earlier task (failed): send "good morning" on WhatsApp`. Restored turns from the last
  session start as an earlier thread. The prompt says earlier tasks are for reference only.
- **A3. A waiting task doesn't swallow a new request.** If a task is waiting for an answer and
  the new message is a new task (A2's test), the waiting task is parked (listed as "waiting")
  and the new one starts. Saying "back to the WhatsApp task" or clicking it resumes it.

## Part B: Several tasks at once

- **B1. Tasks run as separate jobs**: one in front, up to two in the background. The local
  model answers one request at a time (one llama-server slot), so tasks take turns between
  steps; waiting on pages, commands and downloads overlaps.
- **B2. Offer to move on.** When a task has run for 20 s and isn't finished, the notch says
  "Still working on *open YouTube…* (step 4). Keep waiting, or do something else? I'll finish
  it in the background." Buttons: **Wait** / **Do something else** (voice works too).
- **B3. Background tasks never interrupt.** If one needs approval or an answer, a chip shows
  "1 task needs you"; its card appears when the user opens it, never over the current task.
  Each approval card names its task.
- **B4.** When a background task finishes: the existing "Done · click to view" pulse and toast.

## Part C: UI

- **C1. Current task in the header**: title, "step 3 · clicking *Search*", elapsed time, and a
  "2 running" chip when background tasks exist.
- **C2. Tasks panel** (from the chip): running, background and waiting tasks with their step,
  elapsed time, **Open** and **Cancel**.
- **C3. History you can expand.** Each entry opens to show its steps (tool, what it acted on,
  ✓/✗, short result), the final answer, model and duration, with Run again / Undo as now.
  The last 100 tasks are saved to disk, so history survives a restart.

## Part D: Small fixes from the log

- **D1.** `app.close(name)`: closes an app's windows gracefully (the app still asks to save
  unsaved work).
- **D2.** App-launch shortcut: if the app isn't found, hand the request to the agent instead of
  launching a program by that name.
- **D3.** 16K context for the local model (needs a quick VRAM test with NewGen closed), so
  history isn't dropped on every request.

## Order of work

| Step | Work | Why |
|---|---|---|
| 1 | A1–A3 | The mix-ups are the most visible problem |
| 2 | D1, D2 | Small, and they caused failures in the same session |
| 3 | C3 expandable, saved history | Needs the step records A1 adds anyway |
| 4 | B1–B4 with C1–C2 | Largest change: concurrency in the kernel and bridge |
| 5 | D3, benchmarks for all of the above | |

## Tests and acceptance

- Scenario `topic_switch`: WhatsApp task fails → "open notepad" → "No, I mean in notepad" →
  nothing about WhatsApp in the reply or the tool calls.
- Scenario `question_then_new_task`: the model asks "where should I save it?", the user asks
  something unrelated → the new task runs, the old one is parked and can be resumed.
- Scenario `background`: a slow task (simulated) passes 20 s → offer shown → "do something
  else" → a second task completes while the first finishes in the background; both in history
  with their steps.
- UI tests: header progress, tasks panel, expandable history entries, background approval chip.

## Status (2026-10-24): all parts built

User decisions: offer after **20 s**; **1 in front + 2 in the background**; whole plan in order.

- **A1–A3 done.** `AgentLoop.note_external_turn` (shortcut, routine and command turns),
  `core/task_threads.py` (new task when unrelated in meaning, cosine < 0.12 on 4+ words, or
  after 15 min; calibrated on real sessions), `pending_is_new_task` / `park_pending` /
  `resume_parked` for questions. Restored turns start with their real timestamp, so an old chat
  becomes summaries after 15 minutes.
- **D1, D2 done.** `executor/app_close.py` (`app_close`: WM_CLOSE to matching windows; desktop,
  taskbar and NewGen itself are protected; File Explorer folder windows can be closed). The app
  shortcut no longer "launches" names Windows can't find; the agent handles them.
- **C3 done.** `core/task_history.py` saves the last 100 tasks with every step (tool, target, ✓/✗,
  result) to `history.json` next to conversations.db; the drawer rows expand to show them.
- **B1–B4, C1–C2 done.** `experience/desktop/jobs.py` (job board), bridge: only the front job
  drives the notch; the 20 s offer (Wait / Do something else); background approvals and
  questions wait with a "needs you" chip and toast; the Tasks panel (Open / Answer / Cancel).
  Kernel: `process_stream(on_task=...)`, task ids on tool events and approval requests.
- **D3 done.** Measured with NewGen closed: 8K context 3.35 GB VRAM, 16K 3.6 GB (+260 MB);
  a 9,000-token request took 5.1 s at 16K and is rejected at 8K. `local_server_ctx` set to 16384.

Benchmarks with Qwen3.5-4B (`scripts/bench_plan3.py`): the new `question_then_new_task` and
`topic_switch` pass; the full set was 11/12 on one run (the wizard typed "Asha" for "Ash" once)
and the wizard then passed 5/5, alone and right after the form scenario.
