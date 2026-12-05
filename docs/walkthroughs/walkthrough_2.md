# Walkthrough 2: Jev task orchestration completed + stabilization fixes

This pass finishes the Jev task-orchestration plan
(`docs/NewGen_Jev_Task_Orchestration_Implementation_Plan.md`) and fixes the problems found in
a full code review. 229 tests pass (`pytest -q`).

## How a request flows now

1. **Fast path:** `open <app>`, `help`, `status` and "what's on my screen" never call a model.
2. **Understand:** the local model classifies first, then Gemini, then keyword rules.
3. **Decide route:** the Decision Fabric picks local or cloud (see below).
4. **Plan:** the route's planner goes first. If a planner answers an action request with only
   "reply", the other planner gets a turn. The planner sees the live tool list from the registry.
5. **Run:** the plan becomes a `TaskGraph` driven by `TaskOrchestrator`. Every step goes
   policy gate → tool → verifier.
6. **Recover:** failed steps go through `RecoveryManager`. It can retry once, replan (twice at
   most), ask the user, or abort. A step denied or blocked by policy is never retried or
   worked around.
7. **Ask:** missing inputs (such as an empty file name) pause the task with one question. The
   next thing the user says fills the gap and resumes the same task, without replanning.
   "cancel" or "never mind" drops it.
8. **Finish:** a rule decides whether the goal was met. Jev is asked only if some step couldn't
   be verified, and only a confident (75%+) "not done" triggers a replan.

The CLI (`newgen --cli`) and the overlay share this one path. `process()` just joins the stream.

## Decision Fabric (`src/newgen/decision/`)

| Layer | File | Answers |
|---|---|---|
| L0 rules | `rule_decision_provider.py` | Obvious cases: confident routing, plan order, completion when every step verified, recovery for denials, timeouts, unknown tools and bad paths |
| L1 cache | `decision_cache_provider.py` | Repeat routing decisions. Only for requests marked cacheable; has a TTL and LRU limit; any change in state is a miss |
| L2 Jev | `jev_decision_provider.py` | Ambiguous cases, with explicit labelled choices. Uses `TYPESAFE_API_KEY` and switches to `TYPESAFE_API_KEY_FALLBACK` if a key is rejected. 10 s timeout; 60 s pause after 3 failures |
| L3 LLM | `generative_decision_provider.py` | Last resort. Confidence capped at 0.7, so it can't force high-stakes answers |

If no layer is confident, the request's safe `default` is used (`undecided=True`). Previously
the fabric returned a confident `"fail"`, which made every overlay task end in "Task failed".
The default threshold is 0.55 (`NEWGEN_DECISION_THRESHOLD`). Jev usually answers two-way
choices with 0.55–0.95 confidence, so the old 0.75 discarded most of its answers. Every
decision is kept in `DecisionFabric.traces` and published as a `decision.completed` event.

## Safety fixes

- **No silent approvals:** actions that need confirmation are refused when no confirmation
  prompt is wired. The CLI asks y/N in the terminal; the overlay shows its confirm card.
- **Sandbox:** relative file paths resolve into `~/.newgen/sandbox`. Writing outside the
  sandbox asks first; deleting always asks.
- **Backups:** overwriting a file first copies the old version to `~/.newgen/backups`.
- **App names:** names containing shell characters are refused.
- **Unknown tools:** blocked (fail-closed), and a replan is offered.
- **Truthful replies:** the reply step sees what tools actually did. It is told never to claim
  an action that isn't listed, and it can use tool output (for example, summarising page text).

## Other fixes

- **Tool arguments:** every tool takes `(target, value)` through a typed adapter. Screen tools
  used to receive no arguments when planned.
- **Failures count:** tool failures (error results, non-zero exit codes, failed verification)
  are real step failures, not "success".
- **Verifier:** returns success, failure or *uncertain*. It checks `file.exists` on disk and
  no longer fails steps on postconditions it can't parse.
- **Accessibility:** roles show as names (`Button`, `Edit`) instead of numbers, so
  "click the Save button" can match.
- **Status:** the kernel task status now mirrors the real outcome; the UI and audit log no
  longer show "completed" for failed tasks.
- **Gemini outages:** a 503/429 pauses Gemini for 60 s instead of 5 minutes, and planning and
  replies retry once. A blip during intent classification doesn't pause it at all. Error
  messages show the real cause.
- **Cost budget:** one `CostGovernor` is shared by Gemini LLM, vision and speech-to-text. Over
  budget, NewGen falls back to the local model and says so.
- **Vision cache:** the cache key is now screen hash plus question, so a different question
  about the same screen is no longer answered from the cache.
- **Voice input:** the mic button records until silence, transcribes with Gemini (or
  `openai-whisper` if installed) and submits the text.
- **Memory:** the fact extractor no longer saves "I am going home" as your name.
- **Local planner:** fixed a crash from unescaped `{}` in its prompt; it now understands
  "a file called X" and keeps the case of names and content.
- **Dependencies:** `pyproject.toml` now lists everything the code imports. Optional extras:
  `.[local]` (llama-cpp-python) and `.[voice-local]` (whisper).

## Desktop UI: the notch (`experience/desktop/notch.py`)

The full-screen HTML/WebEngine overlay is replaced by a native PyQt6 "dynamic island" at the
top centre of the screen:

- **Pill** (200×38): idle, or quiet progress after you minimise it ("Working" with a spinner).
  Click it, or press Alt+Space, to open it.
- **Strip:** the input box, the progress cards, and approval buttons (Allow / Deny, Pause,
  Retry…).
- **Panel:** the full reply, rendered as markdown. It opens on its own for long replies, and
  "Show reply" / "Hide reply" toggles it.

The window is only as big as the island, so the rest of the desktop stays clickable. Progress
updates never take keyboard focus. Shape changes are animated, and cards and buttons are
updated in place; each button reads its action when clicked. Tests: `tests/test_notch.py`
(headless).

## Configuration notes

- `gemini-2.5-flash` is retired for new users; the default model is `gemini-3.8-flash`.
- The API keys that used to be in `.env.example` and `test_gemini_key.py` are replaced with
  placeholders. Keys live only in `.env`, which git ignores.

## Not done yet

- A real rollback command (backups exist, but restoring them is manual).
- Connectivity detection (offline mode is still a manual flag on the router).
- Persisting paused tasks across restarts.
