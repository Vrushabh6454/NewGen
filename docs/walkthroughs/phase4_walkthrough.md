# Phase 4 Walkthrough: Generic, Fast Agent Core

Phase 4 replaces the classify → route → plan → execute → judge pipeline with **one agent loop**.
The model answers, calls tools, asks the user, or escalates to the cloud by itself, and it sees every
tool result before it chooses the next step. There is no intent classifier, no regex planner and no
per-prompt rule. The plan and the benchmark that motivated it are in
[phase4_agent_core_plan.md](../plans/phase4_agent_core_plan.md).

## Results

Same benchmark ([scripts/bench_agent.py](../../scripts/bench_agent.py)), same laptop (RTX 3050 4 GB):

| | old pipeline, CPU | old pipeline, GPU | **agent loop** (Qwen3.5-4B, llama-server) |
|---|---|---|---|
| original 16 scenarios | 6/16 | 7/16 | **15/16** (both runs) |
| extended 30 scenarios (14 new ones the loop was never tuned on) | – | – | **29/30** and **28/30** |
| simple chat, total time | 21–22 s | 3.6–5.6 s | **median 0.58 s, max 1.06 s** |
| any task, total time | – | – | median 2.6 s, 95th percentile 7.1 s |

The misses (uppercase, poem, word count) were different in each run, and each scenario passed in the other
run: that's model variance, not a missing capability.

In hybrid mode (local first, Gemini for escalation) the result was 28/30 + 1 partial. The local model never
needed to escalate, so it used no Gemini quota. A live Gemini round trip (tool call → tool result →
answer, with thought-signature replay) works, but 3.8-flash took 25–89 s under load on 2026-10-23, so cloud
calls now time out after 40 s and fall back.

## What was built

### 1. The agent loop — [core/agent_loop.py](../../src/newgen/core/agent_loop.py)
- One loop per request: model → text (streamed) or tool calls → policy gate → tool → result → model…
  (max 10 steps).
- `ask_user` pauses the task, and the user's next message resumes it. `escalate` hands the task to Gemini.
- Repeated failures: when the same failing call happens twice, the model gets a nudge (or the task escalates);
  a third time, the loop stops retrying.
- If the last action failed, the reply always ends with a visible **"⚠ Not done: …"** line, built from the
  tool log, even if the model claimed success.
- The first paragraph of the answer is wrapped in `<speak>` for TTS; code and lists go to the screen only.
  Short text before a tool call is never spoken.
- The system prompt and tool list are **identical on every request**, so llama-server reuses its cached
  prefix. The date, user facts and recalled memories go into the user message instead.
- Chat history (last 4 turns) is sent as real messages.

### 2. Kernel integration — [core/kernel.py](../../src/newgen/core/kernel.py)
- `configure_chat_models(local, cloud, primary)` turns the loop on. Without it, the old pipeline runs
  unchanged, so all earlier tests still pass.
- `_invoke_tool()` is shared by both engines: policy gate, approval cards, undo tracking and UI events.
- `_finish_agent_task()` records the result, audit, memory, routine steps and events like the pipeline.
- Deterministic commands (undo, routines, quit, "open X") still run first, without a model.

### 3. Models
- **Local: [providers/local/llama_server.py](../../src/newgen/providers/local/llama_server.py).**
  - llama.cpp's own server runs as a child process, with native tool calling (`--jinja`) and thinking off.
  - All layers sit on the GPU, with prompt-cache checkpoints every 256 tokens. Without that, hybrid
    models like Qwen3.5 never reused the cache.
  - A Windows job object kills the server if NewGen dies, and a PID file cleans up any leftover server
    at the next start. A leftover server holding VRAM once made everything 10× slower.
  - It speaks async HTTP, so the overlay never freezes.
- **Cloud: [providers/gemini/chat.py](../../src/newgen/providers/gemini/chat.py).**
  - Native function calling, `thinking_level=low`, and a fallback chain:
    3.8-flash → 3.6-flash → 3.5-flash → flash-lite.
  - A per-model request budget (free tier: 5/min, 20/day, persisted), with cool-downs after 503/429.
  - Gemini 3's thought signatures are replayed. Tool calls made by another model are sent as text.
- **[providers/chat_adapter.py](../../src/newgen/providers/chat_adapter.py)** serves the older code paths
  from the same llama-server model, so only one model is in VRAM.

### 4. Tools — [core/tool_schemas.py](../../src/newgen/core/tool_schemas.py)
- Every registry tool gets a JSON schema with named parameters (`path`, `content`, `command`, …), mapped back
  onto the handlers' `(target, value)`. MCP tools pass their own schema through (`ToolDescriptor.parameters`).
- Rules at the tool boundary, not in intent detection:
  - Paths must be full paths, or start with a known folder (`Desktop\notes.txt`; OneDrive-redirected
    folders are resolved).
  - Writing a file needs an existing parent folder.
  - Validation errors go back to the model ("…ask the user with ask_user"). That's how it learned to ask.
- New tools:

| tool | module | risk |
|---|---|---|
| `file.list` (sizes, dates), `file.mkdir`, `file.copy`, `file.move`, `file.append` | [executor/file_ops.py](../../src/newgen/executor/file_ops.py) | low / medium / high / medium — all undoable |
| `python.run` | [executor/python_actions.py](../../src/newgen/executor/python_actions.py) | high (asks first) |
| `powershell.run` (script via a temp .ps1: no quoting problems) | [executor/powershell_actions.py](../../src/newgen/executor/powershell_actions.py) | high |
| `web.fetch` (trafilatura main text) | [executor/web_fetch.py](../../src/newgen/executor/web_fetch.py) | low |
| `web.search` | [executor/web_actions.py](../../src/newgen/executor/web_actions.py) (search via DuckDuckGo/Bing, plus weather) | low |
| `remind.set` / `remind.list` / `remind.cancel` + scheduler (spoken + notification when due) | [skills/reminders.py](../../src/newgen/skills/reminders.py) | low |
| `memory.remember` / `memory.forget` | [memory/semantic_memory.py](../../src/newgen/memory/semantic_memory.py) | low |
| `screen.read` (accessibility tree, OCR fallback) | kernel | low |

### 5. Long-term memory — [memory/semantic_memory.py](../../src/newgen/memory/semantic_memory.py)
- The model saves lasting facts with `memory.remember`. Each turn, the 3 most relevant memories are added to
  the context.
- Embeddings: model2vec `potion-base-8M` (~1 ms per sentence, numpy only). It loads in the background, and
  word matching is used until it's ready. Vectors live in SQLite (`~/.newgen/memories.db`).

### 6. Local speech-to-text — [providers/local/parakeet_stt.py](../../src/newgen/providers/local/parakeet_stt.py)
- NVIDIA **Parakeet-TDT 0.6B v2** (English, int8 ONNX via sherpa-onnx) on the CPU, so the GPU stays free for the LLM.
- It's preloaded at startup and ready about 6 s after launch. Gemini is the fallback (`FallbackSTT`).
- [scripts/bench_stt.py](../../scripts/bench_stt.py) compares it with Gemini on 12 synthetic voice commands
  (2026-10-24):
  - Parakeet: **0.65 s median** per ~3.8 s command, max 0.9 s, 24/24 transcribed.
  - Gemini 3.8-flash: 5.7 s median, max 47 s, 6/24 failed on the rate limit.
  - Parakeet's remaining "errors" are mostly formatting ("15%" vs "fifteen percent").

### 7. Hands-free voice — [desktop/bridge.py](../../src/newgen/experience/desktop/bridge.py), [audio_manager.py](../../src/newgen/experience/audio_manager.py)
- **Wake word after a task (bug fix).**
  - Cause: `stop_speaking()` emptied the speech queue without marking the items done. NewGen then thought it
    was still talking, so the wake word stayed paused for good.
  - Fix: the queue is now drained properly.
  - The wake word is now paused per reason (`speaking`, `command`, `listening`), so one part finishing can't
    switch it back on while another still needs it off.
  - A 2 s watchdog clears any pause whose reason is gone.
- **Natural voice.** [Kokoro-82M](../../src/newgen/providers/local/kokoro_tts.py) replaces Piper's `lessac-low`
  (which stays as the fallback).
  - Speed on the CPU: ~0.3× real time, with the first audio ~0.25 s after a reply arrives.
  - The next sentence is synthesized while the current one plays, and a long first sentence is cut at a comma.
  - Settings has a voice picker (9 US/UK voices) and a speed control.
- **Answer by voice.** After a *spoken* command:
  - Approvals: NewGen asks "Can I save table.py? Say yes or no." and listens for 6 s.
    [replies.py](../../src/newgen/experience/voice/replies.py) matches a fixed set of answers: yes / no / "always"
    (allow for the session).
  - A "no" word anywhere wins. An unclear answer is asked once more; silence leaves it to the buttons.
  - Questions (`ask_user`) are answered the same way.
  - After a typed command, approvals stay click-only.
- **Follow-up listening.** After a spoken reply, the mic stays open for 7 s, with no wake word needed.
  - Silence or "that's all" puts the reply back on screen.
  - The mic opens only after NewGen stops talking (plus 0.35 s), so it doesn't hear itself.
- **Silero VAD** decides when you've stopped talking (0.9 s of silence instead of 1.5 s, and it ignores fan
  noise). The energy threshold is the fallback; barge-in still uses energy, since the VAD would hear
  NewGen's own voice.

### 8. "Hey NewGen", windows, a movable notch
- **Voice phrases** — [voice/keyword_listener.py](../../src/newgen/experience/voice/keyword_listener.py):
  - The phrases are "Hey NewGen" (wake), "Sleep NewGen" (stop everything, collapse) and "Shutdown NewGen"
    (say goodbye, quit).
  - They use the sherpa-onnx keyword spotter (zipformer, 3.3M parameters). Phrases are given as text, so
    there's no model to train per phrase as openWakeWord needs for "Hey Jarvis", which stays as the fallback.
  - "Hey NewGen" works while NewGen is talking or working: it interrupts, and the new command is queued.
  - The words said right after the phrase are passed to the recorder, so "Hey NewGen, open Notepad" in one
    breath keeps "open".
  - "Sleep" and "Shutdown" are heard even during a recording, and also recognized in a transcript.
  - Shutdown needs the clearest match, so it triggers only on a confident detection.
- **Echo-cancelled microphone** — [voice/windows_aec.py](../../src/newgen/experience/voice/windows_aec.py),
  [voice/mic_hub.py](../../src/newgen/experience/voice/mic_hub.py):
  - Problem: while NewGen talked, "Hey NewGen" was missed even when the user was 5x louder than the echo.
    Overlapping speech defeats the spotter.
  - Things that didn't work: a software echo canceller and a loudness-based talk-over detector. The laptop's
    audio path changes the sound too much (the best possible linear fit removed only 5 dB).
  - Fix: Windows' Voice Capture DSP (the echo canceller Teams uses), driven through raw COM calls, removes
    31.5 dB of NewGen's voice. It works on whatever the speakers play, so music and videos are removed too.
  - One shared mic stream feeds the spotter, command recording and barge-in. The setting `echo_cancel` (or
    `NEWGEN_ECHO_CANCEL=false`) falls back to the plain mic.
  - Barge-in no longer toggles: talking over NewGen can't stop a recording that "Hey NewGen" just started.
- **Window tools** — [executor/window_actions.py](../../src/newgen/executor/window_actions.py):
  - `window_control` closes, minimizes, maximizes, restores or focuses a window, found by program or
    title. `window_list` lists the open windows.
  - Closing works like clicking X: the app still asks to save, and the result says if the window stayed
    open. NewGen's own windows are excluded.
- **Movable notch:** drag it anywhere (the position is saved), and double-click to put it back. Dragging
  replaces the old pull-down-for-history gesture; the history button stays.

## Setup

```
python scripts/install_llama_server.py                 # llama.cpp server, CUDA 12.4 build
# model (3 GB, fits a 4 GB GPU fully):
curl -L -o models/Qwen_Qwen3.5-4B-Q4_K_M.gguf https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF/resolve/main/Qwen_Qwen3.5-4B-Q4_K_M.gguf
pip install -e ".[agent]"                              # trafilatura, model2vec
python scripts/install_parakeet.py                     # local speech-to-text (sherpa-onnx + 480 MB model)
python scripts/install_voice_models.py                 # Kokoro voice (350 MB), Silero VAD, keyword spotter (18 MB)
```

`.env`:
```
NEWGEN_LOCAL_CHAT_MODEL=models\Qwen_Qwen3.5-4B-Q4_K_M.gguf
# optional: NEWGEN_AGENT_ENGINE=pipeline to go back to the old engine
```
See `.env.example` for all Phase 4 settings (Gemini chain, thinking level, request budget, GPU layers).

The in-process llama-cpp-python CUDA install ([scripts/install_cuda_llama.py](../../scripts/install_cuda_llama.py))
is only needed for the old pipeline engine.

## How to test it

- `status`: shows the engine and both models.
- "hello" → answered in under a second.
- "create a python file that prints 1 to 100 and name it xyz.py" → asks where to save it.
- "how much free disk space do I have?" → asks to run a PowerShell script (approval card), then answers.
- "remind me to stretch in 10 minutes" → a spoken reminder + notification 10 minutes later.
- "remember that my car is a blue Honda City" … later, in a new session: "what car do I drive?"
- Voice: "Hey NewGen" → "what's 15 times 12?" → (answer) → "and divided by 4?" without the wake phrase →
  stay silent → back to idle → "Hey NewGen" works again. "Sleep NewGen" / "Shutdown NewGen".
- Voice approval: "Hey NewGen, how much free disk space do I have?" → "Can I run a PowerShell script?
  Say yes or no." → "yes".
- Benchmarks: `python scripts/bench_agent.py --modes agent` (30 scenarios, ~3 minutes; runs in temp folders
  and never opens apps or touches `~/.newgen`).

## Known limits

- The 4B model still makes some mistakes:
  - It renamed a `.log` file when asked to rename only `.txt` files.
  - It sometimes gets a word count wrong.
  - Answers vary a little between runs.
  - Cloud escalation (needs Gemini quota) covers part of this.
- On the free Gemini tier, escalation is limited to about 20 requests per day per model.
- `browser.*` tools still use the visible Playwright browser. The benchmark stubs them out.
