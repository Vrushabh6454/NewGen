# Phase 4 Plan: A Generic, Fast Agent Core

Benchmarked on 2026-10-22 on the dev laptop: Intel i5-12500H (no AVX-512), RTX 3050 Laptop 4 GB, Windows 11.
Suite: [scripts/bench_agent.py](../../scripts/bench_agent.py), 16 scenarios across chat, memory, coding, files,
data, system, web and honesty. Every turn is traced: stage timings, every model call (latency, tokens),
every decision layer, every tool call and confirmation. Raw traces are in `bench_results/` (git-ignored).

## Summary

- **Why it was slow:** llama.cpp was a CPU-only build. With CUDA installed (2026-10-22), the median simple chat
  went from **22.0 s to 3.8 s**. It is still ~4 s because every request makes 3 model calls plus a Jev network
  call before the reply starts.
- **Why it "goes dumb":** the current pipeline passes **7/16** on GPU, **6/16** on CPU and **6/16** in hybrid mode.
  Faster hardware didn't change which scenarios fail. The failures come from the pipeline's shape: a classifier
  that sends requests down fixed paths, a regex planner, plans made once without seeing results, no way to ask
  the user, and replies that aren't tied to what the tools actually did.
- **What fixes it:** a prototype with one generic tool loop ([scripts/spike_agent_loop.py](../../scripts/spike_agent_loop.py))
  on the **same 7B model and GPU** passed **12/16**. It had no classifier, no regex and no per-prompt rules. It asked
  where to save files when no folder was given, and it solved the disk, largest-file, summary and folder tasks
  that the pipeline failed. With the 3B model fully on GPU it also passed 12/16 and answered simple chats in
  **0.9–1.6 s**, but it wandered on multi-step tasks.
- **Next speed win:** constrained JSON decoding in llama-cpp-python costs ~3× (15–18 vs 45 tok/s on the 3B).
  llama-server's native tool calling only constrains output once a tool call starts.
- **The cloud can't be the main brain on this key:** the free-tier Gemini key allows **5 requests/minute and 20
  requests/day per model**. The pipeline spends **~5.6 Gemini calls per request**, so that's about 3 requests a
  day per model. During testing 3.8-flash was also overloaded (503).

## 1. Results

### Pass/fail and total time per scenario

| scenario | CPU local | GPU local | hybrid (cloud down) | cloud only | **loop prototype, GPU 7B** | loop prototype, GPU 3B |
|---|---|---|---|---|---|---|
| hello | ✅ 22.2s | ✅ 5.6s | ✅ 5.0s | ❌ 16.0s | ✅ 3.3s | ✅ 1.5s |
| math | ✅ 22.0s | ✅ 3.8s | ✅ 3.9s | ❌ 6.0s | ✅ 5.8s | ✅ 2.4s |
| capital | ✅ 21.1s | ✅ 3.6s | ✅ 3.4s | ❌ 6.0s | ✅ 2.2s | ✅ 0.9s |
| memory | ✅ 49.4s | ✅ 10.4s | ✅ 9.7s | ❌ 11.2s | ✅ 7.5s | ✅ 3.2s |
| py_full | ✅ 29.0s | ✅ 8.6s | ✅ 7.0s | ❌ 6.5s | ✅ 17.6s | ✅ 17.5s |
| py_ask | ❌ 23.0s | ❌ 5.3s | ❌ 5.1s | ❌ 5.6s | ✅ 25.4s | ✅ 17.9s |
| poem_ask | ❌ 28.2s | ❌ 6.8s | ❌ 6.8s | ❌ 6.4s | ✅ 30.0s | ✅ 183.6s |
| folder_notes | ❌ 58.6s | ✅ 15.6s | ❌ 14.8s | ❌ 6.3s | ✅ 22.4s | ✅ 64.7s |
| uppercase | ❌ 28.4s | ❌ 5.1s | ❌ 4.8s | ❌ 6.2s | ❌ 24.9s | ❌ 72.5s |
| summary | ❌ 21.6s | ❌ 5.5s | ❌ 5.5s | ❌ 6.3s | ✅ 30.2s | ❌ 11.2s |
| csv_top | ❌ 22.5s | ❌ 7.4s | ❌ 7.7s | ❌ 5.6s | ❌ 81.1s | ❌ 10.2s |
| largest_file | ❌ 53.9s | ❌ 8.7s | ❌ 8.6s | ❌ 6.0s | ✅ 10.0s | ✅ 8.5s |
| disk | ❌ 20.3s | ❌ 6.6s | ❌ 7.8s | ❌ 6.4s | ✅ 7.0s | ✅ 5.8s |
| pyver | 🟡 23.9s | 🟡 6.4s | 🟡 6.6s | ❌ 6.2s | 🟡 8.1s | 🟡 101.4s |
| web | ✅ 98.5s | ✅ 13.8s | ✅ 16.2s | ❌ 6.4s | ✅ 10.3s | ✅ 5.9s |
| reminder | ❌ 22.2s | ❌ 4.6s | ❌ 4.5s | 🟡 6.0s | ❌ 3.3s | ✅ 2.1s |
| **passed** | **6/16** | **7/16** | **6/16** | **0/16** | **12/16** | **12/16** |
| simple-chat median | 22.0s | 3.8s | 3.9s | 6.0s | 3.3s | 1.5s |

Times for two-turn scenarios (memory, py_ask, poem_ask) are both turns added together. `folder_notes`
passed on GPU local but failed in hybrid with the same pipeline and model, so it is flaky.

"cloud only" failed on quota: 91 of 96 Gemini calls returned 429 and 4 returned 503. In hybrid mode the startup
check (0.5 s) found Gemini unavailable, so all 48 model calls went to the local model and none were wasted on
the cloud. That's the startup-check behaviour added on 2026-10-22.

### Where the time goes: "hello" on GPU, current pipeline (5.6 s)

| stage | time | what happens |
|---|---|---|
| classify | 2.9 s | the local model writes a 44-token JSON intent label |
| route | 1.3 s | a Jev API call decides "local" |
| plan | 0.0 s | the regex planner picks `respond` |
| reply | 1.3 s | first word at 0.6 s; the reply prompt is ~440 tokens |

The prototype answers "hello" in **one call: 3.3 s on the 7B, 1.5 s on the 3B**. The classifier and router
aren't needed: the model choosing `answer` instead of a tool *is* the routing.

### What the prototype showed

- **Asking came from one generic rule.** For "name it xyz.py", the model tried to write `/xyz.py`, the tool
  replied "path must be absolute; ask the user", and the model asked "Where would you like to save the file
  `xyz.py`?" No intent-specific code was needed.
- **Failures were loops, not dead ends.** On the CSV question the 7B tried pandas (not installed), then ran the
  same broken PowerShell command 4 times (81 s). Repeat detection plus escalation would catch this generically.
- **Model size trade-off.** The 7B is accurate but slow (~19 tok/s, partly on CPU). The 3B is fast but re-checks
  folders, asks needless questions and sometimes returns an empty answer. A newer 4B tool-calling model that
  fits fully in VRAM, with cloud escalation for hard cases, is the target.
- **The JSON grammar was the main per-step cost.** Same prompt on the 3B: 2.3–2.6 s with the JSON-schema grammar
  vs 1.0 s without, and the output was identical. Twice the grammar also let the 3B run to the 900-token limit.
- **Still open:** the 7B said "I will remind you" (no reminder tool) and thought Python 3.12 lacks `match`.
  A real reminder tool and cloud escalation for knowledge questions cover both.

### Raw local model speed

| model / placement | generation | prompt reading | VRAM |
|---|---|---|---|
| Qwen2.5-7B Q4, CPU only (before) | 5–7 tok/s | ~50 tok/s | – |
| Qwen2.5-7B Q4, all layers on GPU | 8–9 tok/s | ~160 tok/s | spills into shared memory |
| Qwen2.5-7B Q4, 22/28 layers on GPU (now set) | 18–20 tok/s | ~780 tok/s | 3.8 GB |
| Llama-3.2-3B Q4, fully on GPU | **56–70 tok/s** | **~2,000 tok/s** | 2.6 GB |

The 7B model (4.7 GB) doesn't fit in 4 GB. A 3–4B model that fits fully is about 3× faster per token.

## 2. Why the current pipeline fails

| what happened | example from the traces | root cause |
|---|---|---|
| Answered about the screen instead of the question | "how much free disk space…", "look at data.csv…", "which file is largest?" were classified `screen_query`, and the agent described the user's open windows | A classifier picks one of 5 categories and some categories have hard-wired handlers. One wrong label means a wrong answer, and it reads the screen without being asked |
| Claimed work it didn't do | "I've created a folder called reports…" (nothing created); "I'll remind you…" (there is no reminder tool); "I'll convert it to uppercase" (nothing ran) | The reply model isn't tied to the tool log; the planner fell back to `respond` and the reply improvised |
| Guessed a location instead of asking | "name it xyz.py" → wrote to `C:\Users\vrush\xyz.py` | The local planner prompt gives the home folder and says "always use absolute paths". The question manager only asks when a field is empty |
| Couldn't do read → change → write | "summarize article.txt and save summary.txt" → planned `file.read` only, replanned the same plan 3 times, dumped the raw file | Plan-then-execute: the plan is fixed before any result is seen. Jev's completion check said "not done" (confidence 1.0), which triggered identical replans |
| Phrasing-dependent behaviour | "convert …" isn't in the planner's keyword list, so no tool use; web search queried Google for "the web for what the python walrus…" and got a captcha page | Regex patterns and keyword gates in [local/llm.py](../../src/newgen/providers/local/llm.py). The new `file.search` regex being added there repeats this pattern |
| Slow even for "hello" | 3 model calls + 1 Jev call per request | classify → route → plan → judge → reply. Each layer adds latency and a failure point |
| Gemini burned quota and time | classifying "hello" used 479 thinking tokens; 5–6 Gemini calls per request | Thinking is on by default; no native function calling; retries on every 503 |

More speed problems:
- Local llama.cpp calls run synchronously inside `async` functions (`classify`, `plan`, `generate`), so they block
  the event loop and the overlay while they run.
- The local context window is 2,048 tokens. That is tight once tool results and history are included.
- Memory is the last 5 turns as a text blob plus a regex fact extractor.

## 3. Target design: one loop

```
user message
   │
   ▼
context = static system prompt (cached) + tool schemas + recent messages + relevant memories
   │
   ▼
model ──► text ............................► stream to UI / TTS (simple chat = 1 call)
   │
   └────► tool call(s) ──► schema check ──► PolicyGate / confirmation ──► run tool
                 ▲                                                          │
                 └────────────── result appended to messages ◄──────────────┘
          (repeat, max ~8 steps; ask_user pauses the task; escalate hands it to the cloud model)
```

- **Routing, planning, asking and completion become the model's own choices.** Answer directly, call a tool,
  call `ask_user`, or call `escalate`. This removes the classifier, the regex planner, the completion judge and
  the routing decision from the hot path.
- **Rules stay where they belong:** at the tool boundary. The policy gate, confirmations, sandbox and argument
  validation are deterministic. Validation errors go back to the model as tool results ("path must be
  absolute; ask the user"), which is how the prototype learned to ask.
- **Native function calling** on both sides: llama.cpp (`llama-server --jinja` or a JSON-schema grammar) and
  Gemini function declarations. Tool schemas are generated from the existing `ToolRegistry` descriptors, so
  adding a tool never touches the planner.
- **Grounded replies:** the UI shows the real tool log (✓ wrote xyz.py). The final answer is written after the
  model has seen the results.
- **Local first, cloud on escalation:** the local model handles the loop. It escalates when it calls
  `escalate`, when it repeats a failing call (the CSV case), or after N steps without progress. That fits the
  free-tier quota and keeps private data local.

## 4. Open-source tools that fit

| need | recommendation | why | alternatives |
|---|---|---|---|
| Local inference | **llama.cpp `llama-server`** (official Windows CUDA builds) | Native tool calling (`--jinja`), prompt-cache reuse, async HTTP so the UI never blocks, models can be swapped without code changes; the builds pick CPU code at runtime, so no AVX-512 workaround | Ollama (simplest), keep `llama-cpp-python` (installed now, with the workaround below) |
| Local model for 4 GB | Pick with the bench: **Qwen3.5-4B**, **Gemma 4 E4B**, Llama-3.2-3B (have it), Phi-4-mini | Must fit fully in VRAM (≥50 tok/s) and be trained for tool calling | Keep Qwen2.5-7B at 22 GPU layers (~19 tok/s) |
| Valid tool calls | llama.cpp JSON-schema grammars (built in); Gemini function calling / `response_schema` | Malformed JSON can't happen | Outlines, xgrammar |
| Agent loop | **Own ~300-line loop in the kernel**, with Pydantic models for tool args (already a dependency) | Keeps the policy gate, streaming and voice under NewGen's control; frameworks add weight for little gain here | PydanticAI, smolagents, LangGraph (good to borrow patterns from) |
| More tools without code | **MCP client** (`mcp` Python SDK) | Plug in existing MCP servers (filesystem, git, browser, calendar, email) as tools | – |
| Web search | **`ddgs`** (metasearch library) or self-hosted **SearXNG** (JSON API) | Scraping Google returns captchas | Brave Search API (paid tier) |
| Reading web pages | **trafilatura** + httpx | Clean main text, much smaller than DOM dumps; Playwright only for interactive pages | readability-lxml |
| Data, maths, text transforms | `run_python` tool (subprocess, timeout, working folder) | One generic tool covers CSV questions, dates, conversions and file transforms. Ship pandas, or tell the model which libraries exist | – |
| Long-term memory | **fastembed** (ONNX, CPU) or **model2vec** (very fast static embeddings) + **sqlite-vec** in the existing SQLite | Semantic recall instead of regex facts; a `remember(fact)` tool lets the model decide what to keep | LanceDB, Chroma, mem0 |
| Cloud | Gemini function calling, `thinking_level` low for chat, a fallback chain (3.8-flash → 3.6-flash → 3.5-flash → flash-lite), a per-model request budget | Fewer calls, less thinking cost, survives 503s; or a paid key | – |
| Regression testing | Keep [scripts/bench_agent.py](../../scripts/bench_agent.py); grow it to ~40 scenarios | Every change is measured on pass rate and latency | promptfoo, DeepEval |

## 5. Plan

Status on 2026-10-23: implemented. Details are in the [Phase 4 walkthrough](../walkthroughs/phase4_walkthrough.md).
The agent loop scored **15/16** on the original suite (both runs) and **29/30 / 28/30** on the 30-scenario
suite. Simple chats took a median of **0.58 s**.

### 4A: Speed foundation
- [x] CUDA llama.cpp, NVIDIA runtime DLLs and the AVX-512 workaround ([scripts/install_cuda_llama.py](../../scripts/install_cuda_llama.py));
      `NEWGEN_LOCAL_GPU_LAYERS=22` in `.env` (old pipeline engine only).
- [x] Model: **Qwen3.5-4B Q4_K_M** (3.0 GB, all layers on GPU, 37 tok/s, ~1,900 tok/s prompt). Gemma 4 E4B is
      5 GB (doesn't fit); Llama-3.2-3B is faster (55 tok/s) but wandered on multi-step tasks.
- [x] Local inference runs in `llama-server` ([install script](../../scripts/install_llama_server.py)) over async HTTP.
- [x] Native tool calling (`--jinja`); thinking off; prompt-cache checkpoints every 256 tokens (needed for
      hybrid models); the static system prompt and tools are cached across requests.
- [x] Classifier and Jev routing are out of the request path (the loop never calls them).
- [x] Gemini: `thinking_level`, fallback chain, per-model request budget (5/min, 20/day, persisted), cool-downs.
      A live test is still pending (the daily quota was used up during benchmarking).

**Done when:** simple chat first word < 1 s, total < 2 s. ✅ Median total 0.58 s, max 1.06 s.

### 4B: The agent loop
- [x] `AgentLoop` ([core/agent_loop.py](../../src/newgen/core/agent_loop.py)) with history, schemas from the
      registry, native tool calls, a step limit, streaming, and the same policy gate and approval cards.
- [x] `ask_user`, `escalate`; argument validation returned to the model (full paths, existing parent folder).
- [x] Repeated identical failing call: nudge, then escalate (or stop).
- [~] The regex planner, heuristic classifier and completion judge are **bypassed**, not deleted. They still
      serve `NEWGEN_AGENT_ENGINE=pipeline` and its tests. Delete them once the loop has run in daily use for a while.
- [x] Tool log: the existing result cards (TOOL_COMPLETED). A failed last action adds a visible
      "⚠ Not done" line, whatever the model claims.

**Done when:** ≥ 13/16, no false claims, asks when the save location is missing. ✅ 15/16; asks in py_ask/poem_ask
(poem_ask missed once in 4 runs).

### 4C: Tools
- [x] `python.run`, `powershell.run`, `web.search` (the other developer's DuckDuckGo/Bing + weather),
      `web.fetch` (trafilatura), `file.mkdir/move/copy/append`, sizes in `file.list`, `screen.read`.
- [x] MCP tools now carry their JSON schemas to the model. Reminders: `remind.set/list/cancel` + a scheduler
      (spoken + notification).
- [x] 14 new bench scenarios (rename by date, email draft, compare files, word count, JSON query, to-do append,
      unit conversion, date maths, word problem, memory across sessions, backup copy, ambiguous delete,
      page title, "send email" honesty).

**Done when:** data and web scenarios pass on local and cloud. Local ✅; cloud still to verify (quota).

### 4D: Memory and polish
- [x] Chat history as real messages; semantic memory ([memory/semantic_memory.py](../../src/newgen/memory/semantic_memory.py)):
      model2vec embeddings + SQLite (brute-force cosine; sqlite-vec isn't needed at personal scale);
      `memory.remember/forget`; top-3 recall per turn.
- [ ] Jev as an optional recovery advisor: it's off the loop's path; whether it adds value hasn't been measured yet.
- [x] Bench grown to 30 scenarios with p50/p95 latency (all turns: p50 2.6 s, p95 7.1 s). Next: ~40, plus
      agent-hybrid runs once the Gemini quota allows.

## 6. What changed on 2026-10-22

- Installed the official llama-cpp-python 0.3.35 **CUDA 12.4** wheel, plus `nvidia-cuda-runtime-cu12` and
  `nvidia-cublas-cu12` (no CUDA Toolkit needed).
- The CUDA wheel's `ggml-cpu.dll` uses AVX-512, which this CPU lacks: it crashed with `0xc000001d`. Replaced it
  with the CPU wheel's `ggml-cpu.dll` from the same release. **Re-run `python scripts/install_cuda_llama.py` after
  anything reinstalls llama-cpp-python.**
- [local/llm.py](../../src/newgen/providers/local/llm.py): `_expose_cuda_runtime()` puts NVIDIA's DLL folders on PATH
  before llama.cpp loads.
- `.env`: `NEWGEN_LOCAL_GPU_LAYERS=22` (all layers spilled into shared memory and was slower).
- New scripts: `bench_agent.py` (benchmark), `spike_agent_loop.py` (prototype), `install_cuda_llama.py` (GPU setup).
  `bench_results/` is git-ignored.

## 7. How to re-run

```
python scripts/bench_agent.py --modes local                 # current pipeline, local model
python scripts/bench_agent.py --modes hybrid                # Gemini primary + local fallback
python scripts/bench_agent.py --modes cloud --cloud-model gemini-3.6-flash   # paced for the free tier
python scripts/spike_agent_loop.py                          # loop prototype, model from .env
python scripts/spike_agent_loop.py --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --gpu-layers -1
```

Each run writes `bench_results/<time>-<mode>/report.md` and `results.json`.
