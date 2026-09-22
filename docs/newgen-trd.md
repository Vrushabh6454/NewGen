# NewGen — Technical Requirements Document (TRD)

**Status:** Draft v1
**Companion doc:** `newgen-prd.md`

---

## 1. Purpose & scope

This document defines the technical architecture, components, contracts, and build order for NewGen, implementing the requirements in the PRD. It covers Phase 0 in implementation-ready detail and later phases at target-architecture detail (interfaces named, internals deferred).

## 2. System architecture overview

```
USER (voice / text / screen / files / apps / devices)
        │
        ▼
EXPERIENCE LAYER (voice, text, desktop UI, notifications, API)
        │
        ▼
AGENT KERNEL
  understand → context → route → plan → policy → execute → observe → verify
  task states: run | pause | resume | cancel | interrupt | replan
        │
   ┌────┼─────────────────┐
   ▼    ▼                 ▼
CONTEXT   MODEL ROUTER   SECURITY / POLICY
ENGINE    (local/cloud,  ENGINE (risk tiers,
          deterministic) confirmation, audit)
   │         │                 │
   └─────────┼─────────────────┘
             ▼
      MODEL FABRIC
  ┌──────────┴──────────┐
  ▼                     ▼
LOCAL AI FABRIC     CLOUD AI FABRIC (Gemini, swappable)
(3–4B LLM, OCR,     (deep reasoning, vision, STT, TTS,
 VAD, embeddings,    live voice)
 offline fallback)
  └──────────┬──────────┘
             ▼
      PROVIDER INTERFACE
  LLMProvider / VisionProvider / STTProvider / TTSProvider / EmbeddingProvider
             │
             ▼
  CAPABILITY / TOOL FABRIC
  computer | browser | files | terminal | APIs | devices | MCP
             │
             ▼
      LOCAL COMPUTER / OS / REAL WORLD

Cross-cutting (always local): MEMORY | EVENT BUS | STATE | SCHEDULER |
                               AUDIT | ROLLBACK | OBSERVABILITY | EVALUATION
```

## 3. Components

### 3.1 Experience layer
Thin input/output adapters (voice, text, desktop UI, notifications, API). No business logic — everything routes through the Agent Kernel.

### 3.2 Agent Kernel
Owns the lifecycle of every task. States: `run`, `pause`, `resume`, `cancel`, `interrupt`, `replan` — first-class from Phase 0, even before the UX to trigger all of them exists, because retrofitting interruption handling later is expensive.

Loop:
```
understand → context → route → plan → policy check → execute → observe → verify → (success → respond) | (fail → diagnose → replan)
```

### 3.3 Context Engine
Assembles the minimum relevant context for a given task before it reaches a model: current task state, relevant preference memory, current screen/tool state as needed. In Phase 0 this is a function inside the kernel, not a separate service — promote it to its own module only once its logic grows complex enough to warrant isolation.

### 3.4 Model Router
Decides, per task, whether to: skip the model entirely (deterministic path), use the local small model, or use the cloud provider. Starts as a static task-type → provider lookup table (not a multi-factor scorer) — grow into weighting VRAM/load/latency/cost only once there's real routing data to justify it.

Routing rules (initial):
- Known deterministic operation (e.g. "open app X") → **skip the model entirely**.
- Simple/private/low-latency classification or short response → **local model**.
- Multi-step planning, ambiguous intent, complex or multimodal reasoning → **cloud provider**.
- Vision: accessibility tree → DOM → OCR → screenshot → cloud vision, in that order; cloud vision is a fallback of last resort, never a default per-perception-cycle call.
- Internet unavailable → local model and deterministic tools only; complex tasks queue or degrade with an explicit message to the user (never silently).

### 3.5 Security / Policy Engine
Sits between every model/tool-call decision and actual execution. Exists in minimal form from Phase 0 (allow / confirm / block across three risk tiers), expands to the full fabric (sandboxing, secrets vault, formal risk scoring, network/filesystem policies) in Phase 3.

Risk tiers:

| Tier | Examples | Behavior |
|---|---|---|
| Low | read file, screenshot, web search | Auto-execute |
| Medium | send message, write file, install package | Auto-execute, logged, undo available |
| High | delete files, change system settings, spend money | Explicit user confirmation required |
| Critical | expose credentials, connect to unknown device, irreversible actions | Hard block — no agentic path around it |

### 3.6 Capability / Tool Fabric
Self-describing tool registry. Each tool declares its schema, risk tier, and (where applicable) undo action and expected postcondition (see §4.2). Phase 0 scope: screen perception + basic action only. Phase 2 adds browser, files, terminal.

### 3.7 Perception Engine
Implements the perception hierarchy (§6) and the on-demand vision pipeline: a continuous local capture loop feeding a short rolling frame buffer, a cheap local change detector, and a gated, cached, cost-aware cloud vision call triggered only by explicit query or a flagged significant change — never continuous streaming.

### 3.8 Local Foundation (always local, regardless of connectivity)
- **Memory** — working (Phase 0) + preference (Phase 1) to start; additional types added on demonstrated need.
- **Event bus** — user, system, device, tool events; the system reacts rather than polls.
- **State** — task/session/device/world state, queried on demand rather than maintained as an always-current daemon.
- **Resource scheduler** — starts as a simple VRAM budget check + load/unload policy; grows into a full scheduler only once concurrent-model contention is an observed problem.
- **Audit** — full trace per task: input → intent → plan → tool calls → observations → result → cost → latency → outcome.
- **Rollback** — transaction/snapshot/undo semantics for reversible actions (§8).
- **Observability** — TTFT, tokens/sec, tool latency, task latency, success rate, retries, resource usage.
- **Evaluation** — deferred until there's enough real usage volume for a regression suite to be meaningful; not built ahead of that need.

## 4. Data contracts

### 4.1 Intent (fast brain → router)
```json
{
  "raw_input": "open spotify and play my workout playlist",
  "intent_category": "computer_action",
  "confidence": 0.62,
  "escalate": true,
  "reason": "multi-step, requires state verification"
}
```

### 4.2 Tool descriptor (registry entry)
```json
{
  "name": "files.move",
  "risk_tier": "medium",
  "requires_confirmation": true,
  "inputs": ["source_path", "dest_path"],
  "expected_postcondition": "file.exists(dest_path) == true AND file.exists(source_path) == false",
  "reversible": true,
  "undo_action": "files.move(dest_path, source_path)"
}
```

### 4.3 Plan (deep brain → executor)
```json
{
  "task_id": "uuid",
  "steps": [
    { "step": 1, "action": "app.launch", "target": "Spotify" },
    { "step": 2, "action": "screen.find", "target": "search bar" },
    { "step": 3, "action": "screen.type", "value": "workout playlist" },
    { "step": 4, "action": "screen.click", "target": "first result" },
    { "step": 5, "action": "verify", "expect": "playback_state == playing" }
  ]
}
```

### 4.4 Observation (executor → verifier)
```json
{
  "step": 5,
  "expected_postcondition": "playback_state == playing",
  "before_state": { "playback": "stopped" },
  "after_state": { "playback": "playing", "track": "..." },
  "success": true
}
```
Verification checks the specific declared postcondition, not a generic before/after diff — a generic diff can pass on an unrelated change; the postcondition cannot.

### 4.5 Vision query (perception engine → cloud provider)
```json
{
  "name": "screen.query_vision",
  "risk_tier": "low",
  "inputs": ["region", "question", "frame_hash_if_cached"],
  "trigger": ["user_query", "change_detector_event"],
  "cost_tier": "high",
  "cache_key": "frame_hash"
}
```
`cost_tier: high` signals the router to never invoke this capability speculatively or in a loop — only on explicit trigger.

### 4.6 Preference record (memory)
```json
{
  "key": "ui.theme",
  "value": "dark",
  "confidence": 0.97,
  "observations": 14,
  "last_updated": "2026-09-10T12:00:00Z"
}
```
Written only after N consistent observations; confidence decays on contradiction.

## 5. Model routing logic

```
Task arrives
     │
     ▼
Is it a known deterministic operation? ──YES──▶ execute directly, no model call
     │ NO
     ▼
Fast local classifier: confident + simple? ──YES──▶ handle locally, respond
     │ NO / low confidence
     ▼
Escalate to cloud provider (deep reasoning / vision / voice as needed)
     │
     ▼
Plan → policy check → execute → verify
```

## 6. Perception & vision pipeline

Hierarchy (cheapest/most structural first):
```
Accessibility tree → DOM → OCR → Screenshot → Cloud vision (Gemini)
```

On-demand vision pipeline (always-local capture, gated cloud call):
```
Capture (continuous, local, cheap)
   → Frame buffer (last few seconds, local only)
   → Change detector (pixel/perceptual diff, local, near-zero cost)
   → [trigger: user query OR flagged change] → Vision call (single image, cloud, on demand)
   → Response (cached by frame hash; reused if screen unchanged)
```
Token-cost techniques: prefer accessibility/DOM text over image tokens wherever sufficient; crop to the relevant region/focused window rather than sending full-resolution screenshots; cache by frame hash to avoid redundant calls on repeated queries against an unchanged screen. True continuous live-streaming (e.g. Gemini Live screen-share) is reserved for explicitly user-initiated sessions with an idle timeout — never a default background mode, since it is billed for active session time.

## 7. Security model

```
Model / kernel tool request
        │
        ▼
   Policy Engine (identity, permissions, risk tier, approval, sandbox)
        │
   allowed action
        │
        ▼
   Tool Executor → Operating System
```
The model never has final authority over a privileged action — the policy engine is a hard gate, not a suggestion the model can override. Minimal version (three-tier allow/confirm/block) ships with Phase 0; full fabric (secrets vault, sandboxing, formal risk scoring, network/filesystem policy) is built out in Phase 3.

## 8. Rollback / transaction semantics

```
Action → Prepare → Snapshot/diff → Execute → Verify → Commit
                                              │
                                          on failure
                                              ▼
                                          Rollback (undo_action)
```
Every tool with `reversible: true` must supply a working `undo_action` at registration time — this is checked in from the start rather than retrofitted, since retrofitting rollback after tools already exist is significantly more expensive than building it in.

## 9. Latency budgets

| Path | Budget |
|---|---|
| Voice → intent classified | < 300ms |
| Fast-path (no escalation) → action starts | < 800ms total |
| Escalated → deep plan produced | < 4s acceptable |
| Screen action → verified | < 1.5s per step |
| On-demand vision, cached screen state | < 200ms (no cloud round-trip) |
| On-demand vision, uncached | bounded by provider round-trip; not held to the fast-path budget |

Cloud-routed tasks are explicitly **not** held to the deterministic fast-path budget — deterministic actions must bypass the model layer entirely to hit sub-second targets; routing "simple" tasks through any model, local or cloud, breaks the budget.

## 10. Cost / token governance

```
Model Router → Cloud Governance → { token limit | call limit | cost limit } → Gemini API
```
Requirements:
- Explicit daily/monthly token and cost budgets, configurable by the user.
- Separate frequency ceiling on vision/audio calls specifically, since these are the most expensive call types.
- Router must be able to reject or queue a cloud call that would exceed budget, falling back to local/deterministic handling or informing the user, rather than silently overspending.

## 11. Hardware & deployment target

- CPU: runs NewGen core, tools, browser automation, memory DB, local services.
- RAM: 16GB — OS/apps + NewGen + local AI models.
- GPU: RTX 3050, 4GB VRAM — small 3–4B quantized LLM, lightweight OCR/perception, small local workloads only. The system must not depend on running a large local reasoning or vision model.

## 12. Provider interfaces

Agent Kernel depends only on interfaces, never on a specific vendor:
```
LLMProvider, VisionProvider, STTProvider, TTSProvider, EmbeddingProvider
   each: { primary: <provider>, fallback: <provider> }
```
Example initial configuration:
```yaml
LLM:        { primary: gemini, fallback: local-4b }
STT:        { primary: gemini, fallback: local-stt }
TTS:        { primary: gemini, fallback: local-tts }
Vision:     { primary: gemini, fallback: local-perception }
Embeddings: { primary: local }
```
Swapping any provider is a configuration change, not a kernel change.

## 13. Build phases

| Phase | Scope | Exit criteria |
|---|---|---|
| **0 — Foundation + vertical slice** | Agent Kernel (incl. task states), contracts (§4), minimal policy gate, event bus, model router (static rules), provider interfaces, perception hierarchy through screenshot, on-demand vision pipeline, screen-only tool executor, verifier against expected postcondition | Two use cases (app launch, "what's on my screen") reliable ≥9/10, daily-driver, on real hardware |
| **1 — Memory** | Working memory, preference memory with confidence scoring | Preferences observably applied after N consistent observations |
| **2 — Tool fabric expansion** | Browser, files (non-destructive + reversible move/write), terminal | Multi-step tasks (e.g. U3 in PRD) succeed reliably with rollback available |
| **3 — Security fabric** | Full risk scoring, sandboxing, secrets vault, formal audit log, network/filesystem policy | All high/critical actions gated; audit trace complete for every task |
| **4 — Device fabric** | Wi-Fi/Bluetooth/USB/LAN discovery, capability-based device access routed through the same policy gate | Device actions classified and gated identically to other tool calls, no special-casing |
| **5 — Skills / learning** | Skill registry (only once usage data justifies it), narrowly-scoped adaptive routing, multi-agent only on demonstrated need | Each addition tied to an observed gap, not built speculatively |

### Suggested repo structure (Phase 0–2)
```
newgen/
├── core/
│   ├── kernel.py           # task lifecycle, states, loop orchestration
│   ├── router.py           # model router (static rules → scorer later)
│   ├── context_engine.py
│   ├── verifier.py
│   └── contracts.py        # Intent/Plan/Observation/Tool schemas — source of truth
├── perception/
│   ├── accessibility.py
│   ├── dom.py
│   ├── ocr.py
│   ├── frame_buffer.py     # local ring buffer + change detector
│   └── vision_gateway.py   # on-demand cloud vision call + cache
├── executor/
│   ├── screen_actions.py
│   ├── browser_actions.py  # Phase 2
│   └── file_actions.py     # Phase 2, with undo_action wiring
├── memory/
│   ├── working.py
│   └── preference.py
├── security/
│   ├── policy_gate.py      # minimal tier gate, present from Phase 0
│   ├── risk_tiers.py       # expands Phase 3
│   └── audit_log.py
├── providers/
│   ├── interfaces.py       # LLMProvider, VisionProvider, STTProvider, TTSProvider, EmbeddingProvider
│   ├── gemini/
│   └── local/
└── governance/
    └── cost_budget.py
```

## 14. Non-functional requirements

- **Reliability:** Phase 0's two core use cases must hit ≥9/10 success before any phase expansion begins.
- **Privacy:** memory, state, secrets, audit, and rollback data stay local regardless of which model provider is active.
- **Extensibility:** every model role and every tool is added behind an existing interface, never by special-casing the kernel.
- **Observability:** every task produces a complete trace sufficient to answer "why did this fail" without guessing.
- **Graceful degradation:** offline mode is explicitly communicated as reduced capability, never silently passed off as equivalent to cloud-backed operation.

## 15. Open questions / risks

- UI grounding reliability for applications with poor or absent accessibility trees is the highest-risk unresolved technical question; Phase 0 exit criteria should not be softened to avoid confronting this.
- Cloud cost governance (§10) must be implemented and tested before any extended daily use — this is a hard prerequisite, not a nice-to-have.
- The "self-hosted" framing vs. cloud-primary reasoning tradeoff (PRD §12) should be revisited once real usage data shows how often the cloud path is actually invoked.
- Resource scheduler complexity should be reassessed once Phase 2+ introduces enough concurrent local model usage to actually contend for the 4GB VRAM budget.
