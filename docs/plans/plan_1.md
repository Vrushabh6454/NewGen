# NewGen — Agent OS Implementation Plan

> A structured, phased implementation plan for **Agent OS** — a personal, self-hosted agent layer that perceives, understands, and acts on the user's computer.

---

## Background & Context

NewGen (Agent OS) is a local-first agent operating layer that uses LLMs as reasoning components — not as the architecture. It targets a single consumer machine (RTX 3050 4GB, 16GB RAM) with a hybrid of small local models and cloud providers (initially Gemini, swappable).

### Source Documents
- [architecture.md](file:///d:/project/NewGen/docs/architecture.md) — System architecture & design principles
- [agent-os-prd.md](file:///d:/project/NewGen/docs/agent-os-prd.md) — Product requirements
- [agent-os-trd.md](file:///d:/project/NewGen/docs/agent-os-trd.md) — Technical requirements & build phases

### Core Design Principles (from Architecture)
1. Agent OS owns execution; models provide intelligence
2. Gemini is a provider, not the architecture
3. Deterministic operations bypass LLMs
4. Local AI handles cheap, private, latency-sensitive, and offline tasks
5. Security/policy sits between every model and privileged tool
6. Memory, state, secrets, events, audit, and rollback stay local
7. Every provider is replaceable through stable interfaces
8. Build incrementally — the architecture diagram is the target, not the Phase-0 scope

---

## Resolved Technology Stack

| Decision | Choice |
|---|---|
| **Language** | Python 3.11+ |
| **Local LLM runtime** | llama.cpp (3–4B Q4 quantized model) |
| **Database** | SQLite (audit, memory, state) |
| **Local STT** | Whisper.cpp — *deferred to Phase 1 (voice)* |
| **Local TTS** | Piper TTS — *deferred to Phase 1 (voice)* |
| **Cloud provider** | Gemini API (model configurable, not hard-coded) |
| **Hardware** | RTX 3050 4GB VRAM, 16GB RAM — no large/vision-heavy local models |
| **OS target** | Windows-first (given current setup) |

> [!NOTE]
> **Phase 0 is text-only.** Voice input/output (Gemini Live, STT, TTS) is explicitly scoped into Phase 1, not Phase 0. The provider interfaces for `STTProvider` and `TTSProvider` are defined in Phase 0 (they're part of the interface skeleton) but no implementations ship until Phase 1.

---

## Open Questions

1. **Desktop UI Framework**: The Experience Layer mentions a "Desktop UI" — do you want a system tray app, an Electron overlay, or terminal-first for Phase 0?
2. **Screen Capture Library**: Any preference for screen capture? (e.g., `mss`, `dxcam` on Windows, or PIL-based?)

---

## Proposed Changes

The implementation follows the 6 phases defined in the TRD, with Phase 0 broken into granular implementation steps aligned to the TRD §13 build sequence.

---

### Phase 0 — Foundation + Vertical Slice (Text-Only)

**Goal**: Two use cases working reliably ≥9/10: app launch ("open Chrome") and screen query ("what's on my screen").

**Exit Criteria**: Daily-driver reliability on real hardware for these two tasks.

**Scope boundary**: Text input/output only. No voice, no STT, no TTS. No browser/file/terminal tools. Screen perception + basic screen actions only.

---

#### Component 1: Project Scaffolding & Core Contracts

##### [NEW] Project structure

```
d:\project\NewGen\
├── src/
│   └── agent_os/
│       ├── __init__.py
│       ├── main.py                  # Entry point, wiring
│       ├── core/
│       │   ├── __init__.py
│       │   ├── kernel.py            # Task lifecycle, states, loop orchestration
│       │   ├── router.py            # Model router (static rules initially)
│       │   ├── context_engine.py    # Assembles minimum relevant context
│       │   ├── verifier.py          # Postcondition verification
│       │   └── contracts.py         # Intent/Plan/Observation/Tool schemas
│       ├── perception/
│       │   ├── __init__.py
│       │   ├── accessibility.py     # Windows UI Automation
│       │   ├── ocr.py               # Local OCR (Tesseract or similar)
│       │   ├── frame_buffer.py      # Local ring buffer + change detector
│       │   └── vision_gateway.py    # On-demand cloud vision + cache
│       ├── executor/
│       │   ├── __init__.py
│       │   └── screen_actions.py    # Mouse, keyboard, scroll, window ops
│       ├── security/
│       │   ├── __init__.py
│       │   ├── policy_gate.py       # Minimal tier gate (allow/confirm/block)
│       │   ├── risk_tiers.py        # Risk tier definitions
│       │   └── audit_log.py         # Action/decision logging (SQLite)
│       ├── providers/
│       │   ├── __init__.py
│       │   ├── interfaces.py        # Abstract: LLMProvider, VisionProvider, etc.
│       │   ├── gemini/
│       │   │   ├── __init__.py
│       │   │   ├── llm.py           # Gemini LLM provider (configurable model)
│       │   │   └── vision.py        # Gemini Vision provider
│       │   └── local/
│       │       ├── __init__.py
│       │       └── llm.py           # Local 3-4B via llama.cpp (classifier/fallback)
│       ├── memory/
│       │   ├── __init__.py
│       │   └── working.py           # Working memory (session-scoped)
│       ├── experience/
│       │   ├── __init__.py
│       │   └── text_interface.py    # Text input/output (Phase 0 only)
│       ├── events/
│       │   ├── __init__.py
│       │   └── event_bus.py         # Internal event system
│       ├── governance/
│       │   ├── __init__.py
│       │   └── cost_budget.py       # Cloud API cost tracking
│       └── config/
│           ├── __init__.py
│           └── settings.py          # Configuration management
├── tests/
│   ├── __init__.py
│   ├── test_kernel.py
│   ├── test_router.py
│   ├── test_contracts.py
│   ├── test_policy_gate.py
│   └── test_verifier.py
├── docs/                            # (existing)
├── pyproject.toml
├── requirements.txt
└── README.md
```

> [!IMPORTANT]
> **No `local/classifier.py` as a separate file.** The local 3–4B model (via llama.cpp) serves as both the fast intent classifier and simple-reasoning fallback — it is **not** a Gemini replacement. It handles: intent classification, confidence scoring for escalation, simple/private/offline tasks. Anything requiring multi-step planning, complex reasoning, or multimodal understanding escalates to Gemini.

---

#### Component 2: Data Contracts (`contracts.py`)

All inter-component communication uses typed data contracts — these are the source of truth.

| Contract | Purpose | Key Fields |
|---|---|---|
| `Intent` | Local classifier → Router | `raw_input`, `intent_category`, `confidence`, `escalate`, `reason` |
| `ToolDescriptor` | Tool registry entry | `name`, `risk_tier`, `requires_confirmation`, `inputs`, `expected_postcondition`, `reversible`, `undo_action` |
| `Plan` | Gemini → Executor | `task_id`, `steps[]` (each with `action`, `target`, `value`, `expect`) |
| `Observation` | Executor → Verifier | `step`, `expected_postcondition`, `before_state`, `after_state`, `success` |
| `VisionQuery` | Perception → Cloud (last resort) | `region`, `question`, `frame_hash`, `trigger`, `cost_tier` |
| `TaskState` | Kernel internal | `id`, `status` (run/pause/resume/cancel/interrupt/replan), `history` |

##### [NEW] [contracts.py](file:///d:/project/NewGen/src/agent_os/core/contracts.py)
- Pydantic models for all contracts above
- Strict typing, validation, serialization

---

#### Component 3: Agent Kernel (`kernel.py`)

The central orchestrator. Owns the task lifecycle.

**Task lifecycle loop**:
```
understand → context → route → plan → policy check → execute → observe → verify
                                                                          ↓
                                                              success → respond
                                                              fail → diagnose → replan
```

**Task states**: `PENDING → RUNNING → PAUSED → RESUMED → COMPLETED | FAILED | CANCELLED`

**Interrupt handling**: First-class from Phase 0 — even before full UX exists. Tasks can be interrupted mid-execution and replanned without restarting from scratch.

##### [NEW] [kernel.py](file:///d:/project/NewGen/src/agent_os/core/kernel.py)
- `TaskManager` class — manages concurrent task state
- `AgentKernel` class — the main loop, wires all components
- Interrupt/pause/resume/cancel support built in from day one

---

#### Component 4: Model Router (`router.py`)

Decides per-task whether to skip the model (deterministic), use the local model for classification/simple reasoning, or escalate to Gemini for complex reasoning.

**Initial routing (static lookup table)**:

| Task Type | Route | Rationale |
|---|---|---|
| Known app launch ("open X") | **Deterministic** | No model needed at all |
| Simple intent classification | **Local 3-4B** (llama.cpp) | Fast, private, classifier role |
| Simple/private/offline reasoning | **Local 3-4B** (llama.cpp) | Fallback, not a full reasoner |
| "What's on my screen" | **Perception hierarchy first** | Accessibility → OCR → Screenshot → Gemini Vision (last resort) |
| Multi-step planning | **Gemini** | Complex reasoning, only Gemini handles this |
| Ambiguous intent (low classifier confidence) | **Gemini** | Needs deeper understanding |
| Multimodal (vision/audio) | **Gemini** | Local model cannot do this |
| Offline, any task | **Local + deterministic only** | Graceful degradation with explicit messaging |

> [!WARNING]
> **The local 3–4B model is not a Gemini replacement.** It is strictly a fallback/classifier/simple-reasoning model. It handles: intent classification with confidence scoring, simple one-shot responses, offline degraded operation. It does NOT handle: multi-step planning, complex reasoning, multimodal tasks, or anything where quality matters more than latency.

##### [NEW] [router.py](file:///d:/project/NewGen/src/agent_os/core/router.py)
- `ModelRouter` class with static task-type → provider mapping
- Connectivity check integration
- Budget check before cloud calls
- Clear escalation path: deterministic → local classifier → Gemini

---

#### Component 5: Provider Interfaces & Implementations

Abstract interfaces that make Gemini a **configuration choice**, not an architectural dependency.

##### [NEW] [interfaces.py](file:///d:/project/NewGen/src/agent_os/providers/interfaces.py)

Phase 0 interfaces (all defined, only LLM + Vision implemented):
- `LLMProvider` (ABC): `classify()`, `plan()`, `reason()`, `generate()`
- `VisionProvider` (ABC): `describe_screen()`, `find_element()`, `answer_query()`
- `STTProvider` (ABC): `transcribe()` — *interface only, no implementation until Phase 1*
- `TTSProvider` (ABC): `synthesize()` — *interface only, no implementation until Phase 1*
- `EmbeddingProvider` (ABC): `embed()`

##### [NEW] [gemini/llm.py](file:///d:/project/NewGen/src/agent_os/providers/gemini/llm.py)
- Implements `LLMProvider` using Gemini API
- **Model is configurable** — not hard-coded to a specific Gemini model tier
- Token counting, cost tracking integration

##### [NEW] [gemini/vision.py](file:///d:/project/NewGen/src/agent_os/providers/gemini/vision.py)
- Implements `VisionProvider` using Gemini Vision
- Frame-hash caching to avoid redundant calls
- **Expensive fallback** — only called when perception hierarchy is exhausted

##### [NEW] [local/llm.py](file:///d:/project/NewGen/src/agent_os/providers/local/llm.py)
- Implements `LLMProvider` via llama.cpp (3–4B Q4 quantized)
- **Role: classifier + fallback + simple reasoning only**
- Fast intent classification with confidence scoring
- Confidence-based escalation: low confidence → escalate to Gemini
- VRAM budget awareness (fits within 4GB constraint)
- Offline operation when Gemini is unavailable

---

#### Component 6: Perception Engine

Implements the perception hierarchy. **Perception-first, cloud vision as expensive last resort.**

```
Accessibility Tree → OCR → Screenshot → Gemini Vision
       ↑                                      ↑
  CHEAPEST/BEST                       EXPENSIVE FALLBACK
  Always tried first              Only when hierarchy exhausted
```

> [!IMPORTANT]
> **Computer-use is perception-first.** The system always attempts to understand the screen through structural methods (accessibility tree, OCR) before falling back to cloud vision. Gemini Vision is the **expensive fallback of last resort**, never the default, never continuous, never speculative.

##### [NEW] [accessibility.py](file:///d:/project/NewGen/src/agent_os/perception/accessibility.py)
- Windows UI Automation API integration
- Extract UI tree, element names, states, bounding boxes
- **Cheapest and most reliable source — always tried first**
- Structural data is preferred over pixel-based perception

##### [NEW] [ocr.py](file:///d:/project/NewGen/src/agent_os/perception/ocr.py)
- Local OCR fallback (Tesseract or EasyOCR)
- Used when accessibility tree is insufficient
- Still local, still cheap — second in the hierarchy

##### [NEW] [frame_buffer.py](file:///d:/project/NewGen/src/agent_os/perception/frame_buffer.py)
- Continuous local capture loop → short rolling buffer (last few seconds)
- Cheap local change detector (pixel/perceptual diff)
- Zero capture latency for on-demand vision queries
- The buffer is **local only** — frames never leave the machine unless explicitly gated through vision_gateway

##### [NEW] [vision_gateway.py](file:///d:/project/NewGen/src/agent_os/perception/vision_gateway.py)
- Gated cloud vision calls — **never continuous streaming**
- Triggers: explicit user query OR flagged significant change (after local hierarchy exhausted)
- Frame-hash caching (< 200ms for cached screen, no cloud round-trip)
- Region cropping to minimize token cost
- `cost_tier: high` — router enforces this is never called speculatively or in a loop

---

#### Component 7: Screen Executor

##### [NEW] [screen_actions.py](file:///d:/project/NewGen/src/agent_os/executor/screen_actions.py)
- `click(semantic_target)` — click by element name/role, not coordinates
- `type_text(text)` — keyboard input
- `scroll(direction, amount)`
- `launch_app(app_name)` — **deterministic app launch, no model call** (the fast path)
- `find_element(description)` — uses perception hierarchy to locate UI elements
- Each action grounded in semantic targets per FR-9
- Grounding flows through the perception hierarchy, not directly to cloud vision

---

#### Component 8: Security / Policy Gate

**Present from Phase 0** — this is not deferred.

##### [NEW] [policy_gate.py](file:///d:/project/NewGen/src/agent_os/security/policy_gate.py)
- Every tool call passes through here before execution
- Three-tier gate: `allow` / `confirm` / `block`
- Risk tier lookup from tool registry

##### [NEW] [risk_tiers.py](file:///d:/project/NewGen/src/agent_os/security/risk_tiers.py)
- `LOW`: read file, screenshot, web search → auto-execute
- `MEDIUM`: send message, write file, install package → auto-execute + log + undo
- `HIGH`: delete files, change settings, spend money → explicit confirmation
- `CRITICAL`: expose credentials, irreversible actions → hard block

##### [NEW] [audit_log.py](file:///d:/project/NewGen/src/agent_os/security/audit_log.py)
- Full trace per task: input → intent → plan → tool calls → observations → result
- **Local SQLite storage** — audit data never leaves the machine
- Every action, every decision, every outcome logged

---

#### Component 9: Verification

##### [NEW] [verifier.py](file:///d:/project/NewGen/src/agent_os/core/verifier.py)
- Checks **specific declared postconditions**, not generic before/after diffs
- On failure: retry once with adjusted grounding, then surface failure to user
- No silent looping or continuation
- Verification uses the perception hierarchy (accessibility tree first) to check outcomes

---

#### Component 10: Context Engine

##### [NEW] [context_engine.py](file:///d:/project/NewGen/src/agent_os/core/context_engine.py)
- Assembles minimum relevant context per task
- In Phase 0: a function inside the kernel, not a separate service
- Pulls: current task state, screen state (if needed), tool state
- Promote to its own module only once its logic grows complex enough to warrant isolation

---

#### Component 11: Event Bus

##### [NEW] [event_bus.py](file:///d:/project/NewGen/src/agent_os/events/event_bus.py)
- Pub/sub for internal events: user, system, tool events
- The system reacts rather than polls
- Foundation for all cross-component communication

---

#### Component 12: Cost Governance

##### [NEW] [cost_budget.py](file:///d:/project/NewGen/src/agent_os/governance/cost_budget.py)
- Daily/monthly token and cost budgets (user-configurable)
- Separate frequency ceiling on vision calls (most expensive call type)
- Router integration: reject/queue calls that exceed budget, fall back to local/deterministic, or inform the user
- **Hard prerequisite** before any extended daily use

---

#### Component 13: Working Memory

##### [NEW] [working.py](file:///d:/project/NewGen/src/agent_os/memory/working.py)
- Session-scoped working memory
- Current task context, recent interactions
- Cleared on session end

---

#### Component 14: Text Experience Interface

##### [NEW] [text_interface.py](file:///d:/project/NewGen/src/agent_os/experience/text_interface.py)
- Terminal/CLI text input for Phase 0
- Clean input → kernel → text output loop
- **Phase 0 is text-only** — voice interface ships in Phase 1
- Foundation for voice/desktop UI in later phases

---

#### Component 15: Configuration

##### [NEW] [settings.py](file:///d:/project/NewGen/src/agent_os/config/settings.py)
- Provider configuration (which providers for each role, configurable model names)
- API keys, cost budgets
- Risk tier customization
- Hardware constraints (VRAM budget)
- llama.cpp model path and quantization config

---

### Phase 1 — Memory + Voice

**Goal**: Persistent memory that learns user preferences, plus voice input/output.

#### 1a. Memory

| Component | File | Description |
|---|---|---|
| Preference Memory | `memory/preference.py` | Confidence-scored preferences, updated after N consistent observations, decayed on contradiction |
| Episodic Memory | `memory/episodic.py` | Only if a concrete use case demonstrates need |
| Memory Integration | `core/context_engine.py` | Context engine pulls relevant preferences before routing |

**Exit Criteria**: Preferences (e.g., "always dark mode") observably applied after repeated consistent observations.

#### 1b. Voice Interface

| Component | File | Description |
|---|---|---|
| Local STT | `providers/local/stt.py` | Whisper.cpp integration |
| Local TTS | `providers/local/tts.py` | Piper TTS integration |
| Gemini STT | `providers/gemini/stt.py` | Gemini transcription (online) |
| Gemini TTS | `providers/gemini/tts.py` | Gemini TTS / Live Voice (online) |
| Voice Experience | `experience/voice_interface.py` | Mic → STT → kernel → TTS → speaker loop |
| Local VAD | `providers/local/vad.py` | Voice Activity Detection for mic input |

> [!NOTE]
> **Voice latency**: The local fast-path (Whisper.cpp → local classifier → deterministic action) can target < 300ms intent classification. Cloud-routed voice (Gemini STT → Gemini reasoning) is bounded by provider round-trip and is **not** held to the local fast-path budget.

**Exit Criteria**: Voice-driven app launch and screen query working reliably. Online quality significantly better than offline (by design).

---

### Phase 2 — Tool Fabric Expansion

**Goal**: Multi-step tasks across browser, files, and terminal.

| Component | File | Description |
|---|---|---|
| Browser Actions | `executor/browser_actions.py` | Playwright/Selenium integration, DOM interaction |
| File Actions | `executor/file_actions.py` | File CRUD with undo_action wiring, reversible ops |
| Terminal Actions | `executor/terminal_actions.py` | Shell command execution with risk gating |
| Tool Registry | `core/tool_registry.py` | Self-describing registry, each tool declares schema + risk + undo |
| DOM Perception | `perception/dom.py` | Browser DOM parsing for web-based perception |

**Exit Criteria**: Multi-step tasks (e.g., "open Chrome and find my project docs") succeed reliably with rollback available.

---

### Phase 3 — Security Fabric

**Goal**: Full security hardening.

| Component | Description |
|---|---|
| Formal Risk Scoring | Weighted risk calculation beyond static tiers |
| Sandboxing | Isolated execution environments for untrusted actions |
| Secrets Vault | Local encrypted secrets management |
| Network/Filesystem Policy | Granular allow/deny rules |
| Complete Audit Trail | Full trace for every task, queryable |

**Exit Criteria**: All high/critical actions gated; audit trace complete for every task.

---

### Phase 4 — Device Fabric

**Goal**: Discover and control connected devices.

| Component | Description |
|---|---|
| Device Discovery | Wi-Fi/Bluetooth/USB/LAN/mDNS scanning |
| Device Actions | Capability-based device control |
| Device Policy | Same policy gate as all other tools, no special-casing |

**Exit Criteria**: Device actions classified and gated identically to other tool calls.

---

### Phase 5 — Skills & Learning

**Goal**: Adaptive behavior based on real usage data.

| Component | Description |
|---|---|
| Skill Registry | Only once usage data justifies it |
| Adaptive Routing | Fine-tune routing decisions from real data |
| Multi-Agent | Only on demonstrated need, not speculatively |

**Exit Criteria**: Each addition tied to an observed gap in real usage.

---

## Latency Targets (Phase 0)

| Path | Budget | Applies To |
|---|---|---|
| Local classifier → intent classified | < 300ms | **Local fast path only** (llama.cpp) |
| Fast-path (deterministic) → action starts | < 800ms total | Known operations (e.g. app launch) |
| Escalated → deep plan produced | < 4s acceptable | Cloud-routed tasks via Gemini |
| Screen action → verified | < 1.5s per step | Per-step action verification |
| On-demand vision, cached screen | < 200ms | Local cache hit, no cloud round-trip |
| On-demand vision, uncached | Bounded by provider round-trip | **Not held to local fast-path budget** |

> [!NOTE]
> Cloud-routed tasks (Gemini reasoning, uncached cloud vision) are explicitly **not** held to the deterministic fast-path budget. Deterministic actions bypass the model layer entirely to hit sub-second targets. The local 3–4B classifier is what meets the < 300ms target — a Gemini round-trip cannot be assumed to meet that.

---

## Verification Plan

### Automated Tests
```bash
# Unit tests for all core components
pytest tests/ -v

# Contract validation
pytest tests/test_contracts.py -v

# Kernel lifecycle tests
pytest tests/test_kernel.py -v

# Router decision tests (verify escalation logic)
pytest tests/test_router.py -v

# Policy gate tests
pytest tests/test_policy_gate.py -v
```

### Manual Verification
- **App launch test**: "open Chrome" → Chrome opens in < 800ms, no model call made (deterministic path)
- **Screen query test**: "what's on my screen" → accurate description using accessibility tree first → OCR if needed → cloud vision only as last resort
- **Policy gate test**: attempt a HIGH risk action → confirmation prompt appears
- **Offline test**: disconnect internet → system falls back to local model + deterministic tools with explicit message
- **Cost governance test**: exceed budget → cloud calls rejected with user notification
- **Local model role test**: verify local model is used for classification only, never for multi-step planning

### Success Metrics (Phase 0)
| Metric | Target |
|---|---|
| App launch reliability | ≥ 9/10 |
| Screen query reliability | ≥ 9/10 |
| Deterministic action latency | < 800ms |
| Destructive actions without confirmation | 0 |
| Cloud cost | Within user-set budget |

---

## Build Order (Phase 0 — Aligned to TRD §13)

The build order follows the TRD's Phase 0 scope directly: Agent Kernel, contracts, minimal policy gate, event bus, model router, provider interfaces, perception hierarchy, screen-only tool executor, verifier.

```mermaid
graph TD
    A["1. Project scaffolding<br/>pyproject.toml, requirements.txt, directory structure"] --> B["2. Data contracts (contracts.py)<br/>Intent, Plan, Observation, ToolDescriptor, TaskState"]
    B --> C["3. Provider interfaces (interfaces.py)<br/>LLMProvider, VisionProvider, STT/TTS stubs, EmbeddingProvider"]
    C --> D["4. Event bus<br/>Internal pub/sub, react-not-poll"]
    D --> E["5. Security: policy gate + risk tiers + audit<br/>Minimal 3-tier gate from day one (SQLite audit)"]
    E --> F["6. Model router (static rules)<br/>Deterministic → local classifier → Gemini escalation"]
    F --> G["7. Perception: accessibility tree + OCR<br/>Perception-first hierarchy, local-only at this step"]
    G --> H["8. Screen executor<br/>launch_app (deterministic), click, type, scroll"]
    H --> I["9. Context engine + working memory<br/>Minimum context assembly, session-scoped memory"]
    I --> J["10. Agent kernel (full loop)<br/>understand → context → route → plan → policy → execute → verify"]
    J --> K["11. Verifier<br/>Postcondition checks, single retry, surface failure"]
    K --> L["12. Vision gateway + frame buffer<br/>Gated cloud vision as last resort, frame-hash cache"]
    L --> M["13. Cost governance<br/>Token/cost budgets, vision call frequency ceiling"]
    M --> N["14. Local provider (llama.cpp)<br/>3-4B classifier/fallback, NOT a Gemini replacement"]
    N --> O["15. Gemini provider<br/>LLM + Vision, configurable model, token tracking"]
    O --> P["16. Text experience interface<br/>Terminal CLI, text-only for Phase 0"]
    P --> Q["17. Configuration management<br/>Provider config, API keys, budgets, model paths"]
    Q --> R["18. Integration testing + hardening<br/>Two use cases: app launch + screen query ≥9/10"]
```

> [!TIP]
> The build order starts with contracts and interfaces (the "skeleton") before any implementation. Provider implementations (steps 14–15) come after the kernel and perception hierarchy are wired, ensuring they're built against stable, tested contracts.
