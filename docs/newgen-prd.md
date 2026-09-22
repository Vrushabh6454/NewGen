# NewGen — Product Requirements Document (PRD)

**Status:** Draft v1
**Owner:** [you]
**Companion doc:** `newgen-trd.md`

---

## 1. Overview

NewGen is a personal, self-hosted agent layer that perceives the user's computer (screen, files, apps, devices), understands spoken or typed intent, and acts on the user's behalf — clicking, typing, navigating, launching apps, managing files, and eventually controlling connected devices — while keeping state, memory, and security decisions under the user's control.

It is not a chatbot with tool access bolted on. It is an operating layer that happens to use LLMs (local and cloud) as reasoning components, not as its core.

## 2. Problem statement

Existing AI assistants are either:
- Cloud chat interfaces with no persistent access to the user's actual computer, or
- Narrow computer-use demos that rely on hardcoded coordinates, have no memory, no security model, and no graceful offline behavior.

There is no assistant that combines: real screen/device awareness, fast response for simple tasks, deep reasoning for complex ones, durable memory of user preferences, and a security boundary that a user can actually trust with broad system access.

## 3. Goals

- **G1 — Natural control.** The user can ask, by voice or text, for something to happen on their computer ("open Chrome and find my project docs") and have it happen without manually specifying coordinates, exact steps, or which app to use.
- **G2 — Fast for simple things.** Common, well-understood actions (open an app, read the screen, answer a quick question) feel near-instant, not "wait for a giant model to think."
- **G3 — Smart for hard things.** Multi-step, ambiguous, or research-heavy tasks get real reasoning, with the system escalating automatically rather than the user having to pick a mode.
- **G4 — Trustworthy control of a real computer.** Every action the system takes is scoped, confirmed where appropriate, logged, and reversible where possible.
- **G5 — Persistent, useful memory.** The system learns the user's preferences and routines over time from observed behavior, without the user manually configuring it.
- **G6 — Live screen awareness on demand.** The user can ask "what's this" about anything currently on screen and get an accurate answer, without the system continuously streaming screen data to a paid cloud model in the background.
- **G7 — Works within real hardware constraints.** The system is fully functional on a single consumer machine (RTX 3050 4GB, 16GB RAM) using a hybrid of small local models and a cloud provider (Gemini, swappable).
- **G8 — Not locked to one vendor.** Every model role (LLM, vision, STT, TTS, embeddings) is provider-abstracted; swapping Gemini for another provider, or for a fully local model later, requires no architectural change.

## 4. Non-goals (explicitly out of scope for now)

- Multi-user / team deployment. This is a single-user personal system.
- Fully autonomous long-running agents that operate without any user-visible task (e.g. background "do whatever you think is useful" behavior).
- Self-modifying policy or security logic. The system may learn preferences and skills; it must never rewrite its own permission or risk-tier rules.
- A general-purpose app marketplace or third-party skill store.
- Full offline parity with cloud reasoning quality. Offline mode is explicitly a degraded fallback, not an equal alternative.
- Running large local reasoning or vision models. The hardware target assumes a small (3–4B, quantized) local model only.

## 5. Target user

A single technical user (the system's owner/operator) who:
- Wants hands-free or low-friction control of their own computer.
- Is comfortable configuring risk tiers and confirmation policies.
- Cares more about reliability and control than about maximum autonomy.
- Has a mid-range consumer GPU (4GB VRAM class) and a mix of online/offline usage.

## 6. Guiding principles

1. The LLM is a reasoning component inside the system, not the system itself. NewGen owns state, memory, security, and execution regardless of which model is behind the reasoning.
2. Fast, deterministic paths are preferred over model calls wherever a task is well-understood. Not every request needs an LLM; very few need a vision call.
3. Every privileged action is scoped, policy-checked, and — where feasible — reversible.
4. Local-first for anything cheap, private, or latency-sensitive; cloud for anything that genuinely needs deep reasoning or multimodal understanding.
5. Build incrementally against a stable set of interfaces, not all subsystems at once.

## 7. Core use cases

| # | User story | Priority |
|---|---|---|
| U1 | "Open [app]" — the app launches without any model call, near-instantly. | P0 |
| U2 | "What's on my screen right now" / "what's this" — the system answers using the current screen state, cheaply and quickly. | P0 |
| U3 | "Open Chrome and find my project documentation" — a multi-step task that requires planning, browser interaction, and verification that it actually succeeded. | P0 |
| U4 | The system asks for confirmation before a destructive action (deleting files, changing system settings) and can undo it if something goes wrong. | P0 |
| U5 | The user interrupts an in-progress task ("no wait, use Firefox instead") and the system adapts without restarting from scratch. | P1 |
| U6 | The system notices a repeated preference (e.g. always switches to dark mode) and applies it automatically after enough consistent observations, with visible confidence. | P1 |
| U7 | The system keeps working on simple/local tasks when the internet is down, and clearly tells the user when a request needs connectivity it doesn't have. | P1 |
| U8 | The user asks the system to use a nearby device (e.g. "play this on my speaker") and the system discovers what's available rather than requiring manual device configuration. | P2 |
| U9 | The user reviews an audit log of what the system did, when, and why. | P1 |

## 8. Functional requirements

### 8.1 Voice & text interaction
- FR-1: Accept voice input via STT and text input directly.
- FR-2: Classify intent quickly (local fast model) before deciding whether to escalate to deeper reasoning.
- FR-3: Support mid-task interruption and correction without losing useful prior state.
- FR-4: Respond via TTS or text depending on interaction mode.

### 8.2 Screen understanding / vision
- FR-5: Answer "what's on my screen" / "what's this" queries using the cheapest sufficient perception source (accessibility tree → DOM → OCR → screenshot → cloud vision), in that order.
- FR-6: Maintain a short local rolling buffer of recent screen frames so an on-demand vision query has zero capture latency.
- FR-7: Never continuously stream screen frames to a cloud model; cloud vision calls happen only on explicit user query or a locally-detected significant change.
- FR-8: Cache vision responses keyed to screen-state hash to avoid redundant cloud calls on unchanged screens.

### 8.3 Computer control
- FR-9: Perform mouse, keyboard, scroll, and window operations grounded in semantic targets ("the Save button"), not hardcoded coordinates.
- FR-10: Verify every action against an explicit expected outcome, not a generic "something changed" check.
- FR-11: Retry once with adjusted grounding on verification failure, then surface the failure to the user rather than silently continuing or looping indefinitely.

### 8.4 Memory & preferences
- FR-12: Maintain working memory scoped to the current task/session.
- FR-13: Maintain a preference store with confidence scores, updated only after repeated consistent observation, and decayed on contradiction.
- FR-14: Additional memory types (episodic, semantic, procedural) are added only when a concrete use case demonstrates the need.

### 8.5 Tool & device access
- FR-15: Expose capabilities (browser, files, terminal, APIs, devices) through a self-describing tool registry rather than hardcoded per-task logic.
- FR-16: Discover available local/network/device resources dynamically (installed apps, reachable devices, connected peripherals) rather than requiring manual configuration.
- FR-17: Every tool declares its risk tier and, where applicable, its undo action and expected postcondition.

### 8.6 Security & confirmation
- FR-18: All actions pass through a policy gate before execution, classified into risk tiers (low / medium / high / critical).
- FR-19: Medium-risk actions execute but are logged and reversible; high-risk actions require explicit user confirmation; critical actions are hard-blocked from any agentic path.
- FR-20: An audit log records every task's full trace: input, intent, plan, tool calls, observations, and outcome.
- FR-21: The policy gate exists from the very first working version of the system — it is not deferred until "later."

### 8.7 Offline behavior
- FR-22: When connectivity is unavailable, the system falls back to local models and deterministic tools for tasks that can be handled locally.
- FR-23: The system clearly communicates when a request needs capability it doesn't have offline, rather than silently failing or degrading answer quality without saying so.
- FR-24: No architectural change is required when connectivity returns — the router simply resumes preferring cloud providers.

## 9. Success metrics

| Metric | Target |
|---|---|
| Fast-path action start latency (deterministic tasks) | < 800ms |
| Voice → intent classification latency | < 300ms |
| Screen-action → verified latency (per step) | < 1.5s |
| On-demand vision query, cached screen | < 200ms (no cloud call) |
| On-demand vision query, uncached | limited primarily by provider round-trip |
| Reliability of two core Phase 0 tasks (app launch, screen query) | ≥ 9/10 daily-driver success rate before expanding scope |
| Destructive actions without confirmation or rollback path | 0 |
| Cloud cost | within an explicit, user-set monthly budget (see TRD §10) |

## 10. Constraints

- Hardware target: single machine, RTX 3050 4GB VRAM, 16GB system RAM.
- Local models limited to small (3–4B class, quantized) for LLM roles; no large local VLM.
- Cloud provider (initially Gemini) is the primary source of deep reasoning, vision, and voice quality — the system depends on connectivity for full capability, by design, given the hardware constraint.
- Single-user only; no multi-tenant considerations required.

## 11. Roadmap / phased rollout

Full technical phase breakdown lives in the TRD. At the product level:

- **Phase 0 (MVP):** Voice/text → fast/deep routing → screen perception and basic action → verification → policy gate → response. Two reliable use cases: app launch, "what's on my screen."
- **Phase 1:** Working + preference memory.
- **Phase 2:** Expanded tool fabric — browser, files, terminal.
- **Phase 3:** Full security fabric — audit, sandboxing, formal risk scoring (minimal policy gate already present since Phase 0).
- **Phase 4:** Device fabric — Wi-Fi/Bluetooth/USB discovery and control.
- **Phase 5:** Skills, adaptive routing refinement, narrowly-scoped learning. Multi-agent and simulation only if a concrete need emerges.

## 12. Risks & open questions

- **Cost creep:** Cloud vision/voice calls are the most expensive path; without enforced budgets (TRD §10), usage-based cost could grow unpredictably. Needs an explicit cap before Phase 0 ships broadly.
- **"Self-hosted" framing vs. cloud-primary reasoning:** the architecture is local-first for control and cheap tasks but cloud-primary for actual intelligence. This should be a conscious, stated tradeoff, not an implied one.
- **Grounding reliability:** UI grounding (especially for apps without a usable accessibility tree) remains the highest-risk technical component; Phase 0 success should be measured honestly against this, not glossed over.
- **Offline quality gap:** a 3–4B local model is a real but limited fallback; user expectations need to be set accordingly rather than implying offline parity.
