# NewGen — Final Architecture

> **Design principle:** The NewGen owns the computer, state, memory, security, and tools. Gemini provides cloud intelligence when useful. Small local AI provides lightweight, private, and offline fallback capabilities.

## 1. System Architecture

```text
                         ┌─────────────────────┐
                         │        USER         │
                         │ Voice / Text / UI   │
                         └──────────┬──────────┘
                                    │
                                    ▼
                    ┌─────────────────────────────┐
                    │       EXPERIENCE LAYER      │
                    │ Voice │ Text │ Desktop │ API│
                    └─────────────┬───────────────┘
                                  │
                                  ▼
╔══════════════════════════════════════════════════════════════════════╗
║                         AGENT KERNEL                               ║
║                                                                    ║
║ Understand → Context → Route → Plan → Policy → Execute → Verify   ║
║                                                                    ║
║ Task Manager │ Session │ Interrupt │ Pause │ Resume │ Cancel       ║
╚═══════════════════════════════╤════════════════════════════════════╝
                                │
                ┌───────────────┼─────────────────┐
                │               │                 │
                ▼               ▼                 ▼
        ┌──────────────┐ ┌──────────────┐ ┌─────────────────┐
        │    CONTEXT   │ │ MODEL ROUTER │ │ SECURITY/POLICY │
        │    ENGINE    │ │              │ │                 │
        │              │ │ Local        │ │ Permissions     │
        │ Task context │ │ Gemini       │ │ Risk            │
        │ Memory       │ │ Deterministic│ │ Approval        │
        │ Screen state │ │ Cost         │ │ Sandbox         │
        │ Tool state   │ │ Latency      │ │ Secrets         │
        │ User prefs   │ │ Privacy      │ │ Audit           │
        └──────┬───────┘ └──────┬───────┘ └────────┬────────┘
               │                │                  │
               └────────────────┼──────────────────┘
                                │
                                ▼
                     ┌────────────────────┐
                     │   DECISION LAYER   │
                     │                    │
                     │ Need model?        │
                     │ Need vision?       │
                     │ Need cloud?        │
                     │ Need confirmation? │
                     │ Can do locally?    │
                     └─────────┬──────────┘
                               │
              ┌────────────────┼─────────────────┐
              │                │                 │
              ▼                ▼                 ▼
       ┌────────────┐   ┌──────────────┐   ┌──────────────┐
       │DETERMINISTIC│   │  LOCAL AI    │   │ GEMINI API   │
       │    PATH     │   │              │   │              │
       │             │   │ 3–4B LLM    │   │ LLM          │
       │ Known cmds  │   │ OCR          │   │ Reasoning    │
       │ OS actions  │   │ VAD          │   │ Vision       │
       │ Rules       │   │ Embeddings   │   │ STT          │
       │ Skills      │   │ Classifier   │   │ TTS          │
       │             │   │ Offline      │   │ Live Voice   │
       └──────┬──────┘   └──────┬───────┘   └──────┬───────┘
              │                 │                  │
              └─────────────────┼──────────────────┘
                                │
                                ▼
╔══════════════════════════════════════════════════════════════════════╗
║                     CAPABILITY / TOOL FABRIC                       ║
║                                                                    ║
║ Computer │ Browser │ Files │ Terminal │ APIs │ Devices │ MCP      ║
╚════════════════════════════════════════════════════════════════════╝
             │          │         │        │         │
             ▼          ▼         ▼        ▼         ▼
          Screen      Browser    Files    APIs     Devices
          UI Tree      DOM      OS      Network   Wi-Fi
          OCR                             LAN      Bluetooth
          Mouse                           USB      Cameras
          Keyboard                        mDNS     Printers
             │          │         │        │         │
             └──────────┴─────────┴────────┴─────────┘
                                │
                                ▼
                    ┌────────────────────────┐
                    │    REAL WORLD / OS     │
                    └────────────────────────┘
```

## 2. Local Foundation

These systems remain local regardless of whether Gemini is available.

```text
╔══════════════════════════════════════════════════════════════════════╗
║                         LOCAL FOUNDATION                           ║
║                                                                    ║
║  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌───────────────┐ ║
║  │   MEMORY   │  │ EVENT BUS  │  │   STATE    │  │   SCHEDULER   │ ║
║  │            │  │            │  │            │  │               │ ║
║  │ Working    │  │ User       │  │ Tasks      │  │ CPU           │ ║
║  │ Preference │  │ System     │  │ Sessions   │  │ RAM           │ ║
║  │ Episodic   │  │ Device     │  │ Devices    │  │ VRAM          │ ║
║  │ Semantic   │  │ Tool       │  │ World      │  │ Models        │ ║
║  └────────────┘  └────────────┘  └────────────┘  └───────────────┘ ║
║                                                                    ║
║  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌───────────────┐ ║
║  │   AUDIT    │  │  ROLLBACK  │  │ OBSERV-    │  │  EVALUATION   │ ║
║  │            │  │            │  │  ABILITY   │  │               │ ║
║  │ Actions    │  │ Snapshots  │  │ Latency    │  │ Task success  │ ║
║  │ Decisions  │  │ Undo       │  │ Errors     │  │ Tool success  │ ║
║  │ Security   │  │ Recovery   │  │ Tokens     │  │ Regression    │ ║
║  └────────────┘  └────────────┘  └────────────┘  └───────────────┘ ║
╚══════════════════════════════════════════════════════════════════════╝
```

## 3. Model Routing

The router should minimize unnecessary model calls.

```text
                         TASK
                           │
                           ▼
                     MODEL ROUTER
                           │
               ┌───────────┼───────────┐
               │           │           │
               ▼           ▼           ▼
         Deterministic   Local AI    Gemini API
             │              │            │
          known/simple   lightweight   complex
          operations     reasoning     reasoning
             │              │          vision
             │              │          audio
             └──────────────┼────────────┘
                            ▼
                         EXECUTE
```

### Routing rules

- **Known deterministic operation:** skip the LLM.
- **Simple/private/low-latency task:** prefer local AI.
- **Complex reasoning:** use Gemini.
- **Difficult multimodal reasoning:** use Gemini Vision/Audio.
- **Voice conversation:** Gemini Live can be used as the primary cloud voice path.
- **Internet unavailable:** use local AI and deterministic tools where capable.
- **Complex task while offline:** degrade gracefully, queue, or request connectivity.
- **Vision:** use Accessibility Tree/DOM/OCR first; Gemini Vision is a fallback rather than a continuous perception loop.

## 4. Computer-Use Perception Hierarchy

```text
SCREEN / APPLICATION
        │
        ▼
┌─────────────────────┐
│ Accessibility Tree  │
└──────────┬──────────┘
           │ insufficient?
           ▼
       ┌───────┐
       │  DOM  │
       └───┬───┘
           │ insufficient?
           ▼
       ┌───────┐
       │  OCR  │
       └───┬───┘
           │ insufficient?
           ▼
     ┌────────────┐
     │ Screenshot │
     └─────┬──────┘
           │
           ▼
     ┌─────────────┐
     │ Gemini Vision│
     └──────┬──────┘
            │
            ▼
        GROUNDING
            │
            ▼
          ACTION
     ┌──────┼──────┐
     ▼      ▼      ▼
   Click   Type   Scroll
            │
            ▼
        VERIFY
            │
       ┌────┴────┐
       ▼         ▼
    Success    Replan
```

## 5. Voice Architecture

### Online

```text
MIC
 │
 ▼
Gemini Live / Transcription
 │
 ▼
Agent Kernel
 │
 ▼
Policy + Tool Execution
 │
 ▼
Tool Result
 │
 ▼
Gemini
 │
 ▼
TTS / Live Audio
 │
 ▼
SPEAKER
```

### Offline

```text
MIC
 │
 ▼
Local VAD / Local STT (when available)
 │
 ▼
Local 3–4B LLM
 │
 ▼
Local tools / deterministic skills
 │
 ▼
Local TTS (when available)
 │
 ▼
SPEAKER
```

Offline mode is intentionally **degraded**, not a full replacement for Gemini.

## 6. Security Boundary

```text
                  GEMINI / LOCAL MODEL
                           │
                      tool request
                           │
                           ▼
                  ┌─────────────────┐
                  │   AGENT KERNEL  │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ POLICY ENGINE   │
                  │                 │
                  │ Identity        │
                  │ Permissions     │
                  │ Risk            │
                  │ Approval        │
                  │ Sandbox         │
                  └────────┬────────┘
                           │
                    allowed action
                           │
                           ▼
                    TOOL EXECUTOR
                           │
                           ▼
                     OPERATING SYSTEM
```

**The model never gets final authority over dangerous actions.**

## 7. Cloud Budget / Governance

Cloud usage is explicitly controlled.

```text
                    MODEL ROUTER
                         │
                         ▼
                 CLOUD GOVERNANCE
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
      Token limit     Call limit     Cost limit
          │              │              │
          ▼              ▼              ▼
      Daily/monthly   Vision/audio   Daily/monthly
        budget          frequency       budget
                         │
                         ▼
                    GEMINI API
```

## 8. Online / Offline Operating Modes

```text
                         NEWGEN
                            │
                    Connectivity Manager
                            │
                 ┌──────────┴──────────┐
                 │                     │
               ONLINE                OFFLINE
                 │                     │
                 ▼                     ▼
          ┌─────────────┐       ┌─────────────┐
          │    GEMINI   │       │   LOCAL AI  │
          │             │       │             │
          │ Full        │       │ Simple      │
          │ reasoning   │       │ reasoning   │
          │ Vision      │       │ OCR         │
          │ STT/TTS     │       │ VAD         │
          │ Live Voice  │       │ Embeddings  │
          └──────┬──────┘       └──────┬──────┘
                 │                     │
                 └──────────┬──────────┘
                            ▼
                    Capability Fabric
```

## 9. Hardware Target

Current machine:

```text
CPU
 │
 ├── NewGen
 ├── Tools
 ├── Browser
 ├── Memory DB
 └── Local services

16 GB RAM
 │
 ├── OS / applications
 ├── NewGen
 └── Local AI

RTX 3050 4 GB
 │
 ├── Small 3–4B Q4 LLM
 ├── Lightweight perception
 ├── OCR (when useful)
 └── Small local AI workloads
```

The system should **not** depend on running large local reasoning/VLM models.

## 10. Provider Abstraction

Do not hard-code Gemini into the Agent Kernel.

```text
                     AGENT KERNEL
                           │
                    PROVIDER INTERFACES
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        ▼                  ▼                  ▼
    LLMProvider        VisionProvider      STTProvider
        │                  │                  │
    ┌───┴────┐         ┌───┴────┐         ┌───┴────┐
    │        │         │        │         │        │
  Gemini   Local     Gemini   Local     Gemini   Local
        │
        ▼
    TTSProvider
        │
    ┌───┴────┐
    │        │
  Gemini   Local
```

This makes Gemini the **initial provider**, not a permanent architectural dependency.

## 11. End-to-End Example

```text
"Open Chrome and find my project documentation"
                         │
                         ▼
                    AGENT KERNEL
                         │
                         ▼
                   CONTEXT ENGINE
                         │
                         ▼
                    MODEL ROUTER
                         │
              ┌──────────┴──────────┐
              │                     │
        "Open Chrome"       "Find documentation"
              │                     │
              ▼                     ▼
       DETERMINISTIC            GEMINI
           PATH                reasoning
              │                     │
              └──────────┬──────────┘
                         ▼
                   SECURITY POLICY
                         │
                         ▼
                    BROWSER TOOL
                         │
                  ┌──────┴──────┐
                  ▼             ▼
                 DOM        Accessibility
                  │             │
                  └──────┬──────┘
                         │
                  if insufficient
                         │
                         ▼
                  Gemini Vision
                         │
                         ▼
                      ACTION
                         │
                         ▼
                     VERIFY
                    /       \
               SUCCESS      FAILURE
                  │            │
                  ▼            ▼
                RESULT       REPLAN
                  │
                  ▼
                GEMINI
                  │
                  ▼
                 TTS
                  │
                  ▼
               SPEAKER
```

## 12. Final Design Principles

1. **NewGen owns execution; models provide intelligence.**
2. **Gemini is a provider, not the architecture.**
3. **Deterministic operations bypass LLMs.**
4. **Local AI handles cheap, private, latency-sensitive, and offline tasks.**
5. **Gemini handles complex reasoning and multimodal tasks.**
6. **Accessibility Tree → DOM → OCR → Screenshot → Gemini Vision.**
7. **Cloud usage has explicit cost and frequency limits.**
8. **Security/policy sits between every model and privileged tool.**
9. **Memory, state, secrets, events, audit, and rollback stay local.**
10. **Offline mode is degraded gracefully rather than pretending to equal cloud intelligence.**
11. **Every provider is replaceable through stable interfaces.**
12. **Build incrementally; this diagram is the target architecture, not the Phase-0 implementation scope.**
