# NewGen --- Updated Detailed Architecture

> **Version:** 2.0\
> **Status:** Target architecture\
> **Primary goal:** Fast, efficient, local-first computer-use agent with
> structured decision intelligence and controlled cloud escalation.

------------------------------------------------------------------------

## 1. Architecture Summary

NewGen owns:

-   computer state
-   memory
-   security
-   permissions
-   tools
-   execution
-   verification
-   recovery
-   provider orchestration

Models provide intelligence but **never own final execution authority**.

The core optimization principle is:

> **Use the cheapest, fastest, most reliable intelligence capable of
> solving the current decision. Escalate only when necessary.**

The intelligence hierarchy is:

1.  **Deterministic software**
2.  **Decision cache**
3.  **Jev structured decision intelligence**
4.  **Specialized local AI**
5.  **Local small LLM**
6.  **Gemini 2.5 Flash**
7.  **Gemini 2.5 Pro**
8.  **Human approval / intervention where required**

Jev is **not** a replacement for a general-purpose LLM. It is a
structured decision component used for choices, scores, binary
decisions, routing, confidence, escalation, verification, and recovery.

------------------------------------------------------------------------

# 2. High-Level Architecture

``` text
                           ┌─────────────────────┐
                           │        USER         │
                           │ Voice / Text / UI   │
                           └──────────┬──────────┘
                                      │
                                      ▼
                           ┌─────────────────────┐
                           │ EXPERIENCE LAYER    │
                           │ Voice / Text / UI   │
                           │ Desktop / API       │
                           └──────────┬──────────┘
                                      │
                                      ▼
╔════════════════════════════════════════════════════════════════════════════╗
║                           AGENT KERNEL                                    ║
║                                                                            ║
║ Understand → Context → Decide → Plan → Policy → Execute → Verify         ║
║                                      ↑                    │                ║
║                                      └──── Replan ────────┘                ║
║                                                                            ║
║ Task │ Session │ Interrupt │ Pause │ Resume │ Cancel │ Recovery           ║
╚══════════════════════════════════════╤═════════════════════════════════════╝
                                       │
                                       ▼
                         ┌──────────────────────────┐
                         │      STATE ENGINE        │
                         │                          │
                         │ Task / Session           │
                         │ Screen / App             │
                         │ Tools / Devices          │
                         │ Memory / History         │
                         │ Policy / Resources       │
                         │ Model availability      │
                         └────────────┬─────────────┘
                                      │
                                      ▼
╔════════════════════════════════════════════════════════════════════════════╗
║                         DECISION FABRIC                                   ║
║                                                                            ║
║ L0 Rules → L1 Cache → L2 Jev → L3 Generative Escalation                  ║
╚══════════════════════════════════════╤═════════════════════════════════════╝
                                       │
              ┌────────────────────────┼────────────────────────┐
              │                        │                        │
              ▼                        ▼                        ▼
     ┌────────────────┐       ┌────────────────┐       ┌──────────────────┐
     │ DETERMINISTIC  │       │   LOCAL AI     │       │ CLOUD REASONING  │
     │                │       │                │       │                  │
     │ OS APIs        │       │ OCR            │       │ Gemini Flash     │
     │ Browser APIs   │       │ CV             │       │ Gemini Pro        │
     │ Rules          │       │ VAD/STT/TTS    │       │ Vision           │
     │ Skills         │       │ Embeddings     │       │ Complex planning │
     │ Tool schemas   │       │ Local LLM      │       │ Audio            │
     └───────┬────────┘       └───────┬────────┘       └────────┬─────────┘
             │                        │                         │
             └────────────────────────┼─────────────────────────┘
                                      │
                                      ▼
                           ┌─────────────────────┐
                           │  POLICY / SECURITY  │
                           │ Identity            │
                           │ Permissions         │
                           │ Risk                │
                           │ Approval            │
                           │ Sandbox             │
                           │ Secrets             │
                           │ Audit               │
                           └──────────┬──────────┘
                                      │
                                      ▼
                           ┌─────────────────────┐
                           │ CAPABILITY / TOOL   │
                           │       FABRIC        │
                           │ Computer / Browser  │
                           │ Files / Terminal    │
                           │ APIs / Devices      │
                           │ MCP                 │
                           └──────────┬──────────┘
                                      │
                                      ▼
                           ┌─────────────────────┐
                           │     REAL WORLD      │
                           │        / OS         │
                           └─────────────────────┘
```

------------------------------------------------------------------------

# 3. Core Design Principles

## 3.1 NewGen owns execution

Models may propose:

-   actions
-   plans
-   tool choices
-   classifications
-   risk estimates
-   recovery strategies

NewGen owns:

-   permissions
-   tool execution
-   filesystem access
-   browser control
-   OS actions
-   device access
-   secrets
-   state transitions
-   audit
-   rollback
-   verification

### Fundamental rule

``` text
Model
  ↓
Proposed structured action
  ↓
Agent Kernel
  ↓
Policy Engine
  ↓
Tool Executor
  ↓
Operating System
```

Never:

``` text
LLM → unrestricted shell
LLM → unrestricted filesystem
LLM → unrestricted browser
LLM → privileged device
```

------------------------------------------------------------------------

## 3.2 Deterministic before probabilistic

If software can solve the problem reliably, do not call a model.

Examples:

``` text
"Open Chrome"
→ OS/application launcher

"Press Ctrl+L"
→ keyboard skill

"Is file X present?"
→ filesystem

"Which browser tab is active?"
→ browser API / accessibility tree

"Click known button e17"
→ UI automation
```

------------------------------------------------------------------------

## 3.3 Structured decisions before generative reasoning

Many agent decisions do not require generated text.

Examples:

-   Which tool?
-   Which action?
-   Is vision required?
-   Should we retry?
-   Is the task complete?
-   Is confirmation required?
-   Should we escalate?
-   Is the current UI candidate correct?

These belong to the Decision Fabric.

------------------------------------------------------------------------

## 3.4 Generative models solve generative problems

Use generative reasoning for:

-   complex planning
-   novel reasoning
-   code generation
-   difficult natural-language interpretation
-   complex troubleshooting
-   multimodal reasoning
-   explanations
-   difficult recovery
-   synthesis

Do not use a large model just to select between five known actions.

------------------------------------------------------------------------

## 3.5 State over repeated prompt reconstruction

NewGen maintains structured state and passes only relevant context to
each component.

``` text
FULL SYSTEM STATE
       ↓
Context Engine
       ↓
Relevant state
       ↓
Decision / Model / Tool
```

------------------------------------------------------------------------

## 3.6 Event-driven intelligence

Models are not called after every mouse movement or every screen frame.

AI calls occur at meaningful decision points:

-   new task
-   ambiguity
-   unexpected state
-   failed action
-   confidence degradation
-   policy boundary
-   escalation
-   verification failure
-   explicit user request

------------------------------------------------------------------------

## 3.7 Verify every meaningful action

``` text
ACTION
  ↓
OBSERVE
  ↓
VERIFY
```

If verification fails:

``` text
RETRY
  ↓
REOBSERVE
  ↓
REPLAN
  ↓
ESCALATE
```

------------------------------------------------------------------------

# 4. Agent Kernel

The Agent Kernel is the central orchestration layer.

## Responsibilities

``` text
Understand
Context
Decide
Plan
Policy
Execute
Verify
Recover
Replan
Learn
```

## Components

``` text
Agent Kernel
├── Task Manager
├── Session Manager
├── Intent Interpreter
├── Context Interface
├── Decision Fabric Interface
├── Planner Interface
├── Policy Interface
├── Tool Executor Interface
├── Verification Engine
├── Recovery Manager
├── Interrupt Manager
├── Pause / Resume
├── Cancellation
└── Event Bus Interface
```

The Kernel must remain provider-independent.

It should not contain Gemini-specific or Jev-specific implementation
details.

------------------------------------------------------------------------

# 5. State Engine

The State Engine is NewGen's source of truth for execution context.

## State model

``` text
STATE
├── User State
│   ├── Preferences
│   ├── Permissions
│   └── Session context
│
├── Task State
│   ├── Goal
│   ├── Current step
│   ├── Plan
│   ├── Constraints
│   └── Completion criteria
│
├── World State
│   ├── Active application
│   ├── Windows
│   ├── Browser tabs
│   ├── Files
│   └── Devices
│
├── Screen State
│   ├── Accessibility tree
│   ├── DOM
│   ├── OCR
│   ├── Screenshot metadata
│   └── UI elements
│
├── Tool State
│   ├── Available tools
│   ├── Tool health
│   ├── Tool permissions
│   └── Previous results
│
├── Model State
│   ├── Available providers
│   ├── Model health
│   ├── Latency
│   ├── Cost
│   └── Availability
│
├── Policy State
│   ├── Permissions
│   ├── Risk
│   ├── Approval
│   └── Security constraints
│
└── Execution State
    ├── Previous actions
    ├── Observations
    ├── Errors
    ├── Verification
    └── Recovery attempts
```

------------------------------------------------------------------------

# 6. Context Engine

The Context Engine converts the full state into the smallest useful
context for a specific operation.

## Goal

Reduce:

-   token usage
-   latency
-   model confusion
-   unnecessary privacy exposure
-   repeated information

Example:

``` text
User:
"Click settings."

Full state:
  desktop
  memory
  files
  browser history
  task history
  devices
  etc.

Relevant context:
  application = browser
  current screen = account page
  candidate buttons = [...]
  target intent = settings
```

Only the relevant context is passed to the decision or reasoning
component.

------------------------------------------------------------------------

# 7. Decision Fabric

The Decision Fabric is the main architectural addition.

It decides:

-   whether AI is required
-   which intelligence class is appropriate
-   whether vision is required
-   whether cloud is required
-   whether confirmation is required
-   whether the action should be retried
-   whether the task is complete
-   whether the system should reobserve
-   whether the system should replan

## Decision hierarchy

``` text
                 DECISION REQUEST
                        │
                        ▼
              ┌──────────────────┐
              │ L0 DETERMINISTIC │
              │ rules / schemas  │
              └────────┬─────────┘
                       │
                 answer available?
                    /        \
                  YES         NO
                   │           │
                   ▼           ▼
                RESULT      L1 CACHE
                               │
                          cached answer?
                           /          \
                         YES           NO
                          │             │
                          ▼             ▼
                       RESULT         L2 JEV
                                        │
                                  structured answer?
                                   /           \
                                 YES            NO
                                  │              │
                                  ▼              ▼
                               RESULT      L3 GENERATIVE
                                               │
                                    ┌──────────┴──────────┐
                                    ▼                     ▼
                               Local LLM           Gemini Flash
                                                          │
                                                   insufficient?
                                                     /      \
                                                   NO        YES
                                                   │          │
                                                   ▼          ▼
                                                RESULT    Gemini Pro
```

------------------------------------------------------------------------

# 8. L0 --- Deterministic Decision Layer

Always check deterministic rules first.

Examples:

``` text
known command
known tool
known application
known UI element
known API
known shortcut
known permission
known recovery
known workflow
```

No model call should occur when the deterministic answer is sufficient.

------------------------------------------------------------------------

# 9. L1 --- Decision Cache

Repeated decisions should not repeatedly invoke AI.

Cache candidates:

``` text
task pattern
application state
screen signature
UI structure
tool selection
routing decision
stable recovery procedure
known workflow
```

Each cache entry should contain:

``` text
state signature
decision
confidence
source
model/provider
model version
policy version
timestamp
expiry
```

Security-sensitive decisions must have strict invalidation rules.

------------------------------------------------------------------------

# 10. L2 --- Jev Decision Intelligence

## Role

Jev is a **structured decision engine**.

Use it for:

``` text
Choice
Score
Noul / binary decision
```

Examples:

``` text
Which action should happen next?
Should we ask for confirmation?
Is vision required?
Is the task complete?
Which UI candidate is correct?
Should we retry?
Should we escalate?
Which provider should be used?
How risky is this action?
```

Jev should not replace:

-   planning
-   coding
-   long-form reasoning
-   explanation
-   complex generation

------------------------------------------------------------------------

# 11. Jev Decision Pipeline

``` text
Structured State
      │
      ▼
Decision Question Set
      │
      ▼
Jev
      │
      ├── Choice
      ├── Noul
      └── Score
      │
      ▼
Decision Interpreter
      │
      ▼
Policy / Routing
      │
      ▼
Action or Escalation
```

------------------------------------------------------------------------

# 12. Batch Decision Questions

When several questions use the same state, evaluate them together.

Example:

``` text
state:
  task = "upload report"
  application = "browser"
  page = "drive"
  file = "report.pdf"

questions:
  next_action:
    choice:
      - click_upload
      - select_file
      - verify
      - ask_user

  needs_confirmation:
    noul

  risk_level:
    score

  needs_vision:
    noul

  task_complete:
    noul
```

This avoids multiple independent decision calls for the same state.

------------------------------------------------------------------------

# 13. Jev Decision Domains

## 13.1 Routing

``` text
deterministic
local_specialist
local_llm
gemini_flash
gemini_pro
human
```

## 13.2 Action selection

``` text
click
type
scroll
keypress
wait
open
close
search
reobserve
ask_user
```

## 13.3 Perception escalation

``` text
accessibility_sufficient
dom_sufficient
ocr_sufficient
local_vision_required
gemini_vision_required
```

## 13.4 Recovery

``` text
retry_same
retry_modified
reobserve
alternate_tool
vision
local_reasoning
cloud_reasoning
replan
ask_user
abort
```

## 13.5 Verification

``` text
success
failure
uncertain
reobserve
reasoning_required
```

## 13.6 Safety classification

``` text
risk_level
requires_confirmation
requires_authentication
allowed
blocked
escalate
```

Jev can classify or recommend. The Policy Engine remains authoritative.

------------------------------------------------------------------------

# 14. Confidence and Escalation

Jev confidence is a routing signal, not a security override.

Conceptual behavior:

``` text
HIGH CONFIDENCE
    ↓
execute if policy allows

MEDIUM CONFIDENCE
    ↓
reobserve / verify

LOW CONFIDENCE
    ↓
stronger intelligence

VERY LOW / CONFLICTING
    ↓
ask user / stop
```

Production thresholds should be determined through evaluation rather
than assumed.

Configurable thresholds:

``` text
decision_confidence_threshold
action_confidence_threshold
vision_escalation_threshold
replan_threshold
human_review_threshold
```

------------------------------------------------------------------------

# 15. L3 --- Local AI

Local AI is used for:

-   low latency
-   privacy-sensitive operations
-   offline operation
-   lightweight reasoning
-   OCR
-   VAD
-   STT/TTS
-   embeddings
-   classification
-   computer vision
-   local small LLM reasoning

## Hardware target

``` text
RAM: 16 GB
GPU: RTX 3050 4 GB
```

The architecture should not depend on large local reasoning or VLM
models.

------------------------------------------------------------------------

# 16. Local AI Stack

``` text
LOCAL AI
├── Small quantized LLM
├── OCR
├── VAD
├── STT
├── TTS
├── Embeddings
├── UI classifier
├── Lightweight vision
├── Gesture detection
└── Other specialist models
```

Each model must expose a capability contract.

------------------------------------------------------------------------

# 17. Generative Cloud Layer

## 17.1 Gemini 2.5 Flash

Primary cloud generative fallback.

Use for:

-   complex reasoning
-   multi-step planning
-   difficult natural-language tasks
-   difficult multimodal reasoning
-   vision fallback
-   complex recovery
-   tasks beyond local capability

Do not call Flash merely because the system is online.

------------------------------------------------------------------------

## 17.2 Gemini 2.5 Pro

Deep reasoning fallback.

Use when:

-   Flash is insufficient
-   local reasoning is insufficient
-   task complexity is high
-   difficult analysis is required
-   recovery repeatedly fails
-   explicit deep reasoning is requested

The routing policy should remain configurable.

------------------------------------------------------------------------

# 18. Complete Model Escalation Ladder

``` text
TASK
 │
 ▼
Deterministic?
 ├── YES → execute
 │
 └── NO
      ↓
Decision cache?
 ├── YES → execute cached decision
 │
 └── NO
      ↓
Jev structured decision?
 ├── YES → execute / route
 │
 └── NO
      ↓
Local specialist?
 ├── YES → execute
 │
 └── NO
      ↓
Local LLM?
 ├── sufficient → execute
 │
 └── insufficient
      ↓
Gemini Flash
 │
 ├── sufficient → execute
 │
 └── insufficient
      ↓
Gemini Pro
```

------------------------------------------------------------------------

# 19. Planner

The Planner remains separate from Jev.

## Planner responsibilities

``` text
Goal
 ↓
Decompose
 ↓
Generate steps
 ↓
Identify dependencies
 ↓
Build executable plan
```

Possible planner providers:

``` text
Local LLM
Gemini Flash
Gemini Pro
```

Jev helps decide:

``` text
which step next
whether a step remains valid
whether escalation is needed
whether current state satisfies a step
whether recovery is needed
```

------------------------------------------------------------------------

# 20. Plan / Decide Separation

``` text
USER GOAL
    │
    ▼
  PLANNER
    │
    ▼
EXECUTION PLAN
    │
    ▼
   JEV
    │
    ├── next step
    ├── valid?
    ├── risk?
    ├── continue?
    └── escalate?
    │
    ▼
 POLICY
    │
    ▼
 EXECUTE
```

This avoids asking a generative model to regenerate the entire plan
after every small action.

------------------------------------------------------------------------

# 21. Computer-Use Perception Hierarchy

``` text
                 SCREEN / APPLICATION
                          │
                          ▼
                 Accessibility Tree
                          │
                     sufficient?
                      /       \
                    YES        NO
                     │          │
                     ▼          ▼
                  Grounding    DOM
                                │
                             sufficient?
                              /       \
                            YES        NO
                             │          │
                             ▼          ▼
                          Grounding   OCR
                                        │
                                     sufficient?
                                      /       \
                                    YES        NO
                                     │          │
                                     ▼          ▼
                                  Grounding  Screenshot
                                                 │
                                                 ▼
                                         Local Vision / CV
                                                 │
                                            insufficient?
                                                 │
                                                 ▼
                                          Gemini Vision
                                                 │
                                                 ▼
                                             Grounding
                                                 │
                                                 ▼
                                              Action
                                                 │
                                                 ▼
                                             Verify
```

Core rule:

> Accessibility Tree → DOM → OCR → local vision/screenshot → Gemini
> Vision.

Gemini Vision is a fallback rather than a continuous perception loop.

------------------------------------------------------------------------

# 22. Structured Screen State

Raw screenshots should not be repeatedly sent when structured
information is enough.

Example:

``` json
{
  "application": "browser",
  "window": "GitHub",
  "url": "https://example.com",
  "elements": [
    {
      "id": "e17",
      "role": "button",
      "name": "Search",
      "bounds": [100, 200, 180, 240],
      "enabled": true
    }
  ],
  "focused_element": "e17"
}
```

Jev and deterministic code should operate on structured state whenever
possible.

------------------------------------------------------------------------

# 23. Computer-Use Decision Loop

``` text
USER GOAL
   │
   ▼
GET STRUCTURED SCREEN STATE
   │
   ▼
DETERMINISTIC MATCH?
   ├── YES → ACTION
   │
   └── NO
        ↓
       JEV
        │
        ├── known candidate → ACTION
        ├── reobserve → perception
        ├── vision → local/Gemini vision
        └── reasoning → local/Gemini
                           │
                           ▼
                         ACTION
                           │
                           ▼
                         VERIFY
```

------------------------------------------------------------------------

# 24. Action Object

Every proposed action becomes a structured internal action before
execution.

Example:

``` json
{
  "action": "click",
  "target": {
    "element_id": "e17"
  },
  "source": "jev",
  "confidence": 0.94,
  "requires_confirmation": false
}
```

The Policy Engine evaluates it before execution.

------------------------------------------------------------------------

# 25. Policy and Security

``` text
MODEL
  │
  ▼
PROPOSED ACTION
  │
  ▼
AGENT KERNEL
  │
  ▼
POLICY ENGINE
  │
  ├── Identity
  ├── Permissions
  ├── Risk
  ├── Approval
  ├── Sandbox
  ├── Secrets
  └── Audit
  │
  ▼
TOOL EXECUTOR
  │
  ▼
OPERATING SYSTEM
```

Fundamental security rule:

> **Models propose. Policy decides. Tools execute.**

------------------------------------------------------------------------

# 26. Risk Levels

Example policy categories:

``` text
LOW
├── read public UI
├── navigation
└── non-destructive actions

MEDIUM
├── write files
├── modify documents
├── send messages
└── external API mutations

HIGH
├── delete data
├── financial actions
├── credential operations
├── security changes
└── irreversible operations
```

Exact policy is configurable.

------------------------------------------------------------------------

# 27. Verification Engine

Verification is a first-class subsystem.

``` text
ACTION
  ↓
EXPECTED STATE
  ↓
OBSERVE
  ↓
COMPARE
  ↓
SUCCESS / FAILURE / UNCERTAIN
```

Verification sources:

``` text
Accessibility Tree
DOM
Filesystem
Browser state
Tool response
Application state
OCR
Screenshot
Local vision
Gemini Vision
```

------------------------------------------------------------------------

# 28. Recovery Engine

When verification fails:

``` text
FAILURE
   │
   ▼
Deterministic recovery?
 ├── YES → recover
 │
 └── NO
      ↓
     JEV
      │
      ├── retry
      ├── reobserve
      ├── alternate tool
      ├── vision
      ├── local reasoning
      ├── Gemini
      ├── replan
      └── ask user
```

Recovery must be bounded.

``` text
max_same_action_retries
max_recovery_attempts
max_replan_attempts
max_total_task_time
```

No infinite agent loops.

------------------------------------------------------------------------

# 29. Memory Architecture

Memory remains local.

``` text
MEMORY
├── Working Memory
├── Session Memory
├── Episodic Memory
├── Semantic Memory
├── User Preferences
├── Tool Knowledge
├── Workflow Knowledge
└── Decision Cache
```

Models receive only relevant memory.

------------------------------------------------------------------------

# 30. Memory vs Decision Cache

These are different systems.

## Memory

Stores information.

``` text
"user prefers dark mode"
```

## Decision Cache

Stores reusable decisions.

``` text
"On this stable UI state, e17 was the correct target."
```

Decision cache entries require state validation and invalidation.

------------------------------------------------------------------------

# 31. Event Bus

The Event Bus connects subsystems without tightly coupling them.

Important events:

``` text
task.created
task.updated
task.completed
task.cancelled

screen.changed
application.changed
browser.changed

decision.requested
decision.completed
decision.failed

model.started
model.completed
model.failed

tool.started
tool.completed
tool.failed

policy.approved
policy.denied
approval.requested

action.started
action.completed
action.failed

verification.started
verification.completed
verification.failed

replan.started
replan.completed
```

------------------------------------------------------------------------

# 32. Scheduler and Resource Manager

Track:

``` text
CPU
RAM
VRAM
model memory
model availability
network
latency
cloud budget
concurrency
device availability
```

The scheduler should avoid loading multiple GPU-heavy models
simultaneously when VRAM is constrained.

------------------------------------------------------------------------

# 33. Model Registry

NewGen needs a central model registry.

Each model exposes:

``` text
provider
model
capabilities
modalities
local/cloud
memory requirement
latency estimate
cost estimate
context size
privacy class
quality class
availability
health
```

Example:

``` yaml
jev:
  provider: typesafe
  class: structured_decision
  modalities:
    - structured_text
  location: cloud
  roles:
    - routing
    - classification
    - scoring
    - escalation
    - verification

gemini_flash:
  provider: gemini
  class: generative
  modalities:
    - text
    - vision
  location: cloud
  roles:
    - reasoning
    - planning
    - vision_fallback

gemini_pro:
  provider: gemini
  class: generative
  modalities:
    - text
    - vision
  location: cloud
  roles:
    - deep_reasoning
```

------------------------------------------------------------------------

# 34. Provider Abstraction

Do not hard-code Gemini or Jev into the Agent Kernel.

``` text
                    AGENT KERNEL
                         │
                         ▼
                 PROVIDER INTERFACES
                         │
       ┌─────────────────┼──────────────────┐
       │                 │                  │
       ▼                 ▼                  ▼
  LLMProvider      DecisionProvider    VisionProvider
       │                 │                  │
   ┌───┴───┐         ┌───┴────┐         ┌──┴─────┐
   │       │         │        │         │        │
 Local   Gemini     Jev     Local      Local   Gemini
                       Decision AI
```

Additional interfaces:

``` text
STTProvider
TTSProvider
EmbeddingProvider
OCRProvider
VisionProvider
DecisionProvider
LLMProvider
```

------------------------------------------------------------------------

# 35. DecisionProvider Interface

Conceptual interface:

``` typescript
interface DecisionProvider {
  evaluate(
    state: StructuredState,
    questions: DecisionQuestion[]
  ): Promise<DecisionResult>;
}
```

Implementations:

``` text
JevDecisionProvider
LocalDecisionProvider
RuleDecisionProvider
```

The Agent Kernel does not need to know which provider produced the
decision.

------------------------------------------------------------------------

# 36. LLMProvider Interface

``` typescript
interface LLMProvider {
  generate(
    request: LLMRequest
  ): Promise<LLMResponse>;
}
```

Implementations:

``` text
LocalLLMProvider
GeminiFlashProvider
GeminiProProvider
```

------------------------------------------------------------------------

# 37. VisionProvider Interface

``` typescript
interface VisionProvider {
  analyze(
    image: Image,
    context: VisionContext
  ): Promise<VisionResult>;
}
```

Implementations:

``` text
LocalVisionProvider
GeminiVisionProvider
```

------------------------------------------------------------------------

# 38. Routing Policy

Routing should consider:

``` text
capability
complexity
confidence
latency
privacy
cost
connectivity
resource availability
risk
model health
task urgency
```

Conceptual interface:

``` text
route(task, state, constraints)
```

returns:

``` text
capability
provider
model
reason
expected_latency
estimated_cost
confidence_requirement
fallback
```

------------------------------------------------------------------------

# 39. Routing Objective

NewGen should not simply select the "smartest" model.

Conceptually optimize:

``` text
MINIMIZE

latency
+ cost
+ privacy exposure
+ resource usage
+ failure probability

SUBJECT TO

quality >= required threshold
policy == allowed
capability == supported
```

This is the central efficiency philosophy.

------------------------------------------------------------------------

# 40. Cloud Governance

All cloud calls pass through governance.

``` text
CLOUD REQUEST
      │
      ▼
CLOUD GOVERNANCE
      │
 ┌────┼───────────┐
 ▼    ▼           ▼
Token Call       Cost
limit  limit     limit
 │      │          │
 └──────┼──────────┘
        ▼
Privacy policy
        │
        ▼
Provider
```

Track:

``` text
input tokens
output tokens
vision calls
audio calls
latency
cost
failure rate
provider
model
task
```

------------------------------------------------------------------------

# 41. Cloud Budget

Per-task controls:

``` text
max_cloud_calls
max_vision_calls
max_reasoning_escalations
max_tokens
max_cost
max_wall_time
```

Example policy:

``` text
Simple:
  cloud_calls = 0

Moderate:
  cloud_calls <= 1

Complex:
  Flash <= 1
  Pro only after escalation
```

These are defaults and should be tuned through evaluation.

------------------------------------------------------------------------

# 42. Privacy Routing

Before cloud escalation:

``` text
Sensitive information?
       │
   ┌───┴────┐
  NO       YES
  │          │
  ▼          ▼
Cloud     Local sufficient?
allowed       │
          ┌───┴────┐
         YES       NO
          │         │
          ▼         ▼
        Local   Redact if possible
                    │
                    ▼
              Cloud if policy allows
```

Secrets should never be included in model context unless required and
explicitly permitted.

------------------------------------------------------------------------

# 43. Online / Offline Architecture

Connectivity changes capability availability, not the core architecture.

``` text
                         NEWGEN
                            │
                  Connectivity Manager
                            │
             ┌──────────────┴──────────────┐
             │                             │
           ONLINE                        OFFLINE
             │                             │
       ┌─────┴─────┐                 ┌─────┴─────┐
       │           │                 │           │
     Local       Cloud             Local    Deterministic
       │           │                 │
       └─────┬─────┘                 │
             │                       │
             └──────────┬────────────┘
                        ▼
                 Decision Fabric
                        │
                        ▼
                    Execution
```

If Jev is unavailable:

``` text
Jev unavailable
      ↓
deterministic rules
      ↓
local decision model / local LLM
      ↓
if still uncertain
      ↓
ask user / defer / queue
```

------------------------------------------------------------------------

# 44. Voice Architecture

## Online

``` text
MIC
 │
 ▼
VAD
 │
 ▼
Gemini Live / Cloud STT
 │
 ▼
Agent Kernel
 │
 ▼
Decision Fabric
 │
 ▼
Policy
 │
 ▼
Tools
 │
 ▼
Result
 │
 ▼
Gemini / Live Response
 │
 ▼
TTS / Live Audio
 │
 ▼
SPEAKER
```

## Offline

``` text
MIC
 │
 ▼
Local VAD
 │
 ▼
Local STT
 │
 ▼
Local intent / LLM
 │
 ▼
Decision Fabric
 │
 ▼
Local Tools
 │
 ▼
Local TTS
 │
 ▼
SPEAKER
```

------------------------------------------------------------------------

# 45. Voice Optimization

Voice should not send every utterance to a large reasoning model.

``` text
VOICE INPUT
    ↓
VAD
    ↓
Intent / command classification
    ↓
Deterministic?
   /       \
 YES       NO
  │         │
  ▼         ▼
Execute    Jev / Local
             │
        reasoning required?
          /          \
        NO            YES
        │              │
        ▼              ▼
      Execute      Gemini
```

------------------------------------------------------------------------

# 46. Observability

Track:

``` text
Task latency
Decision latency
Model latency
Tool latency
Verification latency

Model calls
Decision calls
Cloud calls
Vision calls

Tokens
Cost
VRAM
RAM
CPU

Task success
Action success
Decision accuracy
Failure rate
Retry rate
Replan rate
Escalation rate
Human intervention
```

------------------------------------------------------------------------

# 47. Decision Trace

Important decisions should be recorded.

Example:

``` json
{
  "decision_id": "d_123",
  "task_id": "t_456",
  "state_hash": "abc",
  "decision_type": "next_action",
  "provider": "jev",
  "result": "click",
  "confidence": 0.94,
  "policy_result": "allowed",
  "execution_result": "success"
}
```

This enables debugging, evaluation, and regression testing.

------------------------------------------------------------------------

# 48. Evaluation System

The architecture should evaluate not only models but the entire decision
system.

Metrics:

``` text
Decision accuracy
Confidence calibration
False escalation
Missed escalation
Unnecessary Gemini calls
Unnecessary vision calls
Action success
Task success
Recovery success
Latency
Cost
Privacy exposure
```

------------------------------------------------------------------------

# 49. Jev Evaluation

Do not assume Jev is always better.

Evaluate it against:

``` text
deterministic rules
local classifier
local LLM
Gemini Flash
```

For:

``` text
routing
UI candidate selection
risk classification
verification
recovery
escalation
task completion classification
```

Measure:

``` text
accuracy
calibration
latency
cost
failure modes
```

Jev should be retained where it provides measurable value.

------------------------------------------------------------------------

# 50. End-to-End Example --- Simple Task

User:

> "Open Chrome."

``` text
USER
 ↓
AGENT KERNEL
 ↓
STATE ENGINE
 ↓
DECISION FABRIC
 ↓
DETERMINISTIC SKILL
 ↓
POLICY
 ↓
OPEN CHROME
 ↓
VERIFY
 ↓
SUCCESS
```

No Jev.

No local LLM.

No Gemini.

------------------------------------------------------------------------

# 51. End-to-End Example --- UI Decision

User:

> "Click the settings button."

``` text
USER
 ↓
AGENT KERNEL
 ↓
ACCESSIBILITY / DOM
 ↓
candidate elements
 ↓
DETERMINISTIC MATCH?
 ├── YES → CLICK
 │
 └── NO
      ↓
     JEV
      ↓
   select candidate
      ↓
    POLICY
      ↓
     CLICK
      ↓
    VERIFY
```

No Gemini unless the structured UI state is insufficient.

------------------------------------------------------------------------

# 52. End-to-End Example --- Complex Task

User:

> "Inspect the authentication code, find the refresh-token bug, fix it,
> run tests, and explain the change."

``` text
USER
 ↓
AGENT KERNEL
 ↓
CONTEXT ENGINE
 ↓
PLANNER
 ↓
EXECUTION PLAN
 ↓
DECISION FABRIC
 ├── tool selection
 ├── next step
 ├── risk
 └── escalation
 ↓
LOCAL CODE ANALYSIS
 ↓
INSUFFICIENT?
 └── GEMINI FLASH
       ↓
    deeper analysis
       ↓
    proposed patch
       ↓
    POLICY
       ↓
    APPLY PATCH
       ↓
    RUN TESTS
       ↓
    VERIFY
       │
    ┌──┴──┐
  PASS   FAIL
   │       │
   ▼       ▼
CONTINUE  JEV
            ↓
       retry / replan /
       escalate
            ↓
       Gemini Pro if
       required
```

------------------------------------------------------------------------

# 53. End-to-End Example --- Computer Use

``` text
USER:
"Find my project documentation in the browser."

        ↓
AGENT KERNEL

        ↓
STATE ENGINE
  current app
  tabs
  URL
  task state

        ↓
DECISION FABRIC

        ↓
Browser API / DOM

        ↓
Enough information?
    /             \
  YES              NO
   │                │
   ▼                ▼
Jev / deterministic  OCR / screenshot
                        │
                        ▼
                    Local vision
                        │
                    insufficient?
                        │
                        ▼
                  Gemini Vision

        ↓
ACTION

        ↓
VERIFY

        ├── SUCCESS → RESULT
        └── FAILURE → RECOVERY / REPLAN
```

------------------------------------------------------------------------

# 54. Failure Handling

## Model failure

``` text
provider failure
 ↓
bounded retry
 ↓
alternate provider
 ↓
local fallback
 ↓
ask user / defer
```

## Tool failure

``` text
tool failure
 ↓
inspect error
 ↓
deterministic recovery
 ↓
Jev recovery decision
 ↓
alternate tool / reobserve
 ↓
replan
```

## Perception failure

``` text
Accessibility
 ↓
DOM
 ↓
OCR
 ↓
Screenshot
 ↓
Local vision
 ↓
Gemini Vision
```

## Decision failure

``` text
Jev unavailable
 ↓
rules
 ↓
local decision model / local LLM
 ↓
generative model
 ↓
human
```

------------------------------------------------------------------------

# 55. Interruptibility

Every task must support:

``` text
pause
resume
cancel
user override
emergency stop
```

Cancellation must stop or safely terminate active tool execution.

------------------------------------------------------------------------

# 56. Rollback

Where supported:

``` text
ACTION
 ↓
SNAPSHOT / TRANSACTION
 ↓
EXECUTE
 ↓
VERIFY
 ↓
COMMIT
```

On failure:

``` text
ROLLBACK
```

External irreversible operations must be explicitly handled by policy.

------------------------------------------------------------------------

# 57. Capability / Tool Fabric

``` text
CAPABILITY FABRIC
├── Computer
│   ├── Mouse
│   ├── Keyboard
│   ├── Windows
│   └── Screen
│
├── Browser
│   ├── Navigation
│   ├── DOM
│   ├── Tabs
│   ├── Downloads
│   └── Forms
│
├── Files
│   ├── Read
│   ├── Write
│   ├── Move
│   ├── Search
│   └── Delete
│
├── Terminal
│   ├── Commands
│   ├── Processes
│   └── Environment
│
├── APIs
│   ├── HTTP
│   ├── MCP
│   └── Service connectors
│
└── Devices
    ├── Camera
    ├── Microphone
    ├── Bluetooth
    ├── USB
    └── Printers
```

Every capability exposes:

``` text
name
description
input schema
output schema
permissions
risk level
availability
rollback support
verification method
```

------------------------------------------------------------------------

# 58. Capability Discovery

The Agent Kernel should never assume a tool exists.

``` text
TASK
 ↓
Capability Registry
 ↓
available capabilities
 ↓
Decision Fabric
 ↓
select capability
```

This allows NewGen to adapt to different machines.

------------------------------------------------------------------------

# 59. Resource-Aware Model Selection

The router should consider hardware state.

Example:

``` text
VRAM available = low
        ↓
avoid loading local LLM
        ↓
use CPU/local lightweight model
or cloud if policy permits
```

Another example:

``` text
Network unavailable
        ↓
remove cloud providers
        ↓
local + deterministic path
```

Another:

``` text
Cloud budget exhausted
        ↓
disable Gemini escalation
        ↓
local / deterministic / user
```

------------------------------------------------------------------------

# 60. Privacy-Aware Model Selection

Every model should declare a privacy class.

``` text
LOCAL_ONLY
LOCAL_PREFERRED
CLOUD_ALLOWED
CLOUD_REQUIRED
```

The routing engine must enforce this.

------------------------------------------------------------------------

# 61. Task Complexity

Tasks should have an estimated complexity.

``` text
TRIVIAL
  ↓
SIMPLE
  ↓
MODERATE
  ↓
COMPLEX
  ↓
VERY_COMPLEX
```

Complexity is a routing signal, not a guarantee.

A complex-looking task may still resolve deterministically.

A simple-looking task may require vision or deep reasoning.

------------------------------------------------------------------------

# 62. Intelligence Selection Matrix

  Need                           Primary path
  ------------------------------ ----------------
  Known operation                Deterministic
  Known UI state                 Deterministic
  Cached stable decision         Decision cache
  Structured routing             Jev
  Action choice                  Jev
  Risk classification            Policy + Jev
  Verification classification    Jev
  Recovery selection             Jev
  OCR                            Local OCR
  VAD                            Local VAD
  Lightweight CV                 Local CV
  Private/simple reasoning       Local LLM
  Offline reasoning              Local LLM
  Complex planning               Gemini Flash
  Complex multimodal reasoning   Gemini Flash
  Difficult reasoning            Gemini Pro
  Dangerous authorization        Policy / human

------------------------------------------------------------------------

# 63. What Jev Must Not Become

Avoid these anti-patterns.

## Anti-pattern 1 --- Jev as universal LLM

``` text
Everything → Jev
```

Wrong.

## Anti-pattern 2 --- Jev on every action

``` text
click
 ↓
Jev
type
 ↓
Jev
scroll
 ↓
Jev
```

Wrong.

## Anti-pattern 3 --- Jev overriding policy

``` text
Jev says safe
 ↓
execute dangerous operation
```

Wrong.

## Anti-pattern 4 --- Generative model for simple routing

``` text
"Which of A/B/C should I use?"
 ↓
large reasoning model
```

Unnecessary when structured decision intelligence can solve it.

------------------------------------------------------------------------

# 64. What Gemini Must Not Become

Avoid:

``` text
every screen → Gemini
every mouse event → Gemini
every command → Gemini
every verification → Gemini
every routing decision → Gemini
```

Gemini is an escalation layer.

------------------------------------------------------------------------

# 65. What the Local LLM Must Not Become

Avoid forcing the small local model to solve:

``` text
large codebase reasoning
very complex multimodal tasks
deep long-horizon planning
tasks beyond its context/capability
```

Local-first does not mean local-only.

------------------------------------------------------------------------

# 66. Final Intelligence Architecture

``` text
╔══════════════════════════════════════════════════════════════╗
║                    NEWGEN INTELLIGENCE                     ║
╚══════════════════════════════════════════════════════════════╝

                         USER TASK
                             │
                             ▼
                       STATE ENGINE
                             │
                             ▼
                    ┌─────────────────┐
                    │ DECISION FABRIC │
                    └────────┬────────┘
                             │
             ┌───────────────┼────────────────┐
             │               │                │
             ▼               ▼                ▼
       DETERMINISTIC       CACHE             JEV
             │               │                │
             └───────────────┼────────────────┘
                             │
                             ▼
                    SPECIALIST LOCAL AI
                             │
                             ▼
                       LOCAL SMALL LLM
                             │
                        insufficient
                             │
                             ▼
                    GEMINI 2.5 FLASH
                             │
                        insufficient
                             │
                             ▼
                    GEMINI 2.5 PRO
                             │
                             ▼
                       POLICY ENGINE
                             │
                             ▼
                      TOOL EXECUTION
                             │
                             ▼
                         OBSERVE
                             │
                             ▼
                         VERIFY
                             │
                    ┌────────┴────────┐
                    ▼                 ▼
                 SUCCESS           FAILURE
                    │                 │
                    ▼                 ▼
                CONTINUE             JEV
                                      │
                           retry / recover /
                           reobserve / replan /
                           escalate / ask user
```

------------------------------------------------------------------------

# 67. Final Architecture Principles

1.  **NewGen owns execution; models provide intelligence.**
2.  **Deterministic operations bypass AI.**
3.  **Structured decisions bypass generative reasoning whenever
    possible.**
4.  **Jev is a Decision Intelligence provider, not a general-purpose
    LLM.**
5.  **Local AI handles cheap, private, latency-sensitive, and offline
    tasks.**
6.  **Gemini 2.5 Flash handles complex reasoning and multimodal
    fallback.**
7.  **Gemini 2.5 Pro handles deeper reasoning when escalation is
    justified.**
8.  **Models are called at decision points, not continuously.**
9.  **Accessibility Tree → DOM → OCR → local vision → Gemini Vision is
    the perception escalation path.**
10. **Vision models are fallbacks, not continuous screen observers.**
11. **Planner and Decision Intelligence remain separate
    responsibilities.**
12. **Jev can recommend; Policy remains authoritative.**
13. **Every meaningful action is verified.**
14. **Failures trigger bounded recovery, not infinite loops.**
15. **Memory, state, secrets, audit, and rollback remain local.**
16. **Cloud usage is governed by cost, token, privacy, and frequency
    limits.**
17. **Provider implementations are replaceable through stable
    interfaces.**
18. **Resource state participates in model routing.**
19. **Decision quality is evaluated independently from model quality.**
20. **The system optimizes for capability per unit of latency, cost, and
    resource usage.**
21. **Offline mode degrades gracefully rather than pretending to equal
    cloud intelligence.**
22. **Build incrementally; this is the target architecture, not the
    Phase-0 implementation scope.**

------------------------------------------------------------------------

# 68. Recommended Initial Implementation Order

The architecture is broad, but implementation should remain incremental.

## Phase 0 --- UI / Configuration

Implement only the configuration experience:

``` text
Local model
Decision engine
Gemini Flash
Gemini Pro
Vision fallback
Voice
Cloud limits
Privacy mode
```

No full routing logic is required yet.

------------------------------------------------------------------------

## Phase 1 --- Deterministic Core

Implement:

``` text
Agent Kernel
State
Event Bus
Capability Registry
Tool Executor
Policy boundary
Verification
```

------------------------------------------------------------------------

## Phase 2 --- Local Foundation

Implement:

``` text
OCR
VAD
local perception
small local LLM
embeddings
memory
```

------------------------------------------------------------------------

## Phase 3 --- Decision Fabric

Implement:

``` text
L0 rules
L1 decision cache
DecisionProvider interface
Jev provider
confidence tracking
routing decisions
verification decisions
recovery decisions
```

------------------------------------------------------------------------

## Phase 4 --- Gemini Integration

Implement:

``` text
Gemini Flash
Gemini Pro
Vision fallback
cloud governance
token/cost tracking
provider health
```

------------------------------------------------------------------------

## Phase 5 --- Advanced Computer Use

Implement:

``` text
Accessibility
DOM
OCR
screen grounding
local vision
Gemini Vision fallback
action verification
recovery
replanning
```

------------------------------------------------------------------------

## Phase 6 --- Evaluation / Optimization

Measure:

``` text
task success
latency
token usage
cloud calls
Jev accuracy
confidence calibration
vision escalation
recovery rate
cost
resource utilization
```

Then tune routing thresholds based on real workloads.

------------------------------------------------------------------------

# 69. Target End State

The final NewGen behavior should feel like:

``` text
User asks something
        │
        ▼
NewGen understands current state
        │
        ▼
Can code solve it?
        │
   ┌────┴────┐
  YES       NO
   │          │
   ▼          ▼
execute      cache?
              │
          ┌───┴───┐
         YES      NO
          │        │
          ▼        ▼
       execute    Jev
                   │
             structured decision?
                /          \
              YES           NO
               │             │
               ▼             ▼
            execute       local AI
                              │
                         sufficient?
                          /       \
                        YES        NO
                         │          │
                         ▼          ▼
                      execute    Gemini Flash
                                      │
                                 insufficient?
                                   /       \
                                 YES        NO
                                  │          │
                                  ▼          ▼
                              Gemini Pro  execute
                                  │
                                  ▼
                               execute
                                  │
                                  ▼
                               verify
                                  │
                         ┌────────┴────────┐
                         ▼                 ▼
                      success            failure
                         │                 │
                         ▼                 ▼
                      continue            Jev
                                           │
                                   recover / replan /
                                   escalate / ask user
```

**The goal is not to build a system that calls the smartest model most
often.**

The goal is to build a system that **knows when it does not need a smart
model at all**.
