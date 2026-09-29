# NewGen --- Jev + Intelligent Task Orchestration Implementation Plan

> **Scope:** This plan is an implementation plan for the next NewGen
> architecture increment.
>
> **Primary goal:** Upgrade the current one/two-action behavior into a
> stateful, multi-step, verifiable execution system by introducing
> Jev-based Decision Fabric behavior and only the supporting components
> required for it.
>
> **Important Architectural Update:** This plan explicitly targets the integration of the **real proprietary Jev model developed by TypeSafe AI** (released Sept 2026), utilizing the official `typesafe-sdk` Python client and the `jev-latest` model alias. Jev is NOT implemented as a prompt-engineered local LLM. It is a standalone "System One" API integration that returns strictly typed results natively.
>
> **Important:** This is **not** a full architecture rewrite. Existing
> security, tools, memory, voice, Gemini providers, hardware/runtime,
> and other subsystems remain intact unless a small interface change is
> required by the Jev flow.

------------------------------------------------------------------------

# 1. Source Architecture Baseline

This plan is based on the two existing NewGen architecture documents:

1.  **Current / implemented architecture**
    -   Agent Kernel
    -   Context Engine
    -   Model Router
    -   Decision Layer
    -   Deterministic path
    -   Local AI
    -   Gemini
    -   Capability / Tool Fabric
    -   Verification
    -   Local foundation
2.  **v2 target architecture**
    -   Decision Fabric
    -   L0 deterministic decisions
    -   L1 decision cache
    -   L2 Jev structured decision intelligence
    -   L3 generative escalation
    -   separate Planner
    -   structured State Engine
    -   verification/recovery/replan
    -   provider abstractions
    -   decision tracing/evaluation

The current architecture already has the basic flow:

``` text
USER
  ↓
EXPERIENCE
  ↓
AGENT KERNEL
  ↓
CONTEXT
  ↓
MODEL ROUTER
  ↓
DECISION LAYER
  ↓
DETERMINISTIC / LOCAL AI / GEMINI
  ↓
TOOL FABRIC
  ↓
OS / REAL WORLD
```

The v2 architecture changes the intelligence model rather than replacing
the rest of NewGen:

``` text
USER
  ↓
EXPERIENCE
  ↓
AGENT KERNEL
  ↓
CONTEXT
  ↓
DECISION FABRIC
  ↓
L0 RULES
  ↓
L1 CACHE
  ↓
L2 JEV
  ↓
L3 GENERATIVE
  ↓
POLICY
  ↓
TOOLS
```

The implementation in this plan keeps that direction and adds the
missing task-execution mechanism.

------------------------------------------------------------------------

# 2. Problem Being Solved

The current behavior can execute simple actions, but a single user input
containing multiple operations can be treated as one short interaction.

Example:

``` text
"Create a Python file on Desktop called hello.py
and write a script to print hello world."
```

The desired behavior is not:

``` text
User
 ↓
Model
 ↓
Action 1
 ↓
Action 2
 ↓
Stop
```

The desired behavior is:

``` text
User Goal
   ↓
Understand all requested work
   ↓
Build executable task
   ↓
Resolve missing information
   ↓
Generate content when necessary
   ↓
Execute dependent actions
   ↓
Observe actual result
   ↓
Verify result
   ↓
Recover/replan if required
   ↓
Continue remaining steps
   ↓
Complete entire task
```

The architecture therefore needs a persistent representation of:

-   the overall goal
-   task steps
-   dependencies
-   current state
-   unresolved information
-   generated outputs
-   completed actions
-   observations
-   verification results
-   failures
-   recovery attempts
-   final completion criteria

Jev alone should not own all of this. Jev is the decision intelligence
layer operating **inside** this execution loop.

------------------------------------------------------------------------

# 3. Architectural Principle

The key separation is:

``` text
PLANNER
"What needs to happen?"

TASK ORCHESTRATOR
"What is the current execution state and what should happen next?"

JEV / DECISION FABRIC
"Given the current state, which decision is appropriate?"

EXECUTOR
"Perform the selected action."

VERIFIER
"Did the action actually succeed?"

RECOVERY / REPLAN
"What should happen if it did not?"
```

This prevents a large generative model from having to continuously
reconstruct the entire task.

------------------------------------------------------------------------

# 4. Scope of Changes

## 4.1 Components that will change

### A. Decision Layer → Decision Fabric

Replace the current broad Decision Layer behavior with:

``` text
L0 Deterministic
      ↓
L1 Decision Cache
      ↓
L2 Jev
      ↓
L3 Generative Escalation
```

### B. Jev Decision Provider

Add an adapter implementing the existing provider-independent decision
abstraction.

### C. Task Graph

Represent multi-step tasks and dependencies.

### D. Task State

Maintain persistent execution state for the current task.

### E. Task Orchestrator

Drive the execution loop.

### F. Question Manager

Detect missing required information and pause execution until the user
provides it.

### G. Planner integration

Make the planner produce structured steps/dependencies instead of
expecting the model to execute everything directly.

### H. Model Router integration

Jev can determine the intelligence category or escalation need; the
existing Model Router still selects the actual model/provider.

### I. Verification integration

Connect meaningful task steps to verification and feed verification
results back into the Decision Fabric.

### J. Recovery / Replan integration

Use Jev to select recovery behavior before escalating to generative
reasoning.

------------------------------------------------------------------------

# 5. Components That Should NOT Be Redesigned Now

Do not redesign these as part of this implementation:

``` text
Security / Policy architecture
Memory architecture
Voice architecture
Scheduler
Device subsystem
Capability / Tool Fabric internals
Gemini provider implementation
Local model implementation
OS execution layer
Browser implementation
Accessibility implementation
OCR implementation
Hardware/runtime architecture
Rollback implementation
```

Only add the smallest required interface connections.

The existing security boundary remains authoritative:

``` text
Decision / Model
      ↓
Agent Kernel
      ↓
Policy
      ↓
Tool Executor
      ↓
OS
```

Jev never bypasses this.

------------------------------------------------------------------------

# 6. Target Architecture

``` text
                           USER
                             │
                             ▼
                    ┌─────────────────┐
                    │ EXPERIENCE      │
                    │ Text / Voice/UI │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  AGENT KERNEL   │
                    │                 │
                    │ Understand      │
                    │ Context         │
                    │ Orchestrate     │
                    │ Plan            │
                    │ Execute         │
                    │ Verify          │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ TASK ORCHESTRATOR│
                    └────────┬────────┘
                             │
                  ┌──────────┴──────────┐
                  │                     │
                  ▼                     ▼
             TASK GRAPH             TASK STATE
                  │                     │
                  └──────────┬──────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ DECISION FABRIC │
                    └────────┬────────┘
                             │
          ┌──────────────────┼──────────────────┐
          ▼                  ▼                  ▼
     L0 RULES            L1 CACHE            L2 JEV
                                                │
                                                ▼
                                      Decision Interpreter
                                                │
                                      ┌─────────┼─────────┐
                                      ▼         ▼         ▼
                                    Action    Ask User  Escalate
                                      │                   │
                                      ▼                   ▼
                                  Executor          Model Router
                                      │                   │
                                      │            ┌──────┴──────┐
                                      │            ▼             ▼
                                      │       Local AI       Gemini
                                      │
                                      ▼
                                  OBSERVE
                                      │
                                      ▼
                                  VERIFY
                                      │
                            ┌─────────┴─────────┐
                            ▼                   ▼
                         SUCCESS             FAILURE
                            │                   │
                            ▼                   ▼
                       NEXT STEP          JEV RECOVERY
                            │                   │
                            └─────────┬─────────┘
                                      ▼
                                    REPLAN
                                      │
                                      ▼
                                  COMPLETE
```

------------------------------------------------------------------------

# 7. The Most Important New Loop

The core runtime loop becomes:

``` text
┌───────────────────────────────────────────────┐
│                                               │
│                TASK EXECUTION LOOP            │
│                                               │
│  1. Load current Task State                   │
│                 ↓                             │
│  2. Determine unresolved requirements         │
│                 ↓                             │
│  3. Build relevant structured context        │
│                 ↓                             │
│  4. Decision Fabric                           │
│       L0 → L1 → Jev → Generative             │
│                 ↓                             │
│  5. Select next action                        │
│                 ↓                             │
│  6. Policy check                              │
│                 ↓                             │
│  7. Execute                                   │
│                 ↓                             │
│  8. Observe                                   │
│                 ↓                             │
│  9. Verify                                    │
│                 ↓                             │
│       ┌─────────┴─────────┐                   │
│       │                   │                   │
│    SUCCESS             FAILURE                │
│       │                   │                   │
│       ▼                   ▼                   │
│  Update state       Jev Recovery              │
│       │                   │                   │
│       │            ┌──────┼───────┐           │
│       │            ▼      ▼       ▼           │
│       │          retry  reobserve replan      │
│       │                              │         │
│       └──────────────┬───────────────┘         │
│                      ▼                         │
│                 Next Step                     │
│                      │                         │
│                all complete?                  │
│                 /        \                     │
│               NO          YES                  │
│               │            │                   │
│               └── loop     ▼                   │
│                        COMPLETE                │
│                                               │
└───────────────────────────────────────────────┘
```

This loop is the primary mechanism that fixes the current one/two-action
limitation.

------------------------------------------------------------------------

# 8. Task Graph

The task graph is the execution representation produced from the user
goal.

## 8.1 Task structure

``` text
Task
├── task_id
├── goal
├── status
├── constraints
├── completion_criteria
├── steps
├── current_step
├── unresolved_questions
├── outputs
├── observations
├── verification
├── recovery
└── timestamps
```

## 8.2 Step structure

Each step should contain:

``` text
TaskStep
├── step_id
├── type
├── description
├── status
├── dependencies
├── inputs
├── outputs
├── expected_result
├── execution_result
├── verification_result
├── retry_count
├── recovery_count
└── metadata
```

Possible step types:

``` text
resolve_parameter
generate_content
create_file
write_file
read_file
open_application
click
type
scroll
keypress
search
wait
observe
verify
ask_user
call_tool
run_command
replan
complete
```

The initial implementation should support only the step types already
needed by current NewGen capabilities. Do not create a large generic DSL
before it is needed.

------------------------------------------------------------------------

# 9. Task Dependencies

Steps must be able to depend on other steps.

Example:

``` text
Generate content
      │
      ▼
Create file
      │
      ▼
Write content
      │
      ▼
Verify
```

For the example:

``` text
"Create hello.py on Desktop and write a Hello World script"
```

the graph can be:

``` text
                 ┌────────────────────┐
                 │ Resolve location   │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ Generate content   │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ Create hello.py    │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ Write content      │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ Verify file        │
                 └─────────┬──────────┘
                           │
                           ▼
                       COMPLETE
```

If two steps are independent, the graph may allow them to execute
independently, but the first implementation should prefer predictable
sequential execution unless parallelism is already supported.

------------------------------------------------------------------------

# 10. Task State

Task State is the source of truth for the current task.

Example:

``` text
TASK
goal:
  Create hello.py on Desktop containing a Hello World Python program

KNOWN
  filename = hello.py
  location = Desktop
  language = Python
  desired_output = Hello World program

UNKNOWN
  none

GENERATED
  content = print("Hello World")

COMPLETED
  content_generated
  file_created
  content_written

CURRENT
  verification

OBSERVATION
  file_exists = true
  content_matches = true

STATUS
  complete
```

The state must survive individual model calls.

This is critical: **the model should not be the task memory.**

------------------------------------------------------------------------

# 11. Unknown / Missing Information Handling

A task should not execute blindly when required information is missing.

Use explicit states:

``` text
KNOWN
UNKNOWN
INFERABLE
GENERATED
USER_REQUIRED
CONFIRMED
```

Example:

``` text
User:
"Create hello.py and write a Hello World program."
```

State:

``` text
filename       = KNOWN
content        = GENERATABLE
save_location  = UNKNOWN
```

The Decision Fabric determines:

``` text
required_information_missing = true
next_action = ask_user
```

Question Manager produces:

``` text
"Where should I save hello.py?"
```

After:

``` text
User:
"Desktop"
```

state becomes:

``` text
save_location = Desktop
```

and execution resumes from the blocked step.

The entire task should **not** be replanned from zero.

------------------------------------------------------------------------

# 12. Question Manager

The Question Manager is intentionally small.

## Responsibilities

``` text
Detect required missing input
       ↓
Create one concise question
       ↓
Pause task
       ↓
Receive answer
       ↓
Update Task State
       ↓
Unblock dependent steps
       ↓
Resume execution
```

## Rules

Do not ask if the information is already available.

Do not ask for information that can be reliably inferred.

Do not ask for optional information unless it materially affects
execution.

Do not ask multiple questions when one missing answer unlocks the task.

Example:

``` text
KNOWN:
  Desktop
  hello.py
  Python

MISSING:
  content

ACTION:
  generate content locally
```

No question is required.

------------------------------------------------------------------------

# 13. Planner Changes

The Planner remains separate from Jev.

## Planner answers:

``` text
What needs to happen?
```

It should produce:

``` text
Goal
  ↓
Steps
  ↓
Dependencies
  ↓
Completion criteria
```

## Jev answers:

``` text
What should happen now?
```

Therefore:

``` text
USER GOAL
   │
   ▼
PLANNER
   │
   ▼
TASK GRAPH
   │
   ▼
TASK ORCHESTRATOR
   │
   ▼
JEV
   │
   ├── next step?
   ├── ask user?
   ├── reobserve?
   ├── verify?
   ├── recover?
   └── escalate?
```

The planner should not regenerate the entire task after every successful
action.

------------------------------------------------------------------------

# 14. Decision Fabric

The Decision Fabric becomes the central decision mechanism.

``` text
Decision Request
      │
      ▼
┌─────────────────────┐
│ L0 Deterministic    │
└──────────┬──────────┘
           │ no answer
           ▼
┌─────────────────────┐
│ L1 Decision Cache   │
└──────────┬──────────┘
           │ no answer
           ▼
┌─────────────────────┐
│ L2 Jev              │
└──────────┬──────────┘
           │ insufficient
           ▼
┌─────────────────────┐
│ L3 Generative       │
│ Local LLM / Gemini  │
└─────────────────────┘
```

This preserves the v2 principle:

> Use the cheapest, fastest, most reliable intelligence capable of
> solving the current decision.

------------------------------------------------------------------------

# 15. L0 Deterministic Decisions

Before Jev is called, check whether code already knows the answer.

Examples:

``` text
Known command
Known tool
Known file operation
Known application
Known shortcut
Known UI element
Known API
Known workflow
Known recovery
Known state transition
```

Example:

``` text
Task step:
create file

Decision:
filesystem.create_file()

No Jev required.
```

This is important for latency.

------------------------------------------------------------------------

# 16. L1 Decision Cache

The decision cache prevents repeated decisions for stable states.

Potential cache keys:

``` text
task_pattern
application
screen_signature
state_signature
step_type
candidate_set
tool_state
```

Cache value:

``` text
decision
confidence
provider
model_version
policy_version
created_at
expires_at
```

Cache should be conservative. If the state changes materially,
invalidate the decision.

------------------------------------------------------------------------

# 17. L2 Jev

Jev is the structured decision layer, implemented natively using the `typesafe-sdk` calling the `jev-latest` model.

## Implementation details:
*   The `JevDecisionProvider` must instantiate a `typesafe.Client(api_key=os.getenv("TYPESAFE_API_KEY"))`.
*   We will use the native `client.choice()` or structured API logic. 
*   We will NOT use prompt engineering or local LLM text generation to simulate Jev.

## Jev should decide:

``` text
Routing
Action selection
Perception escalation
Recovery
Verification classification
Task completion
Need for user input
Need for escalation
```

## Jev should NOT become:

``` text
Planner
Code generator
Long-form reasoning model
General chat model
Tool executor
Security authority
```

------------------------------------------------------------------------

# 18. Jev Decision Request

Keep the request small and structured.

Conceptual structure:

``` text
DecisionRequest
├── decision_id
├── task_id
├── state
├── question
├── candidates
├── constraints
└── required_confidence
```

Example:

``` json
{
  "task_id": "task-123",
  "question": {
    "type": "next_action",
    "choices": [
      "generate_content",
      "create_file",
      "write_file",
      "ask_user",
      "verify"
    ]
  },
  "state": {
    "current_step": "content_generation",
    "location": "Desktop",
    "filename": "hello.py",
    "content": null
  }
}
```

Jev returns a structured result.

------------------------------------------------------------------------

# 19. Decision Interpreter

Jev should not directly execute tools.

Use:

``` text
Jev
 ↓
DecisionResult
 ↓
DecisionInterpreter
 ↓
Structured Action
 ↓
Policy
 ↓
Executor
```

Example:

``` text
Jev result:
  choice = create_file
  confidence = 0.97

Interpreter:
  action = {
    type: create_file,
    path: Desktop/hello.py
  }
```

This keeps Jev provider-independent and prevents Jev-specific logic from
leaking into tools.

------------------------------------------------------------------------

# 20. Batch Jev Decisions

If several decisions use the same state, batch them.

Example:

``` text
STATE
  current step = write_file
  file exists = true
  content generated = true

QUESTIONS
  next_action       → Choice
  task_complete     → Noul
  needs_vision      → Noul
  recovery_required → Noul
```

One Jev evaluation can return:

``` text
next_action = write_file
task_complete = false
needs_vision = false
recovery_required = false
```

This avoids unnecessary decision calls.

Do not batch unrelated states or questions merely to reduce call count.

------------------------------------------------------------------------

# 21. Jev Routing

Jev should help classify the required intelligence category.

Example:

``` text
Decision:
"Can this step be handled deterministically?"

YES
  ↓
Deterministic

NO
  ↓
"Is a specialist local capability sufficient?"

YES
  ↓
Local Specialist

NO
  ↓
"Is small local LLM sufficient?"

YES
  ↓
Local LLM

NO
  ↓
Gemini Flash

If still insufficient:
Gemini Pro
```

The important separation is:

``` text
JEV
decides category / escalation need

MODEL ROUTER
selects actual provider/model
```

Do not move all model-selection logic into Jev.

------------------------------------------------------------------------

# 22. Model Router Integration

Current:

``` text
Task
 ↓
Model Router
 ↓
Deterministic / Local / Gemini
```

Target:

``` text
Task State
 ↓
Decision Fabric
 ↓
Jev
 ↓
Routing Decision
 ↓
Model Router
 ↓
Actual Provider / Model
```

Example:

``` text
Jev:
route = local_llm

Model Router:
available local model = X
VRAM available = Y
latency estimate = Z
health = healthy

Router:
select X
```

This preserves the existing Model Router rather than replacing it.

------------------------------------------------------------------------

# 23. Generation as a Task Step

Generation is not a separate task.

It is a node in the task graph.

Example:

``` text
TASK
  │
  ├── Resolve location
  │
  ├── Generate content
  │       ↓
  │   Local LLM / Gemini
  │
  ├── Create file
  │
  ├── Write content
  │
  └── Verify
```

This allows one user input to combine:

``` text
deterministic actions
+
generated content
+
user questions
+
local AI
+
Jev
+
cloud reasoning
+
verification
```

without splitting the request into unrelated conversations.

------------------------------------------------------------------------

# 24. Execute → Observe → Verify

Every meaningful action follows:

``` text
ACTION
  ↓
EXECUTE
  ↓
OBSERVE
  ↓
VERIFY
```

Example:

``` text
create_file
  ↓
filesystem result
  ↓
file exists?
  ↓
success/failure
```

For UI:

``` text
click
  ↓
observe UI
  ↓
candidate/state changed?
  ↓
success/failure/uncertain
```

Verification should use the cheapest reliable mechanism.

------------------------------------------------------------------------

# 25. Verification Hierarchy

Do not call a large model just to verify a deterministic result.

Use:

``` text
Deterministic verification
        ↓
Structured state verification
        ↓
Accessibility / DOM
        ↓
OCR
        ↓
Local vision
        ↓
Jev classification
        ↓
Local reasoning
        ↓
Gemini Vision / reasoning
```

Example:

``` text
"Create hello.py"

filesystem.exists()
```

is preferable to:

``` text
Gemini:
"Did the file get created?"
```

------------------------------------------------------------------------

# 26. Verification Result

Represent verification explicitly:

``` text
VerificationResult
├── status
│   ├── success
│   ├── failure
│   └── uncertain
├── evidence
├── confidence
├── verifier
└── timestamp
```

Example:

``` text
status = success
evidence = file_exists + content_match
confidence = 1.0
verifier = filesystem
```

If uncertain:

``` text
status = uncertain
```

then Decision Fabric decides:

``` text
reobserve
vision
reasoning
ask_user
```

------------------------------------------------------------------------

# 27. Recovery

Failure should not immediately mean "ask Gemini to solve everything."

Use:

``` text
Failure
  ↓
Deterministic recovery
  ↓
Jev recovery decision
  ↓
retry / reobserve / alternate tool / vision / local reasoning / cloud / replan / ask user
```

Recovery choices:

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

Example:

``` text
write_file failed
      ↓
Jev
      ↓
retry_modified
      ↓
different write method
      ↓
verify
```

If repeated failure:

``` text
failure
 ↓
Jev
 ↓
cloud_reasoning
 ↓
Gemini
 ↓
replan
```

------------------------------------------------------------------------

# 28. Confidence Behavior

Confidence is a decision signal.

Conceptual behavior:

``` text
HIGH
  ↓
execute if allowed

MEDIUM
  ↓
reobserve / verify

LOW
  ↓
stronger intelligence

VERY LOW / CONFLICTING
  ↓
ask user / stop
```

Do not hard-code final thresholds before evaluation.

Make them configurable:

``` text
action_confidence_threshold
routing_confidence_threshold
verification_threshold
recovery_threshold
replan_threshold
human_review_threshold
```

Then evaluate calibration.

------------------------------------------------------------------------

# 29. Perception Escalation

Use the existing perception hierarchy.

``` text
Accessibility Tree
       ↓ insufficient
DOM
       ↓ insufficient
OCR
       ↓ insufficient
Screenshot / local vision
       ↓ insufficient
Gemini Vision
```

Jev can decide:

``` text
accessibility_sufficient
dom_sufficient
ocr_sufficient
local_vision_required
gemini_vision_required
```

But perception implementations themselves should remain unchanged for
this phase.

------------------------------------------------------------------------

# 30. Example: Complete Hello World Task

User:

``` text
Create a python file in Desktop hello.py
and write script to print hello world.
```

## Step 1 --- Understand

``` text
intent = file_creation
language = Python
filename = hello.py
location = Desktop
desired_content = Hello World program
```

## Step 2 --- Plan

``` text
S1 Generate content
S2 Create file
S3 Write content
S4 Verify
```

Dependencies:

``` text
S1 ───────┐
          ▼
S2 ─────► S3 ─────► S4
```

## Step 3 --- Generate

Decision Fabric:

``` text
L0?
No.

L1 cache?
No.

Jev:
generation required.

Routing:
local_llm
```

Local model produces:

``` python
print("Hello World")
```

## Step 4 --- Create

``` text
Jev / rules:
deterministic file operation

Executor:
create Desktop/hello.py
```

## Step 5 --- Verify create

``` text
exists(Desktop/hello.py)
→ true
```

## Step 6 --- Write

``` text
write_file(
  Desktop/hello.py,
  'print("Hello World")'
)
```

## Step 7 --- Verify write

``` text
read_file(...)
==
expected content

→ true
```

## Step 8 --- Complete

``` text
Task State:
all required steps complete

Task:
COMPLETE
```

Final response:

``` text
Done — created Desktop/hello.py with the Hello World script.
```

------------------------------------------------------------------------

# 31. Example With Missing Information

User:

``` text
Create hello.py and write a Hello World Python program.
```

Planner:

``` text
S1 Resolve save location
S2 Generate content
S3 Create file
S4 Write content
S5 Verify
```

Current state:

``` text
filename = known
content = generatable
location = unknown
```

Decision Fabric:

``` text
required parameter missing
```

Question Manager:

``` text
Where should I save hello.py?
```

User:

``` text
Desktop
```

State update:

``` text
location = Desktop
```

Resume:

``` text
S2 Generate
 ↓
S3 Create
 ↓
S4 Write
 ↓
S5 Verify
 ↓
Complete
```

The task does not restart.

------------------------------------------------------------------------

# 32. Example With Failure

User:

``` text
Create hello.py on Desktop and write Hello World.
```

Suppose:

``` text
create_file → success
write_file → failure
```

Then:

``` text
WRITE FAILURE
     ↓
OBSERVE ERROR
     ↓
DECISION FABRIC
     ↓
JEV RECOVERY
     │
     ├── retry_same
     ├── retry_modified
     ├── alternate_tool
     ├── reobserve
     ├── replan
     └── escalate
```

If `retry_modified` succeeds:

``` text
verify
 ↓
complete
```

If repeated failures:

``` text
Jev
 ↓
cloud_reasoning
 ↓
Gemini
 ↓
replan
```

------------------------------------------------------------------------

# 33. Example With UI Task

User:

``` text
Open Chrome, go to my project documentation,
and find the setup instructions.
```

Planner:

``` text
S1 Open Chrome
S2 Navigate to documentation
S3 Find setup instructions
S4 Verify
```

Execution:

``` text
S1
 ↓
deterministic launcher
 ↓
verify Chrome open

S2
 ↓
browser API / DOM if possible
 ↓
verify page

S3
 ↓
structured DOM?
   YES → deterministic/search
   NO
   ↓
Jev
   ↓
OCR / local vision / Gemini Vision
 ↓
verify target content
```

The same orchestration loop handles both filesystem and computer-use
tasks.

------------------------------------------------------------------------

# 34. Event Flow

Use the existing Event Bus rather than inventing a second event system.

Relevant events:

``` text
task.created
task.planned
task.waiting_for_input
task.resumed
decision.requested
decision.completed
action.selected
action.started
action.completed
action.failed
observation.created
verification.completed
recovery.started
replan.started
task.completed
task.failed
```

The event names should match existing conventions where already
implemented.

------------------------------------------------------------------------

# 35. Decision Trace

Every meaningful Jev decision should be traceable.

Conceptual structure:

``` text
DecisionTrace
├── decision_id
├── task_id
├── step_id
├── state_hash
├── decision_type
├── provider
├── result
├── confidence
├── policy_result
├── execution_result
├── latency
└── timestamp
```

Example:

``` json
{
  "decision_type": "next_action",
  "provider": "jev",
  "result": "write_file",
  "confidence": 0.96,
  "execution_result": "success"
}
```

This is important for debugging why NewGen chose an action.

------------------------------------------------------------------------

# 36. Provider Abstraction

Do not put Jev-specific calls inside Agent Kernel.

Keep:

``` text
DecisionProvider
```

as the abstraction.

Conceptually:

``` text
Agent Kernel
      ↓
DecisionProvider
      │
      ├── RuleDecisionProvider
      ├── CacheDecisionProvider
      ├── JevDecisionProvider
      └── GenerativeDecisionProvider
```

Jev adapter responsibilities:

``` text
NewGen DecisionRequest
        ↓
Jev request format
        ↓
Jev API
        ↓
Normalize Choice / Noul / Score
        ↓
NewGen DecisionResult
```

It should not know:

``` text
browser internals
filesystem internals
Gemini internals
security internals
planner internals
```

------------------------------------------------------------------------

# 37. Minimal Interfaces

The first implementation should keep interfaces small.

## DecisionProvider

``` text
evaluate(request) → DecisionResult
```

## TaskOrchestrator

``` text
start(task)
resume(task)
pause(task)
cancel(task)
tick(task)
```

## QuestionManager

``` text
findMissingInformation(taskState)
createQuestion(missingRequirement)
applyAnswer(taskState, answer)
```

## Verifier

``` text
verify(step, observation) → VerificationResult
```

## RecoveryManager

``` text
recover(taskState, failure) → RecoveryDecision
```

Do not add a large framework of abstractions before there is a concrete
need.

------------------------------------------------------------------------

# 38. Execution State Machine

A task should have explicit states:

``` text
CREATED
   ↓
UNDERSTANDING
   ↓
PLANNING
   ↓
READY
   ↓
EXECUTING
   ↓
OBSERVING
   ↓
VERIFYING
   │
   ├── SUCCESS → NEXT_STEP
   │
   ├── UNCERTAIN → REOBSERVE
   │
   └── FAILURE → RECOVERY
                       │
                       ├── RETRY
                       ├── REPLAN
                       ├── ESCALATE
                       ├── ASK_USER
                       └── ABORT

WAITING_FOR_USER
   ↓
READY

NEXT_STEP
   ↓
EXECUTING

ALL_STEPS_COMPLETE
   ↓
COMPLETED
```

This state machine is what prevents the agent from simply stopping after
one or two actions.

------------------------------------------------------------------------

# 39. What Jev Should Be Called For

Call Jev at meaningful decision points.

``` text
New task
Ambiguous step
Multiple valid actions
Missing information
Unexpected UI
Verification uncertainty
Action failure
Recovery choice
Routing decision
Perception escalation
Task completion uncertainty
Need for escalation
```

Do NOT call Jev for:

``` text
Every mouse movement
Every keyboard event
Every deterministic file operation
Every known command
Every successful predictable step
Every screen frame
```

This follows the existing v2 event-driven intelligence principle.

------------------------------------------------------------------------

# 40. What Should Remain Deterministic

Examples:

``` text
Create known file
Delete known temporary file
Press known shortcut
Open known application
Read known file
Check file exists
Check process exists
Check URL
Check known DOM element
Compare generated content
Execute known tool schema
Update task state
Move task to next dependency
```

Jev is not a replacement for normal software.

------------------------------------------------------------------------

# 41. Routing Decision Hierarchy

The complete runtime decision ladder becomes:

``` text
                    CURRENT STEP
                         │
                         ▼
                ┌─────────────────┐
                │ L0 deterministic│
                └────────┬────────┘
                         │
                    no answer
                         ▼
                ┌─────────────────┐
                │ L1 decision     │
                │ cache            │
                └────────┬────────┘
                         │
                    no answer
                         ▼
                ┌─────────────────┐
                │ L2 Jev           │
                └────────┬────────┘
                         │
               structured decision?
                     /       \
                   YES        NO
                   │           │
                   ▼           ▼
                execute      L3
                              │
                    ┌─────────┴─────────┐
                    ▼                   ▼
                Local LLM          Gemini Flash
                                        │
                                  insufficient?
                                   /       \
                                 NO         YES
                                 │           │
                                 ▼           ▼
                              execute    Gemini Pro
```

------------------------------------------------------------------------

# 42. Important Separation: Routing vs Execution

Do not make this:

``` text
Jev
 ↓
Gemini
 ↓
Tool
```

Make it:

``` text
Jev
 ↓
Decision
 ↓
Decision Interpreter
 ↓
Model Router / Tool Selection
 ↓
Policy
 ↓
Executor
```

This preserves the architecture's provider independence.

------------------------------------------------------------------------

# 43. Implementation Phases

## Phase 0 --- Architecture Mapping

Before coding:

1.  Identify current Agent Kernel entry point.
2.  Identify current Context Engine.
3.  Identify current Decision Layer.
4.  Identify current Model Router.
5.  Identify Planner.
6.  Identify task/session state.
7.  Identify execution entry point.
8.  Identify current verification implementation.
9.  Identify Event Bus hooks.
10. Identify provider interfaces.

Deliverable:

``` text
CURRENT CODE
   ↓
component map
   ↓
exact insertion points
```

No behavior change in this phase.

------------------------------------------------------------------------

## Phase 1 --- Task State

Implement:

``` text
Task
TaskStep
TaskState
TaskStatus
StepStatus
```

Add persistence using the existing State Engine.

Do not introduce a second state store.

Deliverable:

``` text
A task can remember:
goal
steps
current step
dependencies
outputs
observations
verification
status
```

------------------------------------------------------------------------

## Phase 2 --- Task Graph

Implement:

``` text
TaskGraph
DependencyResolver
```

Minimum functionality:

``` text
add step
add dependency
get ready steps
mark completed
mark failed
check all complete
```

Deliverable:

``` text
S1 → S2 → S3 → S4
```

can be represented and executed.

------------------------------------------------------------------------

## Phase 3 --- Task Orchestrator

Implement:

``` text
TaskOrchestrator
```

Core loop:

``` text
load state
 ↓
get ready step
 ↓
build decision context
 ↓
Decision Fabric
 ↓
execute
 ↓
observe
 ↓
verify
 ↓
update state
 ↓
next step / recovery / question / complete
```

This phase is the main fix for the one/two-action limitation.

------------------------------------------------------------------------

## Phase 4 --- Decision Fabric

Reshape the existing Decision Layer into:

``` text
DecisionFabric
├── RuleDecision
├── DecisionCache
├── JevDecisionProvider
├── GenerativeDecisionProvider
└── DecisionInterpreter
```

Initial flow:

``` text
DecisionFabric
  ↓
L0
  ↓
L1
  ↓
L2 Jev
  ↓
L3
```

Do not remove Model Router.

------------------------------------------------------------------------

## Phase 5 --- Jev Integration

Implement:

``` text
JevDecisionProvider
```

First Jev domains:

``` text
1. next_action
2. routing
3. needs_user_input
4. perception escalation
5. recovery
6. task_complete
```

Then add:

``` text
verification classification
risk classification
```

where useful.

------------------------------------------------------------------------

# 44. Phase 6 --- Question Manager

Implement:

``` text
QuestionManager
```

Behavior:

``` text
required value missing
        ↓
ask_user
        ↓
WAITING_FOR_USER
        ↓
answer received
        ↓
update state
        ↓
resume
```

First test cases:

``` text
missing save location
missing filename
missing target
ambiguous application
ambiguous UI target
```

------------------------------------------------------------------------

# 45. Phase 7 --- Planner Integration

Change planner output from:

``` text
free-form plan
```

to:

``` text
structured TaskGraph
```

where possible.

Planner still uses:

``` text
Local LLM
Gemini Flash
Gemini Pro
```

depending on routing.

Jev does not replace Planner.

------------------------------------------------------------------------

# 46. Phase 8 --- Verification Loop

Connect the existing verification capability.

For every meaningful step:

``` text
execute
 ↓
observe
 ↓
verify
```

Add:

``` text
VerificationResult
```

and route uncertainty/failure back to Decision Fabric.

------------------------------------------------------------------------

# 47. Phase 9 --- Add Jev Adapter

Build the `JevDecisionProvider` using the official SDK.

*   Install `typesafe-sdk` in `pyproject.toml`.
*   Instantiate `typesafe.Client` using `TYPESAFE_API_KEY`.
*   Implement `evaluate(DecisionRequest)` to map our state into Jev's required native schema.
*   Extract the type-safe output and return it as a `DecisionResult`.

``` text
Deterministic recovery
        ↓
Jev recovery
        ↓
Local reasoning
        ↓
Gemini Flash
        ↓
Gemini Pro
        ↓
Ask user / abort
```

Only escalate when cheaper options are insufficient.

------------------------------------------------------------------------

# 48. Phase 10 --- Decision Cache

After Jev behavior is stable, add L1 cache.

Do not build an aggressive cache first.

Start with safe repeated decisions:

``` text
stable routing
stable UI candidate decisions
stable perception decisions
stable recovery
```

Then evaluate cache hit rate and correctness.

------------------------------------------------------------------------

# 49. Phase 11 --- Batch Decisions

Once individual Jev calls work:

``` text
DecisionRequest
  ↓
Question Set
  ├── next_action
  ├── needs_user_input
  ├── needs_vision
  ├── task_complete
  └── recovery
  ↓
one Jev evaluation
```

This reduces decision latency and repeated state serialization.

------------------------------------------------------------------------

# 50. Phase 12 --- Evaluation

Build a small evaluation set before optimizing thresholds.

Measure:

``` text
Task completion rate
Step completion rate
Jev decision accuracy
Routing accuracy
Question correctness
Unnecessary questions
Missed questions
Verification accuracy
Recovery success
Unnecessary escalation
Missed escalation
Gemini call reduction
Average latency
P95 latency
Decision latency
Token usage
Task failure rate
```

Especially compare:

``` text
CURRENT
vs
RULES + JEV
vs
RULES + JEV + CACHE
vs
RULES + CACHE + JEV + GENERATIVE
```

------------------------------------------------------------------------

# 51. Testing Strategy

## Unit tests

Test:

``` text
TaskGraph
DependencyResolver
TaskState
QuestionManager
DecisionInterpreter
DecisionCache
Jev adapter
Verification result handling
Recovery selection
```

## Integration tests

``` text
User
 ↓
Planner
 ↓
TaskGraph
 ↓
DecisionFabric
 ↓
Executor
 ↓
Verifier
 ↓
Complete
```

## Scenario tests

### Scenario A

``` text
Create hello.py on Desktop
```

Expected:

``` text
create → verify → complete
```

### Scenario B

``` text
Create hello.py and generate Hello World code
```

Expected:

``` text
generate → create → write → verify → complete
```

### Scenario C

``` text
Create hello.py
```

Expected:

``` text
ask location
→ wait
→ resume
→ execute
```

### Scenario D

``` text
Open browser and find documentation
```

Expected:

``` text
open → verify → navigate → observe → search → verify
```

### Scenario E

``` text
Action fails
```

Expected:

``` text
failure → Jev recovery → retry/reobserve/replan/escalate
```

------------------------------------------------------------------------

# 52. Failure Cases to Test

The system should not silently stop when:

``` text
Tool fails
File already exists
File creation succeeds but writing fails
Generated content is invalid
UI changed
Expected element disappeared
Browser navigation fails
Verification is uncertain
Jev confidence is low
Jev returns conflicting decisions
Model unavailable
Internet unavailable
User answer is ambiguous
Task dependency is blocked
Repeated recovery fails
```

Each case must produce an explicit task state.

------------------------------------------------------------------------

# 53. Example State Transitions

Successful task:

``` text
CREATED
  ↓
PLANNING
  ↓
READY
  ↓
EXECUTING
  ↓
VERIFYING
  ↓
NEXT_STEP
  ↓
EXECUTING
  ↓
VERIFYING
  ↓
COMPLETED
```

Missing information:

``` text
READY
  ↓
DECISION
  ↓
WAITING_FOR_USER
  ↓
READY
  ↓
EXECUTING
```

Failure:

``` text
EXECUTING
  ↓
FAILED
  ↓
RECOVERY
  ↓
RETRY
  ↓
VERIFY
  ↓
SUCCESS
```

Replanning:

``` text
FAILED
  ↓
JEV
  ↓
REPLAN
  ↓
NEW TASK GRAPH
  ↓
EXECUTING
```

------------------------------------------------------------------------

# 54. Minimal Code-Level Target

The conceptual module layout should become approximately:

``` text
agent/
├── kernel/
│   ├── agent_kernel
│   ├── task_manager
│   └── session_manager
│
├── task/
│   ├── task
│   ├── task_step
│   ├── task_state
│   ├── task_graph
│   ├── dependency_resolver
│   └── task_orchestrator
│
├── decision/
│   ├── decision_fabric
│   ├── decision_request
│   ├── decision_result
│   ├── decision_interpreter
│   ├── decision_cache
│   ├── rule_decision_provider
│   ├── jev_decision_provider
│   └── generative_decision_provider
│
├── question/
│   └── question_manager
│
├── planning/
│   └── planner
│
├── verification/
│   └── verification_engine
│
├── recovery/
│   └── recovery_manager
│
├── routing/
│   └── model_router
│
└── providers/
    ├── llm
    ├── vision
    ├── decision
    ├── stt
    └── tts
```

This is a conceptual target. Existing project folder names should be
preserved where possible.

------------------------------------------------------------------------

# 55. Recommended First Implementation Order

Do not implement everything simultaneously.

Use this exact order:

``` text
1. Map existing code
       ↓
2. Add TaskState
       ↓
3. Add TaskGraph
       ↓
4. Add TaskOrchestrator
       ↓
5. Connect existing executor
       ↓
6. Connect existing verification
       ↓
7. Convert Decision Layer → Decision Fabric
       ↓
8. Add DecisionProvider abstraction
       ↓
9. Add Jev adapter
       ↓
10. Implement Jev next_action
       ↓
11. Implement Jev routing
       ↓
12. Implement QuestionManager
       ↓
13. Implement Jev recovery
       ↓
14. Connect Planner → TaskGraph
       ↓
15. Add task completion decision
       ↓
16. Add decision cache
       ↓
17. Add batch Jev decisions
       ↓
18. Evaluate
       ↓
19. Tune thresholds
```

This order minimizes architectural breakage.

------------------------------------------------------------------------

# 56. What NOT To Do

## Do not do this

``` text
Every task → Jev
```

## Do not do this

``` text
Every action → Jev
```

## Do not do this

``` text
Jev → directly execute tool
```

## Do not do this

``` text
Jev → override Policy
```

## Do not do this

``` text
Gemini → entire task every time
```

## Do not do this

``` text
Planner → regenerate plan after every action
```

## Do not do this

``` text
Verification → always Gemini
```

## Do not do this

``` text
Task state → conversation history only
```

The state must be structured.

------------------------------------------------------------------------

# 57. Target End-to-End Architecture

``` text
                              USER
                                │
                                ▼
                       EXPERIENCE LAYER
                                │
                                ▼
                        ┌──────────────┐
                        │ AGENT KERNEL │
                        └──────┬───────┘
                               │
                  ┌────────────┴────────────┐
                  ▼                         ▼
             CONTEXT ENGINE              PLANNER
                  │                         │
                  │                         ▼
                  │                    TASK GRAPH
                  │                         │
                  └────────────┬────────────┘
                               ▼
                      TASK ORCHESTRATOR
                               │
                               ▼
                         CURRENT STATE
                               │
                               ▼
                       DECISION FABRIC
                               │
             ┌─────────────────┼──────────────────┐
             ▼                 ▼                  ▼
            L0                L1                 JEV
         Rules             Cache                 │
                                                  ▼
                                      Decision Interpreter
                                                  │
                         ┌────────────────────────┼──────────────────┐
                         ▼                        ▼                  ▼
                      ACTION                 ASK USER           ESCALATE
                         │                        │                  │
                         ▼                        │                  ▼
                      POLICY                     │             MODEL ROUTER
                         │                        │                  │
                         ▼                        │          ┌───────┴────────┐
                      EXECUTE                    │          ▼                ▼
                         │                       │       LOCAL            GEMINI
                         ▼                       │
                      OBSERVE                    │
                         │                       │
                         ▼                       │
                      VERIFY                    │
                         │                       │
                 ┌───────┴────────┐              │
                 ▼                ▼              │
              SUCCESS          FAILURE           │
                 │                │              │
                 ▼                ▼              │
             UPDATE STATE     JEV RECOVERY       │
                 │                │              │
                 │        ┌───────┼────────┐     │
                 │        ▼       ▼        ▼     │
                 │      retry  reobserve replan  │
                 │                         │     │
                 └────────────┬────────────┘     │
                              ▼                  │
                         NEXT STEP ◄─────────────┘
                              │
                       all steps complete?
                         /            \
                       NO              YES
                       │                │
                       └── LOOP         ▼
                                    COMPLETE
```

------------------------------------------------------------------------

# 58. Final Target Behavior

After this implementation, NewGen should be able to interpret a single
input as a complete goal rather than as one command.

For:

``` text
"Create a Python file on Desktop called hello.py
and write a script to print hello world."
```

the system should naturally perform:

``` text
Understand
   ↓
Plan
   ↓
Create task graph
   ↓
Generate content
   ↓
Create file
   ↓
Write content
   ↓
Verify
   ↓
Complete
```

For:

``` text
"Create hello.py and write a Hello World program."
```

it should:

``` text
Understand
   ↓
Detect missing location
   ↓
Ask user
   ↓
Wait
   ↓
Receive answer
   ↓
Resume same task
   ↓
Generate
   ↓
Create
   ↓
Write
   ↓
Verify
   ↓
Complete
```

For failure:

``` text
Execute
   ↓
Failure
   ↓
Observe
   ↓
Jev recovery
   ↓
Retry / reobserve / alternate / replan / escalate
   ↓
Verify
   ↓
Continue
```

That is the desired intelligence model.

------------------------------------------------------------------------

# 59. Definition of Done

This implementation should be considered complete when:

-   [ ] A single user request can produce multiple dependent task steps.
-   [ ] Task state persists across individual actions/model calls.
-   [ ] Dependencies determine which steps are ready.
-   [ ] Missing required information pauses the task instead of causing
    incorrect execution.
-   [ ] User answers resume the same task.
-   [ ] Generated content can be one step inside a larger task.
-   [ ] Deterministic operations do not unnecessarily invoke Jev.
-   [ ] Jev can select the next action at meaningful decision points.
-   [ ] Jev can classify routing/escalation.
-   [ ] Existing Model Router still selects actual providers/models.
-   [ ] Actions pass through the existing execution/policy path.
-   [ ] Meaningful actions are verified.
-   [ ] Verification results update Task State.
-   [ ] Failures invoke recovery rather than silently stopping.
-   [ ] Recovery can retry, reobserve, alternate, replan, or escalate.
-   [ ] Task completion is explicitly detected.
-   [ ] Jev decisions are traceable.
-   [ ] Decision calls are not made for every low-level event.
-   [ ] Gemini is not called for deterministic work.
-   [ ] The existing architecture remains intact outside the
    Jev/task-orchestration boundary.
-   [ ] Multi-step scenario tests pass reliably.

------------------------------------------------------------------------

# 60. Final Architecture Principle

The most important implementation rule is:

``` text
                USER GOAL
                    │
                    ▼
                 PLANNER
                    │
                    ▼
               TASK GRAPH
                    │
                    ▼
            TASK ORCHESTRATOR
                    │
                    ▼
             DECISION FABRIC
          L0 → L1 → L2 → L3
                    │
                    ▼
                   JEV
                    │
            "What now?"
                    │
                    ▼
                 ACTION
                    │
                    ▼
                EXECUTE
                    │
                    ▼
                 OBSERVE
                    │
                    ▼
                 VERIFY
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
       SUCCESS              FAILURE
          │                   │
          ▼                   ▼
     NEXT STEP            JEV RECOVERY
          │                   │
          └─────────┬─────────┘
                    ▼
                 COMPLETE
```

**Jev is the decision intelligence.**

**Task Graph is the structured task memory.**

**Task Orchestrator is the execution loop.**

**Planner determines what needs to happen.**

**Executor performs it.**

**Verifier proves whether it happened.**

**Recovery/Replan handles what happens when it did not.**

Together, these are the minimum additions needed to move NewGen from a
model that can perform one or two actions into a system that can execute
an entire compound task while keeping the existing architecture largely
intact.
