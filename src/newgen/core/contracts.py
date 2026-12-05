"""Data contracts — source of truth for all inter-component communication.

Every data structure that crosses a component boundary is defined here.
Components import from this module rather than defining their own ad-hoc schemas.

Contracts (from TRD §4):
    - Intent:          Local classifier → Router
    - ToolDescriptor:  Tool registry entry
    - PlanStep / Plan: Gemini → Executor
    - Observation:     Executor → Verifier
    - VisionQuery:     Perception → Cloud provider (last resort)
    - TaskState:       Kernel internal task lifecycle
    - AuditRecord:     Security → Audit log
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class IntentCategory(str, Enum):
    """High-level intent categories produced by the local classifier."""

    COMPUTER_ACTION = "computer_action"       # Launch app, click, type, scroll
    SCREEN_QUERY = "screen_query"             # "What's on my screen?"
    INFORMATION_QUERY = "information_query"    # General knowledge question
    FILE_OPERATION = "file_operation"          # File CRUD (Phase 2)
    BROWSER_OPERATION = "browser_operation"    # Browser tasks (Phase 2)
    TERMINAL_OPERATION = "terminal_operation"  # Shell commands (Phase 2)
    SYSTEM_COMMAND = "system_command"          # Quit, help, status
    UNKNOWN = "unknown"


class TaskStatus(str, Enum):
    """Task lifecycle states — first-class from Phase 0.

    The full set is defined now even though not all transitions are used in Phase 0,
    because retrofitting interrupt handling later is expensive (TRD §3.2).
    """

    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    RESUMED = "resumed"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    REPLANNING = "replanning"


class RiskTier(str, Enum):
    """Risk classification for tool actions (TRD §3.5).

    LOW:      Auto-execute (read file, screenshot, web search)
    MEDIUM:   Auto-execute + logged + undo available (write file, send message)
    HIGH:     Explicit user confirmation required (delete files, change settings)
    CRITICAL: Hard block — no agentic path (expose credentials, irreversible)
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RouteDecision(str, Enum):
    """Where the router sends a task."""

    DETERMINISTIC = "deterministic"  # No model call needed
    LOCAL = "local"                  # Local 3-4B classifier/fallback
    CLOUD = "cloud"                  # Gemini (complex reasoning, multimodal)


class VisionTrigger(str, Enum):
    """What triggered a cloud vision call."""

    USER_QUERY = "user_query"
    CHANGE_DETECTOR = "change_detector_event"


class CostTier(str, Enum):
    """Cost classification for operations."""

    FREE = "free"        # Deterministic, no API call
    LOW = "low"          # Local model inference
    MEDIUM = "medium"    # Cloud text API
    HIGH = "high"        # Cloud vision/audio API


# ---------------------------------------------------------------------------
# Core Contracts
# ---------------------------------------------------------------------------


class Intent(BaseModel):
    """Result of local fast intent classification (TRD §4.1).

    Produced by the local 3-4B classifier. If confidence is low or the task
    is complex, `escalate` is True and the router sends to Gemini.
    """

    raw_input: str = Field(description="Original user input text")
    intent_category: IntentCategory = Field(description="Classified intent category")
    confidence: float = Field(ge=0.0, le=1.0, description="Classifier confidence score")
    escalate: bool = Field(
        default=False,
        description="True if the task should be escalated to cloud reasoning",
    )
    reason: str = Field(
        default="",
        description="Why escalation is needed (e.g., 'multi-step, requires planning')",
    )
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ToolDescriptor(BaseModel):
    """Self-describing tool registry entry (TRD §4.2).

    Every tool declares its schema, risk tier, and — where applicable —
    its undo action and expected postcondition. This is checked in from the
    start rather than retrofitted.
    """

    name: str = Field(description="Dot-notation tool name, e.g. 'screen.click'")
    description: str = Field(default="", description="Human-readable tool description")
    risk_tier: RiskTier = Field(description="Risk classification")
    requires_confirmation: bool = Field(
        default=False,
        description="Whether this tool requires explicit user confirmation",
    )
    inputs: list[str] = Field(default_factory=list, description="Expected input parameter names")
    required_inputs: list[str] = Field(
        default_factory=list,
        description="Inputs that must be present before running; 'a|b' means either a or b",
    )
    expected_postcondition: str = Field(
        default="",
        description="Machine-checkable postcondition (e.g., 'app.is_running(target) == True')",
    )
    reversible: bool = Field(default=False, description="Whether this action can be undone")
    undo_action: str = Field(
        default="",
        description="Tool call to reverse this action (required if reversible=True)",
    )
    parameters: dict[str, Any] | None = Field(
        default=None,
        description="JSON schema of the arguments, for tools whose handler takes a JSON object "
                    "in `value` (e.g. MCP tools). Built-in tools use core/tool_schemas.py instead.",
    )


class PlanStep(BaseModel):
    """A single step in an execution plan (TRD §4.3)."""

    step: int = Field(ge=1, description="Step number (1-indexed)")
    action: str = Field(description="Tool action to execute, e.g. 'app.launch'")
    target: str = Field(default="", description="Target of the action")
    value: str = Field(default="", description="Value/input for the action")
    expect: str = Field(
        default="",
        description="Expected postcondition to verify after this step",
    )


class Plan(BaseModel):
    """Execution plan produced by the reasoning model (TRD §4.3).

    For deterministic tasks (e.g., app launch), the plan is a single step
    generated without a model call. For complex tasks, Gemini produces it.
    """

    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    steps: list[PlanStep] = Field(default_factory=list)
    source: RouteDecision = Field(
        default=RouteDecision.DETERMINISTIC,
        description="Which path produced this plan",
    )
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Observation(BaseModel):
    """Result of executing and verifying a plan step (TRD §4.4).

    Verification checks the specific declared postcondition, not a generic
    before/after diff — a generic diff can pass on an unrelated change.
    """

    step: int = Field(ge=1, description="Which plan step this observes")
    expected_postcondition: str = Field(description="What we expected")
    before_state: dict[str, Any] = Field(
        default_factory=dict,
        description="Relevant state snapshot before execution",
    )
    after_state: dict[str, Any] = Field(
        default_factory=dict,
        description="Relevant state snapshot after execution",
    )
    success: bool = Field(description="Whether the postcondition was met")
    uncertain: bool = Field(
        default=False,
        description="True when the postcondition couldn't be checked (success is then a guess)",
    )
    error: str = Field(default="", description="Error message if verification failed")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class VisionQuery(BaseModel):
    """A gated cloud vision request (TRD §4.5).

    cost_tier is HIGH — the router enforces this is never called speculatively
    or in a loop. Only triggered by explicit user query or a change detector event
    after the local perception hierarchy (accessibility → OCR → screenshot) is
    exhausted.
    """

    region: str = Field(
        default="full_screen",
        description="Screen region to analyze (or 'full_screen')",
    )
    question: str = Field(description="What to ask about the screen content")
    frame_hash: str = Field(
        default="",
        description="Perceptual hash of the frame — used for cache lookup",
    )
    trigger: VisionTrigger = Field(description="What triggered this vision call")
    cost_tier: CostTier = Field(
        default=CostTier.HIGH,
        description="Always HIGH — signals router to never invoke speculatively",
    )


# ---------------------------------------------------------------------------
# Tool results and confirmations (UI-facing)
# ---------------------------------------------------------------------------


class ResultKind(str, Enum):
    """How the UI should render a tool's result."""

    TEXT = "text"
    FILE = "file"          # data: path, size, created(bool), undoable(bool)
    COMMAND = "command"    # data: command, exit_code, cwd
    WEB = "web"            # data: url, title
    CODE = "code"          # data: language
    SEARCH = "search"      # data: hits: [{path, name, modified, size}]
    ROUTINE = "routine"    # data: name, steps(int)
    APP = "app"            # data: app


class ToolResult(BaseModel):
    """Structured result a tool handler may return instead of a plain string.

    `text` is what the LLM and the audit log see; `kind` + `data` let the UI
    draw a proper card (file / command / web / code / search).
    """

    text: str = Field(default="")
    kind: ResultKind = Field(default=ResultKind.TEXT)
    title: str = Field(default="")
    data: dict[str, Any] = Field(default_factory=dict)

    def __str__(self) -> str:
        return self.text


class ConfirmationRequest(BaseModel):
    """Everything the UI needs to show a meaningful approval card."""

    action: str
    target: str = ""
    value: str = ""
    risk_tier: RiskTier = Field(default=RiskTier.HIGH)
    description: str = Field(default="", description="Human-readable tool description")
    reason: str = Field(default="", description="Why this needs approval, e.g. 'outside the sandbox'")
    cwd: str = Field(default="")
    details: dict[str, Any] = Field(default_factory=dict)
    allow_session: bool = Field(default=True, description="Offer 'Allow for this session'")

    @property
    def summary(self) -> str:
        return self.target or self.value


class ConfirmationResult(BaseModel):
    allowed: bool
    remember_session: bool = Field(default=False, description="Auto-approve this tool until restart")


# ---------------------------------------------------------------------------
# Task State
# ---------------------------------------------------------------------------


class TaskState(BaseModel):
    """Internal kernel state for a running task."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    raw_input: str = Field(default="", description="Original user input")
    intent: Intent | None = Field(default=None)
    plan: Plan | None = Field(default=None)
    observations: list[Observation] = Field(default_factory=list)
    current_step: int = Field(default=0, description="Current step being executed")
    context_text: str = Field(default="", description="Text the user selected/copied for this request")
    result: str = Field(default="", description="Final result/response to user")
    error: str = Field(default="", description="Error message if task failed")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def update_status(self, status: TaskStatus) -> None:
        """Update task status and timestamp."""
        self.status = status
        self.updated_at = datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


class AuditRecord(BaseModel):
    """Full trace record for a completed task (TRD §3.8).

    Every task produces a complete trace: input → intent → plan → tool calls →
    observations → result → cost → latency → outcome.
    """

    task_id: str
    raw_input: str
    intent_category: IntentCategory
    route_decision: RouteDecision
    plan_steps: int = Field(default=0, description="Number of steps in the plan")
    tool_calls: list[str] = Field(default_factory=list, description="Tools invoked")
    observations_count: int = Field(default=0)
    success: bool
    result_summary: str = Field(default="")
    error: str = Field(default="")
    tokens_used: int = Field(default=0, description="Cloud API tokens consumed")
    cost_usd: float = Field(default=0.0, description="Estimated cloud API cost")
    latency_ms: float = Field(default=0.0, description="Total task latency in milliseconds")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
