"""Task State model for Jev Orchestration."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from newgen.core.contracts import Intent


class TaskStatus(str, Enum):
    CREATED = "created"
    UNDERSTANDING = "understanding"
    PLANNING = "planning"
    READY = "ready"
    EXECUTING = "executing"
    OBSERVING = "observing"
    VERIFYING = "verifying"
    RECOVERING = "recovering"
    WAITING_FOR_USER = "waiting_for_user"
    NEXT_STEP = "next_step"
    REPLANNING = "replanning"
    CANCELLED = "cancelled"
    FAILED = "failed"
    COMPLETED = "completed"


TERMINAL_STATUSES = {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}


class PendingQuestion(BaseModel):
    """A question the task is waiting on, and where the answer goes."""

    question: str
    step_id: str | None = None
    field: str | None = None       # step input to fill with the answer
    reason: str = "missing_input"  # missing_input | ask_user_step | recovery


class TaskState(BaseModel):
    """The complete state of a task being executed."""

    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    goal: str = Field(default="", description="The overall goal to achieve")
    raw_input: str = Field(default="", description="Original user request")
    intent: Intent | None = Field(default=None)

    status: TaskStatus = Field(default=TaskStatus.CREATED)

    # Execution tracking
    current_step_id: str | None = Field(default=None, description="The ID of the step currently being executed")
    pending_question: PendingQuestion | None = Field(default=None)
    unresolved_questions: list[str] = Field(default_factory=list, description="Questions pending user input")
    replan_count: int = Field(default=0)
    cancel_requested: bool = Field(default=False)

    # State memory
    known_parameters: dict[str, Any] = Field(default_factory=dict, description="Resolved execution parameters")
    context: dict[str, Any] = Field(default_factory=dict, description="Extra facts gathered during the task")
    outputs: dict[str, Any] = Field(default_factory=dict, description="Outputs from completed steps")

    # Results
    final_result: str = Field(default="", description="Final response/result to present to user")
    error: str = Field(default="", description="Fatal error message if failed")

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def update_status(self, new_status: TaskStatus) -> None:
        """Safely update the status and timestamp."""
        self.status = new_status
        self.updated_at = datetime.now(timezone.utc)

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES
