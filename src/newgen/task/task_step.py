"""Task Step model for Jev Orchestration."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class StepStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    WAITING_FOR_USER = "waiting_for_user"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class TaskStep(BaseModel):
    """A single step in the multi-step task graph."""

    step_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: str = Field(description="Action type, e.g., 'create_file', 'resolve_parameter'")
    description: str = Field(default="", description="Human readable description")
    status: StepStatus = Field(default=StepStatus.PENDING)
    
    dependencies: list[str] = Field(default_factory=list, description="IDs of steps this depends on")
    
    inputs: dict[str, Any] = Field(default_factory=dict, description="Parameters for the action")
    outputs: dict[str, Any] = Field(default_factory=dict, description="Results produced by the action")
    
    expected_result: str = Field(default="", description="Condition to verify")
    execution_result: str = Field(default="", description="Actual result from executor")
    verification_result: str = Field(default="", description="Result of verification")
    error: str = Field(default="", description="Last failure message, if any")

    retry_count: int = Field(default=0)
    recovery_count: int = Field(default=0)
    
    metadata: dict[str, Any] = Field(default_factory=dict)
    
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def update_status(self, new_status: StepStatus) -> None:
        """Safely update the status and timestamp."""
        self.status = new_status
        self.updated_at = datetime.now(timezone.utc)
