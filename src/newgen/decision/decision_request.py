"""Decision Request model for the Decision Fabric."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

from newgen.task.task_state import TaskState
from newgen.task.task_step import TaskStep


class DecisionRequest(BaseModel):
    """The context provided to the Decision Fabric to make a choice."""
    
    task_state: Any
    current_step: TaskStep | None = None
    
    question: str | None = Field(default=None, description="The explicit question the fabric needs to answer.")
    questions: dict[str, str] = Field(default_factory=dict, description="Batch of questions (key -> question).")
    context: dict[str, Any] = Field(default_factory=dict, description="Additional contextual info.")
