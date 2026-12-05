"""Decision Request model for the Decision Fabric."""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from newgen.task.task_step import TaskStep


class DecisionKind(str, Enum):
    """What kind of decision is being asked. Lets each layer know how to answer."""

    ROUTING = "routing"          # local vs cloud
    NEXT_STEP = "next_step"      # which ready step runs next
    COMPLETION = "completion"    # was the user's goal met?
    RECOVERY = "recovery"        # how to handle a failed step
    GENERIC = "generic"


class DecisionRequest(BaseModel):
    """The context provided to the Decision Fabric to make a choice."""

    decision_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    kind: DecisionKind = Field(default=DecisionKind.GENERIC)

    task_state: Any = None
    current_step: TaskStep | None = None

    question: str | None = Field(default=None, description="The explicit question the fabric needs to answer.")
    questions: dict[str, str] = Field(default_factory=dict, description="Batch of questions (key -> question).")

    # Allowed answers: label -> description of when it applies (description may be None).
    choices: dict[str, str | None] = Field(default_factory=dict)
    # Per-question choices for batch requests (key -> choices). Falls back to `choices`.
    question_choices: dict[str, dict[str, str | None]] = Field(default_factory=dict)

    context: dict[str, Any] = Field(default_factory=dict, description="Additional contextual info.")

    # Safe answer used when no layer is confident enough.
    default: str | None = Field(default=None)
    # Overrides the fabric's global confidence threshold for this request.
    required_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    # Only cache decisions whose answer depends solely on what is in the request.
    cacheable: bool = Field(default=False)

    def choices_for(self, key: str | None = None) -> dict[str, str | None]:
        """Return the allowed answers for the main question or a batch key."""
        if key is not None and key in self.question_choices:
            return self.question_choices[key]
        return self.choices
