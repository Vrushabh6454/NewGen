"""Decision Result model."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DecisionResult(BaseModel):
    """The output of a decision provider."""

    provider_name: str = Field(description="Which provider (L0, L1, L2, L3) made the decision.")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the decision.")
    decision: str | None = Field(default=None, description="The concrete decision made.")
    decisions: dict[str, str] = Field(default_factory=dict, description="Batch of decisions (key -> decision).")
    reason: str = Field(default="", description="Reasoning for the decision.")
    metadata: dict[str, Any] = Field(default_factory=dict)
    # True when no layer was confident and `decision` is just the request's safe default.
    undecided: bool = Field(default=False)
