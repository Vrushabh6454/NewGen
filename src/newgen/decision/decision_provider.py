"""Base Decision Provider interface."""

from __future__ import annotations

import abc

from newgen.decision.decision_request import DecisionRequest
from newgen.decision.decision_result import DecisionResult


class DecisionProvider(abc.ABC):
    """Abstract base class for all layers of the Decision Fabric."""
    
    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Name of this provider (e.g., 'L0_Rules', 'L2_Jev')."""
        pass
        
    @abc.abstractmethod
    async def evaluate(self, request: DecisionRequest) -> DecisionResult | None:
        """Evaluate the request and optionally return a decision.
        
        If this provider cannot make a confident decision, it should return None
        so the Decision Fabric can escalate to the next layer.
        """
        pass
