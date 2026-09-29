"""Decision Fabric — coordinates multiple layers of decision intelligence."""

from __future__ import annotations

import logging

from newgen.decision.decision_request import DecisionRequest
from newgen.decision.decision_result import DecisionResult
from newgen.decision.decision_provider import DecisionProvider

logger = logging.getLogger(__name__)


class DecisionFabric:
    """Evaluates a request through an escalating ladder of providers.
    
    L0 -> L1 -> L2 -> L3
    Rules -> Cache -> Jev -> Generative fallback
    """
    
    def __init__(self) -> None:
        self._providers: list[DecisionProvider] = []
        
    def register_provider(self, provider: DecisionProvider) -> None:
        """Register a provider at the end of the ladder."""
        self._providers.append(provider)
        
    async def decide(self, request: DecisionRequest) -> DecisionResult:
        """Route the request through the providers until one is confident."""
        
        import os
        threshold = float(os.getenv("NEWGEN_DECISION_THRESHOLD", "0.75"))
        
        for provider in self._providers:
            logger.debug("DecisionFabric evaluating layer: %s", provider.name)
            try:
                result = await provider.evaluate(request)
                if result and result.confidence >= threshold:
                    logger.info("Decision made by %s: %s (confidence: %.2f >= %.2f)", provider.name, result.decision, result.confidence, threshold)
                    
                    # Record in cache if this isn't the cache itself
                    for p in self._providers:
                        if hasattr(p, "record") and p != provider:
                            p.record(request, result)
                            
                    return result
            except Exception as e:
                logger.error("Provider %s failed during evaluation: %s", provider.name, e)
                
        # If no provider can decide, we fail safely.
        logger.warning("DecisionFabric exhausted all providers. Escalating to FAIL.")
        return DecisionResult(
            provider_name="Fabric_Fallback",
            confidence=1.0,
            decision="fail",
            reason="All decision layers exhausted without a confident result."
        )
