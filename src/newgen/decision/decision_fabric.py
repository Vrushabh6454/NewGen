"""Decision Fabric — coordinates multiple layers of decision intelligence."""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from typing import Any

from newgen.decision.decision_provider import DecisionProvider
from newgen.decision.decision_request import DecisionRequest
from newgen.decision.decision_result import DecisionResult

logger = logging.getLogger(__name__)

# Jev's confidence on a two-way choice is usually 0.55-0.95, so 0.75 discarded most
# of its answers. Callers that need more certainty set `required_confidence`.
DEFAULT_THRESHOLD = 0.55


class DecisionFabric:
    """Evaluates a request through an escalating ladder of providers.

    L0 -> L1 -> L2 -> L3
    Rules -> Cache -> Jev -> Generative fallback

    If no layer is confident, the request's safe `default` is returned with
    `undecided=True`. The fabric never invents a "fail" answer of its own.
    """

    def __init__(self, event_bus: Any = None, max_traces: int = 200) -> None:
        self._providers: list[DecisionProvider] = []
        self._event_bus = event_bus
        self.traces: deque[dict[str, Any]] = deque(maxlen=max_traces)

    @property
    def providers(self) -> list[DecisionProvider]:
        return list(self._providers)

    def register_provider(self, provider: DecisionProvider) -> None:
        """Register a provider at the end of the ladder."""
        self._providers.append(provider)

    def set_event_bus(self, event_bus: Any) -> None:
        self._event_bus = event_bus

    def _threshold(self, request: DecisionRequest) -> float:
        if request.required_confidence is not None:
            return request.required_confidence
        try:
            return float(os.getenv("NEWGEN_DECISION_THRESHOLD", str(DEFAULT_THRESHOLD)))
        except ValueError:
            return DEFAULT_THRESHOLD

    @staticmethod
    def _is_valid(request: DecisionRequest, result: DecisionResult) -> bool:
        """Reject answers that aren't one of the allowed choices."""
        if request.questions:
            for key, value in result.decisions.items():
                allowed = request.choices_for(key)
                if allowed and value not in allowed:
                    return False
            return bool(result.decisions)
        if result.decision is None:
            return False
        return not request.choices or result.decision in request.choices

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        """Route the request through the providers until one is confident."""
        threshold = self._threshold(request)
        started = time.monotonic()

        for provider in self._providers:
            try:
                result = await provider.evaluate(request)
            except Exception as e:  # a broken layer must never break the task
                logger.error("Provider %s failed during evaluation: %s", provider.name, e)
                continue

            if result is None:
                continue
            if not self._is_valid(request, result):
                logger.warning(
                    "%s returned an answer outside the allowed choices: %s",
                    provider.name, result.decision or result.decisions,
                )
                continue
            if result.confidence < threshold:
                logger.info(
                    "%s answered %s with confidence %.2f < %.2f, escalating",
                    provider.name, result.decision or result.decisions, result.confidence, threshold,
                )
                continue

            logger.info(
                "Decision [%s] by %s: %s (confidence %.2f)",
                request.kind.value, provider.name, result.decision or result.decisions, result.confidence,
            )
            if request.cacheable:
                for p in self._providers:
                    if p is not provider and hasattr(p, "record"):
                        p.record(request, result)
            await self._trace(request, result, started)
            return result

        result = DecisionResult(
            provider_name="Fabric_Default",
            confidence=0.0,
            decision=request.default,
            undecided=True,
            reason="No decision layer was confident; using the safe default.",
        )
        logger.info("Decision [%s] undecided; default=%s", request.kind.value, request.default)
        await self._trace(request, result, started)
        return result

    async def _trace(self, request: DecisionRequest, result: DecisionResult, started: float) -> None:
        trace = {
            "decision_id": request.decision_id,
            "kind": request.kind.value,
            "task_id": getattr(request.task_state, "task_id", None),
            "step_id": request.current_step.step_id if request.current_step else None,
            "question": request.question,
            "provider": result.provider_name,
            "result": result.decision if result.decision is not None else result.decisions,
            "confidence": result.confidence,
            "undecided": result.undecided,
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
            "timestamp": time.time(),
        }
        self.traces.append(trace)
        if self._event_bus is not None:
            try:
                from newgen.events.event_bus import Event, EventType

                await self._event_bus.publish(Event(type=EventType.DECISION_COMPLETED, data=trace))
            except Exception as e:
                logger.debug("Failed to publish decision event: %s", e)
