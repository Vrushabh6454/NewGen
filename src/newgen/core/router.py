"""Model router — decides per-task whether to use deterministic, local, or cloud path (TRD §3.4).

Routing rules (static lookup table for Phase 0):
    - Known deterministic operation (e.g., "open app X") → skip model entirely
    - Simple/private/low-latency classification → local 3-4B model (llama.cpp)
    - Multi-step planning, ambiguous intent, complex reasoning → Gemini (cloud)
    - Vision: accessibility tree → OCR → screenshot → cloud vision (last resort)
    - Offline: local model + deterministic tools only; complex tasks degrade with message

The local 3-4B model is NOT a Gemini replacement. It is a fallback/classifier/simple-
reasoning model. The router's job is to avoid unnecessary cloud calls while ensuring
complex tasks get real reasoning from Gemini.

Grows into a multi-factor weighted scorer only once there's real routing data to
justify the complexity.
"""

from __future__ import annotations

import logging

from newgen.core.contracts import (
    Intent,
    IntentCategory,
    RouteDecision,
)

logger = logging.getLogger(__name__)

# Confidence threshold below which the local classifier should escalate to Gemini
ESCALATION_CONFIDENCE_THRESHOLD = 0.7

# Intent categories that ALWAYS go to cloud (Gemini) regardless of confidence
ALWAYS_CLOUD_INTENTS: set[IntentCategory] = set()  # None in Phase 0 — router uses confidence

# Intent categories that ALWAYS take the deterministic path (no model call)
DETERMINISTIC_INTENTS: set[IntentCategory] = {
    IntentCategory.SYSTEM_COMMAND,
    IntentCategory.SCREEN_QUERY,
}

# Intent categories that the local model CAN handle if confidence is high
LOCAL_CAPABLE_INTENTS: set[IntentCategory] = {
    IntentCategory.INFORMATION_QUERY,  # Simple Q&A the local model can handle
    IntentCategory.COMPUTER_ACTION,  # Handled by heuristic planner when Gemini is down
}


class ModelRouter:
    """Routes tasks to the appropriate execution path.

    The router minimizes unnecessary model calls (TRD §3.4):
    1. Known deterministic operations skip the LLM entirely
    2. Simple tasks use the local 3-4B model
    3. Complex tasks escalate to Gemini

    Usage:
        router = ModelRouter()
        decision = router.route(intent)
        # decision is RouteDecision.DETERMINISTIC, LOCAL, or CLOUD
    """

    def __init__(
        self,
        confidence_threshold: float = ESCALATION_CONFIDENCE_THRESHOLD,
        is_online: bool = True,
    ) -> None:
        """Initialize the router.

        Args:
            confidence_threshold: Below this, escalate to cloud.
            is_online: Whether cloud providers are available.
        """
        self._confidence_threshold = confidence_threshold
        self._is_online = is_online

        # Known deterministic actions — these skip the model entirely
        # Expanded as more patterns are recognized
        self._deterministic_patterns: dict[str, str] = {
            # pattern (lowercase) → action
        }

    @property
    def is_online(self) -> bool:
        """Whether the system has internet connectivity."""
        return self._is_online

    @is_online.setter
    def is_online(self, value: bool) -> None:
        """Update connectivity status."""
        self._is_online = value
        logger.info("Connectivity status: %s", "online" if value else "offline")

    def route(self, intent: Intent) -> RouteDecision:
        """Route a classified intent to the appropriate execution path.

        Args:
            intent: The classified intent from the local model.

        Returns:
            RouteDecision indicating which path to take.
        """
        # 1. Check for deterministic path first
        if self._is_deterministic(intent):
            logger.info(
                "DETERMINISTIC: '%s' (category=%s) — no model call needed",
                intent.raw_input[:50],
                intent.intent_category.value,
            )
            return RouteDecision.DETERMINISTIC

        # 2. If the classifier explicitly requests escalation, respect it
        if intent.escalate:
            return self._escalate_or_fallback(intent, intent.reason)

        # 3. System commands are always deterministic
        if intent.intent_category in DETERMINISTIC_INTENTS:
            logger.info("DETERMINISTIC: system command '%s'", intent.raw_input[:50])
            return RouteDecision.DETERMINISTIC

        # 4. Check confidence — low confidence means escalate to cloud
        if intent.confidence < self._confidence_threshold:
            return self._escalate_or_fallback(
                intent,
                f"low confidence ({intent.confidence:.2f} < {self._confidence_threshold})",
            )

        # 5. High confidence + local-capable category → local model can handle it
        if intent.intent_category in LOCAL_CAPABLE_INTENTS:
            logger.info(
                "LOCAL: '%s' (category=%s, confidence=%.2f)",
                intent.raw_input[:50],
                intent.intent_category.value,
                intent.confidence,
            )
            return RouteDecision.LOCAL

        # 6. Default: escalate to cloud for anything not explicitly handled
        return self._escalate_or_fallback(intent, "no local handler for this category")

    def route_raw(self, raw_input: str) -> RouteDecision:
        """Quick pre-classification routing for known deterministic patterns.

        This is called BEFORE the local classifier, for operations that
        are so well-understood they don't need any model at all.

        Args:
            raw_input: The raw user input string.

        Returns:
            RouteDecision.DETERMINISTIC if a known pattern matches,
            otherwise None (meaning: proceed to classifier).
        """
        normalized = raw_input.strip().lower()

        # "open <app>" is the canonical deterministic fast path
        if normalized == "open" or (normalized.startswith("open ") and len(normalized.split()) <= 3):
            logger.info("DETERMINISTIC (pre-classifier): app launch detected")
            return RouteDecision.DETERMINISTIC

        # "quit" / "exit" / "help" / "status"
        if normalized in ("quit", "exit", "help", "status"):
            return RouteDecision.DETERMINISTIC

        # No match — needs classifier
        return RouteDecision.LOCAL  # Send to local classifier first

    def _is_deterministic(self, intent: Intent) -> bool:
        """Check if an intent maps to a known deterministic operation."""
        if intent.intent_category == IntentCategory.SYSTEM_COMMAND:
            return True

        # App launch with high confidence doesn't need a model
        if (
            intent.intent_category == IntentCategory.COMPUTER_ACTION
            and intent.confidence >= 0.9
            and not intent.escalate
        ):
            normalized = intent.raw_input.strip().lower()
            if normalized.startswith("open "):
                return True

        return False

    def _escalate_or_fallback(self, intent: Intent, reason: str) -> RouteDecision:
        """Escalate to cloud if online, otherwise fall back to local with degradation.

        When offline, the system uses the local model for degraded operation
        and clearly communicates the limitation (TRD §3.4).
        """
        if self._is_online:
            logger.info(
                "CLOUD: '%s' — escalating to Gemini (%s)",
                intent.raw_input[:50],
                reason,
            )
            return RouteDecision.CLOUD
        else:
            logger.warning(
                "LOCAL (degraded): '%s' — would escalate to Gemini (%s) but offline",
                intent.raw_input[:50],
                reason,
            )
            return RouteDecision.LOCAL
