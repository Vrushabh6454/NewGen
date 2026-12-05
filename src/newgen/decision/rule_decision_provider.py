"""Rule Decision Provider (L0) — deterministic answers for well-understood cases.

Deterministic before probabilistic: questions with an obvious answer never reach
the cache, Jev or an LLM. Anything genuinely ambiguous returns None so the next
layer can decide.
"""

from __future__ import annotations

import logging
import re

from newgen.decision.decision_provider import DecisionProvider
from newgen.decision.decision_request import DecisionKind, DecisionRequest
from newgen.decision.decision_result import DecisionResult

logger = logging.getLogger(__name__)

# Failures that must never be retried or worked around.
_HARD_STOP = re.compile(r"^(blocked|cancelled)\b|denied permission|not allowed", re.I)
# Failures that are often fixed by simply trying again.
_TRANSIENT = re.compile(
    r"timed? ?out|timeout|connection|temporar|rate limit|try again|"
    r"could not find element|failed to click|not visible|networkidle",
    re.I,
)
# Failures caused by a bad or missing user-supplied value.
_NEEDS_USER = re.compile(r"does not exist|no such file|not a directory|could not find application", re.I)
_UNKNOWN_TOOL = re.compile(r"unknown tool|tool not found", re.I)

# Intent confidence above which the static router is trusted without asking Jev.
ROUTING_CONFIDENCE = 0.85


class RuleDecisionProvider(DecisionProvider):
    """L0: deterministic rules."""

    @property
    def name(self) -> str:
        return "L0_Rules"

    async def evaluate(self, request: DecisionRequest) -> DecisionResult | None:
        handler = {
            DecisionKind.ROUTING: self._routing,
            DecisionKind.NEXT_STEP: self._next_step,
            DecisionKind.COMPLETION: self._completion,
            DecisionKind.RECOVERY: self._recovery,
        }.get(request.kind)
        if handler is None:
            return None
        return handler(request)

    def _result(self, decision: str, confidence: float, reason: str) -> DecisionResult:
        return DecisionResult(
            provider_name=self.name, confidence=confidence, decision=decision, reason=reason
        )

    def _routing(self, request: DecisionRequest) -> DecisionResult | None:
        intent = request.context.get("intent") or {}
        route = request.context.get("router_route")
        if route not in request.choices:
            return None
        confidence = float(intent.get("confidence", 0.0) or 0.0)
        if confidence >= ROUTING_CONFIDENCE and not intent.get("escalate", False):
            return self._result(route, 0.9, f"Classifier is confident ({confidence:.2f}); static route.")
        return None

    def _next_step(self, request: DecisionRequest) -> DecisionResult | None:
        ready = request.context.get("ready_steps") or list(request.choices)
        if not ready:
            return None
        # Steps are listed in plan order; the planner already sequenced them.
        return self._result(str(ready[0]), 1.0, "Follow the planned order.")

    def _completion(self, request: DecisionRequest) -> DecisionResult | None:
        outcomes = request.context.get("step_outcomes") or []
        if not outcomes:
            return self._result("yes", 0.95, "Nothing left to do.")
        if any(o.get("ok") is False for o in outcomes):
            return self._result("no", 0.9, "At least one step did not succeed.")
        if all(o.get("ok") is True for o in outcomes):
            return self._result("yes", 0.95, "Every step succeeded and verified.")
        return None  # some steps couldn't be verified; let Jev judge

    def _recovery(self, request: DecisionRequest) -> DecisionResult | None:
        ctx = request.context
        error = str(ctx.get("error", ""))
        choices = request.choices

        if _HARD_STOP.search(error) and "abort" in choices:
            return self._result("abort", 1.0, "The action was blocked or denied; never work around that.")
        if _UNKNOWN_TOOL.search(error):
            if "replan" in choices:
                return self._result("replan", 0.95, "The plan used a tool that doesn't exist.")
            return self._result("abort", 0.95, "Unknown tool and no replans left.") if "abort" in choices else None
        if _NEEDS_USER.search(error) and "ask_user" in choices:
            return self._result("ask_user", 0.85, "A path or name the user gave seems wrong.")
        if _TRANSIENT.search(error) and "retry" in choices:
            return self._result("retry", 0.9, "Looks like a temporary failure.")
        if len(choices) == 1:
            only = next(iter(choices))
            return self._result(only, 1.0, "Only one recovery option is left.")
        return None
