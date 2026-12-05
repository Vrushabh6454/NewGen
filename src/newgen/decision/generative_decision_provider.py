"""Generative Decision Provider (L3) — asks an LLM when cheaper layers can't decide.

Only reached when rules, cache and Jev were not confident. The LLM's own
confidence is capped, so it can settle low-stakes questions but can't override
requests that demand high certainty (e.g. declaring a finished task "not done").
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

from newgen.decision.decision_provider import DecisionProvider
from newgen.decision.decision_request import DecisionRequest
from newgen.decision.decision_result import DecisionResult

logger = logging.getLogger(__name__)

MAX_CONFIDENCE = 0.7


class GenerativeDecisionProvider(DecisionProvider):
    """L3: pick one of the allowed choices with an LLM provider."""

    def __init__(self, llm_getter: Callable[[], list[Any]]) -> None:
        """
        Args:
            llm_getter: returns the LLM providers to try, in order (primary first).
        """
        self._llm_getter = llm_getter

    @property
    def name(self) -> str:
        return "L3_Generative"

    async def evaluate(self, request: DecisionRequest) -> DecisionResult | None:
        if request.questions or not request.question or len(request.choices) < 2:
            return None

        options = "\n".join(
            f"- {label}: {desc}" if desc else f"- {label}" for label, desc in request.choices.items()
        )
        context = json.dumps(request.context, default=str)[:2000]
        prompt = (
            "You are a decision component inside a computer assistant. "
            "Pick exactly one option.\n\n"
            f"Task: {getattr(request.task_state, 'raw_input', '')}\n"
            f"Question: {request.question}\n"
            f"Options:\n{options}\n"
            f"Context: {context}\n\n"
            'Reply with JSON only: {"choice": "<option>", "confidence": 0.0-1.0}'
        )

        for llm in self._llm_getter():
            if llm is None:
                continue
            try:
                if hasattr(llm, "is_available") and not llm.is_available():
                    continue
                text = await llm.generate(prompt)
            except Exception as e:
                logger.warning("L3 decision via %s failed: %s", getattr(llm, "get_name", lambda: "?")(), e)
                continue

            parsed = self._parse(text, request.choices)
            if parsed is None:
                continue
            choice, confidence = parsed
            return DecisionResult(
                provider_name=self.name,
                confidence=min(confidence, MAX_CONFIDENCE),
                decision=choice,
                reason=f"LLM decision via {llm.get_name() if hasattr(llm, 'get_name') else 'llm'}",
            )
        return None

    @staticmethod
    def _parse(text: str, choices: dict[str, Any]) -> tuple[str, float] | None:
        if not text:
            return None
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                data = json.loads(match.group(0))
                choice = str(data.get("choice", "")).strip()
                if choice in choices:
                    return choice, float(data.get("confidence", 0.5))
            except (ValueError, TypeError):
                pass
        # Fall back to a bare option name in the reply
        lowered = text.lower()
        hits = [c for c in choices if re.search(rf"\b{re.escape(c.lower())}\b", lowered)]
        if len(hits) == 1:
            return hits[0], 0.5
        return None
