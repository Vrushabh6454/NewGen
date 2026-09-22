"""Gemini LLM provider — cloud reasoning for complex tasks.

Model is CONFIGURABLE — not hard-coded to a specific Gemini model tier.
The user chooses the model via settings.

Handles:
    - Complex multi-step planning
    - Deep reasoning
    - Ambiguous intent resolution
    - Anything the local 3-4B model cannot handle

Does NOT handle continuously — the router decides when to invoke this.
Cloud calls are budget-gated via the CostGovernor.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from newgen.providers.interfaces import LLMProvider

logger = logging.getLogger(__name__)

# System prompt for planning
PLANNING_PROMPT = """You are an agent that controls a user's computer. Given a task,
produce a step-by-step plan using these available actions:

Actions:
- app.launch(target): Launch an application
- screen.click(target): Click on a UI element by description
- screen.type(value): Type text
- screen.scroll(direction): Scroll up or down
- screen.find(target): Find a UI element
- verify(expect): Verify an expected condition

Respond in JSON format:
{
  "steps": [
    {"step": 1, "action": "action_name", "target": "...", "value": "...", "expect": "..."},
    ...
  ]
}
"""

# System prompt for classification (used when local model is unavailable)
CLASSIFICATION_PROMPT = """Classify this user input for a computer assistant.
Categories: computer_action, screen_query, information_query, system_command, unknown.
Respond in JSON: {"intent_category": "...", "confidence": 0.0-1.0, "escalate": false, "reason": "..."}
"""


class GeminiLLMProvider(LLMProvider):
    """Gemini API LLM provider for complex reasoning and planning.

    Usage:
        provider = GeminiLLMProvider(api_key="...", model="gemini-2.5-flash")
        result = await provider.plan("open Chrome and find docs", context)
    """

    def __init__(
        self,
        api_key: str = "",
        model: str = "gemini-2.5-flash",
    ) -> None:
        """Initialize the Gemini LLM provider.

        Args:
            api_key: Gemini API key.
            model: Model name — CONFIGURABLE, not hard-coded.
        """
        self._api_key = api_key
        self._model_name = model
        self._client: Any = None
        self._available = False

        if api_key:
            self._initialize_client()

    def _initialize_client(self) -> None:
        """Initialize the Gemini API client."""
        try:
            from google import genai  # type: ignore[import-untyped]

            self._client = genai.Client(api_key=self._api_key)
            self._available = True
            logger.info("Gemini LLM provider initialized (model=%s)", self._model_name)
        except Exception as e:
            logger.warning("Failed to initialize Gemini client: %s", e)
            self._available = False

    async def classify(self, text: str) -> dict[str, Any]:
        """Intent classification via Gemini (used when local model unavailable).

        Note: This is NOT the fast path — a Gemini round-trip cannot meet
        the < 300ms local classifier target.
        """
        if not self._available or self._client is None:
            return {
                "intent_category": "unknown",
                "confidence": 0.0,
                "escalate": True,
                "reason": "Gemini unavailable",
            }

        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=f"{CLASSIFICATION_PROMPT}\n\nUser input: {text}",
            )

            result_text = response.text.strip()
            start = result_text.find("{")
            end = result_text.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(result_text[start:end])

            return {
                "intent_category": "unknown",
                "confidence": 0.5,
                "escalate": True,
                "reason": "Could not parse Gemini classification response",
            }
        except Exception as e:
            logger.error("Gemini classification failed: %s", e)
            return {
                "intent_category": "unknown",
                "confidence": 0.0,
                "escalate": True,
                "reason": f"Gemini error: {e}",
            }

    async def plan(self, task_description: str, context: dict[str, Any]) -> dict[str, Any]:
        """Generate a multi-step execution plan — Gemini's primary role.

        This is where complex reasoning happens. The local model cannot
        do this reliably.
        """
        if not self._available or self._client is None:
            return {"steps": [{"action": "respond", "target": task_description}]}

        try:
            ctx_str = ""
            if context:
                ctx_str = f"\n\nCurrent context:\n{json.dumps(context, indent=2, default=str)}"

            prompt = f"{PLANNING_PROMPT}{ctx_str}\n\nTask: {task_description}\n\nPlan (JSON):"

            response = self._client.models.generate_content(
                model=self._model_name,
                contents=prompt,
            )

            result_text = response.text.strip()

            # Extract JSON from response
            start = result_text.find("{")
            end = result_text.rfind("}") + 1
            if start >= 0 and end > start:
                plan = json.loads(result_text[start:end])
                return plan

            return {"steps": [{"action": "respond", "target": task_description}]}

        except Exception as e:
            logger.error("Gemini planning failed: %s", e)
            return {"steps": [{"action": "respond", "target": task_description}]}

    async def reason(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        """General-purpose reasoning."""
        if not self._available or self._client is None:
            return "Gemini is not available. Please check your API key and connectivity."

        try:
            full_prompt = prompt
            if context:
                ctx_str = json.dumps(context, indent=2, default=str)
                full_prompt = f"Context:\n{ctx_str}\n\n{prompt}"

            response = self._client.models.generate_content(
                model=self._model_name,
                contents=full_prompt,
            )
            return response.text.strip()
        except Exception as e:
            return f"Gemini reasoning failed: {e}"

    async def generate(self, prompt: str) -> str:
        """Simple text generation."""
        if not self._available or self._client is None:
            return "Gemini is not available."

        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=prompt,
            )
            return response.text.strip()
        except Exception as e:
            return f"Generation failed: {e}"

    def get_name(self) -> str:
        """Return provider name with model identifier."""
        return f"gemini-{self._model_name}"

    def is_available(self) -> bool:
        """Check if Gemini API is reachable."""
        return self._available
