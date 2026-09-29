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
PLANNING_PROMPT = """You are an AI agent that controls a user's computer. Given a task,
produce a step-by-step plan using these available actions:

Actions:
- app.launch(target): Launch an application
- screen.click(target): Click on a UI element by description
- screen.type(value): Type text
- screen.scroll(direction): Scroll up or down
- verify(expect): Verify an expected condition
- browser.navigate(target): Navigate to a URL in a hidden browser
- browser.extract_text(target): Extract text from the current page
- file.write(target): Write file (use 'value' for content)
- file.read(target): Read file
- terminal.run(target): Run a cmd command
- respond(target): Reply with text (use this for conversational inputs like "hi" or general questions where no system tool is needed)

CRITICAL INSTRUCTION: You have FULL permission and capability to execute all of these tools on the user's behalf. If the user wants you to do something on their computer, ALWAYS produce a JSON plan with the tools (file, terminal, browser, app). If the user is just saying hello, asking a general question, or if the request is ambiguous/missing critical context (e.g. unspecified parameters, unknown paths, unclear goals), ALWAYS use the 'respond' tool to ask a clarifying question before taking action.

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
Categories: computer_action (apps, files, terminal, browser, screen control), screen_query, information_query, system_command, unknown.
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
            response = await self._client.aio.models.generate_content(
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
            raise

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

            response = await self._client.aio.models.generate_content(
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
            raise

    async def reason(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        """General-purpose reasoning."""
        if not self._available or self._client is None:
            return "Gemini is not available. Please check your API key and connectivity."

        try:
            full_prompt = prompt
            if context:
                ctx_str = json.dumps(context, indent=2, default=str)
                full_prompt = f"Context:\n{ctx_str}\n\n{prompt}"

            response = await self._client.aio.models.generate_content(
                model=self._model_name,
                contents=full_prompt,
            )
            return response.text.strip()
        except Exception as e:
            logger.error("Gemini reasoning failed: %s", e)
            raise

    async def generate_stream(self, prompt: str):
        """Stream text generation."""
        if not self._available or self._client is None:
            yield "Gemini is not available."
            return

        try:
            response_stream = await self._client.aio.models.generate_content_stream(
                model=self._model_name,
                contents=prompt,
            )
            async for chunk in response_stream:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            logger.error("Gemini generation stream failed: %s", e)
            raise
    async def generate(self, prompt: str) -> str:
        """Simple text generation."""
        if not self._available or self._client is None:
            return "Gemini is not available."

        try:
            response = await self._client.aio.models.generate_content(
                model=self._model_name,
                contents=prompt,
            )
            return response.text.strip()
        except Exception as e:
            logger.error("Gemini generation failed: %s", e)
            raise

    def get_name(self) -> str:
        """Return provider name with model identifier."""
        return f"gemini-{self._model_name}"

    def is_available(self) -> bool:
        """Check if Gemini API is reachable."""
        return self._available
