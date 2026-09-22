"""Local LLM provider — llama.cpp 3-4B Q4 quantized model.

Role: classifier / fallback / simple-reasoning ONLY.
    - Fast intent classification (< 300ms target)
    - Confidence-based escalation to Gemini
    - Simple one-shot responses
    - Offline degraded operation

This is NOT a Gemini replacement. It does NOT handle:
    - Multi-step planning
    - Complex reasoning
    - Multimodal tasks
    - Anything where quality matters more than latency
"""

from __future__ import annotations

import json
import logging
from typing import Any

from newgen.providers.interfaces import LLMProvider

logger = logging.getLogger(__name__)

# System prompt for intent classification
CLASSIFIER_PROMPT = """You are an intent classifier for a computer assistant.
Classify the user's input into one of these categories:
- computer_action: Launch app, click, type, scroll, interact with UI
- screen_query: Questions about what's on screen
- information_query: General knowledge questions
- system_command: quit, help, status
- unknown: Cannot classify

Respond in JSON: {"intent_category": "...", "confidence": 0.0-1.0, "escalate": true/false, "reason": "..."}
Set escalate=true if the task is complex, multi-step, or ambiguous.
"""


class LocalLLMProvider(LLMProvider):
    """Local LLM via llama-cpp-python.

    Usage:
        provider = LocalLLMProvider(model_path="/path/to/model.gguf")
        if provider.is_available():
            result = await provider.classify("open Chrome")
    """

    def __init__(
        self,
        model_path: str = "",
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
        verbose: bool = False,
    ) -> None:
        """Initialize the local LLM provider.

        Args:
            model_path: Path to the GGUF model file.
            n_ctx: Context window size.
            n_gpu_layers: Number of layers to offload to GPU (-1 = all).
            verbose: Enable llama.cpp verbose output.
        """
        self._model_path = model_path
        self._n_ctx = n_ctx
        self._n_gpu_layers = n_gpu_layers
        self._verbose = verbose
        self._model: Any = None
        self._available = False

        if model_path:
            self._load_model()

    def _load_model(self) -> None:
        """Load the local model."""
        try:
            from llama_cpp import Llama  # type: ignore[import-untyped]

            self._model = Llama(
                model_path=self._model_path,
                n_ctx=self._n_ctx,
                n_gpu_layers=self._n_gpu_layers,
                verbose=self._verbose,
            )
            self._available = True
            logger.info(
                "Local LLM loaded: %s (ctx=%d, gpu_layers=%d)",
                self._model_path,
                self._n_ctx,
                self._n_gpu_layers,
            )
        except Exception as e:
            logger.warning("Failed to load local LLM: %s", e)
            self._available = False

    async def classify(self, text: str) -> dict[str, Any]:
        """Fast intent classification — target < 300ms.

        Falls back to a heuristic if the model is not loaded.
        """
        if not self._available or self._model is None:
            return self._heuristic_classify(text)

        try:
            prompt = f"{CLASSIFIER_PROMPT}\n\nUser input: {text}\n\nJSON response:"

            output = self._model(
                prompt,
                max_tokens=150,
                temperature=0.1,
                stop=["\n\n", "```"],
            )

            response_text = output["choices"][0]["text"].strip()

            # Parse JSON response
            # Try to find JSON in the response
            try:
                result = json.loads(response_text)
            except json.JSONDecodeError:
                # Try to extract JSON from the response
                start = response_text.find("{")
                end = response_text.rfind("}") + 1
                if start >= 0 and end > start:
                    result = json.loads(response_text[start:end])
                else:
                    return self._heuristic_classify(text)

            return {
                "intent_category": result.get("intent_category", "unknown"),
                "confidence": float(result.get("confidence", 0.5)),
                "escalate": bool(result.get("escalate", False)),
                "reason": str(result.get("reason", "")),
            }

        except Exception as e:
            logger.warning("Local classification failed, using heuristic: %s", e)
            return self._heuristic_classify(text)

    async def plan(self, task_description: str, context: dict[str, Any]) -> dict[str, Any]:
        """Planning — the local model should NOT do complex planning.

        Returns a minimal response and signals escalation.
        """
        logger.info("Local model asked to plan — this should escalate to Gemini")
        return {
            "steps": [
                {
                    "action": "respond",
                    "target": task_description,
                    "value": "",
                    "expect": "",
                }
            ],
            "note": "Local model — limited planning capability",
        }

    async def reason(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        """Simple reasoning for non-complex tasks."""
        if not self._available or self._model is None:
            return "Local model not available. Please configure a model path."

        try:
            full_prompt = prompt
            if context:
                ctx_str = json.dumps(context, indent=2, default=str)
                full_prompt = f"Context:\n{ctx_str}\n\n{prompt}"

            output = self._model(
                full_prompt,
                max_tokens=500,
                temperature=0.7,
            )
            return output["choices"][0]["text"].strip()
        except Exception as e:
            return f"Local reasoning failed: {e}"

    async def generate(self, prompt: str) -> str:
        """Simple text generation."""
        if not self._available or self._model is None:
            return "Local model not available."

        try:
            output = self._model(prompt, max_tokens=500, temperature=0.7)
            return output["choices"][0]["text"].strip()
        except Exception as e:
            return f"Generation failed: {e}"

    def get_name(self) -> str:
        """Return provider name."""
        return "local-llama-cpp"

    def is_available(self) -> bool:
        """Check if the local model is loaded."""
        return self._available

    def _heuristic_classify(self, text: str) -> dict[str, Any]:
        """Rule-based fallback when model is not available."""
        lower = text.strip().lower()

        if lower == "open" or lower.startswith("open "):
            return {
                "intent_category": "computer_action",
                "confidence": 0.95,
                "escalate": False,
                "reason": "heuristic: app launch pattern",
            }

        screen_phrases = [
            "what's on my screen", "whats on my screen", "what is on my screen",
            "what's this", "describe screen", "read screen",
        ]
        if any(p in lower for p in screen_phrases):
            return {
                "intent_category": "screen_query",
                "confidence": 0.9,
                "escalate": False,
                "reason": "heuristic: screen query pattern",
            }

        if lower in ("quit", "exit", "help", "status"):
            return {
                "intent_category": "system_command",
                "confidence": 1.0,
                "escalate": False,
                "reason": "heuristic: system command",
            }

        return {
            "intent_category": "unknown",
            "confidence": 0.3,
            "escalate": True,
            "reason": "heuristic: unknown intent, needs cloud reasoning",
        }
