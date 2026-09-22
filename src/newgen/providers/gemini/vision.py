"""Gemini Vision provider — expensive cloud vision fallback (TRD §6).

This is the LAST RESORT in the perception hierarchy:
    Accessibility Tree → OCR → Screenshot → **Gemini Vision**

Only called when:
    - The local perception hierarchy is exhausted
    - Explicitly triggered by user query or flagged change
    - Budget allows it (vision calls have a separate frequency ceiling)

Never called:
    - Speculatively
    - In a continuous loop
    - As a default per-perception-cycle call
"""

from __future__ import annotations

import logging
from typing import Any

from newgen.providers.interfaces import VisionProvider

logger = logging.getLogger(__name__)


class GeminiVisionProvider(VisionProvider):
    """Gemini Vision API provider.

    Usage:
        provider = GeminiVisionProvider(api_key="...", model="gemini-2.5-flash")
        description = await provider.describe_screen(screenshot_bytes, "What app is open?")
    """

    def __init__(
        self,
        api_key: str = "",
        model: str = "gemini-2.5-flash",
    ) -> None:
        """Initialize Gemini Vision provider.

        Args:
            api_key: Gemini API key.
            model: Model name — configurable.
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
            logger.info("Gemini Vision provider initialized (model=%s)", self._model_name)
        except Exception as e:
            logger.warning("Failed to initialize Gemini Vision: %s", e)
            self._available = False

    async def describe_screen(
        self, image_data: bytes, question: str | None = None
    ) -> str:
        """Describe what's visible on screen using Gemini Vision.

        This is an EXPENSIVE call — only used as last resort.
        """
        if not self._available or self._client is None:
            return "Vision provider not available."

        try:
            from google.genai import types  # type: ignore[import-untyped]

            prompt = question or "Describe what you see on this screen in detail."
            prompt = f"You are looking at a screenshot of a computer screen. {prompt}"

            image_part = types.Part.from_bytes(data=image_data, mime_type="image/png")

            response = self._client.models.generate_content(
                model=self._model_name,
                contents=[prompt, image_part],
            )
            return response.text.strip()
        except Exception as e:
            logger.error("Gemini Vision describe_screen failed: %s", e)
            return f"Vision analysis failed: {e}"

    async def find_element(
        self, image_data: bytes, element_description: str
    ) -> dict[str, Any] | None:
        """Find a UI element by description using Gemini Vision.

        Returns approximate coordinates — used as last resort when
        accessibility tree and OCR both fail.
        """
        if not self._available or self._client is None:
            return None

        try:
            from google.genai import types  # type: ignore[import-untyped]

            prompt = (
                f"Find the UI element described as '{element_description}' in this screenshot. "
                f"Return its approximate location as JSON: "
                f'{{"x": <center_x>, "y": <center_y>, "width": <w>, "height": <h>, "confidence": 0.0-1.0}}'
                f" If not found, return null."
            )

            image_part = types.Part.from_bytes(data=image_data, mime_type="image/png")

            response = self._client.models.generate_content(
                model=self._model_name,
                contents=[prompt, image_part],
            )

            import json

            result_text = response.text.strip()
            if "null" in result_text.lower():
                return None

            start = result_text.find("{")
            end = result_text.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(result_text[start:end])

            return None
        except Exception as e:
            logger.error("Gemini Vision find_element failed: %s", e)
            return None

    async def answer_query(
        self, image_data: bytes, query: str
    ) -> str:
        """Answer a specific question about screen content."""
        return await self.describe_screen(image_data, query)

    def get_name(self) -> str:
        """Return provider name."""
        return f"gemini-vision-{self._model_name}"

    def is_available(self) -> bool:
        """Check availability."""
        return self._available
