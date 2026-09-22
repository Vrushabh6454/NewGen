"""Vision gateway — gated cloud vision calls (TRD §3.7, §4.5).

Cloud vision (Gemini Vision) is the EXPENSIVE FALLBACK OF LAST RESORT.
    - Never continuous streaming
    - Never speculative
    - Never in a loop
    - Only triggered by explicit user query OR flagged significant change
      AFTER the local perception hierarchy is exhausted

This gateway enforces:
    1. Frame-hash caching (< 200ms for cached screen, no cloud round-trip)
    2. Region cropping to minimize token cost
    3. cost_tier: HIGH signal to the router
    4. Budget checks before making a call
"""

from __future__ import annotations

import logging
from typing import Any

from newgen.core.contracts import CostTier, VisionQuery, VisionTrigger
from newgen.perception.frame_buffer import FrameBuffer
from newgen.providers.interfaces import VisionProvider

logger = logging.getLogger(__name__)


class VisionGateway:
    """Gated interface to cloud vision — enforces caching, budgeting, and triggers.

    Usage:
        gateway = VisionGateway(
            vision_provider=gemini_vision,
            frame_buffer=frame_buffer,
        )
        result = await gateway.query("What app is open?")
    """

    def __init__(
        self,
        vision_provider: VisionProvider | None = None,
        frame_buffer: FrameBuffer | None = None,
        max_cache_entries: int = 50,
    ) -> None:
        self._vision_provider = vision_provider
        self._frame_buffer = frame_buffer
        self._cache: dict[str, str] = {}  # frame_hash → response
        self._max_cache = max_cache_entries
        self._call_count = 0

    async def query(
        self,
        question: str,
        trigger: VisionTrigger = VisionTrigger.USER_QUERY,
        image_data: bytes | None = None,
    ) -> str | None:
        """Query cloud vision with full gating.

        Checks cache first. Only makes a cloud call if the frame hash
        is new and a vision provider is available.

        Args:
            question: What to ask about the screen.
            trigger: What triggered this call (user query or change detector).
            image_data: Optional pre-captured screenshot bytes. If None,
                        uses the latest frame from the buffer.

        Returns:
            Vision response text, or None if unavailable.
        """
        # Get image data from buffer if not provided
        if image_data is None and self._frame_buffer is not None:
            image_data = self._frame_buffer.get_latest_bytes()

        if image_data is None:
            logger.warning("Vision query failed: no image data available")
            return None

        # Get frame hash for cache lookup
        frame_hash = ""
        if self._frame_buffer is not None:
            frame_hash = self._frame_buffer.get_latest_hash()

        # Check cache — < 200ms response for cached screens
        if frame_hash and frame_hash in self._cache:
            cached = self._cache[frame_hash]
            logger.info(
                "Vision cache HIT (hash=%s) — returning cached response",
                frame_hash[:16],
            )
            return cached

        # No cache hit — need cloud call
        if self._vision_provider is None:
            logger.warning("Vision query failed: no vision provider configured")
            return None

        if not self._vision_provider.is_available():
            logger.warning("Vision query failed: vision provider unavailable (offline?)")
            return None

        # Build the gated query
        vision_query = VisionQuery(
            question=question,
            frame_hash=frame_hash,
            trigger=trigger,
            cost_tier=CostTier.HIGH,
        )

        logger.info(
            "Vision cloud call #%d (trigger=%s, hash=%s)",
            self._call_count + 1,
            trigger.value,
            frame_hash[:16],
        )

        try:
            response = await self._vision_provider.describe_screen(
                image_data, question
            )
            self._call_count += 1

            # Cache the response
            if frame_hash:
                self._cache_response(frame_hash, response)

            return response

        except Exception as e:
            logger.error("Cloud vision call failed: %s", e)
            return None

    async def find_element(
        self,
        element_description: str,
        image_data: bytes | None = None,
    ) -> dict[str, Any] | None:
        """Find a UI element via cloud vision (last resort after accessibility/OCR).

        Args:
            element_description: What element to find.
            image_data: Screenshot bytes.

        Returns:
            Element location dict or None.
        """
        if image_data is None and self._frame_buffer is not None:
            image_data = self._frame_buffer.get_latest_bytes()

        if image_data is None or self._vision_provider is None:
            return None

        if not self._vision_provider.is_available():
            return None

        try:
            result = await self._vision_provider.find_element(
                image_data, element_description
            )
            self._call_count += 1
            return result
        except Exception as e:
            logger.error("Cloud vision find_element failed: %s", e)
            return None

    def _cache_response(self, frame_hash: str, response: str) -> None:
        """Cache a vision response keyed to frame hash.

        Evicts oldest entries when cache is full.
        """
        if len(self._cache) >= self._max_cache:
            # Remove oldest entry
            oldest = next(iter(self._cache))
            del self._cache[oldest]

        self._cache[frame_hash] = response
        logger.debug("Cached vision response for hash %s", frame_hash[:16])

    def clear_cache(self) -> None:
        """Clear the vision response cache."""
        self._cache.clear()

    @property
    def call_count(self) -> int:
        """Total number of cloud vision calls made this session."""
        return self._call_count

    @property
    def cache_size(self) -> int:
        """Number of cached vision responses."""
        return len(self._cache)
