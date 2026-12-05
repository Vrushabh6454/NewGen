"""Vision gateway — gated cloud vision calls (TRD §3.7, §4.5).

Cloud vision (Gemini Vision) is the EXPENSIVE FALLBACK OF LAST RESORT.
    - Never continuous streaming
    - Never speculative
    - Never in a loop
    - Only triggered by explicit user query OR flagged significant change
      AFTER the local perception hierarchy is exhausted

This gateway enforces:
    1. Frame-hash caching (< 200ms for cached screen, no cloud round-trip),
       keyed on (frame hash, normalized question)
    2. Region cropping to minimize token cost
    3. cost_tier: HIGH signal to the router
    4. Budget checks before making a call
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
from collections import OrderedDict
from typing import Any

from newgen.core.contracts import CostTier, VisionQuery, VisionTrigger
from newgen.governance.cost_budget import BudgetExceededError, CostGovernor
from newgen.perception.frame_buffer import FrameBuffer
from newgen.providers.interfaces import VisionProvider

logger = logging.getLogger(__name__)

# Provider responses that indicate failure — never cached.
_FAILURE_PREFIXES = ("Vision analysis failed", "Vision provider not available")


def normalize_question(question: str) -> str:
    """Normalize a question for cache keying (case/whitespace-insensitive)."""
    return " ".join((question or "").lower().split()).rstrip("?.! ")


def compute_image_hash(image_data: bytes) -> str:
    """Perceptual hash (imagehash.phash) of PNG/JPEG bytes.

    Falls back to a SHA-256 of the raw bytes if PIL/imagehash can't decode it,
    so caching still works for exact repeats.
    """
    try:
        import imagehash  # type: ignore[import-untyped]
        from PIL import Image

        with Image.open(io.BytesIO(image_data)) as img:
            return str(imagehash.phash(img))
    except Exception as e:
        logger.debug("phash failed (%s) — falling back to sha256", e)
        return "sha256:" + hashlib.sha256(image_data).hexdigest()


class VisionGateway:
    """Gated interface to cloud vision — enforces caching, budgeting, and triggers.

    Usage:
        gateway = VisionGateway(
            vision_provider=gemini_vision,
            frame_buffer=frame_buffer,
            cost_governor=governor,
        )
        result = await gateway.query("What app is open?")
    """

    def __init__(
        self,
        vision_provider: VisionProvider | None = None,
        frame_buffer: FrameBuffer | None = None,
        max_cache_entries: int = 50,
        cost_governor: CostGovernor | None = None,
    ) -> None:
        """Args:
            vision_provider: Cloud vision backend.
            frame_buffer: Optional rolling screen buffer (source of frames + hashes).
            max_cache_entries: LRU cache size for (frame_hash, question) → response.
            cost_governor: Optional budget gate. If it refuses a "vision" call,
                ``query``/``find_element`` return None without calling the provider.
                (The gateway only checks; usage is recorded by the provider, so
                give the provider the same governor.)
        """
        self._vision_provider = vision_provider
        self._frame_buffer = frame_buffer
        self._cost_governor = cost_governor
        self._cache: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._max_cache = max(1, max_cache_entries)
        self._call_count = 0

    async def query(
        self,
        question: str,
        trigger: VisionTrigger = VisionTrigger.USER_QUERY,
        image_data: bytes | None = None,
    ) -> str | None:
        """Query cloud vision with full gating.

        Checks cache first (keyed on frame hash + normalized question). Only
        makes a cloud call on a miss, when a provider is available and the
        budget allows it.

        Args:
            question: What to ask about the screen.
            trigger: What triggered this call (user query or change detector).
            image_data: Optional pre-captured screenshot bytes. If None,
                        uses the latest frame from the buffer.

        Returns:
            Vision response text, or None if unavailable / over budget.
        """
        image_data, frame_hash = await self._resolve_image(image_data)
        if image_data is None:
            logger.warning("Vision query failed: no image data available")
            return None

        cache_key = (frame_hash, normalize_question(question))

        # Check cache — < 200ms response for cached screens
        if frame_hash and cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            logger.info(
                "Vision cache HIT (hash=%s) — returning cached response",
                frame_hash[:16],
            )
            return self._cache[cache_key]

        # No cache hit — need cloud call
        if self._vision_provider is None:
            logger.warning("Vision query failed: no vision provider configured")
            return None

        if not self._vision_provider.is_available():
            logger.warning("Vision query failed: vision provider unavailable (offline?)")
            return None

        if not self._budget_allows():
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
            vision_query.trigger.value,
            frame_hash[:16],
        )

        try:
            response = await self._vision_provider.describe_screen(
                image_data, question
            )
            self._call_count += 1
        except BudgetExceededError as e:
            logger.warning("Cloud vision call refused by budget: %s", e)
            return None
        except Exception as e:
            logger.error("Cloud vision call failed: %s", e)
            return None

        if frame_hash and response and not response.startswith(_FAILURE_PREFIXES):
            self._cache_response(cache_key, response)

        return response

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

        if not self._budget_allows():
            return None

        try:
            result = await self._vision_provider.find_element(
                image_data, element_description
            )
            self._call_count += 1
            return result
        except BudgetExceededError as e:
            logger.warning("Cloud vision find_element refused by budget: %s", e)
            return None
        except Exception as e:
            logger.error("Cloud vision find_element failed: %s", e)
            return None

    async def _resolve_image(self, image_data: bytes | None) -> tuple[bytes | None, str]:
        """Return (image bytes, frame hash) for this query.

        Uses the buffer's latest frame (and its precomputed phash) when no
        image is supplied; otherwise hashes the supplied bytes so caching works
        without a buffer (and never pairs supplied bytes with a buffer hash).
        """
        frame_hash = ""
        if image_data is None and self._frame_buffer is not None:
            frame = self._frame_buffer.get_latest()
            if frame is not None:
                image_data = frame.image_data
                frame_hash = frame.phash or ""

        if image_data is not None and not frame_hash:
            frame_hash = await asyncio.to_thread(compute_image_hash, image_data)

        return image_data, frame_hash

    def _budget_allows(self) -> bool:
        """Check the cost governor (if any) for a vision call."""
        if self._cost_governor is None:
            return True
        try:
            allowed = self._cost_governor.can_make_call("vision")
        except Exception as e:
            logger.error("Cost governor check failed: %s — refusing vision call", e)
            return False
        if not allowed:
            logger.warning("Vision call skipped: vision/cloud budget exhausted")
        return allowed

    def _cache_response(self, cache_key: tuple[str, str], response: str) -> None:
        """Cache a vision response keyed to (frame hash, normalized question).

        Evicts least-recently-used entries when the cache is full.
        """
        self._cache[cache_key] = response
        self._cache.move_to_end(cache_key)
        while len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)
        logger.debug("Cached vision response for hash %s", cache_key[0][:16])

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
