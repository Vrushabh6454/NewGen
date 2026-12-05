"""Element grounding — turn "the Save button" into screen coordinates.

Walks the perception hierarchy (TRD §6) cheapest-first and stops at the first
source that produces a usable rectangle:

    1. Accessibility tree   (free, structural, instant)
    2. OCR on a screenshot   (local, ~hundreds of ms)
    3. Cloud vision          (expensive last resort, only if a gateway is wired)

Every stage is guarded: an exception or a miss simply moves on to the next one,
and the winning source is logged so the audit trail says *how* a target was found.
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

logger = logging.getLogger(__name__)

# Filler words that describe the *kind* of element, not its text. "the Save
# button" is labelled "Save" on screen, so OCR gets a second try without them.
DESCRIPTION_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "this", "that",
        "button", "btn", "field", "textbox", "input", "box",
        "link", "menu", "icon", "tab", "option", "item", "entry",
        "label", "checkbox", "toggle", "dropdown", "control",
        "on", "in", "at", "of", "to", "click", "press",
    }
)

SOURCE_ACCESSIBILITY = "accessibility"
SOURCE_OCR = "ocr"
SOURCE_VISION = "vision"


@dataclass(frozen=True)
class Target:
    """A grounded on-screen rectangle (physical pixels) plus where it came from."""

    x: int
    y: int
    w: int
    h: int
    label: str = ""
    source: str = SOURCE_ACCESSIBILITY  # "accessibility" | "ocr" | "vision"
    confidence: float = 1.0

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly form (what TARGET_HIGHLIGHT events carry)."""
        return asdict(self)


def strip_description_words(description: str) -> str:
    """Drop filler words ("the", "button", ...) so "the Save button" -> "save".

    Returns "" if nothing is left, so callers can skip the retry.
    """
    words = re.findall(r"[\w'&+-]+", (description or "").lower())
    kept = [w for w in words if w not in DESCRIPTION_STOP_WORDS]
    return " ".join(kept)


def target_from_element(element: Any, confidence: float = 0.9) -> Target | None:
    """Build a Target from an accessibility UIElement; None when it has no bounds."""
    bounds = tuple(getattr(element, "bounds", (0, 0, 0, 0)) or (0, 0, 0, 0))
    if len(bounds) != 4 or bounds == (0, 0, 0, 0):
        return None
    x, y, w, h = (int(v) for v in bounds)
    if w <= 0 or h <= 0:
        return None
    label = str(getattr(element, "name", "") or "") or str(getattr(element, "role", "") or "")
    return Target(x, y, w, h, label=label, source=SOURCE_ACCESSIBILITY, confidence=confidence)


class Grounder:
    """Resolve a natural-language element description to a :class:`Target`.

    Args:
        accessibility: object with ``find_element(description) -> UIElement | None``.
        ocr: optional object with ``find_text(query, image) -> OCRResult | None``
            (and an optional ``is_available`` attribute).
        vision_gateway: optional object with
            ``async find_element(description, image_data) -> dict | None``.
        screenshot_fn: zero-arg callable returning PNG bytes (or None). Needed
            for the OCR stage; also handed to the vision stage when present.
    """

    def __init__(
        self,
        accessibility: Any,
        ocr: Any | None = None,
        vision_gateway: Any | None = None,
        screenshot_fn: Callable[[], bytes | None] | None = None,
    ) -> None:
        self._accessibility = accessibility
        self._ocr = ocr
        self._vision = vision_gateway
        self._screenshot_fn = screenshot_fn
        self.last_source: str | None = None

    # ------------------------------------------------------------------ public

    async def find(self, description: str) -> Target | None:
        """Ground ``description`` via accessibility -> OCR -> vision."""
        description = (description or "").strip()
        self.last_source = None
        if not description:
            return None

        target = self.find_accessibility(description)
        if target is None:
            target = await self._via_ocr(description)
        if target is None:
            target = await self._via_vision(description)

        if target is None:
            logger.info("Grounding miss for '%s' (all sources exhausted)", description)
            return None

        self.last_source = target.source
        logger.info(
            "Grounded '%s' via %s at %s (%dx%d, conf=%.2f)",
            description, target.source, target.center, target.w, target.h, target.confidence,
        )
        return target

    def find_sync(self, description: str) -> Target | None:
        """Synchronous helper.

        With no running event loop in this thread the full async path runs on a
        fresh loop. Inside a running loop (the kernel's sync ``click()`` path)
        we must not block it, so only the instant accessibility stage is used.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.find(description))
        logger.debug("find_sync inside a running loop — accessibility stage only")
        target = self.find_accessibility(description)
        self.last_source = target.source if target else None
        return target

    def find_accessibility(self, description: str) -> Target | None:
        """Stage 1 (sync, instant): the UI Automation tree."""
        if self._accessibility is None:
            return None
        try:
            element = self._accessibility.find_element(description)
        except Exception as e:  # noqa: BLE001 — any failure just means "next stage"
            logger.warning("Accessibility grounding failed for '%s': %s", description, e)
            return None
        if element is None:
            return None
        return target_from_element(element, confidence=self._accessibility_confidence(element, description))

    # ---------------------------------------------------------------- stages

    async def _via_ocr(self, description: str) -> Target | None:
        """Stage 2: OCR a fresh screenshot, trying the raw and stripped description."""
        if self._ocr is None or self._screenshot_fn is None:
            return None
        if getattr(self._ocr, "is_available", True) is False:
            return None

        png = await self._screenshot()
        if not png:
            return None
        try:
            from PIL import Image

            image = await asyncio.to_thread(lambda: Image.open(io.BytesIO(png)).convert("RGB"))
        except Exception as e:  # noqa: BLE001
            logger.warning("OCR grounding: could not decode screenshot: %s", e)
            return None

        for query in self._ocr_queries(description):
            try:
                hit = await asyncio.to_thread(self._ocr.find_text, query, image)
            except Exception as e:  # noqa: BLE001
                logger.warning("OCR grounding failed for '%s': %s", query, e)
                continue
            if hit is None:
                continue
            bounds = tuple(getattr(hit, "bounds", ()) or ())
            if len(bounds) != 4 or bounds[2] <= 0 or bounds[3] <= 0:
                continue
            x, y, w, h = (int(v) for v in bounds)
            return Target(
                x, y, w, h,
                label=str(getattr(hit, "text", "") or query),
                source=SOURCE_OCR,
                confidence=float(getattr(hit, "confidence", 0.5) or 0.0),
            )
        return None

    async def _via_vision(self, description: str) -> Target | None:
        """Stage 3: cloud vision (only when a gateway is wired; it does its own gating)."""
        if self._vision is None:
            return None
        png = await self._screenshot() if self._screenshot_fn is not None else None
        try:
            result = await self._vision.find_element(description, png)
        except Exception as e:  # noqa: BLE001
            logger.warning("Vision grounding failed for '%s': %s", description, e)
            return None
        if not isinstance(result, dict) or result.get("found") is False:
            return None
        try:
            x, y = int(result["x"]), int(result["y"])
        except (KeyError, TypeError, ValueError):
            return None
        w = int(result.get("width") or result.get("w") or 0)
        h = int(result.get("height") or result.get("h") or 0)
        if w < 0 or h < 0:
            return None
        conf = result.get("confidence", 0.5)
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = 0.5
        return Target(
            x, y, w, h,
            label=str(result.get("label") or description),
            source=SOURCE_VISION,
            confidence=conf,
        )

    # --------------------------------------------------------------- helpers

    async def _screenshot(self) -> bytes | None:
        if self._screenshot_fn is None:
            return None
        try:
            return await asyncio.to_thread(self._screenshot_fn)
        except Exception as e:  # noqa: BLE001
            logger.warning("Screenshot for grounding failed: %s", e)
            return None

    @staticmethod
    def _ocr_queries(description: str) -> list[str]:
        queries = [description.strip()]
        stripped = strip_description_words(description)
        if stripped and stripped.lower() != description.strip().lower():
            queries.append(stripped)
        return [q for q in queries if q]

    def _accessibility_confidence(self, element: Any, description: str) -> float:
        """Best-effort score from the accessibility matcher (0.6-1.0), else 0.9."""
        scorer = getattr(self._accessibility, "_match_score", None)
        if not callable(scorer):
            return 0.9
        try:
            score = float(scorer(element, description.lower()))
        except Exception:  # noqa: BLE001
            return 0.9
        return max(0.6, min(1.0, score))
