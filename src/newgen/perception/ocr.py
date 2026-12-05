"""OCR perception — second source in the perception hierarchy (TRD §6).

Hierarchy: Accessibility Tree → **OCR** → Screenshot → Gemini Vision

Used when the accessibility tree is insufficient (e.g., apps that render
text as images, custom-drawn UIs without proper UIA support). Still local,
still cheap — no cloud call needed.

Uses Tesseract OCR via pytesseract.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    """A single OCR detection result."""

    text: str
    confidence: float       # 0.0 - 1.0
    bounds: tuple[int, int, int, int]  # (x, y, width, height)

    @property
    def center(self) -> tuple[int, int]:
        """Center point of the detected text region."""
        x, y, w, h = self.bounds
        return (x + w // 2, y + h // 2)


class OCRPerception:
    """Local OCR using Tesseract.

    Usage:
        ocr = OCRPerception()
        if ocr.is_available:
            results = ocr.extract_text(screenshot_image)
            element = ocr.find_text("Save", screenshot_image)
    """

    def __init__(self) -> None:
        self._available = False
        self._check_availability()

    def _check_availability(self) -> None:
        """Check if Tesseract is installed and accessible."""
        try:
            import pytesseract  # type: ignore[import-untyped]

            # The Windows installer doesn't add Tesseract to PATH: look in the usual places too.
            import os
            import shutil

            if not shutil.which("tesseract"):
                for candidate in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                                  r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                                  os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")):
                    if os.path.exists(candidate):
                        pytesseract.pytesseract.tesseract_cmd = candidate
                        break
            # Quick check — get Tesseract version
            pytesseract.get_tesseract_version()
            self._available = True
            logger.info("Tesseract OCR available")
        except Exception as e:
            logger.warning("Tesseract OCR not available: %s", e)
            self._available = False

    @property
    def is_available(self) -> bool:
        """Whether Tesseract OCR is installed and accessible."""
        return self._available

    def extract_text(self, image: Image.Image) -> str:
        """Extract all text from an image.

        Args:
            image: PIL Image (screenshot or region).

        Returns:
            Extracted text as a single string.
        """
        if not self._available:
            return ""

        try:
            import pytesseract  # type: ignore[import-untyped]

            text: str = pytesseract.image_to_string(image)
            return text.strip()
        except Exception as e:
            logger.error("OCR text extraction failed: %s", e)
            return ""

    def extract_with_boxes(self, image: Image.Image) -> list[OCRResult]:
        """Extract text with bounding box positions.

        Returns individual text detections with their locations,
        useful for finding specific text on screen.

        Args:
            image: PIL Image (screenshot or region).

        Returns:
            List of OCRResult with text, confidence, and bounds.
        """
        if not self._available:
            return []

        try:
            import pytesseract  # type: ignore[import-untyped]

            data = pytesseract.image_to_data(
                image, output_type=pytesseract.Output.DICT
            )

            results: list[OCRResult] = []
            n_boxes = len(data["text"])

            for i in range(n_boxes):
                text = str(data["text"][i]).strip()
                conf = float(data["conf"][i])

                # Skip empty text and low-confidence detections
                if not text or conf < 0:
                    continue

                results.append(
                    OCRResult(
                        text=text,
                        confidence=conf / 100.0,  # Normalize to 0-1
                        bounds=(
                            int(data["left"][i]),
                            int(data["top"][i]),
                            int(data["width"][i]),
                            int(data["height"][i]),
                        ),
                    )
                )

            return results
        except Exception as e:
            logger.error("OCR box extraction failed: %s", e)
            return []

    def find_text(
        self,
        query: str,
        image: Image.Image,
        min_confidence: float = 0.5,
    ) -> OCRResult | None:
        """Find a specific text string on screen.

        Args:
            query: Text to search for (case-insensitive).
            image: Screenshot image.
            min_confidence: Minimum OCR confidence threshold.

        Returns:
            Best matching OCRResult, or None if not found.
        """
        results = self.extract_with_boxes(image)
        query_lower = query.lower()

        # First try exact match
        for r in results:
            if r.text.lower() == query_lower and r.confidence >= min_confidence:
                return r

        # Then try contains
        for r in results:
            if query_lower in r.text.lower() and r.confidence >= min_confidence:
                return r

        # Try combining adjacent words
        # (OCR often splits words into separate detections)
        if len(query.split()) > 1:
            combined = self._try_combine_words(results, query_lower, min_confidence)
            if combined:
                return combined

        return None

    def _try_combine_words(
        self,
        results: list[OCRResult],
        query: str,
        min_confidence: float,
    ) -> OCRResult | None:
        """Try to find multi-word text by combining adjacent detections."""
        if not results:
            return None

        # Concatenate all detected text and see if the query appears
        all_text = " ".join(r.text for r in results if r.confidence >= min_confidence)
        if query not in all_text.lower():
            return None

        # Find the region spanning the matching words
        query_words = query.split()
        for i in range(len(results) - len(query_words) + 1):
            window = results[i : i + len(query_words)]
            window_text = " ".join(r.text.lower() for r in window)

            if query in window_text:
                # Combine bounding boxes
                min_x = min(r.bounds[0] for r in window)
                min_y = min(r.bounds[1] for r in window)
                max_x = max(r.bounds[0] + r.bounds[2] for r in window)
                max_y = max(r.bounds[1] + r.bounds[3] for r in window)
                avg_conf = sum(r.confidence for r in window) / len(window)

                return OCRResult(
                    text=query,
                    confidence=avg_conf,
                    bounds=(min_x, min_y, max_x - min_x, max_y - min_y),
                )

        return None
