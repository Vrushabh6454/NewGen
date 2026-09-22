"""Frame buffer — continuous local screen capture with change detection (TRD §3.7).

A short rolling buffer of recent screen frames so on-demand vision queries
have zero capture latency. The buffer is LOCAL ONLY — frames never leave
the machine unless explicitly gated through vision_gateway.

Change detection uses perceptual image hashing to flag significant
screen changes without sending anything to the cloud.
"""

from __future__ import annotations

import io
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class Frame:
    """A single captured screen frame."""

    image_data: bytes              # PNG bytes
    phash: str = ""                # Perceptual hash string
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def age_seconds(self) -> float:
        """How old this frame is in seconds."""
        return (datetime.now(timezone.utc) - self.timestamp).total_seconds()


class FrameBuffer:
    """Rolling buffer of recent screen frames with change detection.

    Captures frames at a configurable interval, stores them locally,
    and detects significant screen changes via perceptual hashing.

    Usage:
        buffer = FrameBuffer(max_frames=30, capture_interval=1.0)
        buffer.start()
        frame = buffer.get_latest()
        changed = buffer.has_significant_change()
        buffer.stop()
    """

    def __init__(
        self,
        max_frames: int = 30,
        capture_interval: float = 1.0,
        change_threshold: int = 10,
    ) -> None:
        """Initialize the frame buffer.

        Args:
            max_frames: Maximum frames to keep in the ring buffer.
            capture_interval: Seconds between captures.
            change_threshold: Hamming distance threshold for "significant change".
        """
        self._max_frames = max_frames
        self._capture_interval = capture_interval
        self._change_threshold = change_threshold
        self._frames: deque[Frame] = deque(maxlen=max_frames)
        self._running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_phash: str = ""

    def start(self) -> None:
        """Start the background capture loop."""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="frame-buffer"
        )
        self._thread.start()
        logger.info(
            "Frame buffer started (interval=%.1fs, max_frames=%d)",
            self._capture_interval,
            self._max_frames,
        )

    def stop(self) -> None:
        """Stop the background capture loop."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        logger.info("Frame buffer stopped")

    def get_latest(self) -> Frame | None:
        """Get the most recent frame (zero capture latency for vision queries).

        Returns:
            The latest Frame, or None if buffer is empty.
        """
        with self._lock:
            return self._frames[-1] if self._frames else None

    def get_latest_image(self) -> Image.Image | None:
        """Get the most recent frame as a PIL Image."""
        frame = self.get_latest()
        if frame is None:
            return None
        return Image.open(io.BytesIO(frame.image_data))

    def get_latest_bytes(self) -> bytes | None:
        """Get the most recent frame as PNG bytes."""
        frame = self.get_latest()
        return frame.image_data if frame else None

    def get_latest_hash(self) -> str:
        """Get the perceptual hash of the latest frame (for cache lookup)."""
        frame = self.get_latest()
        return frame.phash if frame else ""

    def has_significant_change(self) -> bool:
        """Check if the screen has changed significantly since the last check.

        Uses perceptual image hashing — a cheap local operation.
        Does NOT trigger a cloud call.
        """
        with self._lock:
            if len(self._frames) < 2:
                return False

            current = self._frames[-1]
            previous = self._frames[-2]

            if not current.phash or not previous.phash:
                return False

            distance = self._hamming_distance(current.phash, previous.phash)
            return distance > self._change_threshold

    def capture_now(self) -> Frame | None:
        """Capture a frame immediately (bypasses the interval timer).

        Returns:
            The captured Frame, or None on failure.
        """
        return self._capture_frame()

    @property
    def frame_count(self) -> int:
        """Number of frames currently in the buffer."""
        return len(self._frames)

    @property
    def is_running(self) -> bool:
        """Whether the capture loop is active."""
        return self._running

    def _capture_loop(self) -> None:
        """Background capture loop — runs in a daemon thread."""
        while self._running:
            self._capture_frame()
            time.sleep(self._capture_interval)

    def _capture_frame(self) -> Frame | None:
        """Capture a single frame and add to the buffer."""
        try:
            import mss  # type: ignore[import-untyped]

            with mss.mss() as sct:
                monitor = sct.monitors[1]  # Primary monitor
                screenshot = sct.grab(monitor)

                img = Image.frombytes(
                    "RGB", screenshot.size, screenshot.bgra, "raw", "BGRX"
                )

                # Convert to PNG bytes
                buffer = io.BytesIO()
                img.save(buffer, format="PNG")
                png_data = buffer.getvalue()

                # Compute perceptual hash for change detection
                phash = self._compute_phash(img)

                frame = Frame(image_data=png_data, phash=phash)

                with self._lock:
                    self._frames.append(frame)

                return frame

        except Exception as e:
            logger.debug("Frame capture failed: %s", e)
            return None

    def _compute_phash(self, image: Image.Image) -> str:
        """Compute perceptual hash of an image for change detection + caching."""
        try:
            import imagehash  # type: ignore[import-untyped]

            return str(imagehash.phash(image))
        except Exception:
            return ""

    @staticmethod
    def _hamming_distance(hash1: str, hash2: str) -> int:
        """Compute Hamming distance between two hex hash strings."""
        try:
            import imagehash  # type: ignore[import-untyped]

            h1 = imagehash.hex_to_hash(hash1)
            h2 = imagehash.hex_to_hash(hash2)
            return int(h1 - h2)
        except Exception:
            return 0
