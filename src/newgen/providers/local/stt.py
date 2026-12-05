"""Local (offline) Speech-to-Text provider using openai-whisper.

openai-whisper is an optional dependency; ``is_available()`` reports
whether it is importable so callers can fall back gracefully.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import threading

import numpy as np

from newgen.providers.interfaces import STTProvider

logger = logging.getLogger(__name__)


class LocalSTTProvider(STTProvider):
    """Local Speech-to-Text provider using OpenAI Whisper (lazy-loaded)."""

    def __init__(self, model_size: str = "tiny") -> None:
        self.model_size = model_size
        self._model = None
        self._load_lock = threading.Lock()

    def get_name(self) -> str:
        return f"whisper-local:{self.model_size}"

    def is_available(self) -> bool:
        try:
            return importlib.util.find_spec("whisper") is not None
        except (ImportError, ValueError):
            return False

    def _load_model(self):
        with self._load_lock:
            if self._model is None:
                import whisper  # type: ignore[import-not-found]

                logger.info("Loading Whisper model (%s)...", self.model_size)
                # Force CPU for basic compatibility
                self._model = whisper.load_model(self.model_size, device="cpu")
        return self._model

    @staticmethod
    def pcm_to_float32(audio_data: bytes) -> np.ndarray:
        """Convert int16 PCM bytes to float32 samples in [-1, 1]."""
        usable = len(audio_data) - (len(audio_data) % 2)
        samples = np.frombuffer(audio_data[:usable], dtype=np.int16)
        return samples.astype(np.float32) / 32768.0

    def _transcribe_sync(self, audio: np.ndarray, language: str) -> str:
        model = self._load_model()
        logger.info("Transcribing audio locally (%d samples)...", audio.shape[0])
        result = model.transcribe(audio, fp16=False, language=language or None)
        return (result.get("text") or "").strip()

    async def transcribe(self, audio_data: bytes, language: str = "en") -> str:
        """Transcribe raw 16 kHz mono int16 PCM bytes to text."""
        if not audio_data:
            return ""
        if not self.is_available():
            raise RuntimeError("openai-whisper is not installed")
        if audio_data[:4] == b"RIFF":
            audio_data = audio_data[44:]  # strip canonical WAV header
        audio = self.pcm_to_float32(audio_data)
        if audio.size == 0:
            return ""
        return await asyncio.to_thread(self._transcribe_sync, audio, language)
