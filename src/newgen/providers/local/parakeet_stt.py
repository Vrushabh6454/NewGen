"""Local speech-to-text: NVIDIA Parakeet-TDT 0.6B v2 (English) through sherpa-onnx.

Runs on the CPU (int8 ONNX), so it doesn't compete with the local LLM for VRAM:
about 0.1 s of compute per second of speech on a laptop i5, after a ~2 s load.
Install with `python scripts/install_parakeet.py`.

`FallbackSTT` puts it first and keeps a cloud provider (Gemini) as the backup.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from newgen.config.paths import models_dir
from newgen.providers.interfaces import STTProvider

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = models_dir() / "parakeet-tdt-0.6b-v2"
SAMPLE_RATE = 16000


def _model_files(model_dir: Path) -> dict[str, Path] | None:
    """encoder/decoder/joiner/tokens paths (int8 or full precision), or None if missing."""
    files: dict[str, Path] = {}
    for part in ("encoder", "decoder", "joiner"):
        found = next((model_dir / f"{part}{suffix}" for suffix in (".int8.onnx", ".onnx")
                      if (model_dir / f"{part}{suffix}").is_file()), None)
        if found is None:
            return None
        files[part] = found
    tokens = model_dir / "tokens.txt"
    if not tokens.is_file():
        return None
    files["tokens"] = tokens
    return files


def to_float32(audio_data: bytes) -> tuple[np.ndarray, int]:
    """WAV bytes or raw 16 kHz mono int16 PCM → (float32 samples in [-1, 1], sample rate)."""
    if audio_data[:4] == b"RIFF":
        with wave.open(io.BytesIO(audio_data)) as w:
            rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            frames = w.readframes(w.getnframes())
        if width != 2:
            raise ValueError("only 16-bit WAV is supported")
        samples = np.frombuffer(frames, dtype=np.int16)
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
        return samples.astype(np.float32) / 32768.0, rate
    usable = len(audio_data) - len(audio_data) % 2
    return np.frombuffer(audio_data[:usable], dtype=np.int16).astype(np.float32) / 32768.0, SAMPLE_RATE


class ParakeetSTTProvider(STTProvider):
    """English speech-to-text on the CPU."""

    def __init__(self, model_dir: Path | str | None = None, num_threads: int | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.num_threads = num_threads or max(2, min(8, (os.cpu_count() or 4) // 2))
        self._recognizer: Any = None
        self._lock = threading.Lock()
        self.load_seconds: float | None = None

    def get_name(self) -> str:
        return "parakeet-tdt-0.6b-v2"

    def is_available(self) -> bool:
        if _model_files(self.model_dir) is None:
            return False
        try:
            import importlib.util

            return importlib.util.find_spec("sherpa_onnx") is not None
        except (ImportError, ValueError):
            return False

    def preload_in_background(self) -> None:
        """Load the model now (in a thread) so the first voice command doesn't wait ~2 s."""
        if self.is_available():
            threading.Thread(target=self._load, name="parakeet-load", daemon=True).start()

    def _load(self) -> Any:
        with self._lock:
            if self._recognizer is None:
                import sherpa_onnx  # type: ignore[import-not-found]

                files = _model_files(self.model_dir)
                if files is None:
                    raise RuntimeError(f"Parakeet model not found in {self.model_dir}")
                t0 = time.monotonic()
                self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=str(files["encoder"]), decoder=str(files["decoder"]), joiner=str(files["joiner"]),
                    tokens=str(files["tokens"]), num_threads=self.num_threads, model_type="nemo_transducer",
                    decoding_method="greedy_search",
                )
                self.load_seconds = round(time.monotonic() - t0, 1)
                logger.info("Parakeet speech-to-text loaded in %.1fs", self.load_seconds)
        return self._recognizer

    def _transcribe_sync(self, samples: np.ndarray, rate: int) -> str:
        recognizer = self._load()
        stream = recognizer.create_stream()
        stream.accept_waveform(rate, samples)
        recognizer.decode_stream(stream)
        return str(stream.result.text or "").strip()

    async def transcribe(self, audio_data: bytes, language: str = "en") -> str:
        if not audio_data:
            return ""
        samples, rate = to_float32(audio_data)
        if samples.size < rate // 10:  # under 0.1 s: nothing to hear
            return ""
        t0 = time.monotonic()
        text = await asyncio.to_thread(self._transcribe_sync, samples, rate)
        logger.info("Parakeet: %.1fs of audio in %.2fs", samples.size / rate, time.monotonic() - t0)
        return text


class FallbackSTT(STTProvider):
    """Try the primary provider; if it's unavailable or fails, use the fallback."""

    def __init__(self, primary: STTProvider, fallback: STTProvider | None = None) -> None:
        self.primary = primary
        self.fallback = fallback

    def get_name(self) -> str:
        return self.primary.get_name() + (f" (fallback: {self.fallback.get_name()})" if self.fallback else "")

    def is_available(self) -> bool:
        return self.primary.is_available() or bool(self.fallback and self.fallback.is_available())

    async def transcribe(self, audio_data: bytes, language: str = "en") -> str:
        if self.primary.is_available():
            try:
                return await self.primary.transcribe(audio_data, language)
            except Exception as e:
                if self.fallback is None:
                    raise
                logger.warning("%s failed (%s); using %s", self.primary.get_name(), e, self.fallback.get_name())
        if self.fallback is None:
            raise RuntimeError(f"{self.primary.get_name()} is not available")
        return await self.fallback.transcribe(audio_data, language)
