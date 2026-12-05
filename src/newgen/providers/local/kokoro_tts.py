"""Kokoro-82M text-to-speech on the CPU via sherpa-onnx.

Far more natural than the Piper "low" voice it replaces (24 kHz, expressive prosody),
and fast enough for live replies on a laptop CPU: ~0.3x real time with 4 threads, so a
short sentence is ready in ~0.3 s. Install with `python scripts/install_voice_models.py`.

`KokoroVoice` mimics the small part of Piper's PiperVoice that AudioManager uses
(`config.sample_rate` and `synthesize(text)` yielding chunks with `audio_int16_bytes`),
so the two engines are interchangeable.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from newgen.config.paths import models_dir

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = models_dir() / "kokoro-multi-lang-v1_0"
DEFAULT_VOICE = "af_heart"

# English voices of Kokoro v1.0 (speaker ids in voices.bin). a = American, b = British; f/m = female/male.
VOICES: dict[str, int] = {
    "af_alloy": 0, "af_aoede": 1, "af_bella": 2, "af_heart": 3, "af_jessica": 4, "af_kore": 5,
    "af_nicole": 6, "af_nova": 7, "af_river": 8, "af_sarah": 9, "af_sky": 10,
    "am_adam": 11, "am_echo": 12, "am_eric": 13, "am_fenrir": 14, "am_liam": 15, "am_michael": 16,
    "am_onyx": 17, "am_puck": 18,
    "bf_alice": 20, "bf_emma": 21, "bf_isabella": 22, "bf_lily": 23,
    "bm_daniel": 24, "bm_fable": 25, "bm_george": 26, "bm_lewis": 27,
}

# A short list for the settings picker: the best-rated voices of each kind.
FEATURED_VOICES: list[tuple[str, str]] = [
    ("af_heart", "Heart (US, female)"),
    ("af_bella", "Bella (US, female)"),
    ("af_nicole", "Nicole (US, female, soft)"),
    ("am_michael", "Michael (US, male)"),
    ("am_fenrir", "Fenrir (US, male)"),
    ("am_puck", "Puck (US, male)"),
    ("bf_emma", "Emma (UK, female)"),
    ("bm_george", "George (UK, male)"),
    ("bm_fable", "Fable (UK, male)"),
]


def voice_label(name: str) -> str:
    return dict(FEATURED_VOICES).get(name, name)


class KokoroVoice:
    """A loaded Kokoro model plus the chosen voice and speed."""

    def __init__(self, model_dir: str | os.PathLike[str] | None = None, voice: str = DEFAULT_VOICE,
                 speed: float = 1.0, num_threads: int = 4) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.voice = voice if voice in VOICES else DEFAULT_VOICE
        self.speed = float(speed) if speed else 1.0
        self.num_threads = num_threads
        self._tts = None
        self._lock = threading.Lock()  # sherpa's OfflineTts isn't safe to call from two threads
        self.config = SimpleNamespace(sample_rate=24000)

    @property
    def name(self) -> str:
        return f"kokoro:{self.voice}"

    def is_available(self) -> bool:
        files = ("model.onnx", "voices.bin", "tokens.txt", "lexicon-us-en.txt")
        if not all((self.model_dir / f).exists() for f in files) or not (self.model_dir / "espeak-ng-data").is_dir():
            return False
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError:
            return False
        return True

    def load(self) -> None:
        """Load the model (~1.3 s). Raises if files or sherpa-onnx are missing."""
        import sherpa_onnx

        d = self.model_dir
        # British voices read with the British lexicon; espeak-ng's "en" is British English
        # ("en-gb" isn't a voice name it accepts). One lexicon only: both list the same words.
        british = self.voice.startswith("b") and (d / "lexicon-gb-en.txt").exists()
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=str(d / "model.onnx"), voices=str(d / "voices.bin"), tokens=str(d / "tokens.txt"),
                    data_dir=str(d / "espeak-ng-data"),
                    lexicon=str(d / ("lexicon-gb-en.txt" if british else "lexicon-us-en.txt")),
                    lang="en" if british else "en-us",
                ),
                num_threads=self.num_threads,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        tts = sherpa_onnx.OfflineTts(config)
        self.config = SimpleNamespace(sample_rate=int(tts.sample_rate))
        self._tts = tts
        # Warm up so the first real sentence isn't slow (the first call pays for graph setup).
        self._generate("Hi.")
        logger.info("Kokoro TTS ready (voice %s, %d threads)", self.voice, self.num_threads)

    def set_voice(self, voice: str, speed: float | None = None) -> bool:
        """Switch voice/speed. Returns True if the model must be reloaded (accent change)."""
        voice = voice if voice in VOICES else self.voice
        reload = voice[0] != self.voice[0]  # American <-> British uses another lexicon
        self.voice = voice
        if speed:
            self.speed = float(speed)
        return reload

    def _generate(self, text: str) -> np.ndarray:
        if self._tts is None:
            raise RuntimeError("Kokoro is not loaded")
        with self._lock:
            audio = self._tts.generate(text, sid=VOICES[self.voice], speed=self.speed)
        return np.asarray(audio.samples, dtype=np.float32)

    def synthesize(self, text: str) -> Iterator[SimpleNamespace]:
        samples = self._generate(text)
        if samples.size:
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            yield SimpleNamespace(audio_int16_bytes=pcm)
