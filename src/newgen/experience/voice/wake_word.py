"""Always-on wake-word detection built on openWakeWord.

Default phrase
--------------
The default wake phrase is **"Hey Jarvis"** (openWakeWord's pre-trained
``hey_jarvis`` model). Other built-in phrases are available through
:meth:`WakeWordListener.list_models` (``alexa``, ``hey_mycroft``,
``hey_rhasspy``, ...).

Custom phrase ("Hey NewGen")
----------------------------
openWakeWord cannot detect an arbitrary phrase without a trained model. To use
"Hey NewGen" (or any other phrase) train a model with the openWakeWord
training notebook (``notebooks/automatic_model_training.ipynb`` in the
openWakeWord repository, which runs on Google Colab in ~1 hour), download the
resulting ``hey_newgen.onnx`` and pass its path as ``model=``::

    WakeWordListener(on_wake, model=r"C:\\Users\\me\\.newgen\\models\\hey_newgen.onnx")

Both ``.onnx`` and ``.tflite`` custom files are accepted (``.onnx`` is what
this module runs by default via onnxruntime; ``.tflite`` needs tflite-runtime).

Model files
-----------
openWakeWord ships without its model weights. On first use the listener
downloads the required files (feature models + the chosen wake-word model)
into openwakeword's ``resources/models`` directory, only when they are
missing. If the download is impossible (offline, locked-down install) the
listener reports ``available == False`` and logs how to fetch them manually::

    python -c "import openwakeword.utils as u; u.download_models()"

Threading
---------
Audio capture + inference run on one daemon thread. ``on_wake`` is invoked on
that thread; callers must marshal to the UI thread themselves. A 2 s
refractory period prevents one utterance from firing twice. ``hold(reason)``
keeps the microphone open but drops frames (so the stream doesn't overflow);
detection resumes once every reason has been ``release``d. The bridge holds
while a command is recorded, while it runs and while TTS speaks.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: Known pre-trained openWakeWord phrases (used as a fallback when openwakeword
#: cannot be imported; the live list comes from ``openwakeword.MODELS``).
BUILTIN_MODELS: tuple[str, ...] = (
    "hey_jarvis",
    "alexa",
    "hey_mycroft",
    "hey_rhasspy",
)

ENABLE_HINT = (
    "Wake word disabled. Install the optional dependencies "
    "(`pip install openwakeword onnxruntime`) and download the models once: "
    "`python -c \"import openwakeword.utils as u; u.download_models()\"`."
)


class WakeWordListener:
    """Background listener that calls ``on_wake()`` when the wake phrase is heard.

    Args:
        on_wake: Callback fired (on the listener thread) on each detection.
        model: Built-in model name (``"hey_jarvis"``) or a path to a custom
            ``.onnx``/``.tflite`` wake-word model.
        threshold: Score in ``0..1`` above which a frame counts as a detection.
        sample_rate: Must be 16000 for openWakeWord models.
        audio_source: Optional iterable of int16 frames (``bytes`` or
            ``np.ndarray``) used instead of the microphone - for tests or when
            another component already owns the mic.
        refractory_seconds: Minimum time between two ``on_wake`` calls.
        auto_download: Download missing model files on first use.
        model_factory: Override that returns an object with
            ``predict(np.ndarray) -> dict[str, float]`` (tests inject fakes).
        pa: Optional shared ``pyaudio.PyAudio`` instance.
    """

    FRAME_MS = 80
    DEFAULT_MODEL = "hey_jarvis"

    def __init__(
        self,
        on_wake: Callable[[], None],
        model: str = DEFAULT_MODEL,
        threshold: float = 0.5,
        sample_rate: int = 16000,
        audio_source: Iterable[Any] | None = None,
        *,
        refractory_seconds: float = 2.0,
        auto_download: bool = True,
        model_factory: Callable[[], Any] | None = None,
        pa: Any | None = None,
    ) -> None:
        self.on_wake = on_wake
        self.model = model or self.DEFAULT_MODEL
        self.threshold = float(threshold)
        self.sample_rate = int(sample_rate)
        self.frame_samples = int(self.sample_rate * self.FRAME_MS / 1000)
        self.refractory_seconds = float(refractory_seconds)
        self.auto_download = auto_download
        self._audio_source = audio_source
        self._model_factory = model_factory
        self._pa = pa

        self._available: bool | None = None
        self._unavailable_reason: str = ""
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._holds: set[str] = set()
        self._holds_lock = threading.Lock()
        self._running = False
        self._last_wake: float = float("-inf")
        self._clock: Callable[[], float] = time.monotonic
        self._needs_reset = False
        self.detections = 0

    # ------------------------------------------------------------------ info
    @staticmethod
    def list_models() -> list[str]:
        """Names of the pre-trained wake-word models openWakeWord ships."""
        try:
            import openwakeword  # type: ignore

            names = list(getattr(openwakeword, "MODELS", {}).keys())
            # 'timer' / 'weather' are intent models, not wake words.
            names = [n for n in names if n not in ("timer", "weather")]
            return names or list(BUILTIN_MODELS)
        except Exception:
            return list(BUILTIN_MODELS)

    @property
    def is_running(self) -> bool:
        return self._running and self._thread is not None and self._thread.is_alive()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    @property
    def unavailable_reason(self) -> str:
        return self._unavailable_reason

    @property
    def available(self) -> bool:
        """True when openwakeword can be imported and the model files exist.

        The first call may download missing model files (when
        ``auto_download`` is on), so prefer calling it off the UI thread.
        """
        return self.ensure_available()

    # ------------------------------------------------------------- lifecycle
    def start(self) -> bool:
        """Start listening. Returns False (and logs why) when unavailable."""
        if self.is_running:
            return True
        if not self.ensure_available():
            logger.warning("%s (%s)", ENABLE_HINT, self._unavailable_reason)
            return False
        self._stop.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._run, name="newgen-wakeword", daemon=True
        )
        self._thread.start()
        logger.info(
            "Wake word listener started (model=%s, threshold=%.2f).", self.model, self.threshold
        )
        return True

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._running = False
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)
        self._thread = None

    def join(self, timeout: float | None = None) -> None:
        """Wait for the listener thread to finish (mainly for tests)."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def hold(self, reason: str) -> None:
        """Pause detection for `reason` ("speaking", "command", "listening", ...).

        Each reason is released on its own, so one part of the app finishing (say, a
        command) can't switch the wake word back on while another (TTS) still needs it off.
        """
        with self._holds_lock:
            self._holds.add(reason)
            self._paused.set()

    def release(self, reason: str) -> None:
        with self._holds_lock:
            self._holds.discard(reason)
            if not self._holds and self._paused.is_set():
                self._paused.clear()
                self._needs_reset = True

    def holds(self) -> set[str]:
        with self._holds_lock:
            return set(self._holds)

    def pause(self) -> None:
        """Drop frames without closing the mic (e.g. while recording a command or speaking)."""
        self.hold("manual")

    def resume(self) -> None:
        self.release("manual")

    # ---------------------------------------------------------- availability
    def ensure_available(self) -> bool:
        if self._available is not None:
            return self._available
        if self._model_factory is not None:
            # Injected model: nothing to import or download.
            self._available = True
            return True
        try:
            import openwakeword  # type: ignore
        except Exception as exc:  # ImportError or a broken install
            self._unavailable_reason = f"openwakeword import failed: {exc}"
            self._available = False
            return False

        missing = self._missing_model_files(openwakeword)
        if missing and self.auto_download:
            try:
                from openwakeword import utils as oww_utils  # type: ignore

                names: list[str] = []
                if not os.path.exists(self.model):
                    names = [self._builtin_file_stem(openwakeword)]
                names = [n for n in names if n]
                logger.info("Downloading openWakeWord model files (%s)...", ", ".join(missing))
                oww_utils.download_models(model_names=names)
            except Exception as exc:
                logger.warning("Could not download openWakeWord models: %s", exc)
            missing = self._missing_model_files(openwakeword)

        if missing:
            self._unavailable_reason = "missing model files: " + ", ".join(missing)
            self._available = False
            return False

        self._available = True
        return True

    def _builtin_file_stem(self, openwakeword: Any) -> str:
        """e.g. 'hey_jarvis' -> 'hey_jarvis_v0.1' (what download_models matches on)."""
        info = getattr(openwakeword, "MODELS", {}).get(self.model)
        if not info:
            return self.model
        return str(os.path.splitext(os.path.basename(info["model_path"]))[0])

    def _missing_model_files(self, openwakeword: Any) -> list[str]:
        missing: list[str] = []
        # Feature (preprocessing) models are always needed.
        for info in getattr(openwakeword, "FEATURE_MODELS", {}).values():
            path = info["model_path"].replace(".tflite", ".onnx")
            if not os.path.exists(path):
                missing.append(os.path.basename(path))
        # Wake-word model: custom path or built-in name.
        if self.model.lower().endswith((".onnx", ".tflite")):
            if not os.path.exists(self.model):
                missing.append(self.model)
        else:
            info = getattr(openwakeword, "MODELS", {}).get(self.model)
            if info is None:
                missing.append(f"{self.model} (unknown built-in model; see list_models())")
            else:
                path = info["model_path"].replace(".tflite", ".onnx")
                if not os.path.exists(path):
                    missing.append(os.path.basename(path))
        return missing

    # ------------------------------------------------------------- internals
    def _build_model(self) -> Any:
        if self._model_factory is not None:
            return self._model_factory()
        from openwakeword.model import Model  # type: ignore

        framework = "tflite" if self.model.lower().endswith(".tflite") else "onnx"
        return Model(wakeword_models=[self.model], inference_framework=framework)

    def _frames(self) -> Iterator[Any]:
        if self._audio_source is not None:
            yield from self._audio_source
            return
        yield from self._pyaudio_frames()

    def _pyaudio_frames(self) -> Iterator[bytes]:
        import pyaudio  # local import: optional on test machines

        pa = self._pa or pyaudio.PyAudio()
        owns_pa = self._pa is None
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.frame_samples,
        )
        try:
            while not self._stop.is_set():
                yield stream.read(self.frame_samples, exception_on_overflow=False)
        finally:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
            if owns_pa:
                try:
                    pa.terminate()
                except Exception:
                    pass

    @staticmethod
    def _to_int16(frame: Any) -> np.ndarray:
        if isinstance(frame, np.ndarray):
            return frame if frame.dtype == np.int16 else frame.astype(np.int16)
        data = bytes(frame)
        usable = len(data) - (len(data) % 2)
        return np.frombuffer(data[:usable], dtype=np.int16)

    def _handle_frame(self, model: Any, frame: Any) -> bool:
        """Run one frame through the model. Returns True when on_wake fired."""
        if self._paused.is_set():
            return False
        if getattr(self, "_needs_reset", False):
            self._needs_reset = False
            self._reset_model(model)
        samples = self._to_int16(frame)
        if samples.size == 0:
            return False
        scores = model.predict(samples)
        if isinstance(scores, dict):
            score = max((float(v) for v in scores.values()), default=0.0)
        else:
            score = float(scores)
        if score < self.threshold:
            return False
        now = self._clock()
        if now - self._last_wake < self.refractory_seconds:
            return False
        self._last_wake = now
        self.detections += 1
        logger.info("Wake word detected (score=%.2f).", score)
        try:
            self.on_wake()
        except Exception:
            logger.exception("on_wake callback failed")
        self._reset_model(model)
        return True

    @staticmethod
    def _reset_model(model: Any) -> None:
        reset = getattr(model, "reset", None)
        if callable(reset):
            try:
                reset()
            except Exception:
                pass

    def _run(self) -> None:
        try:
            model = self._build_model()
        except Exception as exc:
            logger.error("Failed to load wake word model '%s': %s", self.model, exc)
            self._available = False
            self._unavailable_reason = f"model load failed: {exc}"
            self._running = False
            return
        try:
            for frame in self._frames():
                if self._stop.is_set():
                    break
                try:
                    self._handle_frame(model, frame)
                except Exception:
                    logger.exception("Wake word frame processing failed")
        except Exception:
            logger.exception("Wake word listener crashed")
        finally:
            self._running = False
            logger.info("Wake word listener stopped.")
