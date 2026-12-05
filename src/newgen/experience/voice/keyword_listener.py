"""Always-on voice phrases: "Hey NewGen" (wake), "Sleep NewGen" and "Shutdown NewGen".

Built on sherpa-onnx's open-vocabulary keyword spotter (a 3.3M-parameter streaming zipformer
trained on GigaSpeech). Phrases are given as text and turned into the model's BPE tokens at
start-up, so any phrase works without training a model per phrase (openWakeWord's
"Hey Jarvis" needed one). It runs on the CPU in a few percent of one core.

Same shape as WakeWordListener (start / stop / hold / release / holds / paused), plus:

* ``on_phrase(kind)`` instead of ``on_wake()``: kind is "wake", "sleep" or "shutdown".
* Holds only mute *wake*. "Sleep" and "shutdown" are heard even while NewGen talks or
  records, so the user can always stop it.
* ``take_audio_since_wake()``: the audio heard right after "Hey NewGen", so "Hey NewGen,
  open Notepad" said in one breath doesn't lose "open" while the recorder starts.

Install the model with ``python scripts/install_voice_models.py``.
"""

from __future__ import annotations

import logging
import os
import queue
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from newgen.config.paths import models_dir

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = models_dir() / "kws-zipformer-gigaspeech"

# kind -> spoken variants. Parakeet and people both say "NewGen" as two words; listing the
# variants lets the spotter match either way.
# "Gen" is said like "jen", so the "jen" spellings matter: with them (and 8 search paths)
# Kokoro's voices were detected 55/56 times vs 36/56 without, and 0/98 ordinary sentences
# ("Hey Jen", "new gene therapy", "shut the door and go to sleep", ...) triggered anything.
DEFAULT_PHRASES: dict[str, list[str]] = {
    "wake": ["hey new gen", "hey newgen", "hi new gen", "okay new gen", "hey new jen", "hey nu gen", "hey new genn"],
    "sleep": ["sleep new gen", "sleep newgen", "go to sleep new gen", "sleep new jen"],
    "shutdown": ["shutdown new gen", "shut down new gen", "shutdown newgen", "shut down new jen",
                 "shut down newgen"],
}
# Per kind: (boost, threshold). A higher threshold = fewer false triggers; shutting down by
# mistake is the most annoying, so it needs the clearest match.
PHRASE_TUNING: dict[str, tuple[float, float]] = {
    "wake": (1.5, 0.20),
    "sleep": (1.5, 0.25),
    "shutdown": (1.0, 0.35),
}
# Holds that mute the wake phrase. While NewGen speaks or works, "Hey NewGen" still
# interrupts it; only an open recording ("listening") ignores it.
WAKE_MUTING_HOLDS = {"listening", "manual"}


def _model_files(model_dir: Path) -> dict[str, Path] | None:
    """The chunked streaming model files (names differ between releases)."""
    if not model_dir.is_dir():
        return None

    def pick(prefix: str) -> Path | None:
        found = sorted(p for p in model_dir.glob(f"{prefix}*.onnx") if "int8" not in p.name)
        found = found or sorted(model_dir.glob(f"{prefix}*.onnx"))
        return found[0] if found else None

    files = {"encoder": pick("encoder"), "decoder": pick("decoder"), "joiner": pick("joiner"),
             "tokens": model_dir / "tokens.txt", "bpe": model_dir / "bpe.model"}
    if any(v is None or not v.exists() for v in files.values()):
        return None
    return files  # type: ignore[return-value]


def read_bpe_scores(path: str) -> dict[str, float]:
    """Piece → score from a sentencepiece model file (a protobuf), without sentencepiece.

    ModelProto field 1 is the repeated SentencePiece message: field 1 = piece (string),
    field 2 = score (float32).
    """
    import struct

    data = open(path, "rb").read()

    def varint(buf: bytes, i: int) -> tuple[int, int]:
        shift = value = 0
        while True:
            b = buf[i]
            i += 1
            value |= (b & 0x7F) << shift
            if b < 0x80:
                return value, i
            shift += 7

    def fields(buf: bytes) -> Iterator[tuple[int, int, Any]]:
        i = 0
        while i < len(buf):
            key, i = varint(buf, i)
            num, wire = key >> 3, key & 7
            if wire == 0:
                value, i = varint(buf, i)
            elif wire == 1:
                value, i = buf[i:i + 8], i + 8
            elif wire == 2:
                length, i = varint(buf, i)
                value, i = buf[i:i + length], i + length
            elif wire == 5:
                value, i = buf[i:i + 4], i + 4
            else:
                raise ValueError(f"unsupported protobuf wire type {wire}")
            yield num, wire, value

    scores: dict[str, float] = {}
    for num, wire, value in fields(data):
        if num != 1 or wire != 2:
            continue
        piece, score = None, 0.0
        for n, w, v in fields(value):
            if n == 1 and w == 2:
                piece = v.decode("utf-8")
            elif n == 2 and w == 5:
                score = struct.unpack("<f", v)[0]
        if piece is not None:
            scores[piece] = score
    return scores


def bpe_encode(text: str, scores: dict[str, float]) -> list[str]:
    """Split text into the model's word pieces ("HEY NEW GEN" → ▁HE Y ▁NEW ▁G EN).

    For when sentencepiece isn't installed. The icefall "bpe.model" is a sentencepiece
    *unigram* model: the split is the segmentation of each word ("▁" + word) whose pieces'
    log-probabilities (the scores) add up highest, found with Viterbi.
    """
    out: list[str] = []
    longest = max((len(p) for p in scores), default=1)
    for word in text.upper().split():
        s = "▁" + word
        best: list[tuple[float, int]] = [(0.0, 0)] + [(float("-inf"), 0)] * len(s)  # (score, start)
        for end in range(1, len(s) + 1):
            for start in range(max(0, end - longest), end):
                piece = s[start:end]
                if piece in scores and best[start][0] > float("-inf"):
                    total = best[start][0] + scores[piece]
                    if total > best[end][0]:
                        best[end] = (total, start)
        if best[len(s)][0] == float("-inf"):
            raise ValueError(f"Can't spell '{word}' with the keyword model's vocabulary")
        pieces: list[str] = []
        end = len(s)
        while end > 0:
            start = best[end][1]
            pieces.append(s[start:end])
            end = start
        out.extend(reversed(pieces))
    return out


def _tokenize(texts: list[str], tokens: str, bpe_model: str) -> list[list[str]]:
    try:
        import sentencepiece  # noqa: F401
        import sherpa_onnx

        return [[str(t) for t in toks] for toks in
                sherpa_onnx.text2token(texts, tokens=tokens, tokens_type="bpe", bpe_model=bpe_model)]
    except ImportError:
        scores = read_bpe_scores(bpe_model)
        return [bpe_encode(t, scores) for t in texts]


def keywords_text(phrases: dict[str, list[str]], tokens: str, bpe_model: str) -> str:
    """The spotter's keywords file: one line per variant, BPE tokens + tuning + @label."""
    lines: list[str] = []
    for kind, variants in phrases.items():
        boost, threshold = PHRASE_TUNING.get(kind, (1.0, 0.25))
        texts = [v.upper() for v in variants]
        for toks in _tokenize(texts, tokens, bpe_model):
                lines.append(f"{' '.join(toks)} :{boost} #{threshold} @{kind}")
    return "\n".join(lines) + "\n"


class SpokenPhraseCheck:
    """Second opinion for the spotter: transcribe short utterances and look for the phrases.

    The 3.3M-parameter spotter misses some voices and accents (in tests ~1 in 6 for some
    voices). Silero VAD cuts the stream into utterances; each short one (0.4-8 s) is
    transcribed by the local Parakeet model in a worker thread and matched against "Hey
    NewGen ..." / "Sleep NewGen" / "Shutdown NewGen". It only runs when someone speaks.
    """

    MIN_SECONDS = 0.4
    MAX_SECONDS = 8.0

    def __init__(self, transcribe: Callable[[bytes], str], on_result: Callable[[str, str], None],
                 vad_factory: Callable[[], Any] | None = None, sample_rate: int = 16000) -> None:
        self._transcribe = transcribe
        self._on_result = on_result
        self._sample_rate = sample_rate
        self._vad = (vad_factory or self._silero)()
        self._jobs: queue.Queue[bytes | None] = queue.Queue(maxsize=4)
        self._worker = threading.Thread(target=self._work, name="phrase-check", daemon=True)
        self._worker.start()

    def _silero(self) -> Any:
        import sherpa_onnx

        path = models_dir() / "silero_vad.onnx"
        if not path.exists():
            raise FileNotFoundError(path)
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(path)
        cfg.silero_vad.threshold = 0.5
        cfg.silero_vad.min_silence_duration = 0.35
        cfg.silero_vad.min_speech_duration = 0.25
        cfg.silero_vad.max_speech_duration = self.MAX_SECONDS
        cfg.silero_vad.window_size = 512
        cfg.sample_rate = self._sample_rate
        cfg.num_threads = 1
        return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)

    def feed(self, samples: np.ndarray) -> None:
        self._vad.accept_waveform(samples)
        while not self._vad.empty():
            segment = np.asarray(self._vad.front.samples, dtype=np.float32)
            self._vad.pop()
            seconds = segment.size / self._sample_rate
            if self.MIN_SECONDS <= seconds <= self.MAX_SECONDS:
                pcm = (np.clip(segment, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
                try:
                    self._jobs.put_nowait(pcm)
                except queue.Full:  # busy (lots of speech around): skip, the spotter still runs
                    pass

    def reset(self) -> None:
        self._vad.reset()

    def close(self) -> None:
        self._jobs.put(None)

    def _work(self) -> None:
        from newgen.experience.voice.replies import is_loose_wake, strip_wake_phrase, system_phrase

        while True:
            pcm = self._jobs.get()
            if pcm is None:
                return
            try:
                text = (self._transcribe(pcm) or "").strip()
            except Exception as e:
                logger.debug("Phrase check transcription failed: %s", e)
                continue
            if not text:
                continue
            seconds = len(pcm) / 2 / self._sample_rate
            kind = system_phrase(text)
            if kind is None and strip_wake_phrase(text) == text and is_loose_wake(text, seconds):
                logger.info("Double-check heard %r (%.1fs): taking it as \"Hey NewGen\"", text[:60], seconds)
                self._on_result("wake", "")
                continue
            if kind is None and strip_wake_phrase(text) == text:
                if seconds <= 3.0:
                    logger.info("Double-check heard %r (%.1fs): not a NewGen phrase", text[:60], seconds)
                continue
            if kind is not None:
                self._on_result(kind, "")
                continue
            rest = strip_wake_phrase(text)
            if rest != text:  # it started with "Hey NewGen"
                self._on_result("wake", rest.strip(" ,.!?"))


class KeywordListener:
    FRAME_MS = 80
    REFRACTORY_SECONDS = 2.0
    MAX_ACTIVE_PATHS = 8  # 4 missed a quarter of the phrases; 8 costs ~1 ms per 80 ms frame
    #: Audio kept after "Hey NewGen" for the recorder (it starts a moment later).
    WAKE_CAPTURE_SECONDS = 3.0

    def __init__(
        self,
        on_phrase: Callable[[str], None],
        *,
        phrases: dict[str, list[str]] | None = None,
        model_dir: str | os.PathLike[str] | None = None,
        sample_rate: int = 16000,
        audio_source: Iterable[Any] | None = None,
        spotter_factory: Callable[[], Any] | None = None,
        pa: Any | None = None,
        num_threads: int = 1,
        mic_hub: Any | None = None,
        transcribe: Callable[[bytes], str] | None = None,
        check_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.on_phrase = on_phrase
        self.phrases = phrases or DEFAULT_PHRASES
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.sample_rate = sample_rate
        self.frame_samples = int(sample_rate * self.FRAME_MS / 1000)
        self.num_threads = num_threads
        self._audio_source = audio_source
        self._spotter_factory = spotter_factory
        self._pa = pa
        self._mic_hub = mic_hub  # shared echo-cancelled mic: "Hey NewGen" works while NewGen talks

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._holds: set[str] = set()
        self._holds_lock = threading.Lock()
        self._running = False
        self._last: dict[str, float] = {}
        self._clock: Callable[[], float] = time.monotonic
        self._unavailable_reason = ""
        self._wake_audio: list[bytes] | None = None  # capturing after "Hey NewGen"
        self._wake_audio_until = 0.0
        self._audio_lock = threading.Lock()
        self.detections = 0
        # Second opinion (VAD + local speech recognition) for phrases the spotter misses.
        self._transcribe = transcribe
        self._check_factory = check_factory or SpokenPhraseCheck
        self._check: Any = None
        self._check_paused = False

    # ------------------------------------------------------------------ info
    @property
    def available(self) -> bool:
        return self.ensure_available()

    @property
    def unavailable_reason(self) -> str:
        return self._unavailable_reason

    @property
    def is_running(self) -> bool:
        return self._running and self._thread is not None and self._thread.is_alive()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def ensure_available(self) -> bool:
        if self._spotter_factory is not None:
            return True
        if _model_files(self.model_dir) is None:
            self._unavailable_reason = (f"keyword model missing in {self.model_dir} "
                                        "(run NewGen setup to download it)")
            return False
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError:
            self._unavailable_reason = "sherpa-onnx is not installed (pip install sherpa-onnx)"
            return False
        return True

    # ------------------------------------------------------------- lifecycle
    def start(self) -> bool:
        if self.is_running:
            return True
        if not self.ensure_available():
            logger.warning("Voice phrases disabled: %s", self._unavailable_reason)
            return False
        self._stop.clear()
        self._running = True
        self._thread = threading.Thread(target=self._run, name="newgen-keywords", daemon=True)
        self._thread.start()
        logger.info("Listening for: %s", ", ".join(v[0] for v in self.phrases.values()))
        return True

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._running = False
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)
        self._thread = None

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # ----------------------------------------------------------------- holds
    def hold(self, reason: str) -> None:
        with self._holds_lock:
            self._holds.add(reason)
            self._update_paused()

    def release(self, reason: str) -> None:
        with self._holds_lock:
            self._holds.discard(reason)
            self._update_paused()

    def holds(self) -> set[str]:
        with self._holds_lock:
            return set(self._holds)

    def _update_paused(self) -> None:
        if self._holds & WAKE_MUTING_HOLDS:
            self._paused.set()
        else:
            self._paused.clear()

    def pause(self) -> None:
        self.hold("manual")

    def resume(self) -> None:
        self.release("manual")

    # ------------------------------------------------------- audio hand-over
    def take_audio_since_wake(self) -> bytes:
        """PCM heard since the last "Hey NewGen" (and stop capturing). b"" if none."""
        with self._audio_lock:
            frames, self._wake_audio = self._wake_audio, None
        return b"".join(frames or [])

    # ------------------------------------------------------------- internals
    def _build_spotter(self) -> Any:
        if self._spotter_factory is not None:
            return self._spotter_factory()
        import sherpa_onnx

        files = _model_files(self.model_dir)
        assert files is not None
        text = keywords_text(self.phrases, str(files["tokens"]), str(files["bpe"]))
        handle, path = tempfile.mkstemp(prefix="newgen_keywords_", suffix=".txt")
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            return sherpa_onnx.KeywordSpotter(
                tokens=str(files["tokens"]), encoder=str(files["encoder"]), decoder=str(files["decoder"]),
                joiner=str(files["joiner"]), keywords_file=path, num_threads=self.num_threads,
                sample_rate=self.sample_rate, max_active_paths=self.MAX_ACTIVE_PATHS, num_trailing_blanks=1,
                provider="cpu",
            )
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def _frames(self) -> Iterator[Any]:
        if self._audio_source is not None:
            yield from self._audio_source
            return
        if self._mic_hub is not None:
            stream = self._mic_hub.open_stream()
            try:
                while not self._stop.is_set():
                    yield stream.read(self.frame_samples)
            finally:
                stream.close()
            return
        import pyaudio

        pa = self._pa or pyaudio.PyAudio()
        stream = pa.open(format=pyaudio.paInt16, channels=1, rate=self.sample_rate, input=True,
                         frames_per_buffer=self.frame_samples)
        try:
            while not self._stop.is_set():
                yield stream.read(self.frame_samples, exception_on_overflow=False)
        finally:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
            if self._pa is None:
                try:
                    pa.terminate()
                except Exception:
                    pass

    @staticmethod
    def _to_float(frame: Any) -> tuple[bytes, np.ndarray]:
        if isinstance(frame, np.ndarray):
            pcm = frame.astype(np.int16).tobytes()
        else:
            pcm = bytes(frame)
            pcm = pcm[: len(pcm) - (len(pcm) % 2)]
        return pcm, np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

    def _capture(self, pcm: bytes) -> None:
        with self._audio_lock:
            if self._wake_audio is None:
                return
            if self._clock() > self._wake_audio_until:
                self._wake_audio = None  # nobody took it: drop it
                return
            self._wake_audio.append(pcm)

    def _handle_result(self, kind: str, command: str = "", source: str = "spotter",
                       refractory: float | None = None) -> bool:
        kind = kind.strip().lstrip("@")
        if kind not in self.phrases:
            return False
        if kind == "wake" and self._paused.is_set():
            logger.info("Wake phrase heard (%s) but ignored: already recording (holds %s)", source, sorted(self.holds()))
            return False
        now = self._clock()
        if now - self._last.get(kind, float("-inf")) < (refractory or self.REFRACTORY_SECONDS):
            logger.debug("%s (%s) ignored: same utterance as the last one", kind, source)
            return False
        self._last[kind] = now
        self.detections += 1
        logger.info("Voice phrase: %s (%s)%s", kind, source, " + a command" if command else "")
        if kind == "wake" and not command:
            with self._audio_lock:
                self._wake_audio = []
                self._wake_audio_until = now + self.WAKE_CAPTURE_SECONDS
        try:
            self.on_phrase(f"wake:{command}" if command else kind)
        except Exception:
            logger.exception("on_phrase(%s) failed", kind)
        return True

    #: The transcription check reports after the utterance ends (~0.5-1 s after the spotter
    #: would have): don't count the same "Hey NewGen" twice.
    CHECK_DUPLICATE_SECONDS = 5.0

    def _on_check_result(self, kind: str, command: str) -> None:
        if self._check_paused or (kind == "wake" and self._paused.is_set()):
            return  # a recording started meanwhile: it hears the user itself
        self._handle_result(kind, command, source="transcript", refractory=self.CHECK_DUPLICATE_SECONDS)

    def _start_check(self) -> None:
        if self._transcribe is None or self._check is not None:
            return
        try:
            self._check = self._check_factory(self._transcribe, self._on_check_result)
        except Exception as e:
            logger.info("Phrase double-check unavailable (%s); using the spotter only", e)
            self._check = None

    def _check_allowed(self) -> bool:
        """Transcribe only when nobody is recording, and never NewGen's own voice."""
        if self._paused.is_set():
            return False
        echo_cancelled = bool(getattr(self._mic_hub, "echo_cancelled", False))
        return echo_cancelled or "speaking" not in self.holds()

    HEARTBEAT_SECONDS = 60.0

    def _heartbeat(self, samples: np.ndarray) -> None:
        now = time.monotonic()
        level = float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0
        self._hb_frames = getattr(self, "_hb_frames", 0) + 1
        self._hb_peak = max(getattr(self, "_hb_peak", 0.0), level)
        start = getattr(self, "_hb_start", None)
        if start is None:
            self._hb_start = now
        elif now - start >= self.HEARTBEAT_SECONDS:
            logger.info("Keyword listener alive: %d frames in %.0fs, loudest %.3f, holds %s, double-check %s",
                        self._hb_frames, now - start, self._hb_peak, sorted(self.holds()),
                        "on" if self._check is not None else "off")
            self._hb_start, self._hb_frames, self._hb_peak = now, 0, 0.0

    def feed(self, spotter: Any, stream: Any, frame: Any) -> list[str]:
        """Run one frame through the spotter; returns the phrases that fired (for tests)."""
        pcm, samples = self._to_float(frame)
        self._heartbeat(samples)
        self._capture(pcm)
        stream.accept_waveform(self.sample_rate, samples)
        fired: list[str] = []
        while spotter.is_ready(stream):
            spotter.decode_stream(stream)
            result = spotter.get_result(stream)
            if result:
                spotter.reset_stream(stream)
                if self._handle_result(str(result)):
                    fired.append(str(result).lstrip("@"))
        if self._check is not None:
            if self._check_allowed():
                if self._check_paused:
                    self._check.reset()
                    self._check_paused = False
                self._check.feed(samples)
            else:
                self._check_paused = True
        return fired

    def _run(self) -> None:
        try:
            spotter = self._build_spotter()
            stream = spotter.create_stream()
            self._start_check()
        except Exception as exc:
            logger.error("Could not load the keyword spotter: %s", exc)
            self._unavailable_reason = f"model load failed: {exc}"
            self._running = False
            return
        try:
            # A microphone hiccup (device change, echo canceller restart) must not end listening
            # for good: reopen the audio and carry on.
            while not self._stop.is_set():
                try:
                    for frame in self._frames():
                        if self._stop.is_set():
                            break
                        try:
                            self.feed(spotter, stream, frame)
                        except Exception:
                            logger.exception("Keyword spotting failed on a frame")
                    if self._audio_source is not None:
                        break  # a finite test source ran out
                except Exception as exc:
                    logger.warning("Microphone problem in the keyword listener (%s); retrying", exc)
                    self._stop.wait(1.0)
        finally:
            self._running = False
            if self._check is not None:
                self._check.close()
                self._check = None
            logger.info("Keyword listener stopped.")
