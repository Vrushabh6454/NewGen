import logging
import math
import queue
import threading
import time
from collections.abc import Callable

import numpy as np
import pyaudio

from newgen.experience.voice.levels import level_from_pcm, rms_int16

logger = logging.getLogger(__name__)


class AudioManager:
    """Manages audio recording, VAD (Energy-based), and playback.

    Voice extras (plan 2 / part D):

    * ``level`` (0..1) + ``set_level_callback`` - live meter while recording
      and while TTS plays (<= ~25 updates/s, fired from the audio threads).
    * ``speaking`` + ``set_speaking_callback`` - debounced TTS start/end.
    * ``enable_barge_in(on_speech)`` - interrupt TTS when the user talks over it.
    * ``record_until_silence(on_partial=...)`` - periodic partial PCM snapshots.
    * ``mute`` - silence TTS entirely (settings toggle).
    """

    # Safe defaults so instances built via ``__new__`` (tests) still work.
    level: float = 0.0
    mute: bool = False
    _voice_state_ready: bool = False
    _level_cb: Callable[[float], None] | None = None
    _speaking_cb: Callable[[bool], None] | None = None
    _speaking: bool = False
    _playing: bool = False
    _barge_enabled: bool = False
    _barge_on_speech: Callable[[], None] | None = None
    _barge_scale: float = 2.5
    _barge_thread: threading.Thread | None = None
    _speaking_end_timer: threading.Timer | None = None

    #: Minimum interval between level callbacks (~25 Hz).
    LEVEL_CALLBACK_INTERVAL = 1.0 / 25.0
    #: Silence after the TTS queue drains before ``speaking`` flips to False.
    SPEAKING_END_DELAY = 0.25
    #: Barge-in: ambient calibration window and consecutive loud chunks required.
    # Calibrate on the loudest of the first 500 ms of playback (TTS often starts quiet, and a
    # low baseline let laptop speakers trigger barge-in on NewGen's own voice), and require
    # ~240 ms of sustained speech above it.
    BARGE_IN_CALIBRATION_MS = 500
    BARGE_IN_CONSECUTIVE_CHUNKS = 8
    #: TTS output is written in pieces of this many ms so the meter updates and
    #: stop_speaking() reacts quickly.
    TTS_PIECE_MS = 30

    def __init__(self, sample_rate: int = 16000, chunk_duration_ms: int = 30, *,
                 tts_engine: str = "kokoro", tts_voice: str = "af_heart", tts_speed: float = 1.0) -> None:
        self._voice_choice = (tts_engine.lower(), tts_voice, float(tts_speed or 1.0))
        self.sample_rate = sample_rate
        self.chunk_duration_ms = chunk_duration_ms
        self.chunk_size = int(sample_rate * chunk_duration_ms / 1000)

        # Energy threshold for speech detection (RMS): the fallback when Silero VAD isn't installed
        self.energy_threshold = 300

        from newgen.config.paths import models_dir

        self._vad_model_path = str(models_dir() / "silero_vad.onnx")
        self._vad = None
        threading.Thread(target=self._speech_detector, name="vad-load", daemon=True).start()

        self.pa = pyaudio.PyAudio()
        self.recording = False

        self._init_voice_state()

        # Pre-load the voice model in a background thread to prevent first-time lag
        self._voice_loaded = threading.Event()
        threading.Thread(target=self._preload_voice, name="tts-load", daemon=True).start()

        # Dedicated TTS worker thread to prevent overlapping audio streams
        self.tts_queue = queue.Queue()
        self._stop_event = threading.Event()
        threading.Thread(target=self._tts_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Voice-extras state (level meter, speaking flag, barge-in, mute)
    # ------------------------------------------------------------------

    def _init_voice_state(self) -> None:
        """Initialise the level/speaking/barge-in state. Idempotent."""
        if self.__dict__.get("_voice_state_ready"):
            return
        self.level = 0.0
        self.mute = False
        self._level_cb = None
        self._level_last_emit = 0.0
        self._level_min_interval = self.LEVEL_CALLBACK_INTERVAL
        self._clock = time.monotonic
        self._speaking = False
        self._playing = False
        self._speaking_cb = None
        self._speaking_lock = threading.RLock()
        self._speaking_end_timer = None
        self._speaking_end_delay = self.SPEAKING_END_DELAY
        self._barge_enabled = False
        self._barge_on_speech = None
        self._barge_scale = 2.5
        self._barge_thread = None
        self._voice_state_ready = True

    def _ensure_voice_state(self) -> None:
        if not self.__dict__.get("_voice_state_ready"):
            self._init_voice_state()

    # ---- level meter -------------------------------------------------

    def set_level_callback(self, cb: Callable[[float], None] | None) -> None:
        """Register ``cb(level)`` (0..1). Called from audio threads, <= ~25/s."""
        self._ensure_voice_state()
        self._level_cb = cb

    @staticmethod
    def compute_level(data: bytes) -> float:
        """0..1 meter level for a buffer of int16 PCM (soft log curve)."""
        return level_from_pcm(data)

    def _emit_level(self, data: bytes, force: bool = False) -> float:
        """Update ``self.level`` from ``data`` and rate-limit the callback."""
        self._ensure_voice_state()
        try:
            level = level_from_pcm(data) if data else 0.0
        except Exception:
            level = 0.0
        self.level = level
        self._fire_level(level, force=force)
        return level

    def _fire_level(self, level: float, force: bool = False) -> None:
        cb = self._level_cb
        if cb is None:
            return
        now = self._clock()
        if not force and (now - self._level_last_emit) < self._level_min_interval:
            return
        self._level_last_emit = now
        try:
            cb(level)
        except Exception:
            logger.exception("Level callback failed")

    def _reset_level(self) -> None:
        self._ensure_voice_state()
        self.level = 0.0
        self._fire_level(0.0, force=True)

    # ---- speaking flag ----------------------------------------------

    @property
    def speaking(self) -> bool:
        """True from the first TTS sample until ~250 ms after the queue drains."""
        return self.__dict__.get("_speaking", False) is True

    def set_speaking_callback(self, cb: Callable[[bool], None] | None) -> None:
        """Register ``cb(is_speaking)``; fired (debounced) on TTS start/end."""
        self._ensure_voice_state()
        self._speaking_cb = cb

    def _fire_speaking(self, value: bool) -> None:
        cb = self._speaking_cb
        if cb is None:
            return
        try:
            cb(value)
        except Exception:
            logger.exception("Speaking callback failed")

    def _mark_speaking_start(self) -> None:
        self._ensure_voice_state()
        with self._speaking_lock:
            self._playing = True
            timer = self._speaking_end_timer
            if timer is not None:
                timer.cancel()
                self._speaking_end_timer = None
            if not self._speaking:
                self._speaking = True
                self._fire_speaking(True)
                self._start_barge_in_monitor()

    def _mark_playback_done(self) -> None:
        """Called when one speak() finishes; schedules the debounced end check."""
        self._ensure_voice_state()
        with self._speaking_lock:
            self._playing = False
            if not self._speaking:
                return
            timer = self._speaking_end_timer
            if timer is not None:
                timer.cancel()
            delay = max(0.0, float(self._speaking_end_delay))
            timer = threading.Timer(delay, self._speaking_end_check)
            timer.daemon = True
            self._speaking_end_timer = timer
            timer.start()

    def _tts_pending(self) -> bool:
        """True while a queued or in-progress utterance exists."""
        if self._playing:
            return True
        q = self.__dict__.get("tts_queue")
        if q is None:
            return False
        try:
            return int(q.unfinished_tasks) > 0
        except AttributeError:
            return not q.empty()

    def _speaking_end_check(self) -> None:
        try:
            with self._speaking_lock:
                self._speaking_end_timer = None
                if not self._speaking or self._tts_pending():
                    return
                self._speaking = False
            self._reset_level()
            self._fire_speaking(False)
        except Exception:
            logger.exception("Speaking end check failed")

    # ---- mute --------------------------------------------------------

    def set_mute(self, value: bool) -> None:
        """Toggle TTS off/on. Muting also interrupts current playback."""
        self._ensure_voice_state()
        self.mute = bool(value)
        if self.mute:
            self.stop_speaking()

    # ---- barge-in ----------------------------------------------------

    def enable_barge_in(
        self, on_speech: Callable[[], None], threshold_scale: float = 2.5
    ) -> None:
        """Interrupt TTS when the user talks over it.

        While ``speaking`` is True a monitor thread listens on the mic (its own
        input stream, 30 ms chunks). Ambient RMS is measured during the first
        300 ms of playback (speaker bleed); when RMS exceeds both
        ``energy_threshold * threshold_scale`` and ``ambient * threshold_scale``
        for 3 consecutive chunks, ``stop_speaking()`` runs and ``on_speech()``
        fires once. It re-arms on the next utterance. The mic is never opened
        while not speaking, and the monitor skips/aborts if a recording is active.
        """
        self._ensure_voice_state()
        self._barge_on_speech = on_speech
        self._barge_scale = float(threshold_scale)
        self._barge_enabled = True
        if self._speaking:
            self._start_barge_in_monitor()

    def disable_barge_in(self) -> None:
        self._ensure_voice_state()
        self._barge_enabled = False
        self._barge_on_speech = None

    def _start_barge_in_monitor(self) -> None:
        if not self._barge_enabled or self._barge_on_speech is None:
            return
        if self.recording:
            logger.debug("Barge-in monitor skipped: recording in progress.")
            return
        thread = self._barge_thread
        if thread is not None and thread.is_alive():
            return
        thread = threading.Thread(
            target=self._barge_monitor_safe, name="newgen-barge-in", daemon=True
        )
        self._barge_thread = thread
        thread.start()

    def _barge_monitor_safe(self) -> None:
        try:
            self._barge_monitor()
        except Exception:
            logger.exception("Barge-in monitor crashed")

    def _barge_monitor(self) -> bool:
        """Mic monitor loop; returns True if barge-in triggered."""
        self._ensure_voice_state()
        if self.recording or not self._speaking or not self._barge_enabled:
            return False
        try:
            stream = self._open_input()
        except Exception as e:
            logger.warning("Barge-in: could not open microphone: %s", e)
            return False

        chunk_ms = self.chunk_duration_ms or 30
        calib_chunks = max(1, int(self.BARGE_IN_CALIBRATION_MS / chunk_ms))
        ambient_samples: list[float] = []
        ambient = 0.0
        consecutive = 0
        triggered = False
        try:
            while self._speaking and self._barge_enabled and not self.recording:
                data = stream.read(self.chunk_size, exception_on_overflow=False)
                rms = rms_int16(data)
                if len(ambient_samples) < calib_chunks:
                    ambient_samples.append(rms)
                    if len(ambient_samples) == calib_chunks:
                        ambient = float(max(ambient_samples))  # speaker bleed peaks, not its average
                    continue
                threshold = max(
                    self.energy_threshold * self._barge_scale, ambient * self._barge_scale
                )
                if rms > threshold:
                    consecutive += 1
                else:
                    consecutive = 0
                if consecutive >= self.BARGE_IN_CONSECUTIVE_CHUNKS:
                    triggered = True
                    break
        finally:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass

        if triggered:
            logger.info("Barge-in: user speech detected, interrupting TTS.")
            cb = self._barge_on_speech
            try:
                self.stop_speaking()
            except Exception:
                logger.exception("stop_speaking failed during barge-in")
            if cb is not None:
                try:
                    cb()
                except Exception:
                    logger.exception("Barge-in callback failed")
        return triggered

    # ------------------------------------------------------------------
    # TTS
    # ------------------------------------------------------------------

    def stop_speaking(self) -> None:
        """Clear TTS queue and interrupt current playback."""
        # Drop queued sentences through get_nowait()/task_done(): clearing the deque directly left
        # `unfinished_tasks` above zero for good, so `speaking` never went back to False (and the
        # wake word, paused while NewGen talks, never came back).
        self._ensure_voice_state()
        while True:
            try:
                self.tts_queue.get_nowait()
            except queue.Empty:
                break
            self.tts_queue.task_done()
        self._stop_event.set()
        with self._speaking_lock:
            playing = self._playing
        if not playing:
            self._mark_playback_done()  # nothing will finish playing: run the end check now

    def _tts_worker(self) -> None:
        while True:
            text = self.tts_queue.get()
            if text is None:
                self.tts_queue.task_done()
                break
            try:
                if not self._stop_event.is_set():
                    self.speak(text)
            except Exception as e:
                logger.error(f"TTS worker error: {e}")
            finally:
                self.tts_queue.task_done()
                # A skipped or failed utterance never reaches _mark_playback_done(); re-check here
                # so `speaking` can't stay True after the queue drains.
                self._mark_playback_done()

    def queue_speak(self, text: str) -> None:
        """Queue text to be spoken sequentially (no-op when ``mute`` is set)."""
        if self.mute:
            return
        if text and text.strip():
            self._stop_event.clear()
            self.tts_queue.put(text)

    def configure_voice(self, engine: str = "kokoro", voice: str = "af_heart", speed: float = 1.0) -> None:
        """Pick the TTS engine/voice (settings). Loads in the background; the old voice keeps
        speaking until the new one is ready."""
        engine = (engine or "kokoro").lower()
        current = self.__dict__.get("_voice")
        wanted = (engine, voice, float(speed or 1.0))
        if self.__dict__.get("_voice_choice") == wanted and current is not None:
            return
        self._voice_choice = wanted
        if engine == "kokoro" and current is not None and getattr(current, "name", "").startswith("kokoro:"):
            if not current.set_voice(voice, speed):
                logger.info("TTS voice: %s at %.2fx", voice, current.speed)
                return  # same model, new speaker
        threading.Thread(target=self._preload_voice, name="tts-load", daemon=True).start()

    def _preload_voice(self) -> None:
        engine, voice, speed = self.__dict__.get("_voice_choice") or ("kokoro", "af_heart", 1.0)
        try:
            if engine == "kokoro":
                from newgen.providers.local.kokoro_tts import KokoroVoice

                kokoro = KokoroVoice(voice=voice, speed=speed)
                if kokoro.is_available():
                    logger.info("Loading Kokoro TTS (%s) in background...", voice)
                    kokoro.load()
                    self._voice = kokoro
                    return
                logger.warning("Kokoro voice not installed (run NewGen setup); using Piper if available")
            self._load_piper()
        except Exception as e:
            logger.error("Failed to load %s TTS: %s", engine, e)
            if engine != "piper" and self.__dict__.get("_voice") is None:
                self._load_piper()
        finally:
            self._voice_loaded.set()  # never block speak() forever on a missing model

    def _load_piper(self) -> None:
        import os

        try:
            from piper.voice import PiperVoice

            from newgen.config.paths import models_dir

            model_path = str(models_dir() / "en_US-lessac-low.onnx")
            if os.path.exists(model_path):
                self._voice = PiperVoice.load(model_path)
                logger.info("Piper TTS model loaded.")
            else:
                logger.warning("TTS model not found at %s.", model_path)
        except ImportError:
            logger.info("Piper TTS isn't installed (Kokoro is the voice); no fallback voice.")
        except Exception as e:
            logger.error("Failed to load Piper TTS: %s", e)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def _is_speech(self, data: bytes) -> bool:
        """Simple energy-based VAD (RMS over int16 samples)."""
        if not data:
            return False
        usable = len(data) - (len(data) % 2)
        if usable <= 0:
            return False
        samples = np.frombuffer(data[:usable], dtype=np.int16).astype(np.float64)
        rms = math.sqrt(float(np.mean(samples * samples)))
        return rms > self.energy_threshold

    #: Shared, echo-cancelled microphone (voice/mic_hub.py), set by the app. None = own PyAudio stream.
    mic_hub: object | None = None

    def _open_input(self) -> object:
        """A microphone stream: the shared echo-cancelled one when available."""
        hub = self.__dict__.get("mic_hub")
        if hub is not None:
            return hub.open_stream()  # type: ignore[attr-defined]
        return self.pa.open(format=pyaudio.paInt16, channels=1, rate=self.sample_rate, input=True,
                            frames_per_buffer=self.chunk_size)

    def stop_recording(self) -> None:
        """Ask an in-progress record_until_silence() to stop (thread-safe)."""
        self.recording = False

    #: Trailing silence that ends an utterance: Silero marks the end of speech precisely, so
    #: it needs less margin than the energy threshold (which also has to ride out quiet syllables).
    VAD_SILENCE_SECONDS = 0.9
    ENERGY_SILENCE_SECONDS = 1.5

    def _speech_detector(self) -> object | None:
        """Silero VAD (sherpa-onnx), loaded once; None when the model or runtime is missing."""
        if self.__dict__.get("_vad_failed"):
            return None
        vad = self.__dict__.get("_vad")
        if vad is not None:
            return vad
        path = self.__dict__.get("_vad_model_path")
        if not path:
            return None
        try:
            import os

            import sherpa_onnx

            if not os.path.exists(path):
                raise FileNotFoundError(path)
            cfg = sherpa_onnx.VadModelConfig()
            cfg.silero_vad.model = path
            cfg.silero_vad.threshold = 0.5
            cfg.silero_vad.min_silence_duration = 0.25
            cfg.silero_vad.min_speech_duration = 0.2
            cfg.silero_vad.window_size = 512
            cfg.sample_rate = self.sample_rate
            cfg.num_threads = 1
            vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)
            self._vad = vad
            logger.info("Silero VAD ready")
            return vad
        except Exception as e:
            self._vad_failed = True
            logger.info("Silero VAD unavailable (%s); using the energy threshold", e)
            return None

    @staticmethod
    def _vad_is_speech(vad: object, data: bytes) -> bool:
        usable = len(data) - (len(data) % 2)
        samples = np.frombuffer(data[:usable], dtype=np.int16).astype(np.float32) / 32768.0
        vad.accept_waveform(samples)  # type: ignore[attr-defined]
        speech = bool(vad.is_speech_detected())  # type: ignore[attr-defined]
        while not vad.empty():  # type: ignore[attr-defined]
            vad.pop()  # type: ignore[attr-defined]  # finished segments aren't needed: we keep the PCM ourselves
        return speech

    def record_until_silence(
        self,
        silence_duration_seconds: float | None = None,
        max_seconds: float = 15.0,
        no_speech_timeout: float = 6.0,
        stop_event: threading.Event | None = None,
        on_partial: Callable[[bytes], None] | None = None,
        partial_interval: float = 2.5,
        preroll: bytes = b"",
    ) -> bytes:
        """Record audio until silence is detected for a specific duration.

        Args:
            silence_duration_seconds: Trailing silence that ends the utterance
                (default 0.9 s with the Silero VAD, 1.5 s with the energy threshold).
            max_seconds: Hard cap on total recording time.
            no_speech_timeout: Give up if no speech starts within this time.
            stop_event: Optional event; when set, recording stops early
                (race-free alternative to clearing ``self.recording``).
            on_partial: Called with the PCM captured so far every
                ``partial_interval`` seconds of speech (for live partial
                transcripts). Runs on the recording thread.
            partial_interval: Seconds of captured speech between partials.
            preroll: Audio already captured (16-bit mono PCM), processed before the
                microphone: the words said right after the wake phrase, while this
                recorder was starting.

        Returns:
            Raw 16-bit mono PCM at ``self.sample_rate``, or b"" if no speech
            was detected.
        """
        self._ensure_voice_state()
        vad = self._speech_detector()
        if vad is not None:
            vad.reset()  # type: ignore[attr-defined]
        if silence_duration_seconds is None:
            silence_duration_seconds = self.VAD_SILENCE_SECONDS if vad is not None else self.ENERGY_SILENCE_SECONDS
        pre_roll = 20 if vad is not None else 10  # VAD confirms speech ~0.2 s late: keep the onset
        stream = self._open_input()

        logger.info("Listening...")
        # One recording at a time: a newer one takes over the flag, and this one's cleanup
        # must not switch it off (the wake phrase cancels a follow-up window and starts afresh).
        token = object()
        self._recording_token = token
        self.recording = True

        frames = []
        silence_chunks = 0
        chunk_ms = self.chunk_duration_ms
        max_silence_chunks = int((silence_duration_seconds * 1000) / chunk_ms)
        max_chunks = max(1, int((max_seconds * 1000) / chunk_ms))
        no_speech_chunks = max(1, int((no_speech_timeout * 1000) / chunk_ms))
        partial_chunks = max(1, int((partial_interval * 1000) / chunk_ms)) if on_partial else 0
        total_chunks = 0
        speech_chunks = 0  # chunks captured since speech started

        # Give user time to start speaking (ignore initial silence)
        has_spoken = False

        try:
            chunk_bytes = self.chunk_size * 2
            pending = [preroll[i:i + chunk_bytes] for i in range(0, len(preroll) - chunk_bytes + 1, chunk_bytes)]
            while (self.recording and self.__dict__.get("_recording_token") is token
                   and not (stop_event is not None and stop_event.is_set())):
                data = pending.pop(0) if pending else stream.read(self.chunk_size, exception_on_overflow=False)
                total_chunks += 1
                is_speech = self._vad_is_speech(vad, data) if vad is not None else self._is_speech(data)
                self._emit_level(data)

                if is_speech:
                    has_spoken = True
                    silence_chunks = 0
                    frames.append(data)
                elif has_spoken:
                    silence_chunks += 1
                    frames.append(data)
                    if silence_chunks > max_silence_chunks:
                        break
                else:
                    # Not spoken yet: keep a small pre-roll buffer of silence
                    if len(frames) > pre_roll:
                        frames.pop(0)
                    frames.append(data)
                    if total_chunks >= no_speech_chunks:
                        logger.info("No speech detected within %.1fs.", no_speech_timeout)
                        break

                if has_spoken and partial_chunks and on_partial is not None:
                    speech_chunks += 1
                    if speech_chunks % partial_chunks == 0:
                        try:
                            on_partial(b"".join(frames))
                        except Exception:
                            logger.exception("on_partial callback failed")

                if total_chunks >= max_chunks:
                    logger.info("Max recording duration (%.1fs) reached.", max_seconds)
                    break
        finally:
            stream.stop_stream()
            stream.close()
            if self.__dict__.get("_recording_token") is token:
                self.recording = False
                self._reset_level()
            logger.info("Stopped listening.")

        if not has_spoken:
            return b""
        return b"".join(frames)

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------

    def play_audio(self, wav_bytes: bytes) -> None:
        """Play audio bytes (expects WAV format or raw pcm)."""
        import io
        import wave

        try:
            with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
                stream = self.pa.open(
                    format=self.pa.get_format_from_width(wf.getsampwidth()),
                    channels=wf.getnchannels(),
                    rate=wf.getframerate(),
                    output=True
                )

                data = wf.readframes(1024)
                while data:
                    stream.write(data)
                    data = wf.readframes(1024)

                stream.stop_stream()
                stream.close()
        except Exception as e:
            logger.error(f"Failed to play audio: {e}")

    def _write_with_level(self, stream: object, pcm: bytes, piece_bytes: int) -> bool:
        """Write ``pcm`` in small pieces, updating the level meter.

        Returns False if playback was interrupted via ``_stop_event``.
        """
        piece_bytes = max(2, piece_bytes - (piece_bytes % 2))
        for start in range(0, len(pcm), piece_bytes):
            if self._stop_event.is_set():
                return False
            piece = pcm[start:start + piece_bytes]
            self._emit_level(piece)
            stream.write(piece)  # type: ignore[attr-defined]
        return True

    #: Cut a long first sentence at a comma so speech starts sooner (synthesis time grows
    #: with length: ~0.3 s for a short clause vs ~1.8 s for a 20-word sentence with Kokoro).
    FIRST_PIECE_CHARS = 60

    @staticmethod
    def split_for_speech(text: str, first_max: int = 60) -> list[str]:
        """Sentences to synthesize one by one; a long first sentence is split at a comma."""
        import re

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()] or [text.strip()]
        first = sentences[0]
        if len(first) > first_max:
            cut = first.find(", ", 15)
            if 0 < cut < len(first) - 15:
                sentences[0:1] = [first[: cut + 1], first[cut + 2:]]
        return sentences

    @staticmethod
    def _voice_sample_rate(voice: object) -> int:
        config = getattr(voice, "config", None)
        if hasattr(config, "sample_rate"):
            return int(config.sample_rate)  # type: ignore[union-attr]
        if isinstance(config, dict):
            return int(config.get("audio", {}).get("sample_rate", 16000))
        return 16000

    def speak(self, text: str) -> None:
        """Synthesize and play speech (Kokoro, or Piper as the fallback).

        A producer thread synthesizes the next sentence while the current one plays, so
        there's no gap between sentences. The output stream opens with the first audio, and
        `speaking` flips True only then (barge-in calibrates on real playback, not silence).
        """
        import re

        if self.mute:
            return

        # Strip markdown symbols so the voice doesn't pronounce them (e.g., "asterisk")
        text = re.sub(r"[*_#~`>]", "", text)
        if not text.strip():
            return

        self._ensure_voice_state()
        if not self._voice_loaded.is_set():
            logger.info("Waiting for the TTS model to finish loading...")
            self._voice_loaded.wait(timeout=15.0)
        voice = self.__dict__.get("_voice")
        if voice is None:
            logger.warning("TTS model is not loaded. Cannot speak.")
            return

        sentences = self.split_for_speech(text, self.FIRST_PIECE_CHARS)
        sample_rate = self._voice_sample_rate(voice)
        pieces: queue.Queue[bytes | None] = queue.Queue()

        def produce() -> None:
            try:
                for sentence in sentences:
                    if self._stop_event.is_set():
                        break
                    logger.info("Synthesizing: %s...", sentence[:40])
                    for chunk in voice.synthesize(sentence):
                        if self._stop_event.is_set():
                            break
                        pieces.put(chunk.audio_int16_bytes)
            except Exception as e:
                logger.error("TTS synthesis failed: %s", e)
            finally:
                pieces.put(None)

        threading.Thread(target=produce, name="tts-synth", daemon=True).start()
        piece_bytes = int(sample_rate * self.TTS_PIECE_MS / 1000) * 2
        stream = None
        started = False
        try:
            while not self._stop_event.is_set():
                try:
                    pcm = pieces.get(timeout=0.1)
                except queue.Empty:
                    continue
                if pcm is None:
                    break
                if stream is None:
                    stream = self.pa.open(format=pyaudio.paInt16, channels=1, rate=sample_rate, output=True)
                    started = True
                    self._mark_speaking_start()
                if not self._write_with_level(stream, pcm, piece_bytes):
                    break
        except Exception as e:
            logger.error(f"TTS failed: {e}")
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if started:
                self.level = 0.0
                self._mark_playback_done()

    def close(self):
        self.pa.terminate()
