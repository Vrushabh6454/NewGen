"""Voice input tests — no audio hardware or network required."""

from __future__ import annotations

import io
import math
import queue
import struct
import threading
import time
import wave
from types import SimpleNamespace

import pytest

from newgen.experience.audio_manager import AudioManager
from newgen.experience.voice.levels import level_from_pcm, rms_int16, rms_to_level
from newgen.providers.gemini.stt import GeminiSTTProvider, pcm_to_wav
from newgen.providers.interfaces import STTProvider
from newgen.providers.local.stt import LocalSTTProvider

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeModels:
    def __init__(self, text: str = "open notepad", usage=None) -> None:
        self.text = text
        self.usage = usage
        self.calls: list[dict] = []

    async def generate_content(self, model, contents):
        self.calls.append({"model": model, "contents": contents})
        return SimpleNamespace(text=f"  {self.text}\n", usage_metadata=self.usage)


def make_fake_client(models: FakeModels):
    return SimpleNamespace(aio=SimpleNamespace(models=models))


class FakeGovernor:
    def __init__(self, allow: bool = True) -> None:
        self.allow = allow
        self.checked: list[str] = []
        self.recorded: list[dict] = []

    def can_make_call(self, call_type: str = "text") -> bool:
        self.checked.append(call_type)
        return self.allow

    def record_usage(self, tokens: int = 0, cost_usd: float = 0.0, call_type: str = "text") -> None:
        self.recorded.append({"tokens": tokens, "cost_usd": cost_usd, "call_type": call_type})


def pcm_samples(values: list[int]) -> bytes:
    return struct.pack(f"<{len(values)}h", *values)


# ---------------------------------------------------------------------------
# GeminiSTTProvider
# ---------------------------------------------------------------------------


def test_gemini_stt_implements_interface():
    provider = GeminiSTTProvider(api_key="")
    assert isinstance(provider, STTProvider)
    assert provider.is_available() is False
    assert "gemini" in provider.get_name()


async def test_gemini_stt_sends_valid_wav_and_returns_text():
    models = FakeModels(text="open notepad", usage=SimpleNamespace(total_token_count=42))
    governor = FakeGovernor()
    provider = GeminiSTTProvider(api_key="fake", model="gemini-test", cost_governor=governor)
    provider._client = make_fake_client(models)

    pcm = pcm_samples([0, 1000, -1000, 32767, -32768] * 320)
    text = await provider.transcribe(pcm)

    assert text == "open notepad"
    assert len(models.calls) == 1
    call = models.calls[0]
    assert call["model"] == "gemini-test"
    prompt, part = call["contents"]
    assert "Transcribe" in prompt

    blob = part.inline_data
    assert blob.mime_type == "audio/wav"
    with wave.open(io.BytesIO(blob.data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.readframes(wf.getnframes()) == pcm

    assert governor.checked == ["audio"]
    assert governor.recorded == [{"tokens": 42, "cost_usd": 0.0, "call_type": "audio"}]


async def test_gemini_stt_budget_refusal_raises_without_calling_api():
    models = FakeModels()
    governor = FakeGovernor(allow=False)
    provider = GeminiSTTProvider(api_key="fake", cost_governor=governor)
    provider._client = make_fake_client(models)

    try:
        from newgen.governance.cost_budget import BudgetExceededError  # type: ignore[attr-defined]
        expected: type[Exception] = BudgetExceededError
    except ImportError:
        expected = RuntimeError

    with pytest.raises(expected):
        await provider.transcribe(pcm_samples([500] * 160))
    assert models.calls == []
    assert governor.recorded == []


async def test_gemini_stt_empty_audio_returns_empty_string():
    provider = GeminiSTTProvider(api_key="fake")
    provider._client = make_fake_client(FakeModels())
    assert await provider.transcribe(b"") == ""


def test_pcm_to_wav_header():
    wav = pcm_to_wav(pcm_samples([1, 2, 3]))
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"


# ---------------------------------------------------------------------------
# LocalSTTProvider
# ---------------------------------------------------------------------------


def test_local_stt_unavailable_when_whisper_missing(monkeypatch):
    import importlib.util

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == "whisper":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    provider = LocalSTTProvider()
    assert isinstance(provider, STTProvider)
    assert provider.is_available() is False


async def test_local_stt_raises_when_whisper_missing(monkeypatch):
    provider = LocalSTTProvider()
    monkeypatch.setattr(provider, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        await provider.transcribe(pcm_samples([100] * 10))


def test_local_stt_pcm_conversion():
    audio = LocalSTTProvider.pcm_to_float32(pcm_samples([0, 16384, -32768]) + b"\x01")
    assert audio.dtype.name == "float32"
    assert list(audio) == [0.0, 0.5, -1.0]


# ---------------------------------------------------------------------------
# AudioManager VAD
# ---------------------------------------------------------------------------


def make_audio_manager() -> AudioManager:
    am = AudioManager.__new__(AudioManager)
    am.energy_threshold = 300
    return am


def test_is_speech_guards_empty_input():
    am = make_audio_manager()
    assert am._is_speech(b"") is False
    assert am._is_speech(b"\x01") is False  # odd single byte, no full sample


def test_is_speech_energy_threshold():
    am = make_audio_manager()
    assert am._is_speech(pcm_samples([0] * 480)) is False
    assert am._is_speech(pcm_samples([5000, -5000] * 240)) is True


class FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def read(self, n, exception_on_overflow=False):
        return self._chunks.pop(0) if self._chunks else b"\x00\x00" * n

    def stop_stream(self):
        pass

    def close(self):
        pass


def _recording_manager(chunks) -> AudioManager:
    am = make_audio_manager()
    am.sample_rate = 16000
    am.chunk_duration_ms = 30
    am.chunk_size = 480
    am.recording = False
    am.pa = SimpleNamespace(open=lambda **kw: FakeStream(chunks))
    return am


def test_record_until_silence_returns_empty_when_no_speech():
    am = _recording_manager([])
    # 0.3s no-speech timeout = 10 chunks of silence, then give up
    assert am.record_until_silence(no_speech_timeout=0.3) == b""
    assert am.recording is False


def test_record_until_silence_respects_max_seconds():
    loud = pcm_samples([5000] * 480)
    am = _recording_manager([loud] * 1000)
    data = am.record_until_silence(max_seconds=0.3)
    assert 0 < len(data) <= 10 * len(loud)


def test_record_until_silence_stop_event():
    import threading

    ev = threading.Event()
    ev.set()
    am = _recording_manager([pcm_samples([5000] * 480)] * 5)
    assert am.record_until_silence(stop_event=ev) == b""


# ---------------------------------------------------------------------------
# AudioManager voice extras: level meter, speaking flag, mute, barge-in, partials
# ---------------------------------------------------------------------------


def sine_pcm(n: int = 480, amplitude: int = 32767, freq: float = 440.0, rate: int = 16000) -> bytes:
    return pcm_samples([int(amplitude * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)])


def _voice_manager(chunks=()) -> AudioManager:
    """AudioManager without hardware, with the voice-extras state initialised."""
    am = _recording_manager(list(chunks))
    am._init_voice_state()
    am.tts_queue = queue.Queue()
    am._stop_event = threading.Event()
    return am


def test_levels_silence_is_zero_and_full_scale_is_one():
    assert level_from_pcm(b"") == 0.0
    assert level_from_pcm(pcm_samples([0] * 480)) == 0.0
    assert rms_to_level(0) == 0.0
    assert rms_to_level(32768) == 1.0
    full_sine = level_from_pcm(sine_pcm())
    assert 0.9 <= full_sine <= 1.0
    quiet = level_from_pcm(pcm_samples([300, -300] * 240))
    assert 0.0 < quiet < full_sine  # soft log curve: quiet speech still visible
    assert rms_int16(pcm_samples([1000, -1000] * 10)) == pytest.approx(1000.0)
    assert rms_int16(b"\x01") == 0.0


def test_compute_level_and_emit_update_attribute():
    am = _voice_manager()
    assert AudioManager.compute_level(pcm_samples([0] * 480)) == 0.0
    am._emit_level(sine_pcm())
    assert am.level > 0.9
    am._reset_level()
    assert am.level == 0.0


def test_level_callback_rate_limited_to_25hz():
    am = _voice_manager()
    now = [100.0]
    am._clock = lambda: now[0]
    got: list[float] = []
    am.set_level_callback(got.append)

    loud = sine_pcm()
    # 100 chunks at 10 ms spacing = 1 s -> at most ~25 callbacks (+1 for the first)
    for _ in range(100):
        am._emit_level(loud)
        now[0] += 0.010
    assert 20 <= len(got) <= 26
    assert all(0.0 <= v <= 1.0 for v in got)

    # reset is forced through regardless of rate limit
    am._reset_level()
    assert got[-1] == 0.0

    am.set_level_callback(None)
    am._emit_level(loud)  # must not raise


def test_level_callback_exceptions_are_swallowed():
    am = _voice_manager()

    def boom(level):
        raise RuntimeError("ui gone")

    am.set_level_callback(boom)
    am._emit_level(sine_pcm(), force=True)  # no exception propagates


def test_record_until_silence_updates_level_and_resets_at_end():
    loud = pcm_samples([5000] * 480)
    am = _voice_manager([loud] * 20)
    seen: list[float] = []
    am.set_level_callback(seen.append)
    am.record_until_silence(max_seconds=0.3)
    assert any(v > 0 for v in seen)
    assert seen[-1] == 0.0
    assert am.level == 0.0


def test_record_until_silence_on_partial_every_interval():
    loud = pcm_samples([5000] * 480)
    # 40 loud chunks = 1.2 s of speech, then silence ends the utterance.
    am = _voice_manager([loud] * 40)
    partials: list[bytes] = []
    data = am.record_until_silence(
        silence_duration_seconds=0.15,
        max_seconds=5.0,
        on_partial=partials.append,
        partial_interval=0.3,  # 10 chunks
    )
    # Partials at 10, 20, 30, 40 speech chunks (+ possibly one during the trailing silence)
    assert 4 <= len(partials) <= 5
    assert len(partials[0]) == 10 * len(loud)
    assert len(partials[1]) == 20 * len(loud)
    assert all(len(a) < len(b) for a, b in zip(partials, partials[1:]))
    assert partials[-1] and data.startswith(partials[0])


def test_record_until_silence_partial_callback_errors_do_not_abort():
    loud = pcm_samples([5000] * 480)
    am = _voice_manager([loud] * 30)
    calls = []

    def bad_partial(pcm):
        calls.append(len(pcm))
        raise ValueError("boom")

    data = am.record_until_silence(max_seconds=0.9, on_partial=bad_partial, partial_interval=0.3)
    assert len(calls) >= 2
    assert len(data) == 30 * len(loud)


def test_record_until_silence_no_partial_without_speech():
    am = _voice_manager([])
    partials = []
    pcm = am.record_until_silence(
        no_speech_timeout=0.3, on_partial=partials.append, partial_interval=0.06
    )
    assert pcm == b""
    assert partials == []


def test_mute_blocks_queue_speak_and_speak():
    am = _voice_manager()
    am._voice_loaded = threading.Event()
    am._voice_loaded.set()
    opened = []
    am.pa = SimpleNamespace(open=lambda **kw: opened.append(kw))

    am.set_mute(True)
    assert am.mute is True
    am.queue_speak("hello there")
    assert am.tts_queue.empty()
    am.speak("hello there")
    assert opened == []  # no output stream was opened

    am.set_mute(False)
    am.queue_speak("hello there")
    assert am.tts_queue.qsize() == 1


def test_set_mute_true_interrupts_current_playback():
    am = _voice_manager()
    am.tts_queue.put("pending")
    am.set_mute(True)
    assert am.tts_queue.empty()
    assert am._stop_event.is_set()


class FakeOutputStream:
    def __init__(self):
        self.written: list[bytes] = []

    def write(self, data):
        self.written.append(data)

    def stop_stream(self):
        pass

    def close(self):
        pass


class FakeVoice:
    """Minimal Piper stand-in: yields one int16 chunk per sentence."""

    def __init__(self, pcm: bytes):
        self.pcm = pcm
        self.config = SimpleNamespace(sample_rate=16000)

    def synthesize(self, sentence):
        yield SimpleNamespace(audio_int16_bytes=self.pcm)


def _speaking_manager(pcm: bytes) -> tuple[AudioManager, FakeOutputStream]:
    am = _voice_manager()
    am._voice_loaded = threading.Event()
    am._voice_loaded.set()
    am._voice = FakeVoice(pcm)
    out = FakeOutputStream()
    am.pa = SimpleNamespace(open=lambda **kw: out)
    am._speaking_end_delay = 0.05
    return am, out


def test_speak_fires_speaking_callbacks_and_level_from_output():
    am, out = _speaking_manager(sine_pcm(1600))  # 100 ms at 16 kHz
    events: list[bool] = []
    done = threading.Event()

    def on_speaking(v):
        events.append(v)
        if v is False:
            done.set()

    am.set_speaking_callback(on_speaking)
    levels: list[float] = []
    am.set_level_callback(levels.append)

    am.speak("Hello world. Second sentence!")
    assert am.speaking is True  # debounced: still speaking right after playback
    assert events == [True]
    assert any(v > 0.9 for v in levels)
    # Output written in ~30 ms pieces (960 bytes), not one blob per sentence
    assert len(out.written) >= 6 and all(len(p) <= 960 for p in out.written)

    assert done.wait(2.0)
    assert events == [True, False]
    assert am.speaking is False
    assert am.level == 0.0


def test_speaking_end_is_debounced_across_sentence_gaps():
    am, _ = _speaking_manager(sine_pcm(480))
    events: list[bool] = []
    am.set_speaking_callback(events.append)

    am.speak("One.")
    am.speak("Two.")  # starts before the 50 ms end timer fires -> no flap
    assert events == [True]
    time.sleep(0.3)
    assert events == [True, False]

    # pending queue item keeps 'speaking' alive even after playback finishes
    am.speak("Three.")
    am.tts_queue.put("queued")
    time.sleep(0.2)
    assert am.speaking is True
    am.tts_queue.get()
    am.tts_queue.task_done()
    am._speaking_end_check()
    assert am.speaking is False
    assert events == [True, False, True, False]


def test_stop_speaking_with_queued_sentences_lets_speaking_end():
    """Regression: stop_speaking() emptied the queue without task_done(), so `speaking`
    stayed True for good and the wake word (paused while speaking) never came back."""
    am, _ = _speaking_manager(sine_pcm(480))
    events: list[bool] = []
    am.set_speaking_callback(events.append)

    am.speak("One.")
    am.tts_queue.put("queued sentence")
    am.tts_queue.put("another one")
    am.stop_speaking()
    assert am.tts_queue.unfinished_tasks == 0
    time.sleep(0.2)
    assert am.speaking is False
    assert events == [True, False]


def test_tts_worker_skipped_utterance_still_ends_speaking():
    am, _ = _speaking_manager(sine_pcm(480))
    events: list[bool] = []
    am.set_speaking_callback(events.append)
    am.speak("One.")
    am._stop_event.set()  # the worker will skip the next item without playing it
    am.tts_queue.put("skipped")
    am._stop_event.set()
    worker = threading.Thread(target=am._tts_worker, daemon=True)
    worker.start()
    time.sleep(0.2)
    am.tts_queue.put(None)
    worker.join(1.0)
    assert events == [True, False]


def test_speak_stops_early_when_stop_event_set():
    am, out = _speaking_manager(sine_pcm(16000))
    am._stop_event.set()
    am.speak("Hello. World.")
    assert out.written == []


class EndingFakeStream(FakeStream):
    """Feeds chunks, then flips speaking off so the monitor loop ends."""

    def __init__(self, am, chunks):
        super().__init__(chunks)
        self.am = am
        self.reads = 0

    def read(self, n, exception_on_overflow=False):
        self.reads += 1
        if not self._chunks:
            self.am._speaking = False
        return super().read(n, exception_on_overflow)


def _barge_manager(chunks):
    am = _voice_manager()
    stream = EndingFakeStream(am, chunks)
    am.pa = SimpleNamespace(open=lambda **kw: stream)
    fired = []
    stopped = []
    am.stop_speaking = lambda: stopped.append(True)  # type: ignore[method-assign]
    # Enable while NOT speaking so no monitor thread spawns; tests drive
    # _barge_monitor() synchronously against the fake stream.
    am.enable_barge_in(lambda: fired.append(True), threshold_scale=2.5)
    am._speaking = True
    return am, stream, fired, stopped


# Tuning lives on AudioManager; 30 ms chunks.
CALIB = AudioManager.BARGE_IN_CALIBRATION_MS // 30
NEED = AudioManager.BARGE_IN_CONSECUTIVE_CHUNKS


def test_barge_in_triggers_once_after_sustained_loud_chunks():
    quiet = pcm_samples([100, -100] * 240)      # ambient during calibration (RMS 100)
    loud = pcm_samples([3000, -3000] * 240)     # > 300*2.5 and > 100*2.5
    chunks = [quiet] * CALIB + [loud] * (NEED + 5)
    am, stream, fired, stopped = _barge_manager(chunks)

    assert am._barge_monitor() is True
    assert fired == [True]
    assert stopped == [True]
    # Stopped as soon as NEED consecutive loud chunks were seen
    assert stream.reads == CALIB + NEED


def test_barge_in_requires_consecutive_chunks_and_ignores_bleed():
    quiet = pcm_samples([100, -100] * 240)
    loud = pcm_samples([3000, -3000] * 240)
    # Loud chunks never NEED in a row -> no trigger
    chunks = [quiet] * CALIB + ([loud] * (NEED - 1) + [quiet]) * 5
    am, stream, fired, stopped = _barge_manager(chunks)
    assert am._barge_monitor() is False
    assert fired == [] and stopped == []

    # Speaker bleed: ambient is loud (RMS 2000) so 3000 (< 2.5x ambient) must not trigger
    bleed = pcm_samples([2000, -2000] * 240)
    am, stream, fired, stopped = _barge_manager([bleed] * CALIB + [loud] * (NEED + 5))
    assert am._barge_monitor() is False
    assert fired == []

    # ...but a genuinely louder voice (> 2.5x ambient) does
    shout = pcm_samples([9000, -9000] * 240)
    am, stream, fired, stopped = _barge_manager([bleed] * CALIB + [shout] * (NEED + 5))
    assert am._barge_monitor() is True
    assert fired == [True]


def test_barge_in_below_threshold_never_triggers():
    quiet = pcm_samples([100, -100] * 240)
    soft = pcm_samples([600, -600] * 240)  # above energy_threshold but below 2.5x
    am, stream, fired, stopped = _barge_manager([quiet] * 10 + [soft] * 20)
    assert am._barge_monitor() is False
    assert fired == [] and stopped == []


def test_barge_in_skipped_when_recording_or_not_speaking_or_disabled():
    loud = pcm_samples([3000, -3000] * 240)
    am, stream, fired, stopped = _barge_manager([loud] * 30)
    am.recording = True
    assert am._barge_monitor() is False
    assert stream.reads == 0  # mic never opened
    am.recording = False

    am._speaking = False
    assert am._barge_monitor() is False
    assert stream.reads == 0

    am._speaking = True
    am.disable_barge_in()
    assert am._barge_monitor() is False
    assert fired == [] and stream.reads == 0


def test_barge_in_monitor_thread_starts_only_while_speaking():
    am = _voice_manager()
    opened = []
    quiet = pcm_samples([0] * 480)

    def open_stream(**kw):
        opened.append(kw)
        return EndingFakeStream(am, [quiet] * 5)

    am.pa = SimpleNamespace(open=open_stream)
    am.enable_barge_in(lambda: None)
    assert opened == []  # not speaking -> mic untouched

    am._mark_speaking_start()
    t = am._barge_thread
    assert t is not None
    t.join(2.0)
    assert len(opened) == 1 and opened[0]["input"] is True
