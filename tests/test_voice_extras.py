"""Spoken replies (yes/no/always, "that's all"), the Kokoro voice wrapper, sentence
splitting for faster first audio, and the Silero VAD path in record_until_silence."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from newgen.experience.audio_manager import AudioManager
from newgen.experience.voice.replies import classify_reply, is_dismissal
from newgen.providers.local.kokoro_tts import DEFAULT_MODEL_DIR, VOICES, KokoroVoice


@pytest.mark.parametrize("text, expected", [
    ("Yes", "yes"),
    ("yeah go ahead", "yes"),
    ("Sure.", "yes"),
    ("okay do it", "yes"),
    ("Approve", "yes"),
    ("No.", "no"),
    ("nope", "no"),
    ("Don't do that", "no"),
    ("wait, stop", "no"),
    ("yes but don't delete anything", "no"),  # a "no" anywhere wins
    ("never mind", "no"),
    ("Yes, always", "always"),
    ("allow for this session", "always"),
    ("yes and don't ask again", "always"),
    ("banana bread", None),
    ("", None),
    ("um", None),
    ("yes I think we should probably go and also make another file later", None),  # too long to be an answer
])
def test_classify_reply(text, expected):
    assert classify_reply(text) == expected


@pytest.mark.parametrize("text, after_question, expected", [
    ("That's all, thanks", False, True),
    ("stop", False, True),
    ("never mind", False, True),
    ("um", False, True),
    ("", False, True),
    ("thanks", False, True),
    ("okay", False, True),
    ("okay", True, False),     # NewGen asked something: "okay" is the answer
    ("yes please", True, False),
    ("what's the weather tomorrow", False, False),
    ("open notepad", False, False),
])
def test_is_dismissal(text, after_question, expected):
    assert is_dismissal(text, after_question) is expected


# ---------------------------------------------------------------------------
# Kokoro wrapper
# ---------------------------------------------------------------------------


def test_kokoro_unavailable_without_model(tmp_path: Path):
    assert KokoroVoice(model_dir=tmp_path).is_available() is False


def test_kokoro_unknown_voice_falls_back_to_default():
    assert KokoroVoice(voice="not_a_voice").voice == "af_heart"


def test_kokoro_set_voice_reloads_only_for_accent_change():
    v = KokoroVoice(voice="af_heart")
    assert v.set_voice("am_michael", 1.1) is False  # same lexicon: switch speaker in place
    assert v.voice == "am_michael" and v.speed == 1.1
    assert v.set_voice("bf_emma") is True  # British voice needs the British lexicon
    assert v.set_voice("nope") is False and v.voice == "bf_emma"


def test_kokoro_synthesize_converts_float_to_int16():
    v = KokoroVoice()
    calls = []

    class FakeTts:
        sample_rate = 24000

        def generate(self, text, sid, speed):
            calls.append((text, sid, speed))
            return SimpleNamespace(samples=[0.0, 0.5, -1.0, 2.0])  # 2.0 must clip

    v._tts = FakeTts()
    chunks = list(v.synthesize("Hi."))
    pcm = np.frombuffer(chunks[0].audio_int16_bytes, dtype=np.int16)
    assert pcm.tolist() == [0, 16383, -32767, 32767]
    assert calls == [("Hi.", VOICES["af_heart"], 1.0)]


@pytest.mark.skipif(not KokoroVoice().is_available(), reason="Kokoro model not installed")
def test_kokoro_real_model_speaks():
    v = KokoroVoice(model_dir=DEFAULT_MODEL_DIR, num_threads=2)
    v.load()
    pcm = b"".join(c.audio_int16_bytes for c in v.synthesize("Hello there."))
    seconds = len(pcm) / 2 / v.config.sample_rate
    assert 0.4 < seconds < 3.0


# ---------------------------------------------------------------------------
# AudioManager: speech splitting, voice switching, VAD
# ---------------------------------------------------------------------------


def test_split_for_speech_cuts_long_first_sentence_at_a_comma():
    parts = AudioManager.split_for_speech(
        "I created table.py in your Documents folder, and it prints the multiplication table. Run it?")
    assert parts == ["I created table.py in your Documents folder,",
                     "and it prints the multiplication table.", "Run it?"]
    assert AudioManager.split_for_speech("Done! Short one.") == ["Done!", "Short one."]


def test_configure_voice_switches_kokoro_speaker_without_reloading():
    am = AudioManager.__new__(AudioManager)
    am._voice = KokoroVoice(voice="af_heart")
    am._voice_choice = ("kokoro", "af_heart", 1.0)
    started = []
    am._preload_voice = lambda: started.append(1)  # type: ignore[method-assign]
    am.configure_voice("kokoro", "am_michael", 1.15)
    assert am._voice.voice == "am_michael" and am._voice.speed == 1.15
    assert started == []  # no model reload


class FakeVad:
    """Says 'speech' for chunks whose first sample is non-zero."""

    def __init__(self):
        self.resets = 0
        self._speech = False

    def reset(self):
        self.resets += 1

    def accept_waveform(self, samples):
        self._speech = bool(samples.size and samples[0] != 0)

    def is_speech_detected(self):
        return self._speech

    def empty(self):
        return True


class ChunkStream:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def read(self, n, exception_on_overflow=False):
        return self.chunks.pop(0) if self.chunks else b"\x00\x00" * n

    def stop_stream(self):
        pass

    def close(self):
        pass


def test_record_until_silence_uses_vad_and_its_shorter_silence():
    am = AudioManager.__new__(AudioManager)
    am.sample_rate, am.chunk_duration_ms, am.chunk_size = 16000, 30, 480
    am.energy_threshold = 300
    am.recording = False
    vad = FakeVad()
    am._vad = vad
    loud_but_not_speech = (np.full(480, 0, np.int16)).tobytes()
    speech = np.full(480, 1000, np.int16).tobytes()
    silence = np.zeros(480, np.int16).tobytes()
    chunks = [loud_but_not_speech] * 3 + [speech] * 5 + [silence] * 60
    stream = ChunkStream(chunks)
    am.pa = SimpleNamespace(open=lambda **kw: stream)
    pcm = am.record_until_silence(stop_event=threading.Event())
    assert vad.resets == 1
    assert pcm  # speech was captured
    # ended after ~0.9 s of silence (30 chunks), not the 1.5 s energy default (50)
    silence_chunks_used = len(chunks) - len(stream.chunks) - 8
    assert 28 <= silence_chunks_used <= 33
