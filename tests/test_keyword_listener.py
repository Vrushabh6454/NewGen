"""Voice phrases ("Hey NewGen", "Sleep NewGen", "Shutdown NewGen") with a fake spotter,
plus the transcript helpers and the audio hand-over after the wake phrase."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from newgen.experience.voice.keyword_listener import (
    DEFAULT_MODEL_DIR,
    KeywordListener,
    bpe_encode,
    keywords_text,
    read_bpe_scores,
)
from newgen.experience.voice.replies import strip_wake_phrase, system_phrase


class FakeStream:
    def __init__(self) -> None:
        self.samples = 0

    def accept_waveform(self, rate: int, samples: np.ndarray) -> None:
        self.samples += samples.size


class FakeSpotter:
    """Reports the scripted result after each frame (None = nothing heard)."""

    def __init__(self, results: list[str | None]) -> None:
        self.results = list(results)
        self._ready = False
        self.resets = 0

    def create_stream(self) -> FakeStream:
        return FakeStream()

    def is_ready(self, stream: FakeStream) -> bool:
        ready, self._ready = self._ready, False
        return ready

    def decode_stream(self, stream: FakeStream) -> None:
        pass

    def get_result(self, stream: FakeStream) -> str:
        return self.results.pop(0) or "" if self.results else ""

    def reset_stream(self, stream: FakeStream) -> None:
        self.resets += 1

    def frame(self) -> None:
        self._ready = True


def frame(value: int = 0) -> bytes:
    return np.full(1280, value, np.int16).tobytes()


def run(listener: KeywordListener, spotter: FakeSpotter, frames: int) -> list[str]:
    stream = spotter.create_stream()
    fired: list[str] = []
    for i in range(frames):
        spotter.frame()
        fired += listener.feed(spotter, stream, frame(i))
    return fired


def make(results: list[str | None]) -> tuple[KeywordListener, FakeSpotter, list[str]]:
    heard: list[str] = []
    spotter = FakeSpotter(results)
    listener = KeywordListener(heard.append, spotter_factory=lambda: spotter)
    return listener, spotter, heard


def test_phrases_fire_their_kind():
    listener, spotter, heard = make([None, "@wake", None, "sleep", "shutdown"])
    assert run(listener, spotter, 5) == ["wake", "sleep", "shutdown"]
    assert heard == ["wake", "sleep", "shutdown"]
    assert spotter.resets == 3


def test_refractory_stops_one_utterance_firing_twice():
    listener, spotter, heard = make(["wake", "wake"])
    run(listener, spotter, 2)
    assert heard == ["wake"]


def test_listening_hold_mutes_wake_but_not_sleep_or_shutdown():
    listener, spotter, heard = make(["wake", "sleep", "shutdown"])
    listener.hold("listening")
    run(listener, spotter, 3)
    assert heard == ["sleep", "shutdown"]


def test_speaking_and_command_holds_do_not_mute_wake():
    """'Hey NewGen' must work while NewGen talks or works (it interrupts)."""
    listener, spotter, heard = make(["wake"])
    listener.hold("speaking")
    listener.hold("command")
    assert not listener.paused
    run(listener, spotter, 1)
    assert heard == ["wake"]
    listener.hold("listening")
    assert listener.paused
    listener.release("listening")
    assert not listener.paused and listener.holds() == {"speaking", "command"}


def test_audio_after_wake_is_handed_to_the_recorder():
    listener, spotter, _ = make(["wake", None, None])
    stream = spotter.create_stream()
    for value in (1, 2, 3):  # frame 1 carries the phrase; 2 and 3 come after it
        spotter.frame()
        listener.feed(spotter, stream, frame(value))
    audio = np.frombuffer(listener.take_audio_since_wake(), np.int16)
    assert audio.size == 2 * 1280 and set(audio.tolist()) == {2, 3}
    assert listener.take_audio_since_wake() == b""  # taken once


def test_wake_audio_is_dropped_if_nobody_takes_it():
    listener, spotter, _ = make(["wake"] + [None] * 3)
    now = [100.0]
    listener._clock = lambda: now[0]
    run(listener, spotter, 2)
    now[0] += listener.WAKE_CAPTURE_SECONDS + 1
    run(listener, spotter, 2)
    assert listener.take_audio_since_wake() == b""


def test_runs_on_a_thread_with_an_audio_source():
    heard: list[str] = []
    done = threading.Event()
    spotter = FakeSpotter(["wake"])
    spotter.is_ready = lambda stream: bool(spotter.results)  # type: ignore[method-assign]

    def on_phrase(kind: str) -> None:
        heard.append(kind)
        done.set()

    listener = KeywordListener(on_phrase, spotter_factory=lambda: spotter, audio_source=[frame()] * 3)
    assert listener.start()
    assert done.wait(2.0)
    listener.join(2.0)
    assert heard == ["wake"]


def test_unavailable_without_model(tmp_path):
    listener = KeywordListener(lambda k: None, model_dir=tmp_path)
    assert listener.available is False
    assert "setup" in listener.unavailable_reason
    assert listener.start() is False


def test_unigram_split_picks_the_best_scoring_pieces():
    scores = {"▁": -5.0, "▁HE": -3.0, "Y": -2.0, "▁HEY": -9.0, "▁NEW": -3.0, "▁G": -3.0, "EN": -2.0,
              "▁GEN": -8.0, "N": -4.0, "E": -4.0, "W": -4.0, "G": -4.0, "H": -4.0}
    # ▁HE + Y (-5) beats ▁HEY (-9); ▁G + EN (-5) beats ▁GEN (-8)
    assert bpe_encode("hey new gen", scores) == ["▁HE", "Y", "▁NEW", "▁G", "EN"]
    with pytest.raises(ValueError):
        bpe_encode("zz", {"▁HEY": -1.0})


@pytest.mark.skipif(not (DEFAULT_MODEL_DIR / "bpe.model").exists(), reason="keyword model not installed")
def test_split_matches_the_models_own_keyword_examples():
    """keywords.txt in the model folder was made with sentencepiece; we must split the same way."""
    scores = read_bpe_scores(str(DEFAULT_MODEL_DIR / "bpe.model"))
    raw = [l.strip() for l in open(DEFAULT_MODEL_DIR / "keywords_raw.txt", encoding="utf-8") if l.strip()]
    ref = [l.split(" :")[0].split(" @")[0].strip()
           for l in open(DEFAULT_MODEL_DIR / "keywords.txt", encoding="utf-8") if l.strip()]
    assert raw and [" ".join(bpe_encode(r, scores)) for r in raw] == ref


@pytest.mark.skipif(not (DEFAULT_MODEL_DIR / "tokens.txt").exists(), reason="keyword model not installed")
def test_keywords_file_for_the_real_model():
    text = keywords_text({"wake": ["hey new gen"], "shutdown": ["shutdown new gen"]},
                         str(DEFAULT_MODEL_DIR / "tokens.txt"), str(DEFAULT_MODEL_DIR / "bpe.model"))
    lines = text.strip().splitlines()
    assert lines[0].endswith("@wake") and lines[1].endswith("@shutdown")
    assert "#0.35" in lines[1]  # shutdown needs the clearest match


@pytest.mark.parametrize("heard", [
    # How Parakeet actually wrote "Hey NewGen" said by Kokoro voices
    "Hey Nujen.", "Hainu Gen, open notepad.", "Knu Jan Open Notepad", "Inugen open notepad.",
    "Ainu Gen, open notepad.", "Hei Nu Jen open notepad.", "Hey Nu Jem.", "He new gen.", "Hainujen.",
    "Hei Nu Jian open notepad.", "Okay NewGen open chrome",
])
def test_wake_phrase_matches_how_speech_recognition_spells_it(heard):
    assert strip_wake_phrase(heard) != heard


@pytest.mark.parametrize("ordinary", [
    "I'm New Jin, your desktop assistant.", "Hey, can you open the new document?", "Hey Jen, how are you doing?",
    "This new gene therapy is promising.", "Hey Newton, the apple fell.", "Hey, new game tonight?",
    "New York is big", "Hi", "Okay, I've closed the notepad window.",
])
def test_ordinary_speech_is_not_the_wake_phrase(ordinary):
    assert strip_wake_phrase(ordinary) == ordinary


@pytest.mark.parametrize("heard", ["Any engine.", "And Eugene.", "And using", "Eh Nugen.", "Hey Nusian."])
def test_users_own_misheard_wake_phrases_count_when_said_alone(heard):
    from newgen.experience.voice.replies import is_loose_wake

    assert is_loose_wake(heard, 1.0)
    assert not is_loose_wake(heard, 2.5)  # too long to be just the wake phrase


@pytest.mark.parametrize("ordinary", ["Anyone?", "I knew then.", "Yes.", "Anything else?", "Hey Jen.", "Any news?",
                                      "Stop.", "Something else", "And then?", "In jail.", "Energy.", "Hey, nice one"])
def test_loose_wake_ignores_ordinary_short_speech(ordinary):
    from newgen.experience.voice.replies import is_loose_wake

    assert not is_loose_wake(ordinary, 1.0)


@pytest.mark.parametrize("text, expected", [
    ("Stop.", True), ("cancel that", True), ("Never mind.", True), ("Hey NewGen, stop.", True),
    ("stop the music", False), ("cancel my meeting tomorrow", False), ("open notepad", False),
])
def test_stop_request(text, expected):
    from newgen.experience.voice.replies import is_stop_request

    assert is_stop_request(text) is expected


class FakeCheck:
    """Stands in for SpokenPhraseCheck: remembers what it was fed, reports on demand."""

    def __init__(self, transcribe, on_result) -> None:
        self.on_result = on_result
        self.fed = 0
        self.resets = 0

    def feed(self, samples) -> None:
        self.fed += 1

    def reset(self) -> None:
        self.resets += 1

    def close(self) -> None:
        pass


def test_transcription_check_catches_what_the_spotter_missed():
    heard: list[str] = []
    spotter = FakeSpotter([None] * 4)
    listener = KeywordListener(heard.append, spotter_factory=lambda: spotter, transcribe=lambda pcm: "",
                               check_factory=FakeCheck)
    listener._start_check()
    run(listener, spotter, 2)
    check = listener._check
    assert check.fed == 2
    check.on_result("wake", "open notepad")  # "Hey NewGen, open Notepad" in one breath
    assert heard == ["wake:open notepad"]
    check.on_result("wake", "")  # the same utterance reported again: not twice
    assert heard == ["wake:open notepad"]


def test_transcription_check_skips_while_recording_and_not_counted_twice():
    heard: list[str] = []
    spotter = FakeSpotter(["wake", None, None])
    listener = KeywordListener(heard.append, spotter_factory=lambda: spotter, transcribe=lambda pcm: "",
                               check_factory=FakeCheck)
    listener._start_check()
    run(listener, spotter, 1)  # the spotter heard it first
    listener._check.on_result("wake", "")  # the check reports the same phrase a moment later
    assert heard == ["wake"]
    listener.hold("listening")  # the bridge is recording now
    run(listener, spotter, 2)
    assert listener._check.fed == 1  # nothing transcribed while a recording hears the user itself
    listener.release("listening")
    run(listener, spotter, 0)


def test_check_does_not_transcribe_newgen_itself_without_echo_cancelling():
    spotter = FakeSpotter([None, None])
    listener = KeywordListener(lambda k: None, spotter_factory=lambda: spotter, transcribe=lambda pcm: "",
                               check_factory=FakeCheck)
    listener._start_check()
    listener.hold("speaking")
    run(listener, spotter, 1)
    assert listener._check.fed == 0
    listener._mic_hub = SimpleNamespace(echo_cancelled=True)  # its own voice is removed: fine
    run(listener, spotter, 1)
    assert listener._check.fed == 1


@pytest.mark.parametrize("text, expected", [
    ("Hey NewGen, open Notepad.", "open Notepad."),
    ("hey new gen what time is it", "what time is it"),
    ("open notepad", "open notepad"),
    ("Hey there, open it", "Hey there, open it"),
])
def test_strip_wake_phrase(text, expected):
    assert strip_wake_phrase(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Sleep NewGen.", "sleep"),
    ("go to sleep new gen", "sleep"),
    ("Shutdown NewGen", "shutdown"),
    ("shut down newgen", "shutdown"),
    ("sleep now", None),
    ("shutdown the pc", None),
    ("what does sleep newgen do", None),
])
def test_system_phrase(text, expected):
    assert system_phrase(text) == expected


def test_record_until_silence_uses_preroll_first():
    from newgen.experience.audio_manager import AudioManager

    am = AudioManager.__new__(AudioManager)
    am.sample_rate, am.chunk_duration_ms, am.chunk_size = 16000, 30, 480
    am.energy_threshold = 300
    am.recording = False
    reads: list[int] = []

    class Stream:
        def read(self, n, exception_on_overflow=False):
            reads.append(n)
            return np.zeros(n, np.int16).tobytes()

        def stop_stream(self):
            pass

        def close(self):
            pass

    am.pa = SimpleNamespace(open=lambda **kw: Stream())
    speech = np.full(480 * 10, 3000, np.int16).tobytes()  # 0.3 s already said after the wake phrase
    pcm = am.record_until_silence(preroll=speech, silence_duration_seconds=0.3)
    assert pcm.startswith(speech[:960])  # the words said before the recorder opened are kept
    assert len(reads) >= 10  # then it listened to the microphone until the silence
