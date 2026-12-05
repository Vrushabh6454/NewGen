"""The shared microphone: fan-out to several listeners, PyAudio-style reads, fallbacks."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from newgen.experience.voice.mic_hub import CHUNK, MicHub


class CountingSource:
    """Each read returns the next block of a ramp, so listeners can check order and gaps."""

    def __init__(self) -> None:
        self.n = 0
        self.closed = False

    def read(self, frames: int) -> bytes:
        threading.Event().wait(0.002)
        block = (np.arange(self.n, self.n + frames) % 30000).astype(np.int16)
        self.n += frames
        return block.tobytes()

    def close(self) -> None:
        self.closed = True


def test_every_listener_gets_the_same_continuous_audio():
    source = CountingSource()
    hub = MicHub(source_factory=lambda: source)
    a, b = hub.open_stream(), hub.open_stream()
    try:
        first_a = np.frombuffer(a.read(480), np.int16)
        first_b = np.frombuffer(b.read(1280), np.int16)
        assert np.all(np.diff(first_a) == 1) and np.all(np.diff(first_b) == 1)  # no gaps inside a read
        more_a = np.frombuffer(a.read(480), np.int16)
        assert more_a[0] == first_a[-1] + 1  # consecutive reads continue where they left off
    finally:
        a.close()
        b.close()
        hub.stop()
    assert source.closed


def test_closed_stream_stops_receiving_and_raises():
    hub = MicHub(source_factory=CountingSource)
    s = hub.open_stream()
    s.read(CHUNK)
    s.close()
    with pytest.raises(OSError):
        s.read(CHUNK)
    hub.stop()


def test_source_failure_surfaces_as_a_read_error():
    def broken():
        raise OSError("no microphone")

    hub = MicHub(source_factory=broken)
    s = hub.open_stream()
    assert "no microphone" in hub.error
    with pytest.raises(OSError):
        s.read(CHUNK)
    hub.stop()


def test_falls_back_to_the_plain_mic_when_echo_cancelling_stops(monkeypatch):
    """The echo canceller can stop delivering audio (seen: error 0x87CC000A); keep listening."""
    hub = MicHub()
    opened: list[str] = []

    def fake_open():
        if hub.use_echo_cancel:
            opened.append("echo")
            hub.echo_cancelled = True

            def broken(n):
                raise OSError("Echo canceller read failed (HRESULT 0x87CC000A)")

            return broken, lambda: None
        opened.append("plain")
        hub.echo_cancelled = False
        return CountingSource().read, lambda: None

    monkeypatch.setattr(hub, "_open_source", fake_open)
    monkeypatch.setattr(hub._stop, "wait", lambda t=None: False)  # no 0.2 s pauses in the test
    s = hub.open_stream()
    try:
        assert len(s.read(480)) == 960  # audio keeps coming, from the plain mic
    finally:
        hub.stop()
    assert opened == ["echo", "plain"] and not hub.echo_cancelled and "0x87CC000A" in hub.error


def test_echo_cancelling_is_retried_after_a_fallback(monkeypatch):
    hub = MicHub()
    hub.ECHO_CANCEL_RETRY_SECONDS = 0.05
    state = {"echo_reads": 0}

    def fake_open():
        if hub.use_echo_cancel:
            hub.echo_cancelled = True

            def broken(n):
                raise OSError("Echo canceller read failed (HRESULT 0x87CC000A)")

            return broken, lambda: None
        hub.echo_cancelled = False
        return CountingSource().read, lambda: None

    def fake_retry():
        hub.echo_cancelled = True
        hub.use_echo_cancel = True

        def good(n):
            state["echo_reads"] += 1
            threading.Event().wait(0.002)
            return bytes(n * 2)

        return good, lambda: None

    monkeypatch.setattr(hub, "_open_source", fake_open)
    monkeypatch.setattr(hub, "_retry_echo_cancel", fake_retry)
    monkeypatch.setattr(hub._stop, "wait", lambda t=None: False)
    s = hub.open_stream()
    try:
        for _ in range(200):
            s.read(CHUNK)
            if state["echo_reads"]:
                break
    finally:
        hub.stop()
    assert hub.echo_cancelled and state["echo_reads"] > 0  # back on the echo-cancelled mic


def test_keyword_listener_survives_a_microphone_error():
    from newgen.experience.voice.keyword_listener import KeywordListener

    class FlakyHub:
        def __init__(self) -> None:
            self.opens = 0

        def open_stream(self):
            self.opens += 1
            hub = self

            class S:
                def read(self, n):
                    if hub.opens == 1:
                        raise OSError("No audio from the microphone")
                    threading.Event().wait(0.01)
                    return bytes(n * 2)

                def close(self):
                    pass

            return S()

    class Spotter:
        def create_stream(self):
            return self

        def accept_waveform(self, rate, samples):
            pass

        def is_ready(self, stream):
            return False

    flaky = FlakyHub()
    listener = KeywordListener(lambda k: None, spotter_factory=Spotter, mic_hub=flaky)
    listener._stop.wait = lambda t=None: listener._stop.is_set()  # type: ignore[method-assign]
    try:
        assert listener.start()
        for _ in range(100):
            if flaky.opens >= 2:
                break
            threading.Event().wait(0.02)
        assert flaky.opens >= 2 and listener.is_running  # reopened the mic instead of stopping
    finally:
        listener.stop()


def test_audio_manager_records_from_the_hub():
    from newgen.experience.audio_manager import AudioManager

    class Speech:
        def read(self, frames: int) -> bytes:
            threading.Event().wait(0.001)
            return np.full(frames, 4000, np.int16).tobytes()

        def close(self) -> None:
            pass

    am = AudioManager.__new__(AudioManager)
    am.sample_rate, am.chunk_duration_ms, am.chunk_size = 16000, 30, 480
    am.energy_threshold = 300
    am.recording = False
    am.pa = None  # must not be used: the hub provides the microphone
    hub = MicHub(source_factory=Speech)
    am.mic_hub = hub
    try:
        pcm = am.record_until_silence(max_seconds=0.3)
    finally:
        hub.stop()
    assert len(pcm) >= 480 * 2 * 9  # ~0.3 s of the hub's audio


def test_a_new_recording_is_not_stopped_by_the_old_one_finishing():
    """'Hey NewGen' in the follow-up window cancels that recording and starts a new one; the old
    recording's cleanup used to clear the shared flag and end the new one at once."""
    from newgen.experience.audio_manager import AudioManager

    am = AudioManager.__new__(AudioManager)
    am.sample_rate, am.chunk_duration_ms, am.chunk_size = 16000, 30, 480
    am.energy_threshold = 300
    am.recording = False
    class Quiet:
        def read(self, frames: int) -> bytes:
            threading.Event().wait(frames / 16000)  # real time
            return bytes(frames * 2)

        def close(self) -> None:
            pass

    am.mic_hub = MicHub(source_factory=Quiet)  # silence: recordings end on their no-speech timeout
    old_stop, results = threading.Event(), {}

    def old():
        results["old"] = am.record_until_silence(stop_event=old_stop, no_speech_timeout=5.0)

    t_old = threading.Thread(target=old)
    t_old.start()
    threading.Event().wait(0.2)
    new_started = threading.Event()

    def new():
        new_started.set()
        start = threading.Event()
        results["t0"] = __import__("time").monotonic()
        results["new"] = am.record_until_silence(no_speech_timeout=1.0)
        results["t1"] = __import__("time").monotonic()
        _ = start

    t_new = threading.Thread(target=new)
    t_new.start()
    new_started.wait(1.0)
    threading.Event().wait(0.1)
    old_stop.set()  # the old (follow-up) recording is cancelled and cleans up
    t_old.join(3.0)
    t_new.join(5.0)
    am.mic_hub.stop()
    assert results["t1"] - results["t0"] >= 0.9  # the new one listened for its full second


def test_keyword_listener_reads_the_hub():
    from newgen.experience.voice.keyword_listener import KeywordListener

    spotted = []
    done = threading.Event()

    class Spotter:
        def __init__(self) -> None:
            self.frames = 0

        def create_stream(self):
            return self

        def accept_waveform(self, rate, samples):
            self.frames += 1

        def is_ready(self, stream):
            return self.frames == 3

        def decode_stream(self, stream):
            self.frames += 1

        def get_result(self, stream):
            return "wake"

        def reset_stream(self, stream):
            pass

    def on_phrase(kind: str) -> None:
        spotted.append(kind)
        done.set()

    hub = MicHub(source_factory=CountingSource)
    listener = KeywordListener(on_phrase, spotter_factory=Spotter, mic_hub=hub)
    try:
        assert listener.start()
        assert done.wait(3.0)
    finally:
        listener.stop()
        hub.stop()
    assert spotted == ["wake"]
