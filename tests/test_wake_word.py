"""WakeWordListener tests - no microphone, no openwakeword model files."""

from __future__ import annotations

import builtins
import struct
import threading
import time

import numpy as np
import pytest

from newgen.experience.voice.wake_word import BUILTIN_MODELS, WakeWordListener


def frame(value: int = 0, n: int = 1280) -> bytes:
    return struct.pack(f"<{n}h", *([value] * n))


class FakeModel:
    """Returns scripted scores, one per predict() call (0 once exhausted)."""

    def __init__(self, scores):
        self.scores = list(scores)
        self.calls: list[np.ndarray] = []
        self.resets = 0

    def predict(self, x):
        self.calls.append(x)
        s = self.scores.pop(0) if self.scores else 0.0
        return {"hey_jarvis": s}

    def reset(self):
        self.resets += 1


def make_listener(scores, frames, **kw) -> tuple[WakeWordListener, FakeModel, list[float]]:
    model = FakeModel(scores)
    wakes: list[float] = []
    listener = WakeWordListener(
        on_wake=lambda: wakes.append(time.monotonic()),
        audio_source=iter(frames),
        model_factory=lambda: model,
        **kw,
    )
    return listener, model, wakes


# ---------------------------------------------------------------------------
# Detection + refractory
# ---------------------------------------------------------------------------


def test_fires_once_per_detection_with_refractory():
    # 5 consecutive high-score frames = one utterance -> one wake
    listener, model, wakes = make_listener([0.1, 0.9, 0.95, 0.9, 0.8, 0.1], [frame()] * 6)
    assert listener.available is True
    assert listener.start() is True
    listener.join(2.0)
    assert wakes and len(wakes) == 1
    assert listener.detections == 1
    assert listener.is_running is False  # source exhausted -> thread ended
    assert len(model.calls) == 6
    assert model.resets >= 1  # buffer cleared after a detection


def test_fires_again_after_refractory_elapses():
    listener, model, wakes = make_listener([0.9, 0.9, 0.9], [frame()] * 3, refractory_seconds=2.0)
    now = [1000.0]
    listener._clock = lambda: now[0]

    assert listener._handle_frame(model, frame()) is True
    now[0] += 1.0
    assert listener._handle_frame(model, frame()) is False  # inside refractory
    now[0] += 1.5
    assert listener._handle_frame(model, frame()) is True  # 2.5 s after first
    assert len(wakes) == 2


def test_threshold_respected_and_ndarray_frames_accepted():
    listener, model, wakes = make_listener([0.49, 0.5, 0.2], [], threshold=0.5)
    assert listener._handle_frame(model, frame()) is False
    assert listener._handle_frame(model, np.zeros(1280, dtype=np.int16)) is True
    assert listener._handle_frame(model, np.zeros(1280, dtype=np.float32)) is False
    assert all(c.dtype == np.int16 for c in model.calls)
    assert len(wakes) == 1


def test_on_wake_exception_does_not_kill_listener():
    model = FakeModel([0.9, 0.1, 0.1])
    calls = []

    def bad_wake():
        calls.append(1)
        raise RuntimeError("boom")

    listener = WakeWordListener(
        bad_wake, audio_source=iter([frame()] * 3), model_factory=lambda: model
    )
    listener.start()
    listener.join(2.0)
    assert calls == [1]
    assert len(model.calls) == 3


# ---------------------------------------------------------------------------
# pause / resume
# ---------------------------------------------------------------------------


def test_pause_gates_detection_and_resume_reenables():
    listener, model, wakes = make_listener([0.9] * 10, [])
    listener.pause()
    assert listener.paused is True
    assert listener._handle_frame(model, frame()) is False
    assert model.calls == []  # frames dropped while paused, no inference
    listener.resume()
    assert listener.paused is False
    assert listener._handle_frame(model, frame()) is True
    assert model.resets >= 1  # stale buffers cleared on resume
    assert len(wakes) == 1


def test_holds_release_independently():
    listener, model, wakes = make_listener([0.9] * 10, [])
    listener.hold("command")
    listener.hold("speaking")
    listener.release("command")  # the command finished while NewGen is still talking
    assert listener.paused is True
    assert listener._handle_frame(model, frame()) is False
    listener.release("speaking")
    assert listener.paused is False and listener.holds() == set()
    assert listener._handle_frame(model, frame()) is True
    listener.release("speaking")  # releasing twice is harmless
    assert listener.paused is False


def test_pause_resume_with_running_thread():
    gate = threading.Event()
    released = threading.Event()

    def source():
        yield frame()           # paused: dropped
        yield frame()           # paused: dropped
        gate.wait(2.0)          # test resumes here
        released.set()
        yield frame()           # resumed: detection
        yield frame()

    model = FakeModel([0.9] * 4)
    wakes = []
    listener = WakeWordListener(
        lambda: wakes.append(1), audio_source=source(), model_factory=lambda: model
    )
    listener.pause()
    listener.start()
    assert listener.is_running is True
    time.sleep(0.05)
    assert wakes == [] and model.calls == []
    listener.resume()
    gate.set()
    listener.join(2.0)
    assert released.is_set()
    assert wakes == [1]


# ---------------------------------------------------------------------------
# start / stop lifecycle
# ---------------------------------------------------------------------------


def test_stop_ends_thread_promptly():
    stop_seen = threading.Event()

    def endless():
        while True:
            if stop_seen.is_set():
                return
            yield frame()
            time.sleep(0.005)

    model = FakeModel([0.0] * 100000)
    listener = WakeWordListener(lambda: None, audio_source=endless(), model_factory=lambda: model)
    listener.start()
    assert listener.is_running is True
    assert listener.start() is True  # idempotent
    listener.stop(timeout=2.0)
    stop_seen.set()
    assert listener.is_running is False


def test_model_load_failure_marks_unavailable():
    def broken_factory():
        raise RuntimeError("no onnxruntime")

    listener = WakeWordListener(
        lambda: None, audio_source=iter([frame()]), model_factory=broken_factory
    )
    assert listener.start() is True  # factory is only invoked on the thread
    listener.join(2.0)
    assert listener.is_running is False
    assert listener.available is False
    assert "model load failed" in listener.unavailable_reason


# ---------------------------------------------------------------------------
# availability / model files
# ---------------------------------------------------------------------------


def _block_openwakeword(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "openwakeword" or name.startswith("openwakeword."):
            raise ImportError("No module named 'openwakeword'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_unavailable_when_openwakeword_import_fails(monkeypatch, caplog):
    _block_openwakeword(monkeypatch)
    wakes = []
    listener = WakeWordListener(lambda: wakes.append(1))
    assert listener.available is False
    assert "import failed" in listener.unavailable_reason
    with caplog.at_level("WARNING"):
        assert listener.start() is False
    assert listener.is_running is False
    assert "download_models" in caplog.text  # tells the user how to enable it
    assert wakes == []


def test_list_models_falls_back_when_import_fails(monkeypatch):
    _block_openwakeword(monkeypatch)
    assert WakeWordListener.list_models() == list(BUILTIN_MODELS)


def test_list_models_includes_builtin_wake_phrases():
    pytest.importorskip("openwakeword")
    names = WakeWordListener.list_models()
    assert "hey_jarvis" in names and "alexa" in names and "hey_mycroft" in names
    assert "timer" not in names


def test_missing_model_files_trigger_lazy_download_once(monkeypatch, tmp_path):
    openwakeword = pytest.importorskip("openwakeword")
    from openwakeword import utils as oww_utils

    fake_models = {"hey_jarvis": {"model_path": str(tmp_path / "hey_jarvis_v0.1.tflite")}}
    fake_feats = {
        "embedding": {"model_path": str(tmp_path / "embedding_model.tflite")},
        "melspectrogram": {"model_path": str(tmp_path / "melspectrogram.tflite")},
    }
    monkeypatch.setattr(openwakeword, "MODELS", fake_models)
    monkeypatch.setattr(openwakeword, "FEATURE_MODELS", fake_feats)
    downloads = []

    def fake_download(model_names=(), target_directory=None):
        downloads.append(list(model_names))
        for name in ("hey_jarvis_v0.1", "embedding_model", "melspectrogram"):
            (tmp_path / f"{name}.onnx").write_bytes(b"x")

    monkeypatch.setattr(oww_utils, "download_models", fake_download)

    listener = WakeWordListener(lambda: None, model="hey_jarvis")
    assert listener.available is True
    assert downloads == [["hey_jarvis_v0.1"]]
    assert listener.available is True  # cached, no second download
    assert downloads == [["hey_jarvis_v0.1"]]


def test_download_failure_marks_unavailable_with_hint(monkeypatch, tmp_path, caplog):
    openwakeword = pytest.importorskip("openwakeword")
    from openwakeword import utils as oww_utils

    models = {"hey_jarvis": {"model_path": str(tmp_path / "hey_jarvis_v0.1.tflite")}}
    monkeypatch.setattr(openwakeword, "MODELS", models)
    monkeypatch.setattr(openwakeword, "FEATURE_MODELS", {})

    def failing_download(model_names=(), target_directory=None):
        raise OSError("offline")

    monkeypatch.setattr(oww_utils, "download_models", failing_download)
    listener = WakeWordListener(lambda: None)
    with caplog.at_level("WARNING"):
        assert listener.available is False
        assert listener.start() is False
    assert "missing model files" in listener.unavailable_reason
    assert "hey_jarvis_v0.1.onnx" in listener.unavailable_reason
    assert "download_models" in caplog.text

    # auto_download=False never tries the network
    calls = []
    monkeypatch.setattr(oww_utils, "download_models", lambda **kw: calls.append(kw))
    listener2 = WakeWordListener(lambda: None, auto_download=False)
    assert listener2.available is False
    assert calls == []


def test_custom_model_path_accepted(monkeypatch, tmp_path):
    openwakeword = pytest.importorskip("openwakeword")
    monkeypatch.setattr(openwakeword, "FEATURE_MODELS", {})
    custom = tmp_path / "hey_newgen.onnx"

    listener = WakeWordListener(lambda: None, model=str(custom), auto_download=False)
    assert listener.available is False
    assert str(custom) in listener.unavailable_reason

    custom.write_bytes(b"x")
    listener = WakeWordListener(lambda: None, model=str(custom), auto_download=False)
    assert listener.available is True


def test_unknown_builtin_name_is_unavailable(monkeypatch):
    pytest.importorskip("openwakeword")
    listener = WakeWordListener(lambda: None, model="hey_nobody", auto_download=False)
    assert listener.available is False
    assert "unknown built-in model" in listener.unavailable_reason
