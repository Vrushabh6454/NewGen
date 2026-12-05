"""Local speech-to-text (Parakeet via sherpa-onnx) and the local → cloud fallback."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from newgen.providers.interfaces import STTProvider
from newgen.providers.local.parakeet_stt import (
    DEFAULT_MODEL_DIR,
    FallbackSTT,
    ParakeetSTTProvider,
    _model_files,
    to_float32,
)


class FakeSTT(STTProvider):
    def __init__(self, name: str, text: str = "", fail: bool = False, available: bool = True) -> None:
        self._name, self.text, self.fail, self.available, self.calls = name, text, fail, available, 0

    def get_name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return self.available

    async def transcribe(self, audio_data: bytes, language: str = "en") -> str:
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return self.text


def _wav(samples: np.ndarray, rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()


def test_raw_pcm_and_wav_decode_to_the_same_samples():
    pcm = np.array([0, 16384, -16384, 32767], dtype=np.int16)
    raw, rate = to_float32(pcm.tobytes())
    assert rate == 16000 and np.allclose(raw, pcm / 32768.0)
    from_wav, wav_rate = to_float32(_wav(pcm, rate=22050))
    assert wav_rate == 22050 and np.allclose(from_wav, raw)


def test_stereo_wav_is_mixed_to_mono():
    stereo = np.array([[1000, 3000], [-2000, 0]], dtype=np.int16).reshape(-1)
    mono, _ = to_float32(_wav(stereo, channels=2))
    assert np.allclose(mono * 32768, [2000, -1000])


def test_missing_model_is_unavailable(tmp_path):
    assert _model_files(tmp_path) is None
    assert not ParakeetSTTProvider(tmp_path).is_available()


@pytest.mark.asyncio
async def test_too_short_audio_is_empty_without_loading(tmp_path):
    provider = ParakeetSTTProvider(tmp_path)
    assert await provider.transcribe(b"") == ""
    assert await provider.transcribe(np.zeros(800, dtype=np.int16).tobytes()) == ""  # 50 ms
    assert provider._recognizer is None


@pytest.mark.asyncio
async def test_fallback_order():
    local, cloud = FakeSTT("local", "hello"), FakeSTT("cloud", "from cloud")
    assert await FallbackSTT(local, cloud).transcribe(b"x") == "hello" and cloud.calls == 0

    broken = FakeSTT("local", fail=True)
    assert await FallbackSTT(broken, cloud).transcribe(b"x") == "from cloud"

    missing = FakeSTT("local", available=False)
    stt = FallbackSTT(missing, cloud)
    assert await stt.transcribe(b"x") == "from cloud" and missing.calls == 0
    assert stt.is_available() and stt.get_name() == "local (fallback: cloud)"

    with pytest.raises(RuntimeError):
        await FallbackSTT(FakeSTT("local", fail=True)).transcribe(b"x")


@pytest.mark.skipif(not ParakeetSTTProvider().is_available(), reason="Parakeet model not installed")
@pytest.mark.asyncio
async def test_real_model_transcribes_its_sample():
    sample = DEFAULT_MODEL_DIR / "test_wavs" / "0.wav"
    if not sample.exists():
        pytest.skip("sample wav not shipped with this model")
    text = await ParakeetSTTProvider().transcribe(sample.read_bytes())
    assert "see it any more" in text.lower()
