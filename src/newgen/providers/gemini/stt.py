"""Gemini Speech-to-Text provider.

Wraps raw 16 kHz mono int16 PCM (as produced by
``AudioManager.record_until_silence``) into a WAV container and asks a
Gemini model to transcribe it. Audio calls are metered through the
optional ``CostGovernor`` under the "audio" call type.
"""

from __future__ import annotations

import io
import logging
import wave
from typing import Any

from newgen.providers.interfaces import STTProvider

logger = logging.getLogger(__name__)

TRANSCRIBE_PROMPT = "Transcribe this audio exactly. Return only the transcript text."


def pcm_to_wav(
    pcm: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw PCM bytes in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _budget_error(message: str) -> Exception:
    """Build a BudgetExceededError, falling back to RuntimeError if unavailable."""
    try:
        from newgen.governance.cost_budget import BudgetExceededError  # type: ignore[attr-defined]
    except ImportError:
        return RuntimeError(message)
    return BudgetExceededError(message)


class GeminiSTTProvider(STTProvider):
    """Speech-to-text via Gemini's multimodal generate_content API."""

    def __init__(
        self,
        api_key: str = "",
        model: str = "gemini-3.8-flash",
        cost_governor: Any = None,
        sample_rate: int = 16000,
    ) -> None:
        self._api_key = api_key
        self._model_name = model
        self._cost_governor = cost_governor
        self._sample_rate = sample_rate
        self._client: Any = None
        self._init_failed = False

    def get_name(self) -> str:
        return f"gemini-stt:{self._model_name}"

    def is_available(self) -> bool:
        if self._client is not None:
            return True
        if not self._api_key or self._init_failed:
            return False
        return self._ensure_client() is not None

    def _ensure_client(self) -> Any:
        if self._client is None and self._api_key and not self._init_failed:
            try:
                from google import genai  # type: ignore[import-untyped]

                self._client = genai.Client(api_key=self._api_key)
                logger.info("Gemini STT provider initialized (model=%s)", self._model_name)
            except Exception as e:
                logger.warning("Failed to initialize Gemini STT: %s", e)
                self._init_failed = True
        return self._client

    async def transcribe(self, audio_data: bytes, language: str = "en") -> str:
        """Transcribe raw PCM (or WAV) bytes to text."""
        if not audio_data:
            return ""

        client = self._ensure_client()
        if client is None:
            raise RuntimeError("Gemini STT is not available (missing API key or google-genai)")

        governor = self._cost_governor
        if governor is not None and not governor.can_make_call("audio"):
            raise _budget_error("Audio budget exceeded — speech-to-text call refused")

        from google.genai import types  # type: ignore[import-untyped]

        wav = audio_data if audio_data[:4] == b"RIFF" else pcm_to_wav(audio_data, self._sample_rate)
        prompt = TRANSCRIBE_PROMPT
        if language and language != "en":
            prompt += f" The audio language is '{language}'."

        response = await client.aio.models.generate_content(
            model=self._model_name,
            contents=[prompt, types.Part.from_bytes(data=wav, mime_type="audio/wav")],
        )

        if governor is not None:
            usage = getattr(response, "usage_metadata", None)
            tokens = 0
            if usage is not None:
                tokens = int(
                    getattr(usage, "total_token_count", None)
                    or (getattr(usage, "prompt_token_count", 0) or 0)
                    + (getattr(usage, "candidates_token_count", 0) or 0)
                )
            try:
                governor.record_usage(tokens=tokens, cost_usd=0.0, call_type="audio")
            except Exception as e:  # never lose a transcript over bookkeeping
                logger.warning("Failed to record STT usage: %s", e)

        text = getattr(response, "text", None) or ""
        return text.strip()
