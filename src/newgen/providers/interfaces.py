"""Provider interfaces — abstract base classes for all AI providers.

Agent Kernel depends only on these interfaces, never on a specific vendor.
Swapping any provider is a configuration change, not a kernel change (TRD §12).

Phase 0 implementations:
    - LLMProvider:       Gemini (cloud) + local 3-4B via llama.cpp (classifier/fallback)
    - VisionProvider:    Gemini Vision (expensive last resort)

Phase 1 additions (interface defined now, implementation deferred):
    - STTProvider:       Gemini STT (online) + Whisper.cpp (offline)
    - TTSProvider:       Gemini TTS (online) + Piper TTS (offline)

Each provider role has { primary, fallback } configuration:
    LLM:        { primary: gemini, fallback: local-4b }
    Vision:     { primary: gemini, fallback: local-perception }
    STT:        { primary: gemini, fallback: whisper-cpp }     (Phase 1)
    TTS:        { primary: gemini, fallback: piper-tts }       (Phase 1)
    Embeddings: { primary: local }
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# LLM Provider
# ---------------------------------------------------------------------------


class LLMProvider(ABC):
    """Abstract LLM provider interface.

    The local 3-4B model implements this for classification and simple reasoning.
    Gemini implements this for complex reasoning and multi-step planning.
    The local model is NOT a Gemini replacement — it is a fallback/classifier.
    """

    @abstractmethod
    async def classify(self, text: str) -> dict[str, Any]:
        """Fast intent classification.

        Returns dict with at minimum:
            - intent_category: str
            - confidence: float (0.0 - 1.0)
            - escalate: bool

        The local model targets < 300ms for this operation.
        Cloud providers are NOT expected to meet this latency target.
        """
        ...

    @abstractmethod
    async def plan(self, task_description: str, context: dict[str, Any]) -> dict[str, Any]:
        """Generate an execution plan for a complex task.

        This is primarily a Gemini capability. The local model should return
        a minimal plan or escalate rather than attempting complex planning.

        Returns dict with:
            - steps: list of plan step dicts
        """
        ...

    @abstractmethod
    async def reason(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        """General-purpose reasoning / text generation.

        Args:
            prompt: The reasoning prompt.
            context: Optional context dict (task state, screen state, etc.)

        Returns:
            Generated text response.
        """
        ...

    @abstractmethod
    async def generate(self, prompt: str) -> str:
        """Simple text generation without structured context.

        For straightforward completions where no task context is needed.
        """
        ...

    @abstractmethod
    async def generate_stream(self, prompt: str): # -> AsyncGenerator[str, None]
        """Stream text generation without structured context.

        Yields chunks of generated text as they become available.
        """
        ...

    @abstractmethod
    def get_name(self) -> str:
        """Return the provider name (e.g., 'gemini', 'local-llama-cpp')."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this provider is currently available.

        For cloud providers, this checks connectivity.
        For local providers, this checks if the model is loaded.
        """
        ...


# ---------------------------------------------------------------------------
# Vision Provider
# ---------------------------------------------------------------------------


class VisionProvider(ABC):
    """Abstract vision provider interface.

    Cloud vision (Gemini Vision) is the EXPENSIVE FALLBACK — only called when
    the local perception hierarchy (accessibility tree → OCR → screenshot) is
    exhausted. Never called speculatively, continuously, or in a loop.
    """

    @abstractmethod
    async def describe_screen(
        self, image_data: bytes, question: str | None = None
    ) -> str:
        """Describe what's visible on screen.

        Args:
            image_data: Screenshot image bytes (PNG).
            question: Optional specific question about the screen.

        Returns:
            Text description of the screen content.
        """
        ...

    @abstractmethod
    async def find_element(
        self, image_data: bytes, element_description: str
    ) -> dict[str, Any] | None:
        """Find a UI element by description.

        Args:
            image_data: Screenshot image bytes (PNG).
            element_description: Natural language description of the element.

        Returns:
            Dict with element location {x, y, width, height, confidence}
            or None if not found.
        """
        ...

    @abstractmethod
    async def answer_query(
        self, image_data: bytes, query: str
    ) -> str:
        """Answer a specific question about screen content.

        Args:
            image_data: Screenshot image bytes (PNG).
            query: The user's question about what's on screen.

        Returns:
            Text answer to the query.
        """
        ...

    @abstractmethod
    def get_name(self) -> str:
        """Return the provider name."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this provider is currently available."""
        ...


# ---------------------------------------------------------------------------
# STT Provider (interface only — implementation deferred to Phase 1)
# ---------------------------------------------------------------------------


class STTProvider(ABC):
    """Abstract Speech-to-Text provider interface.

    Phase 1: Gemini STT (online) + Whisper.cpp (offline).
    Not implemented in Phase 0 — Phase 0 is text-only.
    """

    @abstractmethod
    async def transcribe(self, audio_data: bytes, language: str = "en") -> str:
        """Transcribe audio to text.

        Args:
            audio_data: Audio bytes (WAV/PCM format).
            language: Language code.

        Returns:
            Transcribed text.
        """
        ...

    @abstractmethod
    def get_name(self) -> str:
        """Return the provider name."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this provider is currently available."""
        ...


# ---------------------------------------------------------------------------
# TTS Provider (interface only — implementation deferred to Phase 1)
# ---------------------------------------------------------------------------


class TTSProvider(ABC):
    """Abstract Text-to-Speech provider interface.

    Phase 1: Gemini TTS (online) + Piper TTS (offline).
    Not implemented in Phase 0 — Phase 0 is text-only.
    """

    @abstractmethod
    async def synthesize(self, text: str, voice: str = "default") -> bytes:
        """Synthesize speech from text.

        Args:
            text: Text to speak.
            voice: Voice identifier.

        Returns:
            Audio bytes (WAV format).
        """
        ...

    @abstractmethod
    def get_name(self) -> str:
        """Return the provider name."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this provider is currently available."""
        ...


# ---------------------------------------------------------------------------
# Embedding Provider
# ---------------------------------------------------------------------------


class EmbeddingProvider(ABC):
    """Abstract embedding provider interface.

    Primary: local embeddings (no cloud dependency for this role).
    """

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (one per input text).
        """
        ...

    @abstractmethod
    def get_name(self) -> str:
        """Return the provider name."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this provider is currently available."""
        ...


# ---------------------------------------------------------------------------
# Provider Configuration
# ---------------------------------------------------------------------------


@dataclass
class ProviderConfig:
    """Configuration for a provider role (primary + fallback).

    Example:
        ProviderConfig(role="llm", primary="gemini", fallback="local-llama-cpp")
    """

    role: str
    primary: str
    fallback: str = ""
