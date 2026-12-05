"""Voice extras for the NewGen desktop experience.

Modules:
    levels     -- pure helpers that turn int16 PCM into a 0..1 meter level.
    wake_word  -- :class:`WakeWordListener`, an openWakeWord-based
                  always-on "Hey Jarvis" listener (imported lazily; it pulls
                  in openwakeword/onnxruntime which are optional).
"""

from __future__ import annotations

from .levels import level_from_pcm, rms_int16, rms_to_level

__all__ = ["level_from_pcm", "rms_int16", "rms_to_level", "WakeWordListener"]


def __getattr__(name: str):
    # Lazy import so ``import newgen.experience.voice`` stays cheap and works
    # without openwakeword installed.
    if name == "WakeWordListener":
        from .wake_word import WakeWordListener

        return WakeWordListener
    raise AttributeError(name)
