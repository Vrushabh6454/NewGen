"""Audio level helpers (pure functions, no hardware).

A "level" is a float in ``0..1`` meant for a VU-style meter in the UI:

* ``0.0`` for digital silence,
* ``~1.0`` for a full-scale int16 signal,
* a soft logarithmic (dB) curve in between so quiet speech still moves the
  meter visibly instead of hugging zero.
"""

from __future__ import annotations

import math

import numpy as np

INT16_FULL_SCALE = 32768.0

#: Anything quieter than this (relative to full scale) renders as 0.
LEVEL_FLOOR_DB = -50.0


def rms_int16(data: bytes | bytearray | memoryview | np.ndarray) -> float:
    """Root-mean-square of int16 PCM samples (0 for empty / sub-sample input)."""
    if isinstance(data, np.ndarray):
        if data.size == 0:
            return 0.0
        samples = data.astype(np.float64)
    else:
        if not data:
            return 0.0
        usable = len(data) - (len(data) % 2)
        if usable <= 0:
            return 0.0
        samples = np.frombuffer(bytes(data[:usable]), dtype=np.int16).astype(np.float64)
    return math.sqrt(float(np.mean(samples * samples)))


def rms_to_level(rms: float, floor_db: float = LEVEL_FLOOR_DB) -> float:
    """Map an int16 RMS value to a 0..1 meter level using a dB curve.

    ``rms == 0`` -> 0.0; ``rms == 32768`` (DC full scale) -> 1.0; a full-scale
    sine (RMS ~0.707 FS, i.e. -3 dB) -> ~0.94.
    """
    if rms <= 0.0:
        return 0.0
    norm = min(rms / INT16_FULL_SCALE, 1.0)
    db = 20.0 * math.log10(norm) if norm > 0 else floor_db
    level = 1.0 - (db / floor_db)  # floor_db is negative: -50 dB -> 0, 0 dB -> 1
    return max(0.0, min(1.0, level))


def level_from_pcm(data: bytes | bytearray | memoryview | np.ndarray) -> float:
    """Convenience: ``rms_to_level(rms_int16(data))``."""
    return rms_to_level(rms_int16(data))
