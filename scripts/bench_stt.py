"""Compare speech-to-text engines on synthetic voice commands: accuracy (WER) and latency.

Speech is generated with the local Piper voice (models/en_US-lessac-low.onnx), resampled
to 16 kHz, and transcribed clean and with background noise mixed in (SNR ~12 dB).
Synthetic speech is easier than a real microphone, so treat absolute WER as optimistic;
the comparison between engines is what matters.

Usage:
    python scripts/bench_stt.py                 # Parakeet only
    python scripts/bench_stt.py --gemini        # also Gemini (uses ~2 requests per command)
"""

from __future__ import annotations

import argparse
import asyncio
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

COMMANDS = [
    "Create a Python file that prints a multiplication table and name it table dot p y.",
    "What's the weather like in Pune tomorrow?",
    "Remind me to call my sister at five thirty this evening.",
    "How much free disk space do I have on the C drive?",
    "Open Chrome and search for the latest Python release notes.",
    "Move all the screenshots from my desktop into a folder called pictures.",
    "What is fifteen percent of two hundred and forty?",
    "Summarize the article in my downloads folder in three bullet points.",
    "Remember that my car is a blue Honda City.",
    "Delete the file named old report from the documents folder.",
    "Convert seventy two degrees Fahrenheit to Celsius.",
    "Send the draft email to my landlord about the leaking kitchen tap.",
]


def normalize(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    return text.split()


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r))


def synthesize(voice, text: str) -> np.ndarray:
    pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(text))
    rate = voice.config.sample_rate
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if rate != 16000:  # linear resample to 16 kHz
        n = int(len(audio) * 16000 / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    pad = np.zeros(4000, dtype=np.float32)  # 0.25 s silence either side, like a real recording
    return np.concatenate([pad, audio, pad])


def with_noise(audio: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    signal = np.sqrt(np.mean(audio ** 2))
    # brown-ish noise (low hum) + white noise, like a fan/room
    white = rng.normal(0, 1, len(audio))
    brown = np.cumsum(rng.normal(0, 1, len(audio)))
    brown -= np.convolve(brown, np.ones(400) / 400, mode="same")
    noise = white / np.std(white) + brown / (np.std(brown) + 1e-9)
    noise *= signal / (10 ** (snr_db / 20)) / np.sqrt(np.mean(noise ** 2))
    return audio + noise


def to_pcm(audio: np.ndarray) -> bytes:
    return np.clip(audio, -32768, 32767).astype(np.int16).tobytes()


async def run(engines: dict, clips: list[tuple[str, str, bytes]]) -> None:
    for name, engine in engines.items():
        await engine.transcribe(clips[0][2])  # warm-up (model load), not timed
        results = {"clean": [], "noisy": []}
        for ref, cond, pcm in clips:
            t0 = time.perf_counter()
            try:
                hyp = await engine.transcribe(pcm)
            except Exception as e:
                hyp = f"<error: {str(e)[:60]}>"
            ms = (time.perf_counter() - t0) * 1000
            results[cond].append((wer(ref, hyp), ms, ref, hyp))
        print(f"\n== {name}")
        for cond, rows in results.items():
            if not rows:
                continue
            errs = [r[0] for r in rows]
            lat = [r[1] for r in rows]
            print(f"  {cond:5}: WER {statistics.mean(errs) * 100:5.1f}%   latency median {statistics.median(lat):6.0f} ms"
                  f"   max {max(lat):6.0f} ms   exact {sum(e == 0 for e in errs)}/{len(errs)}")
            for e, _, ref, hyp in rows:
                if e > 0:
                    print(f"     {e * 100:4.0f}%  {hyp[:80]!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemini", action="store_true")
    args = ap.parse_args()

    from piper.voice import PiperVoice

    from newgen.providers.local.parakeet_stt import ParakeetSTTProvider

    voice = PiperVoice.load(str(ROOT / "models" / "en_US-lessac-low.onnx"))
    rng = np.random.default_rng(7)
    clips = []
    for text in COMMANDS:
        audio = synthesize(voice, text)
        clips.append((text, "clean", to_pcm(audio)))
        clips.append((text, "noisy", to_pcm(with_noise(audio, 12, rng))))
    seconds = sum(len(c[2]) for c in clips if c[1] == "clean") / 2 / 16000
    print(f"{len(COMMANDS)} commands, {seconds / len(COMMANDS):.1f} s each on average; clean + noisy (SNR 12 dB)")

    engines: dict = {"Parakeet-TDT 0.6B v2 (local CPU)": ParakeetSTTProvider()}
    if args.gemini:
        from newgen.config.settings import Settings
        from newgen.providers.gemini.stt import GeminiSTTProvider

        s = Settings.load()
        engines[f"Gemini STT ({s.gemini_model})"] = GeminiSTTProvider(api_key=s.gemini_api_key, model=s.gemini_model)
    asyncio.run(run(engines, clips))


if __name__ == "__main__":
    main()
