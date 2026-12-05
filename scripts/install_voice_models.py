"""Download the voice models (Silero VAD, the wake-word spotter, Kokoro TTS) into the models folder.

The setup wizard does this too; `python -m newgen.setup download --mode cloud` fetches every
model the cloud mode needs.
"""

from __future__ import annotations

from newgen.setup import downloads


def main() -> None:
    for comp in downloads.components("cloud"):
        if comp.id not in ("vad", "kws", "kokoro"):
            continue
        if comp.installed():
            print(f"{comp.label}: already installed")
            continue
        print(comp.label)
        comp.install(lambda d, t, s: print(f"\r  {s or f'{d / 1e6:,.0f} MB'}   ", end="", flush=True), None)
        print()
    print("Done.")


if __name__ == "__main__":
    main()
