"""Download the Parakeet speech-to-text model (~480 MB) into the models folder (setup does this too)."""

from __future__ import annotations

from newgen.setup import downloads


def main() -> None:
    comp = next(c for c in downloads.components("cloud") if c.id == "parakeet")
    if comp.installed():
        print("Parakeet is already installed.")
        return
    comp.install(lambda d, t, s: print(f"\r  {s or f'{d / 1e6:,.0f} MB'}   ", end="", flush=True), None)
    print("\nInstalled Parakeet.")


if __name__ == "__main__":
    main()
