"""Setup from the command line.

    python -m newgen.setup                       # open the setup window
    python -m newgen.setup download --mode both  # just download what a mode needs (console progress)
"""

from __future__ import annotations

import argparse
import sys


def _console_download(mode: str) -> int:
    from newgen.setup import downloads, hardware

    hw = hardware.detect()
    print(hw.summary())
    failed = []
    for comp in downloads.components(mode, hw.llama_variant):
        if comp.installed():
            print(f"[ok]   {comp.label}")
            continue
        print(f"[get]  {comp.label} (~{comp.size_mb} MB)")

        def progress(done: int, total: int, status: str) -> None:
            text = status or (f"{done / 1024**2:,.0f} / {total / 1024**2:,.0f} MB" if total else "working...")
            print(f"\r       {text:<40}", end="", flush=True)

        try:
            comp.install(progress, None)
            print(f"\r[done] {comp.label:<40}")
        except Exception as e:
            failed.append(comp.label)
            print(f"\r[fail] {comp.label}: {e}")
    if failed:
        print("Failed: " + ", ".join(failed) + ". Run the same command again to resume.")
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m newgen.setup")
    sub = ap.add_subparsers(dest="cmd")
    dl = sub.add_parser("download", help="download the models a mode needs")
    dl.add_argument("--mode", choices=["local", "cloud", "both"], default="both")
    args = ap.parse_args()
    if args.cmd == "download":
        sys.exit(_console_download(args.mode))
    from newgen.setup.first_run import ensure_setup

    sys.exit(0 if ensure_setup(force=True) else 1)


if __name__ == "__main__":
    main()
