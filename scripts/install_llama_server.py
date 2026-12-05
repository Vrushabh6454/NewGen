"""Download llama.cpp's llama-server into ~/.newgen/bin/llama.cpp (the setup wizard does this too).

Usage:
    python scripts/install_llama_server.py          # CUDA build if an NVIDIA GPU is found, else CPU
    python scripts/install_llama_server.py --cpu    # force the CPU build
"""

from __future__ import annotations

import argparse

from newgen.setup import downloads, hardware


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="install the CPU-only build")
    args = ap.parse_args()
    variant = "cpu" if args.cpu else hardware.detect().llama_variant
    print(f"Installing llama.cpp {downloads.LLAMA_BUILD} ({variant}) to {downloads.llama_server_dir()}")
    downloads.install_llama_server(variant, lambda d, t, s: print(f"\r  {s or f'{d / 1e6:,.0f} MB'}   ",
                                                                   end="", flush=True), None)
    print("\nDone.")


if __name__ == "__main__":
    main()
