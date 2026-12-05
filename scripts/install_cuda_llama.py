"""Install a CUDA (GPU) build of llama-cpp-python on Windows, without the CUDA Toolkit.

What it does:
  1. Installs the official CUDA wheel of llama-cpp-python (same version as installed).
  2. Installs NVIDIA's CUDA runtime + cuBLAS DLLs from pip (nvidia-*-cu12 packages).
     NewGen's local provider puts their folders on PATH before loading llama.cpp.
  3. If the CPU has no AVX-512 (e.g. Intel 12th gen laptops), replaces the wheel's
     ggml-cpu.dll with the one from the official CPU wheel of the same version.
     The CUDA wheel's CPU module uses AVX-512 and crashes with 0xc000001d otherwise.
  4. Loads a model on the GPU to confirm it works.

Re-run this after anything reinstalls llama-cpp-python (e.g. `pip install -e .[local]`).

Usage:
    python scripts/install_cuda_llama.py [--cuda cu124] [--version 0.3.35] [--model models/x.gguf]
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata as md
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

INDEX = "https://abetlen.github.io/llama-cpp-python/whl/{tag}/llama-cpp-python/"
NVIDIA_PKGS = ["nvidia-cuda-runtime-cu12==12.4.127", "nvidia-cublas-cu12==12.4.5.8"]
PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41


def wheel_url(tag: str, version: str) -> str:
    html = urllib.request.urlopen(INDEX.format(tag=tag), timeout=60).read().decode()
    urls = re.findall(rf'href="(https://[^"]*llama_cpp_python-{re.escape(version)}-[^"]*win_amd64\.whl)"', html)
    if not urls:
        sys.exit(f"No Windows wheel for llama-cpp-python {version} in the '{tag}' index.")
    return urls[0]


def download(url: str, dest: Path) -> Path:
    path = dest / url.rsplit("/", 1)[-1]
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=600) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)
    return path


def pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", *args], check=True)


def has_avx512() -> bool:
    return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(PF_AVX512F_INSTRUCTIONS_AVAILABLE))


def main() -> None:
    if sys.platform != "win32":
        sys.exit("This script is for Windows. On Linux use: CMAKE_ARGS='-DGGML_CUDA=on' pip install llama-cpp-python")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", default="cu124", help="wheel index tag: cu121..cu125, cu130, cu132")
    ap.add_argument("--version", default="", help="llama-cpp-python version (default: the installed one)")
    ap.add_argument("--model", default="", help="GGUF to test-load on the GPU")
    args = ap.parse_args()

    version = args.version
    if not version:
        try:
            version = md.version("llama-cpp-python")
        except md.PackageNotFoundError:
            sys.exit("llama-cpp-python is not installed; pass --version.")

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        cuda_whl = download(wheel_url(args.cuda, version), tmpdir)
        pip("install", "--force-reinstall", "--no-deps", str(cuda_whl))
        pip("install", *NVIDIA_PKGS)

        if not has_avx512():
            print("CPU has no AVX-512: swapping in the CPU wheel's ggml-cpu.dll")
            cpu_whl = download(wheel_url("cpu", version), tmpdir)
            with zipfile.ZipFile(cpu_whl) as z:
                data = z.read("llama_cpp/lib/ggml-cpu.dll")
            lib = Path(md.distribution("llama-cpp-python").locate_file("llama_cpp/lib"))
            (lib / "ggml-cpu.dll").write_bytes(data)

    # Verify in a fresh interpreter so the newly installed DLLs are used.
    model = args.model or next((str(p) for p in sorted(Path("models").glob("*.gguf"))), "")
    check = (
        "from newgen.providers.local.llm import _expose_cuda_runtime; _expose_cuda_runtime()\n"
        "import llama_cpp; print('GPU offload supported:', llama_cpp.llama_supports_gpu_offload())\n"
    )
    if model:
        check += (
            f"m = llama_cpp.Llama(model_path=r'{model}', n_ctx=512, n_gpu_layers=8, verbose=False)\n"
            "print('Test load OK:', m.create_chat_completion(messages=[{'role':'user','content':'Say hi'}],"
            " max_tokens=8)['choices'][0]['message']['content'])\n"
        )
    subprocess.run([sys.executable, "-c", check], check=True)
    print("\nDone. Tune NEWGEN_LOCAL_GPU_LAYERS in .env if the model is larger than your VRAM.")


if __name__ == "__main__":
    main()
