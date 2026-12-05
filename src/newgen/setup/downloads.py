"""Everything setup downloads, and the resumable downloader that fetches it.

Each Component knows its size, whether it's already installed, and how to install itself.
Downloads go to a `.part` file and resume where they stopped (HTTP Range), so a dropped
connection during the 3 GB model costs nothing; three retries per file.

What each mode needs:
    local  llama-server + the local chat model + voice + memory model
    cloud  voice + memory model (speech runs on this PC with every mode)
    both   everything
"""

from __future__ import annotations

import logging
import shutil
import tarfile
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from newgen.config.paths import bin_dir, data_dir, models_dir
from newgen.config.settings import DEFAULT_LOCAL_CHAT_MODEL

logger = logging.getLogger(__name__)

LLAMA_BUILD = "b11829"  # tested llama.cpp release
LLAMA_RELEASES = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}"
LLAMA_ASSETS = {
    "cuda": [f"llama-{LLAMA_BUILD}-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"],
    "cpu": [f"llama-{LLAMA_BUILD}-bin-win-cpu-x64.zip"],
}
CHAT_MODEL_URL = f"https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF/resolve/main/{DEFAULT_LOCAL_CHAT_MODEL}"
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
PARAKEET_NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
KOKORO_NAME = "kokoro-multi-lang-v1_0"
KWS_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"

# (done_bytes, total_bytes or 0 if unknown, status text)
Progress = Callable[[int, int, str], None]


class Cancelled(Exception):
    """The user cancelled setup."""


def _noop(_done: int, _total: int, _status: str) -> None:
    pass


def download(url: str, dest: Path, progress: Progress = _noop, cancel: threading.Event | None = None,
             *, retries: int = 3, transport: httpx.BaseTransport | None = None) -> Path:
    """Download url to dest, resuming a previous partial download. Returns dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "NewGen-setup", **({"Range": f"bytes={have}-"} if have else {})}
        try:
            with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, connect=20.0),
                              transport=transport) as client, client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 416:  # already complete
                    break
                if resp.status_code not in (200, 206):
                    raise httpx.HTTPStatusError(f"HTTP {resp.status_code}", request=resp.request, response=resp)
                if resp.status_code == 200:
                    have = 0  # the server ignored Range: start over
                length = int(resp.headers.get("content-length") or 0)
                total = have + length if length else 0
                mode = "ab" if have else "wb"
                last_report = 0.0
                with open(part, mode) as f:
                    for chunk in resp.iter_bytes(1 << 20):
                        if cancel is not None and cancel.is_set():
                            raise Cancelled()
                        f.write(chunk)
                        have += len(chunk)
                        now = time.monotonic()
                        if now - last_report > 0.2:
                            progress(have, total, "")
                            last_report = now
                if total and have < total:
                    raise httpx.ReadError(f"connection closed at {have} of {total} bytes")
                progress(have, total, "")
            break
        except Cancelled:
            raise
        except (httpx.HTTPError, OSError) as e:
            last_error = e
            status = getattr(getattr(e, "response", None), "status_code", 0)
            if status and 400 <= status < 500 and status not in (408, 429):
                raise RuntimeError(f"Download failed ({url}): {e}") from e
            logger.warning("Download attempt %d/%d failed: %s", attempt, retries, e)
            progress(have, 0, f"Connection problem, retrying ({attempt}/{retries})…")
            time.sleep(min(10, 2 * attempt))
    else:
        raise RuntimeError(f"Download failed after {retries} attempts ({url}): {last_error}")
    part.replace(dest)
    return dest


def _extract_tar(archive: Path, folder_name: str, dest: Path, cancel: threading.Event | None) -> None:
    """Unpack `folder_name` from a .tar.bz2 into dest (replacing dest)."""
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        with tarfile.open(archive, "r:bz2") as tar:
            for member in tar:
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                tar.extract(member, tmp, filter="data")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(Path(tmp) / folder_name), dest)


def _remove(paths: list[Path]) -> None:
    for p in paths:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink(missing_ok=True)


@dataclass
class Component:
    id: str
    label: str
    size_mb: int
    modes: frozenset[str]
    installed: Callable[[], bool]
    install: Callable[[Progress, threading.Event | None], None]
    detail: str = ""


def _downloads_dir() -> Path:
    return data_dir() / "downloads"


# ----------------------------------------------------------------------------- components


def llama_server_dir() -> Path:
    return bin_dir() / "llama.cpp"


def install_llama_server(variant: str, progress: Progress, cancel: threading.Event | None) -> None:
    dest = llama_server_dir()
    staging = dest.with_name("llama.cpp.new")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    names = LLAMA_ASSETS[variant]
    for i, name in enumerate(names, 1):
        archive = download(f"{LLAMA_RELEASES}/{name}", _downloads_dir() / name,
                           lambda d, t, s, i=i: progress(d, t, s or f"Part {i} of {len(names)}"), cancel)
        with zipfile.ZipFile(archive) as z:
            z.extractall(staging)
        archive.unlink(missing_ok=True)
    exe = next(staging.rglob("llama-server.exe"), None)
    if exe is None:
        raise RuntimeError("llama-server.exe was not in the download")
    if exe.parent != staging:  # some builds nest files in a folder
        for item in exe.parent.iterdir():
            shutil.move(str(item), staging / item.name)
    (staging / "BUILD.txt").write_text(f"{LLAMA_BUILD}\n{'cuda 12.4' if variant == 'cuda' else 'cpu'}\n")
    shutil.rmtree(dest, ignore_errors=True)
    staging.replace(dest)


def llama_server_installed(variant: str) -> bool:
    build = llama_server_dir() / "BUILD.txt"
    if not (llama_server_dir() / "llama-server.exe").is_file():
        return False
    # a CPU build on a PC that now has a working NVIDIA driver is worth replacing
    return not (variant == "cuda" and build.is_file() and "cpu" in build.read_text())


def chat_model_path() -> Path:
    return models_dir() / DEFAULT_LOCAL_CHAT_MODEL


def install_chat_model(progress: Progress, cancel: threading.Event | None) -> None:
    download(CHAT_MODEL_URL, chat_model_path(), progress, cancel)


def _sherpa_archive(kind: str, name: str, dest: Path, progress: Progress, cancel: threading.Event | None,
                    prune: list[str] | None = None) -> None:
    archive = download(f"{SHERPA}/{kind}/{name}.tar.bz2", _downloads_dir() / f"{name}.tar.bz2", progress, cancel)
    progress(1, 1, "Unpacking…")
    dest.parent.mkdir(parents=True, exist_ok=True)
    _extract_tar(archive, name, dest, cancel)
    archive.unlink(missing_ok=True)
    if prune:
        _remove([p for pattern in prune for p in dest.glob(pattern)])


def install_parakeet(progress: Progress, cancel: threading.Event | None) -> None:
    _sherpa_archive("asr-models", PARAKEET_NAME, models_dir() / "parakeet-tdt-0.6b-v2", progress, cancel)


def install_kokoro(progress: Progress, cancel: threading.Event | None) -> None:
    # The Chinese dictionaries are never loaded (English voices only)
    _sherpa_archive("tts-models", KOKORO_NAME, models_dir() / "kokoro-multi-lang-v1_0", progress, cancel,
                    prune=["dict", "lexicon-zh.txt", "*-zh.fst"])


def install_keyword_spotter(progress: Progress, cancel: threading.Event | None) -> None:
    # Only the full-precision files are used
    _sherpa_archive("kws-models", KWS_NAME, models_dir() / "kws-zipformer-gigaspeech", progress, cancel,
                    prune=["*.int8.onnx", "test_wavs"])


def install_vad(progress: Progress, cancel: threading.Event | None) -> None:
    download(f"{SHERPA}/asr-models/silero_vad.onnx", models_dir() / "silero_vad.onnx", progress, cancel)


def embed_model_installed() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        from newgen.memory.semantic_memory import EMBED_MODEL

        return isinstance(try_to_load_from_cache(EMBED_MODEL, "model.safetensors"), str)
    except Exception:
        return False


def install_embed_model(progress: Progress, cancel: threading.Event | None) -> None:
    from model2vec import StaticModel  # type: ignore[import-not-found]

    from newgen.memory.semantic_memory import EMBED_MODEL

    progress(0, 0, "Downloading…")
    StaticModel.from_pretrained(EMBED_MODEL)
    progress(1, 1, "")


def components(mode: str, llama_variant: str = "cpu") -> list[Component]:
    """What setup installs for a mode, in order (the small ones first)."""
    local = frozenset({"local", "both"})
    every = frozenset({"local", "cloud", "both"})
    md = models_dir()
    items = [
        Component("vad", "Voice detection", 1, every, lambda: (md / "silero_vad.onnx").is_file(), install_vad),
        Component("kws", "Wake word (\"Hey NewGen\")", 20, every,
                  lambda: (md / "kws-zipformer-gigaspeech" / "tokens.txt").is_file(), install_keyword_spotter),
        Component("embed", "Memory search model", 130, every, embed_model_installed, install_embed_model),
        Component("kokoro", "Voice (Kokoro text-to-speech)", 340, every,
                  lambda: (md / "kokoro-multi-lang-v1_0" / "voices.bin").is_file(), install_kokoro),
        Component("parakeet", "Speech recognition (Parakeet)", 480, every,
                  lambda: (md / "parakeet-tdt-0.6b-v2" / "tokens.txt").is_file(), install_parakeet),
        Component("llama_server", "Local AI engine (llama.cpp, " + ("NVIDIA GPU" if llama_variant == "cuda" else "CPU")
                  + ")", 600 if llama_variant == "cuda" else 30, local,
                  lambda: llama_server_installed(llama_variant),
                  lambda p, c: install_llama_server(llama_variant, p, c)),
        Component("chat_model", "Local AI model (Qwen3.5 4B)", 2900, local,
                  lambda: chat_model_path().is_file(), install_chat_model),
    ]
    return [c for c in items if mode in c.modes]


def pending(mode: str, llama_variant: str = "cpu") -> list[Component]:
    return [c for c in components(mode, llama_variant) if not c.installed()]
