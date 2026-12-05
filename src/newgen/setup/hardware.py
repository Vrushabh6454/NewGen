"""What this PC can run: NVIDIA GPU (and its memory), RAM and free disk space."""

from __future__ import annotations

import ctypes
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# llama.cpp's CUDA 12.4 build needs NVIDIA driver 551.61 or newer
MIN_CUDA_DRIVER = 551.61
# Layers in the default local model (Qwen3.5-4B); used to split it between GPU and CPU
MODEL_LAYERS = 36


@dataclass
class Hardware:
    gpu_name: str = ""
    vram_mb: int = 0
    driver: str = ""
    ram_gb: float = 0.0

    @property
    def has_nvidia(self) -> bool:
        return bool(self.gpu_name)

    @property
    def cuda_ok(self) -> bool:
        try:
            return self.has_nvidia and float(self.driver.split()[0]) >= MIN_CUDA_DRIVER
        except (ValueError, IndexError):
            return False

    @property
    def llama_variant(self) -> str:
        """Which llama-server build to install: "cuda" (NVIDIA) or "cpu"."""
        return "cuda" if self.cuda_ok else "cpu"

    @property
    def gpu_layers(self) -> int:
        """-1 = whole model on the GPU; N = that many layers (the rest on the CPU); 0 = CPU only."""
        if not self.cuda_ok:
            return 0
        if self.vram_mb >= 3500:  # the 3 GB model + context fits in a 4 GB card
            return -1
        return max(0, min(MODEL_LAYERS, int(MODEL_LAYERS * (self.vram_mb - 600) / 3000)))

    def summary(self) -> str:
        parts = []
        if self.has_nvidia:
            parts.append(f"{self.gpu_name} ({self.vram_mb / 1024:.1f} GB)")
            if not self.cuda_ok:
                parts.append(f"driver {self.driver} is older than {MIN_CUDA_DRIVER}: the model will run on the CPU")
        else:
            parts.append("No NVIDIA graphics card: the local model runs on the CPU (slower)")
        if self.ram_gb:
            parts.append(f"{self.ram_gb:.0f} GB RAM")
        return ", ".join(parts)


def detect() -> Hardware:
    hw = Hardware(ram_gb=_ram_gb())
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        line = out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""
        if line:
            name, vram, driver = (p.strip() for p in line.split(",")[:3])
            hw.gpu_name, hw.vram_mb, hw.driver = name, int(float(vram)), driver
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        logger.debug("No NVIDIA GPU detected: %s", e)
    return hw


def _ram_gb() -> float:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    try:
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return status.ullTotalPhys / 1024**3
    except Exception:
        pass
    return 0.0


def free_disk_gb(path: Path) -> float:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free / 1024**3
    except OSError:
        return 0.0
