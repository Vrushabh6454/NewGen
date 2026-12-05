"""Where NewGen keeps its files.

- `data_dir()`: per-user data (settings, memories, logs, downloaded tools): %USERPROFILE%\\.newgen
- `models_dir()`: AI models. The installed app keeps them in the data folder; a source checkout
  that already has a `models/` folder next to `src/` keeps using it. `NEWGEN_MODELS_DIR` overrides both.
- `bin_dir()`: downloaded programs such as llama-server.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# src/newgen/config/paths.py -> the folder that holds src/ in a source checkout
_SOURCE_ROOT = Path(__file__).resolve().parents[3]


def is_frozen() -> bool:
    """True when running from the packaged NewGen.exe (PyInstaller)."""
    return bool(getattr(sys, "frozen", False))


def data_dir() -> Path:
    return Path.home() / ".newgen"


def bin_dir() -> Path:
    return data_dir() / "bin"


def logs_dir() -> Path:
    return data_dir() / "logs"


def models_dir() -> Path:
    override = os.environ.get("NEWGEN_MODELS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if not is_frozen():
        repo_models = _SOURCE_ROOT / "models"
        if repo_models.is_dir():
            return repo_models
    return data_dir() / "models"


def source_root() -> Path | None:
    """The checkout folder when running from source, else None."""
    return None if is_frozen() else _SOURCE_ROOT
