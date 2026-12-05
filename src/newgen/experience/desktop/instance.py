"""One NewGen at a time: two copies would each start a local model and fight over the GPU."""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

MUTEX_NAME = "Local\\NewGen.SingleInstance"
ERROR_ALREADY_EXISTS = 183
_handle: Any = None  # kept open for the life of the process


def acquire() -> bool:
    """True if this is the only running NewGen (and now holds the lock)."""
    global _handle
    if os.name != "nt":
        return True
    try:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
        if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
            if handle:
                kernel32.CloseHandle(ctypes.c_void_p(handle))
            return False
        _handle = handle
        return True
    except Exception as e:  # never block start-up over the guard itself
        logger.debug("Single-instance check failed: %s", e)
        return True


def tell_user(text: str) -> None:
    """A small message box (NewGen has no console when installed)."""
    try:
        import sys

        from PyQt6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv)  # noqa: F841 - keeps Qt alive
        QMessageBox.information(None, "NewGen", text)
    except Exception:
        print(text)
