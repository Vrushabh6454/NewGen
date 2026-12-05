"""Global hotkeys (the `keyboard` module runs them on a background thread, so every
callback is marshalled onto the Qt thread through a queued slot)."""

from __future__ import annotations

import logging
from typing import Callable

from PyQt6.QtCore import QMetaObject, QObject, Qt, pyqtSlot
from PyQt6.QtWidgets import QWidget

logger = logging.getLogger(__name__)


class HotkeyManager(QObject):
    """Registers global hotkeys. The first one toggles the notch; more can be added."""

    def __init__(self, overlay: QWidget, hotkey: str = "alt+space") -> None:
        super().__init__()
        self.overlay = overlay
        self.hotkey = hotkey
        self._running = False
        self._extra: dict[str, Callable[[], None]] = {}
        self._registered: list[str] = []
        self._pending: list[str] = []

    def add_hotkey(self, combo: str, callback: Callable[[], None]) -> None:
        """Register an extra global hotkey (e.g. the quick-action key)."""
        self._extra[combo] = callback
        if self._running:
            self._register(combo, callback)

    def _register(self, combo: str, callback: Callable[[], None]) -> None:
        try:
            import keyboard

            keyboard.add_hotkey(combo, lambda: self._dispatch(combo), suppress=False)
            self._registered.append(combo)
            logger.info("Registered global hotkey: %s", combo)
        except Exception as e:
            logger.error("Failed to register hotkey %s: %s", combo, e)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._register(self.hotkey, self._toggle)
        for combo, cb in self._extra.items():
            self._register(combo, cb)

    def stop(self) -> None:
        if not self._running:
            return
        try:
            import keyboard

            for combo in self._registered:
                try:
                    keyboard.remove_hotkey(combo)
                except Exception:
                    pass
        except Exception as e:
            logger.error("Failed to remove hotkeys: %s", e)
        self._registered.clear()
        self._running = False

    # keyboard thread → Qt thread
    def _dispatch(self, combo: str) -> None:
        self._pending.append(combo)
        QMetaObject.invokeMethod(self, "_fire", Qt.ConnectionType.QueuedConnection)

    @pyqtSlot()
    def _fire(self) -> None:
        if not self._pending:
            return
        combo = self._pending.pop(0)
        if combo == self.hotkey:
            self._toggle()
        else:
            cb = self._extra.get(combo)
            if cb is not None:
                try:
                    cb()
                except Exception as e:
                    logger.error("Hotkey %s handler failed: %s", combo, e)

    def _toggle(self) -> None:
        toggle = getattr(self.overlay, "toggle_visibility", None)
        if callable(toggle):
            toggle()
