import logging
import threading
import keyboard
from PyQt6.QtCore import QMetaObject, Qt, Q_ARG
from newgen.experience.desktop.overlay import OverlayWindow

logger = logging.getLogger(__name__)

class HotkeyManager:
    def __init__(self, overlay: OverlayWindow) -> None:
        self.overlay = overlay
        self.hotkey = 'alt+space'
        self._running = False
        
    def start(self) -> None:
        if self._running:
            return
            
        logger.info(f"Registering global hotkey: {self.hotkey}")
        try:
            keyboard.add_hotkey(self.hotkey, self._on_hotkey)
            self._running = True
        except Exception as e:
            logger.error(f"Failed to register hotkey: {e}")
            
    def stop(self) -> None:
        if not self._running:
            return
            
        try:
            keyboard.remove_hotkey(self.hotkey)
            self._running = False
        except Exception as e:
            logger.error(f"Failed to remove hotkey: {e}")

    def _on_hotkey(self) -> None:
        """Called from a background thread by the keyboard module."""
        # Use QMetaObject.invokeMethod to safely call toggle_visibility 
        # on the main Qt thread.
        QMetaObject.invokeMethod(
            self.overlay,
            "toggle_visibility",
            Qt.ConnectionType.QueuedConnection
        )
