"""Main desktop application entry point for NewGen.

Wires PyQt6 with qasync to allow the asyncio-based AgentKernel and the
blocking PyQt event loop to share the same thread natively.

Architecture:
    DesktopApp
      ├─ OverlayWindow (QWebEngineView-based full-screen overlay)
      │    └─ WebBridge (QWebChannel ↔ kernel event bus)
      ├─ SystemTrayIcon (tray icon + context menu)
      ├─ HotkeyManager (global Alt+Space hotkey)
      └─ AudioManager (Piper TTS sentence-by-sentence)
"""

import sys
import os
import logging
import asyncio

from PyQt6.QtCore import Qt, QCoreApplication
from PyQt6.QtWidgets import QApplication

# Share OpenGL contexts to prevent transparent WebEngine rendering artifacts
QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
from qasync import QEventLoop

from newgen.core.kernel import AgentKernel
from newgen.experience.desktop.overlay import OverlayWindow
from newgen.experience.desktop.tray import SystemTrayIcon
from newgen.experience.desktop.hotkey import HotkeyManager

logger = logging.getLogger(__name__)

class DesktopApp:
    def __init__(self, kernel: AgentKernel) -> None:
        self.kernel = kernel
        
        # Create the QApplication
        self.app = QApplication(sys.argv)
        self.app.setQuitOnLastWindowClosed(False)  # Keep running in tray
        
        # Create audio manager
        from newgen.experience.audio_manager import AudioManager
        self.audio_manager = AudioManager()
        
        # Create the overlay window
        self.overlay = OverlayWindow(self.kernel)
        self.overlay._app = self  # Give overlay access to audio manager
        
        # Create the WebChannel bridge (connects kernel ↔ HTML UI)
        from newgen.experience.desktop.bridge import WebBridge
        self.bridge = WebBridge(kernel, self.overlay)
        self.overlay.setup_bridge(self.bridge)
        
        # Create system tray
        self.tray = SystemTrayIcon(self.app, self.overlay)
        
        # Create global hotkey manager
        self.hotkey_manager = HotkeyManager(self.overlay)
        
        # Set up confirmation callback — now uses the overlay UI instead of native dialogs
        self.kernel.set_confirmation_callback(self._on_confirm_action)
        
    async def _on_confirm_action(self, action: str, target: str) -> bool:
        """Route confirmation requests to the overlay bridge UI."""
        return await self.bridge.request_confirmation(action, target)
        
    async def run(self) -> None:
        """Run the application until exit."""
        logger.info("Desktop Experience starting...")
        
        # Start hotkey listener
        self.hotkey_manager.start()
        
        # We don't need to manually run an infinite loop here because 
        # qasync handles the asyncio loop mapping to PyQt's exec.
        # We just keep this async task alive.
        try:
            # Sleep forever or until cancelled
            while True:
                await asyncio.sleep(3600)
        except asyncio.CancelledError:
            logger.info("Desktop App cancelled, shutting down...")
        finally:
            self.hotkey_manager.stop()
            self.app.quit()

def start_desktop_interface(kernel: AgentKernel) -> None:
    """Entry point to start the Desktop GUI with the kernel."""
    app = QApplication.instance() or QApplication(sys.argv)
    
    # Setup qasync loop
    loop = QEventLoop(app)
    asyncio.set_event_loop(loop)
    
    desktop_app = DesktopApp(kernel)
    
    with loop:
        # We schedule the desktop app to run indefinitely within the loop
        try:
            loop.run_until_complete(desktop_app.run())
        except RuntimeError as e:
            if "Event loop stopped before Future completed" not in str(e):
                raise
