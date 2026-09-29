"""OverlayWindow — full-screen transparent WebEngine-based overlay.

Replaces the old QLineEdit/QTextEdit overlay with a rich HTML UI rendered
inside a QWebEngineView, connected to the kernel via QWebChannel bridge.

The window is frameless, always-on-top, and covers the full screen so the
HTML can render its own layout (centered interaction surface, spatial
target frames at the edges, status bar at the bottom, etc.).
"""

import logging
import os

from PyQt6.QtCore import Qt, QUrl, pyqtSlot
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QWidget, QVBoxLayout
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings
from PyQt6.QtWebChannel import QWebChannel

from newgen.core.kernel import AgentKernel

logger = logging.getLogger(__name__)


class OverlayPage(QWebEnginePage):
    """Custom page to suppress console noise and handle JS errors."""

    def javaScriptConsoleMessage(self, level, message, line, source):
        if level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
            logger.error("JS Error [%s:%d]: %s", source, line, message)
        else:
            logger.debug("JS [%s:%d]: %s", source, line, message)


class OverlayWindow(QWidget):
    """Full-screen transparent overlay rendering the NewGen HTML UI.

    Architecture:
        OverlayWindow (QWidget, frameless, full-screen)
          └─ QWebEngineView (loads overlay.html)
               └─ QWebChannel ↔ WebBridge (bridge.py)
                    └─ AgentKernel (processes commands, emits events)
    """

    def __init__(self, kernel: AgentKernel) -> None:
        super().__init__()
        self.kernel = kernel
        self._app = None  # Set by DesktopApp after construction
        self._bridge = None

        # Frameless, always-on-top, tool window (no taskbar entry)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)

        self._init_ui()

    def _init_ui(self) -> None:
        """Set up the QWebEngineView with transparent background."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # WebEngine view
        self.web_view = QWebEngineView(self)
        self._page = OverlayPage(self.web_view)
        self.web_view.setPage(self._page)

        # Transparent background so the HTML body bg shows through
        self._page.setBackgroundColor(QColor(0, 0, 0, 0))

        # Enable local content access
        settings = self._page.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)

        layout.addWidget(self.web_view)
        self.setLayout(layout)

        # Cover full screen
        self._resize_to_screen()

    def _resize_to_screen(self) -> None:
        """Size the overlay to cover the entire primary screen."""
        screen = self.screen()
        if screen:
            geo = screen.geometry()
            self.setGeometry(geo)
        else:
            self.resize(1920, 1080)

    def setup_bridge(self, bridge) -> None:
        """Connect the QWebChannel bridge and load the HTML.

        Called by DesktopApp after constructing the bridge with the kernel.

        Args:
            bridge: WebBridge instance (from bridge.py).
        """
        self._bridge = bridge

        # Set up web channel
        channel = QWebChannel(self._page)
        channel.registerObject("bridge", bridge)
        self._page.setWebChannel(channel)

        # Load the HTML file
        html_path = os.path.join(os.path.dirname(__file__), "overlay.html")
        self.web_view.setUrl(QUrl.fromLocalFile(html_path))

        logger.info("Overlay WebChannel bridge connected, HTML loaded")

    @pyqtSlot()
    def toggle_visibility(self) -> None:
        """Toggle overlay visibility (called from hotkey and tray)."""
        if self.isVisible():
            self.hide()
        else:
            self._resize_to_screen()  # Re-check screen geometry
            self.show()
            self.activateWindow()
            self.raise_()
            # Tell the bridge to activate
            if self._bridge:
                self._bridge.activate()

    def hideEvent(self, event) -> None:
        """When hiding, tell the JS UI to go idle."""
        if self._bridge:
            self._bridge.deactivate()
        super().hideEvent(event)

    def showEvent(self, event) -> None:
        """Ensure window gets focus when shown."""
        super().showEvent(event)
        self.activateWindow()
        self.raise_()
