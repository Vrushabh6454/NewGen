"""System tray icon: open/minimise the notch, notifications, quit."""

from __future__ import annotations

import logging

from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

logger = logging.getLogger(__name__)


class SystemTrayIcon(QSystemTrayIcon):
    def __init__(self, app: QApplication, overlay) -> None:
        super().__init__()
        self.app = app
        self.overlay = overlay

        self.setIcon(self.app.style().standardIcon(self.app.style().StandardPixmap.SP_ComputerIcon))
        self.setToolTip("NewGen")

        self.menu = QMenu()
        self.toggle_action = QAction("Open / Minimise NewGen (Alt+Space)")
        self.toggle_action.triggered.connect(self.overlay.toggle_visibility)
        self.menu.addAction(self.toggle_action)
        self.menu.addSeparator()
        self.quit_action = QAction("Quit")
        self.quit_action.triggered.connect(self.app.quit)
        self.menu.addAction(self.quit_action)
        self.setContextMenu(self.menu)

        self.activated.connect(self._on_activated)
        self.messageClicked.connect(self._on_message_clicked)
        self.show()

    def notify(self, title: str, body: str, ms: int = 5000) -> None:
        """Windows toast via the tray (used when a task finishes in the background)."""
        try:
            self.showMessage(title, body, QSystemTrayIcon.MessageIcon.Information, ms)
        except Exception as e:
            logger.debug("Tray notification failed: %s", e)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.overlay.toggle_visibility()

    def _on_message_clicked(self) -> None:
        expand = getattr(self.overlay, "expand_by_user", None)
        if callable(expand):
            expand(focus=True)
