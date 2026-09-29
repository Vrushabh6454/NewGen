import logging
from PyQt6.QtWidgets import QSystemTrayIcon, QMenu, QApplication
from PyQt6.QtGui import QIcon, QAction
from PyQt6.QtCore import Qt

logger = logging.getLogger(__name__)

class SystemTrayIcon(QSystemTrayIcon):
    def __init__(self, app: QApplication, overlay) -> None:
        super().__init__()
        self.app = app
        self.overlay = overlay
        
        # We need an icon. For now, use a generic built-in style.
        # In a real app, use QIcon("path_to_icon.png")
        self.setIcon(self.app.style().standardIcon(
            self.app.style().StandardPixmap.SP_ComputerIcon
        ))
        
        self.setToolTip("NewGen Agent OS")
        
        # Setup context menu
        self.menu = QMenu()
        
        self.toggle_action = QAction("Show/Hide Overlay (Alt+Space)")
        self.toggle_action.triggered.connect(self.overlay.toggle_visibility)
        self.menu.addAction(self.toggle_action)
        
        self.menu.addSeparator()
        
        self.quit_action = QAction("Quit")
        self.quit_action.triggered.connect(self.app.quit)
        self.menu.addAction(self.quit_action)
        
        self.setContextMenu(self.menu)
        
        # Handle left clicks
        self.activated.connect(self._on_activated)
        
        self.show()
        
    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.overlay.toggle_visibility()
