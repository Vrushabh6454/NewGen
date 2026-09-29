from PyQt6.QtWidgets import QMessageBox

class PolicyDialogs:
    # Keep reference to prevent GC
    _active_dialog = None

    @staticmethod
    async def ask_confirmation(action: str, target: str) -> bool:
        """Shows a confirmation dialog asynchronously without blocking qasync."""
        import asyncio
        from PyQt6.QtCore import Qt
        
        loop = asyncio.get_event_loop()
        future = loop.create_future()
        
        box = QMessageBox()
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Agent Policy Confirmation")
        box.setText(f"The agent wants to perform a restricted action.")
        box.setInformativeText(f"Action: {action}\nTarget: {target}\n\nDo you want to allow this?")
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        box.setWindowFlags(box.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        
        def on_finished(result):
            if not future.done():
                future.set_result(result == QMessageBox.StandardButton.Yes)
                
        box.finished.connect(on_finished)
        
        PolicyDialogs._active_dialog = box
        box.show()
        
        try:
            return await future
        finally:
            PolicyDialogs._active_dialog = None
