"""Screen executor — mouse, keyboard, scroll, and window operations (TRD §3.6).

Actions are grounded in semantic targets (e.g., "the Save button"), not
hardcoded coordinates (FR-9). The executor uses the perception hierarchy
to locate elements before acting.

Phase 0 scope: screen perception + basic screen actions only.
Phase 2 adds: browser, files, terminal.

Every action passes through the policy gate before execution.
"""

from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import dataclass

from newgen.core.contracts import RiskTier, ToolDescriptor
from newgen.perception.accessibility import AccessibilityPerception, UIElement

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool descriptors for all Phase 0 screen actions
# ---------------------------------------------------------------------------


SCREEN_TOOLS: dict[str, ToolDescriptor] = {
    "app.launch": ToolDescriptor(
        name="app.launch",
        description="Launch an application by name",
        risk_tier=RiskTier.LOW,
        requires_confirmation=False,
        inputs=["app_name"],
        expected_postcondition="app.is_running(app_name) == True",
        reversible=False,
        undo_action="",
    ),
    "screen.click": ToolDescriptor(
        name="screen.click",
        description="Click on a UI element identified by semantic description",
        risk_tier=RiskTier.MEDIUM,
        requires_confirmation=False,
        inputs=["target_description"],
        expected_postcondition="",
        reversible=False,
        undo_action="",
    ),
    "screen.type": ToolDescriptor(
        name="screen.type",
        description="Type text at the current cursor position",
        risk_tier=RiskTier.MEDIUM,
        requires_confirmation=False,
        inputs=["text"],
        expected_postcondition="",
        reversible=True,
        undo_action="screen.select_all + screen.delete",
    ),
    "screen.scroll": ToolDescriptor(
        name="screen.scroll",
        description="Scroll in a direction",
        risk_tier=RiskTier.LOW,
        requires_confirmation=False,
        inputs=["direction", "amount"],
        expected_postcondition="",
        reversible=True,
        undo_action="screen.scroll(opposite_direction, amount)",
    ),
    "screen.capture": ToolDescriptor(
        name="screen.capture",
        description="Capture a screenshot of the current screen",
        risk_tier=RiskTier.LOW,
        requires_confirmation=False,
        inputs=[],
        expected_postcondition="",
        reversible=False,
        undo_action="",
    ),
}


@dataclass
class ActionResult:
    """Result of a screen action execution."""

    success: bool
    action: str
    target: str = ""
    message: str = ""
    before_state: dict[str, object] = None  # type: ignore[assignment]
    after_state: dict[str, object] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.before_state is None:
            self.before_state = {}
        if self.after_state is None:
            self.after_state = {}


class ScreenExecutor:
    """Execute screen actions: launch apps, click, type, scroll.

    App launch is the canonical DETERMINISTIC fast path — no model call,
    < 800ms target. Other actions use the perception hierarchy to find
    elements before acting.

    Usage:
        executor = ScreenExecutor(accessibility=accessibility_perception)
        result = executor.launch_app("Chrome")
        result = executor.click("Save button")
    """

    def __init__(
        self,
        accessibility: AccessibilityPerception | None = None,
    ) -> None:
        self._accessibility = accessibility or AccessibilityPerception()

        # Common app name → executable mappings for Windows
        self._app_registry: dict[str, str] = {
            "chrome": "chrome",
            "google chrome": "chrome",
            "firefox": "firefox",
            "edge": "msedge",
            "microsoft edge": "msedge",
            "notepad": "notepad",
            "calculator": "calc",
            "explorer": "explorer",
            "file explorer": "explorer",
            "terminal": "wt",
            "windows terminal": "wt",
            "cmd": "cmd",
            "command prompt": "cmd",
            "powershell": "powershell",
            "paint": "mspaint",
            "snipping tool": "snippingtool",
            "task manager": "taskmgr",
            "settings": "ms-settings:",
            "setting": "ms-settings:",
            "control panel": "control",
        }

    def get_tool_descriptor(self, action_name: str) -> ToolDescriptor | None:
        """Get the tool descriptor for a given action name."""
        return SCREEN_TOOLS.get(action_name)

    def _smart_find_windows_app(self, app_name: str) -> str | None:
        """Use PowerShell Get-StartApps to find Windows UWP and Desktop apps dynamically."""
        import subprocess
        import sys
        
        if sys.platform != "win32":
            return None
            
        try:
            # Query all installed start menu apps
            # CREATE_NO_WINDOW (0x08000000) prevents the brief console popup
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Get-StartApps | Select-Object -Property Name, AppID | ConvertTo-Json -Compress"],
                capture_output=True,
                text=True,
                creationflags=0x08000000
            )
            
            if result.returncode != 0 or not result.stdout.strip():
                return None
                
            import json
            apps = json.loads(result.stdout)
            if not isinstance(apps, list):
                apps = [apps]
                
            target = app_name.lower().replace(" ", "")
            
            # 1. Try exact or contains match
            for app in apps:
                name = app.get("Name", "").lower().replace(" ", "")
                if target == name or target in name or name in target:
                    appid = app.get("AppID")
                    if appid:
                        return f"explorer shell:AppsFolder\\{appid}"
                        
        except Exception as e:
            logger.warning("Smart app search failed: %s", e)
            
        return None

    def launch_app(self, app_name: str) -> ActionResult:
        """Launch an application by name — DETERMINISTIC, no model call.

        This is the Phase 0 fast path. Target: < 800ms total.

        Args:
            app_name: Application name (e.g., "Chrome", "Notepad").

        Returns:
            ActionResult indicating success or failure.
        """
        normalized = app_name.strip().lower()
        executable = self._app_registry.get(normalized)
        is_shell_command = False

        if executable is None:
            # Smart system: search the Windows Start Menu dynamically
            smart_cmd = self._smart_find_windows_app(app_name)
            if smart_cmd:
                executable = smart_cmd
                is_shell_command = True
            else:
                # Try launching by name directly (Windows will search PATH)
                executable = normalized
                logger.info("App '%s' not found dynamically — trying direct launch", app_name)

        logger.info("Launching app: %s (executable: %s)", app_name, executable)

        try:
            import sys
            
            if is_shell_command:
                # Execution from smart search (e.g., explorer shell:AppsFolder\...)
                subprocess.Popen(
                    executable,
                    shell=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            elif sys.platform == "win32":
                # Fallback path logic
                cmd = f'start "" "{executable}"' if not executable.startswith("ms-") else f'start {executable}'
                subprocess.Popen(
                    cmd,
                    shell=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                subprocess.Popen(
                    [executable],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

            return ActionResult(
                success=True,
                action="app.launch",
                target=app_name,
                message=f"Launched {app_name}",
                after_state={"app_launched": app_name},
            )
        except FileNotFoundError:
            logger.error("App '%s' not found (executable: %s)", app_name, executable)
            return ActionResult(
                success=False,
                action="app.launch",
                target=app_name,
                message=f"Could not find application: {app_name}",
            )
        except Exception as e:
            logger.error("Failed to launch '%s': %s", app_name, e)
            return ActionResult(
                success=False,
                action="app.launch",
                target=app_name,
                message=f"Failed to launch {app_name}: {e}",
            )

    def click(self, target_description: str) -> ActionResult:
        """Click on a UI element by semantic description.

        Uses the perception hierarchy to find the element:
        1. Accessibility tree (cheapest, most reliable)
        2. Falls back to caller for OCR/vision if not found

        Args:
            target_description: Natural language description (e.g., "Save button").

        Returns:
            ActionResult indicating success or failure.
        """
        # Try accessibility tree first
        element = self._accessibility.find_element(target_description)

        if element is not None and element.bounds != (0, 0, 0, 0):
            return self._click_element(element, target_description)

        return ActionResult(
            success=False,
            action="screen.click",
            target=target_description,
            message=f"Could not find element: '{target_description}' via accessibility tree",
        )

    def click_at(self, x: int, y: int) -> ActionResult:
        """Click at specific coordinates (used after grounding via perception).

        This is NOT the preferred path — semantic targeting is preferred.
        Used only when perception has already resolved coordinates.

        Args:
            x: Screen X coordinate.
            y: Screen Y coordinate.
        """
        try:
            import pyautogui  # type: ignore[import-untyped]

            pyautogui.click(x, y)
            return ActionResult(
                success=True,
                action="screen.click",
                target=f"({x}, {y})",
                message=f"Clicked at ({x}, {y})",
            )
        except Exception as e:
            return ActionResult(
                success=False,
                action="screen.click",
                target=f"({x}, {y})",
                message=f"Click failed: {e}",
            )

    def type_text(self, text: str, interval: float = 0.02) -> ActionResult:
        """Type text at the current cursor position.

        Args:
            text: Text to type.
            interval: Delay between keystrokes in seconds.
        """
        try:
            import pyautogui  # type: ignore[import-untyped]

            pyautogui.typewrite(text, interval=interval)
            return ActionResult(
                success=True,
                action="screen.type",
                target=text[:50],
                message=f"Typed: '{text[:50]}{'...' if len(text) > 50 else ''}'",
            )
        except Exception as e:
            return ActionResult(
                success=False,
                action="screen.type",
                target=text[:50],
                message=f"Type failed: {e}",
            )

    def scroll(self, direction: str = "down", amount: int = 3) -> ActionResult:
        """Scroll the screen.

        Args:
            direction: "up" or "down".
            amount: Number of scroll clicks.
        """
        try:
            import pyautogui  # type: ignore[import-untyped]

            clicks = amount if direction == "up" else -amount
            pyautogui.scroll(clicks)
            return ActionResult(
                success=True,
                action="screen.scroll",
                target=direction,
                message=f"Scrolled {direction} by {amount}",
            )
        except Exception as e:
            return ActionResult(
                success=False,
                action="screen.scroll",
                target=direction,
                message=f"Scroll failed: {e}",
            )

    def capture_screenshot(self) -> bytes | None:
        """Capture the current screen as PNG bytes.

        Returns:
            PNG image bytes, or None on failure.
        """
        try:
            import mss  # type: ignore[import-untyped]

            with mss.mss() as sct:
                monitor = sct.monitors[1]  # Primary monitor
                screenshot = sct.grab(monitor)

                from PIL import Image
                import io

                img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
                buffer = io.BytesIO()
                img.save(buffer, format="PNG")
                return buffer.getvalue()
        except Exception as e:
            logger.error("Screenshot capture failed: %s", e)
            return None

    def _click_element(
        self, element: UIElement, description: str
    ) -> ActionResult:
        """Click on a found UI element at its center point."""
        cx, cy = element.center
        logger.info(
            "Clicking element '%s' (role=%s) at (%d, %d)",
            element.name,
            element.role,
            cx,
            cy,
        )

        try:
            import pyautogui  # type: ignore[import-untyped]

            pyautogui.click(cx, cy)
            return ActionResult(
                success=True,
                action="screen.click",
                target=description,
                message=f"Clicked '{element.name}' [{element.role}] at ({cx}, {cy})",
                before_state={"target": description},
                after_state={"clicked_element": element.name, "position": (cx, cy)},
            )
        except Exception as e:
            return ActionResult(
                success=False,
                action="screen.click",
                target=description,
                message=f"Click failed on '{element.name}': {e}",
            )
