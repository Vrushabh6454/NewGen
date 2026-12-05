"""Accessibility tree perception — cheapest and most reliable screen understanding.

This is the FIRST source in the perception hierarchy (TRD §6):
    Accessibility Tree → OCR → Screenshot → Gemini Vision

Uses Windows UI Automation (UIA) to extract the UI tree: element names, roles,
states, and bounding boxes. Structural data is always preferred over pixel-based
perception because it's free, fast, reliable, and doesn't require a model call.

Platform: Windows (via comtypes + UIAutomation COM interfaces).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# UI Automation control type IDs -> readable role names
CONTROL_TYPES: dict[int, str] = {
    50000: "Button", 50001: "Calendar", 50002: "CheckBox", 50003: "ComboBox",
    50004: "Edit", 50005: "Hyperlink", 50006: "Image", 50007: "ListItem",
    50008: "List", 50009: "Menu", 50010: "MenuBar", 50011: "MenuItem",
    50012: "ProgressBar", 50013: "RadioButton", 50014: "ScrollBar", 50015: "Slider",
    50016: "Spinner", 50017: "StatusBar", 50018: "Tab", 50019: "TabItem",
    50020: "Text", 50021: "ToolBar", 50022: "ToolTip", 50023: "Tree",
    50024: "TreeItem", 50025: "Custom", 50026: "Group", 50027: "Thumb",
    50028: "DataGrid", 50029: "DataItem", 50030: "Document", 50031: "SplitButton",
    50032: "Window", 50033: "Pane", 50034: "Header", 50035: "HeaderItem",
    50036: "Table", 50037: "TitleBar", 50038: "Separator", 50039: "SemanticZoom",
    50040: "AppBar",
}


def control_type_name(value: object) -> str:
    """Map a UIA control type ID to a role name (falls back to the raw value)."""
    try:
        return CONTROL_TYPES.get(int(str(value)), str(value))
    except (TypeError, ValueError):
        return str(value or "")


@dataclass
class UIElement:
    """A single UI element from the accessibility tree."""

    name: str = ""
    role: str = ""           # e.g., "Button", "Edit", "Text", "Window"
    value: str = ""
    state: str = ""          # e.g., "enabled", "focused", "selected"
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, width, height)
    children: list[UIElement] = field(default_factory=list)
    automation_id: str = ""
    class_name: str = ""
    process_id: int = 0

    @property
    def center(self) -> tuple[int, int]:
        """Center point of the element's bounding box."""
        x, y, w, h = self.bounds
        return (x + w // 2, y + h // 2)

    @property
    def is_interactive(self) -> bool:
        """Whether this element is likely interactive (button, edit, etc.)."""
        interactive_roles = {
            "Button", "Edit", "ComboBox", "CheckBox", "RadioButton",
            "Hyperlink", "MenuItem", "Tab", "Slider", "ListItem",
        }
        return self.role in interactive_roles


class AccessibilityPerception:
    """Extract UI tree from the current screen using Windows UI Automation.

    Usage:
        perception = AccessibilityPerception()
        tree = perception.get_focused_window_tree()
        element = perception.find_element("Save button")
    """

    def __init__(self) -> None:
        self._uia_available = False
        self._automation: object | None = None
        self._initialize_uia()

    def _initialize_uia(self) -> None:
        """Initialize Windows UI Automation COM interface."""
        try:
            import comtypes  # type: ignore[import-untyped]
            import comtypes.client  # type: ignore[import-untyped]

            try:
                comtypes.CoInitialize()  # this thread may not be set up if comtypes was first imported elsewhere
            except OSError:
                pass  # already initialised (in either mode): fine

            # Load the type library to get IUIAutomation interface
            UIAutomationClient = comtypes.client.GetModule("UIAutomationCore.dll")

            # CUIAutomation CLSID
            self._automation = comtypes.client.CreateObject(
                "{ff48dba4-60ef-4201-aa87-54103eef594e}",
                interface=UIAutomationClient.IUIAutomation,
            )
            self._uia_available = True
            logger.info("Windows UI Automation initialized successfully")
        except Exception as e:
            logger.warning("Windows UI Automation not available: %s", e)
            self._uia_available = False

    @property
    def is_available(self) -> bool:
        """Whether the accessibility API is available."""
        return self._uia_available

    def get_focused_window_tree(self, max_depth: int = 5) -> UIElement | None:
        """Get the UI tree of the currently focused window.

        Args:
            max_depth: Maximum depth to traverse (prevents excessive recursion).

        Returns:
            Root UIElement with children, or None if unavailable.
        """
        if not self._uia_available or self._automation is None:
            logger.debug("UIA not available — skipping accessibility tree")
            return None

        try:
            # Get the focused element and its parent window
            focused = self._automation.GetFocusedElement()  # type: ignore[union-attr]
            if focused is None:
                return None

            return self._element_to_ui_element(focused, depth=0, max_depth=max_depth)
        except Exception as e:
            logger.error("Failed to get focused window tree: %s", e)
            return None

    def get_desktop_tree(self, max_depth: int = 3) -> UIElement | None:
        """Get the UI tree starting from the desktop root.

        Limited depth by default to avoid excessive traversal.

        Args:
            max_depth: Maximum depth to traverse.

        Returns:
            Root UIElement representing the desktop.
        """
        if not self._uia_available or self._automation is None:
            return None

        try:
            root = self._automation.GetRootElement()  # type: ignore[union-attr]
            if root is None:
                return None
            return self._element_to_ui_element(root, depth=0, max_depth=max_depth)
        except Exception as e:
            logger.error("Failed to get desktop tree: %s", e)
            return None

    def find_element(
        self,
        description: str,
        root: UIElement | None = None,
    ) -> UIElement | None:
        """Find a UI element by natural language description.

        Performs a simple text match against element names and roles.
        For complex matching, the kernel escalates to a model.

        Args:
            description: Natural language description (e.g., "Save button").
            root: Root element to search from (defaults to focused window).

        Returns:
            Best matching UIElement, or None.
        """
        if root is None:
            root = self.get_focused_window_tree()

        if root is None:
            return None

        description_lower = description.lower()
        candidates: list[tuple[UIElement, float]] = []

        self._search_tree(root, description_lower, candidates)

        if not candidates:
            return None

        # Return the best match (highest score)
        candidates.sort(key=lambda x: x[1], reverse=True)
        best = candidates[0]
        logger.debug(
            "Found element '%s' (role=%s, score=%.2f) for description '%s'",
            best[0].name,
            best[0].role,
            best[1],
            description,
        )
        return best[0]

    def get_all_interactive_elements(
        self, root: UIElement | None = None
    ) -> list[UIElement]:
        """Get all interactive elements (buttons, text fields, etc.).

        Useful for understanding what actions are available on the current screen.

        Args:
            root: Root element to search from.

        Returns:
            List of interactive UIElements.
        """
        if root is None:
            root = self.get_focused_window_tree()

        if root is None:
            return []

        elements: list[UIElement] = []
        self._collect_interactive(root, elements)
        return elements

    def describe_screen(self, root: UIElement | None = None) -> str:
        """Generate a text description of the current screen from the UI tree.

        This is the cheapest way to answer "what's on my screen" — no model
        call, no OCR, no screenshot needed.

        Args:
            root: Root element to describe.

        Returns:
            Human-readable description of visible UI elements.
        """
        if root is None:
            root = self.get_focused_window_tree()

        if root is None:
            return "Unable to read screen — accessibility tree not available."

        lines: list[str] = []
        self._describe_element(root, lines, indent=0)
        return "\n".join(lines) if lines else "No visible elements found."

    def _element_to_ui_element(
        self, element: object, depth: int, max_depth: int
    ) -> UIElement:
        """Convert a UIA element to our UIElement dataclass."""
        try:
            name = str(getattr(element, "CurrentName", "") or "")
            role = control_type_name(getattr(element, "CurrentControlType", "") or "")
            value = ""
            automation_id = str(getattr(element, "CurrentAutomationId", "") or "")
            class_name = str(getattr(element, "CurrentClassName", "") or "")
            process_id = int(getattr(element, "CurrentProcessId", 0) or 0)

            # Get bounding rectangle
            try:
                rect = element.CurrentBoundingRectangle  # type: ignore[union-attr]
                bounds = (
                    int(rect.left),
                    int(rect.top),
                    int(rect.right - rect.left),
                    int(rect.bottom - rect.top),
                )
            except Exception:
                bounds = (0, 0, 0, 0)

            ui_element = UIElement(
                name=name,
                role=role,
                value=value,
                bounds=bounds,
                automation_id=automation_id,
                class_name=class_name,
                process_id=process_id,
            )

            # Recurse into children if within depth limit
            if depth < max_depth:
                try:
                    walker = self._automation.RawViewWalker  # type: ignore[union-attr]
                    child = walker.GetFirstChildElement(element)
                    while child is not None:
                        child_element = self._element_to_ui_element(
                            child, depth + 1, max_depth
                        )
                        ui_element.children.append(child_element)
                        child = walker.GetNextSiblingElement(child)
                except Exception:
                    pass

            return ui_element
        except Exception as e:
            logger.debug("Failed to convert UIA element: %s", e)
            return UIElement(name="<error>", role="Unknown")

    def _search_tree(
        self,
        element: UIElement,
        query: str,
        candidates: list[tuple[UIElement, float]],
    ) -> None:
        """Recursively search the UI tree for elements matching a query."""
        score = self._match_score(element, query)
        if score > 0:
            candidates.append((element, score))

        for child in element.children:
            self._search_tree(child, query, candidates)

    def _match_score(self, element: UIElement, query: str) -> float:
        """Score how well an element matches a natural language query."""
        score = 0.0
        name_lower = element.name.lower()
        role_lower = element.role.lower()

        # Exact name match
        if query == name_lower:
            score += 1.0

        # Name contains query
        elif query in name_lower:
            score += 0.7

        # Query contains element name
        elif name_lower and name_lower in query:
            score += 0.5

        # Role match (e.g., "button" in "Save button")
        if role_lower and role_lower in query:
            score += 0.3

        # Bonus for interactive elements
        if element.is_interactive and score > 0:
            score += 0.1

        return score

    def _collect_interactive(
        self, element: UIElement, result: list[UIElement]
    ) -> None:
        """Collect all interactive elements from the tree."""
        if element.is_interactive:
            result.append(element)
        for child in element.children:
            self._collect_interactive(child, result)

    def _describe_element(
        self, element: UIElement, lines: list[str], indent: int
    ) -> None:
        """Build a text description of the UI tree."""
        prefix = "  " * indent

        if element.name or element.role:
            parts = []
            if element.role:
                parts.append(f"[{element.role}]")
            if element.name:
                parts.append(f"'{element.name}'")
            if element.value:
                parts.append(f"value='{element.value}'")
            lines.append(f"{prefix}{' '.join(parts)}")

        for child in element.children:
            self._describe_element(child, lines, indent + 1)
