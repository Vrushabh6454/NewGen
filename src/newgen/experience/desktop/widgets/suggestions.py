"""Suggestions dropdown under the notch input.

    ╭───────────────────────────────────────────────╮
    │ ◷  open notepad                    recent      │
    │ ▶  morning routine                 3 steps     │
    │ ⌘  find <query>                    search files│
    ╰───────────────────────────────────────────────╯

A small frameless window (so the island does not have to morph on every keystroke)
that never takes focus: the input keeps it and forwards Up/Down/Tab/Enter/Esc.
Rows are created once and reused.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QPoint, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from .theme import DARK, PRIMARY, Theme, label_css, rgba

ICONS = {"recent": "◷", "routine": "▶", "command": "⌘"}
MAX_ROWS = 6
ROW_H = 30
PAD = 6


class SuggestionRow(QWidget):
    clicked = pyqtSignal(int)

    def __init__(self, index: int, parent: QWidget) -> None:
        super().__init__(parent)
        self.index = index
        self.item: dict[str, Any] = {}
        self._selected = False
        self._theme = DARK
        self._accent = PRIMARY
        self.setFixedHeight(ROW_H)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 10, 0)
        lay.setSpacing(10)
        self.icon = QLabel("", self)
        self.icon.setFixedWidth(16)
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.text = QLabel("", self)
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.hint = QLabel("", self)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.icon)
        lay.addWidget(self.text, 1)
        lay.addWidget(self.hint)

    def set_item(self, item: dict[str, Any]) -> None:
        self.item = item
        kind = str(item.get("kind") or "recent")
        self.icon.setText(ICONS.get(kind, "·"))
        self.text.setText(str(item.get("text") or ""))
        self.hint.setText(str(item.get("hint") or ""))
        self.setAccessibleName(f"Suggestion: {item.get('text', '')}")

    def set_selected(self, selected: bool) -> None:
        if selected != self._selected:
            self._selected = selected
            self.update()

    def set_theme(self, theme: Theme, accent: str) -> None:
        self._theme, self._accent = theme, accent
        self.icon.setStyleSheet(label_css(theme, 12, dim=True))
        self.text.setStyleSheet(label_css(theme, 12.5))
        self.hint.setStyleSheet(label_css(theme, 10.5, faint=True))
        self.update()

    def paintEvent(self, _event: Any) -> None:
        if not self._selected:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = QColor(self._accent)
        c.setAlphaF(0.18)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(2, 1, -2, -1), 8, 8)
        p.end()

    def mousePressEvent(self, event: Any) -> None:
        self.clicked.emit(self.index)
        event.accept()


class SuggestionPopup(QWidget):
    """Frameless dropdown. `accepted(text)` when a row is clicked."""

    accepted = pyqtSignal(str)

    def __init__(self, owner: QWidget | None = None, theme: Theme = DARK) -> None:
        super().__init__(owner, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.NoDropShadowWindowHint
                         | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAccessibleName("Suggestions")
        self._theme = theme
        self._accent = PRIMARY
        self.items: list[dict[str, Any]] = []
        self.selected = -1
        lay = QVBoxLayout(self)
        lay.setContentsMargins(PAD, PAD, PAD, PAD)
        lay.setSpacing(0)
        self.rows: list[SuggestionRow] = []
        for i in range(MAX_ROWS):
            row = SuggestionRow(i, self)
            row.clicked.connect(self._on_row_clicked)
            row.hide()
            lay.addWidget(row)
            self.rows.append(row)
        self.set_theme(theme, PRIMARY)

    # ---- API

    def set_items(self, items: list[dict[str, Any]]) -> None:
        self.items = [i for i in items if isinstance(i, dict) and i.get("text")][:MAX_ROWS]
        for row, item in zip(self.rows, self.items):
            row.set_item(item)
            row.show()
        for row in self.rows[len(self.items):]:
            row.hide()
        self.selected = -1
        self._refresh_selection()
        self.setFixedHeight(len(self.items) * ROW_H + 2 * PAD)

    def show_below(self, top_left: QPoint, width: int) -> None:
        if not self.items:
            self.hide()
            return
        self.setFixedWidth(max(240, width))
        self.move(top_left)
        if not self.isVisible():
            self.show()
        self.raise_()

    def move_selection(self, delta: int) -> None:
        if not self.items:
            return
        n = len(self.items)
        if self.selected < 0:
            self.selected = 0 if delta > 0 else n - 1
        else:
            self.selected = (self.selected + delta) % n
        self._refresh_selection()

    def current_text(self) -> str:
        if 0 <= self.selected < len(self.items):
            return str(self.items[self.selected].get("text") or "")
        return ""

    def first_text(self) -> str:
        return str(self.items[0].get("text") or "") if self.items else ""

    def set_theme(self, theme: Theme, accent: str) -> None:
        self._theme, self._accent = theme, accent
        for row in self.rows:
            row.set_theme(theme, accent)
        self.update()

    # ---- internals

    def _refresh_selection(self) -> None:
        for i, row in enumerate(self.rows):
            row.set_selected(i == self.selected)

    def _on_row_clicked(self, index: int) -> None:
        if 0 <= index < len(self.items):
            self.selected = index
            self.accepted.emit(str(self.items[index].get("text") or ""))

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(r, 14, 14)
        p.fillPath(path, QColor(*self._theme.popup_bg))
        p.setPen(QPen(QColor(rgba_to_qcolor(self._theme.border)), 1))
        p.drawPath(path)
        p.end()


def rgba_to_qcolor(css: str) -> QColor:
    """'rgba(r,g,b,a)' or '#hex' -> QColor (stylesheet strings reused for painting)."""
    css = css.strip()
    if css.startswith("rgba"):
        parts = css[5:-1].split(",")
        c = QColor(int(parts[0]), int(parts[1]), int(parts[2]))
        c.setAlphaF(float(parts[3]))
        return c
    return QColor(css)


__all__ = ["SuggestionPopup", "SuggestionRow", "rgba_to_qcolor", "MAX_ROWS", "ICONS", "rgba"]
