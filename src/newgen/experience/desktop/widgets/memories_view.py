"""Memories: what NewGen remembers about the user, to review, edit and delete.

    Memories · 4                         [ filter…      ]  ✕
    PROFILE     The user's dog is called Bruno.             ✕
    PREFERENCE  The user keeps reports in D:\\work.          ✕
    NOTE        The user is learning Japanese.               ✕

Entries come from `bridge.getMemories()`: [{id, text, kind, source, created}].
Click a memory's text to edit it; Enter saves (`edited(id, text)`), Esc cancels.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .theme import ACCENTS, DARK, PRIMARY, FONT_UI, Theme, badge_css, label_css, rgba, scrollbar_css, tool_css

KIND_LABELS = {"profile": "PROFILE", "preference": "PREFERENCE", "note": "NOTE"}
KIND_COLOURS = {"profile": ACCENTS["thinking"], "preference": ACCENTS["executing"], "note": ACCENTS["idle"]}
EMPTY_TEXT = ("Nothing saved yet. Tell NewGen something lasting about yourself, "
              "e.g. \u201cmy dog\u2019s name is Bruno\u201d.")


class MemoryRow(QFrame):
    edited = pyqtSignal(str, str)
    deleted = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.mem_id = ""
        self._original = ""
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 4, 4)
        lay.setSpacing(8)
        self.kind = QLabel(self)
        self.kind.setFixedWidth(86)
        self.kind.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.text = QLineEdit(self)
        self.text.setFrame(False)
        self.text.setAccessibleName("Memory text")
        self.text.editingFinished.connect(self._commit)
        self.delete_btn = QToolButton(self)
        self.delete_btn.setText("✕")
        self.delete_btn.setToolTip("Forget this")
        self.delete_btn.setAccessibleName("Forget this memory")
        self.delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_btn.clicked.connect(lambda: self.deleted.emit(self.mem_id))
        lay.addWidget(self.kind)
        lay.addWidget(self.text, 1)
        lay.addWidget(self.delete_btn)

    def set_entry(self, entry: dict[str, Any]) -> None:
        self.mem_id = str(entry.get("id") or "")
        kind = str(entry.get("kind") or "note")
        self.kind.setText(KIND_LABELS.get(kind, kind.upper()))
        self.kind.setStyleSheet(badge_css(KIND_COLOURS.get(kind, ACCENTS["idle"])))
        self._original = str(entry.get("text") or "")
        self.text.blockSignals(True)
        self.text.setText(self._original)
        self.text.setCursorPosition(0)
        self.text.setToolTip(self._original)
        self.text.blockSignals(False)

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key.Key_Escape and self.text.hasFocus():
            self.text.setText(self._original)
            self.text.clearFocus()
            return
        super().keyPressEvent(event)

    def _commit(self) -> None:
        new = self.text.text().strip()
        if new and new != self._original:
            self._original = new
            self.edited.emit(self.mem_id, new)
        elif not new:
            self.text.setText(self._original)

    def set_theme(self, theme: Theme, accent: str) -> None:
        self.setStyleSheet(f"MemoryRow{{background:{theme.fill};border:1px solid {theme.border};border-radius:10px;}}")
        self.text.setStyleSheet(
            f"QLineEdit{{background:transparent;color:{theme.fg};border:none;font-family:{FONT_UI};"
            f"font-size:12.5px;selection-background-color:{theme.selection};}}"
            f"QLineEdit:focus{{background:{theme.fill_hover};border-radius:6px;}}")
        self.delete_btn.setStyleSheet(tool_css(theme, 11))


class MemoriesView(QWidget):
    edited = pyqtSignal(str, str)
    deleted = pyqtSignal(str)
    closed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None, theme: Theme = DARK) -> None:
        super().__init__(parent)
        self._theme = theme
        self._accent = PRIMARY
        self.entries: list[dict[str, Any]] = []
        self._rows: list[MemoryRow] = []
        self.setAccessibleName("Memories")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.title = QLabel("Memories", self)
        self.filter = QLineEdit(self)
        self.filter.setPlaceholderText("Filter…")
        self.filter.setAccessibleName("Filter memories")
        self.filter.setFixedWidth(170)
        self.filter.setFixedHeight(24)
        self.filter.textChanged.connect(lambda _t: self._render())
        self.close_btn = QToolButton(self)
        self.close_btn.setText("✕")
        self.close_btn.setToolTip("Back (Esc)")
        self.close_btn.setAccessibleName("Close memories")
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self.closed)
        head.addWidget(self.title)
        head.addStretch(1)
        head.addWidget(self.filter)
        head.addWidget(self.close_btn)
        lay.addLayout(head)

        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body = QWidget(self.scroll_area)
        self.col = QVBoxLayout(self.body)
        self.col.setContentsMargins(0, 0, 6, 0)
        self.col.setSpacing(6)
        self.empty = QLabel(EMPTY_TEXT, self.body)
        self.empty.setWordWrap(True)
        self.col.addWidget(self.empty)
        self.col.addStretch(1)
        self.scroll_area.setWidget(self.body)
        lay.addWidget(self.scroll_area, 1)
        self.set_theme(theme, PRIMARY)

    # ---- API

    def set_entries(self, entries: list[dict[str, Any]]) -> None:
        order = {"profile": 0, "preference": 1, "note": 2}
        self.entries = sorted((e for e in entries or [] if isinstance(e, dict)),
                              key=lambda e: (order.get(str(e.get("kind")), 3), -float(e.get("created") or 0)))
        self._render()

    def visible_rows(self) -> list[MemoryRow]:
        return [r for r in self._rows if not r.isHidden()]

    def set_theme(self, theme: Theme, accent: str) -> None:
        self._theme, self._accent = theme, accent
        self.title.setStyleSheet(label_css(theme, 13.5, weight=600))
        self.empty.setStyleSheet(label_css(theme, 12, dim=True))
        self.close_btn.setStyleSheet(tool_css(theme))
        self.filter.setStyleSheet(
            f"QLineEdit{{background:{theme.fill};color:{theme.fg};border:1px solid {theme.border};"
            f"border-radius:8px;padding:0 8px;font-family:{FONT_UI};font-size:11.5px;}}"
            f"QLineEdit:focus{{border:1px solid {rgba(accent, 0.55)};}}")
        self.scroll_area.setStyleSheet("QScrollArea{background:transparent;border:none;}" + scrollbar_css(theme))
        self.body.setStyleSheet("background:transparent;")
        for row in self._rows:
            row.set_theme(theme, accent)

    # ---- internals

    def _render(self) -> None:
        needle = self.filter.text().strip().lower()
        shown = [e for e in self.entries if needle in str(e.get("text") or "").lower()]
        while len(self._rows) < len(shown):  # rows are pooled and reused
            row = MemoryRow(self.body)
            row.edited.connect(self.edited)
            row.deleted.connect(self._on_deleted)
            row.set_theme(self._theme, self._accent)
            self.col.insertWidget(self.col.count() - 1, row)
            self._rows.append(row)
        for i, row in enumerate(self._rows):
            if i < len(shown):
                row.set_entry(shown[i])
                row.show()
            else:
                row.hide()
        self.title.setText(f"Memories · {len(self.entries)}" if self.entries else "Memories")
        self.empty.setText(EMPTY_TEXT if not self.entries else "No memory matches the filter.")
        self.empty.setVisible(not shown)

    def _on_deleted(self, mem_id: str) -> None:
        self.entries = [e for e in self.entries if str(e.get("id")) != mem_id]
        self._render()
        self.deleted.emit(mem_id)
