"""History drawer: the recent tasks, each with Run again / Undo.

    History                                         ✕
    ● check python version        2 min ago · 1.2 s   Run again
    ● rename the screenshots       1 h ago · 4.8 s    Run again  Undo
    ○ open spotify                 yesterday · —      Run again

Entries come from `bridge.getTaskHistory()`:
    [{id, input, status, result, created, duration_ms, undoable}]
Rows are pooled and reused between refreshes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .theme import ACCENTS, DARK, PRIMARY, Theme, button_css, card_css, label_css, scrollbar_css, tool_css

OK_STATUSES = {"completed", "done", "ok", "success", "succeeded"}
FAIL_STATUSES = {"failed", "error", "cancelled", "canceled", "interrupted", "denied"}


def relative_time(value: Any, now: datetime | None = None) -> str:
    """'just now', '3 min ago', '2 h ago', 'yesterday', '12 Mar'."""
    if not value:
        return ""
    try:
        if isinstance(value, (int, float)):
            dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
        else:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return str(value)[:16]
    now = now or datetime.now(dt.tzinfo)
    if dt.tzinfo is None and now.tzinfo is not None:
        now = now.replace(tzinfo=None)
    secs = (now - dt).total_seconds()
    if secs < 45:
        return "just now"
    if secs < 3600:
        return f"{int(secs // 60)} min ago"
    if secs < 86400:
        return f"{int(secs // 3600)} h ago"
    if secs < 2 * 86400:
        return "yesterday"
    if secs < 7 * 86400:
        return f"{int(secs // 86400)} days ago"
    return dt.strftime("%d %b")


def duration_text(ms: Any) -> str:
    try:
        ms = float(ms)
    except (TypeError, ValueError):
        return "—"
    if ms <= 0:
        return "—"
    if ms < 1000:
        return f"{ms:.0f} ms"
    if ms < 60000:
        return f"{ms / 1000:.1f} s"
    return f"{ms / 60000:.0f} min"


class HistoryRow(QFrame):
    """One task: a summary line; click it to see the steps and the answer."""

    actionTriggered = pyqtSignal(str)
    toggled = pyqtSignal(str, bool)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.entry: dict[str, Any] = {}
        self.expanded = False
        self._theme = DARK
        self._accent = PRIMARY
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.top = QWidget(self)
        self.top.setFixedHeight(46)
        self.top.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self.top)
        lay.setContentsMargins(10, 0, 10, 0)
        lay.setSpacing(8)
        self.chevron = QLabel("›", self.top)
        self.chevron.setFixedWidth(10)
        self.dot = QLabel("●", self.top)
        self.dot.setFixedWidth(12)
        self.text = QLabel("", self.top)
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.meta = QLabel("", self.top)
        self.meta.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.meta.setFixedWidth(130)
        self.rerun = QPushButton("Run again", self.top)
        self.undo = QPushButton("Undo", self.top)
        for b in (self.rerun, self.undo):
            b.setFixedHeight(24)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(self._on_button)
        lay.addWidget(self.chevron)
        lay.addWidget(self.dot)
        lay.addWidget(self.text, 1)
        lay.addWidget(self.meta)
        lay.addWidget(self.rerun)
        lay.addWidget(self.undo)
        outer.addWidget(self.top)
        self.details = QLabel("", self)
        self.details.setWordWrap(True)
        self.details.setTextFormat(Qt.TextFormat.RichText)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.details.setContentsMargins(40, 0, 14, 12)
        self.details.setAccessibleName("Task details")
        self.details.hide()
        outer.addWidget(self.details)

    def set_entry(self, entry: dict[str, Any], expanded: bool = False) -> None:
        self.entry = entry
        status = str(entry.get("status") or "").lower()
        ok = status in OK_STATUSES
        colour = ACCENTS["success"] if ok else (ACCENTS["error"] if status in FAIL_STATUSES else ACCENTS["paused"])
        self.dot.setText("✓" if ok else ("✗" if status in FAIL_STATUSES else "○"))
        self.dot.setStyleSheet(f"color:{colour};font-size:12px;font-weight:700;background:transparent;")
        text = str(entry.get("input") or "").strip() or "(no input)"
        self.text.setText(text)
        self.text.setToolTip(str(entry.get("result") or text)[:400])
        self.meta.setText(f"{relative_time(entry.get('created'))} · {duration_text(entry.get('duration_ms'))}")
        tid = entry.get("id")
        self.rerun.setProperty("action", f"rerun:{tid}")
        self.rerun.setAccessibleName(f"Run again: {text}")
        self.undo.setProperty("action", f"undo:{tid}")
        self.undo.setAccessibleName(f"Undo: {text}")
        self.undo.setVisible(bool(entry.get("undoable")))
        self.details.setText(details_html(entry, self._theme))
        self.set_expanded(expanded, emit=False)

    def set_expanded(self, on: bool, emit: bool = True) -> None:
        self.expanded = on
        self.details.setVisible(on)
        self.chevron.setText("⌄" if on else "›")
        self.top.setAccessibleName(("Hide" if on else "Show") + " details")
        if emit:
            self.toggled.emit(str(self.entry.get("id") or ""), on)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.top.geometry().contains(event.position().toPoint()):
            self.set_expanded(not self.expanded)
            event.accept()
            return
        super().mousePressEvent(event)

    def set_theme(self, theme: Theme, accent: str) -> None:
        self._theme, self._accent = theme, accent
        self.setStyleSheet(card_css(theme))
        self.chevron.setStyleSheet(label_css(theme, 13, dim=True))
        self.text.setStyleSheet(label_css(theme, 12.5, weight=500))
        self.meta.setStyleSheet(label_css(theme, 10.5, dim=True))
        self.details.setStyleSheet(label_css(theme, 11.5, dim=True))
        self.rerun.setStyleSheet(button_css(theme, accent, small=True, radius=8))
        self.undo.setStyleSheet(button_css(theme, accent, small=True, radius=8))
        if self.entry:
            self.details.setText(details_html(self.entry, theme))

    def _on_button(self) -> None:
        btn = self.sender()
        action = btn.property("action") if btn is not None else ""
        if action:
            self.actionTriggered.emit(action)


def details_html(entry: dict[str, Any], theme: Theme) -> str:
    """Steps (✓/✗ tool · target — result), then the answer and the model."""
    from html import escape

    lines: list[str] = []
    for i, step in enumerate(entry.get("steps") or [], 1):
        ok = bool(step.get("ok"))
        mark = f"<span style='color:{ACCENTS['success'] if ok else ACCENTS['error']}'>{'✓' if ok else '✗'}</span>"
        tool = escape(str(step.get("tool") or "").replace(".", "_"))
        target = escape(str(step.get("target") or "")[:90])
        summary = escape(str(step.get("summary") or "")[:160])
        line = f"{mark} <b style='color:{theme.fg}'>{i}. {tool}</b>"
        if target:
            line += f" · {target}"
        if summary:
            line += f" — {summary}"
        lines.append(line)
    if not lines:
        lines.append("No tool steps (answered directly).")
    result = str(entry.get("result") or "").strip()
    if result:
        shown = escape(result[:700]).replace("\n", "<br>") + ("…" if len(result) > 700 else "")
        lines.append(f"<br><span style='color:{theme.fg}'>Answer:</span> {shown}")
    model = str(entry.get("model") or "")
    if model:
        lines.append(f"<span style='color:{theme.fg_faint}'>{escape(model.replace('local:', 'local · ').replace('cloud:', 'cloud · '))}</span>")
    return "<br>".join(lines)


class HistoryView(QWidget):
    actionTriggered = pyqtSignal(str)
    closed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None, theme: Theme = DARK) -> None:
        super().__init__(parent)
        self._theme = theme
        self._accent = PRIMARY
        self.rows: list[HistoryRow] = []
        self.entries: list[dict[str, Any]] = []
        self._expanded: set[str] = set()  # entry ids the user opened (kept across refreshes)
        self.setAccessibleName("Task history")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        head = QHBoxLayout()
        self.title = QLabel("History", self)
        self.count = QLabel("", self)
        self.close_btn = QToolButton(self)
        self.close_btn.setText("✕")
        self.close_btn.setToolTip("Back (Esc)")
        self.close_btn.setAccessibleName("Close history")
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self.closed)
        head.addWidget(self.title)
        head.addWidget(self.count)
        head.addStretch(1)
        head.addWidget(self.close_btn)
        lay.addLayout(head)

        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.container = QWidget(self.scroll_area)
        self._list = QVBoxLayout(self.container)
        self._list.setContentsMargins(0, 0, 4, 0)
        self._list.setSpacing(6)
        self.empty = QLabel("No tasks yet — ask NewGen something.", self.container)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._list.addWidget(self.empty)
        self._list.addStretch(1)
        self.scroll_area.setWidget(self.container)
        lay.addWidget(self.scroll_area, 1)
        self.set_theme(theme, PRIMARY)

    # ---- API

    def set_entries(self, entries: list[dict[str, Any]]) -> None:
        self.entries = [e for e in entries if isinstance(e, dict)]
        while len(self.rows) < len(self.entries):
            row = HistoryRow(self.container)
            row.actionTriggered.connect(self.actionTriggered)
            row.toggled.connect(self._on_toggled)
            row.set_theme(self._theme, self._accent)
            self._list.insertWidget(self._list.count() - 1, row)
            self.rows.append(row)
        for row, entry in zip(self.rows, self.entries):
            row.set_entry(entry, expanded=str(entry.get("id") or "") in self._expanded)
            row.show()
        for row in self.rows[len(self.entries):]:
            row.hide()
        self.empty.setVisible(not self.entries)
        self.count.setText(f"{len(self.entries)}" if self.entries else "")

    def _on_toggled(self, entry_id: str, on: bool) -> None:
        if on:
            self._expanded.add(entry_id)
        else:
            self._expanded.discard(entry_id)

    def visible_rows(self) -> list[HistoryRow]:
        return [r for r in self.rows if not r.isHidden()]

    def set_theme(self, theme: Theme, accent: str) -> None:
        self._theme, self._accent = theme, accent
        self.title.setStyleSheet(label_css(theme, 13.5, weight=600))
        self.count.setStyleSheet(label_css(theme, 11, dim=True, mono=True))
        self.close_btn.setStyleSheet(tool_css(theme))
        self.empty.setStyleSheet(label_css(theme, 12, dim=True))
        self.scroll_area.setStyleSheet("QScrollArea{background:transparent;border:none;}" + scrollbar_css(theme))
        self.container.setStyleSheet("background:transparent;")
        for row in self.rows:
            row.set_theme(theme, accent)
