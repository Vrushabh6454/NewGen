"""Tasks: what NewGen is working on now, in front and in the background.

    Tasks                                                      ✕
    ● open youtube and search trailers   step 4 · browser_click   0:42   Open  Cancel
    ! sign me up on the form             needs your approval     1:10   Open  Cancel
    ✓ check disk space                   done                    0:03   Open

Entries come from `bridge.getJobs()` / `jobsChanged`: {jobs: [{id, title, status, steps, step,
waiting, elapsed, foreground}], running, needs_you}.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QToolButton, QVBoxLayout, QWidget

from .theme import ACCENTS, DARK, PRIMARY, Theme, button_css, card_css, label_css, scrollbar_css, tool_css

EMPTY_TEXT = "Nothing running. Slow tasks can continue here while you do something else."


def status_text(job: dict[str, Any]) -> str:
    status = str(job.get("status") or "")
    if status == "needs_you":
        return "needs your approval" if job.get("waiting") == "approval" else "has a question for you"
    if status == "running":
        steps = int(job.get("steps") or 0)
        step = str(job.get("step") or "").split(" → ")[0].replace(".", "_")
        where = "in front" if job.get("foreground") else "in the background"
        return (f"step {steps} · {step} · " if steps else "starting · ") + where
    return {"done": "done", "failed": "failed", "cancelled": "cancelled"}.get(status, status)


def clock(seconds: Any) -> str:
    try:
        s = int(float(seconds))
    except (TypeError, ValueError):
        return ""
    return f"{s // 60}:{s % 60:02d}"


class TaskRow(QFrame):
    actionTriggered = pyqtSignal(str)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.setFixedHeight(48)
        self.job: dict[str, Any] = {}
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 0, 10, 0)
        lay.setSpacing(10)
        self.dot = QLabel("●", self)
        self.dot.setFixedWidth(12)
        col = QVBoxLayout()
        col.setSpacing(0)
        self.title = QLabel("", self)
        self.status = QLabel("", self)
        col.addWidget(self.title)
        col.addWidget(self.status)
        self.elapsed = QLabel("", self)
        self.elapsed.setFixedWidth(40)
        self.elapsed.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.open_btn = QPushButton("Open", self)
        self.cancel_btn = QPushButton("Cancel", self)
        for b in (self.open_btn, self.cancel_btn):
            b.setFixedHeight(24)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_btn.clicked.connect(lambda: self.actionTriggered.emit(f"job_open:{self.job.get('id')}"))
        self.cancel_btn.clicked.connect(lambda: self.actionTriggered.emit(f"job_cancel:{self.job.get('id')}"))
        lay.addWidget(self.dot)
        lay.addLayout(col, 1)
        lay.addWidget(self.elapsed)
        lay.addWidget(self.open_btn)
        lay.addWidget(self.cancel_btn)

    def set_job(self, job: dict[str, Any]) -> None:
        self.job = job
        status = str(job.get("status") or "")
        mark, colour = {"running": ("●", ACCENTS["executing"]), "needs_you": ("!", ACCENTS["attention"]),
                        "done": ("✓", ACCENTS["success"]), "failed": ("✗", ACCENTS["error"]),
                        "cancelled": ("–", ACCENTS["paused"])}.get(status, ("●", ACCENTS["idle"]))
        self.dot.setText(mark)
        self.dot.setStyleSheet(f"color:{colour};font-size:12px;font-weight:700;background:transparent;")
        self.title.setText(str(job.get("title") or ""))
        self.status.setText(status_text(job))
        self.elapsed.setText(clock(job.get("elapsed")))
        active = status in ("running", "needs_you")
        self.open_btn.setVisible(not job.get("foreground"))
        self.open_btn.setText("Answer" if status == "needs_you" else "Open")
        self.cancel_btn.setVisible(active)

    def set_theme(self, theme: Theme, accent: str) -> None:
        self.setStyleSheet(card_css(theme))
        self.title.setStyleSheet(label_css(theme, 12.5, weight=500))
        self.status.setStyleSheet(label_css(theme, 10.5, dim=True))
        self.elapsed.setStyleSheet(label_css(theme, 10.5, dim=True, mono=True))
        self.open_btn.setStyleSheet(button_css(theme, accent, small=True, radius=8))
        self.cancel_btn.setStyleSheet(button_css(theme, accent, small=True, radius=8))


class TasksView(QWidget):
    actionTriggered = pyqtSignal(str)
    closed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None, theme: Theme = DARK) -> None:
        super().__init__(parent)
        self._theme = theme
        self._accent = PRIMARY
        self.rows: list[TaskRow] = []
        self.jobs: list[dict[str, Any]] = []
        self.setAccessibleName("Tasks")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        head = QHBoxLayout()
        self.title = QLabel("Tasks", self)
        self.close_btn = QToolButton(self)
        self.close_btn.setText("✕")
        self.close_btn.setToolTip("Back (Esc)")
        self.close_btn.setAccessibleName("Close tasks")
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self.closed)
        head.addWidget(self.title)
        head.addStretch(1)
        head.addWidget(self.close_btn)
        lay.addLayout(head)
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body = QWidget(self.scroll_area)
        self.col = QVBoxLayout(self.body)
        self.col.setContentsMargins(0, 0, 4, 0)
        self.col.setSpacing(6)
        self.empty = QLabel(EMPTY_TEXT, self.body)
        self.empty.setWordWrap(True)
        self.col.addWidget(self.empty)
        self.col.addStretch(1)
        self.scroll_area.setWidget(self.body)
        lay.addWidget(self.scroll_area, 1)
        self.set_theme(theme, PRIMARY)

    def set_jobs(self, jobs: list[dict[str, Any]]) -> None:
        self.jobs = [j for j in jobs or [] if isinstance(j, dict)]
        while len(self.rows) < len(self.jobs):
            row = TaskRow(self.body)
            row.actionTriggered.connect(self.actionTriggered)
            row.set_theme(self._theme, self._accent)
            self.col.insertWidget(self.col.count() - 1, row)
            self.rows.append(row)
        for row, job in zip(self.rows, self.jobs):
            row.set_job(job)
            row.show()
        for row in self.rows[len(self.jobs):]:
            row.hide()
        self.empty.setVisible(not self.jobs)

    def visible_rows(self) -> list[TaskRow]:
        return [r for r in self.rows if not r.isHidden()]

    def set_theme(self, theme: Theme, accent: str) -> None:
        self._theme, self._accent = theme, accent
        self.title.setStyleSheet(label_css(theme, 13.5, weight=600))
        self.empty.setStyleSheet(label_css(theme, 12, dim=True))
        self.close_btn.setStyleSheet(tool_css(theme))
        self.scroll_area.setStyleSheet("QScrollArea{background:transparent;border:none;}" + scrollbar_css(theme))
        self.body.setStyleSheet("background:transparent;")
        for row in self.rows:
            row.set_theme(theme, accent)
