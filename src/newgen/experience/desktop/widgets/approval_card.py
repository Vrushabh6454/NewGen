"""Approval card: what NewGen wants to do, how risky it is, and exactly what will run.

    ╭ ● HIGH   Run a shell command ────────────────────────╮
    │ ┌──────────────────────────────────────────────────┐ │
    │ │ rm -rf build/                                    │ │  ← monospace, selectable, scrolls after 4 lines
    │ └──────────────────────────────────────────────────┘ │
    │ in D:\\project\\NewGen                                 │
    │ ⚠ outside the sandbox                                │
    ╰──────────────────────────────────────────────────────╯

The buttons (Deny / Allow once / Allow for session) live in the notch's action row,
so the keyboard handling (Enter / Esc) stays in one place.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QSizePolicy, QVBoxLayout, QWidget

from .theme import ACCENTS, DARK, RISK_COLOURS, Theme, badge_css, card_css, code_css, label_css

RISK_LABELS = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "critical": "CRITICAL 🔒"}

CODE_LINE_H = 17
CODE_MAX_LINES = 4
CODE_PAD = 20  # stylesheet padding + border + document margin, top and bottom


class ApprovalCard(QFrame):
    """Renders one approval request. Call `set_approval(dict)`; read `preferred_height()`."""

    def __init__(self, parent: QWidget | None = None, theme: Theme = DARK) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._theme = theme
        self._approval: dict[str, Any] = {}
        self._code_lines = 1

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)
        self.risk = QLabel("", self)
        self.risk.setFixedHeight(20)
        self.risk.setAccessibleName("Risk level")
        self.desc = QLabel("", self)
        self.desc.setWordWrap(True)
        self.desc.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.desc.setAccessibleName("Action description")
        top.addWidget(self.risk, 0, Qt.AlignmentFlag.AlignTop)
        top.addWidget(self.desc, 1)
        lay.addLayout(top)

        self.code = QPlainTextEdit(self)
        self.code.setReadOnly(True)
        self.code.setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # selectable, but Tab skips it
        self.code.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.code.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.code.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.code.setAccessibleName("Exact command or value")
        self.code.document().setDocumentMargin(2)
        lay.addWidget(self.code)

        self.cwd = QLabel("", self)
        self.cwd.setAccessibleName("Working directory")
        self.reason = QLabel("", self)
        self.reason.setWordWrap(True)
        self.reason.setAccessibleName("Reason approval is needed")
        lay.addWidget(self.cwd)
        lay.addWidget(self.reason)

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.set_theme(theme)

    # ---- API

    @property
    def approval(self) -> dict[str, Any]:
        return dict(self._approval)

    def set_approval(self, approval: dict[str, Any] | None) -> None:
        approval = dict(approval or {})
        self._approval = approval
        risk = str(approval.get("risk") or "").lower()
        colour = RISK_COLOURS.get(risk, ACCENTS["attention"])
        self.risk.setText(RISK_LABELS.get(risk, risk.upper()))
        self.risk.setVisible(bool(risk))
        self.risk.setStyleSheet(badge_css(colour, filled=risk == "critical"))
        self.setStyleSheet(card_css(self._theme, colour) + self._inner_css())

        action, target = approval.get("action") or "", approval.get("target") or ""
        desc = approval.get("description") or (f"{action} → {target}" if target else action) or "Allow this action?"
        self.desc.setText(desc)

        code = approval.get("command") or approval.get("value") or approval.get("path") or ""
        if not code and target and target != desc:
            code = target
        code = str(code)
        self.code.setPlainText(code)
        self.code.setVisible(bool(code))
        self._code_lines = self._estimate_lines(code)
        self.code.setFixedHeight(self._code_lines * CODE_LINE_H + CODE_PAD)

        cwd = approval.get("cwd") or ""
        self.cwd.setText(f"in {cwd}" if cwd else "")
        self.cwd.setVisible(bool(cwd))
        reason = approval.get("reason") or ""
        self.reason.setText(f"⚠ {reason}" if reason else "")
        self.reason.setVisible(bool(reason))
        self.updateGeometry()

    def preferred_height(self) -> int:
        """Height the notch should reserve for this card at its current width."""
        h = 10 + 10  # margins
        width = max(self.width() - 24, 360)
        fm = QFontMetrics(self.desc.font())
        desc_lines = max(1, min(3, -(-fm.horizontalAdvance(self.desc.text()) // max(1, width - 80))))
        h += max(20, desc_lines * (fm.lineSpacing() + 1))
        if not self.code.isHidden():
            h += 6 + self._code_lines * CODE_LINE_H + CODE_PAD
        if not self.cwd.isHidden():
            h += 6 + 16
        if not self.reason.isHidden():
            h += 6 + 16
        return h

    def set_theme(self, theme: Theme) -> None:
        self._theme = theme
        if self._approval:
            self.set_approval(self._approval)  # re-tints the card border for the risk
        else:
            self.setStyleSheet(card_css(theme) + self._inner_css())
        self.desc.setStyleSheet(label_css(theme, 12.5, weight=600))
        self.code.setStyleSheet(code_css(theme))
        self.cwd.setStyleSheet(label_css(theme, 11, dim=True, mono=True))
        self.reason.setStyleSheet(label_css(theme, 11.5, dim=True))

    # ---- internals

    def _inner_css(self) -> str:
        return ""

    @staticmethod
    def _estimate_lines(code: str) -> int:
        lines = 0
        for raw in code.splitlines() or [""]:
            lines += 1 + len(raw) // 72  # rough wrap estimate for the strip width
        return max(1, min(CODE_MAX_LINES, lines))
