"""Live voice waveform: a row of bars that follow the microphone / speaker level.

Fed by the bridge's `audioLevel(float)` (0..1, ~20 Hz). Bars are smoothed, get a
little per-bar noise so they feel alive, and are tinted pink while listening or
with the notch accent while NewGen speaks. Clicking it interrupts (the notch decides
whether that means "stop listening" or "stop speaking").
"""

from __future__ import annotations

import math
import random
from typing import Any

from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QWidget

from .theme import ACCENTS


class Waveform(QWidget):
    clicked = pyqtSignal()

    BARS = 14
    BAR_W = 3
    GAP = 1

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(self.BARS * (self.BAR_W + self.GAP) - self.GAP, 20)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Voice level (click to interrupt)")
        self.setToolTip("Click to interrupt")
        self._level = 0.0
        self._heights = [0.12] * self.BARS
        self._colour = QColor(ACCENTS["listening"])
        self._reduced = False
        self._rng = random.Random(7)
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    # ---- API

    @property
    def level(self) -> float:
        return self._level

    @property
    def heights(self) -> list[float]:
        return list(self._heights)

    @property
    def active(self) -> bool:
        return self._timer.isActive() or (self._reduced and not self.isHidden())

    def set_level(self, level: float) -> None:
        try:
            level = float(level)
        except (TypeError, ValueError):
            return
        self._level = max(0.0, min(1.0, level))
        if self._reduced or not self._timer.isActive():
            self._settle()  # no animation clock: snap to the level
            self.update()

    def set_colour(self, colour: str | QColor) -> None:
        self._colour = QColor(colour)
        self.update()

    def set_reduced_motion(self, reduced: bool) -> None:
        self._reduced = bool(reduced)
        if self._reduced:
            self._timer.stop()
            self._settle()
            self.update()
        elif self.isVisible():
            self._timer.start()

    def set_active(self, active: bool) -> None:
        if active and not self._reduced:
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
        if not active:
            self._level = 0.0
            self._heights = [0.12] * self.BARS
        self.update()

    # ---- animation

    def _envelope(self, i: int) -> float:
        # Centre bars reach higher than the edges
        x = (i - (self.BARS - 1) / 2) / (self.BARS / 2)
        return 0.45 + 0.55 * math.cos(x * math.pi / 2)

    def _settle(self) -> None:
        self._heights = [max(0.12, self._level * self._envelope(i)) for i in range(self.BARS)]

    def _tick(self) -> None:
        self._phase += 0.18
        for i in range(self.BARS):
            noise = 0.18 * self._level * (self._rng.random() - 0.5) + 0.06 * self._level * math.sin(self._phase + i * 0.7)
            target = max(0.12, min(1.0, self._level * self._envelope(i) + noise))
            self._heights[i] += (target - self._heights[i]) * 0.38
        self.update()

    # ---- painting / input

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        h = self.height()
        cy = h / 2
        for i, frac in enumerate(self._heights):
            bar_h = max(3.0, frac * (h - 2))
            c = QColor(self._colour)
            c.setAlphaF(0.55 + 0.45 * min(1.0, frac))
            p.setBrush(c)
            x = i * (self.BAR_W + self.GAP)
            p.drawRoundedRect(QRectF(x, cy - bar_h / 2, self.BAR_W, bar_h), 1.5, 1.5)
        p.end()

    def mousePressEvent(self, event: Any) -> None:
        self.clicked.emit()
        event.accept()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if not self._reduced:
            self._timer.start()

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self._timer.stop()
