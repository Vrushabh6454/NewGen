"""Target highlight — a glowing frame around the element NewGen is about to act on.

A frameless, always-on-top, fully click-through window that is only as big as
the target plus a little padding. It never takes focus and never swallows
input, so the click that follows lands on the real control underneath.

    ╭─ label ─╮
    ┌────────────────┐   2px accent frame + soft outer glow + corner ticks,
    │   the target   │   fades in (120ms), pulses gently, fades out, hides.
    └────────────────┘

Coordinates passed to :meth:`HighlightOverlay.show_target` are *physical*
pixels (what UIA, OCR, and pyautogui use); they're mapped to Qt's logical
coordinates for the screen they fall on.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from PyQt6.QtCore import (
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QTimer,
    pyqtProperty,
)
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QApplication, QWidget

logger = logging.getLogger(__name__)

PAD = 14          # gap between the target and the frame
GLOW = 12         # soft halo outside the frame
TICK = 9          # corner tick length
LABEL_H = 22      # label pill height
LABEL_GAP = 6     # gap between pill and frame
FADE_IN_MS = 120
FADE_OUT_MS = 220
PULSE_FPS = 30
DEFAULT_ACCENT = "#34D3EE"
PILL_BG = QColor(9, 11, 17, 236)   # same ink as the notch island
PILL_FG = QColor(236, 239, 246)


class HighlightOverlay(QWidget):
    """Click-through, focus-less glow frame around a screen rectangle.

    Usage (GUI thread)::

        overlay = HighlightOverlay()
        overlay.show_target(x, y, w, h, label="Save", ms=1400)
    """

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._opacity = 0.0
        self._pulse_phase = 0.0
        self._accent = QColor(DEFAULT_ACCENT)
        self._label = ""
        self._frame = QRect()          # target rect in *window* coordinates
        self.target_rect = QRect()     # target rect in logical screen coordinates
        self._fading_out = False

        self._font = QFont()
        self._font.setPointSizeF(9.0)
        self._font.setWeight(QFont.Weight.Medium)

        self._anim = QPropertyAnimation(self, b"opacity", self)
        self._anim.finished.connect(self._on_anim_finished)

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(int(1000 / PULSE_FPS))
        self._pulse_timer.timeout.connect(self._tick)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._begin_fade_out)

    # ------------------------------------------------------------- property

    def _get_opacity(self) -> float:
        return self._opacity

    def _set_opacity(self, value: float) -> None:
        self._opacity = max(0.0, min(1.0, float(value)))
        self.update()

    opacity = pyqtProperty(float, fget=_get_opacity, fset=_set_opacity)

    # --------------------------------------------------------------- public

    @property
    def label(self) -> str:
        return self._label

    @property
    def accent(self) -> str:
        return self._accent.name()

    def show_target(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        label: str = "",
        ms: int = 1400,
        accent: str = DEFAULT_ACCENT,
        physical: bool = True,
    ) -> None:
        """Frame the rectangle (x, y, w, h) for about ``ms`` milliseconds.

        Repeated calls restart the animation on the new rectangle. ``physical``
        says the rect is in device pixels (the default for UIA/OCR/vision).
        """
        self._hide_timer.stop()
        self._anim.stop()
        self._fading_out = False

        lx, ly, lw, lh = self._to_logical(int(x), int(y), int(w), int(h)) if physical else (x, y, w, h)
        lw, lh = max(int(lw), 2), max(int(lh), 2)
        self.target_rect = QRect(int(lx), int(ly), lw, lh)
        self._label = (label or "").strip()
        self._accent = QColor(accent) if QColor(accent).isValid() else QColor(DEFAULT_ACCENT)

        margin = PAD + GLOW
        top_extra = (LABEL_H + LABEL_GAP) if self._label else 0
        label_w = self._label_width() if self._label else 0
        win_w = max(lw + 2 * margin, label_w + 2 * margin)
        win_h = lh + 2 * margin + top_extra
        win_x = int(lx) - margin
        win_y = int(ly) - margin - top_extra
        self.setGeometry(win_x, win_y, win_w, win_h)
        self._frame = QRect(margin, margin + top_extra, lw, lh)

        if not self.isVisible():
            self._opacity = 0.0
            self.show()  # WA_ShowWithoutActivating: never steals focus
        self._animate(self._opacity, 1.0, FADE_IN_MS)
        if not self._pulse_timer.isActive():
            self._pulse_timer.start()
        self._hide_timer.start(max(int(ms) - FADE_OUT_MS, FADE_IN_MS))
        self.update()

    def hide_now(self) -> None:
        """Hide immediately, cancelling animations and timers."""
        self._hide_timer.stop()
        self._anim.stop()
        self._pulse_timer.stop()
        self._fading_out = False
        self._opacity = 0.0
        self.hide()

    # ------------------------------------------------------------ internals

    def _animate(self, start: float, end: float, duration_ms: int) -> None:
        self._anim.stop()
        self._anim.setDuration(duration_ms)
        self._anim.setStartValue(start)
        self._anim.setEndValue(end)
        self._anim.setEasingCurve(
            QEasingCurve.Type.OutCubic if end > start else QEasingCurve.Type.InCubic
        )
        self._anim.start()

    def _begin_fade_out(self) -> None:
        if not self.isVisible():
            return
        self._fading_out = True
        self._animate(self._opacity, 0.0, FADE_OUT_MS)

    def _on_anim_finished(self) -> None:
        if self._fading_out:
            self._fading_out = False
            self._pulse_timer.stop()
            self._opacity = 0.0
            self.hide()

    def _tick(self) -> None:
        self._pulse_phase = (self._pulse_phase + 1.0 / PULSE_FPS) % 1000.0
        if self.isVisible():
            self.update()
        else:
            self._pulse_timer.stop()

    def _label_width(self) -> int:
        fm = QFontMetrics(self._font)
        return fm.horizontalAdvance(self._label) + 18

    @staticmethod
    def _to_logical(x: int, y: int, w: int, h: int) -> tuple[float, float, float, float]:
        """Map physical (device) pixels to Qt logical pixels on the right screen."""
        app = QApplication.instance()
        if app is None:
            return (x, y, w, h)
        cx, cy = x + w / 2, y + h / 2
        fallback = None
        for screen in QApplication.screens():
            dpr = float(screen.devicePixelRatio() or 1.0)
            g = screen.geometry()
            native = QRectF(g.x() * dpr, g.y() * dpr, g.width() * dpr, g.height() * dpr)
            if fallback is None:
                fallback = (g, dpr, native)
            if native.contains(cx, cy):
                return (
                    g.x() + (x - native.x()) / dpr,
                    g.y() + (y - native.y()) / dpr,
                    w / dpr,
                    h / dpr,
                )
        if fallback is None:
            return (x, y, w, h)
        g, dpr, native = fallback
        return (g.x() + (x - native.x()) / dpr, g.y() + (y - native.y()) / dpr, w / dpr, h / dpr)

    # ------------------------------------------------------------- painting

    def paintEvent(self, _event: Any) -> None:
        if self._opacity <= 0.0 or self._frame.isNull():
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setOpacity(self._opacity)

        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase * 2 * math.pi * 0.9)  # ~0.9 Hz breathing
        frame = QRectF(self._frame).adjusted(-PAD, -PAD, PAD, PAD)
        radius = 10.0
        accent = QColor(self._accent)

        # Soft outer glow: stacked translucent rounded rects, fading outward.
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(GLOW, 0, -2):
            t = 1.0 - i / GLOW
            halo = QColor(accent)
            halo.setAlphaF(0.045 + 0.16 * t * t * (0.75 + 0.25 * pulse))
            p.setBrush(halo)
            p.drawRoundedRect(frame.adjusted(-i, -i, i, i), radius + i, radius + i)

        # Faint fill so the target reads as "selected" without hiding it.
        tint = QColor(accent)
        tint.setAlphaF(0.06)
        p.setBrush(tint)
        p.drawRoundedRect(frame, radius, radius)

        # Crisp 2px frame.
        edge = QColor(accent)
        edge.setAlphaF(0.85 + 0.15 * pulse)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(edge, 2.0))
        p.drawRoundedRect(frame, radius, radius)

        # Corner ticks (just outside the frame) for a "targeting" feel.
        tick_pen = QPen(QColor(accent), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(tick_pen)
        o = 5.0  # offset outward from the frame
        left, right = frame.left() - o, frame.right() + o
        top, bottom = frame.top() - o, frame.bottom() + o
        for (px, py, dx, dy) in (
            (left, top, 1, 1), (right, top, -1, 1), (left, bottom, 1, -1), (right, bottom, -1, -1),
        ):
            corner = QPointF(px, py)
            p.drawLine(corner, QPointF(px + dx * TICK, py))
            p.drawLine(corner, QPointF(px, py + dy * TICK))

        # Label pill above the frame.
        if self._label:
            p.setFont(self._font)
            fm = QFontMetrics(self._font)
            pill_w = fm.horizontalAdvance(self._label) + 18
            pill_x = max(2.0, frame.left())
            pill_y = frame.top() - LABEL_GAP - LABEL_H
            pill = QRectF(pill_x, pill_y, pill_w, LABEL_H)
            path = QPainterPath()
            path.addRoundedRect(pill, LABEL_H / 2, LABEL_H / 2)
            p.setPen(Qt.PenStyle.NoPen)
            p.fillPath(path, PILL_BG)
            border = QColor(accent)
            border.setAlphaF(0.55)
            p.setPen(QPen(border, 1.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            p.setPen(PILL_FG)
            p.drawText(pill, int(Qt.AlignmentFlag.AlignCenter), self._label)
        p.end()
