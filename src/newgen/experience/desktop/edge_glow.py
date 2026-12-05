"""Screen-edge glow — an ambient halo along the monitor edges while NewGen works.

One full-screen, frameless, always-on-top, click-through window paints a soft
gradient (~26px) along all four edges. The colour follows the UI state:

    thinking / planning / understanding / replanning / recovery   blue   #7C9CFF
    executing / verifying                                         cyan   #34D3EE
    listening                                                     pink   #F472B6
    completed                                                     green flash, fades over 900ms
    error                                                         red flash
    idle / activated / paused / anything else                     hidden

While active the glow "breathes" between 0.35 and 0.65 opacity. The animation
timer only runs while the window is visible, so an idle assistant costs nothing.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

from PyQt6.QtCore import QObject, QRect, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QLinearGradient, QPainter, QScreen
from PyQt6.QtWidgets import QApplication, QWidget

logger = logging.getLogger(__name__)

BLUE, CYAN, PINK, GREEN, RED = "#7C9CFF", "#34D3EE", "#F472B6", "#34D399", "#F87171"

STATE_COLORS: dict[str, str] = {
    "thinking": BLUE,
    "planning": BLUE,
    "understanding": BLUE,
    "replanning": BLUE,
    "recovery": BLUE,
    "executing": CYAN,
    "verifying": CYAN,
    "listening": PINK,
    "completed": GREEN,
    "error": RED,
}
FLASH_STATES: dict[str, int] = {"completed": 900, "error": 1100}  # state -> fade ms

THICKNESS = 26
FPS = 30
BREATHE_MIN, BREATHE_MAX = 0.35, 0.65
BREATHE_PERIOD_S = 2.6
FADE_OUT_MS = 320
FLASH_PEAK = 0.85


class _GlowWindow(QWidget):
    """The actual translucent window. Paints edge gradients only."""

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
        self.color = QColor(BLUE)
        self.opacity = 0.0

    def edge_region(self) -> list[QRect]:
        w, h, t = self.width(), self.height(), THICKNESS
        return [QRect(0, 0, w, t), QRect(0, h - t, w, t), QRect(0, 0, t, h), QRect(w - t, 0, t, h)]

    def repaint_edges(self) -> None:
        for r in self.edge_region():
            self.update(r)

    def paintEvent(self, _event: Any) -> None:
        if self.opacity <= 0.0:
            return
        p = QPainter(self)
        p.setOpacity(self.opacity)
        p.setPen(Qt.PenStyle.NoPen)
        w, h, t = float(self.width()), float(self.height()), float(THICKNESS)
        inner = QColor(self.color)
        inner.setAlphaF(0.0)
        outer = QColor(self.color)
        outer.setAlphaF(0.95)
        mid = QColor(self.color)
        mid.setAlphaF(0.38)

        def gradient(x1: float, y1: float, x2: float, y2: float) -> QLinearGradient:
            g = QLinearGradient(x1, y1, x2, y2)
            g.setColorAt(0.0, outer)
            g.setColorAt(0.42, mid)
            g.setColorAt(1.0, inner)
            return g

        p.fillRect(QRectF(0, 0, w, t), gradient(0, 0, 0, t))          # top
        p.fillRect(QRectF(0, h - t, w, t), gradient(0, h, 0, h - t))  # bottom
        p.fillRect(QRectF(0, 0, t, h), gradient(0, 0, t, 0))          # left
        p.fillRect(QRectF(w - t, 0, t, h), gradient(w, 0, w - t, 0))  # right
        p.end()


class EdgeGlow(QObject):
    """Ambient edge glow driven by UI state. Lives on the GUI thread.

    Usage::

        glow = EdgeGlow()                 # primary screen
        glow.set_state("executing")       # cyan breathing
        glow.set_state("completed")       # green flash, then hidden
        glow.set_enabled(False)           # settings toggle: hides and ignores states
    """

    def __init__(self, screen: QScreen | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._window = _GlowWindow()
        self._enabled = True
        self._state = "idle"
        self._mode = "hidden"          # hidden | breathe | flash | fade_out
        self._phase = 0.0
        self._flash_started = 0.0
        self._flash_ms = 900
        self._fade_from = 0.0
        self._fade_started = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(int(1000 / FPS))
        self._timer.timeout.connect(self._tick)
        self._screen: QScreen | None = None
        self.set_screen(screen)

    # ---------------------------------------------------------------- state

    @property
    def state(self) -> str:
        return self._state

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def color(self) -> str:
        return self._window.color.name().upper()

    @property
    def opacity(self) -> float:
        return self._window.opacity

    @property
    def is_visible(self) -> bool:
        return self._window.isVisible()

    @property
    def is_animating(self) -> bool:
        return self._timer.isActive()

    # --------------------------------------------------------------- public

    def set_screen(self, screen: QScreen | None) -> None:
        """Follow ``screen`` (defaults to the primary screen)."""
        if screen is None:
            app = QApplication.instance()
            screen = app.primaryScreen() if app is not None else None  # type: ignore[union-attr]
        self._screen = screen
        if screen is None:
            return
        try:
            self._window.setScreen(screen)
        except Exception:  # noqa: BLE001 — not fatal on exotic platforms
            pass
        # One pixel short of the full monitor: a topmost window that covers the
        # whole screen trips Windows' "fullscreen app" detection (notifications
        # muted, taskbar behaviour changes). The missing pixel is invisible.
        g = screen.geometry()
        self._window.setGeometry(QRect(g.x(), g.y(), max(g.width() - 1, 1), max(g.height() - 1, 1)))

    def set_enabled(self, enabled: bool) -> None:
        """Settings toggle. Disabling hides immediately; enabling re-applies the last state."""
        enabled = bool(enabled)
        if enabled == self._enabled:
            return
        self._enabled = enabled
        if not enabled:
            self.hide_now()
        else:
            self.set_state(self._state)

    def set_state(self, state: str) -> None:
        """Map a UI state name to a glow colour / animation."""
        state = (state or "idle").strip().lower()
        self._state = state
        if not self._enabled:
            return
        color = STATE_COLORS.get(state)
        if color is None:
            self._fade_out()
            return

        self._window.color = QColor(color)
        if state in FLASH_STATES:
            self._mode = "flash"
            self._flash_ms = FLASH_STATES[state]
            self._flash_started = time.monotonic()
            self._window.opacity = FLASH_PEAK
        else:
            if self._mode != "breathe":
                self._phase = 0.0
                if not self._window.isVisible():
                    self._window.opacity = BREATHE_MIN
            self._mode = "breathe"
        self._show()

    def hide_now(self) -> None:
        self._timer.stop()
        self._mode = "hidden"
        self._window.opacity = 0.0
        self._window.hide()

    # ------------------------------------------------------------ internals

    def _show(self) -> None:
        if not self._window.isVisible():
            self._window.show()  # WA_ShowWithoutActivating: no focus change
        if not self._timer.isActive():
            self._timer.start()
        self._window.repaint_edges()

    def _fade_out(self) -> None:
        if not self._window.isVisible() or self._mode in ("hidden", "fade_out"):
            if self._mode == "hidden":
                self._timer.stop()
            return
        self._mode = "fade_out"
        self._fade_from = self._window.opacity
        self._fade_started = time.monotonic()
        if not self._timer.isActive():
            self._timer.start()

    def _tick(self) -> None:
        now = time.monotonic()
        if self._mode == "breathe":
            self._phase += 1.0 / FPS
            t = 0.5 - 0.5 * math.cos(2 * math.pi * self._phase / BREATHE_PERIOD_S)
            self._window.opacity = BREATHE_MIN + (BREATHE_MAX - BREATHE_MIN) * t
        elif self._mode == "flash":
            frac = (now - self._flash_started) * 1000.0 / max(self._flash_ms, 1)
            if frac >= 1.0:
                self.hide_now()
                return
            self._window.opacity = FLASH_PEAK * (1.0 - frac) ** 1.6
        elif self._mode == "fade_out":
            frac = (now - self._fade_started) * 1000.0 / FADE_OUT_MS
            if frac >= 1.0:
                self.hide_now()
                return
            self._window.opacity = self._fade_from * (1.0 - frac)
        else:  # hidden: nothing to animate
            self._timer.stop()
            return
        self._window.repaint_edges()
