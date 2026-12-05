"""Headless tests for the target highlight and screen-edge glow overlays."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtCore import QRect, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from newgen.experience.desktop.edge_glow import (
    BREATHE_MAX,
    BREATHE_MIN,
    FLASH_STATES,
    EdgeGlow,
)
from newgen.experience.desktop.highlight import GLOW, LABEL_GAP, LABEL_H, PAD, HighlightOverlay


# Created at import time (pytest imports every test module during collection,
# before any test runs) and kept alive by this module-level reference. If a
# Qt test module's fixture lets the QApplication be garbage-collected at module
# teardown, Qt's thread-local animation timer keeps a driver registered with the
# dead event dispatcher and every later QPropertyAnimation stalls at time 0.
# Holding the one instance here means it is never destroyed mid-session.
_APP = QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or _APP


# ---------------------------------------------------------- HighlightOverlay


class TestHighlightOverlay:
    def test_window_is_click_through_and_focusless(self, app):
        overlay = HighlightOverlay()
        flags = overlay.windowFlags()
        assert flags & Qt.WindowType.WindowTransparentForInput
        assert flags & Qt.WindowType.FramelessWindowHint
        assert flags & Qt.WindowType.WindowStaysOnTopHint
        assert flags & Qt.WindowType.Tool
        assert overlay.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        assert overlay.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        assert overlay.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert not overlay.isVisible()
        overlay.hide_now()

    def test_show_target_frames_rect_and_becomes_visible(self, app):
        overlay = HighlightOverlay()
        overlay.show_target(300, 200, 120, 40, label="Save", ms=600)

        assert overlay.isVisible()
        assert overlay.target_rect == QRect(300, 200, 120, 40)
        assert overlay.label == "Save"
        geo = overlay.geometry()
        margin = PAD + GLOW
        assert geo.x() == 300 - margin
        assert geo.y() == 200 - margin - LABEL_H - LABEL_GAP
        assert geo.width() >= 120 + 2 * margin
        assert geo.height() == 40 + 2 * margin + LABEL_H + LABEL_GAP
        assert geo.contains(QRect(300, 200, 120, 40))
        assert not overlay.isActiveWindow()

        QTest.qWait(200)
        assert overlay.opacity == pytest.approx(1.0, abs=0.05)  # faded in
        overlay.hide_now()

    def test_hides_after_ms(self, app):
        overlay = HighlightOverlay()
        overlay.show_target(10, 10, 50, 20, ms=400)
        assert overlay.isVisible()
        QTest.qWait(900)
        assert not overlay.isVisible()
        assert overlay.opacity == 0.0

    def test_repeat_call_restarts_on_new_rect(self, app):
        overlay = HighlightOverlay()
        overlay.show_target(10, 10, 50, 20, label="A", ms=300)
        QTest.qWait(150)
        overlay.show_target(500, 500, 30, 30, label="B", ms=800)
        assert overlay.target_rect == QRect(500, 500, 30, 30) and overlay.label == "B"
        QTest.qWait(450)  # past the first call's deadline
        assert overlay.isVisible()
        overlay.hide_now()
        assert not overlay.isVisible()

    def test_no_label_means_no_label_strip(self, app):
        overlay = HighlightOverlay()
        overlay.show_target(100, 100, 20, 20, ms=300)
        assert overlay.geometry().y() == 100 - (PAD + GLOW)
        overlay.hide_now()

    def test_accent_and_paint(self, app):
        overlay = HighlightOverlay()
        overlay.show_target(100, 100, 60, 24, label="Go", accent="#F472B6", ms=500)
        assert overlay.accent.upper() == "#F472B6"
        QTest.qWait(150)
        image = overlay.grab().toImage()
        # Something accent-coloured was drawn (frame/glow), i.e. the paint path ran.
        px = image.pixelColor(PAD + GLOW - 1, overlay.height() // 2)
        assert px.alpha() > 0
        overlay.hide_now()


# ------------------------------------------------------------------ EdgeGlow


class TestEdgeGlow:
    def test_window_setup_follows_primary_screen(self, app):
        glow = EdgeGlow()
        win = glow._window
        assert win.windowFlags() & Qt.WindowType.WindowTransparentForInput
        assert win.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
        assert win.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        g = app.primaryScreen().geometry()
        assert win.geometry() == QRect(g.x(), g.y(), g.width() - 1, g.height() - 1)
        assert not glow.is_visible and not glow.is_animating
        glow.hide_now()

    @pytest.mark.parametrize(
        "state, color",
        [
            ("thinking", "#7C9CFF"),
            ("planning", "#7C9CFF"),
            ("understanding", "#7C9CFF"),
            ("replanning", "#7C9CFF"),
            ("recovery", "#7C9CFF"),
            ("executing", "#34D3EE"),
            ("verifying", "#34D3EE"),
            ("listening", "#F472B6"),
        ],
    )
    def test_active_states_show_colour_and_breathe(self, app, state, color):
        glow = EdgeGlow()
        glow.set_state(state)
        assert glow.is_visible and glow.is_animating
        assert glow.color == color and glow.state == state
        QTest.qWait(120)
        assert BREATHE_MIN - 0.01 <= glow.opacity <= BREATHE_MAX + 0.01
        glow.hide_now()
        assert not glow.is_visible and not glow.is_animating

    @pytest.mark.parametrize("state", ["idle", "activated", "paused", "weird_state", ""])
    def test_inactive_states_hidden(self, app, state):
        glow = EdgeGlow()
        glow.set_state(state)
        assert not glow.is_visible and not glow.is_animating

    def test_going_idle_fades_out_and_stops_timer(self, app):
        glow = EdgeGlow()
        glow.set_state("executing")
        QTest.qWait(80)
        glow.set_state("idle")
        assert glow.is_visible  # fading
        QTest.qWait(600)
        assert not glow.is_visible and not glow.is_animating and glow.opacity == 0.0

    def test_completed_flashes_green_then_hides(self, app):
        glow = EdgeGlow()
        glow.set_state("completed")
        assert glow.is_visible and glow.color == "#34D399" and glow.opacity > BREATHE_MAX
        QTest.qWait(FLASH_STATES["completed"] + 400)
        assert not glow.is_visible and not glow.is_animating

    def test_error_flashes_red(self, app):
        glow = EdgeGlow()
        glow.set_state("error")
        assert glow.is_visible and glow.color == "#F87171"
        QTest.qWait(200)
        assert 0.0 < glow.opacity < 0.85  # decaying
        glow.hide_now()

    def test_disabled_hides_and_ignores_states(self, app):
        glow = EdgeGlow()
        glow.set_state("thinking")
        assert glow.is_visible
        glow.set_enabled(False)
        assert not glow.enabled and not glow.is_visible and not glow.is_animating
        glow.set_state("executing")
        assert not glow.is_visible
        glow.set_enabled(True)  # re-applies the last requested state
        assert glow.is_visible and glow.color == "#34D3EE"
        glow.hide_now()

    def test_set_screen(self, app):
        glow = EdgeGlow()
        screen = app.primaryScreen()
        glow.set_screen(screen)
        assert glow._window.geometry().topLeft() == screen.geometry().topLeft()
        glow.set_screen(None)  # falls back to primary
        assert glow._window.geometry().topLeft() == screen.geometry().topLeft()
        glow.hide_now()

    def test_switching_active_states_keeps_breathing(self, app):
        glow = EdgeGlow()
        glow.set_state("thinking")
        QTest.qWait(60)
        glow.set_state("executing")
        assert glow.is_visible and glow.color == "#34D3EE" and glow.is_animating
        glow.hide_now()
