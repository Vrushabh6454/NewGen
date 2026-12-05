"""NewGen notch — a native PyQt6 "dynamic island" at the top-centre of the screen.

    ●  NewGen                      ← pill (idle / quiet progress, unread dots, hover-peek)
    ╭──────────────────────────╮
    │ ◌  Check python version   │   ← strip: input (+ suggestions), current step, approval card,
    │ ● running python  ▰▰▱ 2/3 │           results summary
    ╰──────────────────────────╯
    ╭──────────────────────────╮
    │ ▾ RESULTS (2)  …cards…    │   ← panel: result cards above the streamed reply,
    │  …streamed reply…         │           or the history / settings view
    ╰──────────────────────────╯

Design rules:
- The window is only as large as the island (plus a soft shadow), so the rest of
  the desktop stays clickable. Transparent shadow pixels are click-through.
- Progress updates never take keyboard focus; only the hotkey, a click on the
  notch, or a question you asked for focuses the input. You can keep typing in
  other apps while a task runs.
- Shape changes are animated (morph), content fades in after the morph, and
  widgets are reused instead of rebuilt, so nothing flickers.
- Everything it needs from the bridge is listed in `attach_bridge` (see
  docs/plans/plan_2.md, "Bridge ↔ notch contract"). Optional signals/slots are
  looked up with getattr, so an older bridge still works.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sys
from enum import Enum
from typing import Any

from PyQt6.QtCore import (
    QEasingCurve,
    QEvent,
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
    pyqtSlot,
)
from PyQt6.QtGui import QColor, QCursor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .widgets.approval_card import ApprovalCard
from .widgets.history_view import HistoryView
from .widgets.memories_view import MemoriesView
from .widgets.tasks_view import TasksView
from .widgets.result_cards import ResultCardList, copy_to_clipboard
from .widgets.settings_view import SettingsView
from .widgets.suggestions import SuggestionPopup
from .widgets.theme import (
    ACCENTS,
    DARK,
    FONT_MONO,
    FONT_UI,
    PRIMARY,
    Theme,
    button_css,
    is_hex_colour,
    label_css,
    line_edit_css,
    rgba,
    scrollbar_css,
    theme_for,
    tool_css,
)
from .widgets.waveform import Waveform

logger = logging.getLogger(__name__)

__all__ = ["ACCENTS", "Mode", "NotchWindow", "Orb", "StepCard", "SHADOW", "bring_to_front"]

# ----------------------------------------------------------------------------- look

# UI state -> (accent, short label, busy?)
STATE_STYLE: dict[str, tuple[str, str, bool]] = {
    "idle": ("idle", "NewGen", False),
    "activated": ("idle", "NewGen", False),
    "listening": ("listening", "Listening", True),
    "understanding": ("thinking", "Thinking", True),
    "perceiving": ("thinking", "Looking", True),
    "planning": ("thinking", "Planning", True),
    "replanning": ("thinking", "Replanning", True),
    "recovery": ("thinking", "Recovering", True),
    "executing": ("executing", "Working", True),
    "verifying": ("executing", "Checking", True),
    "awaiting_input": ("attention", "Your turn", False),
    "confirmation": ("attention", "Needs approval", False),
    "paused": ("paused", "Paused", False),
    "interrupted": ("paused", "Stopped", False),
    "completed": ("success", "Done", False),
    "error": ("error", "Problem", False),
}

# States that need the user, so they always open the notch
NEEDS_USER = {"confirmation", "awaiting_input"}

# Dark defaults, kept for anything that imported them; the live values come from `NotchWindow.theme`
BG = QColor(*DARK.bg)
FG = DARK.fg
FG_DIM = DARK.fg_dim

SHADOW = 18          # transparent margin around the island for the soft shadow
TOP_GAP = 6          # distance from the screen edge ("below the camera")
PAD_X, PAD_Y = 16, 12
SPACING = 8
PILL_SIZE = QSize(200, 38)
PEEK_EXTRA_W = 24    # hover-peek widens the pill by this much
STRIP_W = 620
PANEL_SIZE = QSize(660, 480)
ROW_H = {"header": 28, "ctx": 18, "chips": 34, "summary": 18, "input": 42, "actions": 32}
ROWS = ("ctx", "chips", "approval", "summary", "cards", "response", "history", "settings", "memories", "tasks",
        "input", "actions")
CARDS_MAX_H = 236    # card list height when it shares the panel with the reply

HOVER_PEEK_MS = 350
DRAG_START_PX = 6    # mouse travel before a press becomes a drag (moves the notch)
TOAST_PULSE_MS = 6000

_SPEAK = re.compile(r"</?speak>")
_QUESTION = re.compile(r"^\[QUESTION\]\s*")


def _clean(text: str) -> str:
    return _SPEAK.sub("", text or "").strip()


def bring_to_front(widget: QWidget) -> None:
    """Give the notch keyboard focus (Windows blocks plain activateWindow from background)."""
    widget.raise_()
    widget.activateWindow()
    if sys.platform != "win32" or QApplication.platformName() in ("offscreen", "minimal"):
        return
    # Windows only lets the foreground process steal focus. A synthetic Alt tap counts as
    # recent input from us, which lifts that restriction. (AttachThreadInput also works but
    # ties our message loop to another app's thread and can deadlock the UI.)
    try:
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = int(widget.winId())
        if user32.GetForegroundWindow() == hwnd:
            return
        VK_MENU, KEYEVENTF_KEYUP = 0x12, 0x0002
        user32.keybd_event(VK_MENU, 0, 0, 0)
        user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
        user32.SetForegroundWindow(hwnd)
    except Exception as e:  # focus is a nicety; never crash the UI for it
        logger.debug("bring_to_front failed: %s", e)


class Mode(str, Enum):
    PILL = "pill"
    STRIP = "strip"
    PANEL = "panel"


# ----------------------------------------------------------------------------- pieces


class Orb(QWidget):
    """Small animated status indicator, driven by the window's shared animation phase."""

    def __init__(self, notch: "NotchWindow") -> None:
        super().__init__(notch)
        self._notch = notch
        self.setFixedSize(20, 20)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        accent = QColor(self._notch.accent)
        phase = self._notch.phase
        c = QRectF(2, 2, 16, 16)
        state = self._notch.state

        if state == "listening":
            for i in range(3):  # expanding rings
                t = (phase * 0.9 + i / 3) % 1.0
                ring = QColor(accent)
                ring.setAlphaF(max(0.0, 0.55 * (1 - t)))
                p.setPen(QPen(ring, 1.6))
                r = 3 + t * 6.5
                p.drawEllipse(QRectF(10 - r, 10 - r, 2 * r, 2 * r))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(accent)
            p.drawEllipse(QRectF(7, 7, 6, 6))
        elif self._notch.busy:
            glow = QColor(accent)
            glow.setAlphaF(0.18)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(glow)
            p.drawEllipse(c)
            pen = QPen(accent, 2.2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            start = int(-phase * 360 * 16 * 1.4)
            p.drawArc(c.adjusted(1.5, 1.5, -1.5, -1.5), start, 250 * 16)
        else:
            breathe = 0.75 + 0.25 * math.sin(phase * 2 * math.pi * 0.5)
            halo = QColor(accent)
            halo.setAlphaF(0.22 * breathe)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(halo)
            p.drawEllipse(c)
            p.setBrush(accent)
            p.drawEllipse(QRectF(6, 6, 8, 8))
        p.end()


class StepCard(QWidget):
    """The current step only, with a segmented progress bar.

    When the step changes, the old step slides out to the left and the new one
    slides in from the right, so the task visibly moves forward.
    """

    SLIDE_PX = 36
    SLIDE_MS = 420

    def __init__(self, notch: "NotchWindow") -> None:
        super().__init__(notch)
        self._notch = notch
        self.status, self.label, self.detail = "pending", "", ""
        self.index, self.total = 0, 0
        self._prev: tuple[str, str, str] | None = None  # (status, label, detail) sliding out
        self.t = 1.0  # transition progress 0 → 1

        self._font = QFont()
        self._font.setFamilies([f.strip() for f in FONT_UI.split(",")])
        self._font.setPointSizeF(9.5)
        self._font.setWeight(QFont.Weight.Medium)
        self._small = QFont(self._font)
        self._small.setPointSizeF(8.5)
        self._small.setWeight(QFont.Weight.Normal)
        self._mono = QFont()
        self._mono.setFamilies([f.strip() for f in FONT_MONO.split(",")])
        self._mono.setPointSizeF(8.0)

        self.setFixedHeight(ROW_H["chips"])
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(self.SLIDE_MS)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)
        self._anim.finished.connect(self._on_anim_done)

    @property
    def animating(self) -> bool:
        return self._anim.state() == QVariantAnimation.State.Running

    def set_reduced_motion(self, reduced: bool) -> None:
        self._anim.setDuration(0 if reduced else self.SLIDE_MS)

    def set_step(self, status: str, label: str, detail: str, index: int, total: int) -> None:
        moved_on = bool(self.label) and label != self.label
        if (status, label, detail, index, total) == (self.status, self.label, self.detail, self.index, self.total):
            return
        if moved_on:
            # The finished step leaves with a check mark
            prev_status = "done" if index > self.index or self.status == "active" else self.status
            self._prev = (prev_status, self.label, self.detail)
            self._anim.stop()
            self._anim.start()
        self.status, self.label, self.detail = status, label, detail
        self.index, self.total = index, total
        self.setToolTip(f"{label}\n{detail}" if detail else label)
        self.update()

    def reset(self) -> None:
        self._anim.stop()
        self._prev, self.t = None, 1.0
        self.status, self.label, self.detail, self.index, self.total = "pending", "", "", 0, 0

    def _on_anim(self, value: Any) -> None:
        self.t = float(value)
        self.update()

    def _on_anim_done(self) -> None:
        self._prev, self.t = None, 1.0
        self.update()

    # ---- painting

    def _segments_width(self) -> int:
        n = min(self.total, 8)
        return 0 if n <= 1 else n * 14 + (n - 1) * 4 + 44

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        accent = QColor(self._notch.accent)
        pulse = 0.5 + 0.5 * math.sin(self._notch.phase * 2 * math.pi)
        fg = QColor(self._notch.theme.fg)

        # Card
        border = QColor(accent)
        border.setAlphaF(0.30 + 0.25 * pulse if self.status == "active" else 0.18)
        p.setPen(QPen(border, 1))
        p.setBrush(QColor(255, 255, 255, 20) if self._notch.theme.name == "dark" else QColor(17, 24, 39, 12))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)

        # Progress segments + "2/5" on the right
        seg_w = self._segments_width()
        text_area = QRectF(r.left() + 12, r.top(), r.width() - 24 - seg_w, r.height())
        if seg_w:
            self._paint_segments(p, r, accent, pulse, fg)

        # Step text: previous slides out left, current slides in from the right
        p.save()
        p.setClipRect(text_area.adjusted(-2, 0, 0, 0))
        if self._prev is not None and self.t < 0.5:
            # First half: the finished step slides out to the left
            k = self.t / 0.5
            self._paint_step(p, text_area, *self._prev, offset=-self.SLIDE_PX * k, alpha=1.0 - k,
                             accent=accent, pulse=pulse, fg=fg)
        elif self._prev is not None and self.t < 1.0:
            # Second half: the new step slides in from the right
            k = (self.t - 0.5) / 0.5
            self._paint_step(p, text_area, self.status, self.label, self.detail,
                             offset=self.SLIDE_PX * (1.0 - k), alpha=k, accent=accent, pulse=pulse, fg=fg)
        else:
            self._paint_step(p, text_area, self.status, self.label, self.detail, offset=0, alpha=1.0,
                             accent=accent, pulse=pulse, fg=fg)
        p.restore()
        p.end()

    def _paint_step(self, p: QPainter, area: QRectF, status: str, label: str, detail: str,
                    offset: float, alpha: float, accent: QColor, pulse: float, fg: QColor) -> None:
        cy = area.center().y()
        x = area.left() + offset
        p.setOpacity(max(0.0, min(1.0, alpha)))

        # Status mark: pulsing dot (active), check (done), dot (other)
        if status == "done":
            pen = QPen(QColor(ACCENTS["success"]), 1.8)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            path = QPainterPath()
            path.moveTo(x + 1, cy)
            path.lineTo(x + 4, cy + 3)
            path.lineTo(x + 9, cy - 3)
            p.drawPath(path)
        else:
            idle_dot = QColor(fg)
            idle_dot.setAlphaF(0.35)
            color = QColor(ACCENTS["error"]) if status == "error" else (
                QColor(accent) if status == "active" else idle_dot)
            if status == "active":
                halo = QColor(accent)
                halo.setAlphaF(0.25 * pulse)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(halo)
                p.drawEllipse(QRectF(x - 1.5, cy - 6.5, 13, 13))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            p.drawEllipse(QRectF(x + 1.5, cy - 3.5, 7, 7))

        # Label + dim detail
        text_x = x + 18
        room = area.right() - text_x
        p.setFont(self._font)
        fm = QFontMetrics(self._font)
        shown = fm.elidedText(label, Qt.TextElideMode.ElideRight, int(max(40, room * 0.72)))
        p.setPen(fg)
        p.drawText(QRectF(text_x, area.top(), room, area.height()),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, shown)
        if detail:
            used = fm.horizontalAdvance(shown) + 10
            p.setFont(self._small)
            dim = QColor(fg)
            dim.setAlphaF(0.5)
            p.setPen(dim)
            small = QFontMetrics(self._small).elidedText(detail, Qt.TextElideMode.ElideRight, int(max(0, room - used)))
            p.drawText(QRectF(text_x + used, area.top(), room - used, area.height()),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, small)
        p.setOpacity(1.0)

    def _paint_segments(self, p: QPainter, r: QRectF, accent: QColor, pulse: float, fg: QColor) -> None:
        n = min(self.total, 8)
        current = min(self.index, n)
        right = r.right() - 12
        p.setFont(self._mono)
        dim = QColor(fg)
        dim.setAlphaF(0.55)
        p.setPen(dim)
        p.drawText(QRectF(right - 34, r.top(), 34, r.height()),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{self.index}/{self.total}")
        x = right - 40 - (n * 14 + (n - 1) * 4)
        cy = r.center().y()
        p.setPen(Qt.PenStyle.NoPen)
        rest = QColor(fg)
        rest.setAlphaF(0.15)
        for i in range(1, n + 1):
            seg = QRectF(x, cy - 2, 14, 4)
            if i < current or (i == current and self.status == "done"):
                p.setBrush(QColor(ACCENTS["success"]))
            elif i == current:
                c = QColor(accent)
                c.setAlphaF(0.55 + 0.45 * pulse)
                p.setBrush(c)
            else:
                p.setBrush(rest)
            p.drawRoundedRect(seg, 2, 2)
            x += 18


class ClickLabel(QLabel):
    """Label that reports clicks (results summary in the strip)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self._on_click = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_on_click(self, fn) -> None:
        self._on_click = fn

    def mousePressEvent(self, event: Any) -> None:
        if self._on_click is not None:
            self._on_click()
            event.accept()
            return
        super().mousePressEvent(event)


# ----------------------------------------------------------------------------- window


class NotchWindow(QWidget):
    """The whole desktop UI. Connect it to the bridge with `attach_bridge`."""

    # Settings keys the notch applies itself (the rest are shown in the settings view only)
    APPLIED_SETTINGS = ("theme", "accent", "position", "monitor", "reducedMotion", "ttsEnabled", "voiceEnabled")

    def __init__(self) -> None:
        super().__init__()
        self._app: Any = None          # DesktopApp (the bridge reaches the audio manager through this)
        self._bridge: Any = None

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)  # never steal focus on updates
        self.setWindowTitle("NewGen")
        self.setAccessibleName("NewGen notch")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Look
        self.theme: Theme = DARK
        self._accent_override: str | None = None
        self._reduced_motion = False
        self._position = "top"
        self._monitor = -1               # -1 = follow the cursor
        self._screen_override: Any = None
        self._settings: dict[str, Any] = {}

        # Live state
        self.mode = Mode.PILL
        self.state = "idle"
        self.accent = ACCENTS["idle"]
        self.busy = False
        self.phase = 0.0
        self._snapshot: dict[str, Any] = {"state": "idle"}
        self._response = ""
        self._response_open = False
        self._user_collapsed = False   # user minimised the notch while a task runs
        self._engaged = False          # user is interacting with the notch right now
        self._voice_mode = False       # the conversation is by voice (the bridge says so in snapshots)
        self._buttons_locked = False
        self._view = "main"            # main | history | settings
        self._speaking = False
        self._muted = False
        self._queued = 0
        self._unread = 0
        self._toast_ok = True
        self._toast_title = ""
        self._toast_pulse = False
        self._peek = False
        self._press_pos: QPoint | None = None
        self._press_global: QPoint | None = None
        self._drag_origin = QPoint(0, 0)
        self._dragging = False
        self._offset = QPoint(0, 0)      # where the user dragged the notch, from its default spot
        self._suggest_prefix = ""

        self._build()

        # Shared animation clock (only runs while something is animating)
        self._clock = QTimer(self)
        self._clock.setInterval(33)
        self._clock.timeout.connect(self._tick)

        self._render_timer = QTimer(self)  # coalesce streamed chunks into one render per frame
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(50)
        self._render_timer.timeout.connect(self._render_response)

        self._autocollapse = QTimer(self)
        self._autocollapse.setSingleShot(True)
        self._autocollapse.timeout.connect(self._maybe_autocollapse)

        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(HOVER_PEEK_MS)
        self._hover_timer.timeout.connect(self._start_peek)

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.setInterval(TOAST_PULSE_MS)
        self._toast_timer.timeout.connect(self._stop_toast_pulse)

        self._suggest_timer = QTimer(self)
        self._suggest_timer.setSingleShot(True)
        self._suggest_timer.setInterval(120)
        self._suggest_timer.timeout.connect(self._fetch_suggestions)

        self._morph = QPropertyAnimation(self, b"geometry", self)
        self._morph.finished.connect(self._on_morph_finished)
        self._fade: QPropertyAnimation | None = None
        self._bounce_anim: QVariantAnimation | None = None

        self._apply_rows(Mode.PILL)
        self.setGeometry(self._geometry_for(self._island_size(Mode.PILL)))

    # ------------------------------------------------------------------ build

    def _build(self) -> None:
        self.content = QWidget(self)
        # A non-zero minimum replaces the content's layout minimum in the outer layout, so the
        # morph animation can pass through smaller sizes (otherwise Windows rejects every frame
        # with "QWindowsWindow::setGeometry: Unable to set geometry"). _island_size() still
        # makes sure the final size fits the content.
        self.content.setMinimumSize(1, 1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(SHADOW, SHADOW, SHADOW, SHADOW)
        # The notch sets its own size (animated). Don't let the layout clamp the window
        # to a stale minimum size while rows are being shown/hidden.
        outer.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        outer.addWidget(self.content)

        lay = QVBoxLayout(self.content)
        lay.setContentsMargins(PAD_X, PAD_Y, PAD_X, PAD_Y)
        lay.setSpacing(SPACING)
        self._layout = lay

        # Header: orb/waveform · headline · queue chip · state · mute · history · settings · minimise
        self.header = QWidget(self.content)
        self.header.setFixedHeight(ROW_H["header"])
        h = QHBoxLayout(self.header)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)
        self.orb_slot = QWidget(self.header)
        slot = QHBoxLayout(self.orb_slot)
        slot.setContentsMargins(0, 0, 0, 0)
        slot.setSpacing(0)
        self.orb = Orb(self)
        self.orb.setParent(self.orb_slot)
        self.waveform = Waveform(self.orb_slot)
        self.waveform.clicked.connect(self._on_waveform_clicked)
        self.waveform.hide()
        slot.addWidget(self.orb)
        slot.addWidget(self.waveform)
        self.headline = QLabel("NewGen", self.header)
        self.headline.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.headline.setAccessibleName("Headline")
        self.queue_chip = QLabel("", self.header)
        self.queue_chip.setFixedHeight(18)
        self.queue_chip.setAccessibleName("Queued commands")
        self.queue_chip.hide()
        # "2 running" / "1 needs you": tasks in the background; click to see them
        self.jobs_chip = QToolButton(self.header)
        self.jobs_chip.setFixedHeight(18)
        self.jobs_chip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.jobs_chip.setAccessibleName("Background tasks")
        self.jobs_chip.clicked.connect(self.open_tasks)
        self.jobs_chip.hide()
        self._jobs: dict[str, Any] = {"jobs": [], "running": 0, "needs_you": 0}
        self.state_label = QLabel("", self.header)
        self.mute_btn = self._tool_button("🔈", "Mute speech output", self._toggle_mute, "Mute speech output")
        self.history_btn = self._tool_button("◷", "History", self.open_history, "History")
        self.history_btn.setCheckable(True)
        self.settings_btn = self._tool_button("⚙", "Settings", self.open_settings, "Settings")
        self.settings_btn.setCheckable(True)
        self.min_btn = self._tool_button("—", "Minimise (Esc)", self.collapse_by_user, "Minimise")
        h.addWidget(self.orb_slot)
        h.addWidget(self.headline, 1)
        h.addWidget(self.queue_chip)
        h.addWidget(self.jobs_chip)
        h.addWidget(self.state_label)
        h.addWidget(self.mute_btn)
        h.addWidget(self.history_btn)
        h.addWidget(self.settings_btn)
        h.addWidget(self.min_btn)
        lay.addWidget(self.header)

        # Context line (what is happening right now)
        self.ctx = QLabel("", self.content)
        self.ctx.setFixedHeight(ROW_H["ctx"])
        self.ctx.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(self.ctx)

        # Progress: only the current step, sliding forward as the task moves on
        self.chips_row = QWidget(self.content)
        self.chips_row.setFixedHeight(ROW_H["chips"])
        row = QHBoxLayout(self.chips_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.step_card = StepCard(self)
        self.step_card.setParent(self.chips_row)
        row.addWidget(self.step_card)
        self._has_step = False
        lay.addWidget(self.chips_row)

        # Approval request (CONFIRMATION state)
        self.approval_card = ApprovalCard(self.content, self.theme)
        self.approval_card.hide()
        lay.addWidget(self.approval_card)

        # Results: one-line summary in the strip, the card list in the panel
        self.cards_summary = ClickLabel(self.content)
        self.cards_summary.setFixedHeight(ROW_H["summary"])
        self.cards_summary.setAccessibleName("Results summary")
        self.cards_summary.set_on_click(self.toggle_response)
        self.cards_summary.hide()
        lay.addWidget(self.cards_summary)
        self.cards = ResultCardList(self.content, self.theme)
        self.cards.actionTriggered.connect(self._dispatch_action)
        self.cards.changed.connect(self._on_cards_changed)
        self.cards.hide()
        lay.addWidget(self.cards)

        # Response
        self.response_view = QTextBrowser(self.content)
        self.response_view.setOpenExternalLinks(True)
        self.response_view.setFrameShape(QTextBrowser.Shape.NoFrame)
        self.response_view.setAccessibleName("Reply")
        lay.addWidget(self.response_view, 1)

        # History / settings (PANEL views)
        self.history_view = HistoryView(self.content, self.theme)
        self.history_view.actionTriggered.connect(self._dispatch_action)
        self.history_view.closed.connect(self.close_view)
        self.history_view.hide()
        lay.addWidget(self.history_view, 1)
        self.settings_view = SettingsView(self.content, self.theme)
        self.settings_view.settingChanged.connect(self._on_setting_changed)
        self.settings_view.closed.connect(self.close_view)
        self.settings_view.hide()
        lay.addWidget(self.settings_view, 1)
        self.settings_view.openMemories.connect(self.open_memories)
        self.settings_view.clearBrowserData.connect(self._on_clear_browser_data)
        self.memories_view = MemoriesView(self.content, self.theme)
        self.memories_view.edited.connect(self._on_memory_edited)
        self.memories_view.deleted.connect(self._on_memory_deleted)
        self.memories_view.closed.connect(self.open_settings)  # back to settings
        self.memories_view.hide()
        lay.addWidget(self.memories_view, 1)
        self.tasks_view = TasksView(self.content, self.theme)
        self.tasks_view.actionTriggered.connect(self._on_task_action)
        self.tasks_view.closed.connect(self.close_view)
        self.tasks_view.hide()
        lay.addWidget(self.tasks_view, 1)

        # Input
        self.input_row = QWidget(self.content)
        self.input_row.setFixedHeight(ROW_H["input"])
        i = QHBoxLayout(self.input_row)
        i.setContentsMargins(0, 0, 0, 0)
        i.setSpacing(8)
        self.input = QLineEdit(self.input_row)
        self.input.setPlaceholderText("Ask NewGen anything…")
        self.input.setFixedHeight(ROW_H["input"])
        self.input.setAccessibleName("Command input")
        self.input.returnPressed.connect(self._submit)
        self.input.textEdited.connect(self._on_typed)
        self.input.installEventFilter(self)
        self.mic = QToolButton(self.input_row)
        self.mic.setText("🎙")
        self.mic.setToolTip("Speak")
        self.mic.setAccessibleName("Speak")
        self.mic.setCheckable(True)
        self.mic.setFixedSize(ROW_H["input"], ROW_H["input"])
        self.mic.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mic.clicked.connect(self._toggle_mic)
        i.addWidget(self.input, 1)
        i.addWidget(self.mic)
        lay.addWidget(self.input_row)

        # Suggestions dropdown (its own small window, so the island does not morph while typing)
        self.suggestions = SuggestionPopup(self, self.theme)
        self.suggestions.accepted.connect(self._accept_suggestion)

        # Actions (buttons from the state + show/hide reply)
        self.actions_row = QWidget(self.content)
        self.actions_row.setFixedHeight(ROW_H["actions"])
        a = QHBoxLayout(self.actions_row)
        a.setContentsMargins(0, 0, 0, 0)
        a.setSpacing(8)
        self.reply_btn = self._make_button()
        self.reply_btn.setAccessibleName("Show or hide the reply")
        self.reply_btn.clicked.connect(self.toggle_response)
        a.addWidget(self.reply_btn)
        a.addStretch(1)
        self._actions_layout = a
        self.action_buttons: list[QPushButton] = []
        lay.addWidget(self.actions_row)

        self._restyle()

    def _tool_button(self, text: str, tip: str, slot, accessible: str) -> QToolButton:
        b = QToolButton(self.header)
        b.setText(text)
        b.setToolTip(tip)
        b.setAccessibleName(accessible)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        b.clicked.connect(slot)
        return b

    def _make_button(self) -> QPushButton:
        b = QPushButton(self.actions_row)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setFixedHeight(ROW_H["actions"])
        return b

    def _button_style(self, primary: bool = False, danger: bool = False) -> str:
        return button_css(self.theme, self._primary_colour(), primary, danger)

    def _primary_colour(self) -> str:
        return self._accent_override or PRIMARY

    def _accent_for(self, key: str) -> str:
        if key == "idle" and self._accent_override:
            return self._accent_override
        return ACCENTS[key]

    def _restyle(self) -> None:
        """(Re)apply every stylesheet from `self.theme` — called at build time and on theme/accent changes."""
        t = self.theme
        self.headline.setStyleSheet(label_css(t, 13.5, weight=600))
        self.ctx.setStyleSheet(label_css(t, 11.5, dim=True))
        self.state_label.setStyleSheet(f"color:{t.fg_dim};font-family:{FONT_MONO};font-size:10px;"
                                       "letter-spacing:1px;background:transparent;")
        accent = self._primary_colour()
        self.queue_chip.setStyleSheet(
            f"QLabel{{background:{rgba(accent, 0.16)};color:{accent};border:1px solid {rgba(accent, 0.45)};"
            f"border-radius:9px;padding:0 8px;font-family:{FONT_UI};font-size:10.5px;font-weight:600;}}")
        for b in (self.mute_btn, self.history_btn, self.settings_btn, self.min_btn):
            b.setStyleSheet(tool_css(t))
        self.cards_summary.setStyleSheet(label_css(t, 11.5, dim=True))
        self.response_view.setStyleSheet(
            f"QTextBrowser{{background:{t.fill};color:{t.fg};border-radius:12px;"
            f"padding:10px 12px;font-family:{FONT_UI};font-size:13px;"
            f"selection-background-color:{t.selection};}}" + scrollbar_css(t))
        self.response_view.document().setDefaultStyleSheet(
            f"pre, code {{ font-family:{FONT_MONO}; background-color:{t.code_bg}; color:{t.code_fg}; }}"
            f"a {{ color:{t.link}; }}")
        self.input.setStyleSheet(line_edit_css(t, accent))
        self.mic.setStyleSheet(
            f"QToolButton{{background:{t.fill};border:1px solid {t.border};border-radius:12px;font-size:15px;}}"
            f"QToolButton:checked{{background:{rgba(ACCENTS['listening'], 0.22)};border-color:{ACCENTS['listening']};}}")
        self.reply_btn.setStyleSheet(self._button_style())
        for btn in self.action_buttons:
            btn.setStyleSheet(self._button_style(bool(btn.property("primary")), bool(btn.property("danger"))))
        self.approval_card.set_theme(t)
        self.cards.set_theme(t)
        self.suggestions.set_theme(t, accent)
        self.history_view.set_theme(t, accent)
        self.settings_view.set_theme(t, accent)
        self.memories_view.set_theme(t, accent)
        self.tasks_view.set_theme(t, accent)
        self._style_jobs_chip()
        self._render_response()
        self.update()

    # ------------------------------------------------------------------ bridge

    def attach_bridge(self, bridge: Any) -> None:
        """Connect to the bridge. Required: stateChanged, responseChunk, streamFinished,
        submitCommand, handleAction, activate, deactivate, startListening, stopListening.
        Optional (looked up by name): audioLevel, speakingChanged, resultCard,
        taskFinishedInBackground, queueChanged, settingsChanged, getSuggestions,
        getTaskHistory, getSettings, setSetting."""
        self._bridge = bridge
        bridge.stateChanged.connect(self.on_state_json)
        bridge.responseChunk.connect(self.on_chunk)
        bridge.streamFinished.connect(self.on_stream_finished)
        for name, slot in (
            ("audioLevel", self.on_audio_level),
            ("speakingChanged", self.on_speaking_changed),
            ("resultCard", self.on_result_card),
            ("taskFinishedInBackground", self.on_task_finished_in_background),
            ("queueChanged", self.on_queue_changed),
            ("settingsChanged", self.on_settings_json),
            ("jobsChanged", self.on_jobs_json),
        ):
            signal = getattr(bridge, name, None)
            if signal is not None and hasattr(signal, "connect"):
                signal.connect(slot)
        self.refresh_settings()

    def _bridge_json(self, method: str, *args: Any) -> Any:
        """Call a sync slot on the bridge that returns JSON; None when unavailable."""
        fn = getattr(self._bridge, method, None) if self._bridge is not None else None
        if not callable(fn):
            return None
        try:
            raw = fn(*args)
            return json.loads(raw) if isinstance(raw, (str, bytes)) else raw
        except Exception as e:  # a bridge hiccup must never break the UI
            logger.debug("bridge.%s failed: %s", method, e)
            return None

    # ------------------------------------------------------------------ public slots

    @pyqtSlot()
    def toggle_visibility(self) -> None:
        """Hotkey / tray: open the notch for typing, or minimise it."""
        if self.mode == Mode.PILL:
            self.expand_by_user(focus=True)
        else:
            self.collapse_by_user()

    def collapse(self) -> None:
        """Called by the bridge when a task is cancelled: back to the pill."""
        self._engaged = False
        self._response_open = False
        self._view = "main"
        self._hide_suggestions()
        self._go(Mode.PILL)

    def collapse_by_user(self) -> None:
        self._engaged = False
        self._response_open = False
        self._view = "main"
        self._peek = False
        self._hide_suggestions()
        if self.busy or self.state in NEEDS_USER:
            self._user_collapsed = True  # keep showing progress in the pill
            self._go(Mode.PILL)
        elif self._bridge is not None:
            self._bridge.deactivate()  # -> idle snapshot -> pill
        else:
            self._go(Mode.PILL)

    def expand_by_user(self, focus: bool = True) -> None:
        # Alt+Space / tray while a finished background task is unread: open its result,
        # exactly like clicking the pulsing pill.
        if self._unread and (self._response or self.cards.count):
            self._on_pill_clicked()
            if focus:
                self._focus_input()
            return
        self._user_collapsed = False
        self._engaged = focus
        self._peek = False
        self._hover_timer.stop()
        self.move_to_active_screen()
        if self.state in ("idle", "activated", "completed", "interrupted") and not self.busy:
            if self.state == "idle" and self._bridge is not None:
                self._bridge.activate()  # -> activated snapshot -> strip with input
            else:
                self._apply_snapshot(self._snapshot)
        else:
            self._apply_snapshot(self._snapshot)
        if focus:
            self._focus_input()

    def toggle_response(self) -> None:
        if not self._response and not self.cards.count:
            return
        self._response_open = not self._response_open
        self._apply_snapshot(self._snapshot)

    def on_state_json(self, payload: str) -> None:
        try:
            snap = json.loads(payload)
        except ValueError:
            return
        self._apply_snapshot(snap)

    def on_chunk(self, chunk: str) -> None:
        self._response += chunk
        cleaned = _clean(self._response)
        if not self._response_open and (len(cleaned) > 140 or "\n" in cleaned) and not self._voice_compact():
            self._response_open = True  # long reply: open the panel automatically
            self._apply_snapshot(self._snapshot)
        if not self._render_timer.isActive():
            self._render_timer.start()

    def on_stream_finished(self, full_text: str) -> None:
        if full_text:
            self._response = full_text
        self._render_timer.stop()
        self._render_response()
        if self._voice_compact() and not self._response_open and self._reply_worth_showing():
            self._response_open = True  # a file or a multi-step result: show it
        self._apply_snapshot(self._snapshot)

    # ---- voice

    def on_audio_level(self, level: float) -> None:
        self.waveform.set_level(level)

    def on_speaking_changed(self, speaking: bool) -> None:
        self._speaking = bool(speaking)
        self._update_voice_ui()
        self._apply_rows(self.mode)

    def _update_voice_ui(self) -> None:
        voice = self.state == "listening" or self._speaking
        if voice:
            colour = ACCENTS["listening"] if self.state == "listening" else self._primary_colour()
            self.waveform.set_colour(colour)
            self.waveform.setToolTip("Click to stop listening" if self.state == "listening" else "Click to interrupt")
        self.orb.setVisible(not voice)
        self.waveform.setVisible(voice)
        self.waveform.set_active(voice)

    def _on_waveform_clicked(self) -> None:
        if self._bridge is None:
            return
        self._engaged = True
        if self.state == "listening":
            self._bridge.stopListening()
        elif self._speaking:
            self._bridge.handleAction("cancel_speech")

    def _toggle_mute(self) -> None:
        self._muted = not self._muted
        self._refresh_mute_button()
        if self._bridge is not None:
            self._bridge.handleAction("mute" if self._muted else "unmute")

    def _refresh_mute_button(self) -> None:
        self.mute_btn.setText("🔇" if self._muted else "🔈")
        tip = "Unmute speech output" if self._muted else "Mute speech output"
        self.mute_btn.setToolTip(tip)
        self.mute_btn.setAccessibleName(tip)

    # ---- results

    def on_result_card(self, payload: Any) -> None:
        card = self._parse(payload)
        if not isinstance(card, dict):
            return
        self.cards.add_card(card)
        if self.mode == Mode.PANEL and self._view == "main":
            bar = self.cards.scroll_area.verticalScrollBar()
            if bar is not None:
                timer = QTimer(bar)  # dies with the scrollbar, never fires on a deleted widget
                timer.setSingleShot(True)
                timer.timeout.connect(lambda: bar.setValue(bar.maximum()))
                timer.start(0)

    def _on_cards_changed(self) -> None:
        self.cards_summary.setText(self.cards.summary())
        has = self.cards.count > 0
        if not self._response and self.reply_btn.isVisible() != has:
            self.reply_btn.setVisible(has)
        self._refresh_reply_button()
        if self.isVisible() and self.mode != Mode.PILL:
            self._go(self.mode)  # the strip grows a summary row / the panel shows the list
        else:
            self._apply_rows(self.mode)

    def clear_results(self) -> None:
        self.cards.clear()

    # ---- background tasks / queue

    def on_task_finished_in_background(self, payload: Any) -> None:
        data = self._parse(payload) or {}
        if not isinstance(data, dict):
            data = {}
        ok = bool(data.get("ok", True))
        self._unread += 1
        self._toast_ok = ok
        self._toast_title = str(data.get("title") or "")
        self._toast_pulse = True
        self._toast_timer.start()
        self._apply_rows(self.mode)
        self._update_clock()
        self.update()

    def _stop_toast_pulse(self) -> None:
        self._toast_pulse = False
        self._update_clock()
        self.update()

    def _clear_unread(self) -> None:
        self._unread = 0
        self._toast_pulse = False
        self._toast_timer.stop()

    @property
    def unread(self) -> int:
        return self._unread

    def on_queue_changed(self, count: int) -> None:
        try:
            self._queued = max(0, int(count))
        except (TypeError, ValueError):
            self._queued = 0
        self._refresh_queue_chip()

    # ---- background tasks

    def on_jobs_json(self, payload: Any) -> None:
        data = self._parse(payload)
        if isinstance(data, dict):
            self._jobs = data
            self.tasks_view.set_jobs(data.get("jobs") or [])
            self._refresh_jobs_chip()

    def _refresh_jobs_chip(self) -> None:
        running, needs = int(self._jobs.get("running") or 0), int(self._jobs.get("needs_you") or 0)
        self.jobs_chip.setText(f"{needs} needs you" if needs else f"{running} running")
        self.jobs_chip.setToolTip("Tasks running in the background: click to see them")
        self.jobs_chip.setVisible(running > 0 and self.mode != Mode.PILL)
        self._style_jobs_chip()

    def _style_jobs_chip(self) -> None:
        colour = ACCENTS["attention"] if int(self._jobs.get("needs_you") or 0) else ACCENTS["executing"]
        self.jobs_chip.setStyleSheet(
            f"QToolButton{{background:{rgba(colour, 0.16)};color:{colour};border:1px solid {rgba(colour, 0.45)};"
            f"border-radius:9px;padding:0 8px;font-family:{FONT_UI};font-size:10.5px;font-weight:600;}}")

    def open_tasks(self) -> None:
        data = self._bridge_json("getJobs")
        if isinstance(data, dict):
            self.on_jobs_json(data)
        self._open_view("tasks")

    def _on_task_action(self, action: str) -> None:
        if action.startswith("job_open:"):
            self._view = "main"  # show the task it brings to the front, from a clean slate
            self._response, self._response_open = "", False
            self.response_view.clear()
            self.cards.clear()
        self._dispatch_action(action)

    def _refresh_queue_chip(self) -> None:
        self.queue_chip.setText(f"+{self._queued} queued")
        self.queue_chip.setVisible(self._queued > 0 and self.mode != Mode.PILL)

    # ---- settings

    def on_settings_json(self, payload: Any) -> None:
        settings = self._parse(payload)
        if isinstance(settings, dict):
            self.applySettings(settings)

    def refresh_settings(self) -> None:
        settings = self._bridge_json("getSettings")
        if isinstance(settings, dict):
            self.applySettings(settings)

    def applySettings(self, settings: dict[str, Any]) -> None:
        """Apply UI-affecting settings immediately; mirror everything into the settings view."""
        if not isinstance(settings, dict):
            return
        self._settings.update(settings)
        s = self._settings
        restyle = reposition = False

        theme = theme_for(s.get("theme"))
        if theme is not self.theme:
            self.theme = theme
            restyle = True

        accent = s.get("accent")
        accent = accent if is_hex_colour(accent) else None
        if accent != self._accent_override:
            self._accent_override = accent
            restyle = True

        position = str(s.get("position") or "top").lower()
        position = position if position in ("top", "bottom") else "top"
        if position != self._position:
            self._position = position
            reposition = True

        try:
            monitor = int(s.get("monitor", -1))
        except (TypeError, ValueError):
            monitor = -1
        if monitor != self._monitor:
            self._monitor = monitor
            self._screen_override = None
            reposition = True

        try:
            ox, oy = (int(v) for v in str(s.get("notchOffset") or "0,0").split(",", 1))
            offset = QPoint(ox, oy)
        except (TypeError, ValueError):
            offset = QPoint(0, 0)
        if offset != self._offset and not self._dragging:
            self._offset = offset
            reposition = True

        reduced = bool(s.get("reducedMotion", False))
        if reduced != self._reduced_motion:
            self._reduced_motion = reduced
            self.step_card.set_reduced_motion(reduced)
            self.waveform.set_reduced_motion(reduced)
            if reduced:
                self._clock.stop()
                self._stop_bounce()
            else:
                self._update_clock()

        if "ttsEnabled" in s:
            self._muted = not bool(s.get("ttsEnabled", True))
            self._refresh_mute_button()
        if "voiceEnabled" in s:
            self.mic.setVisible(bool(s.get("voiceEnabled", True)))

        self.settings_view.set_settings(s)
        if restyle:
            accent_key = STATE_STYLE.get(self.state, STATE_STYLE["idle"])[0]
            self.accent = self._accent_for(accent_key)
            self._restyle()
            self._update_voice_ui()
        if reposition:
            self._reposition()

    def _on_setting_changed(self, key: str, value: Any) -> None:
        setter = getattr(self._bridge, "setSetting", None) if self._bridge is not None else None
        if callable(setter):
            try:
                setter(key, json.dumps(value))
            except Exception as e:
                logger.debug("setSetting(%s) failed: %s", key, e)
        self.applySettings({key: value})

    def duration(self, ms: int) -> int:
        """Animation duration honouring the reduced-motion setting."""
        return 0 if self._reduced_motion else ms

    # ---- views

    def open_history(self) -> None:
        self.refresh_history()
        self._open_view("history")

    def refresh_history(self) -> None:
        entries = self._bridge_json("getTaskHistory")
        self.history_view.set_entries(entries if isinstance(entries, list) else [])

    def open_settings(self) -> None:
        self.refresh_settings()
        self.settings_view.refresh_monitors()
        self.settings_view.set_settings(self._settings)
        self._open_view("settings")

    def open_memories(self) -> None:
        self.refresh_memories()
        self._open_view("memories")

    def refresh_memories(self) -> None:
        entries = self._bridge_json("getMemories")
        self.memories_view.set_entries(entries if isinstance(entries, list) else [])

    def _on_memory_edited(self, mem_id: str, text: str) -> None:
        fn = getattr(self._bridge, "updateMemory", None) if self._bridge is not None else None
        if callable(fn):
            try:
                fn(mem_id, text)
            except Exception as e:
                logger.debug("bridge.updateMemory failed: %s", e)

    def _on_clear_browser_data(self) -> None:
        fn = getattr(self._bridge, "clearBrowserData", None) if self._bridge is not None else None
        if callable(fn):
            try:
                fn()
            except Exception as e:
                logger.debug("bridge.clearBrowserData failed: %s", e)

    def _on_memory_deleted(self, mem_id: str) -> None:
        fn = getattr(self._bridge, "deleteMemory", None) if self._bridge is not None else None
        if callable(fn):
            try:
                fn(mem_id)
            except Exception as e:
                logger.debug("bridge.deleteMemory failed: %s", e)

    def _open_view(self, name: str) -> None:
        if self._view == name:
            self.close_view()
            return
        self._view = name
        self._user_collapsed = False
        self._engaged = True
        self._peek = False
        self._hide_suggestions()
        self.move_to_active_screen()
        self._apply_snapshot(self._snapshot)

    def close_view(self) -> None:
        if self._view == "main":
            return
        self._view = "main"
        self._apply_snapshot(self._snapshot)

    @property
    def view(self) -> str:
        return self._view

    # ------------------------------------------------------------------ snapshot -> UI

    def _voice_compact(self) -> bool:
        """Talking hands-free: show the waveform and the steps, not the text box or the reply.
        Clicking the notch (or Alt+Space) brings the full view back."""
        return self._voice_mode and not self._engaged and self._view == "main"

    def _reply_worth_showing(self) -> bool:
        """In voice mode the reply opens by itself only when there's something to look at:
        a file, code or a command result, or several results from a multi-step task."""
        kinds = [getattr(c, "kind", "") for c in self.cards.cards]
        return any(k in ("file", "code", "command") for k in kinds) or len(kinds) >= 3

    def _apply_snapshot(self, snap: dict[str, Any]) -> None:
        self._snapshot = snap
        self._voice_mode = bool(snap.get("voice", False))
        prev_state = self.state
        state = snap.get("state", "idle")
        accent_key, label, busy = STATE_STYLE.get(state, STATE_STYLE["idle"])
        self.state, self.busy = state, busy
        self.accent = self._accent_for(accent_key)
        self._buttons_locked = False
        self.mic.setChecked(state == "listening")

        # A new task (typed, spoken, queued, re-run or quick action) starts with a clean slate.
        # An answer to a question continues the same task, so it keeps its results.
        if state == "understanding" and prev_state not in ("understanding", "awaiting_input"):
            self._response, self._response_open = "", False
            self.response_view.clear()
            self.cards.clear()

        if state in NEEDS_USER:
            self._user_collapsed = False
            self._view = "main"  # an approval or a question always wins over history/settings

        if "queued" in snap:
            self.on_queue_changed(snap.get("queued") or 0)

        # Approval request
        approval = snap.get("approval") if state == "confirmation" else None
        if state == "confirmation":
            self.approval_card.set_approval(approval or {"description": snap.get("headline") or ""})

        # Headline / context
        headline = snap.get("headline") or ""
        if state == "idle":
            headline = "NewGen"
        if state == "confirmation" and approval:
            headline = "Approval needed"
        if state == "completed" and self._response and not self._response_open:
            headline = "✓ " + re.sub(r"\s+", " ", _clean(self._response))
        self._set_elided(self.headline, headline)
        ctx = snap.get("narration") or ""
        # The step card already shows what's happening; only use the focus text without one
        if not ctx and snap.get("focusText") and self.current_step(snap) is None:
            ctx = snap["focusText"] + (f" — {snap['focusDetail']}" if snap.get("focusDetail") else "")
        if self.busy and self._response and not self._response_open:
            ctx = re.sub(r"\s+", " ", _clean(self._response))  # live preview of a short reply
        if state == "confirmation":
            ctx = ""  # the approval card carries the detail
        self._set_elided(self.ctx, ctx)
        self.state_label.setText(label.upper() if state not in ("idle", "activated") else "")

        # Current step and buttons (updated in place)
        self._set_step(snap)
        self._set_buttons(snap.get("buttons") or [])
        has_reply = bool(_clean(self._response))
        has_cards = self.cards.count > 0
        self.reply_btn.setVisible(has_reply or has_cards)
        self._refresh_reply_button()

        placeholder = snap.get("inputPlaceholder") or "Ask NewGen anything…"
        if self.input.placeholderText() != placeholder:
            self.input.setPlaceholderText(placeholder)

        self._update_voice_ui()

        # Which shape?
        if self._view != "main":
            mode = Mode.PANEL
        elif self._user_collapsed and state not in NEEDS_USER:
            mode = Mode.PILL
        elif self._response_open and (has_reply or has_cards):
            mode = Mode.PANEL
        elif state == "idle":
            mode = Mode.PILL
        else:
            mode = Mode.STRIP
        self._go(mode)

        # Focus only when the user is engaged with the notch (never on plain progress updates)
        if state in ("activated", "awaiting_input") and self._engaged:
            self._focus_input()

        if state == "completed" and mode != Mode.PILL:
            self._autocollapse.start(9000 if not self._response_open else 30000)
        else:
            self._autocollapse.stop()

        if state == "completed" and prev_state != "completed" and mode == Mode.PILL:
            self._bounce()  # the strip/panel morph already overshoots; the pill gets a nudge

        self._update_clock()
        self.update()

    def _refresh_reply_button(self) -> None:
        has_reply = bool(_clean(self._response))
        noun = "reply" if has_reply else "results"
        self.reply_btn.setText(f"Hide {noun}" if self._response_open else f"Show {noun}")
        self.reply_btn.setStyleSheet(self._button_style())

    def _rows_for(self, mode: Mode) -> dict[str, bool]:
        snap, state = self._snapshot, self.state
        rows = {k: False for k in ROWS}
        if mode == Mode.PILL:
            rows["ctx"] = self._peek and bool(self.ctx.property("fullText"))
            return rows
        if self._view in ("history", "settings", "memories", "tasks"):
            rows[self._view] = True
            return rows
        has_reply = bool(_clean(self._response))
        has_cards = self.cards.count > 0
        approval = state == "confirmation"
        wants_input = bool(snap.get("showInput")) or state in ("activated", "completed", "error", "interrupted")
        has_actions = bool(self.action_buttons_visible()) or has_reply or has_cards
        if self._voice_compact() and not approval:
            wants_input = False  # talking, not typing
            has_actions = bool(self.action_buttons_visible()) or (has_cards and self._reply_worth_showing())
        rows.update({
            "ctx": bool(self.ctx.text()) and not approval,
            "chips": self._has_step and (mode == Mode.STRIP or self.busy),
            "approval": approval,
            "summary": has_cards and mode == Mode.STRIP,
            "cards": mode == Mode.PANEL and has_cards,
            "response": mode == Mode.PANEL and (has_reply or not has_cards),
            "input": (wants_input or mode == Mode.PANEL and not self.busy and not self._voice_compact())
                     and not approval,
            "actions": has_actions,
        })
        return rows

    def _apply_rows(self, mode: Mode) -> None:
        rows = self._rows_for(mode)
        pill = mode == Mode.PILL
        self.ctx.setVisible(rows["ctx"])
        self.chips_row.setVisible(rows["chips"])
        self.approval_card.setVisible(rows["approval"])
        self.cards_summary.setVisible(rows["summary"])
        self.cards.setVisible(rows["cards"])
        if rows["cards"] and rows["response"]:
            # Cards above the reply: as tall as they need, up to about half the panel
            self.cards.setFixedHeight(max(60, min(CARDS_MAX_H, self.cards.content_height())))
            self._layout.setStretchFactor(self.cards, 0)
        else:
            self.cards.setMinimumHeight(0)
            self.cards.setMaximumHeight(16777215)
            self._layout.setStretchFactor(self.cards, 1)
        self.response_view.setVisible(rows["response"])
        self.history_view.setVisible(rows["history"])
        self.settings_view.setVisible(rows["settings"])
        self.memories_view.setVisible(rows["memories"])
        self.tasks_view.setVisible(rows["tasks"])
        self.input_row.setVisible(rows["input"])
        self.actions_row.setVisible(rows["actions"])
        if not rows["input"]:
            self._hide_suggestions()
        for b in (self.min_btn, self.mute_btn, self.history_btn, self.settings_btn):
            b.setVisible(not pill)
        self.history_btn.setChecked(self._view == "history")
        self.settings_btn.setChecked(self._view == "settings")
        self.queue_chip.setVisible(self._queued > 0 and not pill)
        self.jobs_chip.setVisible(int(self._jobs.get("running") or 0) > 0 and not pill)
        self.state_label.setVisible(not pill or self.busy or self.state in NEEDS_USER)
        if pill:
            vpad = (PILL_SIZE.height() - ROW_H["header"]) // 2
            self._layout.setContentsMargins(12, vpad, 14, vpad)
            label = STATE_STYLE.get(self.state, STATE_STYLE["idle"])[1]
            if self._unread:
                label = ("Done" if self._toast_ok else "Failed") + " · click to view"
            elif self._peek:
                label = self._snapshot.get("headline") or label
                if self.state == "idle":
                    label = "NewGen"
            elif not (self.busy or self.state not in ("idle", "activated")):
                label = "NewGen"
            self._set_elided(self.headline, label)
            self.state_label.setText("")
        else:
            self._layout.setContentsMargins(PAD_X, PAD_Y, PAD_X, PAD_Y)

    PANEL_MIN_H = 200

    def _panel_size(self) -> QSize:
        """As tall as the reply and the results need, up to PANEL_SIZE (short replies left a big
        empty panel, and a collapsed results list kept reserving room for every card)."""
        if self._view != "main":
            return PANEL_SIZE
        rows = self._rows_for(Mode.PANEL)
        h = PAD_Y * 2 + ROW_H["header"]
        for name in ("ctx", "chips", "summary", "input", "actions"):
            if rows[name]:
                h += SPACING + ROW_H[name]
        if rows["approval"]:
            h += SPACING + self.approval_card.preferred_height()
        if rows["cards"]:
            need = self.cards.content_height()
            h += SPACING + (min(CARDS_MAX_H, need) if rows["response"] else need)
        if rows["response"]:
            doc = self.response_view.document().clone()
            margins = self.response_view.contentsMargins()
            doc.setTextWidth(max(100, PANEL_SIZE.width() - 2 * PAD_X - 24 - margins.left() - margins.right()))
            h += SPACING + int(doc.size().height()) + margins.top() + margins.bottom() + 12
        return QSize(PANEL_SIZE.width(), max(self.PANEL_MIN_H, min(PANEL_SIZE.height(), h)))

    def _island_size(self, mode: Mode) -> QSize:
        if mode == Mode.PILL:
            w, h = PILL_SIZE.width(), PILL_SIZE.height()
            if self._peek:
                w += PEEK_EXTRA_W
                if self._rows_for(mode)["ctx"]:
                    h += ROW_H["ctx"] + 4
            return QSize(w, h)
        if mode == Mode.PANEL:
            return self._panel_size()
        rows = self._rows_for(mode)
        h = PAD_Y * 2 + ROW_H["header"]
        for name in ("ctx", "chips", "summary", "input", "actions"):
            if rows[name]:
                h += SPACING + ROW_H[name]
        if rows["approval"]:
            h += SPACING + self.approval_card.preferred_height()
        if mode == self.mode:  # rows applied: never smaller than the content needs
            need = self.content.minimumSizeHint().height()
            lay = self.content.layout()
            if lay is not None and lay.hasHeightForWidth():  # wrapped text at this width
                need = max(need, lay.minimumHeightForWidth(STRIP_W))
            h = max(h, need)
        return QSize(STRIP_W, h)

    # ---- screen / position

    def _target_screen(self) -> Any:
        screens = QApplication.screens()
        if 0 <= self._monitor < len(screens):
            return screens[self._monitor]
        if self._screen_override is not None and self._screen_override in screens:
            return self._screen_override
        return self.screen() or QApplication.primaryScreen()

    def move_to_active_screen(self) -> None:
        """Follow the cursor to the active monitor (unless settings pin one)."""
        if self._monitor >= 0:
            return
        try:
            screen = QApplication.screenAt(QCursor.pos())
        except Exception:
            screen = None
        if screen is None or screen is self._screen_override:
            return
        self._screen_override = screen
        if self.isVisible() and self._morph.state() != QPropertyAnimation.State.Running:
            self.setGeometry(self._geometry_for(self._island_size(self.mode)))

    def _geometry_for(self, island: QSize) -> QRect:
        screen = self._target_screen()
        area = screen.geometry() if screen else QRect(0, 0, 1920, 1080)
        w, h = island.width() + 2 * SHADOW, island.height() + 2 * SHADOW
        x = area.x() + (area.width() - w) // 2
        if self._position == "bottom":
            y = area.y() + area.height() - TOP_GAP - island.height() - SHADOW
        else:
            y = area.y() + TOP_GAP - SHADOW
        # Dragged somewhere else: keep that spot, but always fully on screen (the shadow may overhang).
        x = max(area.x() - SHADOW, min(x + self._offset.x(), area.x() + area.width() - w + SHADOW))
        y = max(area.y() - SHADOW, min(y + self._offset.y(), area.y() + area.height() - h + SHADOW))
        return QRect(x, y, w, h)

    def _default_offset_delta(self, rect: QRect) -> QPoint:
        """The offset that puts the island exactly at `rect` (after clamping)."""
        saved, self._offset = self._offset, QPoint(0, 0)
        try:
            home = self._geometry_for(QSize(rect.width() - 2 * SHADOW, rect.height() - 2 * SHADOW))
        finally:
            self._offset = saved
        return rect.topLeft() - home.topLeft()

    def _save_offset(self) -> None:
        value = f"{self._offset.x()},{self._offset.y()}"
        self._settings["notchOffset"] = value
        self._on_setting_changed("notchOffset", value)

    def reset_position(self) -> None:
        """Back to the default spot (top or bottom centre). Double-click the notch."""
        if self._offset.isNull():
            return
        self._offset = QPoint(0, 0)
        self._reposition()
        self._save_offset()

    def _reposition(self) -> None:
        """Jump (no morph) to where the current island belongs — after a position/monitor change."""
        self._morph.stop()
        self._stop_bounce()
        self.setGeometry(self._geometry_for(self._island_size(self.mode)))

    def _go(self, mode: Mode) -> None:
        """Morph to `mode` (animated). Content fades in after the shape settles."""
        mode_changed = mode != self.mode
        self.mode = mode
        self._apply_rows(mode)
        target = self._geometry_for(self._island_size(mode))  # after the rows are shown
        if not self.isVisible():
            self.setGeometry(target)
            return
        if target == self.geometry() and self._morph.state() != QPropertyAnimation.State.Running:
            return
        if self._morph.state() == QPropertyAnimation.State.Running and self._morph.endValue() == target:
            return
        self._stop_bounce()
        if mode_changed and not self._reduced_motion:
            self._set_content_opacity(0.0)
        growing = target.height() > self.geometry().height() or target.width() > self.geometry().width()
        self._morph.stop()
        self._morph.setDuration(self.duration(420 if growing else 300))
        self._morph.setEasingCurve(QEasingCurve.Type.OutBack if growing else QEasingCurve.Type.OutCubic)
        self._morph.setStartValue(self.geometry())
        self._morph.setEndValue(target)
        self._morph.start()
        self._update_clock()

    def _on_morph_finished(self) -> None:
        self._fade_content_in()
        self._update_clock()
        if self.suggestions.isVisible():
            self._place_suggestions()

    def _set_content_opacity(self, value: float) -> None:
        if self._fade is not None:
            self._fade.stop()
            self._fade = None
        effect = QGraphicsOpacityEffect(self.content)
        effect.setOpacity(value)
        self.content.setGraphicsEffect(effect)

    def _fade_content_in(self) -> None:
        effect = self.content.graphicsEffect()
        if not isinstance(effect, QGraphicsOpacityEffect):
            return
        fade = QPropertyAnimation(effect, b"opacity", self)
        fade.setDuration(self.duration(180))
        fade.setStartValue(effect.opacity())
        fade.setEndValue(1.0)
        fade.setEasingCurve(QEasingCurve.Type.OutCubic)

        def done(e: QGraphicsOpacityEffect = effect) -> None:
            # Remove the effect afterwards so text renders crisply, unless a newer one replaced it
            if self.content.graphicsEffect() is e:
                self.content.setGraphicsEffect(None)

        fade.finished.connect(done)
        self._fade = fade
        fade.start()

    def _bounce(self) -> None:
        """A 6 % overshoot of the island when a task completes without a shape change."""
        if self._reduced_motion or not self.isVisible() or self._morph.state() == QPropertyAnimation.State.Running:
            return
        self._stop_bounce()
        base = QRect(self.geometry())
        anim = QVariantAnimation(self)
        anim.setDuration(320)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        def step(v: Any) -> None:
            s = 1.0 + 0.06 * math.sin(math.pi * float(v))
            w, h = int(base.width() * s), int(base.height() * s)
            self.setGeometry(base.center().x() - w // 2, base.center().y() - h // 2, w, h)

        anim.valueChanged.connect(step)
        anim.finished.connect(lambda: self.setGeometry(base))
        self._bounce_anim = anim
        anim.start()

    def _stop_bounce(self) -> None:
        if self._bounce_anim is not None and self._bounce_anim.state() == QVariantAnimation.State.Running:
            self._bounce_anim.stop()
        self._bounce_anim = None

    # ------------------------------------------------------------------ pieces

    def action_buttons_visible(self) -> list[QPushButton]:
        return [b for b in self.action_buttons if not b.isHidden()]

    @staticmethod
    def current_step(snap: dict[str, Any]) -> tuple[dict[str, Any], int, int] | None:
        """Pick the one step to show: the active one (else the last finished one),
        with its position in the whole plan when the snapshot knows it."""
        if not snap.get("showSequence"):
            return None
        steps = [s for s in (snap.get("steps") or []) if s.get("status")]
        if not steps:
            return None
        pos = next((i for i, s in enumerate(steps) if s["status"] in ("active", "error")), None)
        if pos is None:
            done = [i for i, s in enumerate(steps) if s["status"] == "done"]
            pos = done[-1] if done else 0
        index = int(snap.get("stepNum") or 0) or pos + 1
        total = int(snap.get("totalSteps") or 0) or len(steps)
        return steps[pos], index, max(total, index)

    def _set_step(self, snap: dict[str, Any]) -> None:
        picked = self.current_step(snap)
        self._has_step = picked is not None
        if picked is None:
            if self.state in ("idle", "activated", "completed"):
                self.step_card.reset()  # next task starts fresh, without a slide-out
            return
        step, index, total = picked
        self.step_card.set_step(step.get("status", "pending"), step.get("val", ""), step.get("det", ""),
                                index, total)

    def _set_buttons(self, buttons: list[dict[str, Any]]) -> None:
        while len(self.action_buttons) < len(buttons):
            btn = self._make_button()
            btn.clicked.connect(self._on_action_clicked)
            self._actions_layout.addWidget(btn)
            self.action_buttons.append(btn)
        for btn, spec in zip(self.action_buttons, buttons):
            label = spec.get("label", "")
            btn.setText(label)
            btn.setAccessibleName(label)
            btn.setProperty("action", spec.get("action", ""))  # read at click time
            btn.setProperty("primary", bool(spec.get("primary")))
            btn.setProperty("danger", bool(spec.get("danger")))
            btn.setStyleSheet(self._button_style(bool(spec.get("primary")), bool(spec.get("danger"))))
            btn.setEnabled(True)
            btn.show()
        for btn in self.action_buttons[len(buttons):]:
            btn.hide()
            btn.setProperty("action", "")
            btn.setProperty("primary", False)

    def _on_action_clicked(self) -> None:
        btn = self.sender()
        action = btn.property("action") if btn is not None else ""
        if not action or self._buttons_locked or self._bridge is None:
            return
        self._buttons_locked = True  # ignore double clicks until the next state arrives
        for b in self.action_buttons:
            b.setEnabled(False)
        self._bridge.handleAction(action)

    def _send_action(self, action: str) -> bool:
        """Trigger a state button by its action (keyboard shortcuts); False if there is none."""
        for b in self.action_buttons_visible():
            if b.property("action") == action and b.isEnabled():
                b.click()
                return True
        return False

    def _click_primary(self) -> bool:
        visible = [b for b in self.action_buttons_visible() if b.isEnabled()]
        if not visible:
            return False
        primary = next((b for b in visible if b.property("primary")), visible[0])
        primary.click()
        return True

    def _dispatch_action(self, action: str) -> None:
        """Actions from cards / history: copy locally, everything else goes to the bridge."""
        if not action:
            return
        if action.startswith("copy:"):
            copy_to_clipboard(action[5:])
            return
        if action.startswith("rerun:"):
            self._view = "main"
            self._response, self._response_open = "", False
            self.response_view.clear()
            self.cards.clear()
        if self._bridge is not None:
            self._bridge.handleAction(action)

    @staticmethod
    def _parse(payload: Any) -> Any:
        if isinstance(payload, (dict, list)):
            return payload
        try:
            return json.loads(payload)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _set_elided(label: QLabel, text: str) -> None:
        text = text or ""
        label.setProperty("fullText", text)
        width = max(label.width(), 200)
        shown = QFontMetrics(label.font()).elidedText(text, Qt.TextElideMode.ElideRight, width)
        if label.text() != shown:
            label.setText(shown)
        label.setToolTip(text if shown != text else "")

    def _render_response(self) -> None:
        bar = self.response_view.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        self.response_view.setMarkdown(_clean(self._response))
        if at_bottom:
            bar.setValue(bar.maximum())
        if self.mode == Mode.PANEL and self.isVisible() and self._panel_size().height() > self.height() - 2 * SHADOW + 16:
            self._go(Mode.PANEL)  # the reply outgrew the panel: make it taller (up to the maximum)

    def _submit(self) -> None:
        text = self.input.text().strip()
        if not text or self._bridge is None:
            return
        self.input.clear()
        self._hide_suggestions()
        self._engaged = True
        self._user_collapsed = False
        self._view = "main"
        if self.state != "awaiting_input":  # an answer keeps the conversation's reply context
            self._response, self._response_open = "", False
            self.response_view.clear()
            self.cards.clear()
        self._bridge.submitCommand(text)

    def _toggle_mic(self) -> None:
        if self._bridge is None:
            return
        self._engaged = True
        if self.state == "listening":
            self._bridge.stopListening()
        else:
            self._bridge.startListening()

    def _focus_input(self) -> None:
        if not self.input_row.isVisible():
            return
        bring_to_front(self)
        self.input.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def _maybe_autocollapse(self) -> None:
        if self.underMouse() or self.input.hasFocus() and self.input.text() or self.suggestions.isVisible():
            self._autocollapse.start(4000)
            return
        if self.state == "completed" and self._view == "main":
            self._engaged = False
            self._response_open = False
            self._go(Mode.PILL)

    # ------------------------------------------------------------------ suggestions

    def _on_typed(self, text: str) -> None:
        # Suggestions only while there is something typed (or on an explicit Down arrow)
        if not text.strip():
            self._hide_suggestions()
            return
        self._suggest_prefix = text
        self._suggest_timer.start()

    def _fetch_suggestions(self) -> None:
        if self._bridge is None or self.input_row.isHidden():
            return
        items = self._bridge_json("getSuggestions", self._suggest_prefix)
        if not isinstance(items, list) or not items:
            self._hide_suggestions()
            return
        self.suggestions.set_items(items)
        self._place_suggestions()

    def _place_suggestions(self) -> None:
        if not self.suggestions.items:
            return
        pos = self.input.mapToGlobal(QPoint(0, self.input.height() + 6))
        self.suggestions.show_below(pos, self.input_row.width())

    def _hide_suggestions(self) -> None:
        self._suggest_timer.stop()
        if self.suggestions.isVisible():
            self.suggestions.hide()

    def _accept_suggestion(self, text: str, submit: bool = False) -> None:
        self.input.setText(text)
        self.input.end(False)
        self._hide_suggestions()
        if submit:
            self._submit()
        else:
            self.input.setFocus(Qt.FocusReason.OtherFocusReason)

    def _handle_suggestion_key(self, event: Any) -> bool:
        key = event.key()
        pop = self.suggestions
        if not pop.isVisible():
            if key == Qt.Key.Key_Down:
                self._suggest_prefix = self.input.text()
                self._fetch_suggestions()
                return pop.isVisible()
            return False
        if key == Qt.Key.Key_Down:
            pop.move_selection(1)
            return True
        if key == Qt.Key.Key_Up:
            pop.move_selection(-1)
            return True
        if key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            text = pop.current_text() or pop.first_text()
            if text:
                self._accept_suggestion(text)
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            text = pop.current_text()
            if text:
                self._accept_suggestion(text, submit=True)
                return True
            self._hide_suggestions()
            return False  # plain Enter: submit what was typed
        if key == Qt.Key.Key_Escape:
            self._hide_suggestions()
            return True
        return False

    def eventFilter(self, obj: Any, event: Any) -> bool:
        if obj is self.input:
            t = event.type()
            if t == QEvent.Type.KeyPress and self._handle_suggestion_key(event):
                return True
            if t == QEvent.Type.FocusOut:
                self._hide_suggestions()
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------------ animation clock

    def _animating(self) -> bool:
        if self._reduced_motion:
            return False
        return (self.busy or self.state == "listening" or self._toast_pulse
                or self._morph.state() == QPropertyAnimation.State.Running
                or (self._has_step and self.step_card.status == "active"))

    def _update_clock(self) -> None:
        if self._animating():
            if not self._clock.isActive():
                self._clock.start()
        else:
            self._clock.stop()

    def _tick(self) -> None:
        self.phase = (self.phase + 0.033) % 1000.0
        self.orb.update()
        if self._has_step and self.step_card.isVisible() and not self.step_card.animating:
            self.step_card.update()  # pulse (the slide animation repaints itself)
        if self.busy:
            self.update(self._progress_rect())
        if self._toast_pulse:
            self.update()
        self._update_clock()

    # ------------------------------------------------------------------ painting & input

    def _island_rect(self) -> QRectF:
        return QRectF(self.rect()).adjusted(SHADOW, SHADOW, -SHADOW, -SHADOW)

    def _progress_rect(self) -> QRect:
        r = self._island_rect().toRect()
        return QRect(r.left(), r.bottom() - 4, r.width(), 6)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        island = self._island_rect()
        radius = min(island.height() / 2, 22.0)

        # Soft shadow (fully transparent at the window edge, so clicks there pass through)
        shade_max = self.theme.shadow_alpha
        for i in range(SHADOW, 0, -3):
            shade = QColor(0, 0, 0, int(shade_max * (1 - i / SHADOW) ** 2))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(shade)
            p.drawRoundedRect(island.adjusted(-i * 0.6, -i * 0.3, i * 0.6, i * 0.9), radius + i * 0.6, radius + i * 0.6)

        path = QPainterPath()
        path.addRoundedRect(island, radius, radius)
        p.fillPath(path, QColor(*self.theme.bg))

        accent = QColor(self.accent)
        edge = QColor(accent)
        edge.setAlphaF(0.30 if self.state not in ("idle", "activated") else 0.10)
        toast = self._unread > 0 and self.mode == Mode.PILL
        if toast:
            edge = QColor(ACCENTS["success"] if self._toast_ok else ACCENTS["error"])
            pulse = 0.5 + 0.5 * math.sin(self.phase * 2 * math.pi * 1.2) if self._toast_pulse else 0.5
            edge.setAlphaF(0.35 + 0.45 * pulse)
        p.setPen(QPen(edge, 1.5 if toast else 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

        # Unread dots at the right end of the pill
        if toast:
            n = min(self._unread, 3)
            p.setPen(Qt.PenStyle.NoPen)
            dot = QColor(edge)
            dot.setAlphaF(1.0)
            p.setBrush(dot)
            cy = island.center().y()
            x = island.right() - 14
            for _ in range(n):
                p.drawEllipse(QRectF(x - 2.5, cy - 2.5, 5, 5))
                x -= 8

        # Busy shimmer along the bottom edge
        if self.busy and island.width() > 120 and not self._reduced_motion:
            p.save()
            p.setClipPath(path)
            span = island.width() * 0.28
            x = island.left() + ((self.phase * 0.55) % 1.0) * (island.width() + span) - span
            glow = QColor(accent)
            glow.setAlphaF(0.85)
            p.setPen(QPen(glow, 2))
            p.drawLine(int(x), int(island.bottom() - 1), int(x + span), int(island.bottom() - 1))
            p.restore()
        p.end()

    def mousePressEvent(self, event: Any) -> None:
        if self._island_rect().contains(event.position()) and event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = event.position().toPoint()
            self._press_global = event.globalPosition().toPoint()
            self._drag_origin = QPoint(self._offset)
            self._dragging = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:
        """Drag the notch anywhere on the screen (it remembers the spot)."""
        if self._press_global is not None and event.buttons() & Qt.MouseButton.LeftButton:
            delta = event.globalPosition().toPoint() - self._press_global
            if not self._dragging and delta.manhattanLength() >= DRAG_START_PX:
                self._dragging = True
                self._morph.stop()
                self._stop_bounce()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            if self._dragging:
                self._offset = self._drag_origin + delta
                self.setGeometry(self._geometry_for(self._island_size(self.mode)))
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:
        if self._island_rect().contains(event.position()) and not self._offset.isNull():
            self.reset_position()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        pressed, self._press_pos, self._press_global = self._press_pos, None, None
        if self._dragging:
            self._dragging = False
            self.unsetCursor()
            # Store where it actually landed (clamped to the screen), not where the mouse went.
            self._offset = self._default_offset_delta(self.geometry())
            self._save_offset()
            event.accept()
            return
        if pressed is not None:
            if self.mode == Mode.PILL and self._island_rect().contains(event.position()):
                self._on_pill_clicked()
            elif self.mode != Mode.PILL and not self.input.hasFocus():
                compact = self._voice_compact()
                self._engaged = True
                if compact:
                    self._apply_snapshot(self._snapshot)  # show the text box (and the reply button) again
                self._focus_input()  # a click on the notch is a request to type
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _on_pill_clicked(self) -> None:
        if self._unread and (self._response or self.cards.count):
            self._clear_unread()
            self._response_open = True
            self._view = "main"
            self._user_collapsed = False
            self._engaged = True
            self._peek = False
            self.move_to_active_screen()
            self._apply_snapshot(self._snapshot)
            return
        self._clear_unread()
        self.expand_by_user(focus=True)

    def open_unread(self) -> None:
        """Programmatic equivalent of clicking the pill while a background task is unread."""
        self._on_pill_clicked()

    def keyPressEvent(self, event: Any) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            if self.suggestions.isVisible():
                self._hide_suggestions()
            elif self._approval_shown():
                self._send_action("deny")
            elif self._view != "main":
                self.close_view()
            else:
                self.collapse_by_user()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if (self._approval_shown() or not self.input.hasFocus()) and self._click_primary():
                return
        super().keyPressEvent(event)

    def _approval_shown(self) -> bool:
        return self.state == "confirmation" and not self.approval_card.isHidden()

    def enterEvent(self, event: Any) -> None:
        super().enterEvent(event)
        if self.mode == Mode.PILL and not self._peek:
            self._hover_timer.start()

    def leaveEvent(self, event: Any) -> None:
        super().leaveEvent(event)
        self._hover_timer.stop()
        if self._peek:
            self._peek = False
            if self.mode == Mode.PILL:
                self._go(Mode.PILL)

    def _start_peek(self) -> None:
        if self.mode != Mode.PILL or not self.underMouse():
            return
        self._peek = True
        self._go(Mode.PILL)

    def changeEvent(self, event: Any) -> None:
        # Clicking another app means the user moved on: stop pulling focus back
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self._engaged = False
        super().changeEvent(event)

    def hasHeightForWidth(self) -> bool:
        # The notch sizes itself (see _island_size). If Qt also applied the content's
        # height-for-width rule (wrapped labels), Windows would snap every frame of the morph
        # animation up to that height and log "Unable to set geometry".
        return False

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        # Re-elide with the new width
        for label in (self.headline, self.ctx):
            full = label.property("fullText")
            if isinstance(full, str):
                self._set_elided(label, full)

    def moveEvent(self, event: Any) -> None:
        super().moveEvent(event)
        if self.suggestions.isVisible():
            self._place_suggestions()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.setGeometry(self._geometry_for(self._island_size(self.mode)))

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self._hide_suggestions()
