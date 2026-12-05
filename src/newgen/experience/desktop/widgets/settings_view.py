"""Settings inside the notch.

    Settings                                               ✕
    ┌ gemini-3.8-flash  ● cloud online   ● Jev ─────────────┐
    │ Cloud budget  ▰▰▰▱▱▱▱▱▱▱  $0.42 / $2.00 · 21%          │
    └───────────────────────────────────────────────────────┘
    Voice input                      [●  ]
    Wake word  "Hey NewGen"          [  ●]
    Speech output                    [●  ]
    Reduced motion                   [  ●]
    Theme      [Dark][Light]    Position  [Top][Bottom]
    Monitor    [Follow cursor ▾]
    Accent     ● ● ● ● ● ●

Built from `bridge.getSettings()`; every change emits `settingChanged(key, value)`.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QApplication,
)

from .suggestions import rgba_to_qcolor
from .theme import ACCENT_SWATCHES, ACCENTS, DARK, PRIMARY, Theme, card_css, combo_css, label_css, scrollbar_css, tool_css


class Toggle(QAbstractButton):
    """Pill switch."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setFixedSize(40, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._theme = DARK
        self._accent = PRIMARY

    def set_theme(self, theme: Theme, accent: str) -> None:
        self._theme, self._accent = theme, accent
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        on = self.isChecked()
        track = QColor(self._accent) if on else rgba_to_qcolor(self._theme.fill_hover)
        if on:
            track.setAlphaF(0.85)
        p.setPen(QPen(rgba_to_qcolor(self._theme.border), 1))
        p.setBrush(track)
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        knob_x = r.right() - 17 if on else r.left() + 2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FFFFFF") if on or self._theme.name == "dark" else QColor("#475569"))
        p.drawEllipse(QRectF(knob_x, r.top() + 2, 15, 15))
        if self.hasFocus():
            ring = QColor(self._accent)
            ring.setAlphaF(0.6)
            p.setPen(QPen(ring, 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r.adjusted(-0.5, -0.5, 0.5, 0.5), r.height() / 2, r.height() / 2)
        p.end()


class Segmented(QWidget):
    """Two or more mutually exclusive options ([Dark][Light])."""

    changed = pyqtSignal(str)

    def __init__(self, options: list[tuple[str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = DARK
        self._accent = PRIMARY
        self.value = options[0][0] if options else ""
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.buttons: dict[str, QToolButton] = {}
        for value, label in options:
            b = QToolButton(self)
            b.setText(label)
            b.setCheckable(True)
            b.setFixedHeight(24)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setAccessibleName(label)
            b.clicked.connect(lambda _c=False, v=value: self.set_value(v, emit=True))
            lay.addWidget(b)
            self.buttons[value] = b
        self.set_value(self.value)

    def set_value(self, value: str, emit: bool = False) -> None:
        if value not in self.buttons:
            return
        self.value = value
        for v, b in self.buttons.items():
            b.setChecked(v == value)
        if emit:
            self.changed.emit(value)

    def set_theme(self, theme: Theme, accent: str) -> None:
        self._theme, self._accent = theme, accent
        n = len(self.buttons)
        for i, b in enumerate(self.buttons.values()):
            left = "8px" if i == 0 else "0"
            right = "8px" if i == n - 1 else "0"
            b.setStyleSheet(
                f"QToolButton{{background:{theme.fill};color:{theme.fg_dim};border:1px solid {theme.border};"
                f"border-top-left-radius:{left};border-bottom-left-radius:{left};"
                f"border-top-right-radius:{right};border-bottom-right-radius:{right};padding:0 12px;"
                f"font-size:11.5px;}}"
                f"QToolButton:checked{{background:{accent};color:#0B0E14;border-color:{accent};font-weight:600;}}"
                f"QToolButton:hover{{background:{theme.fill_hover};}}"
                f"QToolButton:checked:hover{{background:{accent};}}")


class BudgetMeter(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(8)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.pct = 0.0
        self._theme = DARK
        self._accent = PRIMARY

    def set_pct(self, pct: float) -> None:
        self.pct = max(0.0, min(1.0, pct))
        self.update()

    def set_theme(self, theme: Theme, accent: str) -> None:
        self._theme, self._accent = theme, accent
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(rgba_to_qcolor(self._theme.fill_hover))
        p.drawRoundedRect(r, 4, 4)
        colour = ACCENTS["error"] if self.pct > 0.9 else (ACCENTS["attention"] if self.pct > 0.7 else self._accent)
        p.setBrush(QColor(colour))
        if self.pct > 0:
            p.drawRoundedRect(QRectF(r.left(), r.top(), max(8.0, r.width() * self.pct), r.height()), 4, 4)
        p.end()


class Dot(QLabel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("●", parent)
        self.set_on(False)

    def set_on(self, on: bool, colour_on: str = ACCENTS["success"], colour_off: str = ACCENTS["error"]) -> None:
        self.on = on
        self.setStyleSheet(f"color:{colour_on if on else colour_off};font-size:10px;background:transparent;")


class SettingsView(QWidget):
    settingChanged = pyqtSignal(str, object)
    closed = pyqtSignal()
    openMemories = pyqtSignal()
    clearBrowserData = pyqtSignal()

    TOGGLES = [
        ("voiceEnabled", "Voice input", "Microphone button and push-to-talk"),
        ("wakeWordEnabled", "Wake word", ""),
        ("ttsEnabled", "Speech output", "NewGen reads short replies aloud"),
        ("followUp", "Follow-up listening", "After replying, listens a few seconds: no wake word needed"),
        ("voiceApprovals", "Answer by voice", "Say “yes” or “no” to approvals and questions"),
        ("reducedMotion", "Reduced motion", "No morphing, pulsing or waveform noise"),
        ("fileIndexEnabled", "Search inside files", "Documents and Desktop, kept on this PC"),
    ]

    def __init__(self, parent: QWidget | None = None, theme: Theme = DARK) -> None:
        super().__init__(parent)
        self._theme = theme
        self._accent = PRIMARY
        self.settings: dict[str, Any] = {}
        self._updating = False
        self._labels: list[tuple[QLabel, dict[str, Any]]] = []
        self.setAccessibleName("Settings")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        head = QHBoxLayout()
        self.title = self._label("Settings", 13.5, weight=600)
        self.close_btn = QToolButton(self)
        self.close_btn.setText("✕")
        self.close_btn.setToolTip("Back (Esc)")
        self.close_btn.setAccessibleName("Close settings")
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
        body = QWidget(self.scroll_area)
        self.body = body
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 6, 0)
        col.setSpacing(10)

        # Status card
        self.status_card = QFrame(body)
        self.status_card.setObjectName("card")
        sc = QVBoxLayout(self.status_card)
        sc.setContentsMargins(12, 10, 12, 10)
        sc.setSpacing(8)
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.model = self._label("—", 12.5, weight=600, mono=True)
        self.model.setAccessibleName("Model")
        self.cloud_dot = Dot(self.status_card)
        self.cloud_dot.setAccessibleName("Cloud online")
        self.cloud_text = self._label("cloud", 11, dim=True)
        self.jev_dot = Dot(self.status_card)
        self.jev_dot.setAccessibleName("Jev available")
        self.jev_text = self._label("Jev", 11, dim=True)
        row1.addWidget(self.model, 1)
        row1.addWidget(self.cloud_dot)
        row1.addWidget(self.cloud_text)
        row1.addSpacing(8)
        row1.addWidget(self.jev_dot)
        row1.addWidget(self.jev_text)
        sc.addLayout(row1)
        row2 = QHBoxLayout()
        row2.setSpacing(10)
        self.budget_label = self._label("Cloud budget", 11, dim=True)
        self.budget = BudgetMeter(self.status_card)
        self.budget.setAccessibleName("Cloud budget used")
        self.budget_text = self._label("", 11, mono=True)
        row2.addWidget(self.budget_label)
        row2.addWidget(self.budget, 1)
        row2.addWidget(self.budget_text)
        sc.addLayout(row2)
        col.addWidget(self.status_card)

        # Which model answers first (only with both a local and a cloud model)
        self.primary_row = QWidget(body)
        pr = QGridLayout(self.primary_row)
        pr.setContentsMargins(0, 0, 0, 0)
        pr.setHorizontalSpacing(12)
        self.primary_seg = Segmented([("local", "This PC"), ("cloud", "Cloud")], self.primary_row)
        self.primary_seg.changed.connect(lambda v: self._emit("agentPrimary", v))
        self.primary_sub = self._label("The other takes over automatically if it's unavailable", 10.5, dim=True)
        pr.addWidget(self._label("Answer first", 12.5, weight=500), 0, 0)
        pr.addWidget(self.primary_seg, 0, 1, Qt.AlignmentFlag.AlignLeft)
        pr.addWidget(self.primary_sub, 1, 0, 1, 2)
        pr.setColumnStretch(1, 1)
        self.primary_row.setVisible(False)
        col.addWidget(self.primary_row)

        # Toggles
        self.toggles: dict[str, Toggle] = {}
        self.toggle_subs: dict[str, QLabel] = {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        for i, (key, label, sub) in enumerate(self.TOGGLES):
            name = self._label(label, 12.5, weight=500)
            sublabel = self._label(sub, 10.5, dim=True)
            t = Toggle(body)
            t.setAccessibleName(label)
            t.toggled.connect(lambda checked, k=key: self._emit(k, bool(checked)))
            self.toggles[key] = t
            self.toggle_subs[key] = sublabel
            grid.addWidget(name, i, 0)
            grid.addWidget(sublabel, i, 1)
            grid.addWidget(t, i, 2, Qt.AlignmentFlag.AlignRight)
        grid.setColumnStretch(1, 1)
        col.addLayout(grid)

        # Voice: which Kokoro voice reads replies, and how fast
        voice = QGridLayout()
        voice.setHorizontalSpacing(12)
        voice.setVerticalSpacing(8)
        self.voice_combo = QComboBox(body)
        self.voice_combo.setAccessibleName("Voice")
        self.voice_combo.currentIndexChanged.connect(self._on_voice)
        self.speed_seg = Segmented([("0.9", "Slower"), ("1.0", "Normal"), ("1.15", "Faster")], body)
        self.speed_seg.changed.connect(lambda v: self._emit("ttsSpeed", float(v)))
        voice.addWidget(self._label("Voice", 12.5, weight=500), 0, 0)
        voice.addWidget(self.voice_combo, 0, 1)
        voice.addWidget(self._label("Speed", 12.5, weight=500), 1, 0)
        voice.addWidget(self.speed_seg, 1, 1, Qt.AlignmentFlag.AlignLeft)
        voice.setColumnStretch(1, 1)
        col.addLayout(voice)

        # Memories: what NewGen remembers about the user
        mem = QHBoxLayout()
        mem.setSpacing(12)
        mem.addWidget(self._label("Memories", 12.5, weight=500))
        mem.addWidget(self._label("What NewGen remembers about you", 10.5, dim=True), 1)
        self.memories_btn = QToolButton(body)
        self.memories_btn.setText("Review ›")
        self.memories_btn.setAccessibleName("Review memories")
        self.memories_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.memories_btn.clicked.connect(self.openMemories)
        mem.addWidget(self.memories_btn)
        col.addLayout(mem)

        # Browser: sites signed in within NewGen's own browser profile
        web = QHBoxLayout()
        web.setSpacing(12)
        web.addWidget(self._label("Browser", 12.5, weight=500))
        self.browser_sub = self._label("No saved sign-ins", 10.5, dim=True)
        web.addWidget(self.browser_sub, 1)
        self.clear_browser_btn = QToolButton(body)
        self.clear_browser_btn.setText("Sign out of all")
        self.clear_browser_btn.setAccessibleName("Sign out of all sites in NewGen's browser")
        self.clear_browser_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_browser_btn.clicked.connect(self._on_clear_browser)
        web.addWidget(self.clear_browser_btn)
        col.addLayout(web)
        self._clear_armed = False
        self._clear_timer = QTimer(self)  # owned by the view: never fires after it's gone
        self._clear_timer.setSingleShot(True)
        self._clear_timer.timeout.connect(self._disarm_clear)

        # Theme / position / monitor
        look = QGridLayout()
        look.setHorizontalSpacing(12)
        look.setVerticalSpacing(8)
        self.theme_seg = Segmented([("dark", "Dark"), ("light", "Light")], body)
        self.theme_seg.changed.connect(lambda v: self._emit("theme", v))
        self.position_seg = Segmented([("top", "Top"), ("bottom", "Bottom")], body)
        self.position_seg.changed.connect(lambda v: self._emit("position", v))
        self.monitor = QComboBox(body)
        self.monitor.setAccessibleName("Monitor")
        self.monitor.currentIndexChanged.connect(self._on_monitor)
        self.accent_row = QWidget(body)
        ar = QHBoxLayout(self.accent_row)
        ar.setContentsMargins(0, 0, 0, 0)
        ar.setSpacing(8)
        self.swatches: dict[str, QToolButton] = {}
        for colour in ACCENT_SWATCHES:
            b = QToolButton(self.accent_row)
            b.setFixedSize(22, 22)
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(colour)
            b.setAccessibleName(f"Accent {colour}")
            b.clicked.connect(lambda _c=False, c=colour: self._emit("accent", c))
            ar.addWidget(b)
            self.swatches[colour] = b
        ar.addStretch(1)
        look.addWidget(self._label("Theme", 12.5, weight=500), 0, 0)
        look.addWidget(self.theme_seg, 0, 1, Qt.AlignmentFlag.AlignLeft)
        look.addWidget(self._label("Position", 12.5, weight=500), 0, 2)
        look.addWidget(self.position_seg, 0, 3, Qt.AlignmentFlag.AlignLeft)
        look.addWidget(self._label("Monitor", 12.5, weight=500), 1, 0)
        look.addWidget(self.monitor, 1, 1, 1, 3)
        look.addWidget(self._label("Accent", 12.5, weight=500), 2, 0)
        look.addWidget(self.accent_row, 2, 1, 1, 3)
        look.setColumnStretch(1, 1)
        look.setColumnStretch(3, 1)
        col.addLayout(look)
        col.addStretch(1)
        self.scroll_area.setWidget(body)
        lay.addWidget(self.scroll_area, 1)

        self.refresh_monitors()
        self.set_theme(theme, PRIMARY)

    # ---- API

    def refresh_monitors(self) -> None:
        self._updating = True
        try:
            self.monitor.clear()
            self.monitor.addItem("Follow cursor", -1)
            app = QApplication.instance()
            for i, screen in enumerate(app.screens() if app else []):
                g = screen.geometry()
                name = screen.name() or f"Display {i + 1}"
                self.monitor.addItem(f"{name}  {g.width()}×{g.height()}", i)
        finally:
            self._updating = False

    def set_settings(self, settings: dict[str, Any]) -> None:
        self.settings = dict(settings or {})
        s = self.settings
        self._updating = True
        try:
            self.model.setText(str(s.get("model") or "—"))
            self.cloud_dot.set_on(bool(s.get("cloudOnline")))
            self.cloud_text.setText("cloud online" if s.get("cloudOnline") else "cloud offline")
            self.jev_dot.set_on(bool(s.get("jevAvailable")), colour_off=ACCENTS["paused"])
            self.jev_text.setText("Jev ready" if s.get("jevAvailable") else "Jev unavailable")
            used, limit = _num(s.get("budgetUsedUsd")), _num(s.get("budgetLimitUsd"))
            pct = _num(s.get("budgetPct"))
            if pct > 1.0:
                pct /= 100.0
            if not pct and limit:
                pct = used / limit
            self.budget.set_pct(pct)
            self.budget_text.setText(f"${used:.2f} / ${limit:.2f} · {pct * 100:.0f}%" if limit else f"${used:.2f}")
            both = str(s.get("llmMode") or "") == "both"
            self.primary_row.setVisible(both)
            if both:
                cloud = str(s.get("cloudLabel") or "Cloud")
                self.primary_seg.buttons["cloud"].setText(cloud)
                self.primary_seg.buttons["cloud"].setAccessibleName(cloud)
                self.primary_seg.set_value(str(s.get("agentPrimary") or "local"))
            for key, t in self.toggles.items():
                t.setChecked(bool(s.get(key, key not in ("reducedMotion", "fileIndexEnabled"))))
            wake = s.get("wakeWordLabel") or " ".join(
                w.capitalize() if w.islower() else w
                for w in str(s.get("wakeWord") or "").replace("_", " ").replace(".onnx", "").split()
            )
            self.toggle_subs["wakeWordEnabled"].setText(f"“{wake}”" if wake else "Say the wake phrase to start")
            stt = str(s.get("sttLabel") or "")  # where the voice is transcribed (privacy-relevant)
            self.toggle_subs["voiceEnabled"].setText(stt or "Microphone button and push-to-talk")
            self.toggle_subs["voiceEnabled"].setToolTip("Microphone button and push-to-talk")
            voices = [(str(v[0]), str(v[1])) for v in (s.get("ttsVoices") or []) if len(v) >= 2]
            current = str(s.get("ttsVoice") or "")
            self.voice_combo.clear()
            for vid, label in voices:
                self.voice_combo.addItem(label, vid)
            if current and self.voice_combo.findData(current) < 0:
                self.voice_combo.addItem(current, current)
            self.voice_combo.setCurrentIndex(max(0, self.voice_combo.findData(current)))
            self.voice_combo.setEnabled(self.voice_combo.count() > 1)
            speed = _num(s.get("ttsSpeed")) or 1.0
            self.speed_seg.set_value(min(self.speed_seg.buttons, key=lambda v: abs(float(v) - speed)))
            self.theme_seg.set_value(str(s.get("theme") or "dark"))
            self.position_seg.set_value(str(s.get("position") or "top"))
            mon = s.get("monitor", -1)
            try:
                mon = int(mon)
            except (TypeError, ValueError):
                mon = -1
            idx = self.monitor.findData(mon)
            self.monitor.setCurrentIndex(idx if idx >= 0 else 0)
            accent = str(s.get("accent") or "")
            for colour, b in self.swatches.items():
                b.setChecked(colour.lower() == accent.lower())
            sites = [str(x) for x in (s.get("browserSites") or [])]
            if sites:
                shown = ", ".join(sites[:3]) + (f" +{len(sites) - 3}" if len(sites) > 3 else "")
                self.browser_sub.setText(f"Signed in: {shown}")
                self.browser_sub.setToolTip("\n".join(sites))
            else:
                self.browser_sub.setText("No saved sign-ins")
                self.browser_sub.setToolTip("")
            self.clear_browser_btn.setEnabled(bool(sites))
            self._disarm_clear()
        finally:
            self._updating = False

    def set_theme(self, theme: Theme, accent: str) -> None:
        self._theme, self._accent = theme, accent
        for lab, spec in self._labels:
            lab.setStyleSheet(label_css(theme, **spec))
        self.close_btn.setStyleSheet(tool_css(theme))
        pill = (f"QToolButton{{background:{theme.fill};color:{theme.fg};border:1px solid {theme.border};"
                f"border-radius:8px;padding:2px 10px;font-size:11.5px;}}"
                f"QToolButton:hover{{background:{theme.fill_hover};}}"
                f"QToolButton:disabled{{color:{theme.fg_faint};}}")
        self.memories_btn.setStyleSheet(pill)
        self.clear_browser_btn.setStyleSheet(pill)
        self.status_card.setStyleSheet(card_css(theme))
        self.scroll_area.setStyleSheet("QScrollArea{background:transparent;border:none;}" + scrollbar_css(theme))
        self.body.setStyleSheet("background:transparent;")
        self.monitor.setStyleSheet(combo_css(theme))
        self.voice_combo.setStyleSheet(combo_css(theme))
        self.speed_seg.set_theme(theme, accent)
        self.primary_seg.set_theme(theme, accent)
        for t in self.toggles.values():
            t.set_theme(theme, accent)
        self.theme_seg.set_theme(theme, accent)
        self.position_seg.set_theme(theme, accent)
        self.budget.set_theme(theme, accent)
        for colour, b in self.swatches.items():
            b.setStyleSheet(
                f"QToolButton{{background:{colour};border:2px solid transparent;border-radius:11px;}}"
                f"QToolButton:checked{{border:2px solid {theme.fg};}}"
                f"QToolButton:hover{{border:2px solid {theme.fg_dim};}}")

    # ---- internals

    def _label(self, text: str, size: float = 12, dim: bool = False, mono: bool = False, weight: int = 400) -> QLabel:
        lab = QLabel(text, self)
        self._labels.append((lab, {"size": size, "dim": dim, "mono": mono, "weight": weight}))
        return lab

    def _emit(self, key: str, value: Any) -> None:
        if self._updating:
            return
        self.settings[key] = value
        if key == "accent":
            for colour, b in self.swatches.items():
                b.setChecked(colour == value)
        self.settingChanged.emit(key, value)

    def _on_clear_browser(self) -> None:
        """Two clicks: the first asks, the second (within 4 s) signs out everywhere."""
        if not self._clear_armed:
            self._clear_armed = True
            self.clear_browser_btn.setText("Click again to confirm")
            self._clear_timer.start(4000)
            return
        self._disarm_clear()
        self.browser_sub.setText("Signing out…")
        self.clearBrowserData.emit()

    def _disarm_clear(self) -> None:
        self._clear_armed = False
        self.clear_browser_btn.setText("Sign out of all")

    def _on_voice(self, index: int) -> None:
        if index < 0:
            return
        self._emit("ttsVoice", self.voice_combo.itemData(index))

    def _on_monitor(self, index: int) -> None:
        if index < 0:
            return
        self._emit("monitor", self.monitor.itemData(index))


def _num(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0
