"""The first-run setup window.

Welcome → Mode (local / cloud / both) → Cloud provider + key → Jev key → Downloads → Done.
Keys are checked before moving on; downloads run in a background thread with progress,
resume after a dropped connection, and can be cancelled.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import webbrowser
from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from newgen.config.paths import models_dir
from newgen.config.settings import Settings
from newgen.experience.desktop.widgets.theme import ACCENTS, DARK, FONT_UI, PRIMARY, combo_css
from newgen.providers.cloud.catalog import PROVIDERS, get_provider
from newgen.setup import downloads, hardware
from newgen.setup.first_run import SetupChoices, save_choices

logger = logging.getLogger(__name__)

JEV_KEY_URL = "https://console.typesafe.ai/"
T = DARK

STYLE = f"""
QDialog {{ background:#0B0E14; }}
QLabel {{ color:{T.fg}; font-family:{FONT_UI}; font-size:13px; background:transparent; }}
QLabel#title {{ font-size:22px; font-weight:600; }}
QLabel#dim {{ color:{T.fg_dim}; }}
QLabel#error {{ color:{ACCENTS['error']}; }}
QLabel#ok {{ color:{ACCENTS['success']}; }}
QFrame#card {{ background:{T.fill}; border:1px solid {T.border}; border-radius:12px; }}
QRadioButton {{ color:{T.fg}; font-family:{FONT_UI}; font-size:14px; font-weight:600; spacing:10px; }}
QRadioButton::indicator {{ width:14px; height:14px; border-radius:8px; border:2px solid {T.fg_dim}; }}
QRadioButton::indicator:checked {{ background:{PRIMARY}; border-color:{PRIMARY}; }}
QLineEdit {{ background:{T.fill}; color:{T.fg}; border:1px solid {T.border}; border-radius:8px;
            padding:7px 10px; font-family:{FONT_UI}; font-size:13px; }}
QLineEdit:focus {{ border-color:{PRIMARY}; }}
QPushButton {{ background:{T.fill}; color:{T.fg}; border:1px solid {T.border}; border-radius:9px;
              padding:8px 18px; font-family:{FONT_UI}; font-size:13px; }}
QPushButton:hover {{ background:{T.fill_hover}; }}
QPushButton:disabled {{ color:{T.fg_faint}; }}
QPushButton#primary {{ background:{PRIMARY}; color:#0B0E14; border-color:{PRIMARY}; font-weight:600; }}
QPushButton#primary:disabled {{ background:rgba(124,156,255,0.35); }}
QPushButton#link {{ border:none; background:transparent; color:{T.link}; padding:0; text-align:left; }}
QProgressBar {{ background:{T.fill}; border:none; border-radius:4px; height:8px; color:transparent; }}
QProgressBar::chunk {{ background:{PRIMARY}; border-radius:4px; }}
""" + combo_css(T)


class _Signals(QObject):
    result = pyqtSignal(object, object)            # callback, value (called on the Qt thread)
    progress = pyqtSignal(str, object, object, str)  # component id, done, total, status
    item_done = pyqtSignal(str, str)                # component id, error ("" = ok)
    all_done = pyqtSignal(bool)                     # cancelled


def _label(text: str = "", name: str = "", wrap: bool = True) -> QLabel:
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lab


def _gb(mb: int) -> str:
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb} MB"


class SetupWizard(QDialog):
    """Modal first-run setup. `finished_ok` is True once everything is saved."""

    PAGES = ("welcome", "mode", "cloud", "jev", "download", "done")

    def __init__(self, settings: Settings | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings or Settings()
        self.finished_ok = False
        self.hw = hardware.detect()
        self.cloud_ok = False
        self.jev_ok = False
        self._cancel = threading.Event()
        self._download_thread: threading.Thread | None = None
        self._failed: dict[str, str] = {}
        self._rows: dict[str, tuple[QLabel, QProgressBar, QLabel]] = {}
        self.current = "welcome"
        self._sig = _Signals()
        self._sig.result.connect(lambda cb, value: cb(value))
        self._sig.progress.connect(self._on_progress)
        self._sig.item_done.connect(self._on_item_done)
        self._sig.all_done.connect(self._on_all_done)

        self.setWindowTitle("NewGen setup")
        self.setMinimumSize(640, 560)
        self.setStyleSheet(STYLE)
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 22)
        root.setSpacing(16)
        self.stack = QStackedWidget(self)
        root.addWidget(self.stack, 1)
        nav = QHBoxLayout()
        self.step_label = _label("", "dim")
        self.back_btn = QPushButton("Back")
        self.next_btn = QPushButton("Next")
        self.next_btn.setObjectName("primary")
        self.back_btn.clicked.connect(self._back)
        self.next_btn.clicked.connect(self._next)
        nav.addWidget(self.step_label, 1)
        nav.addWidget(self.back_btn)
        nav.addWidget(self.next_btn)
        root.addLayout(nav)

        self.pages: dict[str, QWidget] = {}
        for name in self.PAGES:
            page = getattr(self, f"_page_{name}")()
            self.pages[name] = page
            self.stack.addWidget(page)
        self._go("welcome")

    # ------------------------------------------------------------------ helpers

    def _run(self, work: Callable[[], Any], done: Callable[[Any], None]) -> None:
        """Run `work` in a thread; call `done(result)` back on the Qt thread."""
        def target() -> None:
            try:
                value = work()
            except Exception as e:  # shown to the user by `done`
                value = e
            self._sig.result.emit(done, value)

        threading.Thread(target=target, daemon=True).start()

    def _page(self, title: str, subtitle: str = "") -> tuple[QWidget, QVBoxLayout]:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        lay.addWidget(_label(title, "title"))
        if subtitle:
            lay.addWidget(_label(subtitle, "dim"))
        return page, lay

    @property
    def mode(self) -> str:
        button = self.mode_group.checkedButton()
        return str(button.property("mode")) if button else "both"

    def _flow(self) -> list[str]:
        pages = ["welcome", "mode"]
        if self.mode in ("cloud", "both"):
            pages.append("cloud")
        return pages + ["jev", "download", "done"]

    def _go(self, name: str) -> None:
        self.current = name
        self.stack.setCurrentWidget(self.pages[name])
        flow = self._flow()
        self.step_label.setText(f"Step {flow.index(name) + 1} of {len(flow)}")
        self.back_btn.setVisible(name not in ("welcome", "download", "done"))
        self.next_btn.setText({"done": "Start NewGen", "jev": "Install"}.get(name, "Next"))
        if name == "download":
            self._start_downloads()
        self._update_next()

    def _update_next(self) -> None:
        ok = True
        if self.current == "cloud":
            ok = self.cloud_ok
        elif self.current == "jev":
            ok = self.jev_ok
        elif self.current == "download":
            ok = False
        self.next_btn.setEnabled(ok)

    def _back(self) -> None:
        flow = self._flow()
        i = flow.index(self.current)
        if i > 0:
            self._go(flow[i - 1])

    def _next(self) -> None:
        if self.current == "done":
            self.finished_ok = True
            self.accept()
            return
        flow = self._flow()
        self._go(flow[flow.index(self.current) + 1])

    def closeEvent(self, event: Any) -> None:
        self._cancel.set()
        super().closeEvent(event)

    def reject(self) -> None:  # Esc / the window's close button
        self._cancel.set()
        super().reject()

    # ------------------------------------------------------------------ pages

    def _page_welcome(self) -> QWidget:
        page, lay = self._page("Welcome to NewGen",
                               "NewGen is an assistant that sees and works on your PC. Setup takes a minute, "
                               "then downloads what you choose.")
        card = QFrame()
        card.setObjectName("card")
        c = QVBoxLayout(card)
        c.setContentsMargins(16, 14, 16, 14)
        c.addWidget(_label("This PC"))
        c.addWidget(_label(self.hw.summary(), "dim"))
        free = hardware.free_disk_gb(models_dir())
        c.addWidget(_label(f"{free:.0f} GB free where models are stored ({models_dir()})", "dim"))
        lay.addWidget(card)
        lay.addWidget(_label("You'll need: an internet connection, a Jev (TypeSafe) API key, and an API key "
                             "for a cloud AI provider if you want cloud answers.", "dim"))
        lay.addStretch(1)
        return page

    def _page_mode(self) -> QWidget:
        page, lay = self._page("Where should NewGen think?")
        self.mode_group = QButtonGroup(self)
        local_mb = sum(c.size_mb for c in downloads.components("local", self.hw.llama_variant))
        cloud_mb = sum(c.size_mb for c in downloads.components("cloud", self.hw.llama_variant))
        options = [
            ("local", "On this PC only", f"Private and free; works offline. Downloads about {_gb(local_mb)}. "
             + ("Runs on your NVIDIA graphics card." if self.hw.cuda_ok else "Runs on the CPU, so answers are slower.")),
            ("cloud", "Cloud only", f"Fast answers from a provider you choose (needs its API key). "
             f"Downloads about {_gb(cloud_mb)} of voice models."),
            ("both", "Both (recommended)", f"Use one first and switch to the other automatically when it's "
             f"unavailable. Downloads about {_gb(local_mb)}."),
        ]
        for mode, title, detail in options:
            card = QFrame()
            card.setObjectName("card")
            c = QVBoxLayout(card)
            c.setContentsMargins(16, 12, 16, 12)
            radio = QRadioButton(title)
            radio.setProperty("mode", mode)
            self.mode_group.addButton(radio)
            c.addWidget(radio)
            c.addWidget(_label(detail, "dim"))
            if mode == "both":
                row = QHBoxLayout()
                row.addWidget(_label("Answer first with:", "dim", wrap=False))
                self.primary_combo = QComboBox()
                self.primary_combo.addItem("This PC (cloud as backup)", "local")
                self.primary_combo.addItem("The cloud (this PC as backup)", "cloud")
                row.addWidget(self.primary_combo)
                row.addStretch(1)
                c.addLayout(row)
            lay.addWidget(card)
        default = self.settings.llm_mode if self.settings.llm_mode in ("local", "cloud", "both") else "both"
        for b in self.mode_group.buttons():
            b.setChecked(b.property("mode") == default)
        idx = self.primary_combo.findData(self.settings.agent_primary)
        self.primary_combo.setCurrentIndex(max(0, idx))
        self.mode_group.buttonClicked.connect(lambda _b: self._on_mode())
        self.mode_warning = _label("", "error")
        lay.addWidget(self.mode_warning)
        lay.addStretch(1)
        self._on_mode()
        return page

    def _on_mode(self) -> None:
        self.primary_combo.setEnabled(self.mode == "both")
        need_mb = sum(c.size_mb for c in downloads.pending(self.mode, self.hw.llama_variant))
        free_mb = hardware.free_disk_gb(models_dir()) * 1024
        warn = []
        if need_mb and free_mb and need_mb * 1.2 > free_mb:
            warn.append(f"Not enough disk space: needs about {_gb(need_mb)}, {_gb(int(free_mb))} free.")
        if self.mode != "cloud" and self.hw.ram_gb and self.hw.ram_gb < 8:
            warn.append("This PC has under 8 GB of RAM: the local model may be very slow.")
        self.mode_warning.setText(" ".join(warn))
        if hasattr(self, "step_label") and hasattr(self, "current"):
            flow = self._flow()
            self.step_label.setText(f"Step {flow.index(self.current) + 1} of {len(flow)}")

    def _page_cloud(self) -> QWidget:
        page, lay = self._page("Cloud AI provider", "Pick one provider and paste its API key. "
                                                    "You can run setup again later to change it.")
        self.provider_combo = QComboBox()
        for p in PROVIDERS.values():
            self.provider_combo.addItem(p.label, p.id)
        idx = self.provider_combo.findData(self.settings.cloud_provider or "gemini")
        self.provider_combo.setCurrentIndex(max(0, idx))
        self.provider_combo.currentIndexChanged.connect(lambda _i: self._on_provider())
        lay.addWidget(self.provider_combo)
        self.key_link = QPushButton("")
        self.key_link.setObjectName("link")
        self.key_link.setCursor(Qt.CursorShape.PointingHandCursor)
        self.key_link.clicked.connect(self._open_key_page)
        lay.addWidget(self.key_link)
        self.base_url_edit = QLineEdit()
        self.base_url_edit.setPlaceholderText("Server URL, e.g. http://localhost:11434/v1")
        self.base_url_edit.setText(self.settings.cloud_base_url)
        lay.addWidget(self.base_url_edit)
        key_row = QHBoxLayout()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.textChanged.connect(lambda _t: self._invalidate_cloud())
        self.base_url_edit.textChanged.connect(lambda _t: self._invalidate_cloud())
        self.check_btn = QPushButton("Check key")
        self.check_btn.clicked.connect(self._check_cloud)
        key_row.addWidget(self.key_edit, 1)
        key_row.addWidget(self.check_btn)
        lay.addLayout(key_row)
        self.cloud_status = _label("", "dim")
        lay.addWidget(self.cloud_status)
        model_row = QHBoxLayout()
        model_row.addWidget(_label("Model", wrap=False))
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setEnabled(False)
        model_row.addWidget(self.model_combo, 1)
        lay.addLayout(model_row)
        lay.addStretch(1)
        self._on_provider()
        return page

    def _provider(self) -> Any:
        return get_provider(str(self.provider_combo.currentData()))

    def _on_provider(self) -> None:
        p = self._provider()
        self.key_link.setText(f"Get a {p.label.split(' (')[0]} API key ↗" if p.key_url else "")
        self.key_link.setVisible(bool(p.key_url))
        self.base_url_edit.setVisible(p.needs_base_url)
        self.key_edit.setPlaceholderText(p.key_hint or "API key")
        self._invalidate_cloud()

    def _open_key_page(self) -> None:
        p = self._provider()
        if p.key_url:
            webbrowser.open(p.key_url)

    def _invalidate_cloud(self) -> None:
        self.cloud_ok = False
        self.model_combo.clear()
        self.model_combo.setEnabled(False)
        self.cloud_status.setObjectName("dim")
        self.cloud_status.setText("Paste the key, then press Check key.")
        self.cloud_status.setStyleSheet("")
        self._update_next()

    def _check_cloud(self) -> None:
        from newgen.providers.cloud.factory import check_cloud_key

        p, key, url = self._provider(), self.key_edit.text().strip(), self.base_url_edit.text().strip()
        self.check_btn.setEnabled(False)
        self._status(self.cloud_status, "Checking…", "dim")
        self._run(lambda: asyncio.run(check_cloud_key(p.id, key, url)), self._on_cloud_checked)

    def _on_cloud_checked(self, result: Any) -> None:
        self.check_btn.setEnabled(True)
        if isinstance(result, Exception):
            self._status(self.cloud_status, f"Could not check the key: {result}", "error")
            return
        if not result.ok:
            self._status(self.cloud_status, result.message, "error")
            return
        self.cloud_ok = True
        self.model_combo.clear()
        for m in result.models:
            self.model_combo.addItem(m)
        current = self.settings.cloud_model if self.settings.cloud_provider == self._provider().id else ""
        choice = current if current in result.models else result.suggested
        if choice:
            if self.model_combo.findText(choice) < 0:
                self.model_combo.insertItem(0, choice)
            self.model_combo.setCurrentText(choice)
        self.model_combo.setEnabled(True)
        self._status(self.cloud_status, result.message, "ok")
        self._update_next()

    def _page_jev(self) -> QWidget:
        page, lay = self._page("Jev decision engine",
                               "NewGen uses TypeSafe's Jev model to make safe decisions about actions. "
                               "A Jev API key is required.")
        link = QPushButton("Get a Jev (TypeSafe) API key ↗")
        link.setObjectName("link")
        link.setCursor(Qt.CursorShape.PointingHandCursor)
        link.clicked.connect(lambda: webbrowser.open(JEV_KEY_URL))
        lay.addWidget(link)
        row = QHBoxLayout()
        self.jev_edit = QLineEdit()
        self.jev_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.jev_edit.setPlaceholderText("TypeSafe API key")
        self.jev_edit.textChanged.connect(lambda _t: self._invalidate_jev())
        self.jev_check_btn = QPushButton("Check key")
        self.jev_check_btn.clicked.connect(self._check_jev)
        row.addWidget(self.jev_edit, 1)
        row.addWidget(self.jev_check_btn)
        lay.addLayout(row)
        self.jev_status = _label("Paste the key, then press Check key.", "dim")
        lay.addWidget(self.jev_status)
        lay.addStretch(1)
        return page

    def _invalidate_jev(self) -> None:
        self.jev_ok = False
        self._status(self.jev_status, "Paste the key, then press Check key.", "dim")
        self._update_next()

    def _check_jev(self) -> None:
        from newgen.providers.cloud.factory import check_jev_key

        key = self.jev_edit.text().strip()
        self.jev_check_btn.setEnabled(False)
        self._status(self.jev_status, "Checking…", "dim")
        self._run(lambda: asyncio.run(check_jev_key(key)), self._on_jev_checked)

    def _on_jev_checked(self, result: Any) -> None:
        self.jev_check_btn.setEnabled(True)
        if isinstance(result, Exception):
            self._status(self.jev_status, f"Could not check the key: {result}", "error")
            return
        if result.ok:
            self.jev_ok = True
            self._status(self.jev_status, result.message, "ok")
        elif not result.reachable and self.jev_edit.text().strip():
            # No connection to Jev right now: the key is kept and checked again at start-up
            self.jev_ok = True
            self._status(self.jev_status, result.message + " You can continue; NewGen will use the key "
                                                           "once Jev is reachable.", "error")
        else:
            self._status(self.jev_status, result.message, "error")
        self._update_next()

    def _page_download(self) -> QWidget:
        page, lay = self._page("Installing", "Downloading what NewGen needs. You can keep using your PC; "
                                             "if the connection drops, it continues where it stopped.")
        self.rows_box = QVBoxLayout()
        self.rows_box.setSpacing(10)
        lay.addLayout(self.rows_box)
        self.download_status = _label("", "dim")
        lay.addWidget(self.download_status)
        btns = QHBoxLayout()
        self.retry_btn = QPushButton("Retry")
        self.retry_btn.clicked.connect(self._start_downloads)
        self.skip_btn = QPushButton("Finish without it")
        self.skip_btn.clicked.connect(self._finish)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self._cancel_downloads)
        for b in (self.retry_btn, self.skip_btn, self.cancel_btn):
            btns.addWidget(b)
        btns.addStretch(1)
        lay.addLayout(btns)
        lay.addStretch(1)
        return page

    def _page_done(self) -> QWidget:
        page, lay = self._page("NewGen is ready")
        self.done_text = _label("", "dim")
        lay.addWidget(self.done_text)
        lay.addWidget(_label("Press Alt+Space (or click the bar at the top of the screen) to ask NewGen "
                             "something. Run “NewGen setup” from the Start menu to change these choices later."))
        lay.addStretch(1)
        return page

    # ------------------------------------------------------------------ downloads

    def _status(self, label: QLabel, text: str, kind: str) -> None:
        label.setText(text)
        colour = {"ok": ACCENTS["success"], "error": ACCENTS["error"]}.get(kind, T.fg_dim)
        label.setStyleSheet(f"color:{colour};")

    def _start_downloads(self) -> None:
        if self._download_thread is not None and self._download_thread.is_alive():
            return
        self._cancel.clear()
        self._failed.clear()
        items = downloads.components(self.mode, self.hw.llama_variant)
        while self.rows_box.count():
            item = self.rows_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._rows.clear()
        for comp in items:
            card = QFrame()
            card.setObjectName("card")
            c = QHBoxLayout(card)
            c.setContentsMargins(14, 8, 14, 8)
            c.setSpacing(12)
            name = _label(comp.label, wrap=False)
            state = _label("Waiting", "dim", wrap=False)
            state.setFixedWidth(130)
            state.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setFixedSize(150, 8)
            c.addWidget(name, 1)
            c.addWidget(bar)
            c.addWidget(state)
            self.rows_box.addWidget(card)
            self._rows[comp.id] = (name, bar, state)
        self.retry_btn.setVisible(False)
        self.skip_btn.setVisible(False)
        self.cancel_btn.setVisible(True)
        self._status(self.download_status, "", "dim")
        self._download_thread = threading.Thread(target=self._download_all, args=(items,), daemon=True)
        self._download_thread.start()

    def _download_all(self, items: list[downloads.Component]) -> None:
        for comp in items:
            if self._cancel.is_set():
                break
            if comp.installed():
                self._sig.item_done.emit(comp.id, "")
                continue
            try:
                comp.install(lambda d, t, s, cid=comp.id: self._sig.progress.emit(cid, d, t, s), self._cancel)
                self._sig.item_done.emit(comp.id, "")
            except downloads.Cancelled:
                break
            except Exception as e:
                logger.exception("Installing %s failed", comp.id)
                self._sig.item_done.emit(comp.id, str(e) or type(e).__name__)
        self._sig.all_done.emit(self._cancel.is_set())

    def _on_progress(self, cid: str, done: Any, total: Any, status: str) -> None:
        row = self._rows.get(cid)
        if row is None:
            return
        _name, bar, state = row
        done, total = int(done or 0), int(total or 0)
        if total:
            bar.setRange(0, 1000)
            bar.setValue(int(1000 * done / total))
            digits = 1 if total < 10 * 1024**2 else 0
            text = f"{done / 1024**2:,.{digits}f} / {total / 1024**2:,.{digits}f} MB"
        else:
            bar.setRange(0, 0)  # busy
            text = "Working…"
        state.setText(status or text)

    def _on_item_done(self, cid: str, error: str) -> None:
        row = self._rows.get(cid)
        if row is None:
            return
        _name, bar, state = row
        bar.setRange(0, 1000)
        if error:
            self._failed[cid] = error
            bar.setValue(0)
            self._status(state, "Failed", "error")
            state.setToolTip(error)
        else:
            bar.setValue(1000)
            self._status(state, "Done", "ok")

    def _critical_failed(self) -> bool:
        """The local model is the only way to answer in local mode: it can't be skipped."""
        return self.mode == "local" and bool({"llama_server", "chat_model"} & set(self._failed))

    def _on_all_done(self, cancelled: bool) -> None:
        self.cancel_btn.setVisible(False)
        if cancelled:
            self._status(self.download_status, "Stopped. Press Retry to continue where it left off.", "error")
            self.retry_btn.setVisible(True)
            return
        if self._failed:
            first = next(iter(self._failed.values()))
            self._status(self.download_status, f"Some downloads failed ({first[:160]}). Check your internet "
                                               "connection and press Retry.", "error")
            self.retry_btn.setVisible(True)
            self.skip_btn.setVisible(not self._critical_failed())
            return
        self._finish()

    def _cancel_downloads(self) -> None:
        self._cancel.set()
        self._status(self.download_status, "Stopping…", "dim")

    def _finish(self) -> None:
        provider = self._provider() if self.mode != "local" else None
        choices = SetupChoices(
            mode=self.mode,
            provider=provider.id if provider else "",
            api_key=self.key_edit.text().strip() if provider else "",
            model=self.model_combo.currentText().strip() if provider else "",
            base_url=self.base_url_edit.text().strip() if provider and provider.needs_base_url else "",
            jev_key=self.jev_edit.text().strip(),
            primary=str(self.primary_combo.currentData() or "local"),
            gpu_layers=self.hw.gpu_layers,
        )
        try:
            save_choices(choices)
        except Exception as e:
            logger.exception("Saving setup failed")
            self._status(self.download_status, f"Could not save the settings: {e}", "error")
            self.retry_btn.setVisible(True)
            return
        where = {"local": "on this PC", "cloud": f"with {provider.label if provider else 'the cloud'}",
                 "both": f"on this PC and {provider.label if provider else 'the cloud'}"}[self.mode]
        missing = f" Skipped: {', '.join(self._failed)}." if self._failed else ""
        self.done_text.setText(f"NewGen will answer {where}.{missing}")
        self.finished_ok = True  # everything is saved: closing the window from here still starts NewGen
        self._go("done")
