"""Result cards: what a task produced, as glassy cards the user can act on.

One card per `resultCard(json)` from the bridge:
    {kind: file|command|web|code|search|text, title, body, data, actions:[{label, action}]}

Cards accumulate in `ResultCardList` for the current task and are cleared when the
next command is submitted. Buttons emit `actionTriggered(str)` with the action string
the bridge understands (`open:<path>`, `reveal:<path>`, `undo:<task_id>`); copying is
done locally with the clipboard and never reaches the bridge.
"""

from __future__ import annotations

import html
import os
import re
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .theme import (
    ACCENTS,
    DARK,
    FONT_MONO,
    PRIMARY,
    Theme,
    badge_css,
    button_css,
    card_css,
    code_css,
    label_css,
    scrollbar_css,
    tool_css,
)

# ----------------------------------------------------------------------------- syntax colouring

_KEYWORDS = {
    "python": r"\b(?:def|class|return|if|elif|else|for|while|in|not|and|or|import|from|as|with|try|except|"
              r"finally|raise|lambda|yield|pass|break|continue|None|True|False|async|await|global|nonlocal|is|del)\b",
    "js": r"\b(?:function|return|if|else|for|while|const|let|var|new|class|extends|import|export|from|default|"
          r"async|await|try|catch|finally|throw|typeof|instanceof|null|undefined|true|false|this|switch|case|break)\b",
    "bash": r"\b(?:if|then|else|elif|fi|for|do|done|while|case|esac|in|function|export|local|return|echo|cd|ls|"
            r"rm|mv|cp|mkdir|cat|grep|sudo|pip|python|npm|git|set)\b",
    "json": r"\b(?:true|false|null)\b",
}
_LANG_ALIASES = {"py": "python", "python3": "python", "javascript": "js", "ts": "js", "typescript": "js",
                 "sh": "bash", "shell": "bash", "powershell": "bash", "ps1": "bash", "zsh": "bash",
                 "cmd": "bash", "bat": "bash"}

_TOKEN_COLOURS = {
    "comment": "#6B7A90",
    "string": "#9ECE6A",
    "number": "#FF9E64",
    "keyword": "#7DCFFF",
    "key": "#BB9AF7",
    "func": "#E0AF68",
}


def highlight(code: str, language: str = "") -> str:
    """Return HTML with basic colouring for python/js/json/bash (plain escaped text otherwise)."""
    lang = _LANG_ALIASES.get((language or "").lower(), (language or "").lower())
    if lang not in _KEYWORDS:
        return "<pre>" + html.escape(code) + "</pre>"
    patterns = []
    if lang == "python":
        patterns.append(r"(?P<comment>#[^\n]*)")
    elif lang == "js":
        patterns.append(r"(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)")
    elif lang == "bash":
        patterns.append(r"(?P<comment>(?:^|(?<=\s))#[^\n]*)")
    if lang == "json":
        patterns.append(r"(?P<key>\"(?:[^\"\\]|\\.)*\")(?=\s*:)")
    patterns.append(r"(?P<string>\"(?:[^\"\\\n]|\\.)*\"|'(?:[^'\\\n]|\\.)*'|`(?:[^`\\]|\\.)*`)")
    patterns.append(r"(?P<number>\b\d+(?:\.\d+)?\b)")
    patterns.append("(?P<keyword>" + _KEYWORDS[lang] + ")")
    if lang in ("python", "js"):
        patterns.append(r"(?P<func>\b[A-Za-z_]\w*(?=\s*\())")
    rx = re.compile("|".join(patterns), re.MULTILINE)

    out, pos = [], 0
    for m in rx.finditer(code):
        out.append(html.escape(code[pos:m.start()]))
        kind = m.lastgroup or "string"
        out.append(f'<span style="color:{_TOKEN_COLOURS[kind]}">{html.escape(m.group(0))}</span>')
        pos = m.end()
    out.append(html.escape(code[pos:]))
    return "<pre>" + "".join(out) + "</pre>"


# ----------------------------------------------------------------------------- helpers


def _human_size(size: Any) -> str:
    try:
        n = float(size)
    except (TypeError, ValueError):
        return str(size or "")
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def _file_icon(name: str) -> str:
    ext = os.path.splitext(name or "")[1].lower()
    return {
        ".py": "🐍", ".js": "📜", ".ts": "📜", ".json": "{ }", ".md": "📝", ".txt": "📝", ".csv": "📊",
        ".xlsx": "📊", ".png": "🖼", ".jpg": "🖼", ".jpeg": "🖼", ".gif": "🖼", ".pdf": "📕", ".zip": "🗜",
        ".exe": "⚙", ".docx": "📄", ".pptx": "📊",
    }.get(ext, "📁" if not ext else "📄")


def copy_to_clipboard(text: str) -> None:
    app = QApplication.instance()
    if app is not None:
        QApplication.clipboard().setText(text or "")


# ----------------------------------------------------------------------------- cards


class BaseCard(QFrame):
    """Glassy rounded card: icon · title · subtitle, an optional body, and a row of small buttons."""

    actionTriggered = pyqtSignal(str)

    kind = "text"

    def __init__(self, card: dict[str, Any], theme: Theme, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.card = card
        self.data: dict[str, Any] = card.get("data") if isinstance(card.get("data"), dict) else {}
        self._theme = theme
        self._buttons: list[QPushButton] = []
        self._accent: str | None = None
        self._labels: list[tuple[QLabel, dict[str, Any]]] = []
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(12, 10, 12, 10)
        self._lay.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(10)
        self.icon = QLabel("", self)
        self.icon.setFixedSize(30, 30)
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text_col = QVBoxLayout()
        text_col.setSpacing(1)
        self.title = self._label("", 12.5, weight=600)
        self.subtitle = self._label("", 11, dim=True)
        text_col.addWidget(self.title)
        text_col.addWidget(self.subtitle)
        head.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        head.addLayout(text_col, 1)
        self.badge = QLabel("", self)
        self.badge.setFixedHeight(20)
        self.badge.hide()
        head.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignTop)
        self._lay.addLayout(head)

        self.body_box = QVBoxLayout()
        self.body_box.setSpacing(6)
        self._lay.addLayout(self.body_box)

        self.buttons_row = QHBoxLayout()
        self.buttons_row.setSpacing(6)
        self.buttons_row.addStretch(1)
        self._lay.addLayout(self.buttons_row)

        self.build()
        for spec in card.get("actions") or []:  # extra actions from the bridge
            if isinstance(spec, dict) and spec.get("action") and not self.has_action(spec["action"]):
                self.add_button(str(spec.get("label") or spec["action"]), spec["action"])
        self.set_theme(theme)

    # ---- building blocks

    def build(self) -> None:  # overridden per kind
        self.set_head("📄", self.card.get("title") or "Result", "")
        body = self.card.get("body") or ""
        if body:
            self.add_text(body)

    def _label(self, text: str, size: float = 12, dim: bool = False, mono: bool = False, weight: int = 400,
               wrap: bool = False, faint: bool = False) -> QLabel:
        lab = QLabel(text, self)
        lab.setWordWrap(wrap)
        lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lab.setSizePolicy(QSizePolicy.Policy.Ignored if not wrap else QSizePolicy.Policy.Expanding,
                          QSizePolicy.Policy.Preferred)
        self._labels.append((lab, {"size": size, "dim": dim, "mono": mono, "weight": weight, "faint": faint}))
        return lab

    def set_head(self, icon: str, title: str, subtitle: str, accent: str | None = None) -> None:
        self.icon.setText(icon)
        self.title.setText(title)
        self.title.setToolTip(title)
        self.subtitle.setText(subtitle)
        self.subtitle.setToolTip(subtitle)
        self.subtitle.setVisible(bool(subtitle))
        self._accent = accent

    def set_badge(self, text: str, colour: str) -> None:
        self.badge.setText(text)
        self.badge.setStyleSheet(badge_css(colour))
        self.badge.setVisible(bool(text))

    def add_text(self, text: str, mono: bool = False) -> QLabel:
        lab = self._label(text, 12, mono=mono, wrap=True)
        self.body_box.addWidget(lab)
        return lab

    def add_code_box(self, text: str, terminal: bool = False, max_h: int = 120, rich_html: str | None = None):
        if rich_html is not None:
            box: QTextEdit | QPlainTextEdit = QTextEdit(self)
            box.document().setDefaultStyleSheet(f"pre{{font-family:{FONT_MONO};margin:0;}}")
            box.setHtml(rich_html)
        else:
            box = QPlainTextEdit(self)
            box.setPlainText(text)
        box.setReadOnly(True)
        box.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        box.setProperty("terminal", terminal)
        box.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        lines = max(1, min(6, text.count("\n") + 1))
        box.setFixedHeight(min(max_h, lines * 17 + 16))
        self.body_box.addWidget(box)
        return box

    def add_button(self, label: str, action: str, primary: bool = False) -> QPushButton:
        btn = QPushButton(label, self)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFixedHeight(24)
        btn.setProperty("action", action)
        btn.setProperty("primary", primary)
        btn.setAccessibleName(f"{label} ({self.title.text()})")
        btn.clicked.connect(self._on_button)
        self.buttons_row.insertWidget(self.buttons_row.count() - 1, btn)
        self._buttons.append(btn)
        return btn

    def has_action(self, action: str) -> bool:
        return any(b.property("action") == action for b in self._buttons)

    def button(self, label: str) -> QPushButton | None:
        return next((b for b in self._buttons if b.text() == label), None)

    def _on_button(self) -> None:
        btn = self.sender()
        action = btn.property("action") if btn is not None else ""
        if not action:
            return
        if action.startswith("copy:"):
            copy_to_clipboard(action[5:])
            self._flash_copied(btn)
            return
        if action == "copy":
            copy_to_clipboard(self.copy_text())
            self._flash_copied(btn)
            return
        self.actionTriggered.emit(action)

    def copy_text(self) -> str:
        return self.card.get("body") or ""

    def _flash_copied(self, btn: QPushButton) -> None:
        if btn.text() != "Copied":
            old = btn.text()
            btn.setText("Copied")
            from PyQt6.QtCore import QTimer

            # The timer is the button's child: if the card is removed first (e.g. a new
            # command clears the cards), the timer dies with it instead of touching a
            # deleted button, which made PyQt abort the whole app.
            timer = QTimer(btn)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda: btn.setText(old))
            timer.start(1200)

    # ---- theming

    def set_theme(self, theme: Theme) -> None:
        self._theme = theme
        self.setStyleSheet(card_css(theme, self._accent))
        self.icon.setStyleSheet(
            f"QLabel{{background:{theme.fill_hover};border-radius:8px;font-size:14px;color:{theme.fg};}}")
        for lab, spec in self._labels:
            lab.setStyleSheet(label_css(theme, **spec))
        for btn in self._buttons:
            btn.setStyleSheet(button_css(theme, PRIMARY, bool(btn.property("primary")), small=True, radius=8))
        for box in self.findChildren((QPlainTextEdit, QTextEdit)):
            box.setStyleSheet(code_css(theme, terminal=bool(box.property("terminal"))))


class FileCard(BaseCard):
    kind = "file"

    def build(self) -> None:
        d = self.data
        path = str(d.get("path") or self.card.get("title") or "")
        name = str(d.get("name") or os.path.basename(path) or path or "file")
        folder = str(d.get("folder") or os.path.dirname(path) or "")
        size = _human_size(d.get("size")) if d.get("size") not in (None, "") else ""
        verb = str(d.get("verb") or "")
        sub = " · ".join(x for x in (verb.capitalize() if verb else "", size, folder) if x)
        self.set_head(_file_icon(name), name, sub, ACCENTS["success"])
        body = self.card.get("body") or ""
        if body and body != path and body != name:
            self.add_text(body)
        if path:
            self.add_button("Open", f"open:{path}", primary=True)
            self.add_button("Show in folder", f"reveal:{path}")
        if d.get("undoable") and d.get("task_id"):
            self.add_button("Undo", f"undo:{d['task_id']}")


class CommandCard(BaseCard):
    kind = "command"

    def build(self) -> None:
        d = self.data
        command = str(d.get("command") or self.card.get("title") or "")
        output = str(d.get("output") if d.get("output") is not None else self.card.get("body") or "")
        self._output = output
        code = d.get("exit_code", d.get("exitCode"))
        ok = code in (0, "0", None)
        self.set_head("❯", command or "Command", d.get("cwd") or "", ACCENTS["success"] if ok else ACCENTS["error"])
        self.title.setStyleSheet("")
        self._labels[0] = (self.title, {"size": 12, "mono": True, "weight": 600})
        if code is not None:
            self.set_badge(f"exit {code}", ACCENTS["success"] if ok else ACCENTS["error"])
        if output.strip():
            self.add_code_box(output, terminal=True, max_h=140)
        self.add_button("Copy", "copy")

    def copy_text(self) -> str:
        return self._output


class WebCard(BaseCard):
    kind = "web"

    def build(self) -> None:
        d = self.data
        url = str(d.get("url") or self.card.get("body") or "")
        title = str(d.get("title") or self.card.get("title") or url or "Page")
        self.set_head("🌐", title, url, ACCENTS["thinking"])
        if url:
            self.add_button("Open", f"open:{url}", primary=True)


class CodeCard(BaseCard):
    kind = "code"

    def build(self) -> None:
        d = self.data
        lang = str(d.get("language") or d.get("lang") or "")
        code = str(d.get("code") if d.get("code") is not None else self.card.get("body") or "")
        self._code = code
        self.set_head("{ }", self.card.get("title") or "Snippet", d.get("path") or "", ACCENTS["thinking"])
        if lang:
            self.set_badge(lang.upper(), ACCENTS["thinking"])
        self.add_code_box(code, max_h=180, rich_html=highlight(code, lang))
        self.add_button("Copy", "copy")

    def copy_text(self) -> str:
        return self._code


class SearchCard(BaseCard):
    kind = "search"
    MAX_HITS = 8

    def build(self) -> None:
        d = self.data
        hits = [h for h in (d.get("hits") or d.get("results") or []) if isinstance(h, dict)]
        query = d.get("query") or self.card.get("title") or "Search"
        self.set_head("🔍", str(query), f"{len(hits)} result{'s' if len(hits) != 1 else ''}", ACCENTS["executing"])
        self.rows: list[QWidget] = []
        for hit in hits[: self.MAX_HITS]:
            row = QWidget(self)
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(8)
            path = str(hit.get("path") or "")
            name = str(hit.get("name") or os.path.basename(path) or path)
            folder = str(hit.get("folder") or os.path.dirname(path) or "")
            icon = self._label(_file_icon(name), 12)
            icon.setFixedWidth(22)
            icon.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
            name_lab = self._label(name, 12, weight=500)
            name_lab.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            name_lab.setToolTip(path)
            folder_lab = self._label(folder, 10.5, dim=True)
            folder_lab.setToolTip(folder)
            when = self._label(str(hit.get("modified") or ""), 10.5, faint=True)
            when.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            rl.addWidget(icon)
            rl.addWidget(name_lab, 3)
            rl.addWidget(folder_lab, 4)
            rl.addWidget(when)
            for label, act in (("Open", f"open:{path}"), ("Reveal", f"reveal:{path}")):
                b = QToolButton(row)
                b.setText(label)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.setProperty("action", act)
                b.setAccessibleName(f"{label} {name}")
                b.clicked.connect(self._on_hit_button)
                rl.addWidget(b)
            self.body_box.addWidget(row)
            self.rows.append(row)
        if len(hits) > self.MAX_HITS:
            self.add_text(f"… and {len(hits) - self.MAX_HITS} more")

    def _on_hit_button(self) -> None:
        btn = self.sender()
        action = btn.property("action") if btn is not None else ""
        if action:
            self.actionTriggered.emit(action)

    def set_theme(self, theme: Theme) -> None:
        super().set_theme(theme)
        for b in self.findChildren(QToolButton):
            b.setStyleSheet(tool_css(theme, 11) + f"QToolButton{{border:1px solid {theme.border};padding:1px 6px;}}")


class TextCard(BaseCard):
    kind = "text"

    def build(self) -> None:
        self.set_head("💬", self.card.get("title") or "Note", "")
        body = self.card.get("body") or ""
        if body:
            self.add_text(body)
        if body:
            self.add_button("Copy", "copy")


CARD_TYPES: dict[str, type[BaseCard]] = {
    "file": FileCard,
    "command": CommandCard,
    "web": WebCard,
    "code": CodeCard,
    "search": SearchCard,
    "text": TextCard,
}


def make_card(card: dict[str, Any], theme: Theme = DARK, parent: QWidget | None = None) -> BaseCard:
    cls = CARD_TYPES.get(str(card.get("kind") or "text").lower(), TextCard)
    return cls(card, theme, parent)


# ----------------------------------------------------------------------------- list


class ResultCardList(QWidget):
    """Collapsible vertical list of cards for the current task."""

    actionTriggered = pyqtSignal(str)
    changed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None, theme: Theme = DARK) -> None:
        super().__init__(parent)
        self._theme = theme
        self.cards: list[BaseCard] = []
        self._collapsed = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.toggle = QToolButton(self)
        self.toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle.setAccessibleName("Show or hide results")
        self.toggle.clicked.connect(lambda: self.set_collapsed(not self._collapsed))
        lay.addWidget(self.toggle, 0, Qt.AlignmentFlag.AlignLeft)

        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.container = QWidget(self.scroll_area)
        self._list = QVBoxLayout(self.container)
        self._list.setContentsMargins(0, 0, 4, 0)
        self._list.setSpacing(6)
        self._list.addStretch(1)
        self.scroll_area.setWidget(self.container)
        lay.addWidget(self.scroll_area, 1)
        self.set_theme(theme)
        self._refresh_toggle()

    # ---- API

    @property
    def count(self) -> int:
        return len(self.cards)

    @property
    def collapsed(self) -> bool:
        return self._collapsed

    def add_card(self, card: dict[str, Any]) -> BaseCard:
        widget = make_card(card, self._theme, self.container)
        widget.actionTriggered.connect(self.actionTriggered)
        self._list.insertWidget(self._list.count() - 1, widget)
        self.cards.append(widget)
        self._refresh_toggle()
        self.changed.emit()
        return widget

    def clear(self) -> None:
        for w in self.cards:
            self._list.removeWidget(w)
            w.setParent(None)
            w.deleteLater()
        self.cards = []
        self._refresh_toggle()
        self.changed.emit()

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = bool(collapsed)
        self.scroll_area.setVisible(not self._collapsed)
        self._refresh_toggle()
        self.changed.emit()

    def content_height(self) -> int:
        """Height needed to show every card without scrolling (toggle row included)."""
        if not self.cards:
            return 0
        if self._collapsed:  # just the "▸ RESULTS (n)" row: don't reserve room for hidden cards
            return self.toggle.sizeHint().height() + 4
        cards_h = sum(c.sizeHint().height() for c in self.cards) + 6 * (len(self.cards) - 1)
        return self.toggle.sizeHint().height() + 4 + cards_h + 4

    def summary(self) -> str:
        """'1 file created · 1 command' for the strip."""
        counts: dict[str, int] = {}
        verbs: dict[str, str] = {}
        hits = 0
        for c in self.cards:
            counts[c.kind] = counts.get(c.kind, 0) + 1
            if c.kind == "file":
                verbs.setdefault("file", str(c.data.get("verb") or "created"))
            if c.kind == "search":
                hits += len(c.data.get("hits") or c.data.get("results") or [])
        parts = []
        nouns = {"file": ("file", "files"), "command": ("command", "commands"), "web": ("page", "pages"),
                 "code": ("snippet", "snippets"), "search": ("search", "searches"), "text": ("note", "notes")}
        for kind in ("file", "command", "web", "code", "search", "text"):
            n = counts.get(kind, 0)
            if not n:
                continue
            noun = nouns[kind][0 if n == 1 else 1]
            if kind == "file":
                parts.append(f"{n} {noun} {verbs['file']}")
            elif kind == "search":
                parts.append(f"{hits} result{'s' if hits != 1 else ''}")
            else:
                parts.append(f"{n} {noun}")
        return " · ".join(parts)

    def set_theme(self, theme: Theme) -> None:
        self._theme = theme
        self.toggle.setStyleSheet(tool_css(theme, 11) + "QToolButton{font-weight:600;letter-spacing:0.4px;}")
        self.scroll_area.setStyleSheet("QScrollArea{background:transparent;border:none;}" + scrollbar_css(theme))
        self.container.setStyleSheet("background:transparent;")
        for c in self.cards:
            c.set_theme(theme)

    # ---- internals

    def _refresh_toggle(self) -> None:
        n = len(self.cards)
        arrow = "▸" if self._collapsed else "▾"
        self.toggle.setText(f"{arrow}  RESULTS ({n})")
        self.toggle.setVisible(n > 0)
