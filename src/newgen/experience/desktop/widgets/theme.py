"""Shared look of the notch: accent colours, fonts, dark/light themes and stylesheet helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass

ACCENTS = {
    "idle": "#9AA3B5",
    "thinking": "#7C9CFF",
    "executing": "#34D3EE",
    "listening": "#F472B6",
    "success": "#34D399",
    "error": "#F87171",
    "attention": "#FBBF24",
    "paused": "#A1A1AA",
}

# Accent choices offered in the settings view
ACCENT_SWATCHES = ["#7C9CFF", "#34D3EE", "#F472B6", "#34D399", "#FBBF24", "#A78BFA"]
PRIMARY = "#7C9CFF"

RISK_COLOURS = {
    "low": ACCENTS["success"],
    "medium": ACCENTS["attention"],
    "high": ACCENTS["error"],
    "critical": ACCENTS["error"],
}

FONT_UI = "Segoe UI Variable Text, Segoe UI, Inter, sans-serif"
FONT_MONO = "Cascadia Mono, Consolas, monospace"

_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


@dataclass(frozen=True)
class Theme:
    name: str
    bg: tuple[int, int, int, int]   # island fill
    fg: str
    fg_dim: str
    fg_faint: str
    fill: str          # control background
    fill_hover: str
    border: str
    code_bg: str       # hex (QTextDocument stylesheets do not take rgba)
    code_fg: str
    link: str
    selection: str
    shadow_alpha: int
    popup_bg: tuple[int, int, int, int]


DARK = Theme(
    name="dark",
    bg=(9, 11, 17, 246),
    fg="#EEF2FF",
    fg_dim="rgba(226,232,255,0.58)",
    fg_faint="rgba(226,232,255,0.36)",
    fill="rgba(255,255,255,0.06)",
    fill_hover="rgba(255,255,255,0.14)",
    border="rgba(255,255,255,0.12)",
    code_bg="#151A26",
    code_fg="#D7DEEA",
    link="#8FB0FF",
    selection="rgba(124,156,255,.35)",
    shadow_alpha=26,
    popup_bg=(14, 17, 25, 248),
)

LIGHT = Theme(
    name="light",
    bg=(247, 249, 253, 242),
    fg="#111827",
    fg_dim="rgba(17,24,39,0.62)",
    fg_faint="rgba(17,24,39,0.40)",
    fill="rgba(17,24,39,0.05)",
    fill_hover="rgba(17,24,39,0.10)",
    border="rgba(17,24,39,0.12)",
    code_bg="#EEF1F7",
    code_fg="#1F2937",
    link="#2F5BEA",
    selection="rgba(47,91,234,.25)",
    shadow_alpha=44,
    popup_bg=(250, 251, 254, 248),
)


def theme_for(name: str | None) -> Theme:
    return LIGHT if (name or "").lower() == "light" else DARK


def is_hex_colour(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX.match(value))


def rgba(hex_colour: str, alpha: float) -> str:
    """'#RRGGBB' -> 'rgba(r,g,b,a)' for stylesheets."""
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.2f})"


# ----------------------------------------------------------------------------- stylesheet helpers


def button_css(theme: Theme, accent: str = PRIMARY, primary: bool = False, danger: bool = False,
               small: bool = False, radius: int = 10) -> str:
    border = ACCENTS["error"] if danger else (accent if primary else theme.border)
    color = ACCENTS["error"] if danger and not primary else theme.fg
    if primary and not danger:
        fill = rgba(accent, 0.20)
    elif danger and primary:
        fill = rgba(ACCENTS["error"], 0.18)
    else:
        fill = theme.fill
    size = "11px" if small else "12px"
    pad = "0 10px" if small else "0 16px"
    return (f"QPushButton{{background:{fill};color:{color};border:1px solid {border};border-radius:{radius}px;"
            f"padding:{pad};font-family:{FONT_UI};font-size:{size};font-weight:500;}}"
            f"QPushButton:hover{{background:{theme.fill_hover};}}"
            f"QPushButton:focus{{border:1px solid {accent};outline:none;}}"
            f"QPushButton:disabled{{color:{theme.fg_faint};}}")


def tool_css(theme: Theme, size: int = 13) -> str:
    """Quiet icon buttons in the header."""
    return (f"QToolButton{{color:{theme.fg_dim};background:transparent;border:none;border-radius:8px;"
            f"font-family:'Segoe UI Symbol','Segoe UI',sans-serif;font-size:{size}px;padding:0 4px;}}"
            f"QToolButton:hover{{color:{theme.fg};background:{theme.fill};}}"
            f"QToolButton:checked{{color:{theme.fg};background:{theme.fill_hover};}}"
            f"QToolButton:focus{{outline:none;background:{theme.fill};}}")


def scrollbar_css(theme: Theme) -> str:
    handle = "rgba(255,255,255,.18)" if theme.name == "dark" else "rgba(17,24,39,.22)"
    return ("QScrollBar:vertical{background:transparent;width:8px;margin:4px;}"
            f"QScrollBar::handle:vertical{{background:{handle};border-radius:4px;min-height:24px;}}"
            "QScrollBar::add-line,QScrollBar::sub-line{height:0;}"
            "QScrollBar:horizontal{background:transparent;height:8px;margin:4px;}"
            f"QScrollBar::handle:horizontal{{background:{handle};border-radius:4px;min-width:24px;}}")


def code_css(theme: Theme, terminal: bool = False) -> str:
    """Monospace code box (QPlainTextEdit / QTextEdit). Terminal boxes stay dark in both themes."""
    bg = "#0B0E14" if terminal else theme.code_bg
    fg = "#D7DEEA" if terminal else theme.code_fg
    border = "rgba(255,255,255,0.08)" if terminal else theme.border
    return (f"QPlainTextEdit,QTextEdit{{background:{bg};color:{fg};border:1px solid {border};border-radius:10px;"
            f"padding:6px 8px;font-family:{FONT_MONO};font-size:11.5px;selection-background-color:{theme.selection};}}"
            + scrollbar_css(theme))


def label_css(theme: Theme, size: float = 12, dim: bool = False, mono: bool = False, weight: int = 400,
              faint: bool = False) -> str:
    color = theme.fg_faint if faint else (theme.fg_dim if dim else theme.fg)
    family = FONT_MONO if mono else FONT_UI
    return f"color:{color};font-family:{family};font-size:{size}px;font-weight:{weight};background:transparent;"


def badge_css(colour: str, filled: bool = False) -> str:
    """Small rounded pill label tinted with `colour`."""
    fill = rgba(colour, 0.85 if filled else 0.16)
    fg = "#0B0E14" if filled else colour
    return (f"QLabel{{background:{fill};color:{fg};border:1px solid {rgba(colour, 0.55)};border-radius:9px;"
            f"padding:1px 8px;font-family:{FONT_UI};font-size:10px;font-weight:600;letter-spacing:0.6px;}}")


def card_css(theme: Theme, accent: str | None = None) -> str:
    border = rgba(accent, 0.35) if accent else theme.border
    return (f"QFrame#card{{background:{theme.fill};border:1px solid {border};border-radius:12px;}}"
            "QLabel{background:transparent;}")


def combo_css(theme: Theme) -> str:
    popup_bg = "#141821" if theme.name == "dark" else "#FFFFFF"
    return (f"QComboBox{{background:{theme.fill};color:{theme.fg};border:1px solid {theme.border};border-radius:8px;"
            f"padding:2px 10px;font-family:{FONT_UI};font-size:12px;min-height:22px;}}"
            "QComboBox::drop-down{border:none;width:18px;}"
            f"QComboBox QAbstractItemView{{background:{popup_bg};color:{theme.fg};border:1px solid {theme.border};"
            f"selection-background-color:{theme.selection};outline:none;}}")


def line_edit_css(theme: Theme, accent: str = PRIMARY) -> str:
    return (f"QLineEdit{{background:{theme.fill};color:{theme.fg};border:1px solid {theme.border};"
            f"border-radius:12px;padding:0 14px;font-family:{FONT_UI};font-size:13.5px;"
            f"selection-background-color:{theme.selection};}}"
            f"QLineEdit:focus{{border:1px solid {rgba(accent, 0.55)};}}")
