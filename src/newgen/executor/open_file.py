"""`file.open`: open a document, picture or video in its default app (like double-clicking it).

Programs, scripts and shortcuts are refused: "opening" those would run them, and running things
goes through the tools that ask first (terminal, PowerShell, Python).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

RUNS_CODE = {".exe", ".com", ".bat", ".cmd", ".ps1", ".psm1", ".vbs", ".vbe", ".js", ".jse", ".wsf", ".wsh",
             ".msi", ".msp", ".scr", ".pif", ".lnk", ".url", ".reg", ".cpl", ".hta", ".jar", ".appref-ms",
             ".py", ".pyw", ".sh"}


class FileOpener:
    def __init__(self, opener: Callable[[str], None] | None = None) -> None:
        self._open = opener or os.startfile  # type: ignore[attr-defined]

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [ToolDescriptor(name="file.open", description="Open a file in its default app, e.g. a PDF in the "
                               "PDF viewer (target = full path).", risk_tier=RiskTier.LOW,
                               inputs=["target"], required_inputs=["target"])]

    def handlers(self) -> dict[str, Callable[..., ToolResult]]:
        return {"file.open": self.open}

    def open(self, target: str = "", value: str = "") -> ToolResult:
        path = Path(os.path.expandvars(os.path.expanduser(target.strip().strip('"'))))
        if not path.exists():
            raise ToolError(f"There's no file at {path}.")
        if path.suffix.lower() in RUNS_CODE:
            raise ToolError(f"{path.name} is a program or script; opening it would run it. Use the terminal, "
                            "PowerShell or Python tools instead (they ask the user first).")
        try:
            self._open(str(path))
        except OSError as e:
            raise ToolError(f"Couldn't open {path.name}: {e}") from e
        return ToolResult(text=f"Opened {path} in its default app.", kind=ResultKind.FILE, title=path.name,
                          data={"path": str(path), "size": path.stat().st_size if path.is_file() else 0})
