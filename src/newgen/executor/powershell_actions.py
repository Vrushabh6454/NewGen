"""`powershell.run` — run a PowerShell script without cmd.exe quoting problems.

Models naturally write PowerShell for Windows tasks (disk space, processes, network,
settings), but squeezing a script through `cmd.exe /c powershell -Command "..."`
breaks on nested quotes, so the agent burned several attempts per task. Here the
script is written to a temporary .ps1 file and run with `-File`. The approval card
shows the script exactly as written. HIGH risk: always asks first.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Callable

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

MAX_OUTPUT_CHARS = 20_000
_PREAMBLE = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n$ProgressPreference = 'SilentlyContinue'\n"


class PowerShellExecutor:
    def __init__(self, timeout: float = 45.0, work_dir: Path | None = None) -> None:
        self.timeout = timeout
        self.work_dir = work_dir

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [ToolDescriptor(
            name="powershell.run",
            description="Run a PowerShell script and return its output (target = the script). Best for Windows "
                        "information and settings: disk space, processes, network, installed apps, services.",
            risk_tier=RiskTier.HIGH,
            requires_confirmation=True,
            inputs=["target"],
            required_inputs=["target"],
        )]

    def handlers(self) -> dict[str, Callable[..., ToolResult]]:
        return {"powershell.run": self.run}

    def run(self, target: str = "", value: str = "") -> ToolResult:
        script = target.strip()
        if script.startswith("```"):
            script = script.strip("`").removeprefix("powershell").removeprefix("ps1").strip()
        if not script:
            raise ToolError("No PowerShell script given.")
        folder = Path(tempfile.gettempdir())
        path = folder / f"newgen_{uuid.uuid4().hex[:8]}.ps1"
        path.write_text(_PREAMBLE + script, encoding="utf-8-sig")  # BOM: PowerShell 5 reads it as UTF-8
        cmd = ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(path)]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, timeout=self.timeout, stdin=subprocess.DEVNULL,
                cwd=str(self.work_dir) if self.work_dir else None,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired as e:
            raise ToolError(f"PowerShell script timed out after {self.timeout:.0f} seconds.") from e
        except OSError as e:
            raise ToolError(f"Couldn't start PowerShell: {e}") from e
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
        out = proc.stdout.decode("utf-8", "replace").strip()
        err = proc.stderr.decode("utf-8", "replace").strip()
        if proc.returncode != 0:
            raise ToolError(f"PowerShell exited with code {proc.returncode}:\n{(err or out)[-2000:]}")
        text = out
        if err:  # non-terminating errors don't change the exit code; the model needs to see them
            text += f"\n[errors]\n{err[-2000:]}"
        text = text.strip() or "(no output)"
        if len(text) > MAX_OUTPUT_CHARS:
            text = text[:MAX_OUTPUT_CHARS] + "\n...(output truncated)"
        return ToolResult(text=text, kind=ResultKind.COMMAND, title="PowerShell",
                          data={"command": script, "exit_code": proc.returncode, "output": text,
                                "shell": "powershell"})
