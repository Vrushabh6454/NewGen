"""Shell command tool. HIGH risk: always needs the user's confirmation."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass

from newgen.core.contracts import RiskTier, ToolDescriptor

logger = logging.getLogger(__name__)

MAX_OUTPUT_CHARS = 20_000


@dataclass
class CommandResult:
    output: str
    exit_code: int | None  # None if it never finished (timeout / launch error)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0


class TerminalExecutor:
    """Provides shell command execution."""

    def __init__(self, timeout_seconds: float = 30.0) -> None:
        self._timeout = timeout_seconds

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(
                name="terminal.run",
                description="Run a shell command (target = the command).",
                risk_tier=RiskTier.HIGH,  # Requires confirmation, not hard-blocked
                inputs=["target"],
                required_inputs=["target"],
                requires_confirmation=True,
            )
        ]

    def run(self, target: str) -> CommandResult:
        """Run a shell command with a timeout and report its exit code."""
        try:
            logger.info("Executing shell command: %s", target)
            result = subprocess.run(
                target,
                shell=True,
                capture_output=True,
                text=True,
                timeout=self._timeout,
            )
            output = result.stdout or ""
            if result.stderr:
                output += f"\nSTDERR:\n{result.stderr}"
            if len(output) > MAX_OUTPUT_CHARS:
                output = output[:MAX_OUTPUT_CHARS] + "\n... (output truncated)"
            if not output.strip():
                output = f"Command '{target}' finished with no output."
            return CommandResult(output=output, exit_code=result.returncode)
        except subprocess.TimeoutExpired:
            return CommandResult(f"Error: Command '{target}' timed out after {self._timeout:.0f} seconds.", None)
        except Exception as e:
            return CommandResult(f"Error executing command: {e}", None)

    def run_command(self, target: str) -> str:
        """Run a shell command and return its output (kept for compatibility)."""
        result = self.run(target)
        if result.exit_code not in (0, None):
            return f"{result.output}\n(exit code {result.exit_code})"
        return result.output
