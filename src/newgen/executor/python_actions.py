"""Python tool — run a short snippet for maths, dates and data wrangling.

The model writes code, we run it in a fresh interpreter (the same one NewGen
runs on, so the same packages are importable) inside the sandbox folder and
hand back what it printed. HIGH risk like terminal.run: arbitrary code can do
anything the user can, so runs need the user's approval, except snippets that
`is_harmless()` shows only compute (no files, network, processes or internals).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

MAX_OUTPUT_CHARS = 20_000
ERROR_TAIL_CHARS = 2_000

# Third-party packages worth telling the model about (import names).
NOTABLE_LIBRARIES = (
    "pandas", "numpy", "scipy", "sympy", "matplotlib", "openpyxl", "requests", "httpx",
    "bs4", "lxml", "dateutil", "pytz", "yaml", "PIL", "pypdf", "docx",
)

_FENCE = re.compile(r"^\s*```[\w+-]*[ \t]*\n(.*?)\n?\s*```\s*$", re.DOTALL)


def available_libraries(candidates: tuple[str, ...] = NOTABLE_LIBRARIES) -> list[str]:
    """The candidates that this interpreter can import (checked without importing them)."""
    found: list[str] = []
    for name in candidates:
        try:
            if importlib.util.find_spec(name) is not None:
                found.append(name)
        except (ImportError, ValueError):
            continue
    return found


def _strip_fences(code: str) -> str:
    """Models sometimes wrap code in ```python fences; run what's inside."""
    m = _FENCE.match(code)
    return m.group(1) if m else code


def _interpreter() -> str:
    """sys.executable, but python.exe rather than pythonw.exe so stdout is a real stream."""
    exe = Path(sys.executable)
    if getattr(sys, "frozen", False):
        # Installed app: sys.executable is NewGen.exe, which only has NewGen's own modules.
        # A Python installed on the PC (with the user's packages) is the better choice.
        import shutil

        system = shutil.which("python") or shutil.which("py")
        if system and "WindowsApps" not in system:  # skip the Microsoft Store stub
            return system
        return str(exe)
    if exe.name.lower() == "pythonw.exe":
        console = exe.with_name("python.exe")
        if console.exists():
            return str(console)
    return str(exe)


def _text(stream: str | bytes | None) -> str:
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="replace")
    return stream


def _cap(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... (output truncated, {len(text) - limit} more characters)"


def _tail(text: str, limit: int = ERROR_TAIL_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= limit else "..." + text[-limit:]


# Modules that only compute: no files, network, processes or interpreter internals.
SAFE_MODULES = frozenset({
    "math", "cmath", "statistics", "decimal", "fractions", "random", "datetime", "calendar", "time",
    "zoneinfo", "json", "re", "string", "textwrap", "itertools", "functools", "collections", "operator",
    "heapq", "bisect", "unicodedata", "numbers", "enum", "dataclasses", "typing", "pprint", "copy",
    "uuid", "hashlib", "base64", "binascii", "struct", "array", "dateutil", "pytz",
})
# Builtins that reach files, the interpreter or arbitrary code.
UNSAFE_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "exit", "quit", "help", "memoryview", "__builtins__",
})


def is_harmless(code: str) -> bool:
    """True if the code only computes and prints: imports limited to SAFE_MODULES, no file or
    interpreter access, no dunder/private attributes. Such snippets run without asking.
    Conservative: anything unusual (or unparsable) is treated as needing approval."""
    import ast

    try:
        tree = ast.parse(_strip_fences(code))
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] not in SAFE_MODULES for a in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in SAFE_MODULES:
                return False
        elif isinstance(node, ast.Name) and node.id in UNSAFE_NAMES:
            return False
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            return False
    return True


class PythonExecutor:
    """Runs Python snippets (and saved .py files) in a subprocess with a timeout."""

    def __init__(self, work_dir: Path | None = None, timeout: float = 30.0) -> None:
        default = Path.home() / ".newgen" / "sandbox"
        self.work_dir = Path(work_dir) if work_dir is not None else default
        self.timeout = timeout

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        libs = available_libraries()
        if libs:
            lib_note = (
                "Standard library plus: " + ", ".join(libs)
                + ". Other third-party packages are NOT installed."
            )
        else:
            lib_note = "Only the standard library is available (no third-party packages)."
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        return [
            ToolDescriptor(
                name="python.run",
                description=(
                    f"Run a Python {version} script and return what it prints "
                    "(target = the code). Use it for calculations, dates and time zones, "
                    "unit conversions, and CSV/JSON/text processing. print() every result "
                    "you need — only printed output comes back. Runs in the sandbox folder "
                    f"with a {self.timeout:.0f} s limit; no input(). {lib_note}"
                ),
                risk_tier=RiskTier.HIGH,  # arbitrary code; harmless snippets are auto-approved
                requires_confirmation=True,
                inputs=["target"],
                required_inputs=["target"],
                expected_postcondition="script exits with code 0",
            ),
            ToolDescriptor(
                name="python.run_file",
                description="Run a saved .py file and return what it prints (target = the file's path, "
                            "value = optional command-line arguments). Runs in the file's own folder.",
                risk_tier=RiskTier.HIGH,
                requires_confirmation=True,
                inputs=["target", "value"],
                required_inputs=["target"],
                expected_postcondition="script exits with code 0",
            ),
        ]

    def handlers(self) -> dict[str, Callable[..., ToolResult]]:
        return {"python.run": self.run, "python.run_file": self.run_file}

    def run(self, target: str = "", value: str = "") -> ToolResult:
        """Tool handler: run `target` as Python code. Raises ToolError on failure."""
        code = _strip_fences(target or value or "")
        if not code.strip():
            raise ToolError("No Python code given (target = the code to run).")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Running Python snippet (%d chars) in %s", len(code), self.work_dir)
        # -P: a file like csv.py in the work folder can't shadow the standard library
        return self._execute([_interpreter(), "-P", "-X", "utf8", "-c", code], self.work_dir,
                             code=code, title="Python")

    def run_file(self, target: str = "", value: str = "") -> ToolResult:
        """Tool handler: run the .py file at `target` with optional arguments in `value`."""
        import shlex

        path = Path(os.path.expandvars(os.path.expanduser(target.strip().strip("\"'"))))
        if not path.is_file():
            raise ToolError(f"{path} doesn't exist (or isn't a file).")
        if path.suffix.lower() not in (".py", ".pyw"):
            raise ToolError(f"{path.name} isn't a Python file.")
        args = shlex.split(value, posix=False) if value.strip() else []
        logger.info("Running Python file %s", path)
        code = path.read_text(encoding="utf-8", errors="replace")
        return self._execute([_interpreter(), "-X", "utf8", str(path), *args], path.parent,
                             code=code, title=path.name)

    def _execute(self, argv: list[str], cwd: Path, *, code: str, title: str) -> ToolResult:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["MPLBACKEND"] = "Agg"  # plt.show() must not open a window and hang until the timeout
        # No console window flashing up when NewGen itself runs without one
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        try:
            proc = subprocess.run(
                argv,
                cwd=str(cwd),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
                creationflags=creationflags,
            )
        except subprocess.TimeoutExpired as e:
            partial = _text(e.stdout).strip()
            msg = (
                f"Python timed out after {self.timeout:.0f} s and was stopped. "
                "Make the code faster, process less data, or avoid waiting on input/network."
            )
            if partial:
                msg += f"\nOutput before the timeout:\n{_tail(partial, 1000)}"
            raise ToolError(msg) from None
        except OSError as e:
            raise ToolError(f"Couldn't start Python: {e}") from e

        stdout, stderr = proc.stdout or "", proc.stderr or ""
        if proc.returncode != 0:
            msg = f"Python exited with code {proc.returncode}."
            if stderr.strip():
                msg += f"\n{_tail(stderr)}"
            if stdout.strip():
                msg += f"\nOutput before the error:\n{_tail(stdout, 1000)}"
            raise ToolError(msg)

        output = stdout
        if stderr.strip():  # warnings etc. on a successful run are still worth seeing
            output = (output.rstrip("\n") + "\n" if output.strip() else "") + f"[stderr]\n{stderr}"
        output = _cap(output.rstrip("\n"))
        return ToolResult(
            kind=ResultKind.CODE,
            title=title,
            text=output if output.strip() else "(no output)",
            data={
                "language": "python",
                "code": code,
                "output": output,
                "exit_code": 0,
                "cwd": str(cwd),
            },
        )
