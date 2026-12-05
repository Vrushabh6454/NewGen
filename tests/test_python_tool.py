"""python.run: runs code in a subprocess, reports output, errors and timeouts."""

from __future__ import annotations

from pathlib import Path

import pytest

import newgen.executor.python_actions as pa
from newgen.core.contracts import ResultKind, RiskTier
from newgen.core.tool_registry import ToolError
from newgen.executor.python_actions import PythonExecutor, available_libraries


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    return tmp_path / "sandbox"


@pytest.fixture
def py(sandbox: Path) -> PythonExecutor:
    return PythonExecutor(work_dir=sandbox, timeout=30)


class TestRun:
    def test_success_returns_code_card(self, py: PythonExecutor) -> None:
        result = py.run("import math\nprint(math.factorial(10))\nprint('héllo ✓')")
        assert result.kind == ResultKind.CODE
        assert result.title == "Python"
        assert result.text.splitlines() == ["3628800", "héllo ✓"]
        assert result.data["language"] == "python"
        assert result.data["exit_code"] == 0
        assert "factorial" in result.data["code"]
        assert result.data["output"] == result.text

    def test_no_output_placeholder(self, py: PythonExecutor) -> None:
        assert py.run("x = 1 + 1").text == "(no output)"

    def test_stderr_on_success_is_included(self, py: PythonExecutor) -> None:
        result = py.run("import sys\nprint('ok')\nprint('careful', file=sys.stderr)")
        assert result.text.startswith("ok")
        assert "[stderr]" in result.text and "careful" in result.text

    def test_markdown_fences_are_stripped(self, py: PythonExecutor) -> None:
        assert py.run("```python\nprint(6 * 7)\n```").text == "42"

    def test_nonzero_exit_raises_with_traceback(self, py: PythonExecutor) -> None:
        with pytest.raises(ToolError) as exc:
            py.run("print('before the crash')\nvalues = [1, 2]\nprint(values[5])")
        msg = str(exc.value)
        assert "exited with code 1" in msg
        assert "Traceback" in msg and "IndexError" in msg and 'File "<string>", line 3' in msg
        assert "before the crash" in msg

    def test_sys_exit_code_reported(self, py: PythonExecutor) -> None:
        with pytest.raises(ToolError, match="exited with code 3"):
            py.run("import sys\nsys.exit(3)")

    def test_stdin_is_closed(self, py: PythonExecutor) -> None:
        with pytest.raises(ToolError, match="EOFError"):
            py.run("print(input())")

    def test_timeout_raises(self, sandbox: Path) -> None:
        slow = PythonExecutor(work_dir=sandbox, timeout=1)
        with pytest.raises(ToolError, match="timed out after 1 s"):
            slow.run("import time\ntime.sleep(30)")

    def test_working_directory_is_created_and_used(self, py: PythonExecutor, sandbox: Path) -> None:
        assert not sandbox.exists()
        result = py.run("import os\nprint(os.getcwd())\nopen('out.txt', 'w').write('hi')")
        assert Path(result.text).resolve() == sandbox.resolve()
        assert (sandbox / "out.txt").read_text() == "hi"
        assert result.data["cwd"] == str(sandbox)

    def test_processes_files_in_work_dir(self, py: PythonExecutor, sandbox: Path) -> None:
        sandbox.mkdir(parents=True)
        (sandbox / "sales.csv").write_text("item,amount\ntea,3.5\ncoffee,4.25\n", encoding="utf-8")
        code = (
            "import csv\n"
            "rows = list(csv.DictReader(open('sales.csv')))\n"
            "print(sum(float(r['amount']) for r in rows))"
        )
        assert py.run(code).text == "7.75"

    def test_long_output_is_capped(self, py: PythonExecutor) -> None:
        result = py.run("print('x' * 50_000)")
        assert len(result.text) < pa.MAX_OUTPUT_CHARS + 200
        assert "truncated" in result.text

    def test_empty_code_raises(self, py: PythonExecutor) -> None:
        with pytest.raises(ToolError, match="No Python code"):
            py.run("   ")


class TestDescriptor:
    def test_high_risk_and_confirmation(self, py: PythonExecutor) -> None:
        desc = next(d for d in py.get_tool_descriptors() if d.name == "python.run")
        assert desc.name == "python.run"
        assert desc.risk_tier == RiskTier.HIGH
        assert desc.requires_confirmation is True
        assert desc.inputs == ["target"] and desc.required_inputs == ["target"]
        assert "(target = the code)" in desc.description
        assert "print()" in desc.description
        assert py.handlers() == {"python.run": py.run, "python.run_file": py.run_file}

    def test_lists_importable_libraries(self, py: PythonExecutor, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pa, "available_libraries", lambda: ["pandas", "numpy"])
        desc = next(d for d in py.get_tool_descriptors() if d.name == "python.run")
        assert "pandas, numpy" in desc.description

    def test_no_libraries_says_stdlib_only(self, py: PythonExecutor, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pa, "available_libraries", lambda: [])
        desc = next(d for d in py.get_tool_descriptors() if d.name == "python.run")
        assert "Only the standard library" in desc.description

    def test_available_libraries_checks_without_importing(self) -> None:
        assert available_libraries(("json", "no_such_module_xyz_123")) == ["json"]


# --------------------------------------------------------------------------- harmless check / run_file

from newgen.executor.python_actions import is_harmless  # noqa: E402


@pytest.mark.parametrize("code", [
    "print(37 * 49 + 2 ** 0.5)",
    "import math\nprint(math.sqrt(2))",
    "from datetime import date, timedelta\nprint((date.today() + timedelta(days=100)).strftime('%A'))",
    "for i in range(1, 11):\n    print(i, i * i)",
    "import json, statistics\nprint(statistics.mean(json.loads('[1, 2, 3]')))",
])
def test_harmless_code(code):
    assert is_harmless(code)


@pytest.mark.parametrize("code", [
    "open('x.txt', 'w').write('hi')",
    "import os\nos.remove('x')",
    "import subprocess\nsubprocess.run('dir')",
    "from pathlib import Path\nPath('x').unlink()",
    "import shutil",
    "__import__('os').system('dir')",
    "eval('1+1')",
    "().__class__.__base__.__subclasses__()",
    "getattr(print, '__self__')",
    "import urllib.request",
    "from . import x",
    "def broken(:",
])
def test_not_harmless_code(code):
    assert not is_harmless(code)


def test_run_file_runs_in_its_folder_with_args(tmp_path):
    script = tmp_path / "hello.py"
    script.write_text("import sys, os\nprint(os.path.basename(os.getcwd()), sys.argv[1:])")
    result = PythonExecutor(timeout=30).run_file(str(script), "a b")
    assert result.text == f"{tmp_path.name} ['a', 'b']"
    assert result.title == "hello.py" and "import sys" in result.data["code"]


def test_run_file_rejects_missing_or_non_python(tmp_path):
    with pytest.raises(ToolError, match="doesn't exist"):
        PythonExecutor().run_file(str(tmp_path / "nope.py"))
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(ToolError, match="isn't a Python file"):
        PythonExecutor().run_file(str(tmp_path / "notes.txt"))
