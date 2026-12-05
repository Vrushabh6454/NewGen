"""powershell.run: scripts via a temp .ps1 (no quoting problems)."""

from __future__ import annotations

import sys

import pytest

from newgen.core.tool_registry import ToolError
from newgen.executor.powershell_actions import PowerShellExecutor

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="PowerShell on Windows")


def test_runs_script_with_quotes_and_pipes():
    ps = PowerShellExecutor(timeout=60)
    result = ps.run("$x = 'it''s \"quoted\"'\nWrite-Output $x\n1..3 | ForEach-Object { $_ * 2 }")
    assert result.text.splitlines() == ['it\'s "quoted"', "2", "4", "6"]
    assert result.data["exit_code"] == 0 and result.kind.value == "command"


def test_failure_raises_with_message():
    with pytest.raises(ToolError, match="exited with code 3"):
        PowerShellExecutor(timeout=60).run("Write-Error 'nope'; exit 3")


def test_non_terminating_errors_are_shown():
    result = PowerShellExecutor(timeout=60).run("Get-Item C:\\definitely\\missing -ErrorAction Continue; 'after'")
    assert "after" in result.text and "[errors]" in result.text


def test_descriptor_is_high_risk():
    desc = PowerShellExecutor().get_tool_descriptors()[0]
    assert desc.name == "powershell.run" and desc.requires_confirmation and desc.risk_tier.value == "high"
