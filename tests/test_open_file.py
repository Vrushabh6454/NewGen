"""file.open opens documents in their default app and refuses programs."""

from __future__ import annotations

import pytest

from newgen.core.tool_registry import ToolError
from newgen.executor.open_file import FileOpener


def test_opens_documents_and_refuses_programs(tmp_path):
    opened = []
    tool = FileOpener(opener=opened.append)
    doc = tmp_path / "statement.pdf"
    doc.write_bytes(b"%PDF-1.4")
    result = tool.open(str(doc))
    assert opened == [str(doc)] and result.kind.value == "file" and result.data["path"] == str(doc)
    for name in ("setup.exe", "run.bat", "x.ps1", "link.lnk"):
        (tmp_path / name).write_text("x")
        with pytest.raises(ToolError, match="would run it"):
            tool.open(str(tmp_path / name))
    with pytest.raises(ToolError, match="no file"):
        tool.open(str(tmp_path / "missing.pdf"))
    assert opened == [str(doc)]


async def test_browser_points_files_to_file_open(tmp_path):
    from newgen.executor.browser_agent import BrowserAgent

    agent = BrowserAgent(profile_dir=tmp_path / "p", channel=None, headless=True, idle_seconds=0)
    with pytest.raises(ToolError, match="file_open"):
        await agent.navigate("file:///C:/Users/me/Downloads/statement.pdf")
    assert agent.context is None  # refused before starting a browser
