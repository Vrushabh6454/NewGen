"""Task history: steps and answers recorded, saved across restarts, expandable in the drawer."""

from __future__ import annotations

import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QMouseEvent

from newgen.core.task_history import TaskHistory
from tests.test_agent_loop import FakeChat, agent_kernel, call  # noqa: F401 (fixture)


def test_store_upserts_limits_and_persists(tmp_path):
    store = TaskHistory(tmp_path / "history.json", limit=3)
    for i in range(4):
        store.record({"id": f"t{i}", "input": f"task {i}", "steps": [{"tool": "file.read", "ok": True}]})
    store.record({"id": "t3", "input": "task 3 again"})
    entries = TaskHistory(tmp_path / "history.json").entries()  # a fresh reader: from disk
    assert [e["id"] for e in entries] == ["t3", "t2", "t1"]
    assert entries[0]["input"] == "task 3 again" and entries[0]["steps"] == []


def test_corrupt_file_starts_fresh(tmp_path):
    (tmp_path / "history.json").write_text("{not json", encoding="utf-8")
    store = TaskHistory(tmp_path / "history.json")
    assert store.entries() == []
    store.record({"id": "a", "input": "x"})
    assert [e["id"] for e in store.entries()] == ["a"]


@pytest.mark.asyncio
async def test_steps_and_answer_survive_a_restart(make_kernel, tmp_path):
    target = tmp_path / "sandbox" / "note.txt"
    first = make_kernel()
    first.configure_chat_models(local=FakeChat([[call("file_write", path=str(target), content="hi")],
                                                [call("file_read", path=str(tmp_path / "missing.txt"))],
                                                "Saved note.txt."]))
    await first.process(f"save hi to {target}")
    entry = first.get_history()[0]
    assert entry["input"].startswith("save hi") and entry["model"] == "local:fake"
    assert [(s["tool"], s["ok"]) for s in entry["steps"]] == [("file.write", True), ("file.read", False)]
    assert entry["steps"][0]["target"] == str(target) and entry["steps"][0]["summary"]
    assert "Saved note.txt." in entry["result"]

    second = make_kernel()  # restart: same folder
    saved = second.get_history()
    assert saved[0]["id"] == entry["id"] and saved[0]["steps"] == entry["steps"]


# ------------------------------------------------------------------ the drawer


ENTRY = {"id": "t1", "input": "open youtube and search trailers", "status": "completed",
         "created": "2026-10-24T10:00:00", "duration_ms": 9000, "model": "local:Qwen",
         "result": "I've opened the results.\nThe first video is the trailer.",
         "steps": [{"tool": "browser.navigate", "target": "youtube.com", "ok": True, "summary": "Opened YouTube"},
                   {"tool": "browser.click", "target": "e4", "ok": False, "summary": "Element e4 is gone"}]}


def test_rows_expand_to_show_steps(qapp):
    from newgen.experience.desktop.widgets.history_view import HistoryView

    view = HistoryView()
    view.resize(600, 400)
    view.set_entries([ENTRY])
    view.show()
    row = view.visible_rows()[0]
    assert not row.details.isVisibleTo(view) and row.chevron.text() == "›"
    pos = QPointF(row.top.width() / 3, row.top.height() / 2)
    press = QMouseEvent(QMouseEvent.Type.MouseButtonPress, pos, row.mapToGlobal(pos.toPoint()).toPointF(),
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    row.mousePressEvent(press)
    assert row.expanded and row.details.isVisibleTo(view) and row.chevron.text() == "⌄"
    html = row.details.text()
    assert "1. browser_navigate" in html and "youtube.com" in html and "Opened YouTube" in html
    assert "2. browser_click" in html and "✗" in html and "Element e4 is gone" in html
    assert "Answer:" in html and "first video is the trailer" in html and "local · Qwen" in html
    view.set_entries([ENTRY])  # a refresh keeps it open
    assert view.visible_rows()[0].expanded
    view.close()


def test_direct_answer_has_a_note(qapp):
    from newgen.experience.desktop.widgets.history_view import details_html
    from newgen.experience.desktop.widgets.theme import DARK

    assert "No tool steps" in details_html({"id": "x", "result": "Tokyo."}, DARK)
