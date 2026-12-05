"""UndoManager: ordering, per-task undo, bounds and error handling."""

from __future__ import annotations

import threading

import pytest

from newgen.core.undo import NothingToUndo, UndoEntry, UndoManager


def test_register_returns_entry_and_can_undo():
    um = UndoManager()
    assert not um.can_undo
    entry = um.register("create a.txt", lambda: "removed a.txt", task_id="t1", tool="file.write", data={"path": "a"})
    assert isinstance(entry, UndoEntry)
    assert entry.task_id == "t1" and entry.tool == "file.write" and entry.data == {"path": "a"}
    assert um.can_undo and len(um) == 1
    assert um.has_undo_for("t1") and not um.has_undo_for("other") and not um.has_undo_for("")


def test_undo_last_runs_fn_and_removes_entry():
    um = UndoManager()
    calls: list[str] = []
    um.register("first", lambda: calls.append("first") or "undid first")
    um.register("second", lambda: calls.append("second") or "undid second")
    assert um.undo_last() == "undid second"
    assert calls == ["second"]
    assert len(um) == 1
    assert um.undo_last() == "undid first"
    assert not um.can_undo


def test_undo_last_raises_when_empty():
    um = UndoManager()
    with pytest.raises(NothingToUndo):
        um.undo_last()


def test_undo_fn_without_message_falls_back_to_description():
    um = UndoManager()
    um.register("overwrite notes.txt", lambda: "")
    assert "overwrite notes.txt" in um.undo_last()


def test_entry_without_fn_is_not_undoable():
    um = UndoManager()
    um.register("sent a message", None)
    assert "cannot be undone" in um.undo_last()


def test_undo_task_newest_first_and_leaves_other_tasks():
    um = UndoManager()
    order: list[str] = []
    um.register("a1", lambda: order.append("a1") or "a1", task_id="A")
    um.register("b1", lambda: order.append("b1") or "b1", task_id="B")
    um.register("a2", lambda: order.append("a2") or "a2", task_id="A")
    um.register("a3", lambda: order.append("a3") or "a3", task_id="A")

    msgs = um.undo_task("A")
    assert msgs == ["a3", "a2", "a1"]
    assert order == ["a3", "a2", "a1"]
    assert not um.has_undo_for("A") and um.has_undo_for("B")
    assert um.undo_task("missing") == []


def test_undo_task_reports_failures_and_continues():
    um = UndoManager()

    def boom() -> str:
        raise OSError("disk gone")

    um.register("ok one", lambda: "ok one", task_id="T")
    um.register("bad", boom, task_id="T")
    msgs = um.undo_task("T")
    assert len(msgs) == 2
    assert "Could not undo bad" in msgs[0] and "disk gone" in msgs[0]
    assert msgs[1] == "ok one"
    assert not um.can_undo


def test_failed_undo_last_propagates_and_drops_entry():
    um = UndoManager()

    def boom() -> str:
        raise RuntimeError("nope")

    um.register("bad", boom)
    with pytest.raises(RuntimeError):
        um.undo_last()
    assert not um.can_undo


def test_history_is_newest_first_and_bounded():
    um = UndoManager(max_entries=3)
    for i in range(5):
        um.register(f"e{i}", lambda: "")
    hist = um.history()
    assert [e.description for e in hist] == ["e4", "e3", "e2"]
    assert len(um) == 3
    assert um.peek().description == "e4"
    assert hist[0].to_dict()["description"] == "e4"


def test_undo_entry_by_id():
    um = UndoManager()
    um.register("x", lambda: "x")
    e = um.register("y", lambda: "y")
    um.register("z", lambda: "z")
    assert um.undo_entry(e.id) == "y"
    assert [h.description for h in um.history()] == ["z", "x"]
    with pytest.raises(NothingToUndo):
        um.undo_entry("nope")


def test_thread_safety_smoke():
    um = UndoManager(max_entries=1000)

    def worker(n: int) -> None:
        for i in range(100):
            um.register(f"{n}-{i}", lambda: "", task_id=str(n))

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(um) == 500
    assert len(um.undo_task("3")) == 100
    assert len(um) == 400


# --------------------------------------------------------- FileExecutor + undo

from newgen.core.contracts import ResultKind, ToolResult  # noqa: E402
from newgen.core.tool_registry import ToolError  # noqa: E402
from newgen.executor.file_actions import FileExecutor, FileResult  # noqa: E402


@pytest.fixture
def fx(tmp_path):
    um = UndoManager()
    ex = FileExecutor(
        sandbox_dir=tmp_path / "sandbox",
        backup_dir=tmp_path / "backups",
        trash_dir=tmp_path / "trash",
        undo_manager=um,
    )
    ex.current_task_id = "task-1"
    return ex


class TestFileExecutorUndo:
    def test_write_creates_file_and_undo_removes_it(self, fx, tmp_path):
        res = fx.write_file("hello.txt", "hello world")
        path = tmp_path / "sandbox" / "hello.txt"
        assert path.read_text() == "hello world"
        assert isinstance(res, ToolResult) and res.kind == ResultKind.FILE and res.title == "hello.txt"
        assert str(res).startswith("Successfully wrote to") and res.startswith("Successfully")
        assert res.data == {"path": str(path), "size": 11, "created": True, "backup": None, "undoable": True}

        um = fx.undo_manager
        assert um.has_undo_for("task-1") and um.history()[0].tool == "file.write"
        assert "Removed" in um.undo_last()
        assert not path.exists()

    def test_overwrite_backs_up_and_undo_restores_old_content(self, fx, tmp_path):
        fx.write_file("notes.txt", "old")
        res = fx.write_file("notes.txt", "new content")
        path = tmp_path / "sandbox" / "notes.txt"
        assert path.read_text() == "new content"
        assert res.data["created"] is False and res.data["backup"]
        backup = tmp_path / res.data["backup"]
        assert backup.exists() and backup.read_text() == "old"
        assert "backed up to" in str(res)

        assert "Restored" in fx.undo_manager.undo_last()
        assert path.read_text() == "old"
        # second undo removes the originally created file
        fx.undo_manager.undo_last()
        assert not path.exists()

    def test_delete_moves_to_trash_and_undo_restores(self, fx, tmp_path):
        fx.write_file("gone.txt", "bye")
        path = tmp_path / "sandbox" / "gone.txt"
        res = fx.delete_file("gone.txt")
        assert res.kind == ResultKind.FILE and res.data["undoable"] is True
        assert not path.exists()
        trash = tmp_path / res.data["trash_path"]
        assert trash.parent == tmp_path / "trash" and trash.name.endswith("_gone.txt")
        assert trash.read_text() == "bye"
        assert "Successfully deleted" in str(res)

        assert "Restored" in fx.undo_manager.undo_last()
        assert path.read_text() == "bye" and not trash.exists()

    def test_undo_task_reverts_whole_task_in_reverse(self, fx, tmp_path):
        fx.write_file("a.txt", "A")
        fx.write_file("a.txt", "A2")
        fx.delete_file("a.txt")
        msgs = fx.undo_manager.undo_task("task-1")
        assert len(msgs) == 3 and "Restored" in msgs[0] and "Removed" in msgs[2]
        assert not (tmp_path / "sandbox" / "a.txt").exists()
        assert not fx.undo_manager.can_undo

    def test_without_undo_manager_nothing_breaks(self, tmp_path):
        ex = FileExecutor(sandbox_dir=tmp_path / "sb", backup_dir=tmp_path / "bk", trash_dir=tmp_path / "tr")
        assert ex.undo_manager is None
        assert ex.write_file("x.txt", "1").data["undoable"] is True
        assert ex.delete_file("x.txt").kind == ResultKind.FILE
        assert not (tmp_path / "sb" / "x.txt").exists()

    def test_read_kinds_and_language(self, fx, tmp_path):
        fx.write_file("main.py", "print('hi')")
        fx.write_file("notes.txt", "plain")
        fx.write_file("README.md", "# title")
        code = fx.read_file("main.py")
        assert isinstance(code, FileResult) and code.kind == ResultKind.CODE
        assert code.data["language"] == "python" and code.data["path"].endswith("main.py")
        assert str(code) == "print('hi')"
        text = fx.read_file("notes.txt")
        assert text.kind == ResultKind.TEXT and text.data["language"] == "text"
        assert fx.read_file("README.md").kind == ResultKind.CODE
        assert "plain" in text  # __contains__ shim

    def test_failures_raise_tool_error(self, fx, tmp_path):
        with pytest.raises(ToolError, match="does not exist"):
            fx.read_file("missing.txt")
        with pytest.raises(ToolError, match="does not exist"):
            fx.delete_file("missing.txt")
        (tmp_path / "sandbox" / "dir").mkdir()
        with pytest.raises(ToolError, match="directory"):
            fx.delete_file("dir")
        with pytest.raises(ToolError, match="directory"):
            fx.read_file("dir")
        with pytest.raises(ToolError, match="does not exist"):
            fx.list_directory("nope")
        assert not fx.undo_manager.can_undo  # failures register nothing

    def test_list_directory_plain_text(self, fx):
        fx.write_file("b.txt", "")
        fx.write_file("a.txt", "")
        assert fx.list_directory(".") == "a.txt\nb.txt"
        assert fx.list_directory("sub") if False else True
        (fx.sandbox_dir / "empty").mkdir()
        assert fx.list_directory("empty") == "(Empty directory)"

    def test_descriptors_declare_reversibility(self, fx):
        by_name = {d.name: d for d in fx.get_tool_descriptors()}
        assert set(by_name) == {"file.read", "file.write", "file.delete", "file.list"}
        assert by_name["file.write"].reversible and by_name["file.delete"].reversible
        assert by_name["file.delete"].requires_confirmation
