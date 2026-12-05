"""file.list (detailed), file.mkdir, file.copy, file.move — with undo."""

from __future__ import annotations

import pytest

from newgen.core.tool_registry import ToolError
from newgen.core.undo import UndoManager
from newgen.executor.file_actions import FileExecutor
from newgen.executor.file_ops import FileOps, human_size


@pytest.fixture
def ops(tmp_path):
    files = FileExecutor(sandbox_dir=tmp_path / "sb", backup_dir=tmp_path / "bk", trash_dir=tmp_path / "trash")
    files.undo_manager = UndoManager()
    return FileOps(files), files, tmp_path


def test_list_shows_sizes_and_folders_first(ops):
    o, _, root = ops
    tmp = root / "listing"
    tmp.mkdir()
    (tmp / "big.bin").write_bytes(b"x" * 5000)
    (tmp / "a.txt").write_text("hi")
    (tmp / "sub").mkdir()
    text = o.list_detailed(str(tmp)).text
    lines = text.splitlines()
    assert lines[1].startswith("[folder] sub")
    assert "big.bin  4.9 KB" in text and "a.txt  2 bytes" in text
    with pytest.raises(ToolError):
        o.list_detailed(str(tmp / "missing"))


def test_mkdir_and_undo(ops):
    o, files, tmp = ops
    target = tmp / "reports" / "q3"
    result = o.mkdir(str(target))
    assert target.is_dir() and result.data["created"]
    assert "already exists" in o.mkdir(str(target)).text
    files.undo_manager.undo_last()  # second mkdir registered nothing; this undoes the first
    assert not (tmp / "reports").exists()


def test_copy_never_overwrites_and_undo_moves_copy_to_trash(ops):
    o, files, tmp = ops
    src = tmp / "a.txt"
    src.write_text("hello")
    (tmp / "dest").mkdir()
    o.copy(str(src), str(tmp / "dest"))
    copied = tmp / "dest" / "a.txt"
    assert copied.read_text() == "hello" and src.exists()
    with pytest.raises(ToolError, match="already exists"):
        o.copy(str(src), str(copied))
    files.undo_manager.undo_last()
    assert not copied.exists() and any((tmp / "trash").iterdir())


def test_move_and_undo(ops):
    o, files, tmp = ops
    src = tmp / "old.txt"
    src.write_text("data")
    o.move(str(src), str(tmp / "new.txt"))
    assert (tmp / "new.txt").read_text() == "data" and not src.exists()
    files.undo_manager.undo_last()
    assert src.read_text() == "data" and not (tmp / "new.txt").exists()


def test_append_keeps_content_and_is_undoable(ops):
    o, files, tmp = ops
    todo = tmp / "todo.txt"
    todo.write_text("- call mom\n- pay rent")
    o.append(str(todo), "- buy milk")
    assert todo.read_text() == "- call mom\n- pay rent\n- buy milk\n"
    files.undo_manager.undo_last()
    assert todo.read_text() == "- call mom\n- pay rent"
    new = tmp / "new.txt"
    o.append(str(new), "first line")
    assert new.read_text() == "first line\n"


def test_descriptors_risk():
    tiers = {d.name: d.risk_tier.value for d in FileOps(None).get_tool_descriptors()}
    assert tiers == {"file.list": "low", "file.mkdir": "low", "file.copy": "medium", "file.move": "high",
                     "file.append": "medium"}


def test_human_size():
    assert human_size(512) == "512 bytes"
    assert human_size(2048) == "2.0 KB"
    assert human_size(5 * 1024**3) == "5.0 GB"
