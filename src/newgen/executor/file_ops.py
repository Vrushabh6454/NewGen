"""Extra file tools for the agent loop: folder listing with sizes, mkdir, move, copy.

Built on FileExecutor (same path resolution, trash and undo registration):
  - file.list  → detailed listing (type, size, modified) so the model can answer
                 "which file is largest / newest" without another tool
  - file.mkdir → LOW risk (undo removes the folder if it is still empty)
  - file.copy  → MEDIUM, never overwrites (undo moves the copy to the trash)
  - file.move  → HIGH, asks first (undo moves it back)
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

MAX_LIST_ENTRIES = 300


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} bytes" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} bytes"


class FileOps:
    def __init__(self, files: Any) -> None:
        self._files = files  # FileExecutor

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(name="file.list", description="List a folder with sizes and dates (target = folder path).",
                           risk_tier=RiskTier.LOW, inputs=["target"], required_inputs=["target"]),
            ToolDescriptor(name="file.mkdir", description="Create a folder (target = folder path).",
                           risk_tier=RiskTier.LOW, inputs=["target"], required_inputs=["target"],
                           reversible=True, undo_action="remove the folder if it is still empty"),
            ToolDescriptor(name="file.copy", description="Copy a file or folder (target = source, value = destination). "
                           "Never overwrites.", risk_tier=RiskTier.MEDIUM, inputs=["target", "value"],
                           required_inputs=["target", "value"], reversible=True,
                           undo_action="move the copy to ~/.newgen/trash"),
            ToolDescriptor(name="file.move", description="Move or rename a file or folder (target = source, "
                           "value = destination).", risk_tier=RiskTier.HIGH, requires_confirmation=True,
                           inputs=["target", "value"], required_inputs=["target", "value"], reversible=True,
                           undo_action="move it back"),
            ToolDescriptor(name="file.append", description="Add text to the end of a file, keeping what is "
                           "already there (target = path, value = text).", risk_tier=RiskTier.MEDIUM,
                           inputs=["target", "value"], required_inputs=["target", "value"], reversible=True,
                           undo_action="restore the backup from ~/.newgen/backups"),
        ]

    # ---------------------------------------------------------------- append

    def append(self, target: str = "", value: str = "") -> ToolResult:
        """Append via FileExecutor.write_file, so the old version is backed up and undoable."""
        path = self._files.resolve(target)
        if path.is_dir():
            raise ToolError(f"{path} is a folder, not a file.")
        old = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        sep = "" if not old or old.endswith("\n") else "\n"
        text = value if value.endswith("\n") else value + "\n"
        result = self._files.write_file(str(path), old + sep + text)
        result.text = f"Appended {len(text)} characters to {path}"
        return result

    # ------------------------------------------------------------------ list

    def list_detailed(self, target: str = "", value: str = "") -> ToolResult:
        path = self._files.resolve(target or ".")
        if not path.exists():
            raise ToolError(f"Folder {path} does not exist.")
        if not path.is_dir():
            raise ToolError(f"{path} is a file, not a folder.")
        try:
            entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as e:
            raise ToolError(f"Can't list {path}: {e}") from e
        lines = [f"Folder {path} ({len(entries)} item{'s' if len(entries) != 1 else ''}):"]
        for item in entries[:MAX_LIST_ENTRIES]:
            try:
                st = item.stat()
                when = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
                if item.is_dir():
                    lines.append(f"[folder] {item.name}  (modified {when})")
                else:
                    lines.append(f"{item.name}  {human_size(st.st_size)}  (modified {when})")
            except OSError:
                lines.append(f"{item.name}  (unreadable)")
        if len(entries) > MAX_LIST_ENTRIES:
            lines.append(f"... and {len(entries) - MAX_LIST_ENTRIES} more")
        if not entries:
            lines.append("(empty)")
        return ToolResult(text="\n".join(lines), kind=ResultKind.TEXT, title=path.name or str(path),
                          data={"path": str(path), "count": len(entries)})

    # ----------------------------------------------------------------- mkdir

    def mkdir(self, target: str = "", value: str = "") -> ToolResult:
        path = self._files.resolve(target)
        if path.exists():
            if path.is_dir():
                return ToolResult(text=f"Folder {path} already exists.", kind=ResultKind.FILE, title=path.name,
                                  data={"path": str(path), "created": False})
            raise ToolError(f"{path} already exists and is a file.")
        created_parents = [p for p in [path, *path.parents] if not p.exists()]
        try:
            path.mkdir(parents=True)
        except OSError as e:
            raise ToolError(f"Can't create folder {path}: {e}") from e

        def undo() -> str:
            removed = []
            for folder in created_parents:  # deepest first
                try:
                    folder.rmdir()
                    removed.append(folder.name)
                except OSError:
                    break  # not empty any more: leave it
            return f"Removed folder {path}" if removed else f"Left {path} in place (it is not empty)"

        self._files._register_undo(f"create folder {path.name}", undo, tool="file.mkdir", data={"path": str(path)})
        return ToolResult(text=f"Created folder {path}", kind=ResultKind.FILE, title=path.name,
                          data={"path": str(path), "created": True, "undoable": True})

    # ------------------------------------------------------------- copy/move

    def _destination(self, source: Path, value: str) -> Path:
        if not value.strip():
            raise ToolError("A destination path is required.")
        dest = self._files.resolve(value)
        if dest.is_dir():
            dest = dest / source.name
        if dest.exists():
            raise ToolError(f"{dest} already exists; choose another name (nothing is overwritten).")
        return dest

    def copy(self, target: str = "", value: str = "") -> ToolResult:
        source = self._files.resolve(target)
        if not source.exists():
            raise ToolError(f"{source} does not exist.")
        dest = self._destination(source, value)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, dest)
            else:
                shutil.copy2(source, dest)
        except OSError as e:
            raise ToolError(f"Copy failed: {e}") from e

        def undo() -> str:
            self._files.trash_dir.mkdir(parents=True, exist_ok=True)
            trash = self._files._unique(self._files.trash_dir, dest.name)
            shutil.move(str(dest), str(trash))
            return f"Moved the copy {dest.name} to the trash"

        self._files._register_undo(f"copy {source.name}", undo, tool="file.copy",
                                   data={"path": str(dest), "source": str(source)})
        return ToolResult(text=f"Copied {source} to {dest}", kind=ResultKind.FILE, title=dest.name,
                          data={"path": str(dest), "source": str(source), "created": True, "undoable": True})

    def move(self, target: str = "", value: str = "") -> ToolResult:
        source = self._files.resolve(target)
        if not source.exists():
            raise ToolError(f"{source} does not exist.")
        dest = self._destination(source, value)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(dest))
        except OSError as e:
            raise ToolError(f"Move failed: {e}") from e

        def undo() -> str:
            source.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dest), str(source))
            return f"Moved {dest.name} back to {source}"

        self._files._register_undo(f"move {source.name}", undo, tool="file.move",
                                   data={"path": str(dest), "source": str(source)})
        return ToolResult(text=f"Moved {source} to {dest}", kind=ResultKind.FILE, title=dest.name,
                          data={"path": str(dest), "source": str(source), "created": False, "undoable": True})
