"""File system tools.

Paths: "~" expands to the home folder; relative paths resolve inside the sandbox
(~/.newgen/sandbox). The policy gate asks for confirmation before writing
outside the sandbox, and deleting always needs confirmation (HIGH risk).

Every change is reversible: overwriting copies the old file to
~/.newgen/backups, deleting moves the file to ~/.newgen/trash, and when an
`UndoManager` is attached (`executor.undo_manager = ...`) each change registers
an undo closure. Failures raise `ToolError`; successes return a `ToolResult`
whose `text` is what the LLM / audit log see.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

if TYPE_CHECKING:
    from newgen.core.undo import UndoManager

logger = logging.getLogger(__name__)

MAX_READ_CHARS = 200_000

# Extension -> language name for CODE results. Anything else is plain TEXT.
LANGUAGE_BY_EXT: dict[str, str] = {
    ".py": "python", ".pyw": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".jsx": "jsx", ".json": "json", ".jsonc": "json",
    ".html": "html", ".htm": "html", ".css": "css", ".scss": "scss", ".less": "less",
    ".md": "markdown", ".markdown": "markdown", ".rst": "rst",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".ini": "ini", ".cfg": "ini", ".conf": "ini",
    ".xml": "xml", ".svg": "xml", ".sql": "sql",
    ".sh": "bash", ".bash": "bash", ".zsh": "bash", ".ps1": "powershell", ".psm1": "powershell",
    ".bat": "batch", ".cmd": "batch",
    ".java": "java", ".kt": "kotlin", ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
    ".cs": "csharp", ".go": "go", ".rs": "rust", ".rb": "ruby", ".php": "php", ".swift": "swift",
    ".lua": "lua", ".r": "r", ".dart": "dart", ".scala": "scala", ".pl": "perl",
    ".tf": "hcl", ".graphql": "graphql", ".proto": "protobuf",
}


def language_for(path: Path) -> str | None:
    """Language name for a code / markup file, else None (plain text)."""
    if path.name.lower() in ("dockerfile", "makefile"):
        return path.name.lower()
    return LANGUAGE_BY_EXT.get(path.suffix.lower())


class FileResult(ToolResult):
    """ToolResult that still answers `str`-style prefix checks.

    The kernel's legacy adapters call `result.startswith("Error")` on tool
    output; keeping that working lets this module return structured results
    without a lock-step kernel change. Failures raise ToolError anyway.
    """

    def startswith(self, prefix: Any, *args: Any) -> bool:
        return self.text.startswith(prefix, *args)

    def __contains__(self, item: object) -> bool:
        return isinstance(item, str) and item in self.text


class FileExecutor:
    """Provides file system operations with sandbox-relative path resolution."""

    def __init__(
        self,
        sandbox_dir: Path | None = None,
        backup_dir: Path | None = None,
        trash_dir: Path | None = None,
        undo_manager: UndoManager | None = None,
    ) -> None:
        self.sandbox_dir = sandbox_dir or Path.home() / ".newgen" / "sandbox"
        self.backup_dir = backup_dir or Path.home() / ".newgen" / "backups"
        self.trash_dir = trash_dir or Path.home() / ".newgen" / "trash"
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        # Set by the kernel: changes register undo closures here.
        self.undo_manager: UndoManager | None = undo_manager
        # Set by the kernel before running a task's steps so undos group per task.
        self.current_task_id: str = ""

    # ---------------------------------------------------------------- paths

    def resolve(self, target: str) -> Path:
        """Expand ~ and resolve relative paths inside the sandbox."""
        path = Path(os.path.expandvars(os.path.expanduser(target.strip().strip("\"'"))))
        if not path.is_absolute():
            path = self.sandbox_dir / path
        return path

    def _is_in_sandbox(self, filepath: str) -> bool:
        """Check if a path is inside the sandbox."""
        try:
            self.resolve(filepath).resolve().relative_to(self.sandbox_dir.resolve())
            return True
        except (ValueError, OSError):
            return False

    @staticmethod
    def _unique(folder: Path, name: str) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        candidate = folder / f"{stamp}_{name}"
        n = 1
        while candidate.exists():
            candidate = folder / f"{stamp}_{n}_{name}"
            n += 1
        return candidate

    def _register_undo(self, description: str, fn: Callable[[], str], *, tool: str, data: dict[str, Any]) -> None:
        if self.undo_manager is None:
            return
        try:
            self.undo_manager.register(description, fn, task_id=self.current_task_id, tool=tool, data=data)
        except Exception as e:  # undo bookkeeping must never fail the action
            logger.warning("Could not register undo for %s: %s", description, e)

    # ---------------------------------------------------------- descriptors

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(
                name="file.read",
                description="Read contents of a file (target = path).",
                risk_tier=RiskTier.LOW,
                inputs=["target"],
                required_inputs=["target"],
            ),
            ToolDescriptor(
                name="file.write",
                description="Write content to a file (target = path, value = content). "
                            "Relative paths go to the sandbox folder.",
                risk_tier=RiskTier.MEDIUM,
                inputs=["target", "value"],
                required_inputs=["target"],
                expected_postcondition="file.exists(target) == true",
                reversible=True,
                undo_action="restore the backup from ~/.newgen/backups (or remove the new file)",
            ),
            ToolDescriptor(
                name="file.delete",
                description="Delete a file (target = path). The file is moved to ~/.newgen/trash.",
                risk_tier=RiskTier.HIGH,
                requires_confirmation=True,
                inputs=["target"],
                required_inputs=["target"],
                expected_postcondition="file.exists(target) == false",
                reversible=True,
                undo_action="move the file back from ~/.newgen/trash",
            ),
            ToolDescriptor(
                name="file.list",
                description="List contents of a directory (target = folder path).",
                risk_tier=RiskTier.LOW,
                inputs=["target"],
                required_inputs=["target"],
            ),
        ]

    # ------------------------------------------------------------------ ops

    def read_file(self, target: str) -> ToolResult:
        """Read a file. CODE result for source/markup files, TEXT otherwise."""
        path = self.resolve(target)
        if not path.exists():
            raise ToolError(f"Error: File {path} does not exist.")
        if path.is_dir():
            raise ToolError(f"Error: {path} is a directory; use file.list to see its contents.")
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            raise ToolError(f"Error reading file: {e}") from e
        total = len(text)
        if total > MAX_READ_CHARS:
            text = text[:MAX_READ_CHARS] + f"\n... (truncated, {total} characters total)"
        language = language_for(path)
        return FileResult(
            kind=ResultKind.CODE if language else ResultKind.TEXT,
            title=path.name,
            text=text,
            data={
                "path": str(path),
                "language": language or "text",
                "size": total,
                "truncated": total > MAX_READ_CHARS,
            },
        )

    def write_file(self, target: str, value: str = "") -> ToolResult:
        """Write to a file, backing up any existing content first (undoable)."""
        path = self.resolve(target)
        backup: Path | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            existed = path.is_file()
            if existed:
                self.backup_dir.mkdir(parents=True, exist_ok=True)
                backup = self._unique(self.backup_dir, path.name)
                shutil.copy2(path, backup)
            path.write_text(value or "", encoding="utf-8")
            size = path.stat().st_size
        except Exception as e:
            raise ToolError(f"Error writing file: {e}") from e

        created = not existed
        note = f" (previous version backed up to {backup})" if backup else ""

        def undo() -> str:
            if created:
                if path.exists():
                    path.unlink()
                return f"Removed {path}"
            assert backup is not None
            shutil.copy2(backup, path)
            return f"Restored the previous version of {path}"

        self._register_undo(
            f"{'create' if created else 'overwrite'} {path.name}", undo, tool="file.write",
            data={"path": str(path), "backup": str(backup) if backup else None, "created": created},
        )
        logger.info("Wrote %s (%d bytes, created=%s)", path, size, created)
        return FileResult(
            kind=ResultKind.FILE,
            title=path.name,
            text=f"Successfully wrote to {path}{note}",
            data={
                "path": str(path),
                "size": size,
                "created": created,
                "backup": str(backup) if backup else None,
                "undoable": True,
            },
        )

    def delete_file(self, target: str) -> ToolResult:
        """Move a file to the trash folder (undoable)."""
        path = self.resolve(target)
        if not path.exists():
            raise ToolError(f"Error: File {path} does not exist.")
        if path.is_dir():
            raise ToolError(f"Error: {path} is a directory; only files can be deleted.")
        try:
            self.trash_dir.mkdir(parents=True, exist_ok=True)
            trash_path = self._unique(self.trash_dir, path.name)
            shutil.move(str(path), str(trash_path))
        except Exception as e:
            raise ToolError(f"Error deleting file: {e}") from e

        def undo() -> str:
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(trash_path), str(path))
            return f"Restored {path} from the trash"

        self._register_undo(
            f"delete {path.name}", undo, tool="file.delete",
            data={"path": str(path), "trash_path": str(trash_path)},
        )
        logger.info("Moved %s to trash (%s)", path, trash_path)
        return FileResult(
            kind=ResultKind.FILE,
            title=path.name,
            text=f"Successfully deleted {path} (moved to trash: {trash_path})",
            data={"path": str(path), "trash_path": str(trash_path), "undoable": True},
        )

    def list_directory(self, target: str) -> str:
        """List contents of a directory."""
        path = self.resolve(target)
        if not path.exists():
            raise ToolError(f"Error: Directory {path} does not exist.")
        if not path.is_dir():
            raise ToolError(f"Error: {path} is not a directory.")
        try:
            items = sorted(os.listdir(path))
            return "\n".join(items) if items else "(Empty directory)"
        except Exception as e:
            raise ToolError(f"Error listing directory: {e}") from e
