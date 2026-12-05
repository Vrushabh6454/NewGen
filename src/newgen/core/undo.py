"""Undo registry — a bounded stack of reversible actions.

Tools that change state (write / delete a file, ...) register a closure that
reverts the change. The kernel exposes "undo" (last action) and per-task undo
for the history drawer. This module is plain Python: no Qt, no asyncio.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

logger = logging.getLogger(__name__)

UndoFn = Callable[[], str]


class NothingToUndo(Exception):
    """Raised by `undo_last` when the registry is empty."""


@dataclass
class UndoEntry:
    """One reversible action."""

    id: str
    description: str
    task_id: str = ""
    tool: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    undo: UndoFn | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "task_id": self.task_id,
            "tool": self.tool,
            "created_at": self.created_at.isoformat(),
            "data": dict(self.data),
        }


class UndoManager:
    """Keeps the most recent `max_entries` undoable actions, newest last."""

    def __init__(self, max_entries: int = 50) -> None:
        self._max = max(1, int(max_entries))
        self._entries: list[UndoEntry] = []
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ write

    def register(
        self,
        description: str,
        undo_fn: UndoFn | None,
        *,
        task_id: str = "",
        tool: str = "",
        data: dict[str, Any] | None = None,
    ) -> UndoEntry:
        entry = UndoEntry(
            id=uuid.uuid4().hex[:12],
            description=description,
            task_id=task_id or "",
            tool=tool or "",
            undo=undo_fn,
            data=dict(data or {}),
        )
        with self._lock:
            self._entries.append(entry)
            if len(self._entries) > self._max:
                del self._entries[: len(self._entries) - self._max]
        logger.debug("Undo registered: %s (%s)", description, entry.id)
        return entry

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    # ------------------------------------------------------------------ read

    @property
    def can_undo(self) -> bool:
        with self._lock:
            return bool(self._entries)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def has_undo_for(self, task_id: str) -> bool:
        if not task_id:
            return False
        with self._lock:
            return any(e.task_id == task_id for e in self._entries)

    def history(self) -> list[UndoEntry]:
        """Entries newest first."""
        with self._lock:
            return list(reversed(self._entries))

    def peek(self) -> UndoEntry | None:
        with self._lock:
            return self._entries[-1] if self._entries else None

    # ------------------------------------------------------------------ undo

    def undo_last(self) -> str:
        """Run the most recent undo and drop it. Raises NothingToUndo when empty."""
        with self._lock:
            if not self._entries:
                raise NothingToUndo("Nothing to undo.")
            entry = self._entries.pop()
        return self._run(entry)

    def undo_entry(self, entry_id: str) -> str:
        with self._lock:
            idx = next((i for i, e in enumerate(self._entries) if e.id == entry_id), None)
            if idx is None:
                raise NothingToUndo(f"No undo entry {entry_id}.")
            entry = self._entries.pop(idx)
        return self._run(entry)

    def undo_task(self, task_id: str) -> list[str]:
        """Undo every entry of a task, newest first. Failures are reported, not raised."""
        with self._lock:
            mine = [e for e in self._entries if e.task_id == task_id]
            self._entries = [e for e in self._entries if e.task_id != task_id]
        messages: list[str] = []
        for entry in reversed(mine):
            try:
                messages.append(self._run(entry))
            except Exception as e:  # keep going with the remaining entries
                logger.warning("Undo of '%s' failed: %s", entry.description, e)
                messages.append(f"Could not undo {entry.description}: {e}")
        return messages

    @staticmethod
    def _run(entry: UndoEntry) -> str:
        if entry.undo is None:
            return f"{entry.description} cannot be undone automatically."
        result = entry.undo()
        message = str(result) if result else f"Undid: {entry.description}"
        logger.info("Undo performed: %s", message)
        return message
