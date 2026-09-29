"""Working memory — session-scoped context for the current task (TRD §3.8).

Phase 0: Simple in-memory store for the current session.
Phase 1: Extended with preference memory (confidence-scored, decaying).

Working memory holds:
    - Recent task summaries (for conversational context)
    - Current session metadata
    - Temporary data needed by multi-step tasks
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class TaskSummary:
    """Compact summary of a completed task for memory."""

    task_id: str
    raw_input: str
    result_summary: str
    success: bool
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class WorkingMemory:
    """Session-scoped working memory.

    Keeps a rolling window of recent task summaries for conversational context.
    Cleared when the session ends.

    Usage:
        memory = WorkingMemory(max_recent=20)
        memory.add_task_summary(summary)
        context = memory.get_recent_context()
    """

    def __init__(self, max_recent: int = 20) -> None:
        """Initialize working memory.

        Args:
            max_recent: Maximum number of recent task summaries to retain.
        """
        self._recent_tasks: deque[TaskSummary] = deque(maxlen=max_recent)
        self._session_data: dict[str, Any] = {}
        self._temp_data: dict[str, Any] = {}  # Per-task temporary data
        self._created_at = datetime.now(timezone.utc)

        logger.info("Working memory initialized (max_recent=%d)", max_recent)

    def add_task_summary(self, summary: TaskSummary) -> None:
        """Record a completed task summary.

        Args:
            summary: Compact summary of the completed task.
        """
        self._recent_tasks.append(summary)
        logger.debug(
            "Added task summary: '%s' (success=%s)",
            summary.raw_input[:50],
            summary.success,
        )

    def get_recent_context(self, limit: int = 5) -> list[dict[str, Any]]:
        """Get recent task summaries as context dicts.

        Args:
            limit: Maximum number of recent tasks to return.

        Returns:
            List of task summary dicts, most recent first.
        """
        recent = list(self._recent_tasks)[-limit:]
        recent.reverse()
        return [
            {
                "input": s.raw_input,
                "result": s.result_summary,
                "success": s.success,
            }
            for s in recent
        ]

    def set_session_data(self, key: str, value: Any) -> None:
        """Store persistent session data (survives across tasks).

        Args:
            key: Data key.
            value: Data value.
        """
        self._session_data[key] = value

    def get_session_data(self, key: str, default: Any = None) -> Any:
        """Retrieve session data.

        Args:
            key: Data key.
            default: Default value if key not found.
        """
        return self._session_data.get(key, default)

    def set_temp(self, task_id: str, key: str, value: Any) -> None:
        """Store temporary per-task data (cleared when task completes).

        Args:
            task_id: The task this data belongs to.
            key: Data key.
            value: Data value.
        """
        if task_id not in self._temp_data:
            self._temp_data[task_id] = {}
        self._temp_data[task_id][key] = value

    def get_temp(self, task_id: str, key: str, default: Any = None) -> Any:
        """Retrieve temporary per-task data."""
        return self._temp_data.get(task_id, {}).get(key, default)

    def clear_temp(self, task_id: str) -> None:
        """Clear temporary data for a completed task."""
        self._temp_data.pop(task_id, None)

    def clear(self) -> None:
        """Clear all working memory (session end)."""
        self._recent_tasks.clear()
        self._session_data.clear()
        self._temp_data.clear()
        logger.info("Working memory cleared")

    @property
    def task_count(self) -> int:
        """Number of tasks in recent memory."""
        return len(self._recent_tasks)


