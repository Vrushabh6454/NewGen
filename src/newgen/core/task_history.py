"""Task history that survives restarts: each task with its steps and final answer.

The notch's history drawer lists these entries; each one opens to show how the task ran:
    {id, input, status, result, created, duration_ms, model,
     steps: [{tool, target, ok, summary}]}
The newest 100 are kept in ~/.newgen/history.json (next to conversations.db).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

LIMIT = 100
RESULT_CHARS = 2_000
SUMMARY_CHARS = 240


class TaskHistory:
    def __init__(self, path: Path | str, limit: int = LIMIT) -> None:
        self.path = Path(path)
        self.limit = limit
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] | None = None

    def _load(self) -> list[dict[str, Any]]:
        if self._entries is None:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._entries = [e for e in data if isinstance(e, dict) and e.get("id")]
            except FileNotFoundError:
                self._entries = []
            except Exception as e:
                logger.warning("Task history unreadable, starting fresh: %s", e)
                self._entries = []
        return self._entries

    def record(self, entry: dict[str, Any]) -> None:
        """Add or replace (same id) an entry and save."""
        entry = clean_entry(entry)
        with self._lock:
            entries = [e for e in self._load() if e.get("id") != entry["id"]] + [entry]
            self._entries = entries[-self.limit:]
            self._save()

    def entries(self) -> list[dict[str, Any]]:
        """Newest first."""
        with self._lock:
            return list(reversed(self._load()))

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".history-", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._entries, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
        except Exception as e:
            logger.warning("Couldn't save task history: %s", e)


def clean_entry(entry: dict[str, Any]) -> dict[str, Any]:
    steps = []
    for s in entry.get("steps") or []:
        steps.append({"tool": str(s.get("tool") or ""), "target": str(s.get("target") or "")[:160],
                      "ok": bool(s.get("ok")), "summary": str(s.get("summary") or "")[:SUMMARY_CHARS]})
    return {**entry, "id": str(entry["id"]), "result": str(entry.get("result") or "")[:RESULT_CHARS],
            "steps": steps}
