"""Keeps the thread of a conversation across restarts and long chats.

The agent loop sends its last few turns in full. This module adds two things:

* After a restart, the turns from the previous chat come back if it ended recently
  (default: within 6 hours), so "he is very cute" still knows who "he" is.
* Turns that fall out of the window are not simply lost: each becomes one short line
  in a digest ("User: ... → You: ...") that goes with every request.

The digest is built from the text already stored, without a model call. A local-model
summary would compete with the user's next request for the same llama-server slot.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from typing import Any

logger = logging.getLogger(__name__)

RESTORE_WITHIN_HOURS = 6.0
RESTORE_TURNS = 4          # turns restored in full (matches the loop's window)
DIGEST_LINES = 8           # older turns kept as one line each
USER_CHARS = 140
ANSWER_CHARS = 170
RESTORED_TEXT_CHARS = 1_500

_SELECTED = re.compile(r"\n\nText the user selected.*", re.S)
_SPEAK = re.compile(r"</?speak>")
_SPACES = re.compile(r"\s+")


def _clip(text: str, limit: int) -> str:
    text = _SPACES.sub(" ", _SPEAK.sub("", text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _tool_note(turn: list[dict[str, Any]]) -> str:
    """'file_write Desktop\\notes.txt, web_search' — what the turn did, briefly."""
    notes: list[str] = []
    for msg in turn:
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            name = fn.get("name") or call.get("name") or ""
            args = fn.get("arguments") if fn else call.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            first = next((str(v) for v in (args or {}).values() if isinstance(v, (str, int, float))), "")
            notes.append(f"{name} {_clip(first, 50)}".strip())
    return ", ".join(notes[:3])


def digest_line(turn: list[dict[str, Any]]) -> str:
    """One line for a finished turn: what the user said, what was done, what was answered."""
    user = next((str(m.get("content") or "") for m in turn if m.get("role") == "user"), "")
    user = _SELECTED.sub(" [with selected text]", user)
    answer = ""
    for msg in reversed(turn):
        if msg.get("role") == "assistant" and msg.get("content"):
            answer = str(msg["content"])
            break
    line = f'- User: "{_clip(user, USER_CHARS)}"'
    tools = _tool_note(turn)
    if tools:
        line += f" (you used: {tools})"
    if answer:
        line += f' → You: "{_clip(answer, ANSWER_CHARS)}"'
    return line


class ConversationContext:
    """Restores recent turns from the conversation store and keeps a digest of older ones."""

    def __init__(self, store: Any, current_session: str | None = None,
                 restore_within_hours: float = RESTORE_WITHIN_HOURS,
                 restore_turns: int = RESTORE_TURNS, digest_lines: int = DIGEST_LINES) -> None:
        self._store = store
        self._session = current_session
        self._within = restore_within_hours
        self._restore_turns = restore_turns
        self._max_lines = digest_lines
        self._lines: list[str] = []
        self.restored_last_time: float | None = None  # when the restored chat's last message was sent

    # ------------------------------------------------------------- restoring

    def restored_turns(self, now: float | None = None) -> list[list[dict[str, Any]]]:
        """The previous chat's last turns as agent-loop history (oldest first), if that chat
        ended within the restore window. Older turns from the window go into the digest."""
        if self._within <= 0 or self._store is None:
            return []
        now = time.time() if now is None else now
        try:
            rows = self._recent_rows(now - self._within * 3600)
        except Exception as e:
            logger.debug("Could not restore the conversation: %s", e)
            return []
        turns = self._pair(rows)
        if not turns:
            return []
        self.restored_last_time = float(rows[-1][2])
        keep = turns[-self._restore_turns:] if self._restore_turns > 0 else []
        older = turns[: len(turns) - len(keep)]
        self._lines = [digest_line(t) for t in older][-self._max_lines:]
        logger.info("Restored %d earlier turns (%d more in the digest)", len(keep), len(self._lines))
        return keep

    def _recent_rows(self, since: float) -> list[tuple[str, str, float]]:
        limit = (self._restore_turns + self._max_lines) * 2 + 2
        query = ("SELECT role, content, timestamp FROM messages WHERE timestamp >= ?"
                 + (" AND session_id != ?" if self._session else "")
                 + " ORDER BY timestamp DESC, id DESC LIMIT ?")
        params: tuple[Any, ...] = (since, self._session, limit) if self._session else (since, limit)
        with sqlite3.connect(self._store.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        rows.reverse()
        return rows

    @staticmethod
    def _pair(rows: list[tuple[str, str, float]]) -> list[list[dict[str, Any]]]:
        turns: list[list[dict[str, Any]]] = []
        pending_user: str | None = None
        for role, content, _ts in rows:
            if role == "user":
                pending_user = content
            elif role in ("agent", "assistant") and pending_user is not None:
                turns.append([{"role": "user", "content": _clip_keep_lines(pending_user, RESTORED_TEXT_CHARS)},
                              {"role": "assistant", "content": _clip_keep_lines(content, RESTORED_TEXT_CHARS)}])
                pending_user = None
        return turns

    # --------------------------------------------------------------- digest

    def note_dropped(self, turn: list[dict[str, Any]]) -> None:
        """A turn fell out of the loop's window; keep one line of it."""
        try:
            self._lines.append(digest_line(turn))
        except Exception as e:
            logger.debug("Digest line skipped: %s", e)
            return
        self._lines = self._lines[-self._max_lines:]

    def digest(self) -> str:
        return "\n".join(self._lines)

    def clear(self) -> None:
        self._lines.clear()


def _clip_keep_lines(text: str, limit: int) -> str:
    text = _SPEAK.sub("", text or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
