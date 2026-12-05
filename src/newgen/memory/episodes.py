"""Searching past conversations: "what did I decide about the database last week?"

Every exchange in conversations.db (user message + reply) becomes a searchable episode in
memories.db, embedded with the same model as semantic memory. The index catches up from
conversations.db when a search runs, so answering a request never pays for indexing.

`memory.search(query, when)` returns the best matching exchanges with their dates; the model
reads them and answers. `when` takes phrases like "yesterday", "last week", "in September".
"""

from __future__ import annotations

import calendar
import logging
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Generator

import numpy as np

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

MIN_SCORE = 0.2
EPISODE_CHARS = 600        # text embedded per exchange
SHOW_CHARS = 280           # text shown per side in results
_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "are", "my", "i", "me", "to", "of", "and", "in", "on", "for", "what", "do",
         "did", "you", "your", "it", "that", "this", "with", "at", "be", "about", "we", "was", "were"}

Embed = Callable[[list[str]], "np.ndarray | None"]


def parse_when(text: str, now: datetime | None = None) -> tuple[datetime, datetime] | None:
    """A time phrase as a (start, end) window, or None when there's no time in it."""
    now = now or datetime.now()
    low = (text or "").lower().strip()
    if not low:
        return None
    m = re.search(r"\b(\d{1,3})\s+days?\s+ago\b", low)
    if m:
        day = (now - timedelta(days=int(m.group(1)))).replace(hour=0, minute=0, second=0, microsecond=0)
        return day, day + timedelta(days=1)
    if re.search(r"\byesterday\b|\blast\s+night\b", low):
        day = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return day, day + timedelta(days=1)
    for word in _WORD.findall(low):
        month = _MONTHS.get(word)
        if not month:
            continue
        if word == "may" and not re.search(r"\b(?:in|during|last|since)\s+may\b", low):
            continue  # "may" is usually the verb
        year = now.year if month <= now.month else now.year - 1  # the most recent such month
        start = datetime(year, month, 1)
        end = datetime(year + (month == 12), month % 12 + 1, 1)
        return start, end
    from newgen.executor.search_actions import parse_query

    _, days, _ = parse_query(low)
    if days:
        return now - timedelta(days=days), now + timedelta(minutes=1)
    return None


@contextmanager
def _connect(path: str) -> Generator[sqlite3.Connection, None, None]:
    """Commit and close (sqlite3's own context manager commits but leaves the file open)."""
    conn = sqlite3.connect(path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def _clip(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"</?speak>", "", text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class EpisodeIndex:
    def __init__(self, conversations_db: Path | str, index_db: Path | str, embed: Embed | None = None) -> None:
        self.conversations_db = str(conversations_db)
        self.index_db = str(index_db)
        self._embed = embed or (lambda texts: None)
        self._lock = threading.Lock()
        Path(self.index_db).parent.mkdir(parents=True, exist_ok=True)
        with _connect(self.index_db) as db:
            db.execute("CREATE TABLE IF NOT EXISTS episodes (msg_id INTEGER PRIMARY KEY, session TEXT, ts REAL, "
                       "user TEXT NOT NULL, assistant TEXT NOT NULL, embedding BLOB)")
            db.execute("CREATE INDEX IF NOT EXISTS episodes_ts ON episodes(ts)")

    # ------------------------------------------------------------- indexing

    def sync(self) -> int:
        """Index exchanges added to conversations.db since the last sync; embed any rows that
        were stored before the embedding model was ready. Returns how many were added."""
        with self._lock:
            with _connect(self.index_db) as db:
                last = db.execute("SELECT COALESCE(MAX(msg_id), 0) FROM episodes").fetchone()[0]
            try:
                with _connect(self.conversations_db) as conv:
                    newest = conv.execute("SELECT COALESCE(MAX(id), 0) FROM messages").fetchone()[0]
                    if newest < last:  # the history was wiped and restarted: start over
                        with _connect(self.index_db) as db:
                            db.execute("DELETE FROM episodes")
                        last = 0
                    rows = conv.execute("SELECT id, session_id, role, content, timestamp FROM messages WHERE id > ? "
                                        "ORDER BY id", (last,)).fetchall()
            except sqlite3.Error as e:
                logger.debug("No conversations to index: %s", e)
                rows = []
            pairs: list[tuple[int, str, float, str, str]] = []
            pending: tuple[int, str, float, str] | None = None
            for msg_id, session, role, content, ts in rows:
                if role == "user":
                    pending = (msg_id, session, ts, content)
                elif pending is not None and session == pending[1]:
                    pairs.append((pending[0], session, pending[2], pending[3], content))
                    pending = None
            vecs = self._embed([self._doc(u, a) for *_, u, a in pairs]) if pairs else None
            with _connect(self.index_db) as db:
                db.executemany("INSERT OR REPLACE INTO episodes VALUES (?, ?, ?, ?, ?, ?)",
                               [(i, s, t, u, a, vecs[n].tobytes() if vecs is not None else None)
                                for n, (i, s, t, u, a) in enumerate(pairs)])
                self._embed_missing(db)
            return len(pairs)

    def _embed_missing(self, db: sqlite3.Connection) -> None:
        probe = self._embed(["probe"])
        if probe is None:
            return
        rows = db.execute("SELECT msg_id, user, assistant FROM episodes WHERE embedding IS NULL "
                          "OR length(embedding) != ?", (probe[0].nbytes,)).fetchall()
        for start in range(0, len(rows), 256):
            chunk = rows[start:start + 256]
            vecs = self._embed([self._doc(u, a) for _, u, a in chunk])
            if vecs is None:
                return
            db.executemany("UPDATE episodes SET embedding = ? WHERE msg_id = ?",
                           [(v.tobytes(), i) for (i, _, _), v in zip(chunk, vecs)])

    @staticmethod
    def _doc(user: str, assistant: str) -> str:
        return _clip(f"User: {user}\nAssistant: {assistant}", EPISODE_CHARS)

    # --------------------------------------------------------------- search

    def search(self, query: str, when: str = "", k: int = 5, now: datetime | None = None) -> list[dict[str, Any]]:
        self.sync()
        window = parse_when(when, now) if when else None
        sql, params = "SELECT msg_id, ts, user, assistant, embedding FROM episodes", []
        if window:
            sql += " WHERE ts >= ? AND ts < ?"
            params = [window[0].timestamp(), window[1].timestamp()]
        with _connect(self.index_db) as db:
            rows = db.execute(sql + " ORDER BY ts", params).fetchall()
        if not rows:
            return []
        if not query.strip():  # "what did we talk about yesterday?": the window, newest last
            return [self._hit(r, 1.0) for r in rows[-k:]]
        qvec = self._embed([query])
        qwords = _words(query)
        scored = []
        for row in rows:
            blob = row[4]
            if qvec is not None and blob is not None and len(blob) == qvec[0].nbytes:
                score = float(np.dot(qvec[0], np.frombuffer(blob, dtype=np.float32)))
            else:
                words = _words(row[2] + " " + row[3])
                score = len(qwords & words) / max(1, len(qwords)) * 0.6 if qwords else 0.0
            scored.append((score, row))
        # Best first; between equal scores the newest, so a repeated request shows its latest run.
        scored.sort(key=lambda x: (round(x[0], 3), x[1][1]), reverse=True)
        hits: list[dict[str, Any]] = []
        seen: set[str] = set()
        for score, row in scored:
            if score < MIN_SCORE or len(hits) >= k:
                break
            key = re.sub(r"\W+", " ", row[2].lower()).strip()[:120]
            if key in seen:  # the same request asked again
                continue
            seen.add(key)
            hits.append(self._hit(row, score))
        return sorted(hits, key=lambda h: h["ts"])

    @staticmethod
    def _hit(row: tuple[Any, ...], score: float) -> dict[str, Any]:
        return {"id": row[0], "ts": row[1], "user": row[2], "assistant": row[3], "score": round(score, 3)}

    def clear(self) -> None:
        with self._lock, _connect(self.index_db) as db:
            db.execute("DELETE FROM episodes")


class ConversationSearchTool:
    """`memory.search` for the agent."""

    def __init__(self, index: EpisodeIndex) -> None:
        self.index = index

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [ToolDescriptor(
            name="memory.search",
            description="Search earlier conversations with the user, e.g. what was decided or discussed before "
                        "(target = what to look for, value = optional time like 'last week').",
            risk_tier=RiskTier.LOW, inputs=["target", "value"], required_inputs=[])]

    def handlers(self) -> dict[str, Callable[..., ToolResult]]:
        return {"memory.search": self.search}

    def search(self, target: str = "", value: str = "") -> ToolResult:
        if not target.strip() and not value.strip():
            raise ToolError("Say what to look for, or when (e.g. 'yesterday').")
        if value.strip() and parse_when(value) is None:
            raise ToolError(f"Couldn't understand the time '{value}'. Try 'yesterday', 'last week' or a month name.")
        hits = self.index.search(target, value)
        about = f"'{target}'" if target.strip() else "anything"
        if not hits:
            return ToolResult(text=f"No earlier conversation matches {about}"
                                   + (f" ({value})" if value.strip() else "") + ".",
                              kind=ResultKind.TEXT, title="Conversation search", data={"hits": 0})
        lines = [f"Earlier conversations about {about}" + (f" ({value})" if value.strip() else "") + ":"]
        for h in hits:
            when = datetime.fromtimestamp(h["ts"]).strftime("%a %d %b %Y, %H:%M")
            lines.append(f'- {when}: the user said "{_clip(h["user"], SHOW_CHARS)}"; '
                         f'you answered "{_clip(h["assistant"], SHOW_CHARS)}"')
        return ToolResult(text="\n".join(lines), kind=ResultKind.TEXT, title="Conversation search",
                          data={"hits": len(hits)})
