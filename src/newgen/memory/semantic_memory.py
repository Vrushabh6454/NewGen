"""Long-term semantic memory: things the user wants remembered, recalled by meaning.

The agent saves lasting facts and preferences with the `memory.remember` tool
("I work as a data analyst", "save reports in D:\\work"). Each turn, the few most
relevant memories for the user's message are added to the model's context.

Embeddings come from model2vec (static embeddings: ~1 ms per sentence, numpy only).
The model loads in the background; until it's ready, or if model2vec isn't
installed, recall falls back to word overlap. Storage is one SQLite table with
the vectors as blobs; a brute-force cosine search is instant at personal scale.
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

DEFAULT_PATH = Path.home() / ".newgen" / "memories.db"
EMBED_MODEL = "minishlab/potion-base-32M"  # best recall in our test set; ~130 MB, loads in ~0.5 s
RECALL_MIN_SCORE = 0.25      # cosine; unrelated text scores ~0.1–0.2 with this model
DUPLICATE_SCORE = 0.9        # a new memory this similar replaces the old one
FORGET_SCORE = 0.5           # memories at least this close to a "forget ..." request are removed
CONTEXT_WEIGHT = 0.8         # the previous message counts a little less than the current one
PROFILE_LIMIT = 12           # profile memories sent with every request
KINDS = ("profile", "preference", "note")
SOURCES = ("user", "agent", "extracted")
_COLUMNS = {"kind": "TEXT NOT NULL DEFAULT 'note'", "source": "TEXT NOT NULL DEFAULT 'agent'",
            "topic": "TEXT", "last_used": "REAL"}
# Facts found by the regex extractor (memory/fact_extractor.py), as sentences.
_TOPIC_SENTENCES = {"user_name": "The user's name is {}.", "user_age": "The user is {} years old.",
                    "location": "The user lives in {}.", "occupation": "The user works as {}."}
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "are", "my", "i", "me", "to", "of", "and", "in", "on", "for", "what", "do",
         "does", "you", "your", "it", "that", "this", "with", "at", "be", "as", "user", "user's", "s"}

Embedder = Callable[[list[str]], np.ndarray]


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


class SemanticMemory:
    def __init__(self, path: Path | None = None, embedder: Embedder | None = None, load_model: bool = True) -> None:
        self.path = Path(path) if path else DEFAULT_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._embedder = embedder
        self._lock = threading.Lock()
        self._loading = False
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, text TEXT NOT NULL, "
                       "created REAL NOT NULL, embedding BLOB)")
            have = {row[1] for row in db.execute("PRAGMA table_info(memories)")}
            for name, decl in _COLUMNS.items():
                if name not in have:  # older memories.db: add the column, keep the rows
                    db.execute(f"ALTER TABLE memories ADD COLUMN {name} {decl}")
        if embedder is None and load_model:
            self.load_model_in_background()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    # ------------------------------------------------------------- embeddings

    @property
    def ready(self) -> bool:
        return self._embedder is not None

    def load_model_in_background(self) -> None:
        if self._embedder is not None or self._loading:
            return
        self._loading = True

        def load() -> None:
            try:
                from model2vec import StaticModel  # type: ignore[import-not-found]

                t0 = time.monotonic()
                model = StaticModel.from_pretrained(EMBED_MODEL)
                self._embedder = lambda texts: np.asarray(model.encode(texts), dtype=np.float32)
                self._backfill()
                logger.info("Semantic memory ready (%.1fs)", time.monotonic() - t0)
            except Exception as e:
                logger.info("Semantic memory uses word matching (embeddings unavailable: %s)", e)
            finally:
                self._loading = False

        threading.Thread(target=load, name="memory-embeddings", daemon=True).start()

    def _embed(self, texts: list[str]) -> np.ndarray | None:
        if self._embedder is None:
            return None
        vecs = self._embedder(texts)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.where(norms == 0, 1, norms)

    def _backfill(self) -> None:
        """Embed memories saved while the model wasn't loaded, or by a different model
        (their vectors have another size)."""
        probe = self._embed(["probe"])
        size = probe.nbytes if probe is not None else 0
        with self._lock, self._connect() as db:
            rows = db.execute("SELECT id, text FROM memories WHERE embedding IS NULL OR length(embedding) != ?",
                              (size,)).fetchall()
            if not rows:
                return
            vecs = self._embed([t for _, t in rows])
            if vecs is None:
                return
            db.executemany("UPDATE memories SET embedding = ? WHERE id = ?",
                           [(v.tobytes(), i) for (i, _), v in zip(rows, vecs)])

    # ---------------------------------------------------------------- storage

    def all(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("SELECT id, text, created, kind, source, topic, last_used FROM memories "
                              "ORDER BY created").fetchall()
        return [{"id": i, "text": t, "created": c, "kind": k, "source": s, "topic": tp, "last_used": u}
                for i, t, c, k, s, tp, u in rows]

    def profile(self, limit: int = PROFILE_LIMIT) -> list[str]:
        """Who the user is (name, family, pets, job...): shown with every request."""
        with self._connect() as db:
            rows = db.execute("SELECT text FROM memories WHERE kind = 'profile' "
                              "ORDER BY COALESCE(last_used, created) DESC, created DESC LIMIT ?",
                              (limit,)).fetchall()
        return [t for (t,) in reversed(rows)]

    def _scored(self, query: str, kinds: tuple[str, ...] | None = None) -> list[tuple[float, str, str]]:
        with self._lock, self._connect() as db:
            rows = db.execute("SELECT id, text, embedding, kind, created, last_used FROM memories").fetchall()
        rows = [r for r in rows if kinds is None or r[3] in kinds]
        if not rows:
            return []
        qvec = self._embed([query])
        out: list[tuple[float, str, str]] = []
        qwords = _words(query)
        now = time.time()
        for mem_id, text, blob, _kind, created, last_used in rows:
            if qvec is not None and blob is not None and len(blob) == qvec[0].nbytes:
                score = float(np.dot(qvec[0], np.frombuffer(blob, dtype=np.float32)))
            else:  # word overlap (Jaccard-like), scaled to compare with the cosine threshold
                words = _words(text)
                score = len(qwords & words) / max(1, min(len(qwords), len(words))) * 0.6 if qwords else 0.0
            # Between equally relevant memories, prefer recent and recently used ones.
            age_days = max(0.0, now - max(created or 0.0, last_used or 0.0)) / 86400
            score += 0.02 * math.exp(-age_days / 30)
            out.append((score, mem_id, text))
        return sorted(out, reverse=True)

    def remember(self, text: str, kind: str = "note", source: str = "agent",
                 topic: str | None = None) -> tuple[str, bool]:
        """Save a memory. Returns (id, replaced_existing).

        A memory with the same `topic` (extracted facts: "user_name"...) or one that is
        near-identical replaces the old one."""
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            raise ValueError("empty memory")
        kind = kind if kind in KINDS else "note"
        source = source if source in SOURCES else "agent"
        same: str | None = None
        if topic:
            with self._connect() as db:
                row = db.execute("SELECT id FROM memories WHERE topic = ?", (topic,)).fetchone()
            same = row[0] if row else None
        if same is None:
            best = self._scored(text)[:1]
            if best and best[0][0] >= DUPLICATE_SCORE:
                same = best[0][1]
                if source == "extracted":
                    # The model or the user already saved this, in better words: keep their
                    # text, just mark it as a profile fact for this topic.
                    with self._lock, self._connect() as db:
                        db.execute("UPDATE memories SET kind = ?, topic = COALESCE(?, topic) WHERE id = ?",
                                   (kind, topic, same))
                    return same, True
        vec = self._embed([text])
        blob = vec[0].tobytes() if vec is not None else None
        with self._lock, self._connect() as db:
            if same is not None:
                db.execute("UPDATE memories SET text = ?, created = ?, embedding = ?, kind = ?, source = ?, "
                           "topic = COALESCE(?, topic) WHERE id = ?",
                           (text, time.time(), blob, kind, source, topic, same))
                return same, True
            mem_id = uuid.uuid4().hex[:8]
            db.execute("INSERT INTO memories (id, text, created, embedding, kind, source, topic) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?)", (mem_id, text, time.time(), blob, kind, source, topic))
            return mem_id, False

    def recall(self, query: str, k: int = 3, min_score: float = RECALL_MIN_SCORE, context: str = "",
               kinds: tuple[str, ...] | None = None) -> list[str]:
        """The memories most related to `query`. `context` (the previous message) also counts,
        a little less, so "he is very cute" still finds the memory about the user's dog."""
        best: dict[str, tuple[float, str]] = {}
        for text, weight in ((query, 1.0), (context, CONTEXT_WEIGHT)):
            if not text.strip():
                continue
            for score, mem_id, mem_text in self._scored(text, kinds):
                score *= weight
                if score > best.get(mem_id, (-1.0, ""))[0]:
                    best[mem_id] = (score, mem_text)
        ranked = sorted(((sc, i, t) for i, (sc, t) in best.items()), reverse=True)
        hits = [(i, t) for sc, i, t in ranked[:k] if sc >= min_score]
        if hits:
            self._touch([i for i, _ in hits])
        return [t for _, t in hits]

    def _touch(self, ids: list[str]) -> None:
        try:
            with self._lock, self._connect() as db:
                db.executemany("UPDATE memories SET last_used = ? WHERE id = ?", [(time.time(), i) for i in ids])
        except sqlite3.Error as e:
            logger.debug("Could not mark memories used: %s", e)

    def update(self, mem_id: str, text: str, kind: str | None = None) -> bool:
        """Edit a memory's text (and kind) from the review list."""
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return self.delete(mem_id)
        vec = self._embed([text])
        blob = vec[0].tobytes() if vec is not None else None
        with self._lock, self._connect() as db:
            cur = db.execute("UPDATE memories SET text = ?, embedding = ?, source = 'user', "
                             "kind = COALESCE(?, kind) WHERE id = ?",
                             (text, blob, kind if kind in KINDS else None, mem_id))
            return cur.rowcount > 0

    def delete(self, mem_id: str) -> bool:
        with self._lock, self._connect() as db:
            return db.execute("DELETE FROM memories WHERE id = ?", (mem_id,)).rowcount > 0

    def forget(self, query: str) -> list[str]:
        """Delete memories matching `query`: one by id, or every memory close in meaning
        ("forget everything about my dog")."""
        with self._lock, self._connect() as db:
            row = db.execute("SELECT text FROM memories WHERE id = ?", (query.strip(),)).fetchone()
            if row:
                db.execute("DELETE FROM memories WHERE id = ?", (query.strip(),))
                return [row[0]]
        matches = [(sc, i, t) for sc, i, t in self._scored(query) if sc >= FORGET_SCORE]
        if not matches:
            return []
        with self._lock, self._connect() as db:
            db.executemany("DELETE FROM memories WHERE id = ?", [(i,) for _, i, _ in matches])
        return [t for _, _, t in matches]

    def clear_topics(self) -> None:
        with self._lock, self._connect() as db:
            db.execute("DELETE FROM memories WHERE topic IS NOT NULL")


class ProfileFacts:
    """Keeps the old FactMemory API (`set_fact`, `get_all_facts`...) for the legacy pipeline,
    and mirrors every fact into semantic memory as a `profile` memory, so the agent loop
    has one store. Existing facts are copied over once, on creation."""

    def __init__(self, legacy: Any, memory: SemanticMemory) -> None:
        self._legacy = legacy
        self._memory = memory
        try:
            for topic, value in legacy.get_all_facts().items():
                self._mirror(topic, value)
        except Exception as e:
            logger.debug("Fact migration skipped: %s", e)

    def _mirror(self, topic: str, value: str) -> None:
        sentence = _TOPIC_SENTENCES.get(topic, topic.replace("_", " ").capitalize() + ": {}.").format(value)
        self._memory.remember(sentence, kind="profile", source="extracted", topic=topic)

    def set_fact(self, topic: str, value: str, confidence: float = 1.0) -> None:
        self._legacy.set_fact(topic, value, confidence)
        if confidence >= 0.5:
            try:
                self._mirror(topic.lower(), value)
            except Exception as e:
                logger.debug("Fact not mirrored: %s", e)

    def clear_all(self) -> None:
        self._legacy.clear_all()
        self._memory.clear_topics()

    def __getattr__(self, name: str) -> Any:  # get_fact, get_all_facts, db_path...
        return getattr(self._legacy, name)


class MemoryTools:
    """`memory.remember` / `memory.forget` for the agent."""

    def __init__(self, memory: SemanticMemory) -> None:
        self.memory = memory

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(name="memory.remember", description="Save a lasting fact or preference about the user "
                           "so you can use it in future conversations (target = the fact, as a full sentence; "
                           "value = kind: profile, preference or note).",
                           risk_tier=RiskTier.LOW, inputs=["target", "value"], required_inputs=["target"]),
            ToolDescriptor(name="memory.forget", description="Forget a saved fact (target = words from it).",
                           risk_tier=RiskTier.LOW, inputs=["target"], required_inputs=["target"]),
        ]

    def handlers(self) -> dict[str, Callable[..., ToolResult]]:
        return {"memory.remember": self.remember, "memory.forget": self.forget}

    def remember(self, target: str = "", value: str = "") -> ToolResult:
        if not target.strip():
            raise ToolError("Nothing to remember.")
        kind = (value or "").strip().lower()
        kind = kind if kind in KINDS else "note"
        _, replaced = self.memory.remember(target, kind=kind, source="agent")
        verb = "Updated" if replaced else "Remembered"
        return ToolResult(text=f"{verb}: {target.strip()}", kind=ResultKind.TEXT, title="Memory",
                          data={"memory": target.strip(), "replaced": replaced, "kind": kind})

    def forget(self, target: str = "", value: str = "") -> ToolResult:
        removed = self.memory.forget(target)
        if not removed:
            raise ToolError(f"No saved memory matches '{target}'.")
        return ToolResult(text="Forgot: " + " | ".join(removed), kind=ResultKind.TEXT, title="Memory",
                          data={"forgotten": removed[0], "all_forgotten": removed})
