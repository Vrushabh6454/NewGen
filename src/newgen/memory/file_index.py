"""Searching inside the user's files by meaning: "find the doc where I wrote about the budget".

Opt-in (⚙ → "Search inside files"). A background thread reads text, Markdown, Python, CSV,
Word and PDF files (up to 2 MB) in the chosen folders (default: Documents and Desktop), splits
them into ~500-character passages, embeds them with the semantic-memory model and stores
them in memories.db. Only new or changed files are read again (by modified time and size);
deleted files are dropped. Indexing pauses while NewGen is working on a task. Nothing leaves
the PC.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Generator

import numpy as np

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError

logger = logging.getLogger(__name__)

EXTENSIONS = {".txt", ".md", ".py", ".csv", ".docx", ".pdf"}
MAX_BYTES = 2 * 1024 * 1024
CHUNK_CHARS = 500
CHUNK_OVERLAP = 80
MAX_CHUNKS_PER_FILE = 400
MIN_SCORE = 0.25
KEYWORD_WEIGHT = 0.35      # added for the share of the query's words found in a passage
CANDIDATES = 60            # passages taken from each of the two searches before blending
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "are", "my", "i", "me", "to", "of", "and", "in", "on", "for", "what", "do",
         "does", "how", "about", "with", "that", "this", "it", "where", "which", "find", "doc", "document", "file"}
RESCAN_SECONDS = 30 * 60
SKIP_DIRS = {"node_modules", ".git", "__pycache__", ".venv", "venv", "appdata", "$recycle.bin", ".cache",
             "site-packages", "dist", "build"}

Embed = Callable[[list[str]], "np.ndarray | None"]


def default_folders() -> list[Path]:
    home = Path.home()
    out = []
    for name in ("Documents", "Desktop"):
        for base in (home / "OneDrive" / name, home / name):  # OneDrive-backed folders first
            if base.is_dir():
                out.append(base)
                break
    return out


@contextmanager
def _connect(path: str) -> Generator[sqlite3.Connection, None, None]:
    conn = sqlite3.connect(path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def extract_text(path: Path) -> str:
    """The file's text, or "" when it can't be read (or the reader library isn't installed)."""
    ext = path.suffix.lower()
    try:
        if ext in (".txt", ".md", ".py", ".csv"):
            return path.read_text(encoding="utf-8", errors="ignore")
        if ext == ".docx":
            import docx  # type: ignore[import-not-found]

            doc = docx.Document(str(path))
            parts = [p.text for p in doc.paragraphs]
            for table in doc.tables:
                for row in table.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
            return "\n".join(parts)
        if ext == ".pdf":
            from pypdf import PdfReader  # type: ignore[import-not-found]

            reader = PdfReader(str(path))
            return "\n".join((page.extract_text() or "") for page in reader.pages[:200])
    except ImportError:
        logger.debug("No reader installed for %s files", ext)
    except Exception as e:
        logger.debug("Couldn't read %s: %s", path, e)
    return ""


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """~size-character passages, cut at paragraph or sentence ends where possible."""
    text = re.sub(r"[ \t]+", " ", re.sub(r"\r\n?", "\n", text)).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    chunks: list[str] = []
    start = 0
    while start < len(text) and len(chunks) < MAX_CHUNKS_PER_FILE:
        end = min(len(text), start + size)
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > size // 2:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class FileIndex:
    def __init__(self, index_db: Path | str, embed: Embed, folders: list[Path] | None = None,
                 is_busy: Callable[[], bool] | None = None) -> None:
        self.index_db = str(index_db)
        self._embed = embed
        self.folders = [Path(f) for f in (folders if folders is not None else default_folders())]
        self._is_busy = is_busy or (lambda: False)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._matrix: tuple[np.ndarray, list[int]] | None = None  # cached embeddings for search
        self._lock = threading.Lock()
        self.last_scan: float | None = None
        Path(self.index_db).parent.mkdir(parents=True, exist_ok=True)
        with _connect(self.index_db) as db:
            db.execute("CREATE TABLE IF NOT EXISTS indexed_files (path TEXT PRIMARY KEY, mtime REAL, size INTEGER, "
                       "chunks INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS file_chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT, "
                       "chunk INTEGER, text TEXT, embedding BLOB)")
            db.execute("CREATE INDEX IF NOT EXISTS file_chunks_path ON file_chunks(path)")
            # Full-text index of the same passages, kept in sync by triggers.
            try:
                db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS file_fts USING fts5(text, content='file_chunks', "
                           "content_rowid='id')")
                db.execute("CREATE TRIGGER IF NOT EXISTS file_chunks_ai AFTER INSERT ON file_chunks BEGIN "
                           "INSERT INTO file_fts(rowid, text) VALUES (new.id, new.text); END")
                db.execute("CREATE TRIGGER IF NOT EXISTS file_chunks_ad AFTER DELETE ON file_chunks BEGIN "
                           "INSERT INTO file_fts(file_fts, rowid, text) VALUES ('delete', old.id, old.text); END")
                self._fts = True
            except sqlite3.Error as e:  # SQLite built without FTS5: meaning-only search
                logger.info("Keyword search unavailable: %s", e)
                self._fts = False

    # ------------------------------------------------------------ background

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="file-index", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.scan()
            except Exception as e:
                logger.warning("File indexing stopped early: %s", e)
            # Until a first full pass (e.g. the embedding model is still loading), retry soon.
            self._stop.wait(RESCAN_SECONDS if self.last_scan else 10)

    def _wait_while_busy(self) -> bool:
        """Pause while a task runs. Returns False when asked to stop."""
        while self._is_busy() and not self._stop.is_set():
            self._stop.wait(2.0)
        return not self._stop.is_set()

    # ------------------------------------------------------------ indexing

    def _files(self) -> Generator[Path, None, None]:
        for folder in self.folders:
            if not folder.is_dir():
                continue
            for root, dirs, files in os.walk(folder):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d.lower() not in SKIP_DIRS]
                for name in files:
                    if Path(name).suffix.lower() in EXTENSIONS and not name.startswith(("~$", ".")):
                        yield Path(root) / name

    def scan(self) -> dict[str, int]:
        """One pass: index new/changed files, drop deleted ones. Returns counts."""
        if self._embed(["probe"]) is None:
            return {"indexed": 0, "removed": 0, "skipped": 0}  # embedding model not ready yet
        with _connect(self.index_db) as db:
            known = {p: (m, s) for p, m, s in db.execute("SELECT path, mtime, size FROM indexed_files")}
        seen: set[str] = set()
        counts = {"indexed": 0, "removed": 0, "skipped": 0}
        for path in self._files():
            if self._stop.is_set() or not self._wait_while_busy():
                return counts
            key = str(path)
            seen.add(key)
            try:
                st = path.stat()
            except OSError:
                continue
            if st.st_size > MAX_BYTES or st.st_size == 0:
                counts["skipped"] += 1
                continue
            if known.get(key) == (st.st_mtime, st.st_size):
                continue
            self._index_file(path, st.st_mtime, st.st_size)
            counts["indexed"] += 1
            time.sleep(0.01)  # stay light on the CPU
        gone = [p for p in known if p not in seen and any(p.startswith(str(f)) for f in self.folders)]
        gone += [p for p in known if not any(p.startswith(str(f)) for f in self.folders)]  # folder removed
        if gone:
            with self._lock, _connect(self.index_db) as db:
                db.executemany("DELETE FROM file_chunks WHERE path = ?", [(p,) for p in gone])
                db.executemany("DELETE FROM indexed_files WHERE path = ?", [(p,) for p in gone])
            counts["removed"] = len(set(gone))
        if counts["indexed"] or counts["removed"]:
            self._matrix = None
            logger.info("File index: %s", counts)
        self.last_scan = time.time()
        return counts

    def _index_file(self, path: Path, mtime: float, size: int) -> None:
        chunks = chunk_text(extract_text(path))
        vecs = self._embed([f"{path.stem}: {c}" for c in chunks]) if chunks else None
        with self._lock, _connect(self.index_db) as db:
            db.execute("DELETE FROM file_chunks WHERE path = ?", (str(path),))
            if vecs is not None:
                db.executemany("INSERT INTO file_chunks (path, chunk, text, embedding) VALUES (?, ?, ?, ?)",
                               [(str(path), i, c, v.tobytes()) for i, (c, v) in enumerate(zip(chunks, vecs))])
            db.execute("INSERT OR REPLACE INTO indexed_files VALUES (?, ?, ?, ?)",
                       (str(path), mtime, size, len(chunks) if vecs is not None else 0))

    def stats(self) -> dict[str, Any]:
        with _connect(self.index_db) as db:
            files, chunks = db.execute("SELECT COUNT(*), COALESCE(SUM(chunks), 0) FROM indexed_files").fetchone()
        return {"files": files, "passages": chunks, "folders": [str(f) for f in self.folders],
                "running": self.running, "last_scan": self.last_scan}

    def clear(self) -> None:
        with self._lock, _connect(self.index_db) as db:
            db.execute("DELETE FROM file_chunks")
            db.execute("DELETE FROM indexed_files")
        self._matrix = None

    # ------------------------------------------------------------ search

    def _load_matrix(self) -> tuple[np.ndarray, list[int]]:
        if self._matrix is None:
            with _connect(self.index_db) as db:
                rows = db.execute("SELECT id, embedding FROM file_chunks WHERE embedding IS NOT NULL").fetchall()
            if rows:
                size = len(rows[0][1])
                rows = [r for r in rows if len(r[1]) == size]
                matrix = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1)
            else:
                matrix = np.zeros((0, 1), dtype=np.float32)
            self._matrix = (matrix, [r[0] for r in rows])
        return self._matrix

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        """Hybrid search: meaning (embeddings) plus the query's words (full-text index), so both
        "notes about the holiday budget" and an exact term like "wake word" find the passage."""
        qvec = self._embed([query]) if query.strip() else None
        if qvec is None:
            return []
        matrix, ids = self._load_matrix()
        if not ids or matrix.shape[1] != qvec.shape[1]:
            return []
        cosine = matrix @ qvec[0]
        row_of = {chunk_id: i for i, chunk_id in enumerate(ids)}
        candidates = {ids[i] for i in np.argsort(-cosine)[:CANDIDATES]}
        words = [w for w in _WORD.findall(query.lower()) if len(w) > 1 and w not in _STOP]
        with _connect(self.index_db) as db:
            if self._fts and words:
                match = " OR ".join(f'"{w}"' for w in words)
                try:
                    candidates |= {r[0] for r in db.execute(
                        "SELECT rowid FROM file_fts WHERE file_fts MATCH ? ORDER BY bm25(file_fts) LIMIT ?",
                        (match, CANDIDATES))}
                except sqlite3.Error as e:
                    logger.debug("Keyword search skipped: %s", e)
            marks = ",".join("?" * len(candidates))
            rows = db.execute(f"SELECT id, path, text FROM file_chunks WHERE id IN ({marks})",
                              list(candidates)).fetchall()
        scored = []
        for chunk_id, path, text in rows:
            if chunk_id not in row_of:
                continue
            low = text.lower()
            keyword = sum(1 for w in words if w in low) / len(words) if words else 0.0
            scored.append((float(cosine[row_of[chunk_id]]) + KEYWORD_WEIGHT * keyword, path, text))
        scored.sort(key=lambda x: x[0], reverse=True)
        hits: list[dict[str, Any]] = []
        seen_paths: set[str] = set()
        for score, path_text, text in scored:
            if score < MIN_SCORE or len(hits) >= k:
                break
            if path_text in seen_paths:  # best passage per file
                continue
            seen_paths.add(path_text)
            path = Path(path_text)
            try:
                st = path.stat()
            except OSError:
                continue  # deleted since the last scan
            hits.append({"path": str(path), "name": path.name, "snippet": text, "score": round(score, 3),
                         "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="minutes"),
                         "size": st.st_size})
        return hits


class FileContentSearchTool:
    """`file.search_content` for the agent."""

    def __init__(self, index_getter: Callable[[], FileIndex | None]) -> None:
        self._index = index_getter

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [ToolDescriptor(
            name="file.search_content",
            description="Find the user's documents by what they say inside (target = what the text is about).",
            risk_tier=RiskTier.LOW, inputs=["target"], required_inputs=["target"])]

    def handlers(self) -> dict[str, Callable[..., ToolResult]]:
        return {"file.search_content": self.search}

    def search(self, target: str = "", value: str = "") -> ToolResult:
        index = self._index()
        if index is None:
            raise ToolError("Searching inside files is off. The user can turn on \"Search inside files\" in "
                            "NewGen's settings (⚙). Meanwhile, file_search finds files by name.")
        if not target.strip():
            raise ToolError("Say what the document is about.")
        hits = index.search(target)
        if not hits:
            stats = index.stats()
            note = (" The index is still being built." if stats["files"] == 0 or stats["last_scan"] is None else "")
            return ToolResult(kind=ResultKind.SEARCH, title="0 files found",
                              text=f"No document passage matches '{target}'.{note}",
                              data={"hits": [], "query": target})
        lines = []
        for i, h in enumerate(hits, 1):
            snippet = re.sub(r"\s+", " ", h["snippet"])[:240]
            lines.append(f"{i}. {h['path']} (modified {h['modified'].replace('T', ' ')}): \"{snippet}\"")
        return ToolResult(kind=ResultKind.SEARCH, title=f"{len(hits)} files found", text="\n".join(lines),
                          data={"hits": hits, "query": target})
