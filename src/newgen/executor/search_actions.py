"""File search tool — "find the invoice pdf I downloaded last week".

Strategy: ask the Windows Search index (ADO over `Search.CollatorDSO` through
comtypes) first because it is instant; if that is unavailable, errors, or
returns nothing, fall back to a bounded `os.walk`-style scan over the user's
folders (depth <= 4, ~50k entries, 3 s budget). Natural-language queries are
parsed by `parse_query` into (name words, since_days, extensions).
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Query parsing
# ---------------------------------------------------------------------------

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".heic", ".tif", ".tiff"]
VIDEO_EXTS = [".mp4", ".mkv", ".mov", ".avi", ".webm", ".wmv", ".m4v"]
AUDIO_EXTS = [".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".wma"]
DOC_EXTS = [".docx", ".doc", ".odt", ".rtf"]
SHEET_EXTS = [".xlsx", ".xls", ".csv", ".ods"]
SLIDE_EXTS = [".pptx", ".ppt", ".odp", ".key"]
ARCHIVE_EXTS = [".zip", ".rar", ".7z", ".tar", ".gz"]
TEXT_EXTS = [".txt", ".md", ".log"]
INSTALLER_EXTS = [".exe", ".msi"]

_TYPE_WORDS: dict[str, list[str]] = {}
for _words, _exts in (
    (("pdf", "pdfs"), [".pdf"]),
    (("doc", "docs", "docx", "word", "document", "documents"), DOC_EXTS),
    (("image", "images", "photo", "photos", "picture", "pictures", "pic", "pics", "jpg", "jpeg", "png", "gif"), IMAGE_EXTS),
    (("screenshot", "screenshots", "screengrab", "screengrabs"), IMAGE_EXTS),
    (("video", "videos", "movie", "movies", "mp4", "clip", "clips", "recording", "recordings"), VIDEO_EXTS),
    (("spreadsheet", "spreadsheets", "excel", "xlsx", "xls", "csv", "sheet", "sheets", "workbook"), SHEET_EXTS),
    (("presentation", "presentations", "powerpoint", "pptx", "ppt", "slides", "slideshow", "deck"), SLIDE_EXTS),
    (("audio", "song", "songs", "music", "mp3", "wav", "podcast", "podcasts"), AUDIO_EXTS),
    (("zip", "zips", "archive", "archives", "rar", "tarball"), ARCHIVE_EXTS),
    (("txt", "text"), TEXT_EXTS),
    (("exe", "installer", "installers", "setup"), INSTALLER_EXTS),
):
    for _w in _words:
        _TYPE_WORDS[_w] = _exts

# Type words that are also useful as name words (Windows names screenshots "Screenshot ...").
_KEEP_AS_NAME = {
    "screenshot": "screenshot", "screenshots": "screenshot",
    "screengrab": "screen", "screengrabs": "screen",
    "recording": "recording", "recordings": "recording",
}

_TIME_PATTERNS: list[tuple[re.Pattern[str], int | None]] = [
    (re.compile(r"\b(?:in\s+the\s+|from\s+the\s+|over\s+the\s+)?(?:last|past|previous)\s+(\d{1,3})\s+days?\b"), None),
    (re.compile(r"\b(?:in\s+the\s+|from\s+the\s+|over\s+the\s+)?(?:last|past|previous)\s+(\d{1,2})\s+weeks?\b"), -7),
    (re.compile(r"\b(?:in\s+the\s+|from\s+the\s+|over\s+the\s+)?(?:last|past|previous)\s+(\d{1,2})\s+months?\b"), -30),
    (re.compile(r"\b(?:from\s+)?(?:last|past|previous)\s+(?:few\s+|couple\s+(?:of\s+)?)?days\b"), 7),
    (re.compile(r"\b(?:from\s+)?(?:last|past|previous)\s+week\b"), 14),
    (re.compile(r"\b(?:from\s+)?this\s+week\b"), 7),
    (re.compile(r"\b(?:from\s+)?(?:last|past|previous)\s+month\b"), 31),
    (re.compile(r"\b(?:from\s+)?this\s+month\b"), 31),
    (re.compile(r"\b(?:from\s+)?(?:last|past|previous)\s+year\b"), 365),
    (re.compile(r"\b(?:from\s+)?(?:yesterday|last\s+night)\b"), 2),
    (re.compile(r"\b(?:from\s+)?(?:today|this\s+morning|this\s+afternoon|this\s+evening|tonight|earlier\s+today)\b"), 1),
    (re.compile(r"\b(?:recently|recent|latest|newest|lately|just\s+now)\b"), 7),
    (re.compile(r"\b(?:the\s+)?other\s+day\b"), 7),
]

_FOLDER_HINT = re.compile(
    r"\b(?:in|from|on|inside|under)\s+(?:my\s+|the\s+)?"
    r"(?:downloads?|documents?|desktop|pictures|videos|music|onedrive)(?:\s+folder)?\b"
)

_STOP_WORDS = frozenset("""
find search searching look looking locate for the a an file files i ive im downloaded download saved my me
called named name please that which from on in of with this these those pc computer laptop machine where is
are was were some any all show get open up to it have had has got there somewhere did do does put whats what
stuff thing things folder folders drive disk about regarding related containing contains titled title can
you could would should want need wanna gonna out again back earlier ago exist exists located stored kept
wheres theres heres its im youre ive dont didnt cant wont isnt arent hes shes theyre weve
""".split())


def _singular(word: str) -> str:
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "is", "us", "os")) and "." not in word:
        return word[:-1]
    return word


def parse_query(text: str) -> tuple[str, int | None, list[str] | None]:
    """Turn a natural phrase into (name query, since_days, extension list).

    "find the invoice pdf i downloaded last week" -> ("invoice", 14, [".pdf"])
    "search for photos from yesterday"            -> ("", 2, IMAGE_EXTS)
    "where is my resume"                          -> ("resume", None, None)
    """
    lower = (text or "").lower().replace("’", "'").replace("'", "")
    since: int | None = None
    for pattern, days in _TIME_PATTERNS:
        for m in pattern.finditer(lower):
            if days is None:
                value = int(m.group(1))
            elif days < 0:
                value = int(m.group(1)) * (-days)
            else:
                value = days
            since = value if since is None else max(since, value)
        lower = pattern.sub(" ", lower)
    lower = _FOLDER_HINT.sub(" ", lower)
    lower = re.sub(r"[^\w\s.\-]", " ", lower)

    exts: list[str] = []
    words: list[str] = []
    for raw in lower.split():
        token = raw.strip(".-_")
        if not token:
            continue
        if token in _TYPE_WORDS:
            for e in _TYPE_WORDS[token]:
                if e not in exts:
                    exts.append(e)
            if token in _KEEP_AS_NAME:
                words.append(_KEEP_AS_NAME[token])
            continue
        if token in _STOP_WORDS:
            continue
        words.append(_singular(token) if "." not in token else token)
    seen: set[str] = set()
    query_words = [w for w in words if not (w in seen or seen.add(w))]
    return " ".join(query_words), since, (exts or None)


# ---------------------------------------------------------------------------
# Hits and scoring
# ---------------------------------------------------------------------------


@dataclass
class FileHit:
    path: Path
    name: str
    size: int
    modified: datetime
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "name": self.name,
            "size": self.size,
            "modified": self.modified.isoformat(timespec="seconds"),
            "score": round(self.score, 3),
        }


def score_name(name: str, words: list[str], query: str) -> float:
    """1.0 exact / 0.95 prefix / 0.9 all words / 0.3-0.7 partial / 0.0 no match."""
    if not words:
        return 0.5
    lower = name.lower()
    stem = os.path.splitext(lower)[0]
    if all(w in lower for w in words):
        if stem == query:
            return 1.0
        if stem.startswith(query):
            return 0.95
        return 0.9
    hits = sum(1 for w in words if w in lower)
    if hits == 0:
        return 0.0
    return 0.3 + 0.4 * hits / len(words)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

SKIP_DIRS = frozenset({
    "node_modules", ".git", ".venv", "venv", "appdata", "__pycache__", "$recycle.bin",
    "system volume information", ".cache", ".npm", ".gradle", ".idea", ".vs", "site-packages",
    "windows", "program files", "program files (x86)",
})


class FileSearch:
    """Find files by name / type / time under the user's folders."""

    def __init__(
        self,
        roots: list[Path] | None = None,
        *,
        sandbox_dir: Path | None = None,
        use_index: bool = True,
        max_depth: int = 4,
        max_entries: int = 50_000,
        time_budget_s: float = 3.0,
    ) -> None:
        self.sandbox_dir = sandbox_dir or Path.home() / ".newgen" / "sandbox"
        if roots is not None:
            self.roots: list[Path] = [Path(r) for r in roots]
        else:
            self.roots = self.default_roots(self.sandbox_dir)
        self.use_index = use_index and sys.platform == "win32"
        self.max_depth = max_depth
        self.max_entries = max_entries
        self.time_budget_s = time_budget_s
        self.last_backend = ""

    @staticmethod
    def default_roots(sandbox_dir: Path | None = None) -> list[Path]:
        home = Path.home()
        names = ("Desktop", "Documents", "Downloads", "Pictures", "Videos", "Music", "OneDrive")
        candidates = [home / n for n in names]
        onedrive = os.environ.get("OneDrive")
        if onedrive:
            candidates.append(Path(onedrive))
        if sandbox_dir is not None:
            candidates.append(sandbox_dir)
        roots: list[Path] = []
        for c in candidates:
            try:
                if c.is_dir() and c not in roots:
                    roots.append(c)
            except OSError:
                continue
        return roots

    # ------------------------------------------------------------------ public

    def search(
        self,
        query: str,
        *,
        since_days: int | None = None,
        ext: list[str] | None = None,
        limit: int = 20,
    ) -> list[FileHit]:
        query = re.sub(r"\s+", " ", (query or "").strip().lower())
        words = query.split()
        exts = self._norm_exts(ext)
        since = datetime.now() - timedelta(days=since_days) if since_days else None
        if not words and not exts and since is None:
            return []
        limit = max(1, int(limit))

        hits: list[FileHit] = []
        if self.use_index:
            try:
                hits = self._index_search(words, query, since, exts, limit)
                self.last_backend = "index"
            except Exception as e:  # any COM / provider / SQL trouble -> disk walk
                logger.debug("Windows Search index unavailable (%s); walking folders", e)
                hits = []
        if not hits:
            hits = self._walk_search(words, query, since, exts, limit)
            self.last_backend = "walk"
        hits.sort(key=lambda h: (-h.score, -h.modified.timestamp()))
        return hits[:limit]

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(
                name="file.search",
                description="Find files on this PC by name/type/time (target = natural language, "
                            "e.g. 'invoice pdf from last week')",
                risk_tier=RiskTier.LOW,
                inputs=["target"],
                required_inputs=["target"],
                expected_postcondition="search results listed",
            )
        ]

    def search_tool(self, target: str = "", value: str = "") -> ToolResult:
        """Tool handler: natural-language target -> SEARCH result card."""
        phrase = (target or value or "").strip()
        query, since_days, exts = parse_query(phrase)
        hits = self.search(query, since_days=since_days, ext=exts)
        label = phrase or query
        if not hits:
            return ToolResult(
                kind=ResultKind.SEARCH,
                title="0 files found",
                text=f"No files matched '{label}'",
                data={"hits": [], "query": query, "since_days": since_days, "ext": exts, "phrase": phrase,
                      "backend": self.last_backend},
            )
        lines = [
            f"{i}. {h.name} — {h.path.parent} — {h.modified.strftime('%Y-%m-%d %H:%M')}"
            for i, h in enumerate(hits, 1)
        ]
        return ToolResult(
            kind=ResultKind.SEARCH,
            title=f"{len(hits)} files found",
            text="\n".join(lines),
            data={
                "hits": [h.to_dict() for h in hits],
                "query": query,
                "since_days": since_days,
                "ext": exts,
                "phrase": phrase,
                "backend": self.last_backend,
            },
        )

    # ------------------------------------------------------------- backends

    @staticmethod
    def _norm_exts(ext: Iterable[str] | None) -> list[str]:
        out: list[str] = []
        for e in ext or []:
            e = e.strip().lower()
            if not e:
                continue
            if not e.startswith("."):
                e = "." + e
            if e not in out:
                out.append(e)
        return out

    # Files nested deep under a root (extracted archives, project trees) rank a
    # little below equally good matches that sit at the top of Downloads etc.
    DEPTH_PENALTY = 0.03
    MAX_DEPTH_PENALTY = 0.15

    def _depth_penalty(self, path: Path) -> float:
        for root in self.roots:
            try:
                rel = path.relative_to(root)
            except ValueError:
                continue
            return min(self.MAX_DEPTH_PENALTY, self.DEPTH_PENALTY * max(0, len(rel.parts) - 1))
        return self.DEPTH_PENALTY * 2

    @staticmethod
    def _accept(name: str, mtime: float, since: datetime | None, exts: list[str]) -> bool:
        if exts and os.path.splitext(name)[1].lower() not in exts:
            return False
        if since is not None and datetime.fromtimestamp(mtime) < since:
            return False
        return True

    def _index_search(
        self, words: list[str], query: str, since: datetime | None, exts: list[str], limit: int
    ) -> list[FileHit]:
        """Query the Windows Search index via ADO. Raises on any failure."""
        import comtypes  # type: ignore[import-untyped]
        import comtypes.client  # type: ignore[import-untyped]

        try:
            comtypes.CoInitialize()
        except Exception:
            pass  # already initialised in a different apartment: fine

        def q(s: str) -> str:
            return s.replace("'", "''").replace('"', "")

        safe_words = [re.sub(r"[^\w\-.]", "", w) for w in words]
        safe_words = [w for w in safe_words if w]
        clauses: list[str] = []
        if safe_words:
            name_part = " AND ".join(f"CONTAINS(System.FileName, '\"{q(w)}*\"')" for w in safe_words)
            clauses.append(f"(({name_part}) OR FREETEXT('{q(' '.join(safe_words))}'))")
        if self.roots:
            scopes = " OR ".join(f"SCOPE='file:{str(r).replace(os.sep, '/')}'" for r in self.roots)
            clauses.append(f"({scopes})")
        if since is not None:
            # The index compares against UTC; `since` is naive local time.
            since_utc = datetime.fromtimestamp(since.timestamp(), tz=timezone.utc)
            clauses.append(f"System.DateModified >= '{since_utc.strftime('%Y-%m-%d %H:%M:%S')}'")
        if exts:
            ext_part = " OR ".join(f"System.FileExtension = '{q(e)}'" for e in exts)
            clauses.append(f"({ext_part})")
        if not clauses:
            return []
        top = max(limit * 5, 50)
        sql = (
            f"SELECT TOP {top} System.ItemPathDisplay, System.Size, System.DateModified "
            f"FROM SYSTEMINDEX WHERE {' AND '.join(clauses)} ORDER BY System.DateModified DESC"
        )
        logger.debug("Windows Search SQL: %s", sql)

        conn = comtypes.client.CreateObject("ADODB.Connection")
        conn.Open("Provider=Search.CollatorDSO;Extended Properties='Application=Windows';")
        hits: list[FileHit] = []
        try:
            rs = comtypes.client.CreateObject("ADODB.Recordset")
            rs.Open(sql, conn, 0, 1, 1)  # adOpenForwardOnly, adLockReadOnly, adCmdText
            try:
                while not rs.EOF:
                    raw_path = rs.Fields.Item(0).Value
                    rs.MoveNext()
                    if not raw_path:
                        continue
                    path = Path(str(raw_path))
                    try:
                        st = path.stat()
                    except OSError:
                        continue  # stale index entry
                    if not path.is_file() or not self._accept(path.name, st.st_mtime, since, exts):
                        continue
                    score = score_name(path.name, words, query)
                    if words and score <= 0:
                        score = 0.25  # matched on content via FREETEXT only
                    score = max(0.05, score - self._depth_penalty(path))
                    hits.append(FileHit(path, path.name, st.st_size, datetime.fromtimestamp(st.st_mtime), score))
            finally:
                try:
                    rs.Close()
                except Exception:
                    pass
        finally:
            try:
                conn.Close()
            except Exception:
                pass
        return hits

    def _walk_search(
        self, words: list[str], query: str, since: datetime | None, exts: list[str], limit: int
    ) -> list[FileHit]:
        """Bounded breadth-first scan of the roots."""
        deadline = time.monotonic() + self.time_budget_s
        seen_entries = 0
        hits: list[FileHit] = []
        queue: list[tuple[Path, int]] = [(r, 0) for r in self.roots]
        visited: set[str] = set()

        while queue:
            folder, depth = queue.pop(0)
            if time.monotonic() > deadline or seen_entries >= self.max_entries:
                logger.debug("File walk stopped early (%d entries)", seen_entries)
                break
            try:
                key = os.path.normcase(str(folder.resolve()))
            except OSError:
                continue
            if key in visited:
                continue
            visited.add(key)
            try:
                with os.scandir(folder) as it:
                    for entry in it:
                        seen_entries += 1
                        if seen_entries >= self.max_entries or time.monotonic() > deadline:
                            break
                        name = entry.name
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if depth < self.max_depth and not self._skip_dir(name):
                                    queue.append((Path(entry.path), depth + 1))
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            st = entry.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        if name.startswith(".") or name.startswith("~$"):
                            continue
                        if not self._accept(name, st.st_mtime, since, exts):
                            continue
                        score = score_name(name, words, query)
                        if score <= 0:
                            continue
                        score = max(0.05, score - min(self.MAX_DEPTH_PENALTY, self.DEPTH_PENALTY * depth))
                        hits.append(FileHit(
                            Path(entry.path), name, st.st_size, datetime.fromtimestamp(st.st_mtime), score
                        ))
            except (PermissionError, FileNotFoundError, NotADirectoryError, OSError):
                continue
        return hits

    @staticmethod
    def _skip_dir(name: str) -> bool:
        low = name.lower()
        return low.startswith(".") or low in SKIP_DIRS


# ---------------------------------------------------------------------------
# Module-level convenience (a lazily created default searcher)
# ---------------------------------------------------------------------------

_default: FileSearch | None = None


def default_search() -> FileSearch:
    global _default
    if _default is None:
        _default = FileSearch()
    return _default


def get_tool_descriptors() -> list[ToolDescriptor]:
    return default_search().get_tool_descriptors()


def search_tool(target: str = "", value: str = "") -> ToolResult:
    return default_search().search_tool(target, value)
