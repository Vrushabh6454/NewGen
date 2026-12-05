"""File search: query parsing, the os.walk fallback, the tool result and planner patterns."""

from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path

import pytest

from newgen.core.contracts import ResultKind, RiskTier
from newgen.executor import search_actions
from newgen.executor.search_actions import (
    DOC_EXTS,
    IMAGE_EXTS,
    SHEET_EXTS,
    VIDEO_EXTS,
    FileHit,
    FileSearch,
    parse_query,
    score_name,
)
from newgen.providers.local.llm import LocalLLMProvider


# ---------------------------------------------------------------- parse_query


class TestParseQuery:
    @pytest.mark.parametrize("text, query, since, ext", [
        ("find the invoice pdf i downloaded last week", "invoice", 14, [".pdf"]),
        ("search for photos from yesterday", "", 2, IMAGE_EXTS),
        ("where is my resume", "resume", None, None),
        ("look for files named report", "report", None, None),
        ("screenshots from today", "screenshot", 1, IMAGE_EXTS),
        ("the budget spreadsheet from last month", "budget", 31, SHEET_EXTS),
        ("recent videos", "", 7, VIDEO_EXTS),
        ("word document called thesis draft", "thesis draft", None, DOC_EXTS),
        ("find quarterly reports", "quarterly report", None, None),
        ("Find Report.PDF on my computer", "report.pdf", None, None),
        ("files from the last 3 days", "", 3, None),
        ("pdfs from the past 2 weeks", "", 14, [".pdf"]),
        ("tax docs in my downloads folder", "tax", None, DOC_EXTS),
        ("invoice pdf or image from this week", "invoice or", 7, [".pdf"] + IMAGE_EXTS),
        ("", "", None, None),
        ("the my a", "", None, None),
    ])
    def test_cases(self, text, query, since, ext):
        assert parse_query(text) == (query, since, ext)

    def test_multiple_time_hints_take_the_broadest(self):
        assert parse_query("recent pdf from last month")[1] == 31

    def test_apostrophes_and_punctuation(self):
        q, since, ext = parse_query("Where's the photo I've got from yesterday?")
        assert (q, since, ext) == ("", 2, IMAGE_EXTS)


# ------------------------------------------------------------------ scoring


def test_score_name_tiers():
    assert score_name("invoice.pdf", ["invoice"], "invoice") == 1.0
    assert score_name("invoice_2024.pdf", ["invoice"], "invoice") == 0.95
    assert score_name("my_invoice_2024.pdf", ["invoice"], "invoice") == 0.9
    assert score_name("Q3 Invoice Final.pdf", ["invoice", "q3"], "invoice q3") == 0.9
    assert 0.3 < score_name("invoice.pdf", ["invoice", "acme"], "invoice acme") < 0.9
    assert score_name("holiday.png", ["invoice"], "invoice") == 0.0
    assert score_name("anything.txt", [], "") == 0.5


# ------------------------------------------------------------ walk fallback


def _touch(path: Path, days_ago: float = 0, content: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    ts = time.time() - days_ago * 86400
    os.utime(path, (ts, ts))
    return path


@pytest.fixture
def tree(tmp_path):
    docs = tmp_path / "Documents"
    dl = tmp_path / "Downloads"
    _touch(docs / "invoice_march.pdf", days_ago=3)
    _touch(docs / "old_invoice.pdf", days_ago=40)
    _touch(docs / "Invoice Summary.xlsx", days_ago=1)
    _touch(docs / "deep" / "a" / "b" / "c" / "invoice_deep.pdf", days_ago=1)             # folder depth 4: found
    _touch(docs / "deep" / "a" / "b" / "c" / "d" / "invoice_too_deep.pdf", days_ago=1)  # folder depth 5: skipped
    _touch(docs / "node_modules" / "invoice.js", days_ago=1)                   # skipped dir
    _touch(docs / ".hidden" / "invoice_hidden.pdf", days_ago=1)                # hidden dir skipped
    _touch(dl / "resume.docx", days_ago=10)
    _touch(dl / "Screenshot 2024-01-01.png", days_ago=0.1)
    _touch(dl / "holiday.png", days_ago=0.1)
    return tmp_path


@pytest.fixture
def searcher(tree):
    return FileSearch(roots=[tree / "Documents", tree / "Downloads"], use_index=False)


class TestWalkSearch:
    def test_name_match_ranks_and_respects_depth_and_skips(self, searcher):
        hits = searcher.search("invoice")
        names = [h.name for h in hits]
        assert "invoice_march.pdf" in names and "old_invoice.pdf" in names and "invoice_deep.pdf" in names
        assert "Invoice Summary.xlsx" in names
        assert "invoice_too_deep.pdf" not in names
        assert "invoice.js" not in names
        assert "invoice_hidden.pdf" not in names
        assert all(isinstance(h, FileHit) and isinstance(h.modified, datetime) for h in hits)
        assert hits == sorted(hits, key=lambda h: (-h.score, -h.modified.timestamp()))
        assert searcher.last_backend == "walk"

    def test_shallow_files_outrank_deep_ones_at_equal_match(self, tree):
        _touch(tree / "Downloads" / "resume.pdf", days_ago=30)                       # exact, shallow, old
        _touch(tree / "Downloads" / "php" / "tests" / "x" / "resume.phpt", days_ago=0)  # exact, deep, new
        s = FileSearch(roots=[tree / "Downloads"], use_index=False)
        names = [h.name for h in s.search("resume")]
        assert "resume.pdf" in names and "resume.phpt" in names
        assert names.index("resume.pdf") < names.index("resume.phpt")  # despite being much older

    def test_since_days_filter(self, searcher):
        names = {h.name for h in searcher.search("invoice", since_days=7)}
        assert "invoice_march.pdf" in names and "old_invoice.pdf" not in names

    def test_ext_filter_with_and_without_dot(self, searcher):
        assert {h.name for h in searcher.search("invoice", ext=["xlsx"])} == {"Invoice Summary.xlsx"}
        assert all(h.name.endswith(".pdf") for h in searcher.search("invoice", ext=[".pdf"]))

    def test_filters_only_query_lists_recent_files_of_type(self, searcher):
        hits = searcher.search("", since_days=2, ext=IMAGE_EXTS)
        assert {h.name for h in hits} == {"Screenshot 2024-01-01.png", "holiday.png"}

    def test_empty_query_without_filters_returns_nothing(self, searcher):
        assert searcher.search("") == []
        assert searcher.search("   ") == []

    def test_limit(self, searcher):
        assert len(searcher.search("invoice", limit=2)) == 2

    def test_missing_root_is_ignored(self, tree):
        s = FileSearch(roots=[tree / "nope", tree / "Downloads"], use_index=False)
        assert [h.name for h in s.search("resume")] == ["resume.docx"]

    def test_entry_budget_bounds_the_walk(self, tree):
        s = FileSearch(roots=[tree / "Documents"], use_index=False, max_entries=2)
        assert len(s.search("invoice")) <= 2

    def test_index_failure_falls_back_to_walk(self, tree, monkeypatch):
        s = FileSearch(roots=[tree / "Downloads"], use_index=True)
        s.use_index = True  # force even off-Windows
        calls = []

        def broken(*a, **k):
            calls.append(1)
            raise RuntimeError("COM exploded")

        monkeypatch.setattr(s, "_index_search", broken)
        hits = s.search("resume")
        assert calls and [h.name for h in hits] == ["resume.docx"]
        assert s.last_backend == "walk"

    def test_empty_index_result_falls_back_to_walk(self, tree, monkeypatch):
        s = FileSearch(roots=[tree / "Downloads"], use_index=True)
        s.use_index = True
        monkeypatch.setattr(s, "_index_search", lambda *a, **k: [])
        assert [h.name for h in s.search("resume")] == ["resume.docx"]

    def test_index_hits_are_used_when_present(self, tree, monkeypatch):
        s = FileSearch(roots=[tree / "Downloads"], use_index=True)
        s.use_index = True
        fake = FileHit(tree / "Downloads" / "resume.docx", "resume.docx", 1, datetime.now(), 1.0)
        monkeypatch.setattr(s, "_index_search", lambda *a, **k: [fake])
        assert s.search("resume") == [fake]
        assert s.last_backend == "index"

    def test_default_roots_exist_and_include_sandbox(self, tmp_path):
        sandbox = tmp_path / "sb"
        sandbox.mkdir()
        roots = FileSearch.default_roots(sandbox)
        assert sandbox in roots and all(r.is_dir() for r in roots)
        s = FileSearch(sandbox_dir=sandbox, use_index=False)
        assert sandbox in s.roots


# ------------------------------------------------------------------- tool


class TestSearchTool:
    def test_descriptor(self, searcher):
        descs = searcher.get_tool_descriptors()
        assert len(descs) == 1
        d = descs[0]
        assert d.name == "file.search" and d.risk_tier == RiskTier.LOW
        assert d.inputs == ["target"] and not d.requires_confirmation
        assert "natural language" in d.description

    def test_search_tool_result(self, searcher, tree):
        res = searcher.search_tool("find the invoice pdf i downloaded last week")
        assert res.kind == ResultKind.SEARCH
        assert res.title.endswith("files found") and not res.title.startswith("0")
        assert res.data["query"] == "invoice" and res.data["since_days"] == 14 and res.data["ext"] == [".pdf"]
        hits = res.data["hits"]
        assert {h["name"] for h in hits} == {"invoice_march.pdf", "invoice_deep.pdf"}
        assert set(hits[0]) >= {"path", "name", "size", "modified"}
        datetime.fromisoformat(hits[0]["modified"])  # ISO string
        first = str(res).splitlines()[0]
        assert first.startswith("1. ") and " — " in first and str(tree) in first

    def test_search_tool_no_hits_is_not_an_error(self, searcher):
        res = searcher.search_tool("find the unicorn blueprint")
        assert res.kind == ResultKind.SEARCH and res.title == "0 files found"
        assert str(res) == "No files matched 'find the unicorn blueprint'"
        assert res.data["hits"] == []

    def test_search_tool_accepts_value_fallback(self, searcher):
        res = searcher.search_tool("", "resume")
        assert [h["name"] for h in res.data["hits"]] == ["resume.docx"]

    def test_module_level_helpers_use_default_instance(self, monkeypatch, searcher):
        monkeypatch.setattr(search_actions, "_default", searcher)
        assert search_actions.get_tool_descriptors()[0].name == "file.search"
        assert search_actions.search_tool("resume").data["hits"]


# ------------------------------------------------------- local planner


class TestLocalPlannerSearch:
    @pytest.fixture
    def planner(self):
        return LocalLLMProvider()  # no model: pure heuristics

    @pytest.mark.parametrize("text, target", [
        ("find the invoice pdf i downloaded last week", "the invoice pdf i downloaded last week"),
        ("search for photos from yesterday", "photos from yesterday"),
        ("where is my resume", "my resume"),
        ("Where's my resume?", "my resume"),
        ("look for files named report", "files named report"),
        ("locate the budget spreadsheet", "the budget spreadsheet"),
        ("can you find my tax documents", "my tax documents"),
        ("find me the screenshots from today", "the screenshots from today"),
        ("search my downloads for the setup exe", "my downloads for the setup exe"),
    ])
    async def test_file_search_patterns(self, planner, text, target):
        plan = await planner.plan(text, {})
        step = plan["steps"][0]
        assert step["action"] == "file.search", plan
        assert step["target"] == target
        assert step["expect"] == "search results"

    @pytest.mark.parametrize("text, action", [
        ("search wikipedia for python", "browser.navigate"),
        ("search google for cheap flights", "browser.navigate"),
        ("look up the weather online", "browser.navigate"),
        ("search for python tutorials", "browser.navigate"),
        ("find python on wikipedia", None),
        ("find the ok button on screen", None),
        ("click find", None),
        ("find out what time it is", None),
        ("find and click the save icon", None),
    ])
    async def test_not_captured(self, planner, text, action):
        """Web and on-screen lookups never become file.search (None = any non-search action)."""
        plan = await planner.plan(text, {})
        got = plan["steps"][0]["action"]
        assert got != "file.search", plan
        if action is not None:
            assert got == action, plan

    async def test_existing_patterns_still_work(self, planner):
        assert (await planner.plan("read notes.txt", {}))["steps"][0]["action"] == "file.read"
        assert (await planner.plan("create a file hello.txt with hi", {}))["steps"][0]["action"] == "file.write"
        assert (await planner.plan("check python version", {}))["steps"][0]["action"] == "terminal.run"
        assert (await planner.plan("open report.pdf", {}))["steps"][0]["action"] == "respond"
