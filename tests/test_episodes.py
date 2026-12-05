"""Searching past conversations (memory.search)."""

from __future__ import annotations

import sqlite3
from datetime import datetime

import numpy as np
import pytest

from newgen.memory.conversation_store import ConversationStore
from newgen.memory.episodes import ConversationSearchTool, EpisodeIndex, parse_when

NOW = datetime(2026, 10, 24, 15, 0)
_VOCAB = ["postgres", "mysql", "database", "goa", "trip", "flight", "python", "poem"]


def embed(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), len(_VOCAB)), dtype=np.float32)
    for i, text in enumerate(texts):
        low = text.lower()
        for j, word in enumerate(_VOCAB):
            if word in low:
                out[i, j] = 1.0
        if "postgres" in low or "mysql" in low:
            out[i, _VOCAB.index("database")] = 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


def _store(tmp_path, turns: list[tuple[str, str, datetime]]) -> ConversationStore:
    store = ConversationStore(db_path=str(tmp_path / "conversations.db"))
    session = store.start_session()
    for user, answer, when in turns:
        store.save_turn(session, user, answer)
        with sqlite3.connect(store.db_path) as db:
            db.execute("UPDATE messages SET timestamp = ? WHERE id IN (SELECT id FROM messages ORDER BY id DESC "
                       "LIMIT 2)", (when.timestamp(),))
    return store


TURNS = [
    ("should we use postgres or mysql for the app?", "Postgres: better JSON support. Decided.",
     datetime(2026, 10, 19, 11, 0)),
    ("plan my goa trip", "Here's a 3-day Goa plan.", datetime(2026, 9, 12, 10, 0)),
    ("write a poem about rain", "Rain on the window...", datetime(2026, 10, 23, 20, 0)),
]


@pytest.fixture
def index(tmp_path):
    store = _store(tmp_path, TURNS)
    return EpisodeIndex(store.db_path, tmp_path / "memories.db", embed=embed), store


# ----------------------------------------------------------------- time phrases


def test_parse_when():
    assert parse_when("yesterday", NOW) == (datetime(2026, 10, 23), datetime(2026, 10, 24))
    assert parse_when("3 days ago", NOW) == (datetime(2026, 10, 21), datetime(2026, 10, 22))
    assert parse_when("in September", NOW) == (datetime(2026, 9, 1), datetime(2026, 10, 1))
    assert parse_when("in December", NOW) == (datetime(2025, 12, 1), datetime(2026, 1, 1))  # most recent one
    start, end = parse_when("last week", NOW)
    assert start == datetime(2026, 10, 10, 15, 0) and end > NOW
    assert parse_when("", NOW) is None
    assert parse_when("whenever", NOW) is None


# ----------------------------------------------------------------- the index


def test_search_by_meaning_and_time(index):
    idx, _ = index
    hits = idx.search("which database did we pick", now=NOW)
    assert hits[0]["user"].startswith("should we use postgres")
    assert idx.search("database", when="in September", now=NOW) == []
    assert [h["user"] for h in idx.search("", when="yesterday", now=NOW)] == ["write a poem about rain"]


def test_new_turns_are_picked_up(index):
    idx, store = index
    assert idx.sync() == 3
    assert idx.sync() == 0
    session = store.start_session()
    store.save_turn(session, "book a flight to goa", "Which dates?")
    assert idx.sync() == 1
    assert any("flight" in h["user"] for h in idx.search("flight"))


def test_rows_saved_before_the_model_get_embedded(tmp_path):
    store = _store(tmp_path, TURNS)
    ready = {"on": False}
    idx = EpisodeIndex(store.db_path, tmp_path / "memories.db", embed=lambda t: embed(t) if ready["on"] else None)
    idx.sync()
    with sqlite3.connect(idx.index_db) as db:
        assert db.execute("SELECT COUNT(*) FROM episodes WHERE embedding IS NULL").fetchone()[0] == 3
    assert idx.search("goa trip")[0]["user"] == "plan my goa trip"  # word matching meanwhile
    ready["on"] = True
    idx.sync()
    with sqlite3.connect(idx.index_db) as db:
        assert db.execute("SELECT COUNT(*) FROM episodes WHERE embedding IS NULL").fetchone()[0] == 0


def test_wiped_history_restarts_the_index(index):
    idx, store = index
    idx.sync()
    with sqlite3.connect(store.db_path) as db:  # wiped: message ids start again at 1
        db.execute("DELETE FROM messages")
        db.execute("DELETE FROM sqlite_sequence WHERE name = 'messages'")
    session = store.start_session()
    store.save_turn(session, "python question", "Use a list.")
    idx.sync()
    assert [h["user"] for h in idx.search("python")] == ["python question"]
    assert idx.search("goa") == []


# ----------------------------------------------------------------- the tool


def test_tool_output(index):
    idx, _ = index
    tool = ConversationSearchTool(idx)
    result = tool.search("postgres or mysql")
    assert result.text.startswith("Earlier conversations about 'postgres or mysql':")
    assert "Mon 19 Oct 2026, 11:00" in result.text and "Postgres: better JSON support" in result.text
    assert "No earlier conversation" in tool.search("volcano").text
    with pytest.raises(Exception, match="Couldn't understand the time"):
        tool.search("goa", "sometime")


@pytest.mark.asyncio
async def test_agent_can_search_conversations(make_kernel):
    from tests.test_agent_loop import FakeChat, call, tool_messages

    first = make_kernel()
    first.configure_chat_models(local=FakeChat(["Postgres, for its JSON support."]))
    await first.process("let's use postgres for the app database")
    first._memory.shutdown()

    model = FakeChat([[call("memory_search", query="app database")], "You chose Postgres."])
    second = make_kernel()
    second._semantic_memory._embedder = lambda texts: embed(texts)
    second.configure_chat_models(local=model)
    second.agent_loop.reset_history()  # rely on search, not the restored turns
    await second.process("what did we decide about the database?")
    assert "let's use postgres for the app database" in tool_messages(model)[-1]


def test_repeated_requests_show_once(tmp_path):
    store = _store(tmp_path, [("plan my goa trip", "Plan A", datetime(2026, 9, 1, 10, 0)),
                              ("Plan my Goa trip!", "Plan B", datetime(2026, 9, 2, 10, 0))])
    idx = EpisodeIndex(store.db_path, tmp_path / "memories.db", embed=embed)
    hits = idx.search("goa trip")
    assert [h["assistant"] for h in hits] == ["Plan B"]
