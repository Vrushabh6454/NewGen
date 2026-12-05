"""Semantic memory: remember / recall / forget, word fallback, and the agent integration."""

from __future__ import annotations

import numpy as np
import pytest

from newgen.core.tool_registry import ToolError
from newgen.memory.semantic_memory import MemoryTools, SemanticMemory

_VOCAB = ["work", "analyst", "data", "bank", "job", "sister", "priya", "name", "report", "folder", "dark", "theme"]


def fake_embedder(texts: list[str]) -> np.ndarray:
    """Bag-of-words over a tiny vocabulary, with 'job'≈'work' so recall is 'semantic'."""
    out = np.zeros((len(texts), len(_VOCAB)), dtype=np.float32)
    for i, text in enumerate(texts):
        low = text.lower()
        for j, word in enumerate(_VOCAB):
            if word in low:
                out[i, j] = 1.0
        if "job" in low or "do for work" in low:
            out[i, _VOCAB.index("work")] = 1.0
    return out


@pytest.fixture
def memory(tmp_path):
    return SemanticMemory(tmp_path / "m.db", embedder=fake_embedder)


def test_remember_and_recall_by_meaning(memory):
    memory.remember("The user works as a data analyst at a bank.")
    memory.remember("The user's sister is called Priya.")
    assert memory.recall("what's my job?") == ["The user works as a data analyst at a bank."]
    assert memory.recall("what is my sister's name")[0].startswith("The user's sister")
    assert memory.recall("hello") == []


def test_near_duplicate_replaces(memory):
    _, replaced = memory.remember("The user's sister is called Priya.")
    assert not replaced
    _, replaced = memory.remember("The user's sister is called Priya!")
    assert replaced and len(memory.all()) == 1


def test_forget(memory):
    mem_id, _ = memory.remember("The user prefers the dark theme.")
    assert memory.forget("dark theme") == ["The user prefers the dark theme."]
    assert memory.all() == []
    memory.remember("The user keeps reports in a folder on D:.")
    assert memory.forget("nothing like this") == []
    assert memory.forget(memory.all()[0]["id"])  # by id


def test_word_fallback_and_backfill(tmp_path):
    mem = SemanticMemory(tmp_path / "m.db", load_model=False)  # no embeddings yet
    mem.remember("The user keeps reports in D:\\work\\reports.")
    assert mem.recall("where are my reports?") == ["The user keeps reports in D:\\work\\reports."]
    mem._embedder = fake_embedder
    mem._backfill()
    assert all(r is not None for r in [mem._scored("reports")[0][0]])


def test_tools(memory):
    tools = MemoryTools(memory)
    assert "Remembered" in tools.remember("The user works at a bank.").text
    assert "Forgot" in tools.forget("bank").text
    with pytest.raises(ToolError):
        tools.forget("bank")
    with pytest.raises(ToolError):
        tools.remember("  ")


@pytest.mark.asyncio
async def test_agent_sees_recalled_memories(make_kernel):
    from tests.test_agent_loop import FakeChat, call

    model = FakeChat([[call("memory_remember", fact="The user works as a data analyst.")], "Noted.",
                      "You're a data analyst."])
    kernel = make_kernel()
    kernel._semantic_memory._embedder = fake_embedder
    kernel.configure_chat_models(local=model)
    await kernel.process("I work as a data analyst")
    kernel.agent_loop.reset_history()  # a new conversation: only long-term memory remains
    out = await kernel.process("what do I do for work?")
    last_user = model.calls[-1]["messages"][-1]["content"]
    # The fact extractor also spotted the job, so it became a profile fact (always shown),
    # keeping the model's wording.
    assert "What you know about the user: The user works as a data analyst." in last_user
    assert "data analyst" in out


@pytest.mark.asyncio
async def test_agent_sees_relevant_notes(make_kernel):
    from tests.test_agent_loop import FakeChat, call

    model = FakeChat([[call("memory_remember", fact="The user keeps reports in the D:\\work folder.",
                            kind="preference")], "Noted.", "In D:\\work."])
    kernel = make_kernel()
    kernel._semantic_memory._embedder = fake_embedder
    kernel.configure_chat_models(local=model)
    await kernel.process("I always keep my reports in D:\\work")
    assert kernel._semantic_memory.all()[0]["kind"] == "preference"
    kernel.agent_loop.reset_history()
    await kernel.process("where is the report folder?")
    last_user = model.calls[-1]["messages"][-1]["content"]
    assert "Saved memories that may be relevant: The user keeps reports in the D:\\work folder." in last_user
    assert "What you know about the user" not in last_user


# --------------------------------------------------------------- kinds and profile


def test_profile_memories_are_listed_and_not_recalled_twice(memory):
    memory.remember("The user's sister is called Priya.", kind="profile")
    memory.remember("The user prefers the dark theme.", kind="preference")
    assert memory.profile() == ["The user's sister is called Priya."]
    assert memory.recall("sister name", kinds=("preference", "note")) == []
    assert memory.recall("sister name") == ["The user's sister is called Priya."]


def test_unknown_kind_becomes_note(memory):
    memory.remember("The user likes reports short.", kind="whatever", source="nobody")
    row = memory.all()[0]
    assert (row["kind"], row["source"]) == ("note", "agent")


def test_previous_message_helps_recall(tmp_path):
    memory = SemanticMemory(tmp_path / "w.db", load_model=False)  # word matching
    memory.remember("The user's dog is called Bruno.", kind="note")
    assert memory.recall("he is very cute") == []
    assert memory.recall("he is very cute", context="my dog's name is Bruno") == ["The user's dog is called Bruno."]


def test_recall_marks_memories_used(memory):
    memory.remember("The user's sister is called Priya.")
    assert memory.all()[0]["last_used"] is None
    memory.recall("sister")
    assert memory.all()[0]["last_used"] is not None


def test_forget_removes_every_close_match(memory):
    memory.remember("The user works at a bank.")
    memory.remember("The user's job is data analyst work.")
    memory.remember("The user prefers the dark theme.")
    removed = memory.forget("work")
    assert len(removed) == 2
    assert [m["text"] for m in memory.all()] == ["The user prefers the dark theme."]


def test_update_and_delete(memory):
    mem_id, _ = memory.remember("The user prefers the dark theme.")
    assert memory.update(mem_id, "The user prefers the light theme.", kind="preference")
    row = memory.all()[0]
    assert (row["text"], row["kind"], row["source"]) == ("The user prefers the light theme.", "preference", "user")
    assert memory.delete(mem_id)
    assert not memory.delete(mem_id)


def test_old_database_is_migrated(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE memories (id TEXT PRIMARY KEY, text TEXT NOT NULL, created REAL NOT NULL, "
                   "embedding BLOB)")
        db.execute("INSERT INTO memories VALUES ('a1', 'The user likes tea.', 1.0, NULL)")
    memory = SemanticMemory(path, embedder=fake_embedder)
    row = memory.all()[0]
    assert (row["id"], row["kind"], row["source"]) == ("a1", "note", "agent")


def test_profile_facts_mirror_and_migrate(tmp_path, memory):
    from newgen.memory.fact_memory import FactMemory
    from newgen.memory.semantic_memory import ProfileFacts

    legacy = FactMemory(db_path=str(tmp_path / "facts.db"))
    legacy.set_fact("user_name", "Vrush")
    facts = ProfileFacts(legacy, memory)  # copies the existing fact
    facts.set_fact("location", "Pune")
    facts.set_fact("location", "Mumbai")  # same topic: replaced, not added
    assert memory.profile() == ["The user's name is Vrush.", "The user lives in Mumbai."]
    assert facts.get_all_facts() == {"user_name": "Vrush", "location": "Mumbai"}  # old API still works
    facts.clear_all()
    assert memory.profile() == [] and legacy.get_all_facts() == {}


def test_new_embedding_model_re_embeds_old_memories(memory):
    memory.remember("The user's sister is called Priya.")
    memory._embedder = lambda texts: fake_embedder(texts)[:, :6]  # a model with smaller vectors
    assert memory.recall("sister") == ["The user's sister is called Priya."]  # word match meanwhile
    memory._backfill()
    import sqlite3

    with sqlite3.connect(memory.path) as db:
        (size,) = db.execute("SELECT length(embedding) FROM memories").fetchone()
    assert size == 6 * 4
