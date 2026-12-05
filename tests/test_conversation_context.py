"""Conversation continuity: follow-ups survive restarts and long chats."""

from __future__ import annotations

import sqlite3
import time

import pytest

from newgen.core.agent_loop import HISTORY_TURNS
from newgen.memory.conversation_context import ConversationContext, digest_line
from newgen.memory.conversation_store import ConversationStore
from tests.test_agent_loop import FakeChat, call


def _store_with_turns(tmp_path, turns: int, hours_ago: float) -> tuple[ConversationStore, str]:
    store = ConversationStore(db_path=str(tmp_path / "conversations.db"))
    old = store.start_session()
    for i in range(turns):
        store.save_turn(old, f"question {i}", f"answer {i}")
    stamp = time.time() - hours_ago * 3600
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("UPDATE messages SET timestamp = ? + id * 0.01", (stamp,))
    return store, store.start_session()


def _sent_text(model: FakeChat, index: int = -1) -> str:
    return "\n".join(str(m.get("content") or "") for m in model.calls[index]["messages"])


# ------------------------------------------------------------------ the module


def test_recent_chat_is_restored_with_older_turns_in_the_digest(tmp_path):
    store, current = _store_with_turns(tmp_path, turns=7, hours_ago=1)
    ctx = ConversationContext(store, current_session=current)
    turns = ctx.restored_turns()
    assert [t[0]["content"] for t in turns] == ["question 3", "question 4", "question 5", "question 6"]
    assert turns[-1][1] == {"role": "assistant", "content": "answer 6"}
    assert ctx.digest().splitlines() == [f'- User: "question {i}" → You: "answer {i}"' for i in range(3)]


def test_old_chat_is_not_restored(tmp_path):
    store, current = _store_with_turns(tmp_path, turns=3, hours_ago=7)
    ctx = ConversationContext(store, current_session=current)
    assert ctx.restored_turns() == []
    assert ctx.digest() == ""


def test_restore_can_be_turned_off(tmp_path):
    store, current = _store_with_turns(tmp_path, turns=3, hours_ago=0.1)
    assert ConversationContext(store, current_session=current, restore_within_hours=0).restored_turns() == []


def test_current_session_is_not_restored_twice(tmp_path):
    store = ConversationStore(db_path=str(tmp_path / "conversations.db"))
    current = store.start_session()
    store.save_turn(current, "hi", "hello")
    assert ConversationContext(store, current_session=current).restored_turns() == []


def test_digest_line_mentions_tools_and_hides_selected_text():
    turn = [
        {"role": "user", "content": "summarise this\n\nText the user selected (content...):\n\"\"\"secret\"\"\""},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "file_write", "arguments": '{"path": "Desktop\\\\sum.txt", "content": "x"}'}}]},
        {"role": "tool", "tool_call_id": "1", "content": "Wrote it"},
        {"role": "assistant", "content": "<speak>Saved the summary.</speak>"},
    ]
    line = digest_line(turn)
    assert "secret" not in line
    assert "[with selected text]" in line
    assert "file_write Desktop\\sum.txt" in line
    assert line.endswith('→ You: "Saved the summary."')


def test_digest_keeps_only_the_latest_lines(tmp_path):
    ctx = ConversationContext(None, digest_lines=2)
    for i in range(4):
        ctx.note_dropped([{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}])
    assert ctx.digest().splitlines() == ['- User: "q2" → You: "a2"', '- User: "q3" → You: "a3"']
    ctx.clear()
    assert ctx.digest() == ""


# ------------------------------------------------------------ in the agent loop


@pytest.mark.asyncio
async def test_follow_up_after_restart_sees_the_earlier_turn(make_kernel):
    first = make_kernel()
    first.configure_chat_models(local=FakeChat(["Bruno is a lovely name!"]))
    await first.process("my dog's name is Bruno.")
    first._memory.shutdown()

    model = FakeChat(["Bruno sounds adorable."])
    second = make_kernel()  # same folder: a restart
    second.configure_chat_models(local=model)
    await second.process("he is very cute")
    roles = [(m["role"], m["content"]) for m in model.calls[0]["messages"][1:3]]
    assert roles == [("user", "my dog's name is Bruno."), ("assistant", "Bruno is a lovely name!")]


@pytest.mark.asyncio
async def test_long_chat_keeps_dropped_turns_in_the_digest(make_kernel):
    replies = [f"Reply {i}." for i in range(HISTORY_TURNS + 2)]
    model = FakeChat(replies + ["Bruno, of course."])
    kernel = make_kernel()
    kernel.configure_chat_models(local=model)
    await kernel.process("my dog's name is Bruno.")
    for i in range(HISTORY_TURNS + 1):
        await kernel.process(f"tell me fact number {i}")
    await kernel.process("what's my dog called?")
    sent = _sent_text(model)
    assert "[Earlier in this conversation" in sent
    assert '- User: "my dog\'s name is Bruno." → You: "Reply 0."' in sent


@pytest.mark.asyncio
async def test_turns_over_the_size_budget_go_to_the_digest(make_kernel, monkeypatch):
    import newgen.core.agent_loop as loop_mod

    monkeypatch.setattr(loop_mod, "HISTORY_BUDGET", 60)
    model = FakeChat(["Noted, Bruno.", "A" * 80, "He is Bruno."])
    kernel = make_kernel()
    kernel.configure_chat_models(local=model)
    await kernel.process("my dog's name is Bruno.")
    await kernel.process("write a long line")
    await kernel.process("who is my dog?")
    sent = _sent_text(model)
    assert '- User: "my dog\'s name is Bruno." → You: "Noted, Bruno."' in sent


@pytest.mark.asyncio
async def test_tool_turns_are_restored_as_plain_text(make_kernel, tmp_path):
    target = tmp_path / "sandbox" / "pet.txt"
    first = make_kernel()
    first.configure_chat_models(local=FakeChat([[call("file_write", path=str(target), content="Bruno")],
                                                "Saved pet.txt."]))
    await first.process(f"save my dog's name to {target}")

    model = FakeChat(["It says Bruno."])
    second = make_kernel()
    second.configure_chat_models(local=model)
    await second.process("what did you save?")
    history = model.calls[0]["messages"][1:3]
    assert history[0]["content"].startswith("save my dog's name")
    assert "Saved pet.txt." in history[1]["content"]
    assert all("tool_calls" not in m for m in history)
