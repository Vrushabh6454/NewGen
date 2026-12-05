"""New task vs follow-up: earlier tasks don't leak; a waiting question doesn't swallow a new request."""

from __future__ import annotations

import numpy as np
import pytest

from newgen.core.contracts import TaskStatus
from newgen.core.task_threads import GAP_SECONDS, is_new_task, thread_texts
from tests.test_agent_loop import FakeChat, agent_kernel, call  # noqa: F401 (fixture)

_VOCAB = ["whatsapp", "message", "morning", "notepad", "tab", "python", "calendar", "script", "poem", "rain",
          "save", "desktop", "intelligence", "artificial"]


def embed(texts: list[str]) -> np.ndarray:
    out = np.full((len(texts), len(_VOCAB) + 1), 0.0, dtype=np.float32)
    for i, text in enumerate(texts):
        low = text.lower()
        for j, word in enumerate(_VOCAB):
            if word in low:
                out[i, j] = 1.0
        out[i, -1] = 0.05  # unrelated texts score just above 0
    return out / np.linalg.norm(out, axis=1, keepdims=True)


WHATSAPP = [[{"role": "user", "content": "send good morning to Munkar on whatsapp"},
             {"role": "assistant", "content": "I can't send WhatsApp messages. Where should I save the message?"}]]


# ------------------------------------------------------------------ the rule


def test_rule():
    texts = thread_texts(WHATSAPP)
    assert texts[0].startswith("send good morning")
    assert is_new_task("write some text about artificial intelligence", texts, embed, None)
    assert not is_new_task("save the whatsapp message on my desktop", texts, embed, None)
    assert not is_new_task("no, in notepad", texts, embed, None)          # short: a follow-up
    assert not is_new_task("write some text about artificial intelligence", texts, None, None)  # no model yet
    assert is_new_task("yes", texts, embed, last_time=0.0, now=GAP_SECONDS + 1)  # long pause
    assert not is_new_task("anything at all here", [], embed, None)       # nothing to compare with


# ------------------------------------------------------------------ in the agent loop


def _ready(kernel):
    kernel._semantic_memory._embedder = embed
    return kernel


@pytest.mark.asyncio
async def test_new_task_leaves_earlier_turns_as_summaries(agent_kernel):
    model = FakeChat(["I can't send WhatsApp messages. Where should I save the message instead?",
                      "Here is some text about AI."])
    kernel = _ready(agent_kernel(local=model))
    await kernel.process("send good morning to Munkar on whatsapp")
    kernel.agent_loop.cancel_pending()
    await kernel.process("write some text about artificial intelligence")
    sent = model.calls[-1]["messages"]
    history = sent[1:-1]
    assert not any("whatsapp" in str(m.get("content", "")).lower() for m in history)
    assert "Earlier in this conversation" in sent[-1]["content"]  # still there as a summary line
    assert "whatsapp" in sent[-1]["content"].lower()


@pytest.mark.asyncio
async def test_follow_up_keeps_the_thread(agent_kernel):
    model = FakeChat(["Here's a poem about rain. Where should I save it?", "Saved."])
    kernel = _ready(agent_kernel(local=model))
    await kernel.process("write a poem about rain")
    await kernel.process("save the rain poem on my desktop please")
    history = model.calls[-1]["messages"][1:-1]
    assert any("poem about rain" in str(m.get("content", "")) for m in history)


@pytest.mark.asyncio
async def test_shortcut_turns_reach_the_agent_history(agent_kernel):
    model = FakeChat(["Opening a new tab in Notepad."])
    kernel = _ready(agent_kernel(local=model))
    kernel._note_agent_turn("Open a notepad.", "<speak>Launched Notepad.</speak>")
    kernel._note_agent_turn("Open new tab", "Launched new tab")
    await kernel.process("No, I mean in notepad.")
    history = model.calls[-1]["messages"][1:-1]
    assert [m["content"] for m in history] == ["Open a notepad.", "Launched Notepad.", "Open new tab",
                                               "Launched new tab"]


@pytest.mark.asyncio
async def test_new_request_parks_the_waiting_question(agent_kernel):
    model = FakeChat([[call("ask_user", question="Where should I save the WhatsApp message?")],
                      "Here's the calendar script.", "Saved the message on your Desktop."])
    kernel = _ready(agent_kernel(local=model))
    await kernel.process("send good morning to Munkar on whatsapp")
    waiting = kernel.agent_loop._pending.task
    assert kernel.agent_loop.has_pending

    out = await kernel.process("create a python script that prints a calendar")
    assert "calendar script" in out
    assert waiting.status == TaskStatus.PAUSED
    assert [s.task for s in kernel.agent_loop.parked] == [waiting]
    assert "create a python script" in model.calls[-1]["messages"][-1]["content"]  # a new task, not an answer

    assert kernel.agent_loop.resume_parked(waiting.id)
    await kernel.process("on my desktop")  # now answers the WhatsApp question
    assert "The user answered: on my desktop" in str(model.calls[-1]["messages"])
    assert kernel.agent_loop.parked == []


@pytest.mark.asyncio
async def test_an_answer_still_answers(agent_kernel):
    model = FakeChat([[call("ask_user", question="Where should I save the poem about rain?")], "Saved."])
    kernel = _ready(agent_kernel(local=model))
    await kernel.process("write a poem about rain and save it")
    await kernel.process("save the rain poem on my desktop")
    assert kernel.agent_loop.parked == []
    assert "The user answered: save the rain poem on my desktop" in str(model.calls[-1]["messages"])
