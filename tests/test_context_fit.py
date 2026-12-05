"""Requests are fitted to the local model's context window; overflows retry locally."""

from __future__ import annotations

import pytest

from newgen.core.context_fit import estimate_tokens, fit_messages, is_overflow, reported_prompt_tokens
from newgen.providers.chat import ChatModelError
from tests.test_agent_loop import FakeChat, agent_kernel, call, tool_messages  # noqa: F401 (fixture)

SYSTEM = {"role": "system", "content": "s" * 400}


def turn(n: int, size: int = 400) -> list[dict]:
    return [{"role": "user", "content": f"question {n} " + "q" * size},
            {"role": "assistant", "content": f"answer {n} " + "a" * size}]


def test_nothing_changes_when_it_fits():
    msgs = [SYSTEM, *turn(1), {"role": "user", "content": "hi"}]
    before = [dict(m) for m in msgs]
    assert fit_messages(msgs, [], budget=10_000, history_len=2) == []
    assert msgs == before


def test_older_results_are_trimmed_before_history_is_dropped():
    current = [{"role": "user", "content": "do it"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "x"}}]},
               {"role": "tool", "tool_call_id": "1", "content": "OLD " + "p" * 3000},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "function": {"name": "x"}}]},
               {"role": "tool", "tool_call_id": "2", "content": "NEW " + "n" * 800}]
    msgs = [SYSTEM, *turn(1), *current]
    budget = estimate_tokens(msgs, []) - 700
    assert fit_messages(msgs, [], budget, history_len=2) == []
    assert msgs[1]["content"].startswith("question 1")  # history kept
    assert "trimmed to save space" in msgs[5]["content"] and msgs[7]["content"].startswith("NEW " + "n" * 800)


def test_oldest_history_turns_are_dropped_whole():
    msgs = [SYSTEM, *turn(1), *turn(2), *turn(3), {"role": "user", "content": "now"}]
    budget = estimate_tokens([SYSTEM, *turn(3), {"role": "user", "content": "now"}], []) + 10
    dropped = fit_messages(msgs, [], budget, history_len=6)
    assert [t[0]["content"][:10] for t in dropped] == ["question 1", "question 2"]
    assert [m["content"][:10] for m in msgs[1:3]] == ["question 3", "answer 3 a"]


def test_the_newest_result_is_cut_last():
    msgs = [SYSTEM, {"role": "user", "content": "read the page"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "x"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "P" * 20_000}]
    budget = estimate_tokens(msgs[:3], []) + 600
    fit_messages(msgs, [], budget, history_len=0)
    assert estimate_tokens(msgs, []) <= budget + 80
    assert msgs[3]["content"].startswith("P" * 500)


def test_overflow_error_parsing():
    e = ChatModelError('llama-server HTTP 400: {"error":{"code":400,"message":"request (8207 tokens) exceeds the '
                       'available context size (8192 tokens)","type":"exceed_context_size_error",'
                       '"n_prompt_tokens":8207,"n_ctx":8192}}')
    assert is_overflow(e) and reported_prompt_tokens(e) == 8207
    assert not is_overflow(ChatModelError("HTTP 503"))


# ------------------------------------------------------------------ in the agent loop


class SmallChat(FakeChat):
    """A local model with a small context window."""

    def __init__(self, script, context_tokens: int) -> None:
        super().__init__(script)
        self.context_tokens = context_tokens


@pytest.mark.asyncio
async def test_long_history_is_fitted_and_digested(agent_kernel):
    replies = [f"Reply {i}: " + "r" * 1200 for i in range(4)] + ["OK."]
    model = SmallChat(replies, context_tokens=1)
    kernel = agent_kernel(local=model)
    model.context_tokens = None  # roomy while the history builds up
    for i in range(4):
        await kernel.process(f"question {i} " + "x" * 1200)
    loop = kernel.agent_loop
    fixed = estimate_tokens(model.calls[0]["messages"][:1], model.calls[0]["tools"])
    from newgen.core.agent_loop import REPLY_TOKENS

    model.context_tokens = REPLY_TOKENS + 64 + fixed + 1200  # room for about one old turn
    await kernel.process("and now?")
    sent = model.calls[-1]["messages"]
    assert estimate_tokens(sent, model.calls[-1]["tools"]) <= model.context_tokens - REPLY_TOKENS
    assert "question 0" not in str(sent[1:-1])  # oldest turns dropped from the history...
    assert "question 0" in loop._context.digest() or "question 0" in sent[-1]["content"]  # ...into the digest


@pytest.mark.asyncio
async def test_overflow_retries_locally_instead_of_switching(agent_kernel):
    overflow = ChatModelError('HTTP 400: {"type":"exceed_context_size_error","n_prompt_tokens":9000,"n_ctx":8192}')
    local = SmallChat([overflow, "Done locally."], context_tokens=8192)
    cloud = FakeChat(["from the cloud"], name="cloud:fake", local=False)
    kernel = agent_kernel(local=local, cloud=cloud)
    out = await kernel.process("hello")
    assert "Done locally." in out and cloud.calls == []
    assert kernel.agent_loop._chars_per_token < 3.3


@pytest.mark.asyncio
async def test_big_page_results_do_not_overflow(agent_kernel, tmp_path):
    big = tmp_path / "sandbox" / "big.txt"
    big.parent.mkdir(parents=True, exist_ok=True)
    big.write_text("line of text\n" * 3000, encoding="utf-8")
    model = SmallChat([[call("file_read", path=str(big))], [call("file_read", path=str(big))], "Read it."],
                      context_tokens=1)
    kernel = agent_kernel(local=model)
    fixed = estimate_tokens([{"role": "system", "content": kernel.agent_loop._system_prompt()}],
                            kernel.agent_loop._tool_list(None))
    from newgen.core.agent_loop import REPLY_TOKENS

    model.context_tokens = REPLY_TOKENS + 64 + fixed + 900
    out = await kernel.process(f"read {big} twice")
    assert "Read it." in out
    last = model.calls[-1]
    assert estimate_tokens(last["messages"], last["tools"]) <= model.context_tokens - REPLY_TOKENS
    assert "trimmed to save space" in tool_messages(model)[0]
