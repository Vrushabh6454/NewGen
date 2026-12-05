"""Agent loop: answers, tool calls, asking the user, escalation, failure handling."""

from __future__ import annotations

import json
from typing import Any

import pytest

from newgen.core.agent_loop import QUESTION_MARKER, SpeakFormatter
from newgen.core.contracts import TaskStatus
from newgen.events.event_bus import EventType
from newgen.providers.chat import ChatEvent, ChatModelError, ToolCall


class FakeChat:
    """Scripted chat model. Each script item is a str (answer), a list of ToolCalls,
    an Exception to raise, or a callable(messages, tools) returning one of those."""

    def __init__(self, script: list[Any], name: str = "local:fake", local: bool = True) -> None:
        self.script = list(script)
        self._name = name
        self._local = local
        self.calls: list[dict[str, Any]] = []
        self.available = True

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_local(self) -> bool:
        return self._local

    def is_available(self) -> bool:
        return self.available

    async def stream(self, messages, tools=None, *, max_tokens=1024, temperature=0.3):
        self.calls.append({"messages": json.loads(json.dumps(messages, default=str)), "tools": tools})
        item = self.script.pop(0) if self.script else "OK."
        if callable(item):
            item = item(messages, tools)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, list):
            yield ChatEvent("tool_calls", tool_calls=item)
        else:
            for i in range(0, len(item), 7):  # stream in small pieces
                yield ChatEvent("text", text=item[i:i + 7])
        yield ChatEvent("done", usage={})


def call(name: str, **args: Any) -> ToolCall:
    return ToolCall(name=name, arguments=args)


@pytest.fixture
def agent_kernel(make_kernel):
    def _make(local=None, cloud=None, primary="local", confirm=None):
        kernel = make_kernel(confirm=confirm)
        kernel.configure_chat_models(local=local, cloud=cloud, primary=primary)
        return kernel
    return _make


def tool_messages(model: FakeChat, index: int = -1) -> list[str]:
    return [m["content"] for m in model.calls[index]["messages"] if m["role"] == "tool"]


# --------------------------------------------------------------------------- answers


@pytest.mark.asyncio
async def test_chat_answer_is_one_call_and_spoken(agent_kernel):
    model = FakeChat(["Hello! How can I help?"])
    kernel = agent_kernel(local=model)
    out = await kernel.process("hello")
    assert out == "<speak>Hello! How can I help?</speak>"
    assert len(model.calls) == 1
    task = list(kernel._tasks.values())[-1]
    assert task.status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_long_answer_speaks_only_first_paragraph(agent_kernel):
    reply = "Here's the script, it's on your screen.\n\n```python\nprint(1)\n```"
    kernel = agent_kernel(local=FakeChat([reply]))
    out = await kernel.process("write a script")
    assert out.startswith("<speak>Here's the script, it's on your screen.</speak>")
    assert "```python" in out.split("</speak>", 1)[1]


def test_speak_formatter_passes_existing_tags_through():
    fmt = SpeakFormatter()
    out = fmt.feed("<speak>Hi there.</speak> more") + fmt.close()
    assert out == "<speak>Hi there.</speak> more"


def test_speak_formatter_handles_split_code_fence():
    fmt = SpeakFormatter()
    out = "".join(fmt.feed(p) for p in ["Here it is.", "\n`", "``py", "\nx=1\n```"]) + fmt.close()
    assert out.startswith("<speak>Here it is.</speak>")
    assert "```py" in out


# --------------------------------------------------------------------------- tools


@pytest.mark.asyncio
async def test_tool_call_then_answer_writes_file(agent_kernel, tmp_path):
    target = tmp_path / "sandbox" / "a.txt"
    model = FakeChat([[call("file_write", path=str(target), content="hi")], "Created a.txt."])
    kernel = agent_kernel(local=model)
    events = []

    async def on_done(event):
        events.append(event)

    kernel._event_bus.subscribe(EventType.TOOL_COMPLETED, on_done)
    out = await kernel.process("create a.txt with hi")
    assert target.read_text() == "hi"
    assert "Created a.txt." in out
    assert len(model.calls) == 2
    assert any("Wrote" in t or "a.txt" in t for t in tool_messages(model))
    task = list(kernel._tasks.values())[-1]
    assert [s.action for s in task.plan.steps] == ["file.write"]
    assert events, "UI should get a tool card"


@pytest.mark.asyncio
async def test_relative_path_is_rejected_and_model_asks(agent_kernel, tmp_path):
    folder = tmp_path / "sandbox"
    model = FakeChat([
        [call("file_write", path="xyz.py", content="print(1)")],
        lambda msgs, tools: [call("ask_user", question="Where should I save xyz.py?")]
        if "ask_user" in tool_messages_from(msgs)[-1] else "wrong",
        [call("file_write", path=str(folder / "xyz.py"), content="print(1)")],
        "Saved xyz.py.",
    ])
    kernel = agent_kernel(local=model)
    first = await kernel.process("make xyz.py that prints 1")
    assert first.startswith(QUESTION_MARKER) and "Where should I save" in first
    assert kernel.has_pending_question
    assert not (folder / "xyz.py").exists()
    second = await kernel.process(str(folder))
    assert (folder / "xyz.py").read_text() == "print(1)"
    assert "Saved xyz.py." in second
    assert not kernel.has_pending_question
    answer_msg = tool_messages(model)[-2]
    assert str(folder) in answer_msg  # the user's answer reached the model


def tool_messages_from(messages: list[dict[str, Any]]) -> list[str]:
    return [m["content"] for m in messages if m["role"] == "tool"]


@pytest.mark.asyncio
async def test_cancel_drops_waiting_task(agent_kernel):
    kernel = agent_kernel(local=FakeChat([[call("ask_user", question="Which file?")]]))
    await kernel.process("find the quarterly report")
    assert kernel.has_pending_question
    out = await kernel.process("never mind")
    assert "dropped" in out
    assert not kernel.has_pending_question


@pytest.mark.asyncio
async def test_denied_confirmation_tells_model_not_to_work_around(agent_kernel):
    async def deny(request):
        return False

    model = FakeChat([[call("terminal_run", command="dir")], "I couldn't run it because you declined."])
    kernel = agent_kernel(local=model, confirm=deny)
    out = await kernel.process("list files with dir")
    result = tool_messages(model)[-1]
    assert "denied" in result and "Don't try to work around" in result
    assert "declined" in out


@pytest.mark.asyncio
async def test_repeated_failure_is_nudged_then_stopped(agent_kernel, tmp_path):
    missing = str(tmp_path / "nope.txt")
    model = FakeChat([[call("file_read", path=missing)]] * 3 + ["The file doesn't exist."])
    kernel = agent_kernel(local=model)
    out = await kernel.process("read nope.txt")
    results = tool_messages(model)
    assert "failed twice" in results[1]
    assert "Stop retrying" in results[2]
    assert "doesn't exist" in out


@pytest.mark.asyncio
async def test_repeated_failure_escalates_to_cloud(agent_kernel, tmp_path):
    missing = str(tmp_path / "nope.txt")
    local = FakeChat([[call("file_read", path=missing)]] * 2)
    cloud = FakeChat(["Cloud here: that file is missing."], name="cloud:fake", local=False)
    kernel = agent_kernel(local=local, cloud=cloud)
    out = await kernel.process("read nope.txt")
    assert "Cloud here" in out
    assert len(local.calls) == 2 and len(cloud.calls) == 1
    assert kernel.agent_loop.last_stats["escalated"] is True


@pytest.mark.asyncio
async def test_escalate_tool_hands_task_to_cloud(agent_kernel):
    local = FakeChat([[call("escalate", reason="needs knowledge")]])
    cloud = FakeChat(["Python 3.10 added match statements."], name="cloud:fake", local=False)
    kernel = agent_kernel(local=local, cloud=cloud)
    out = await kernel.process("when did python get match?")
    assert "3.10" in out
    escalate_offered = any(t["function"]["name"] == "escalate" for t in local.calls[0]["tools"])
    assert escalate_offered
    assert not any(t["function"]["name"] == "escalate" for t in cloud.calls[0]["tools"])


@pytest.mark.asyncio
async def test_no_escalate_tool_without_cloud(agent_kernel):
    local = FakeChat(["Hi."])
    kernel = agent_kernel(local=local)
    await kernel.process("hi")
    names = {t["function"]["name"] for t in local.calls[0]["tools"]}
    assert "escalate" not in names and "ask_user" in names and "file_write" in names


@pytest.mark.asyncio
async def test_local_error_switches_to_cloud(agent_kernel):
    local = FakeChat([ChatModelError("connection refused")])
    cloud = FakeChat(["Answer from cloud."], name="cloud:fake", local=False)
    kernel = agent_kernel(local=local, cloud=cloud)
    out = await kernel.process("hello")
    assert "Answer from cloud." in out


@pytest.mark.asyncio
async def test_all_models_failing_reports_error(agent_kernel):
    kernel = agent_kernel(local=FakeChat([ChatModelError("connection refused")]))
    out = await kernel.process("hello")
    assert "couldn't reach a language model" in out
    task = list(kernel._tasks.values())[-1]
    assert task.status == TaskStatus.FAILED


@pytest.mark.asyncio
async def test_empty_answer_gets_one_nudge(agent_kernel):
    model = FakeChat(["", "Here you go."])
    kernel = agent_kernel(local=model)
    out = await kernel.process("summarize")
    assert "Here you go." in out
    assert model.calls[1]["messages"][-1]["content"].startswith("Please give your final answer")


@pytest.mark.asyncio
async def test_unknown_tool_and_bad_arguments_are_reported(agent_kernel):
    bad = ToolCall(name="file_read", arguments={}, parse_error="arguments were not valid JSON")
    model = FakeChat([[call("teleport", where="mars")], [bad], "Sorry."])
    kernel = agent_kernel(local=model)
    await kernel.process("do it")
    results = tool_messages(model)
    assert "no tool named 'teleport'" in results[0]
    assert "not valid JSON" in results[1]


@pytest.mark.asyncio
async def test_step_limit(agent_kernel, tmp_path):
    folder = str(tmp_path)
    model = FakeChat([[call("file_list", path=folder)]] * 20)
    kernel = agent_kernel(local=model)
    kernel.agent_loop.max_steps = 3
    out = await kernel.process("keep listing")
    assert "step limit" in out
    assert len(model.calls) == 3


@pytest.mark.asyncio
async def test_history_carries_previous_turns(agent_kernel):
    model = FakeChat(["Nice to meet you.", "You're a data analyst."])
    kernel = agent_kernel(local=model)
    await kernel.process("I work as a data analyst")
    await kernel.process("what do I do?")
    roles = [(m["role"], m["content"]) for m in model.calls[1]["messages"][1:]]
    assert roles[0] == ("user", "I work as a data analyst")
    assert roles[1][0] == "assistant" and "Nice to meet you" in roles[1][1]
    assert roles[-1][0] == "user" and roles[-1][1].endswith("\nwhat do I do?")
    assert roles[-1][1].startswith("[Now: ")  # per-turn context rides in the user message


@pytest.mark.asyncio
async def test_system_prompt_is_identical_across_turns(agent_kernel):
    """A static system prompt keeps llama-server's cached prefix (prompt + tools) valid."""
    model = FakeChat(["One.", "Two."])
    kernel = agent_kernel(local=model)
    await kernel.process("first")
    await kernel.process("second")
    assert model.calls[0]["messages"][0] == model.calls[1]["messages"][0]
    assert model.calls[0]["tools"] == model.calls[1]["tools"]


@pytest.mark.asyncio
async def test_short_preamble_before_tool_call_is_not_shown(agent_kernel, tmp_path):
    folder = str(tmp_path)

    class Preamble(FakeChat):
        async def stream(self, messages, tools=None, **kw):
            self.calls.append({"messages": messages, "tools": tools})
            if len(self.calls) == 1:
                yield ChatEvent("text", text="Let me check.")
                yield ChatEvent("tool_calls", tool_calls=[call("file_list", path=folder)])
            else:
                yield ChatEvent("text", text="The folder has your files.")
            yield ChatEvent("done")

    kernel = agent_kernel(local=Preamble([]))
    out = await kernel.process("what's in the folder?")
    assert "Let me check" not in out
    assert out == "<speak>The folder has your files.</speak>"


@pytest.mark.asyncio
async def test_failed_last_action_is_flagged_even_if_model_claims_success(agent_kernel, tmp_path):
    model = FakeChat([[call("file_read", path=str(tmp_path / "missing.txt"))], "Done! I read it."])
    kernel = agent_kernel(local=model)
    out = await kernel.process("read missing.txt")
    assert "⚠ Not done: file.read failed" in out
    assert "⚠" not in out.split("</speak>")[0]  # shown, not spoken
    assert list(kernel._tasks.values())[-1].status == TaskStatus.FAILED


@pytest.mark.asyncio
async def test_no_flag_when_a_later_step_recovered(agent_kernel, tmp_path):
    (tmp_path / "ok.txt").write_text("hello")
    model = FakeChat([[call("file_read", path=str(tmp_path / "missing.txt"))],
                      [call("file_read", path=str(tmp_path / "ok.txt"))], "It says hello."])
    kernel = agent_kernel(local=model)
    out = await kernel.process("read the file")
    assert "Not done" not in out
    assert list(kernel._tasks.values())[-1].status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_pipeline_used_without_chat_models(make_kernel):
    kernel = make_kernel()
    assert kernel.agent_loop is None
    status = await kernel.process("status")
    assert "plan pipeline" in status


@pytest.mark.asyncio
async def test_status_shows_agent_models(agent_kernel):
    kernel = agent_kernel(local=FakeChat([]), cloud=FakeChat([], name="cloud:fake", local=False))
    status = await kernel.process("status")
    assert "agent loop" in status and "local:fake (ready)" in status and "cloud:fake (ready)" in status


# --------------------------------------------------------------------------- auto-approval of harmless code


@pytest.mark.asyncio
async def test_harmless_python_runs_without_approval(agent_kernel):
    asked = []

    async def confirm(request):
        asked.append(request.action)
        return False

    model = FakeChat([[call("compute_with_python", code="print(37 * 49)")], "It's 1813."])
    kernel = agent_kernel(local=model, confirm=confirm)
    await kernel.process("what is 37 times 49?")
    assert asked == []
    assert tool_messages(model)[-1].startswith("1813\n(This only ran the code")


@pytest.mark.asyncio
async def test_risky_python_still_asks(agent_kernel):
    asked = []

    async def confirm(request):
        asked.append(request.action)
        return False

    model = FakeChat([[call("compute_with_python", code="import os\nprint(os.listdir('.'))")], "Okay."])
    kernel = agent_kernel(local=model, confirm=confirm)
    await kernel.process("list files with python")
    assert asked == ["python.run"]
    assert "denied" in tool_messages(model)[-1]


@pytest.mark.asyncio
async def test_run_saved_script_in_one_step(agent_kernel, tmp_path):
    script = tmp_path / "table.py"
    script.write_text("for i in range(1, 4):\n    print(i * 7)")

    async def confirm(request):
        return True

    model = FakeChat([[call("run_python_file", path=str(script))], "Here's the output."])
    kernel = agent_kernel(local=model, confirm=confirm)
    await kernel.process("show the output of table.py")
    assert tool_messages(model)[-1] == "7\n14\n21"
    assert len(model.calls) == 2


# --------------------------------------------------------------------------- full-turn history


@pytest.mark.asyncio
async def test_next_turn_sees_previous_tool_calls_and_paths(agent_kernel, tmp_path):
    target = tmp_path / "sandbox" / "table.py"
    model = FakeChat([[call("file_write", path=str(target), content="print(7)")], "Saved table.py.", "Ran it."])
    kernel = agent_kernel(local=model)
    await kernel.process("save a script")
    await kernel.process("run the file we saved")
    msgs = model.calls[-1]["messages"]
    assert any(m["role"] == "tool" and "table.py" in m["content"] for m in msgs)       # earlier result
    args = [json.loads(c["function"]["arguments"]) for m in msgs for c in (m.get("tool_calls") or [])]
    assert {"path": str(target), "content": "print(7)"} in args                     # earlier call + path
    earlier_user = [m["content"] for m in msgs if m["role"] == "user"][0]
    assert earlier_user == "save a script"  # stored without the per-turn [Now: ...] context


@pytest.mark.asyncio
async def test_history_stays_within_budget(agent_kernel):
    import newgen.core.agent_loop as al

    model = FakeChat(["x" * 3000] * 6)
    kernel = agent_kernel(local=model)
    for i in range(6):
        await kernel.process(f"turn {i}")
    history = [m for m in model.calls[-1]["messages"][1:-1]]
    size = sum(len(m["content"]) for m in history)
    assert size <= al.HISTORY_BUDGET + al.HISTORY_TEXT_CHARS + 100
    assert history and history[-1]["role"] == "assistant"  # the most recent turn is always kept
