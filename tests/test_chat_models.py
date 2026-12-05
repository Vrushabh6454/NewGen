"""Chat model plumbing: tool schemas, llama-server streaming, Gemini conversion/budget/fallback, adapter."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from newgen.core.contracts import RiskTier, ToolDescriptor
from newgen.core.tool_schemas import function_name, is_full_path, map_call, tool_schema
from newgen.providers.chat import ChatEvent, ChatModelError, ToolCall, parse_arguments
from newgen.providers.chat_adapter import ChatModelLLM
from newgen.providers.gemini.chat import GeminiChat, RequestBudget, to_gemini_contents
from newgen.providers.local.llama_server import LlamaServerChat, LlamaServerProcess

# --------------------------------------------------------------------------- tool schemas


def desc(name: str, **kw: Any) -> ToolDescriptor:
    return ToolDescriptor(name=name, description=kw.pop("description", "d (target = x)"),
                          risk_tier=kw.pop("risk_tier", RiskTier.LOW), **kw)


def test_function_names_are_provider_safe():
    assert function_name("file.write") == "file_write"
    assert function_name("mcp.my-server.do.thing") == "mcp_my-server_do_thing"


def test_builtin_schema_uses_named_parameters():
    schema = tool_schema(desc("file.write", risk_tier=RiskTier.MEDIUM))["function"]
    assert schema["name"] == "file_write"
    assert set(schema["parameters"]["properties"]) == {"path", "content"}
    assert schema["parameters"]["required"] == ["path"]


def test_high_risk_tools_say_they_ask_first():
    schema = tool_schema(desc("terminal.run", risk_tier=RiskTier.HIGH, requires_confirmation=True))["function"]
    assert "approve" in schema["description"]


def test_unknown_tool_gets_generic_schema_and_hint_is_stripped():
    schema = tool_schema(desc("custom.thing", inputs=["target", "value"], required_inputs=["target"]))["function"]
    assert schema["parameters"]["required"] == ["target"]
    assert "(target" not in schema["description"]


def test_tool_with_own_json_schema_gets_arguments_as_json():
    own = {"type": "object", "properties": {"q": {"type": "string"}, "n": {"type": "integer"}}}
    d = desc("mcp.srv.search", parameters=own)
    assert tool_schema(d)["function"]["parameters"] == own
    mapped = map_call(d, {"q": "cats", "n": 3})
    assert json.loads(mapped.value) == {"q": "cats", "n": 3} and not mapped.error


def test_relative_path_is_rejected_with_ask_hint():
    mapped = map_call(desc("file.write"), {"path": "xyz.py", "content": "x"})
    assert "ask_user" in mapped.error


def test_known_folder_alias_and_missing_parent(tmp_path, monkeypatch):
    import newgen.core.tool_schemas as ts

    monkeypatch.setattr(ts, "_FOLDERS", {"Home": str(tmp_path), "Desktop": str(tmp_path / "Desk")})
    (tmp_path / "Desk").mkdir()
    ok = map_call(desc("file.write"), {"path": "Desktop\\notes.txt", "content": "hi"})
    assert ok.target == str(tmp_path / "Desk" / "notes.txt") and ok.value == "hi" and not ok.error
    bad = map_call(desc("file.write"), {"path": str(tmp_path / "nope" / "a.txt")})
    assert "doesn't exist" in bad.error
    assert is_full_path("Desktop/a.txt") and not is_full_path("a.txt")


def test_enum_and_required_validation():
    assert "must be one of" in map_call(desc("screen.scroll"), {"direction": "sideways"}).error
    assert "Missing required argument 'command'" in map_call(desc("terminal.run"), {}).error
    mapped = map_call(desc("screen.type"), {"text": "hello", "into": "search box"})
    assert (mapped.target, mapped.value) == ("search box", "hello")


def test_parse_arguments_tolerates_fences():
    assert parse_arguments('```json\n{"a": 1}\n```') == ({"a": 1}, "")
    assert parse_arguments("[1,2]")[1]
    assert parse_arguments({"x": 1}) == ({"x": 1}, "")


def test_chat_model_error_transient_detection():
    assert ChatModelError("503 UNAVAILABLE").transient
    assert not ChatModelError("400 bad request").transient


# --------------------------------------------------------------------------- llama-server


def _sse(*chunks: dict[str, Any]) -> bytes:
    return b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_llama_server_streams_text_and_tool_calls():
    body = _sse(
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "file_", "arguments": '{"pa'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "write", "arguments": 'th": "C:\\\\a.txt"}'}}]}}]},
        {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 4}, "timings": {"prompt_n": 2, "cache_n": 8}},
    )
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    chat = LlamaServerChat(base_url="http://test", transport=httpx.MockTransport(handler))
    events = [e async for e in chat.stream([{"role": "user", "content": "hi", "_provider": {"x": 1}}],
                                           [{"type": "function", "function": {"name": "file_write"}}])]
    assert "".join(e.text for e in events if e.type == "text") == "Hello"
    calls = next(e for e in events if e.type == "tool_calls").tool_calls
    assert calls[0].name == "file_write" and calls[0].arguments == {"path": "C:\\a.txt"} and calls[0].id == "c1"
    assert events[-1].type == "done" and events[-1].usage["timings"]["cache_n"] == 8
    assert seen["cache_prompt"] is True and seen["tool_choice"] == "auto"
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
    assert "_provider" not in seen["messages"][0]  # private keys never sent


@pytest.mark.asyncio
async def test_llama_server_http_error_raises():
    chat = LlamaServerChat(base_url="http://test",
                           transport=httpx.MockTransport(lambda r: httpx.Response(500, text="boom")))
    with pytest.raises(ChatModelError) as err:
        async for _ in chat.stream([{"role": "user", "content": "hi"}]):
            pass
    assert err.value.transient


def test_llama_server_command_flags(tmp_path):
    exe, model = tmp_path / "llama-server.exe", tmp_path / "m.gguf"
    cmd = LlamaServerProcess(exe, model, ctx_size=4096, port=1234).command()
    assert ["--port", "1234"] == cmd[cmd.index("--port"):cmd.index("--port") + 2]
    assert "--jinja" in cmd and cmd[cmd.index("-ngl") + 1] == "999"
    assert cmd[cmd.index("--reasoning") + 1] == "off"
    assert cmd[cmd.index("--checkpoint-min-step") + 1] == "256"
    fit = LlamaServerProcess(exe, model, gpu_layers=None, port=1).command()
    assert "-ngl" not in fit
    with pytest.raises(FileNotFoundError):
        LlamaServerProcess(exe, model).start()


# --------------------------------------------------------------------------- Gemini


def test_request_budget_minute_and_day(tmp_path):
    now = [1_000_000.0]
    budget = RequestBudget(rpm=2, rpd=3, path=tmp_path / "b.json", clock=lambda: now[0])
    assert budget.allows("m")
    budget.record("m"); budget.record("m")
    assert not budget.allows("m")          # 2 per minute used
    now[0] += 61
    assert budget.allows("m")
    budget.record("m")
    now[0] += 61
    assert not budget.allows("m")          # 3 per day used
    reloaded = RequestBudget(rpm=2, rpd=3, path=tmp_path / "b.json", clock=lambda: now[0])
    assert reloaded.used_today("m") == 3   # persisted
    now[0] += 86_400
    assert reloaded.allows("m")            # new day


def test_gemini_contents_conversion():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [ToolCall("file_read", {"path": "C:\\a"}, id="c1").to_message()]},
        {"role": "tool", "tool_call_id": "c1", "content": "file text"},
        {"role": "user", "content": "thanks"},
    ]
    system, contents = to_gemini_contents(msgs, "cloud:gemini")
    assert system == "sys"
    roles = [c.role for c in contents]
    # Another model's tool call (no text of its own) becomes a "step already done" note with its
    # result on the user side, merged with the surrounding user text; nothing for Gemini to imitate.
    assert roles == ["user"]
    texts = [p.text for p in contents[0].parts]
    assert texts[0] == "hi" and texts[2] == "thanks"
    assert texts[1].startswith('(Step already done: tool file_read with {"path": "C:\\\\a"}. Its result:)')
    assert texts[1].endswith("file text")
    assert not any("[called" in t for t in texts)


def test_gemini_replays_own_parts_with_function_response():
    from google.genai import types

    part = types.Part(function_call=types.FunctionCall(name="file_read", args={"path": "C:\\a"}))
    msgs = [{"role": "user", "content": "read"},
            {"role": "assistant", "content": "", "tool_calls": [ToolCall("file_read", {}, id="c9").to_message()],
             "_provider": {"name": "cloud:gemini", "data": [part]}},
            {"role": "tool", "tool_call_id": "c9", "content": "abc"}]
    _, contents = to_gemini_contents(msgs, "cloud:gemini")
    assert contents[1].parts[0] is part
    assert contents[2].parts[0].function_response.name == "file_read"


class _FakeModels:
    def __init__(self, behaviour: dict[str, Any]) -> None:
        self.behaviour = behaviour
        self.calls: list[str] = []

    async def generate_content_stream(self, model: str, contents: Any, config: Any) -> Any:
        from google.genai import types

        self.calls.append(model)
        outcome = self.behaviour[model]
        if isinstance(outcome, Exception):
            raise outcome

        async def gen() -> Any:
            for part in outcome:
                yield types.GenerateContentResponse(
                    candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))],
                    usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=5,
                                                                             candidates_token_count=2))
        return gen()


class _FakeClient:
    def __init__(self, behaviour: dict[str, Any]) -> None:
        self.aio = type("Aio", (), {})()
        self.aio.models = _FakeModels(behaviour)


@pytest.mark.asyncio
async def test_gemini_falls_back_and_cools_down(tmp_path):
    from google.genai import types

    client = _FakeClient({
        "a": Exception("503 UNAVAILABLE high demand"),
        "b": [types.Part(text="Hi "), types.Part(text="there", thought=True), types.Part(text="you")],
    })
    now = [1000.0]
    chat = GeminiChat("", ["a", "b"], client=client, clock=lambda: now[0],
                      budget=RequestBudget(rpm=0, rpd=0, path=tmp_path / "b.json", clock=lambda: now[0]))
    events = [e async for e in chat.stream([{"role": "user", "content": "hello"}])]
    assert "".join(e.text for e in events if e.type == "text") == "Hi you"  # thoughts hidden
    assert client.aio.models.calls == ["a", "b"]
    assert chat.last_model == "b"
    [e async for e in chat.stream([{"role": "user", "content": "again"}])]
    assert client.aio.models.calls == ["a", "b", "b"]  # "a" is cooling down
    now[0] += 61
    [e async for e in chat.stream([{"role": "user", "content": "later"}])]
    assert client.aio.models.calls[-2:] == ["a", "b"]


@pytest.mark.asyncio
async def test_gemini_tool_calls_and_daily_quota(tmp_path):
    from google.genai import types

    call_part = types.Part(function_call=types.FunctionCall(name="web_search", args={"query": "x"}))
    client = _FakeClient({"a": Exception("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel"),
                          "b": [call_part]})
    budget = RequestBudget(rpm=0, rpd=20, path=tmp_path / "b.json")
    chat = GeminiChat("", ["a", "b"], client=client, budget=budget)
    events = [e async for e in chat.stream([{"role": "user", "content": "search"}], [
        {"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}])]
    calls = next(e for e in events if e.type == "tool_calls")
    assert calls.tool_calls[0].name == "web_search" and calls.tool_calls[0].arguments == {"query": "x"}
    assert calls.provider_data  # raw parts kept for thought signatures
    assert not budget.allows("a")  # daily quota marked as used up


@pytest.mark.asyncio
async def test_gemini_all_models_unavailable(tmp_path):
    chat = GeminiChat("", ["a"], client=_FakeClient({"a": Exception("503 UNAVAILABLE")}),
                      budget=RequestBudget(rpm=0, rpd=0, path=tmp_path / "b.json"))
    with pytest.raises(ChatModelError) as err:
        [e async for e in chat.stream([{"role": "user", "content": "x"}])]
    assert err.value.transient
    assert not chat.is_available()  # cooling down


# --------------------------------------------------------------------------- adapter


class _Echo:
    name = "local:echo"
    is_local = True

    def is_available(self) -> bool:
        return True

    async def stream(self, messages: Any, tools: Any = None, **kw: Any) -> Any:
        text = messages[-1]["content"]
        if "Classify" in text:
            text = '{"intent_category": "information_query", "confidence": 0.9}'
        yield ChatEvent("text", text=text)
        yield ChatEvent("done")


@pytest.mark.asyncio
async def test_adapter_exposes_legacy_interface():
    llm = ChatModelLLM(_Echo())
    assert llm.get_name().startswith("local")
    assert await llm.generate("ping") == "ping"
    assert "".join([c async for c in llm.generate_stream("abc")]) == "abc"
    assert (await llm.classify("hi"))["intent_category"] == "information_query"
    assert (await llm.plan("do x", {}))["steps"][0]["action"] == "respond"


# --------------------------------------------------------------------------- stale server cleanup


def _fake_tasks(monkeypatch, names: dict[int, str]) -> list[list[str]]:
    import newgen.providers.local.llama_server as ls

    killed: list[list[str]] = []
    monkeypatch.setattr(ls, "_image_name", lambda pid: names.get(pid, ""))
    monkeypatch.setattr(ls.subprocess, "run", lambda cmd, **kw: killed.append(cmd))
    monkeypatch.setattr(ls.os, "name", "nt")
    return killed


def test_server_of_a_running_newgen_is_left_alone(tmp_path, monkeypatch):
    import newgen.providers.local.llama_server as ls

    monkeypatch.setattr(ls, "PID_PATH", tmp_path / "llama-server.pid")
    ls.PID_PATH.write_text("111 222")
    killed = _fake_tasks(monkeypatch, {111: "llama-server.exe", 222: "python.exe"})
    ls._stop_stale_server()
    assert killed == [] and ls.PID_PATH.exists()


def test_server_whose_owner_died_is_stopped(tmp_path, monkeypatch):
    import newgen.providers.local.llama_server as ls

    monkeypatch.setattr(ls, "PID_PATH", tmp_path / "llama-server.pid")
    ls.PID_PATH.write_text("111 222")
    killed = _fake_tasks(monkeypatch, {111: "llama-server.exe"})  # owner 222 is gone
    ls._stop_stale_server()
    assert killed and killed[0][:3] == ["taskkill", "/PID", "111"]
    assert not ls.PID_PATH.exists()
