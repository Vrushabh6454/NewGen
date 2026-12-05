"""Cloud providers (OpenAI-compatible, Claude), provider catalog, settings modes, setup downloads."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from newgen.config.settings import Settings
from newgen.providers.chat import ChatModelError
from newgen.providers.cloud import anthropic_chat
from newgen.providers.cloud.anthropic_chat import ClaudeChat, to_anthropic_messages, tool_calls_from
from newgen.providers.cloud.catalog import PROVIDERS, chat_models, pick_default_model
from newgen.providers.cloud.factory import build_cloud_chat
from newgen.providers.cloud.openai_compat import OpenAICompatChat, list_openai_models


def _sse(*chunks: dict[str, Any]) -> bytes:
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


TOOLS = [{"type": "function", "function": {
    "name": "file_read", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}},
                   "required": ["path"]}}}]


# ----------------------------------------------------------------------------- catalog


def test_chat_models_filters_and_prefers():
    openai = PROVIDERS["openai"]
    ids = ["text-embedding-3-small", "whisper-1", "gpt-4o-mini", "gpt-5-mini", "dall-e-3", "gpt-5"]
    assert chat_models(openai, ids)[:3] == ["gpt-5-mini", "gpt-5", "gpt-4o-mini"]
    assert pick_default_model(openai, ids) == "gpt-5-mini"
    assert pick_default_model(PROVIDERS["custom"], ["llama3.2"]) == "llama3.2"
    assert pick_default_model(PROVIDERS["anthropic"], []) == "claude-opus-5-5"


# ----------------------------------------------------------------------------- OpenAI-compatible


@pytest.mark.asyncio
async def test_openai_compat_streams_and_sends_auth():
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=_sse(
            {"choices": [{"delta": {"content": "Hi"}}], "model": "grok-4"},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1",
                                                    "function": {"name": "file_read", "arguments": '{"path":"a"}'}}]}}]},
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
        ))

    chat = OpenAICompatChat("grok", "xAI Grok", "https://api.x.ai/v1/", "xai-key", "grok-4",
                            transport=httpx.MockTransport(handler))
    events = [e async for e in chat.stream([{"role": "user", "content": "hi", "_provider": {}}], TOOLS)]
    assert seen["auth"] == "Bearer xai-key"
    assert seen["url"] == "https://api.x.ai/v1/chat/completions"
    assert seen["body"]["model"] == "grok-4" and seen["body"]["max_tokens"] == 2048
    assert "_provider" not in seen["body"]["messages"][0]
    assert "".join(e.text for e in events if e.type == "text") == "Hi"
    assert next(e for e in events if e.type == "tool_calls").tool_calls[0].arguments == {"path": "a"}
    assert events[-1].usage["model"] == "grok-4"
    assert chat.name == "cloud:grok" and not chat.is_local and chat.is_available()


@pytest.mark.asyncio
async def test_openai_compat_retries_without_rejected_temperature():
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported value: 'temperature' does not "
                                                                  "support 0.3 with this model."}})
        return httpx.Response(200, content=_sse({"choices": [{"delta": {"content": "ok"}}]}))

    chat = OpenAICompatChat("openai", "OpenAI", "https://api.openai.com/v1", "sk", "gpt-5-mini",
                            transport=httpx.MockTransport(handler))
    text = "".join([e.text async for e in chat.stream([{"role": "user", "content": "hi"}]) if e.type == "text"])
    assert text == "ok"
    assert "max_completion_tokens" in bodies[0] and "max_tokens" not in bodies[0]  # OpenAI's newer parameter
    assert "temperature" not in bodies[-1] and len(bodies) == 2
    # remembered: the next request goes straight through
    [e async for e in chat.stream([{"role": "user", "content": "again"}])]
    assert len(bodies) == 3


@pytest.mark.asyncio
async def test_openai_compat_cools_down_after_rate_limit():
    now = [100.0]
    chat = OpenAICompatChat("openai", "OpenAI", "https://x/v1", "sk", "gpt-5", clock=lambda: now[0],
                            transport=httpx.MockTransport(lambda r: httpx.Response(429, text="rate limited")))
    with pytest.raises(ChatModelError) as err:
        [e async for e in chat.stream([{"role": "user", "content": "hi"}])]
    assert err.value.transient and not chat.is_available()
    now[0] += 61
    assert chat.is_available()


@pytest.mark.asyncio
async def test_list_openai_models_bad_key():
    transport = httpx.MockTransport(lambda r: httpx.Response(401, json={"error": "bad key"}))
    with pytest.raises(ChatModelError) as err:
        await list_openai_models("https://x/v1", "nope", transport=transport)
    assert not err.value.transient
    ok = httpx.MockTransport(lambda r: httpx.Response(200, json={"data": [{"id": "m1"}, {"id": "m2"}]}))
    assert await list_openai_models("https://x/v1", "k", transport=ok) == ["m1", "m2"]


# ----------------------------------------------------------------------------- Claude


def test_to_anthropic_messages_converts_and_replays_own_turns():
    own_blocks = [{"type": "thinking", "thinking": "", "signature": "sig"},
                  {"type": "tool_use", "id": "t2", "name": "file_read", "input": {"path": "b"}}]
    messages = [
        {"role": "system", "content": "You are NewGen."},
        {"role": "user", "content": "read a and b"},
        # a turn from the local model: plain blocks
        {"role": "assistant", "content": "Reading a.", "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "file_read", "arguments": '{"path": "a"}'}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "A"},
        # Claude's own turn: replayed verbatim (thinking block included)
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t2", "type": "function", "function": {"name": "file_read", "arguments": '{"path": "b"}'}}],
         "_provider": {"name": "cloud:anthropic", "data": own_blocks}},
        {"role": "tool", "tool_call_id": "t2", "content": "B"},
        {"role": "user", "content": "thanks"},
    ]
    system, out = to_anthropic_messages(messages, "cloud:anthropic")
    assert system == "You are NewGen."
    assert [m["role"] for m in out] == ["user", "assistant", "user", "assistant", "user"]
    assert out[1]["content"][1] == {"type": "tool_use", "id": "t1", "name": "file_read", "input": {"path": "a"}}
    assert out[2]["content"] == [{"type": "tool_result", "tool_use_id": "t1", "content": "A"}]
    assert out[3]["content"] == own_blocks
    # the tool result and the next user text share one user turn, results first
    assert out[4]["content"][0]["type"] == "tool_result" and out[4]["content"][1]["text"] == "thanks"


def test_tool_calls_from_checks_schema_and_truncation():
    blocks = [{"type": "text", "text": "x"},
              {"type": "tool_use", "id": "a", "name": "file_read", "input": {"path": "p", "lines": 3}},
              {"type": "tool_use", "id": "b", "name": "file_read", "input": {"lines": "3"}}]
    good, bad = tool_calls_from(blocks, TOOLS)
    assert good.id == "a" and good.arguments == {"path": "p", "lines": 3} and not good.parse_error
    assert "missing required" in bad.parse_error
    assert all("cut off" in c.parse_error for c in tool_calls_from(blocks, TOOLS, truncated=True))
    wrong_type = tool_calls_from([{"type": "tool_use", "id": "c", "name": "file_read",
                                   "input": {"path": "p", "lines": True}}], TOOLS)[0]
    assert "lines" in wrong_type.parse_error


class _FakeStream:
    def __init__(self, texts: list[str], final: Any) -> None:
        self._texts, self._final = texts, final

    async def __aenter__(self) -> _FakeStream:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    def __aiter__(self) -> Any:
        async def gen() -> Any:
            for t in self._texts:
                yield SimpleNamespace(type="text", text=t)
        return gen()

    async def get_final_message(self) -> Any:
        return self._final


class _FakeClaudeClient:
    def __init__(self, texts: list[str], final: Any) -> None:
        self.params: dict[str, Any] = {}
        outer = self

        class Messages:
            def stream(self, **params: Any) -> _FakeStream:
                outer.params = params
                return _FakeStream(texts, final)

        self.beta = SimpleNamespace(messages=Messages())


@pytest.mark.asyncio
async def test_claude_chat_streams_tools_and_request_shape():
    content = [{"type": "thinking", "thinking": "", "signature": "s"},
               {"type": "text", "text": "Let me read it."},
               {"type": "tool_use", "id": "toolu_1", "name": "file_read", "input": {"path": "a"}}]
    final = SimpleNamespace(content=content, stop_reason="tool_use", model="claude-opus-5-5",
                            usage=SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=50,
                                                  cache_creation_input_tokens=0))
    client = _FakeClaudeClient(["Let me ", "read it."], final)
    chat = ClaudeChat("", "claude-opus-5-5", client=client)
    events = [e async for e in chat.stream([{"role": "system", "content": "S"},
                                            {"role": "user", "content": "read a"}], TOOLS, max_tokens=1024)]
    p = client.params
    assert p["system"] == "S" and p["max_tokens"] >= 16000 and "temperature" not in p
    assert p["thinking"]["type"] == "adaptive" and p["output_config"] == {"effort": "low"}
    assert p["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}
    assert p["fallbacks"] == "default"
    assert set(p["betas"]) == {anthropic_chat.BETA_THINKING_BINDING, anthropic_chat.BETA_FALLBACK}
    assert p["tools"][0]["name"] == "file_read" and p["tools"][0]["eager_input_streaming"] is True
    assert "".join(e.text for e in events if e.type == "text") == "Let me read it."
    calls = next(e for e in events if e.type == "tool_calls")
    assert calls.tool_calls[0].id == "toolu_1" and calls.provider_data == content
    done = events[-1]
    assert done.type == "done" and done.usage["prompt_tokens"] == 150 and done.provider_data == content


@pytest.mark.asyncio
async def test_claude_refusal_before_output_raises():
    final = SimpleNamespace(content=[], stop_reason="refusal", model="claude-opus-5-5", usage=None)
    chat = ClaudeChat("", "claude-opus-5-5", client=_FakeClaudeClient([], final))
    with pytest.raises(ChatModelError) as err:
        [e async for e in chat.stream([{"role": "user", "content": "x"}])]
    assert not err.value.transient


def test_claude_older_model_gets_no_thinking_options():
    chat = ClaudeChat("", "claude-haiku-4-5", client=object())
    assert chat.request_options() == {"cache_control": {"type": "ephemeral"}}


# ----------------------------------------------------------------------------- settings + factory


def _settings(**kw: Any) -> Settings:
    s = Settings(**kw)
    s.resolve()
    return s


def test_gemini_key_alone_keeps_the_old_behaviour(tmp_path, monkeypatch):
    monkeypatch.setenv("NEWGEN_MODELS_DIR", str(tmp_path))
    s = _settings(gemini_api_key="g", local_chat_model_path="m.gguf")
    assert (s.cloud_provider, s.llm_mode, s.agent_primary) == ("gemini", "both", "local")
    assert s.cloud_api_key == "g" and s.uses_cloud and s.uses_local


def test_other_provider_turns_off_gemini_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("NEWGEN_MODELS_DIR", str(tmp_path))
    s = _settings(gemini_api_key="g", cloud_provider="openai", cloud_api_key="sk", cloud_model="gpt-5")
    assert s.gemini_api_key == "" and s.llm_mode == "cloud" and s.agent_primary == "cloud"
    chat = build_cloud_chat(s)
    assert isinstance(chat, OpenAICompatChat) and chat.model == "gpt-5"


def test_local_mode_disables_cloud(tmp_path, monkeypatch):
    monkeypatch.setenv("NEWGEN_MODELS_DIR", str(tmp_path))
    s = _settings(llm_mode="local", gemini_api_key="g", local_chat_model_path="m.gguf")
    assert s.gemini_api_key == "" and not s.uses_cloud and s.agent_primary == "local"


def test_both_mode_keeps_user_primary_and_builds_claude(tmp_path, monkeypatch):
    monkeypatch.setenv("NEWGEN_MODELS_DIR", str(tmp_path))
    s = _settings(llm_mode="both", agent_primary="cloud", cloud_provider="anthropic", cloud_api_key="sk-ant")
    assert s.agent_primary == "cloud"
    chat = build_cloud_chat(s)
    assert isinstance(chat, ClaudeChat) and chat.model == "claude-opus-5-5"


def test_default_local_model_found_in_models_dir(tmp_path, monkeypatch):
    from newgen.config.settings import DEFAULT_LOCAL_CHAT_MODEL

    monkeypatch.setenv("NEWGEN_MODELS_DIR", str(tmp_path))
    (tmp_path / DEFAULT_LOCAL_CHAT_MODEL).write_bytes(b"x")
    s = _settings()
    assert s.local_chat_model_path == str(tmp_path / DEFAULT_LOCAL_CHAT_MODEL) and s.llm_mode == "local"


def test_save_choices_stores_keys_in_credential_store(tmp_path, monkeypatch):
    from newgen.config import secrets
    from newgen.config import settings as settings_module
    from newgen.setup import first_run

    stored: dict[str, str] = {}
    monkeypatch.setattr(secrets, "set_secret", lambda name, value: stored.__setitem__(name, value) or True)
    monkeypatch.setattr(secrets, "get_secret", lambda name: stored.get(name, ""))
    monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setenv("NEWGEN_MODELS_DIR", str(tmp_path / "models"))
    for var in ("GEMINI_API_KEY", "NEWGEN_GEMINI_API_KEY", "NEWGEN_CLOUD_API_KEY", "NEWGEN_LOCAL_CHAT_MODEL",
                "NEWGEN_LOCAL_MODEL_PATH", "NEWGEN_LLM_MODE", "NEWGEN_CLOUD_PROVIDER", "NEWGEN_AGENT_PRIMARY",
                "TYPESAFE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)

    s = first_run.save_choices(first_run.SetupChoices(
        mode="both", provider="grok", api_key="xai-1", model="grok-4", jev_key="jev-1", primary="cloud",
        gpu_layers=20))
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["cloud_provider"] == "grok" and saved["setup_complete"] is True
    assert "xai-1" not in json.dumps(saved) and "jev-1" not in json.dumps(saved)  # keys never in the file
    assert stored == {secrets.CLOUD_API_KEY: "xai-1", secrets.JEV_API_KEY: "jev-1"}
    assert s.cloud_api_key == "xai-1" and s.agent_primary == "cloud" and s.local_server_gpu_layers == 20
    assert not first_run.needs_setup(s)


# ----------------------------------------------------------------------------- kernel switch


def test_kernel_switches_primary_only_with_two_models():
    from newgen.core.kernel import AgentKernel

    kernel = AgentKernel.__new__(AgentKernel)
    kernel._agent_loop = SimpleNamespace(local=object(), cloud=object(), primary="local")
    assert kernel.set_agent_primary("cloud") and kernel._agent_loop.primary == "cloud"
    assert not kernel.set_agent_primary("sideways")
    kernel._agent_loop = SimpleNamespace(local=object(), cloud=None, primary="local")
    assert not kernel.set_agent_primary("cloud") and kernel._agent_loop.primary == "local"


# ----------------------------------------------------------------------------- downloads


def test_download_resumes_a_partial_file(tmp_path):
    from newgen.setup.downloads import download

    data = bytes(range(256)) * 40
    dest = tmp_path / "model.bin"
    (tmp_path / "model.bin.part").write_bytes(data[:1000])
    ranges: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range", "")
        ranges.append(rng)
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        return httpx.Response(206 if rng else 200, content=data[start:])

    progress: list[tuple[int, int]] = []
    download("https://example/model.bin", dest, lambda d, t, s: progress.append((d, t)),
             transport=httpx.MockTransport(handler))
    assert dest.read_bytes() == data and ranges == ["bytes=1000-"]
    assert progress[-1] == (len(data), len(data)) and not (tmp_path / "model.bin.part").exists()


def test_download_gives_up_on_missing_file(tmp_path):
    from newgen.setup.downloads import download

    with pytest.raises(RuntimeError):
        download("https://example/missing", tmp_path / "x", retries=2,
                 transport=httpx.MockTransport(lambda r: httpx.Response(404)))


def test_components_per_mode():
    from newgen.setup.downloads import components

    local = {c.id for c in components("local", "cuda")}
    cloud = {c.id for c in components("cloud")}
    assert {"llama_server", "chat_model", "parakeet", "kokoro"} <= local
    assert "chat_model" not in cloud and {"parakeet", "kokoro", "vad", "kws"} <= cloud
