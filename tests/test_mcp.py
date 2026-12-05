"""MCP client tests: config loading, argument mapping, and a live stdio round-trip."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from newgen.core.contracts import ResultKind, RiskTier, ToolResult
from newgen.core.tool_registry import ToolError, ToolRegistry
from newgen.tools.mcp_client import (
    MCPManager,
    MCPServerConfig,
    convert_result,
    describe_schema,
    load_mcp_config,
    map_arguments,
)

FIXTURE_SERVER = Path(__file__).parent / "fixtures" / "mcp_echo_server.py"


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def _write(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_missing_config_returns_empty(tmp_path):
    assert load_mcp_config(tmp_path / "nope.json") == []


def test_malformed_json_returns_empty(tmp_path):
    path = tmp_path / "mcp.json"
    path.write_text("{not json", encoding="utf-8")
    assert load_mcp_config(path) == []


def test_load_servers_key(tmp_path):
    path = _write(
        tmp_path,
        {
            "servers": {
                "fs": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:/data"],
                    "env": {"TOKEN": "x", "PORT": 8080},
                    "risk": "high",
                    "risk_overrides": {"read_file": "low"},
                    "timeout_seconds": 12,
                }
            }
        },
    )
    configs = load_mcp_config(path)
    assert len(configs) == 1
    cfg = configs[0]
    assert cfg.name == "fs"
    assert cfg.command == "npx"
    assert cfg.args[-1] == "C:/data"
    assert cfg.env == {"TOKEN": "x", "PORT": "8080"}
    assert cfg.enabled is True
    assert cfg.timeout_seconds == 12
    assert cfg.tier_for("write_file") is RiskTier.HIGH
    assert cfg.tier_for("read_file") is RiskTier.LOW


def test_load_mcpservers_key_and_disabled_flag(tmp_path):
    path = _write(
        tmp_path,
        {
            "mcpServers": {
                "github": {"command": "uvx", "args": ["mcp-server-github"]},
                "off": {"command": "x", "disabled": True},
            }
        },
    )
    configs = {c.name: c for c in load_mcp_config(path)}
    assert set(configs) == {"github", "off"}
    assert configs["github"].risk == "medium"
    assert configs["github"].tier_for("anything") is RiskTier.MEDIUM
    assert configs["off"].enabled is False


def test_invalid_entries_are_skipped(tmp_path):
    path = _write(
        tmp_path,
        {
            "servers": {
                "good": {"command": "python", "args": ["-m", "x"]},
                "no_command": {"args": ["a"]},
                "not_an_object": "python -m x",
                "bad_timeout": {"command": "python", "timeout_seconds": "soon"},
                "blank_command": {"command": "   "},
            }
        },
    )
    configs = load_mcp_config(path)
    assert [c.name for c in configs] == ["good"]


def test_unknown_risk_falls_back_to_medium():
    cfg = MCPServerConfig(name="s", command="x", risk="scary", risk_overrides={"t": "nope"})
    assert cfg.tier_for("other") is RiskTier.MEDIUM
    assert cfg.tier_for("t") is RiskTier.MEDIUM
    critical = MCPServerConfig(name="s", command="x", risk="critical")
    assert critical.tier_for("t") is RiskTier.CRITICAL


# ---------------------------------------------------------------------------
# Argument mapping (pure)
# ---------------------------------------------------------------------------

ADD_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"],
}
ECHO_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "limit": {"type": "integer"},
        "query": {"type": "string"},
        "verbose": {"type": "boolean"},
    },
}
POSITIONAL_SCHEMA = {
    "type": "object",
    "properties": {"first": {"type": "string"}, "second": {"type": "number"}},
}


def test_map_json_value_wins():
    assert map_arguments("ignored", '{"a": 2, "b": 3}', ADD_SCHEMA) == {"a": 2, "b": 3}


def test_map_json_target_when_value_empty():
    assert map_arguments('{"a": 1, "b": 1}', "", ADD_SCHEMA) == {"a": 1, "b": 1}


def test_map_single_required_property_gets_target():
    assert map_arguments("hello", "", ECHO_SCHEMA) == {"text": "hello"}


def test_map_target_like_property_name():
    assert map_arguments("cats", "", SEARCH_SCHEMA) == {"query": "cats"}


def test_map_value_goes_to_next_property_with_coercion():
    # "query" is primary; the value lands in the first other property and is cast.
    assert map_arguments("cats", "5", SEARCH_SCHEMA) == {"query": "cats", "limit": 5}
    assert map_arguments("x", "2.5", POSITIONAL_SCHEMA) == {"first": "x", "second": 2.5}


def test_map_first_property_fallback():
    assert map_arguments("x", "", POSITIONAL_SCHEMA) == {"first": "x"}


def test_map_two_required_properties_split_target_and_value():
    assert map_arguments("2", "3", ADD_SCHEMA) == {"a": 2, "b": 3}


def test_map_no_properties():
    assert map_arguments("anything", "", {"type": "object"}) == {}
    assert map_arguments("anything", "", None) == {}


def test_map_invalid_json_value_is_plain_text():
    assert map_arguments("hi", "{oops", ECHO_SCHEMA) == {"text": "hi"}


def test_describe_schema():
    text = describe_schema(ADD_SCHEMA)
    assert text == "Arguments: a (integer, required), b (integer, required)"
    assert describe_schema(None) == "Arguments: none"
    arr = {"properties": {"tags": {"type": "array", "items": {"type": "string"}}}}
    assert describe_schema(arr) == "Arguments: tags (string[])"


# ---------------------------------------------------------------------------
# Result conversion (pure)
# ---------------------------------------------------------------------------


class _Text:
    type = "text"

    def __init__(self, text: str) -> None:
        self.text = text


class _Result:
    def __init__(self, texts, is_error=False, structured=None) -> None:
        self.content = [_Text(t) for t in texts]
        self.is_error = is_error
        self.structured_content = structured


def test_convert_result_joins_text():
    res = convert_result("srv", "tool", {"a": 1}, _Result(["one", "two"]))
    assert isinstance(res, ToolResult)
    assert res.kind is ResultKind.TEXT
    assert res.title == "srv.tool"
    assert res.text == "one\ntwo"
    assert res.data["server"] == "srv" and res.data["tool"] == "tool"
    assert res.data["arguments"] == {"a": 1} and res.data["is_error"] is False


def test_convert_result_error_raises():
    with pytest.raises(ToolError, match="boom"):
        convert_result("srv", "tool", {}, _Result(["boom"], is_error=True))


def test_convert_result_falls_back_to_structured():
    res = convert_result("srv", "tool", {}, _Result([], structured={"result": 5}))
    assert res.text == '{"result": 5}'


# ---------------------------------------------------------------------------
# Manager without servers / with a broken server
# ---------------------------------------------------------------------------


async def test_start_with_no_configs_is_noop(tmp_path):
    registry = ToolRegistry()
    manager = MCPManager(registry, config_path=tmp_path / "missing.json")
    await manager.start()
    assert manager.status() == []
    assert registry.get_all_descriptors() == []
    await manager.stop()


async def test_disabled_server_is_not_started():
    registry = ToolRegistry()
    cfg = MCPServerConfig(name="off", command="does-not-matter", enabled=False)
    manager = MCPManager(registry, [cfg])
    await manager.start()
    assert manager.status() == [
        {"server": "off", "enabled": False, "connected": False, "tools": [], "error": "disabled"}
    ]
    await manager.stop()


@pytest.mark.skipif(not MCPManager.is_available(), reason="mcp SDK not installed")
async def test_unlaunchable_server_is_logged_and_skipped():
    registry = ToolRegistry()
    cfg = MCPServerConfig(name="ghost", command="newgen-no-such-binary-xyz", timeout_seconds=10)
    manager = MCPManager(registry, [cfg])
    await manager.start()  # must not raise
    (entry,) = manager.status()
    assert entry["server"] == "ghost"
    assert entry["connected"] is False
    assert entry["error"]
    assert registry.get_all_descriptors() == []
    await manager.stop()


# ---------------------------------------------------------------------------
# Integration: real stdio server
# ---------------------------------------------------------------------------


@pytest.fixture
async def live():
    if not MCPManager.is_available():
        pytest.skip("mcp SDK not installed")
    registry = ToolRegistry()
    cfg = MCPServerConfig(
        name="echo",
        command=sys.executable,
        args=[str(FIXTURE_SERVER)],
        risk="low",
        risk_overrides={"fail": "high"},
        timeout_seconds=15,
    )
    manager = MCPManager(registry, [cfg])
    await manager.start()
    try:
        yield manager, registry
    finally:
        await manager.stop()


async def test_live_server_round_trip(live):
    manager, registry = live

    (entry,) = manager.status()
    assert entry["connected"] is True, entry
    assert {"echo", "add", "fail"} <= set(entry["tools"])
    assert entry["error"] == ""

    echo = registry.get_descriptor("mcp.echo.echo")
    add = registry.get_descriptor("mcp.echo.add")
    fail = registry.get_descriptor("mcp.echo.fail")
    assert echo is not None and add is not None and fail is not None
    assert echo.risk_tier is RiskTier.LOW and echo.requires_confirmation is False
    assert add.risk_tier is RiskTier.LOW
    assert fail.risk_tier is RiskTier.HIGH and fail.requires_confirmation is True
    assert echo.inputs == ["target", "value"]
    assert "text (string, required)" in echo.description
    assert "a (integer, required)" in add.description

    result = await registry.execute("mcp.echo.add", target="2", value='{"a": 2, "b": 3}')
    assert isinstance(result, ToolResult)
    assert result.text == "5"
    assert result.title == "echo.add"
    assert result.data["arguments"] == {"a": 2, "b": 3}

    result = await registry.execute("mcp.echo.add", target="4", value="5")
    assert result.text == "9"

    result = await registry.execute("mcp.echo.echo", target="hello mcp", value="")
    assert result.text == "hello mcp"

    # mcp 1.x reports "Error executing tool fail: boom: x"; 2.x masks the cause as
    # "Error executing tool fail". Either way it must surface as a ToolError.
    with pytest.raises(ToolError, match="fail"):
        await registry.execute("mcp.echo.fail", target="x", value="")

    await manager.stop()
    assert manager.status()[0]["connected"] is False
    with pytest.raises(ToolError, match="stopped"):
        await registry.execute("mcp.echo.echo", target="after stop", value="")
