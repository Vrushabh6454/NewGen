"""MCP client — connect stdio MCP servers and expose their tools to the agent.

Servers are declared in ``~/.newgen/mcp.json``::

    {
      "servers": {
        "filesystem": {
          "command": "npx",
          "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:/Users/me/Documents"],
          "env": {},
          "risk": "medium",
          "risk_overrides": {"write_file": "high"}
        }
      }
    }

(``mcpServers`` — the key used by Claude Desktop / Cursor — is accepted too.)

Each MCP tool becomes a registry tool named ``mcp.<server>.<tool>`` whose handler
takes the usual ``(target, value)`` pair and maps it onto the tool's JSON-schema
arguments (see :func:`map_arguments`).

The ``mcp`` SDK is optional: this module imports without it and
:meth:`MCPManager.start` simply logs and returns when it is missing.

Concurrency note: the SDK's stdio transport and session are anyio task groups,
and anyio refuses to exit a cancel scope from a task other than the one that
entered it. Each server connection therefore lives in its own owner task that
enters the context managers, waits for a stop signal, and exits them — so
``start()``/``stop()``/tool calls may come from any task in the loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from newgen.core.contracts import ResultKind, RiskTier, ToolDescriptor, ToolResult
from newgen.core.tool_registry import ToolError, ToolRegistry

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path.home() / ".newgen" / "mcp.json"

#: Property names the planner is likely to mean by a bare ``target``.
_TARGET_LIKE_NAMES = (
    "target", "query", "path", "text", "url", "command", "input", "prompt", "name",
)

_RISK_ALIASES = {
    "low": RiskTier.LOW,
    "medium": RiskTier.MEDIUM,
    "med": RiskTier.MEDIUM,
    "high": RiskTier.HIGH,
    "critical": RiskTier.CRITICAL,
    "block": RiskTier.CRITICAL,
    "blocked": RiskTier.CRITICAL,
}

# How long stop() waits for a server's owner task to unwind before cancelling it.
_SHUTDOWN_GRACE_SECONDS = 8.0


def parse_risk_tier(value: str | RiskTier | None, default: RiskTier = RiskTier.MEDIUM) -> RiskTier:
    """Map a config string ("low"/"medium"/"high"/"critical") to a RiskTier."""
    if isinstance(value, RiskTier):
        return value
    if value is None:
        return default
    tier = _RISK_ALIASES.get(str(value).strip().lower())
    if tier is None:
        logger.warning("Unknown MCP risk tier %r; using %s", value, default.value)
        return default
    return tier


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class MCPServerConfig(BaseModel):
    """One stdio MCP server entry from ``mcp.json``."""

    name: str = Field(min_length=1)
    command: str = Field(min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    risk: str = Field(default="medium", description="Default tier for this server's tools")
    risk_overrides: dict[str, str] = Field(
        default_factory=dict, description="MCP tool name -> risk tier override"
    )
    enabled: bool = True
    timeout_seconds: float = Field(default=30.0, gt=0)

    @field_validator("args", mode="before")
    @classmethod
    def _coerce_args(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value]
        return value

    @field_validator("env", mode="before")
    @classmethod
    def _coerce_env(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): str(v) for k, v in value.items()}
        return value

    @field_validator("name", "command")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned

    def tier_for(self, tool_name: str) -> RiskTier:
        """Risk tier for one of this server's tools (override, else server default)."""
        default = parse_risk_tier(self.risk)
        override = self.risk_overrides.get(tool_name)
        return parse_risk_tier(override, default) if override is not None else default


def _server_entries(data: Any) -> dict[str, Any]:
    """Pull the server map out of the file's top-level object (either key style)."""
    if not isinstance(data, dict):
        return {}
    merged: dict[str, Any] = {}
    for key in ("mcpServers", "servers"):  # "servers" wins on duplicates
        block = data.get(key)
        if isinstance(block, dict):
            merged.update(block)
        elif isinstance(block, list):
            for item in block:
                if isinstance(item, dict) and item.get("name"):
                    merged[str(item["name"])] = item
    return merged


def load_mcp_config(path: Path | None = None) -> list[MCPServerConfig]:
    """Load server configs from ``mcp.json``.

    Missing file -> ``[]``. Malformed JSON -> logged, ``[]``. Invalid entries are
    logged and skipped so one bad server never hides the others.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        logger.debug("No MCP config at %s", cfg_path)
        return []
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Could not read MCP config %s: %s", cfg_path, exc)
        return []

    configs: list[MCPServerConfig] = []
    for name, entry in _server_entries(data).items():
        if not isinstance(entry, dict):
            logger.warning("MCP server %r: entry must be an object, skipping", name)
            continue
        raw = dict(entry)
        raw["name"] = name
        # Claude Desktop style "disabled": true
        if "enabled" not in raw and isinstance(raw.get("disabled"), bool):
            raw["enabled"] = not raw["disabled"]
        raw.pop("disabled", None)
        try:
            configs.append(MCPServerConfig(**raw))
        except (ValidationError, TypeError) as exc:
            logger.warning("MCP server %r: invalid config, skipping (%s)", name, _short_error(exc))
    return configs


# ---------------------------------------------------------------------------
# Schema helpers (pure functions, unit-tested)
# ---------------------------------------------------------------------------


def _schema_properties(schema: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(schema, dict):
        return {}
    props = schema.get("properties")
    if not isinstance(props, dict):
        return {}
    return {str(k): (v if isinstance(v, dict) else {}) for k, v in props.items()}


def _schema_required(schema: dict[str, Any] | None) -> list[str]:
    if not isinstance(schema, dict):
        return []
    req = schema.get("required")
    return [str(r) for r in req] if isinstance(req, list) else []


def _prop_type(prop: dict[str, Any]) -> str:
    """Compact type label for a JSON-schema property."""
    t = prop.get("type")
    if isinstance(t, list):
        return "|".join(str(x) for x in t if x != "null") or "any"
    if isinstance(t, str):
        if t == "array":
            items = prop.get("items")
            inner = _prop_type(items) if isinstance(items, dict) else "any"
            return f"{inner}[]"
        return t
    for combo in ("anyOf", "oneOf"):
        variants = prop.get(combo)
        if isinstance(variants, list):
            labels = [_prop_type(v) for v in variants if isinstance(v, dict)]
            labels = [x for x in labels if x not in ("null", "any")]
            if labels:
                return "|".join(dict.fromkeys(labels))
    if "enum" in prop and isinstance(prop["enum"], list):
        return "enum(" + ",".join(str(x) for x in prop["enum"][:6]) + ")"
    return "any"


def describe_schema(schema: dict[str, Any] | None) -> str:
    """Render an input schema compactly: ``Arguments: a (integer, required), b (integer)``."""
    props = _schema_properties(schema)
    if not props:
        return "Arguments: none"
    required = set(_schema_required(schema))
    parts = []
    for name, prop in props.items():
        label = f"{name} ({_prop_type(prop)}"
        if name in required:
            label += ", required"
        label += ")"
        parts.append(label)
    return "Arguments: " + ", ".join(parts)


def _coerce_to_type(value: str, prop: dict[str, Any]) -> Any:
    """Best-effort cast of a string argument to the property's declared type."""
    t = prop.get("type")
    types = set(t) if isinstance(t, list) else {t} if isinstance(t, str) else set()
    s = value.strip()
    try:
        if "integer" in types:
            return int(s)
        if "number" in types:
            f = float(s)
            return int(f) if f.is_integer() and "." not in s else f
        if "boolean" in types:
            low = s.lower()
            if low in ("true", "yes", "1", "on"):
                return True
            if low in ("false", "no", "0", "off"):
                return False
        if "array" in types or "object" in types:
            parsed = json.loads(s)
            if ("array" in types and isinstance(parsed, list)) or (
                "object" in types and isinstance(parsed, dict)
            ):
                return parsed
    except (ValueError, json.JSONDecodeError):
        pass
    return value


def _parse_json_object(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s.startswith("{"):
        return None
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def map_arguments(target: str, value: str, schema: dict[str, Any] | None) -> dict[str, Any]:
    """Map the planner's ``(target, value)`` onto an MCP tool's arguments.

    Order of preference:
      1. ``value`` is a JSON object -> used verbatim as the arguments.
      2. ``target`` is a JSON object (and ``value`` empty) -> used verbatim.
      3. Exactly one required property -> ``{that: target}``.
      4. A property named target/query/path/text/url/command/... -> ``{name: target}``.
      5. Otherwise ``{first_property: target}``.
    In cases 3-5 a non-empty ``value`` goes into the next free property
    (preferring a required one). String values are cast to the declared type.
    """
    target = target if target is not None else ""
    value = value if value is not None else ""

    from_value = _parse_json_object(value)
    if from_value is not None:
        return from_value
    if not value.strip():
        from_target = _parse_json_object(target)
        if from_target is not None:
            return from_target

    props = _schema_properties(schema)
    if not props:
        return {}
    required = [r for r in _schema_required(schema) if r in props]

    primary: str | None = None
    if len(required) == 1:
        primary = required[0]
    else:
        lowered = {name.lower(): name for name in props}
        for candidate in _TARGET_LIKE_NAMES:
            if candidate in lowered:
                primary = lowered[candidate]
                break
        if primary is None:
            primary = next(iter(props))

    args: dict[str, Any] = {}
    if target != "" or not value:
        args[primary] = _coerce_to_type(target, props[primary])

    if value != "":
        secondary = next((r for r in required if r != primary), None)
        if secondary is None:
            secondary = next((p for p in props if p != primary), None)
        if secondary is not None:
            args[secondary] = _coerce_to_type(value, props[secondary])
        elif target == "":
            args[primary] = _coerce_to_type(value, props[primary])
    return args


# ---------------------------------------------------------------------------
# SDK access (lazy)
# ---------------------------------------------------------------------------


def _sdk_available() -> bool:
    try:
        return importlib.util.find_spec("mcp") is not None
    except (ImportError, ValueError):
        return False


def _load_sdk() -> tuple[Any, Any, Any]:
    """Return (stdio_client, StdioServerParameters, ClientSession); raises ImportError."""
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    return stdio_client, StdioServerParameters, ClientSession


def _resolve_command(command: str) -> str:
    """Resolve ``npx``/``uvx``/``python`` to a real executable (``npx.cmd`` on Windows)."""
    expanded = os.path.expandvars(os.path.expanduser(command))
    if os.path.sep in expanded or (os.path.altsep and os.path.altsep in expanded):
        return expanded
    if expanded.lower() in ("python", "python3", "py") and shutil.which(expanded) is None:
        return sys.executable
    found = shutil.which(expanded)
    if found is None and sys.platform == "win32":
        for ext in (".cmd", ".bat", ".exe", ".ps1"):
            found = shutil.which(expanded + ext)
            if found:
                break
    return found or expanded


def _short_error(exc: BaseException) -> str:
    """One-line description, unwrapping anyio/asyncio exception groups."""
    if isinstance(exc, BaseExceptionGroup):
        inner = [_short_error(e) for e in exc.exceptions]
        return "; ".join(dict.fromkeys(inner)) or exc.__class__.__name__
    msg = str(exc).strip().splitlines()
    text = msg[0] if msg else ""
    return f"{exc.__class__.__name__}: {text}" if text else exc.__class__.__name__


# ---------------------------------------------------------------------------
# Server connection (one owner task per server)
# ---------------------------------------------------------------------------


class _ServerConnection:
    """A live stdio session with one MCP server, owned by a background task."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self.session: Any = None
        self.tools: list[Any] = []
        self.error: str = ""
        self._task: asyncio.Task[None] | None = None
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._lock = asyncio.Lock()
        self.stopped = False

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def connected(self) -> bool:
        return self.session is not None and self._task is not None and not self._task.done()

    async def connect(self) -> bool:
        """Spawn the server and complete the MCP handshake within the configured timeout."""
        async with self._lock:
            if self.connected:
                return True
            await self._teardown()
            self.stopped = False
            self.error = ""
            self.session = None
            self.tools = []
            self._ready = asyncio.Event()
            self._stop = asyncio.Event()
            self._task = asyncio.create_task(self._run(), name=f"mcp:{self.name}")
            try:
                await asyncio.wait_for(self._ready.wait(), timeout=self.config.timeout_seconds)
            except TimeoutError:
                self.error = f"timed out after {self.config.timeout_seconds:g}s during startup"
                logger.warning("MCP server %r: %s", self.name, self.error)
                await self._teardown()
                return False
            if self.session is None:
                await self._teardown()
                return False
            return True

    async def _run(self) -> None:
        stdio_client, StdioServerParameters, ClientSession = _load_sdk()  # noqa: N806
        cfg = self.config
        params = StdioServerParameters(
            command=_resolve_command(cfg.command),
            args=[os.path.expandvars(os.path.expanduser(a)) for a in cfg.args],
            env={k: os.path.expandvars(v) for k, v in cfg.env.items()} or None,
            cwd=os.path.expandvars(os.path.expanduser(cfg.cwd)) if cfg.cwd else None,
        )
        errlog: Any = sys.stderr if sys.stderr is not None else subprocess.DEVNULL
        try:
            async with contextlib.AsyncExitStack() as stack:
                read_stream, write_stream = await stack.enter_async_context(
                    stdio_client(params, errlog=errlog)
                )
                session = await stack.enter_async_context(
                    ClientSession(
                        read_stream, write_stream, read_timeout_seconds=cfg.timeout_seconds
                    )
                )
                await session.initialize()
                listing = await session.list_tools()
                self.tools = list(getattr(listing, "tools", []) or [])
                self.session = session
                self._ready.set()
                await self._stop.wait()
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 — anyio raises exception groups
            self.error = _short_error(exc)
            if self._ready.is_set() and not self._stop.is_set():
                logger.warning("MCP server %r: connection lost (%s)", self.name, self.error)
            else:
                logger.warning("MCP server %r: failed to start (%s)", self.name, self.error)
        finally:
            self.session = None
            self._ready.set()

    async def _teardown(self) -> None:
        task = self._task
        self._task = None
        self.session = None
        if task is None or task.done():
            return
        self._stop.set()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=_SHUTDOWN_GRACE_SECONDS)
        except TimeoutError:
            logger.warning("MCP server %r: slow shutdown, cancelling", self.name)
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        except BaseException:  # noqa: BLE001
            pass

    async def close(self) -> None:
        async with self._lock:
            self.stopped = True
            await self._teardown()

    async def call(self, tool: str, arguments: dict[str, Any]) -> Any:
        """Call a tool, reconnecting once if the session is gone or the transport failed."""
        if self.stopped:
            raise ToolError(f"MCP server '{self.name}' is stopped")
        if not self.connected:
            logger.info("MCP server %r: not connected, reconnecting for %s", self.name, tool)
            if not await self.connect():
                raise ToolError(f"MCP server '{self.name}' is unavailable: {self.error}")
            return await self._call_once(tool, arguments)
        try:
            return await self._call_once(tool, arguments)
        except (TimeoutError, ToolError):
            raise
        except Exception as exc:  # transport/session error -> one reconnect + retry
            logger.warning(
                "MCP server %r: call %s failed (%s); reconnecting once",
                self.name,
                tool,
                _short_error(exc),
            )
            if not await self.connect():
                raise ToolError(f"MCP server '{self.name}' is unavailable: {self.error}") from exc
            return await self._call_once(tool, arguments)

    async def _call_once(self, tool: str, arguments: dict[str, Any]) -> Any:
        session = self.session
        if session is None:
            raise RuntimeError("session not connected")
        timeout = self.config.timeout_seconds
        try:
            return await asyncio.wait_for(
                session.call_tool(tool, arguments, read_timeout_seconds=timeout),
                timeout=timeout + 2.0,
            )
        except TimeoutError:
            raise ToolError(f"{self.name}.{tool} timed out after {timeout:g}s") from None


# ---------------------------------------------------------------------------
# Result conversion
# ---------------------------------------------------------------------------


def _content_to_text(item: Any) -> str:
    kind = getattr(item, "type", "")
    if kind == "text":
        return str(getattr(item, "text", "") or "")
    if kind == "image":
        mime = getattr(item, "mimeType", None) or getattr(item, "mime_type", None) or "image"
        return f"[image: {mime}]"
    if kind == "audio":
        mime = getattr(item, "mimeType", None) or getattr(item, "mime_type", None) or "audio"
        return f"[audio: {mime}]"
    if kind == "resource":
        res = getattr(item, "resource", None)
        text = getattr(res, "text", None)
        if text:
            return str(text)
        uri = getattr(res, "uri", None)
        return f"[resource: {uri}]" if uri else "[resource]"
    if kind == "resource_link":
        uri = getattr(item, "uri", None)
        return f"[resource: {uri}]" if uri else "[resource]"
    return f"[{kind or 'content'}]"


def convert_result(server: str, tool: str, arguments: dict[str, Any], result: Any) -> ToolResult:
    """Turn an SDK ``CallToolResult`` into a ToolResult; raise ToolError on ``isError``."""
    is_error = bool(getattr(result, "is_error", None) or getattr(result, "isError", False))
    content = getattr(result, "content", None) or []
    texts = [t for t in (_content_to_text(item) for item in content) if t]
    text = "\n".join(texts).strip()
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)
    if not text and structured is not None:
        try:
            text = json.dumps(structured, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(structured)
    if is_error:
        raise ToolError(text or f"{server}.{tool} reported an error")
    data: dict[str, Any] = {
        "server": server,
        "tool": tool,
        "arguments": arguments,
        "is_error": False,
    }
    if structured is not None:
        data["structured"] = structured
    return ToolResult(kind=ResultKind.TEXT, title=f"{server}.{tool}", text=text, data=data)


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


class MCPManager:
    """Connects configured MCP servers and registers their tools.

    Usage (kernel startup, in the background)::

        manager = MCPManager(registry)      # reads ~/.newgen/mcp.json
        await manager.start()               # never raises
        ...
        await manager.stop()                # at shutdown
    """

    TOOL_PREFIX = "mcp"

    def __init__(
        self,
        registry: ToolRegistry,
        configs: list[MCPServerConfig] | None = None,
        config_path: Path | None = None,
    ) -> None:
        self._registry = registry
        self._configs = list(configs) if configs is not None else None
        self._config_path = config_path
        self._connections: dict[str, _ServerConnection] = {}
        self._registered: dict[str, list[str]] = {}
        self._started = False

    # -- public API --------------------------------------------------------

    @classmethod
    def is_available(cls) -> bool:
        """True when the optional ``mcp`` SDK is importable."""
        return _sdk_available()

    @property
    def started(self) -> bool:
        return self._started

    @property
    def tool_names(self) -> list[str]:
        return [name for names in self._registered.values() for name in names]

    def tool_name(self, server: str, tool: str) -> str:
        return f"{self.TOOL_PREFIX}.{server}.{tool}"

    async def start(self) -> None:
        """Connect every enabled server and register its tools. Never raises."""
        try:
            configs = self._configs
            if configs is None:
                configs = load_mcp_config(self._config_path)
            enabled = [c for c in configs if c.enabled]
            for cfg in configs:
                self._connections.setdefault(cfg.name, _ServerConnection(cfg))
                if not cfg.enabled:
                    self._connections[cfg.name].error = "disabled"
            self._started = True
            if not enabled:
                logger.info("MCP: no servers configured")
                return
            if not self.is_available():
                msg = "mcp package not installed (pip install 'newgen[mcp]')"
                logger.warning("MCP: %d server(s) configured but %s", len(enabled), msg)
                for cfg in enabled:
                    self._connections[cfg.name].error = msg
                return

            results = await asyncio.gather(
                *(self._connections[cfg.name].connect() for cfg in enabled),
                return_exceptions=True,
            )
            for cfg, ok in zip(enabled, results, strict=True):
                conn = self._connections[cfg.name]
                if isinstance(ok, BaseException):
                    conn.error = _short_error(ok)
                    logger.warning("MCP server %r: failed to start (%s)", cfg.name, conn.error)
                    continue
                if ok:
                    self._register_tools(conn)
                    logger.info(
                        "MCP server %r: connected, %d tool(s): %s",
                        cfg.name,
                        len(conn.tools),
                        ", ".join(getattr(t, "name", "?") for t in conn.tools),
                    )
        except Exception as exc:  # noqa: BLE001 — startup must never take the app down
            logger.exception("MCP: start failed: %s", exc)

    async def stop(self) -> None:
        """Close every session and its server process."""
        conns = list(self._connections.values())
        if conns:
            await asyncio.gather(*(c.close() for c in conns), return_exceptions=True)
        self._started = False

    def status(self) -> list[dict[str, Any]]:
        """Per-server status for the settings UI / diagnostics."""
        out = []
        for name, conn in self._connections.items():
            out.append(
                {
                    "server": name,
                    "enabled": conn.config.enabled,
                    "connected": conn.connected,
                    "tools": [getattr(t, "name", "") for t in conn.tools] if conn.connected else [],
                    "error": conn.error if not conn.connected else "",
                }
            )
        return out

    # -- internals ---------------------------------------------------------

    def _register_tools(self, conn: _ServerConnection) -> None:
        names: list[str] = []
        for tool in conn.tools:
            tool_name = str(getattr(tool, "name", "") or "").strip()
            if not tool_name:
                continue
            schema = getattr(tool, "input_schema", None)
            if schema is None:
                schema = getattr(tool, "inputSchema", None)
            schema = schema if isinstance(schema, dict) else {}
            tier = conn.config.tier_for(tool_name)
            if tier is RiskTier.CRITICAL:
                logger.info(
                    "MCP server %r: tool %s is CRITICAL — registered but blocked",
                    conn.name,
                    tool_name,
                )
            full_name = self.tool_name(conn.name, tool_name)
            desc_text = str(getattr(tool, "description", "") or "").strip()
            desc_text = desc_text or f"MCP tool {tool_name}"
            descriptor = ToolDescriptor(
                name=full_name,
                description=f"{desc_text} {describe_schema(schema)}",
                risk_tier=tier,
                requires_confirmation=tier is RiskTier.HIGH,
                inputs=["target", "value"],
                parameters=schema or {"type": "object", "properties": {}},
            )
            self._registry.register(descriptor, self._make_handler(conn, tool_name, schema))
            names.append(full_name)
        self._registered[conn.name] = names

    def _make_handler(self, conn: _ServerConnection, tool_name: str, schema: dict[str, Any]) -> Any:
        async def _handler(target: str = "", value: str = "") -> ToolResult:
            arguments = map_arguments(target or "", value or "", schema)
            result = await conn.call(tool_name, arguments)
            return convert_result(conn.name, tool_name, arguments, result)

        _handler.__name__ = f"mcp_{conn.name}_{tool_name}"
        _handler.__doc__ = f"MCP tool {tool_name} on server {conn.name}"
        return _handler


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "MCPManager",
    "MCPServerConfig",
    "convert_result",
    "describe_schema",
    "load_mcp_config",
    "map_arguments",
    "parse_risk_tier",
]
