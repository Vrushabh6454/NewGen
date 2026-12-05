"""Claude as a ChatModel, through the official Anthropic SDK.

The agent loop speaks the OpenAI message format; this module converts it to the Messages API:
- system messages become the top-level `system`; tool calls become `tool_use` blocks and tool
  results `tool_result` blocks (consecutive results share one user turn).
- Claude's own assistant turns are replayed verbatim (thinking blocks included, as the API
  requires); they travel in the message's `_provider` field like Gemini's thought signatures.
- Current models always think; `effort` (default "low", for a responsive desktop assistant)
  controls how much. Sampling parameters (temperature) are not sent: the API rejects them.
- The agent loop sometimes trims old turns to fit the context. That edits history, which the
  API treats as invalidating later thinking blocks, so requests ask it to drop such blocks
  (`prefix_mismatch_behavior: "drop_block"`) instead of rejecting the request.
- Server-side refusal fallback (`fallbacks: "default"`) is on for the models that support it,
  so a safety-classifier false positive is retried on another Claude model, not failed.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncGenerator
from typing import Any

from newgen.providers.chat import ChatEvent, ChatModelError, ToolCall

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
COOL_DOWN_SECONDS = 60.0
MIN_MAX_TOKENS = 16000  # thinking counts toward max_tokens

# Models with adaptive thinking + effort (and the thinking-binding controls)
_ADAPTIVE = re.compile(r"^claude-(fable|mythos|opus-5|opus-4-[6-9]|sonnet-5|sonnet-4-6|haiku-5)")
# Models that accept server-side refusal fallback ("default" mode)
_FALLBACK_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}

BETA_THINKING_BINDING = "thinking-binding-controls-2026-08-01"
BETA_FALLBACK = "server-side-fallback-2026-07-01"


class ClaudeChat:
    """ChatModel over `client.beta.messages.stream`."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        *,
        effort: str = "low",
        cost_governor: Any = None,
        client: Any = None,
        request_timeout: float = 90.0,
        clock: Any = time.monotonic,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        self._effort = effort or "low"
        self._governor = cost_governor
        self._clock = clock
        self._cool_until = 0.0
        self._client = client
        if self._client is None and api_key:
            import anthropic

            self._client = anthropic.AsyncAnthropic(api_key=api_key, timeout=request_timeout, max_retries=1)
        self.last_model = self.model

    @property
    def name(self) -> str:
        return "cloud:anthropic"

    @property
    def is_local(self) -> bool:
        return False

    def is_available(self) -> bool:
        if self._client is None:
            return False
        if self._governor is not None and not self._governor.can_make_call("text"):
            return False
        return self._clock() >= self._cool_until

    def request_options(self) -> dict[str, Any]:
        """Model-dependent request fields (thinking, effort, fallback, betas)."""
        options: dict[str, Any] = {"cache_control": {"type": "ephemeral"}}
        betas: list[str] = []
        if _ADAPTIVE.match(self.model):
            options["thinking"] = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
            options["output_config"] = {"effort": self._effort}
            betas.append(BETA_THINKING_BINDING)
        if self.model in _FALLBACK_MODELS:
            options["fallbacks"] = "default"
            betas.append(BETA_FALLBACK)
        if betas:
            options["betas"] = betas
        return options

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.3,  # not sent: current Claude models reject sampling parameters
    ) -> AsyncGenerator[ChatEvent, None]:
        if self._client is None:
            raise ChatModelError("Claude is not configured (no API key)", transient=False)
        if self._governor is not None and not self._governor.can_make_call("text"):
            raise ChatModelError("Cloud budget reached", transient=True)
        import anthropic

        system, converted = to_anthropic_messages(messages, self.name)
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max(max_tokens, MIN_MAX_TOKENS),
            "messages": converted,
            **self.request_options(),
        }
        if system:
            params["system"] = system
        if tools:
            params["tools"] = to_anthropic_tools(tools)

        started = False
        try:
            async with self._client.beta.messages.stream(**params) as stream:
                async for event in stream:
                    if event.type == "text" and event.text:
                        started = True
                        yield ChatEvent("text", text=event.text)
                final = await stream.get_final_message()
        except ValueError as e:
            # Tool input JSON the SDK couldn't parse at all; the agent loop can re-ask.
            raise ChatModelError(f"Claude returned unreadable tool input: {e}", transient=False) from e
        except anthropic.APIConnectionError as e:  # includes timeouts
            self._cool(str(e), started)
            raise ChatModelError(f"Claude request failed: {e}", transient=True) from e
        except anthropic.RateLimitError as e:
            self._cool(str(e), started)
            raise ChatModelError(f"Claude HTTP 429: {e}", transient=True) from e
        except anthropic.APIStatusError as e:
            transient = e.status_code >= 500
            if transient:
                self._cool(str(e), started)
            raise ChatModelError(f"Claude HTTP {e.status_code}: {e.message}", transient=transient) from e

        self.last_model = str(getattr(final, "model", "") or self.model)
        usage = _usage(getattr(final, "usage", None))
        self._record_cost(usage)
        stop = getattr(final, "stop_reason", "")
        blocks = [_block_dict(b) for b in final.content]

        if stop == "refusal" and not started:
            raise ChatModelError("Claude declined this request", transient=False)
        calls = [] if stop == "refusal" else tool_calls_from(blocks, tools, truncated=stop == "max_tokens")
        if calls:
            yield ChatEvent("tool_calls", tool_calls=calls, provider_data=blocks)
        yield ChatEvent("done", usage={**usage, "model": self.last_model, "stop_reason": stop}, provider_data=blocks)

    def _cool(self, error: str, started: bool) -> None:
        if not started:
            self._cool_until = self._clock() + COOL_DOWN_SECONDS
            logger.info("Claude cooling down for %.0fs: %s", COOL_DOWN_SECONDS, error[:160])

    def _record_cost(self, usage: dict[str, Any]) -> None:
        if self._governor is None:
            return
        try:
            from newgen.governance.cost_budget import estimate_cost

            tokens_in, tokens_out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            self._governor.record_usage(tokens=tokens_in + tokens_out,
                                        cost_usd=estimate_cost(self.model, tokens_in, tokens_out), call_type="text")
        except Exception as e:
            logger.debug("Could not record Claude usage: %s", e)


# ------------------------------------------------------------------ conversion


def _block_dict(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        return block
    return block.model_dump(exclude_none=True, mode="json")


def _usage(usage: Any) -> dict[str, int]:
    def n(name: str) -> int:
        v = getattr(usage, name, None)
        return v if isinstance(v, int) else 0

    cached = n("cache_read_input_tokens") + n("cache_creation_input_tokens")
    return {"prompt_tokens": n("input_tokens") + cached, "completion_tokens": n("output_tokens"),
            "cached_tokens": n("cache_read_input_tokens")}


def to_anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI-style function tools -> Messages API tools (inputs stream as they're generated)."""
    out = []
    for t in tools:
        fn = t.get("function", t)
        out.append({
            "name": fn["name"],
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            "eager_input_streaming": True,
        })
    return out


def to_anthropic_messages(messages: list[dict[str, Any]], provider_name: str) -> tuple[str, list[dict[str, Any]]]:
    """Convert OpenAI-style messages to (system, messages)."""
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []

    def add(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)  # tool results and the next user text share a turn
        else:
            out.append({"role": role, "content": list(blocks)})

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content") or ""
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        if role == "system":
            if out:  # a later system note: keep it in order, as user-side text
                add("user", [{"type": "text", "text": f"[Note from NewGen] {text}"}] if text.strip() else [])
            elif text.strip():
                system_parts.append(text)
        elif role == "user":
            add("user", [{"type": "text", "text": text}] if text.strip() else [])
        elif role == "assistant":
            provider = msg.get("_provider") or {}
            if provider.get("name") == provider_name and provider.get("data"):
                add("assistant", [dict(b) for b in provider["data"]])  # verbatim, thinking blocks included
                continue
            blocks: list[dict[str, Any]] = [{"type": "text", "text": text}] if text.strip() else []
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                args = fn.get("arguments")
                try:
                    parsed = json.loads(args) if isinstance(args, str) and args.strip() else (args or {})
                except json.JSONDecodeError:
                    parsed = {"raw": args}
                blocks.append({"type": "tool_use", "id": call.get("id") or "call", "name": fn.get("name", "tool"),
                               "input": parsed if isinstance(parsed, dict) else {"value": parsed}})
            add("assistant", blocks)
        elif role == "tool":
            add("user", [{"type": "tool_result", "tool_use_id": msg.get("tool_call_id", ""),
                          "content": text or "(no output)"}])

    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "(continuing)"}]})
    if not out:
        out = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
    return "\n\n".join(system_parts), out


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,),
    "array": (list,), "object": (dict,),
}


def _schema_error(args: Any, schema: dict[str, Any] | None) -> str:
    """A short reason the arguments don't match the tool's schema, or ''."""
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    if not schema:
        return ""
    missing = [k for k in schema.get("required") or [] if k not in args]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    for key, spec in (schema.get("properties") or {}).items():
        if key not in args or not isinstance(spec, dict):
            continue
        kinds = spec.get("type")
        kinds = [kinds] if isinstance(kinds, str) else list(kinds or [])
        if not kinds or "null" in kinds and args[key] is None:
            continue
        allowed = tuple(t for k in kinds for t in _JSON_TYPES.get(k, ()))
        if allowed and (not isinstance(args[key], allowed) or (isinstance(args[key], bool) and bool not in allowed)):
            return f"argument {key!r} should be {'/'.join(kinds)}"
    return ""


def tool_calls_from(blocks: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                    truncated: bool = False) -> list[ToolCall]:
    """ToolCalls from the final message's tool_use blocks, checked against the tool schemas.

    With eager input streaming the API doesn't validate inputs, and a reply cut off at
    max_tokens can leave a partial input that still parses: those calls carry a
    parse_error so the agent loop reports it instead of running the tool.
    """
    schemas = {}
    for t in tools or []:
        fn = t.get("function", t)
        schemas[fn.get("name")] = fn.get("parameters")
    calls = []
    for b in blocks:
        if b.get("type") != "tool_use":
            continue
        args = b.get("input")
        error = "the reply was cut off before the arguments were complete" if truncated else \
            _schema_error(args, schemas.get(b.get("name")))
        call = ToolCall(name=str(b.get("name", "")), arguments=args if isinstance(args, dict) else {},
                        parse_error=error)
        if b.get("id"):
            call.id = str(b["id"])
        calls.append(call)
    return calls


async def list_claude_models(api_key: str) -> list[str]:
    """Model ids this key can use. Raises ChatModelError on a bad key or no connection."""
    import anthropic

    client = anthropic.AsyncAnthropic(api_key=api_key.strip(), timeout=20.0, max_retries=1)
    try:
        return [m.id async for m in client.models.list(limit=100)]
    except anthropic.AuthenticationError as e:
        raise ChatModelError("The API key was rejected", transient=False) from e
    except anthropic.PermissionDeniedError as e:
        raise ChatModelError("The API key was rejected", transient=False) from e
    except anthropic.APIConnectionError as e:
        raise ChatModelError(f"Could not reach Anthropic: {e}", transient=True) from e
    except anthropic.APIStatusError as e:
        raise ChatModelError(f"HTTP {e.status_code}: {e.message}", transient=e.status_code >= 500) from e
