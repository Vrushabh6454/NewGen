"""Streaming `/chat/completions` in the OpenAI format: one parser for every server that speaks it.

Used by the local llama-server and by OpenAI-compatible cloud providers (OpenAI, Grok,
OpenRouter, custom endpoints). Yields ChatEvents: text deltas, then `tool_calls`, then `done`.
"""

from __future__ import annotations

import json
from typing import Any, AsyncGenerator

import httpx

from newgen.providers.chat import ChatEvent, ChatModelError, ToolCall, parse_arguments


async def stream_chat_completions(
    url: str,
    body: dict[str, Any],
    *,
    label: str,
    headers: dict[str, str] | None = None,
    timeout: float = 180.0,
    transport: httpx.AsyncBaseTransport | None = None,
    timings: dict[str, Any] | None = None,
) -> AsyncGenerator[ChatEvent, None]:
    """POST a streaming chat request and turn the server-sent events into ChatEvents.

    `label` names the server in error messages ("llama-server", "OpenAI", ...).
    `timings`, if given, is filled with llama-server's per-request timings.
    """
    calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    client_timeout = httpx.Timeout(timeout, connect=10.0)
    try:
        async with httpx.AsyncClient(timeout=client_timeout, transport=transport) as client:
            async with client.stream("POST", url, json=body, headers=headers) as resp:
                if resp.status_code != 200:
                    detail = (await resp.aread()).decode("utf-8", "ignore")[:500]
                    raise ChatModelError(f"{label} HTTP {resp.status_code}: {detail}",
                                         transient=resp.status_code == 429 or resp.status_code >= 500)
                # Read to the end and always close the line reader here. Leaving it half-read
                # (e.g. breaking at [DONE]) lets the garbage collector finalize httpcore's stream
                # later, which under the Qt event loop logs "async generator ignored GeneratorExit".
                lines = resp.aiter_lines()
                try:
                    async for line in lines:
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            continue  # the server closes the stream right after this
                        try:
                            chunk = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("error"):
                            raise ChatModelError(f"{label}: {chunk['error']}", transient=None)
                        if chunk.get("usage"):
                            usage.update(chunk["usage"])
                        if chunk.get("timings"):
                            if timings is not None:
                                timings.clear()
                                timings.update(chunk["timings"])
                            usage["timings"] = chunk["timings"]
                        if chunk.get("model") and "model" not in usage:
                            usage["model"] = chunk["model"]
                        for choice in chunk.get("choices") or []:
                            delta = choice.get("delta") or {}
                            if delta.get("content"):
                                yield ChatEvent("text", text=delta["content"])
                            for tc in delta.get("tool_calls") or []:
                                slot = calls.setdefault(int(tc.get("index", len(calls))),
                                                        {"id": "", "name": "", "arguments": ""})
                                if tc.get("id"):
                                    slot["id"] = tc["id"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    slot["name"] += fn["name"]
                                if fn.get("arguments"):
                                    slot["arguments"] += fn["arguments"]
                finally:
                    close = getattr(lines, "aclose", None)
                    if close is not None:
                        await close()
    except httpx.HTTPError as e:
        raise ChatModelError(f"{label} request failed: {e}", transient=True) from e

    if calls:
        parsed = []
        for _, slot in sorted(calls.items()):
            args, error = parse_arguments(slot["arguments"])
            call = ToolCall(name=slot["name"], arguments=args, parse_error=error)
            if slot["id"]:
                call.id = slot["id"]
            parsed.append(call)
        yield ChatEvent("tool_calls", tool_calls=parsed)
    yield ChatEvent("done", usage=usage)


def clean_message(message: dict[str, Any]) -> dict[str, Any]:
    """Drop provider-private keys (leading underscore) before sending."""
    return {k: v for k, v in message.items() if not k.startswith("_")}
