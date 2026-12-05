"""Chat models with native tool calling — the interface the agent loop talks to.

Messages and tools use the OpenAI chat format, which llama-server speaks natively
and which the Gemini adapter converts:

    messages: [{"role": "system"|"user"|"assistant"|"tool", "content": str,
                "tool_calls": [{"id", "type": "function", "function": {"name", "arguments"}}],
                "tool_call_id": str}]
    tools:    [{"type": "function", "function": {"name", "description", "parameters"}}]

`ChatModel.stream()` yields `ChatEvent`s: text deltas as they arrive, then one
`tool_calls` event if the model wants to use tools, then `done` with usage.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from contextlib import aclosing
from typing import Any, AsyncGenerator, Protocol, runtime_checkable

_TRANSIENT = re.compile(
    r"\b(429|500|502|503|504)\b|UNAVAILABLE|RESOURCE_EXHAUSTED|DEADLINE|overload|timed? ?out|timeout|"
    r"connect|temporar|high demand",
    re.I,
)


class ChatModelError(Exception):
    """A model call failed. `transient` errors (overload, quota, network) may succeed later or elsewhere."""

    def __init__(self, message: str, transient: bool | None = None) -> None:
        super().__init__(message)
        self.transient = bool(_TRANSIENT.search(message)) if transient is None else transient


@dataclass
class ToolCall:
    """One function call requested by the model."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:12])
    # Set when the model produced arguments that weren't a JSON object.
    parse_error: str = ""

    def to_message(self) -> dict[str, Any]:
        return {"id": self.id, "type": "function",
                "function": {"name": self.name, "arguments": json.dumps(self.arguments, ensure_ascii=False)}}


@dataclass
class ChatEvent:
    """`text` (a delta), `tool_calls` (complete calls) or `done` (usage/timings)."""

    type: str
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    # Provider-specific data the provider needs back in the next request (e.g. Gemini thought signatures).
    provider_data: Any = None


@runtime_checkable
class ChatModel(Protocol):
    """A model the agent loop can drive."""

    @property
    def name(self) -> str: ...

    @property
    def is_local(self) -> bool: ...

    def is_available(self) -> bool: ...

    def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> AsyncGenerator[ChatEvent, None]: ...


def parse_arguments(raw: Any) -> tuple[dict[str, Any], str]:
    """Turn a model's tool-call arguments into a dict. Returns (args, error)."""
    if isinstance(raw, dict):
        return raw, ""
    text = str(raw or "").strip()
    if not text:
        return {}, ""
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        # Small models sometimes wrap JSON in a code fence or add trailing text.
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                value = json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}, f"arguments were not valid JSON ({e.msg})"
        else:
            return {}, f"arguments were not valid JSON ({e.msg})"
    if not isinstance(value, dict):
        return {}, "arguments must be a JSON object"
    return value, ""


async def complete_text(model: ChatModel, messages: list[dict[str, Any]], **kwargs: Any) -> str:
    """Run a model without tools and return its full text reply."""
    parts: list[str] = []
    async with aclosing(model.stream(messages, None, **kwargs)) as events:
        async for event in events:
            if event.type == "text":
                parts.append(event.text)
    return "".join(parts).strip()
