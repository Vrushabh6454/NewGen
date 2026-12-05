"""Keep each request inside the local model's context window.

The local model has a fixed context (llama-server `-c`, 8192 by default), and the system prompt
plus tool definitions already take ~4,700 tokens of it. Browser page lists and long histories
then push requests over, and the server rejects them. Before each request, `fit_messages`
estimates the size and, only when needed, makes room:

1. older tool results in the current task are cut short (a page list that a later one
   replaced is no longer needed in full);
2. the oldest turns of the conversation history are dropped (they go to the digest);
3. the newest tool result is cut to what still fits.

Estimates use characters per token measured on Qwen3.5 (3.3 for HTML/JSON, ~3.8 for prose);
when the server still reports an overflow, the loop lowers the ratio and fits again.
"""

from __future__ import annotations

import json
import re
from typing import Any

CHARS_PER_TOKEN = 3.3
TEMPLATE_OVERHEAD = 1.06       # chat-template wrapping around messages and tool definitions
PER_MESSAGE_TOKENS = 6
TRIMMED_RESULT_CHARS = 300
MIN_LAST_RESULT_CHARS = 600
_OVERFLOW = re.compile(r"exceed_context_size|exceeds the available context", re.I)
_PROMPT_TOKENS = re.compile(r'"n_prompt_tokens"\s*:\s*(\d+)')


def estimate_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                    chars_per_token: float = CHARS_PER_TOKEN) -> int:
    chars = len(json.dumps(tools or [], ensure_ascii=False))
    for m in messages:
        chars += len(str(m.get("content") or ""))
        if m.get("tool_calls"):
            chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return int(chars / chars_per_token * TEMPLATE_OVERHEAD) + PER_MESSAGE_TOKENS * len(messages)


def is_overflow(error: Exception) -> bool:
    return bool(_OVERFLOW.search(str(error)))


def reported_prompt_tokens(error: Exception) -> int | None:
    m = _PROMPT_TOKENS.search(str(error))
    return int(m.group(1)) if m else None


def _trim(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n…(trimmed to save space; {len(text) - limit} more characters)"


def fit_messages(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, budget: int,
                 history_len: int, chars_per_token: float = CHARS_PER_TOKEN) -> list[list[dict[str, Any]]]:
    """Shrink `messages` in place until the estimate fits `budget` tokens.

    `messages[0]` is the system prompt, `messages[1:1 + history_len]` earlier turns, the rest is
    the current task. Returns the history turns that were dropped (oldest first)."""
    def size() -> int:
        return estimate_tokens(messages, tools, chars_per_token)

    if size() <= budget:
        return []
    start = 1 + history_len
    tool_idx = [i for i in range(start, len(messages)) if messages[i].get("role") == "tool"]
    # 1. older results of this task
    for i in tool_idx[:-1]:
        content = str(messages[i].get("content") or "")
        if len(content) > TRIMMED_RESULT_CHARS + 80:
            messages[i] = {**messages[i], "content": _trim(content, TRIMMED_RESULT_CHARS)}
            if size() <= budget:
                return []
    # 2. the oldest history turns (a turn starts at a user message)
    dropped: list[list[dict[str, Any]]] = []
    while history_len > 0 and size() > budget:
        end = 2
        while end < 1 + history_len and messages[end].get("role") != "user":
            end += 1
        dropped.append(messages[1:end])
        del messages[1:end]
        history_len -= end - 1
    # 3. the newest result
    tool_idx = [i for i in range(1 + history_len, len(messages)) if messages[i].get("role") == "tool"]
    if tool_idx and size() > budget:
        i = tool_idx[-1]
        content = str(messages[i].get("content") or "")
        over_chars = int((size() - budget) * chars_per_token) + 200
        messages[i] = {**messages[i], "content": _trim(content, max(MIN_LAST_RESULT_CHARS, len(content) - over_chars))}
    return dropped
