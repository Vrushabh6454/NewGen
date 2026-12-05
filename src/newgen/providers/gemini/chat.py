"""Gemini as a ChatModel: native function calling, low thinking, model fallback, request budget.

- Tools are passed as function declarations; tool calls come back as ToolCalls.
- `thinking_level` defaults to "low": classifying "hello" with default thinking
  cost ~480 thought tokens.
- A fallback chain (e.g. 3.8-flash → 3.6-flash → 3.5-flash) survives 503 "high demand".
- `RequestBudget` keeps calls under the free tier (5/minute and 20/day per model),
  persisted so restarts don't reset the daily count. Models that return 429/503
  cool down instead of being retried on every request.
- Gemini 3 returns "thought signatures" with function calls that must be sent back
  verbatim; the raw parts travel in the assistant message's `_provider` field.
  Tool calls made by another model (e.g. before escalation) are sent as plain text.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator

from newgen.providers.chat import ChatEvent, ChatModelError, ToolCall

logger = logging.getLogger(__name__)

DEFAULT_MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-flash-lite-latest"]
USAGE_PATH = Path.home() / ".newgen" / "gemini_requests.json"


class RequestBudget:
    """Per-model request limits: `rpm` per rolling minute and `rpd` per UTC day (0 = unlimited)."""

    def __init__(self, rpm: int = 5, rpd: int = 20, path: Path | None = None, clock: Any = time.time) -> None:
        self.rpm = rpm
        self.rpd = rpd
        self._path = path
        self._clock = clock
        self._minute: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._day, self._daily = self._load()

    def _today(self) -> str:
        return datetime.fromtimestamp(self._clock(), timezone.utc).strftime("%Y-%m-%d")

    def _load(self) -> tuple[str, dict[str, int]]:
        if self._path and self._path.exists():
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
                if data.get("day") == self._today():
                    return data["day"], {k: int(v) for k, v in data.get("counts", {}).items()}
            except Exception as e:
                logger.debug("Could not read Gemini request counts: %s", e)
        return self._today(), {}

    def _save(self) -> None:
        if not self._path:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"day": self._day, "counts": self._daily}), encoding="utf-8")
            tmp.replace(self._path)
        except OSError as e:
            logger.debug("Could not save Gemini request counts: %s", e)

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self._daily = today, {}

    def allows(self, model: str) -> bool:
        with self._lock:
            self._roll()
            now = self._clock()
            window = self._minute.setdefault(model, deque())
            while window and now - window[0] >= 60:
                window.popleft()
            if self.rpm and len(window) >= self.rpm:
                return False
            return not (self.rpd and self._daily.get(model, 0) >= self.rpd)

    def record(self, model: str) -> None:
        with self._lock:
            self._roll()
            self._minute.setdefault(model, deque()).append(self._clock())
            self._daily[model] = self._daily.get(model, 0) + 1
            self._save()

    def exhaust_day(self, model: str) -> None:
        """The server said the daily quota is gone: stop trying this model today."""
        with self._lock:
            self._roll()
            self._daily[model] = max(self._daily.get(model, 0), self.rpd or 10**9)
            self._save()

    def used_today(self, model: str) -> int:
        with self._lock:
            self._roll()
            return self._daily.get(model, 0)


class GeminiChat:
    """ChatModel over the google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        models: list[str] | None = None,
        *,
        thinking_level: str = "low",
        budget: RequestBudget | None = None,
        cost_governor: Any = None,
        client: Any = None,
        clock: Any = time.time,
        request_timeout: float = 40.0,
    ) -> None:
        self._models = [m for m in (models or DEFAULT_MODELS) if m]
        self._thinking_level = thinking_level
        # An overloaded model can take 60-90 s; past this it counts as a failure (cool down,
        # try the next model, or let the agent loop fall back to the local model).
        self._timeout = request_timeout
        self._budget = budget or RequestBudget(path=USAGE_PATH)
        self._governor = cost_governor
        self._clock = clock
        self._cooling: dict[str, float] = {}
        self._client = client
        if self._client is None and api_key:
            from google import genai  # type: ignore[import-untyped]

            self._client = genai.Client(api_key=api_key)
        self.last_model = ""

    @property
    def name(self) -> str:
        return "cloud:gemini"

    @property
    def is_local(self) -> bool:
        return False

    @property
    def models(self) -> list[str]:
        return list(self._models)

    def _usable(self, model: str) -> bool:
        return self._cooling.get(model, 0) <= self._clock() and self._budget.allows(model)

    def is_available(self) -> bool:
        """True if some model in the chain is neither cooling down nor over budget."""
        if self._client is None:
            return False
        if self._governor is not None and not self._governor.can_make_call("text"):
            return False
        return any(self._usable(m) for m in self._models)

    def _cool(self, model: str, error: str) -> None:
        if "PerDay" in error or "per day" in error.lower():
            self._budget.exhaust_day(model)
            logger.warning("Gemini %s: daily quota used up", model)
        elif "404" in error or "NOT_FOUND" in error or "no longer available" in error:
            self._cooling[model] = self._clock() + 24 * 3600
            logger.warning("Gemini %s is not available for this key; skipping it", model)
        else:
            self._cooling[model] = self._clock() + 60
            logger.info("Gemini %s cooling down for 60s: %s", model, error[:120])

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.3,
    ) -> AsyncGenerator[ChatEvent, None]:
        if self._client is None:
            raise ChatModelError("Gemini is not configured (no API key)", transient=False)
        if self._governor is not None and not self._governor.can_make_call("text"):
            raise ChatModelError("Cloud budget reached", transient=True)
        from google.genai import types  # type: ignore[import-untyped]

        system, contents = to_gemini_contents(messages, self.name)
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=temperature,
            max_output_tokens=max_tokens,
            thinking_config=types.ThinkingConfig(thinking_level=self._thinking_level) if self._thinking_level else None,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["function"]["name"], description=t["function"].get("description", ""),
                                          parameters_json_schema=t["function"].get("parameters") or {"type": "object"})
                for t in tools])] if tools else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            http_options=types.HttpOptions(timeout=int(self._timeout * 1000)) if self._timeout else None,
        )

        errors: list[str] = []
        for model in self._models:
            if not self._usable(model):
                continue
            self._budget.record(model)
            started = False
            try:
                response = await self._client.aio.models.generate_content_stream(
                    model=model, contents=contents, config=config)
                parts: list[Any] = []
                calls: list[ToolCall] = []
                usage: dict[str, Any] = {}
                async for chunk in response:
                    if getattr(chunk, "usage_metadata", None) is not None:
                        usage = _usage(chunk.usage_metadata)
                    for cand in getattr(chunk, "candidates", None) or []:
                        for part in (getattr(cand.content, "parts", None) or []) if cand.content else []:
                            parts.append(part)
                            if getattr(part, "thought", False):
                                continue
                            if part.function_call is not None:
                                calls.append(ToolCall(name=part.function_call.name or "",
                                                      arguments=dict(part.function_call.args or {})))
                            elif part.text:
                                started = True
                                yield ChatEvent("text", text=part.text)
                self.last_model = model
                self._record_cost(model, usage)
                if calls:
                    yield ChatEvent("tool_calls", tool_calls=calls, provider_data=parts)
                yield ChatEvent("done", usage={**usage, "model": model}, provider_data=parts)
                return
            except ChatModelError:
                raise
            except Exception as e:
                message = str(e)
                errors.append(f"{model}: {message[:160]}")
                if started:  # text already reached the user: don't restart elsewhere
                    raise ChatModelError(message) from e
                self._cool(model, message)
        raise ChatModelError("All Gemini models unavailable: " + ("; ".join(errors) or "over request budget"),
                             transient=True)

    def _record_cost(self, model: str, usage: dict[str, Any]) -> None:
        if self._governor is None:
            return
        try:
            from newgen.governance.cost_budget import estimate_cost

            tokens_in, tokens_out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            self._governor.record_usage(tokens=tokens_in + tokens_out,
                                        cost_usd=estimate_cost(model, tokens_in, tokens_out), call_type="text")
        except Exception as e:
            logger.debug("Could not record Gemini usage: %s", e)


def _usage(meta: Any) -> dict[str, Any]:
    def n(name: str) -> int:
        v = getattr(meta, name, None)
        return v if isinstance(v, int) else 0

    return {"prompt_tokens": n("prompt_token_count"),
            "completion_tokens": n("candidates_token_count") + n("thoughts_token_count"),
            "thought_tokens": n("thoughts_token_count")}


def to_gemini_contents(messages: list[dict[str, Any]], provider_name: str) -> tuple[str, list[Any]]:
    """Convert OpenAI-style messages to (system_instruction, contents)."""
    from google.genai import types  # type: ignore[import-untyped]

    system_parts: list[str] = []
    contents: list[Any] = []
    names_by_id: dict[str, str] = {}
    native_ids: set[str] = set()  # tool calls whose raw Gemini parts we replay
    foreign_args: dict[str, str] = {}  # another model's tool calls: id -> arguments

    def add(role: str, parts: list[Any]) -> None:
        if contents and contents[-1].role == role:
            contents[-1].parts.extend(parts)  # Gemini wants alternating roles
        else:
            contents.append(types.Content(role=role, parts=parts))

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content") or ""
        if role == "system":
            system_parts.append(content)
        elif role == "user":
            add("user", [types.Part(text=content)])
        elif role == "assistant":
            provider = msg.get("_provider") or {}
            calls = msg.get("tool_calls") or []
            for c in calls:
                names_by_id[c["id"]] = c["function"]["name"]
            if provider.get("name") == provider_name and provider.get("data"):
                add("model", list(provider["data"]))  # verbatim, with thought signatures
                native_ids.update(c["id"] for c in calls)
            else:
                # Another model's turn. Its tool calls are described with their results (below, on
                # the user side) as steps already done: written as model text, Gemini copied the
                # "[called ...]" pattern into its answers instead of calling tools.
                for c in calls:
                    foreign_args[c["id"]] = str(c["function"].get("arguments") or "")
                if content.strip():
                    add("model", [types.Part(text=content.strip())])
        elif role == "tool":
            call_id = msg.get("tool_call_id", "")
            name = names_by_id.get(call_id, "tool")
            if call_id in native_ids:
                add("user", [types.Part.from_function_response(name=name, response={"result": content})])
            else:
                args = foreign_args.get(call_id, "")
                add("user", [types.Part(text=f"(Step already done: tool {name} with {args or 'no arguments'}. "
                                             f"Its result:)\n{content}")])
    return "\n\n".join(system_parts), contents
