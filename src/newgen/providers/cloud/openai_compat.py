"""Any OpenAI-compatible cloud API as a ChatModel: OpenAI, xAI Grok, OpenRouter, custom URLs.

Servers differ in small ways. Newer OpenAI models reject `max_tokens` (they want
`max_completion_tokens`) and any non-default `temperature`; when a request is refused for
one of those, the call is repeated once without it and the model remembers the difference.
A model that fails with a quota/overload/network error cools down for a minute, so the
agent loop falls back to the local model meanwhile.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from newgen.providers.chat import ChatEvent, ChatModelError
from newgen.providers.openai_stream import clean_message, stream_chat_completions

logger = logging.getLogger(__name__)

COOL_DOWN_SECONDS = 60.0


class OpenAICompatChat:
    """ChatModel over a `/chat/completions` endpoint with bearer-token auth."""

    def __init__(
        self,
        provider_id: str,
        label: str,
        base_url: str,
        api_key: str,
        model: str,
        *,
        cost_governor: Any = None,
        request_timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Any = time.monotonic,
    ) -> None:
        self.provider_id = provider_id
        self.label = label
        self._base_url = base_url.rstrip("/")
        self._key = api_key.strip()
        self.model = model
        self._governor = cost_governor
        self._timeout = request_timeout
        self._transport = transport
        self._clock = clock
        self._cool_until = 0.0
        self._token_param = "max_completion_tokens" if provider_id == "openai" else "max_tokens"
        self._send_temperature = True
        self.last_model = model

    @property
    def name(self) -> str:
        return f"cloud:{self.provider_id}"

    @property
    def is_local(self) -> bool:
        return False

    def is_available(self) -> bool:
        if not self.model or not self._base_url:
            return False
        if self._governor is not None and not self._governor.can_make_call("text"):
            return False
        return self._clock() >= self._cool_until

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        if self.provider_id == "openrouter":  # shown on the user's OpenRouter dashboard
            headers["HTTP-Referer"] = "https://github.com/newgen"
            headers["X-Title"] = "NewGen"
        return headers

    def _body(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
              max_tokens: int, temperature: float) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [clean_message(m) for m in messages],
            "stream": True,
            "stream_options": {"include_usage": True},
            self._token_param: max_tokens,
        }
        if self._send_temperature:
            body["temperature"] = temperature
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        return body

    def _adapt(self, error: str) -> bool:
        """Learn from a 400 about an unsupported parameter. True if a retry may work."""
        low = error.lower()
        if "max_tokens" in low and "max_completion_tokens" in low and self._token_param == "max_tokens":
            self._token_param = "max_completion_tokens"
            return True
        if "max_completion_tokens" in low and self._token_param == "max_completion_tokens" and "unsupported" in low:
            self._token_param = "max_tokens"
            return True
        if "temperature" in low and self._send_temperature:
            self._send_temperature = False
            return True
        return False

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.3,
    ) -> AsyncGenerator[ChatEvent, None]:
        if self._governor is not None and not self._governor.can_make_call("text"):
            raise ChatModelError("Cloud budget reached", transient=True)
        url = f"{self._base_url}/chat/completions"
        for attempt in range(3):
            started = False
            usage: dict[str, Any] = {}
            try:
                async for event in stream_chat_completions(
                        url, self._body(messages, tools, max_tokens, temperature), label=self.label,
                        headers=self._headers(), timeout=self._timeout, transport=self._transport):
                    if event.type == "text":
                        started = True
                    if event.type == "done":
                        usage = event.usage
                        event = ChatEvent("done", usage={**usage, "model": usage.get("model") or self.model})
                    yield event
                self.last_model = str(usage.get("model") or self.model)
                self._record_cost(usage)
                return
            except ChatModelError as e:
                message = str(e)
                if not started and " HTTP 400" in message and attempt < 2 and self._adapt(message):
                    logger.info("%s %s: retrying with adjusted parameters", self.label, self.model)
                    continue
                if e.transient and not started:
                    self._cool_until = self._clock() + COOL_DOWN_SECONDS
                    logger.info("%s cooling down for %.0fs: %s", self.label, COOL_DOWN_SECONDS, message[:160])
                raise

    def _record_cost(self, usage: dict[str, Any]) -> None:
        if self._governor is None:
            return
        try:
            from newgen.governance.cost_budget import estimate_cost

            tokens_in = int(usage.get("prompt_tokens") or 0)
            tokens_out = int(usage.get("completion_tokens") or 0)
            self._governor.record_usage(tokens=tokens_in + tokens_out,
                                        cost_usd=estimate_cost(self.model, tokens_in, tokens_out), call_type="text")
        except Exception as e:
            logger.debug("Could not record %s usage: %s", self.label, e)


async def list_openai_models(base_url: str, api_key: str, *, timeout: float = 20.0,
                             transport: httpx.AsyncBaseTransport | None = None) -> list[str]:
    """Model ids from GET {base_url}/models. Raises ChatModelError on a bad key or no connection."""
    headers = {"Authorization": f"Bearer {api_key.strip()}"} if api_key.strip() else {}
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            resp = await client.get(f"{base_url.rstrip('/')}/models", headers=headers)
    except httpx.HTTPError as e:
        raise ChatModelError(f"Could not reach {base_url}: {e}", transient=True) from e
    if resp.status_code in (401, 403):
        raise ChatModelError("The API key was rejected", transient=False)
    if resp.status_code != 200:
        raise ChatModelError(f"HTTP {resp.status_code}: {resp.text[:200]}", transient=resp.status_code >= 500)
    data = resp.json()
    items = data.get("data", data) if isinstance(data, dict) else data
    return [str(m.get("id")) for m in items or [] if isinstance(m, dict) and m.get("id")]
