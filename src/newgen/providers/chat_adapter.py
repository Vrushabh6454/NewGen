"""Expose a ChatModel through the older LLMProvider interface.

With the agent loop, the local model runs once in llama-server. The kernel's older
code paths (screen summaries, the plan pipeline's fallbacks) still call
`generate` / `generate_stream` / `classify` / `plan`; this adapter serves them from
the same server instead of loading a second copy of a model into VRAM.
"""

from __future__ import annotations

import json
import re
from contextlib import aclosing
from typing import Any, AsyncGenerator

from newgen.providers.chat import ChatModel, complete_text

_SYSTEM = "You are NewGen, a concise, friendly assistant on the user's Windows PC."


class ChatModelLLM:
    """LLMProvider-compatible wrapper around a ChatModel."""

    def __init__(self, model: ChatModel) -> None:
        self._model = model

    def get_name(self) -> str:
        # Names starting with "local" mark the kernel's local/fallback model.
        return ("local-" if self._model.is_local else "cloud-") + self._model.name.split(":", 1)[-1]

    def is_available(self) -> bool:
        return self._model.is_available()

    def _messages(self, prompt: str) -> list[dict[str, Any]]:
        return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}]

    async def generate(self, prompt: str) -> str:
        return await complete_text(self._model, self._messages(prompt), max_tokens=700)

    async def generate_stream(self, prompt: str) -> AsyncGenerator[str, None]:
        async with aclosing(self._model.stream(self._messages(prompt), None, max_tokens=900)) as events:
            async for event in events:
                if event.type == "text":
                    yield event.text

    async def reason(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        if context:
            prompt = f"Context:\n{json.dumps(context, default=str)[:4000]}\n\n{prompt}"
        return await self.generate(prompt)

    async def classify(self, text: str) -> dict[str, Any]:
        prompt = (
            "Classify this request for a computer assistant. Categories: computer_action, screen_query, "
            "information_query, system_command, unknown. Reply with JSON only: "
            '{"intent_category": "...", "confidence": 0.0-1.0, "escalate": false}\n\n'
            f"Request: {text}"
        )
        reply = await complete_text(self._model, self._messages(prompt), max_tokens=60, temperature=0.0)
        match = re.search(r"\{.*\}", reply, re.S)
        try:
            data = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            data = {}
        return {"intent_category": data.get("intent_category", "unknown"),
                "confidence": float(data.get("confidence", 0.5) or 0.5),
                "escalate": bool(data.get("escalate", False)), "reason": "chat model classification"}

    async def plan(self, task_description: str, context: dict[str, Any]) -> dict[str, Any]:
        # The agent loop plans by itself; the pipeline only needs a safe default here.
        return {"steps": [{"action": "respond", "target": task_description}]}
