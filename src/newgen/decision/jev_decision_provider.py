"""Jev Decision Provider (L2) — TypeSafe AI's structured decision model.

Uses `typesafe-sdk` (`AsyncTypeSafeClient.system_one`). Jev classifies or
recommends; the Policy Engine stays authoritative and Jev never executes tools.

Keys: TYPESAFE_API_KEY, then TYPESAFE_API_KEY_FALLBACK. If a key is rejected
(auth, permission or rate limit) the next key is used automatically.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

from newgen.decision.decision_provider import DecisionProvider
from newgen.decision.decision_request import DecisionRequest
from newgen.decision.decision_result import DecisionResult

logger = logging.getLogger(__name__)

_PLACEHOLDER = "your_typesafe_api_key_here"
_MAX_STATE_STR = 600  # keep the state small: long tool outputs are truncated


def _clip(value: Any) -> Any:
    """Make the state JSON-friendly and bounded in size."""
    if isinstance(value, str):
        return value if len(value) <= _MAX_STATE_STR else value[: _MAX_STATE_STR - 3] + "..."
    if isinstance(value, dict):
        return {str(k): _clip(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clip(v) for v in list(value)[:30]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _clip(str(value))


def _load_keys(api_key: str | None) -> list[str]:
    candidates = [api_key, os.getenv("TYPESAFE_API_KEY"), os.getenv("TYPESAFE_API_KEY_FALLBACK")]
    keys: list[str] = []
    for key in candidates:
        if key and _PLACEHOLDER not in key and key not in keys:
            keys.append(key.strip())
    return keys


class JevDecisionProvider(DecisionProvider):
    """The L2 decision provider powered by the TypeSafe AI Jev model."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        failure_cooldown_seconds: float = 60.0,
        client_factory: Any = None,
    ) -> None:
        self._keys = _load_keys(api_key)
        self._key_index = 0
        self._timeout = timeout_seconds
        self._cooldown = failure_cooldown_seconds
        self._consecutive_failures = 0
        self._skip_until = 0.0
        self._client_factory = client_factory
        self._client: Any = None

        if not self._keys:
            logger.warning("No TYPESAFE_API_KEY found. Jev decisions are disabled.")
            return
        self._client = self._make_client(self._keys[0])

    def _make_client(self, key: str) -> Any:
        if self._client_factory is not None:
            return self._client_factory(key)
        try:
            from typesafe_sdk import AsyncTypeSafeClient

            return AsyncTypeSafeClient(api_key=key)
        except ImportError:
            logger.error("typesafe-sdk is not installed. Run: pip install typesafe-sdk")
            return None

    @property
    def name(self) -> str:
        return "L2_Jev"

    def is_available(self) -> bool:
        return self._client is not None and time.monotonic() >= self._skip_until

    def _switch_key(self) -> bool:
        """Move to the next configured key. Returns False if none are left."""
        if self._key_index + 1 >= len(self._keys):
            return False
        self._key_index += 1
        self._client = self._make_client(self._keys[self._key_index])
        logger.warning("Jev key #%d was rejected; switched to backup key #%d.", self._key_index, self._key_index + 1)
        return self._client is not None

    def _build_state(self, request: DecisionRequest) -> dict[str, Any]:
        state = request.task_state
        step = request.current_step
        payload: dict[str, Any] = {
            "task_goal": getattr(state, "goal", None) or getattr(state, "raw_input", "") or "",
            "decision_kind": request.kind.value,
        }
        if step is not None:
            payload["current_step"] = {
                "type": step.type,
                "inputs": step.inputs,
                "retry_count": step.retry_count,
            }
        payload.update(request.context)
        clipped: dict[str, Any] = _clip(payload)
        return clipped

    def _build_questions(self, request: DecisionRequest) -> dict[str, Any] | None:
        from typesafe_sdk import Choice

        if request.questions:
            questions = {}
            for key, text in request.questions.items():
                options = request.choices_for(key)
                if len(options) < 2:
                    return None
                questions[key] = Choice(instructions=text, criteria=dict(options))
            return questions
        if not request.question or len(request.choices) < 2:
            return None
        return {"main": Choice(instructions=request.question, criteria=dict(request.choices))}

    async def evaluate(self, request: DecisionRequest) -> DecisionResult | None:
        """Query Jev for a decision. Returns None if Jev can't be asked."""
        if not self.is_available():
            return None
        try:
            questions = self._build_questions(request)
        except Exception as e:
            logger.error("Could not build Jev questions: %s", e)
            return None
        if not questions:
            return None  # Jev needs at least two explicit choices

        state = self._build_state(request)
        response = await self._call(state, questions)
        if response is None:
            return None

        choices = getattr(response, "choices", {}) or {}
        if request.questions:
            decisions = {k: str(ans.choice) for k, ans in choices.items()}
            confidences = {k: float(ans.confidence) for k, ans in choices.items()}
            return DecisionResult(
                provider_name=self.name,
                confidence=min(confidences.values()) if confidences else 0.0,
                decisions=decisions,
                reason="Jev batch decision",
                metadata={"confidences": confidences, "model": getattr(response, "model", "")},
            )

        answer = choices.get("main")
        if answer is None:
            return None
        return DecisionResult(
            provider_name=self.name,
            confidence=float(answer.confidence),
            decision=str(answer.choice),
            reason="Jev choice",
            metadata={
                "probabilities": dict(getattr(answer, "probabilities", {}) or {}),
                "model": getattr(response, "model", ""),
            },
        )

    async def _call(self, state: dict[str, Any], questions: dict[str, Any]) -> Any:
        """Call Jev with key fallback, a timeout and a failure cooldown."""
        try:
            from typesafe_sdk import (
                TypeSafeAuthenticationError,
                TypeSafePermissionDeniedError,
                TypeSafeRateLimitError,
            )
            key_errors: tuple[type[BaseException], ...] = (
                TypeSafeAuthenticationError,
                TypeSafePermissionDeniedError,
                TypeSafeRateLimitError,
            )
        except ImportError:
            key_errors = ()

        for _ in range(max(1, len(self._keys))):
            try:
                response = await asyncio.wait_for(
                    self._client.system_one(state=state, questions=questions),
                    timeout=self._timeout,
                )
                self._consecutive_failures = 0
                return response
            except key_errors as e:
                logger.error("Jev rejected key #%d: %s", self._key_index + 1, e)
                if not self._switch_key():
                    self._register_failure()
                    return None
            except Exception as e:
                logger.error("Jev evaluation failed: %s", e)
                self._register_failure()
                return None
        return None

    def _register_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= 3:
            self._skip_until = time.monotonic() + self._cooldown
            self._consecutive_failures = 0
            logger.warning("Jev failed 3 times in a row; skipping it for %.0fs.", self._cooldown)
