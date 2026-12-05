"""Decision Cache Provider (L1).

Conservative by design: only requests marked `cacheable` are stored, entries
expire after a TTL, the cache is size-bounded, and the key covers the decision
kind, question, allowed choices and the full context (the state signature), so
any change in state is a cache miss.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import OrderedDict

from newgen.decision.decision_provider import DecisionProvider
from newgen.decision.decision_request import DecisionRequest
from newgen.decision.decision_result import DecisionResult

logger = logging.getLogger(__name__)


class DecisionCacheProvider(DecisionProvider):
    """Caches confident decisions to avoid redundant cloud evaluations."""

    def __init__(self, ttl_seconds: float = 600.0, max_entries: int = 256, min_confidence: float = 0.8) -> None:
        self._ttl = ttl_seconds
        self._max = max_entries
        self._min_confidence = min_confidence
        self._cache: OrderedDict[str, tuple[float, DecisionResult]] = OrderedDict()

    @property
    def name(self) -> str:
        return "L1_DecisionCache"

    def _key(self, request: DecisionRequest) -> str:
        payload = {
            "kind": request.kind.value,
            "raw_input": getattr(request.task_state, "raw_input", ""),
            "question": request.question,
            "questions": request.questions,
            "choices": sorted(request.choices),
            "step_type": request.current_step.type if request.current_step else None,
            "context": request.context,
        }
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    async def evaluate(self, request: DecisionRequest) -> DecisionResult | None:
        if not request.cacheable:
            return None
        key = self._key(request)
        entry = self._cache.get(key)
        if entry is None:
            return None
        stored_at, result = entry
        if time.monotonic() - stored_at >= self._ttl:
            del self._cache[key]
            return None
        self._cache.move_to_end(key)
        logger.info("Decision cache HIT [%s]: %s", request.kind.value, result.decision)
        return result.model_copy(update={"provider_name": self.name, "metadata": {"source": result.provider_name}})

    def record(self, request: DecisionRequest, result: DecisionResult) -> None:
        """Save a confident decision to the cache."""
        if not request.cacheable or result.undecided or result.confidence < self._min_confidence:
            return
        key = self._key(request)
        self._cache[key] = (time.monotonic(), result)
        self._cache.move_to_end(key)
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)
