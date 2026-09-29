"""Decision Cache Provider (L1)."""

from __future__ import annotations

import logging
import hashlib
import json
from typing import Any

from newgen.decision.decision_provider import DecisionProvider
from newgen.decision.decision_request import DecisionRequest
from newgen.decision.decision_result import DecisionResult

logger = logging.getLogger(__name__)


class DecisionCacheProvider(DecisionProvider):
    """Caches confident decisions to avoid redundant cloud evaluations."""
    
    def __init__(self) -> None:
        self._cache: dict[str, DecisionResult] = {}
        
    @property
    def name(self) -> str:
        return "L1_DecisionCache"
        
    def _hash_request(self, request: DecisionRequest) -> str:
        """Create a stable hash for a decision request."""
        # We hash the question and the serialized context
        # We also include the raw_input to scope it to the current user task
        raw = getattr(request.task_state, "raw_input", "")
        
        # Make context serializable
        try:
            ctx_str = json.dumps(request.context, sort_keys=True)
        except Exception:
            ctx_str = str(request.context)
            
        payload = f"{raw}:{request.question}:{ctx_str}"
        return hashlib.md5(payload.encode("utf-8")).hexdigest()
        
    async def evaluate(self, request: DecisionRequest) -> DecisionResult | None:
        """Return a cached decision if one exists."""
        req_hash = self._hash_request(request)
        if req_hash in self._cache:
            logger.info("Decision cache HIT for question: %s", request.question)
            return self._cache[req_hash]
            
        return None
        
    def record(self, request: DecisionRequest, result: DecisionResult) -> None:
        """Save a confident decision to the cache."""
        # Only cache highly confident decisions that aren't already from the cache
        if result.confidence >= 0.8 and result.provider_name != self.name:
            req_hash = self._hash_request(request)
            self._cache[req_hash] = result
            logger.debug("Decision cached for question: %s", request.question)
