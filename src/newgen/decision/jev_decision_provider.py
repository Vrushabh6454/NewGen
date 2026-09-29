"""Jev Decision Provider (L2)."""

from __future__ import annotations

import logging
import os
from typing import Any

from newgen.decision.decision_request import DecisionRequest
from newgen.decision.decision_result import DecisionResult
from newgen.decision.decision_provider import DecisionProvider

logger = logging.getLogger(__name__)


class JevDecisionProvider(DecisionProvider):
    """The L2 decision provider powered by the real TypeSafe AI Jev model."""
    
    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key or os.getenv("TYPESAFE_API_KEY")
        if not self._api_key or "your_typesafe_api_key_here" in self._api_key:
            logger.warning("No valid TYPESAFE_API_KEY found. Jev decisions will fail.")
            self._client = None
        else:
            try:
                from typesafe_sdk import AsyncTypeSafeClient
                self._client = AsyncTypeSafeClient(api_key=self._api_key)
            except ImportError:
                logger.error("typesafe-sdk is not installed. Run pip install typesafe-sdk")
                self._client = None
        
    @property
    def name(self) -> str:
        return "L2_Jev"
        
    async def evaluate(self, request: DecisionRequest) -> DecisionResult | None:
        """Query Jev for a decision using typesafe-sdk."""
        if not self._client:
            return None
            
        # Determine the choices based on the question (routing vs next action)
        choices_list = []
        if "routed locally or to the cloud" in request.question:
            choices_list = ["local", "cloud"]
        elif "ready steps" in request.context:
            choices_list = request.context.get("ready_steps", [])
            
        if not choices_list:
            choices_list = ["yes", "no", "escalate"]
            
        task_goal = getattr(request.task_state, "goal", None) or getattr(request.task_state, "raw_input", "")
        
        state_payload = {
            "task_goal": task_goal,
            "current_step": request.current_step.type if request.current_step else "None",
            **request.context
        }
        import asyncio
        
        from typesafe_sdk import Choice
        
        try:
            questions_payload = {}
            
            if request.questions:
                # Batch request
                for k, q in request.questions.items():
                    c = choices.get(k) if isinstance(choices, dict) else choices_list
                    criteria_dict = {str(opt): None for opt in c}
                    questions_payload[k] = Choice(instructions=q, criteria=criteria_dict)
            else:
                criteria_dict = {str(opt): None for opt in choices_list}
                questions_payload["main"] = Choice(instructions=request.question, criteria=criteria_dict)
                
            # We use the official typesafe SDK client to make a choice
            response = await self._client.system_one(
                state=state_payload,
                questions=questions_payload
            )
            
            if request.questions:
                decisions_dict = {
                    k: str(getattr(ans, "choice", "escalate"))
                    for k, ans in response.choices.items()
                }
                return DecisionResult(
                    provider_name=self.name,
                    confidence=1.0,
                    decisions=decisions_dict,
                    reason="Batch processed via system_one API"
                )
            else:
                ans = response.choices["main"]
                return DecisionResult(
                    provider_name=self.name,
                    confidence=float(getattr(ans, "confidence", 1.0)),
                    decision=str(getattr(ans, "choice", "escalate")),
                    reason=str(getattr(ans, "reason", "No reason provided by SDK"))
                )
                
        except Exception as e:
            logger.error("TypeSafe Jev evaluation failed: %s", e)
            return None
