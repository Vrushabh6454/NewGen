"""Recovery Manager for handling task execution failures."""

from __future__ import annotations

import logging
from typing import Any

from newgen.task.task_state import TaskState, TaskStatus
from newgen.task.task_step import TaskStep, StepStatus
from newgen.task.task_graph import TaskGraph
from newgen.decision.decision_request import DecisionRequest

logger = logging.getLogger(__name__)


class RecoveryManager:
    """Manages failure recovery using the Decision Fabric (Jev)."""
    
    def __init__(self, decision_fabric) -> None:
        self._decision_fabric = decision_fabric
        
    async def handle_step_failure(self, state: TaskState, graph: TaskGraph, failed_step: TaskStep, error: str) -> None:
        """Decide and apply a recovery strategy for a failed step."""
        logger.warning(f"Initiating recovery for step {failed_step.step_id} ({failed_step.type}) - Error: {error}")
        
        failed_step.update_status(StepStatus.FAILED)
        failed_step.metadata["error"] = error
        
        if not self._decision_fabric:
            logger.error("No Decision Fabric available for recovery. Escalating to FAIL.")
            state.update_status(TaskStatus.FAILED)
            state.error = error
            return
            
        # Ask Jev for a recovery decision
        request = DecisionRequest(
            task_state=state,
            current_step=failed_step,
            question="The current step failed. How should we recover?",
            context={
                "error": error,
                "recovery_options": ["retry", "reobserve", "replan", "escalate"]
            }
        )
        
        decision = await self._decision_fabric.decide(request)
        action = decision.decision.lower() if decision else "escalate"
        
        logger.info(f"Recovery decision: {action} (Confidence: {decision.confidence if decision else 0.0})")
        
        if action == "retry":
            # Just reset the step to READY to try it again
            failed_step.update_status(StepStatus.READY)
            state.update_status(TaskStatus.READY)
            logger.info(f"Recovery applied: Reset step {failed_step.step_id} to READY for retry.")
            
        elif action == "replan":
            # Mark the graph as needing replanning
            state.update_status(TaskStatus.REPLANNING)
            logger.info("Recovery applied: Task moved to REPLANNING state.")
            
        elif action == "reobserve":
            # In a real setup, we might clear screen context cache and reset the step
            failed_step.update_status(StepStatus.READY)
            state.update_status(TaskStatus.READY)
            logger.info("Recovery applied: Will reobserve context before retrying.")
            
        else:
            # Escalate / Abort
            state.update_status(TaskStatus.FAILED)
            state.error = f"Unrecoverable step failure: {error}"
            logger.error("Recovery applied: Task FAILED.")
