"""Recovery Manager — decides and applies a bounded recovery for a failed step."""

from __future__ import annotations

import logging
from typing import Any

from newgen.decision.decision_request import DecisionKind, DecisionRequest
from newgen.task.task_graph import TaskGraph
from newgen.task.task_state import TaskState, TaskStatus
from newgen.task.task_step import StepStatus, TaskStep

logger = logging.getLogger(__name__)

RECOVERY_CHOICES: dict[str, str] = {
    "retry": "Run the same step again; the failure looks temporary.",
    "replan": "Make a new plan; this approach or tool is wrong.",
    "ask_user": "Ask the user; a name, path or detail they gave seems wrong or missing.",
    "abort": "Stop the task; it can't or shouldn't continue.",
}


class RecoveryManager:
    """Manages failure recovery using the Decision Fabric (rules first, then Jev)."""

    def __init__(
        self,
        decision_fabric: Any = None,
        question_manager: Any = None,
        max_step_retries: int = 1,
        max_replans: int = 2,
    ) -> None:
        self._decision_fabric = decision_fabric
        self._questions = question_manager
        self._max_step_retries = max_step_retries
        self._max_replans = max_replans

    def _options(self, state: TaskState, step: TaskStep) -> dict[str, str]:
        options = dict(RECOVERY_CHOICES)
        if step.retry_count >= self._max_step_retries:
            options.pop("retry")
        if state.replan_count >= self._max_replans:
            options.pop("replan")
        if self._questions is None or step.metadata.get("user_guidance"):
            options.pop("ask_user")  # don't ask the same thing twice
        return options

    async def handle_step_failure(self, state: TaskState, graph: TaskGraph, failed_step: TaskStep, error: str) -> str:
        """Decide and apply a recovery strategy. Returns the chosen action.

        Afterwards, state.status is one of: READY (retry), REPLANNING,
        WAITING_FOR_USER (ask_user) or FAILED (abort).
        """
        logger.warning("Recovering step %s (%s): %s", failed_step.step_id[:8], failed_step.type, error)
        failed_step.recovery_count += 1
        graph.mark_failed(failed_step.step_id, error)
        state.update_status(TaskStatus.RECOVERING)

        options = self._options(state, failed_step)
        default = "replan" if "replan" in options else "abort"

        if self._decision_fabric is None:
            action = default
        else:
            request = DecisionRequest(
                kind=DecisionKind.RECOVERY,
                task_state=state,
                current_step=failed_step,
                question="This step failed. What is the best way to recover?",
                choices=options,
                default=default,
                context={
                    "error": error,
                    "step_type": failed_step.type,
                    "retry_count": failed_step.retry_count,
                    "replans_used": state.replan_count,
                },
            )
            decision = await self._decision_fabric.decide(request)
            action = decision.decision or default

        if action not in options:
            action = default
        logger.info("Recovery decision: %s", action)

        if action == "retry":
            failed_step.retry_count += 1
            failed_step.update_status(StepStatus.READY)
            state.update_status(TaskStatus.READY)
        elif action == "replan":
            state.update_status(TaskStatus.REPLANNING)
        elif action == "ask_user" and self._questions is not None:
            self._questions.ask(
                state,
                f"That didn't work: {error[:200]}\nHow should I proceed?",
                reason="recovery",
                step_id=failed_step.step_id,
            )
        else:
            action = "abort"
            state.error = f"Step '{failed_step.type}' failed: {error}"
            state.update_status(TaskStatus.FAILED)
        return action
