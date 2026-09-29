"""Question Manager for handling missing information in a task."""

from __future__ import annotations

import logging
from typing import Any

from newgen.task.task_state import TaskState, TaskStatus
from newgen.task.task_step import TaskStep

logger = logging.getLogger(__name__)


class QuestionManager:
    """Detects missing information and formats questions for the user."""
    
    def __init__(self, decision_fabric=None) -> None:
        self._decision_fabric = decision_fabric
        
    def check_missing_information(self, state: TaskState, current_step: TaskStep | None = None) -> str | None:
        """Check if there is missing information blocking the task.
        
        Returns:
            The question to ask the user, or None if no info is missing.
        """
        # In a full implementation, we might ask Jev to identify missing variables.
        # For now, we rely on the step's metadata or explicit markers.
        
        if not current_step:
            return None
            
        # Example heuristic: if a target requires user input
        if current_step.inputs.get("requires_user_input", False):
            if "user_answer" not in current_step.inputs:
                return f"I need some input for '{current_step.type}'. Can you provide the value?"
                
        return None
        
    def apply_answer(self, state: TaskState, answer: str) -> None:
        """Apply the user's answer to the task state."""
        state.context["latest_user_answer"] = answer
        state.update_status(TaskStatus.READY)
        logger.info("Applied user answer. Task is now READY.")
