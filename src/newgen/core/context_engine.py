"""Context engine — assembles the minimum relevant context for a task (TRD §3.3).

In Phase 0 this is a function-level module inside the kernel's call path,
not a separate service. Promote to its own module/service only once its
logic grows complex enough to warrant isolation.

Assembles:
    - Current task state
    - Relevant screen state (if needed)
    - Working memory context
    - Tool state
"""

from __future__ import annotations

import logging
from typing import Any

from newgen.core.contracts import Intent, IntentCategory, TaskState

logger = logging.getLogger(__name__)


class ContextEngine:
    """Assembles minimum relevant context for a given task.

    The goal is to provide just enough context for routing and execution,
    not to build a comprehensive world model.

    Usage:
        context = ContextEngine(working_memory=memory)
        ctx = context.assemble(task_state)
    """

    def __init__(self, memory_manager: Any = None) -> None:
        """Initialize the context engine.

        Args:
            memory_manager: Reference to the central MemoryManager.
        """
        self._memory = memory_manager

    def assemble(self, task: TaskState) -> dict[str, Any]:
        """Assemble context for a task before it reaches routing/planning.

        Args:
            task: The current task state.

        Returns:
            Context dict with relevant information for this task.
        """
        context: dict[str, Any] = {
            "task_id": task.id,
            "raw_input": task.raw_input,
            "status": task.status.value,
        }

        # Add intent context if classified
        if task.intent is not None:
            context["intent"] = {
                "category": task.intent.intent_category.value,
                "confidence": task.intent.confidence,
                "escalate": task.intent.escalate,
            }

        # Add previous observations (for multi-step tasks)
        if task.observations:
            context["previous_steps"] = [
                {
                    "step": obs.step,
                    "success": obs.success,
                    "error": obs.error,
                }
                for obs in task.observations
            ]
            context["current_step"] = task.current_step

        # Add plan context if available
        if task.plan is not None:
            context["plan_steps"] = len(task.plan.steps)
            context["plan_source"] = task.plan.source.value

        # Add memory context (Working + Preferences)
        memory_ctx = self._get_memory_context(task)
        if memory_ctx:
            context["memory"] = memory_ctx

        return context

    def needs_screen_state(self, intent: Intent | None) -> bool:
        """Determine if this task needs current screen state in context.

        Screen state is only assembled when the task actually needs it,
        not for every request.

        Args:
            intent: The classified intent (None if not yet classified).

        Returns:
            True if screen perception should be included in context.
        """
        if intent is None:
            return False

        return intent.intent_category in (
            IntentCategory.SCREEN_QUERY,
            IntentCategory.COMPUTER_ACTION,
            IntentCategory.BROWSER_OPERATION,
        )

    def add_screen_context(
        self, context: dict[str, Any], screen_description: str
    ) -> None:
        """Add screen state to an existing context dict.

        Called only when needs_screen_state() returns True.

        Args:
            context: The context dict to augment.
            screen_description: Text description of the current screen.
        """
        context["screen_state"] = screen_description
        logger.debug("Added screen context (%d chars)", len(screen_description))

    def _get_memory_context(self, task: TaskState) -> dict[str, Any]:
        """Pull relevant context from working memory and facts."""
        context: dict[str, Any] = {}

        try:
            if self._memory is not None:
                if hasattr(self._memory, "working"):
                    recent = self._memory.working.get_recent_context()
                    if recent:
                        context["recent_tasks"] = recent
                        
                if hasattr(self._memory, "facts"):
                    facts = self._memory.facts.get_all_facts()
                    if facts:
                        context["user_facts"] = facts
        except Exception as e:
            logger.debug("Failed to get memory context: %s", e)

        return context
