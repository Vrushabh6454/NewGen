"""Task Graph for representing a multi-step execution plan."""

from __future__ import annotations

from typing import Any

from newgen.task.task_step import TaskStep, StepStatus


class TaskGraph:
    """Directed Acyclic Graph (DAG) of Task Steps."""

    def __init__(self) -> None:
        self.steps: dict[str, TaskStep] = {}

    def add_step(self, step: TaskStep) -> None:
        """Add a step to the graph."""
        self.steps[step.step_id] = step

    def get_step(self, step_id: str) -> TaskStep | None:
        """Get a step by ID."""
        return self.steps.get(step_id)

    def is_all_complete(self) -> bool:
        """Check if all steps in the graph are successfully completed."""
        if not self.steps:
            return True
        return all(s.status == StepStatus.COMPLETED for s in self.steps.values())

    def get_failed_steps(self) -> list[TaskStep]:
        """Return a list of steps that have failed."""
        return [s for s in self.steps.values() if s.status == StepStatus.FAILED]
