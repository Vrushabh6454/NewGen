"""Task Graph for representing a multi-step execution plan."""

from __future__ import annotations

from newgen.task.task_step import StepStatus, TaskStep


class TaskGraph:
    """Directed Acyclic Graph (DAG) of Task Steps. Insertion order is plan order."""

    def __init__(self) -> None:
        self.steps: dict[str, TaskStep] = {}

    def add_step(self, step: TaskStep) -> None:
        """Add a step to the graph."""
        self.steps[step.step_id] = step

    def get_step(self, step_id: str) -> TaskStep | None:
        """Get a step by ID."""
        return self.steps.get(step_id)

    def add_dependency(self, step_id: str, depends_on: str) -> None:
        """Make `step_id` wait for `depends_on`. Rejects unknown steps and cycles."""
        if step_id not in self.steps or depends_on not in self.steps:
            raise KeyError("Both steps must be in the graph")
        if step_id == depends_on or self._reachable(depends_on, step_id):
            raise ValueError(f"Dependency {step_id} -> {depends_on} would create a cycle")
        deps = self.steps[step_id].dependencies
        if depends_on not in deps:
            deps.append(depends_on)

    def _reachable(self, start: str, target: str) -> bool:
        """True if `start` (transitively) depends on `target`."""
        stack, seen = [start], set()
        while stack:
            current = stack.pop()
            if current == target:
                return True
            if current in seen:
                continue
            seen.add(current)
            step = self.steps.get(current)
            if step:
                stack.extend(step.dependencies)
        return False

    def mark_completed(self, step_id: str, result: str = "") -> None:
        step = self.steps[step_id]
        step.execution_result = result or step.execution_result
        step.update_status(StepStatus.COMPLETED)

    def mark_failed(self, step_id: str, error: str) -> None:
        step = self.steps[step_id]
        step.error = error
        step.update_status(StepStatus.FAILED)

    def ordered_steps(self) -> list[TaskStep]:
        return list(self.steps.values())

    def is_all_complete(self) -> bool:
        """Check if all steps in the graph are successfully completed (or skipped)."""
        if not self.steps:
            return True
        return all(s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED) for s in self.steps.values())

    def get_failed_steps(self) -> list[TaskStep]:
        """Return a list of steps that have failed."""
        return [s for s in self.steps.values() if s.status == StepStatus.FAILED]
