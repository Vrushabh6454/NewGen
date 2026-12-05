"""Dependency Resolver for traversing the TaskGraph."""

from __future__ import annotations

from newgen.task.task_graph import TaskGraph
from newgen.task.task_step import StepStatus, TaskStep

# A step reset for retry is READY; a fresh step is PENDING. Both can run.
RUNNABLE = (StepStatus.PENDING, StepStatus.READY)
DONE = (StepStatus.COMPLETED, StepStatus.SKIPPED)


class DependencyResolver:
    """Finds execution-ready steps by checking step dependencies."""

    @staticmethod
    def get_ready_steps(graph: TaskGraph) -> list[TaskStep]:
        """Return runnable steps whose dependencies are all done, in plan order."""
        ready = []
        for step in graph.steps.values():
            if step.status not in RUNNABLE:
                continue
            if all(
                (dep := graph.get_step(dep_id)) is not None and dep.status in DONE
                for dep_id in step.dependencies
            ):
                ready.append(step)
        return ready
