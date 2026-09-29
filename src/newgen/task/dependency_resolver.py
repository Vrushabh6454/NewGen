"""Dependency Resolver for traversing the TaskGraph."""

from __future__ import annotations

from newgen.task.task_graph import TaskGraph
from newgen.task.task_step import TaskStep, StepStatus


class DependencyResolver:
    """Finds execution-ready steps by checking step dependencies."""

    @staticmethod
    def get_ready_steps(graph: TaskGraph) -> list[TaskStep]:
        """Return all steps that are pending and have their dependencies met."""
        ready = []
        for step in graph.steps.values():
            if step.status != StepStatus.PENDING:
                continue

            dependencies_met = True
            for dep_id in step.dependencies:
                dep_step = graph.get_step(dep_id)
                if not dep_step or dep_step.status != StepStatus.COMPLETED:
                    dependencies_met = False
                    break
            
            if dependencies_met:
                ready.append(step)
                
        return ready
