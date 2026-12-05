"""Task Orchestrator — drives the execution loop over a TaskGraph.

Loop per step:  select → check missing info → execute → verify → (next | recover)
After the last step: decide whether the user's goal was met.

The orchestrator yields text chunks for the user plus two control markers that
the kernel interprets:
    "[QUESTION] <text>"          the task is paused waiting for the user
    "[REPLAN_REQUIRED] <reason>" the kernel should make a new plan
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from typing import Any, AsyncGenerator, AsyncIterator, Callable

from newgen.task.dependency_resolver import DependencyResolver
from newgen.task.task_graph import TaskGraph
from newgen.task.task_state import TaskState, TaskStatus
from newgen.task.task_step import StepStatus, TaskStep

logger = logging.getLogger(__name__)

QUESTION_MARKER = "[QUESTION]"
REPLAN_MARKER = "[REPLAN_REQUIRED]"

COMPLETION_CHOICES = {
    "yes": "The step results show the user's goal was achieved.",
    "no": "The results show the goal was NOT achieved, so a different plan is needed.",
}
# Declaring a finished task "not done" re-runs actions, so demand real certainty.
COMPLETION_NO_CONFIDENCE = 0.75


@dataclass
class StepOutcome:
    """What the execute callback reports for one step."""

    result: str
    success: bool | None = True  # None = ran, but the result couldn't be verified
    error: str = ""


ExecuteCallback = Callable[[TaskStep], Any]


class TaskOrchestrator:
    """Drives the execution loop over a TaskGraph."""

    def __init__(
        self,
        execute_callback: ExecuteCallback,
        decision_fabric: Any = None,
        question_manager: Any = None,
        recovery_manager: Any = None,
        event_bus: Any = None,
        max_replans: int = 2,
    ) -> None:
        """
        Args:
            execute_callback: called with a step; returns an awaitable resolving to
                a str or StepOutcome, or an async iterator of text chunks (streaming).
                Raising an exception counts as a failure.
            decision_fabric: DecisionFabric for step selection and completion.
            question_manager: QuestionManager for missing-information checks.
            recovery_manager: RecoveryManager for failures.
            event_bus: optional EventBus for step/recovery events.
            max_replans: replans allowed when the goal isn't met.
        """
        self._execute = execute_callback
        self._decision_fabric = decision_fabric
        self._questions = question_manager
        self._recovery = recovery_manager
        self._event_bus = event_bus
        self._max_replans = max_replans

    # ------------------------------------------------------------------ public

    def cancel(self, state: TaskState) -> None:
        """Ask the loop to stop before the next step."""
        state.cancel_requested = True

    async def resume(self, state: TaskState, graph: TaskGraph) -> AsyncGenerator[str, None]:
        """Continue a task after the user answered a question."""
        async for chunk in self.tick(state, graph):
            yield chunk

    async def tick(self, state: TaskState, graph: TaskGraph) -> AsyncGenerator[str, None]:
        """Run the loop until the task completes, fails, pauses or needs a replan."""
        if state.status in (TaskStatus.CREATED, TaskStatus.REPLANNING, TaskStatus.PLANNING):
            state.update_status(TaskStatus.READY)

        while True:
            if state.cancel_requested:
                state.update_status(TaskStatus.CANCELLED)
                yield "\nTask cancelled."
                return
            if state.is_terminal or state.status in (TaskStatus.WAITING_FOR_USER, TaskStatus.REPLANNING):
                return

            ready = DependencyResolver.get_ready_steps(graph)
            if not ready:
                async for chunk in self._finish(state, graph):
                    yield chunk
                return

            step = await self._select(state, ready)

            # Missing information pauses the task without replanning.
            if self._questions is not None:
                question = self._questions.check_missing_information(state, step)
                if question:
                    await self._emit("TASK_WAITING_FOR_INPUT", {"task_id": state.task_id, "question": question})
                    yield f"{QUESTION_MARKER} {question}"
                    return

            async for chunk in self._run_step(state, graph, step):
                yield chunk

    # ---------------------------------------------------------------- internals

    async def _select(self, state: TaskState, ready: list[TaskStep]) -> TaskStep:
        if len(ready) == 1 or self._decision_fabric is None:
            return ready[0]
        from newgen.decision.decision_request import DecisionKind, DecisionRequest

        ids = [s.step_id for s in ready]
        result = await self._decision_fabric.decide(DecisionRequest(
            kind=DecisionKind.NEXT_STEP,
            task_state=state,
            question="Which of the ready steps should run next?",
            choices={s.step_id: f"{s.type}: {s.inputs}" for s in ready},
            default=ids[0],
            context={"ready_steps": ids},
        ))
        return next((s for s in ready if s.step_id == result.decision), ready[0])

    async def _run_step(self, state: TaskState, graph: TaskGraph, step: TaskStep) -> AsyncGenerator[str, None]:
        step.update_status(StepStatus.EXECUTING)
        state.current_step_id = step.step_id
        state.update_status(TaskStatus.EXECUTING)
        logger.info("Executing step %s (%s)", step.step_id[:8], step.type)

        outcome: StepOutcome
        try:
            produced = self._execute(step)
            if inspect.isawaitable(produced):
                produced = await produced
            if hasattr(produced, "__aiter__"):
                collected = []
                async for chunk in produced:  # streamed text goes straight to the user
                    collected.append(chunk)
                    yield chunk
                step.metadata["streamed"] = True
                outcome = StepOutcome(result="".join(collected), success=True)
            elif isinstance(produced, StepOutcome):
                outcome = produced
            else:
                outcome = StepOutcome(result="" if produced is None else str(produced), success=True)
        except Exception as e:
            outcome = StepOutcome(result="", success=False, error=str(e) or type(e).__name__)

        if outcome.success is False:
            step.execution_result = outcome.result
            await self._emit("STEP_FAILED", {"task_id": state.task_id, "step": step.type, "error": outcome.error})
            async for chunk in self._recover(state, graph, step, outcome.error):
                yield chunk
            return

        step.execution_result = outcome.result
        step.verification_result = "verified" if outcome.success else "unverified"
        state.outputs[step.step_id] = outcome.result
        graph.mark_completed(step.step_id)
        await self._emit("STEP_COMPLETED", {"task_id": state.task_id, "step": step.type})

    async def _recover(self, state: TaskState, graph: TaskGraph, step: TaskStep, error: str) -> AsyncGenerator[str, None]:
        await self._emit("RECOVERY_STARTED", {"task_id": state.task_id, "step": step.type, "error": error})
        if self._recovery is None:
            graph.mark_failed(step.step_id, error)
            state.error = error
            state.update_status(TaskStatus.FAILED)
        else:
            await self._recovery.handle_step_failure(state, graph, step, error)

        if state.status == TaskStatus.REPLANNING:
            yield f"{REPLAN_MARKER} Step '{step.type}' failed: {error}\n{self._summary(graph)}"
        elif state.status == TaskStatus.WAITING_FOR_USER and state.pending_question:
            yield f"{QUESTION_MARKER} {state.pending_question.question}"
        elif state.status == TaskStatus.FAILED:
            yield f"<speak>I couldn't finish that.</speak>\n\n{state.error or error}"
        # READY means retry: the loop picks the step up again.

    async def _finish(self, state: TaskState, graph: TaskGraph) -> AsyncGenerator[str, None]:
        if not graph.is_all_complete():
            failed = graph.get_failed_steps()
            state.error = state.error or (failed[0].error if failed else "Some steps could never run.")
            state.update_status(TaskStatus.FAILED)
            logger.error("Task cannot continue: %s", state.error)
            yield f"<speak>I couldn't finish that.</speak>\n\n{state.error}"
            return

        if await self._goal_not_met(state, graph):
            state.update_status(TaskStatus.REPLANNING)
            yield f"{REPLAN_MARKER} The results don't show the goal was achieved.\n{self._summary(graph)}"
            return

        state.update_status(TaskStatus.COMPLETED)
        streamed = any(s.metadata.get("streamed") for s in graph.steps.values())
        summary = self._summary(graph)
        state.final_result = summary
        if not streamed and summary:
            yield f"<speak>Done.</speak>\n\n{summary}"

    async def _goal_not_met(self, state: TaskState, graph: TaskGraph) -> bool:
        """Ask the fabric whether the goal was met. Only a confident "no" replans."""
        if self._decision_fabric is None or state.replan_count >= self._max_replans:
            return False
        from newgen.decision.decision_request import DecisionKind, DecisionRequest

        outcomes = [
            {
                "type": s.type,
                "ok": True if s.verification_result == "verified" else None,
                "result": (s.execution_result or "")[:300],
            }
            for s in graph.steps.values()
        ]
        result = await self._decision_fabric.decide(DecisionRequest(
            kind=DecisionKind.COMPLETION,
            task_state=state,
            question="Do these step results show that the user's goal was achieved?",
            choices=COMPLETION_CHOICES,
            default="yes",
            required_confidence=COMPLETION_NO_CONFIDENCE,
            context={"step_outcomes": outcomes},
        ))
        return result.decision == "no" and not result.undecided

    @staticmethod
    def _summary(graph: TaskGraph) -> str:
        lines = []
        for step in graph.steps.values():
            if step.type == "respond" or not step.execution_result:
                continue
            short = step.metadata.get("summary")
            if short:  # human summary set by the executor, e.g. "Created notes.txt"
                lines.append(str(short))
                continue
            text = str(step.execution_result).strip()
            if len(text) > 300:
                text = text[:297] + "..."
            lines.append(f"[{step.type}]: {text}")
        summary = "\n".join(lines)
        return summary if len(summary) <= 1000 else summary[:997] + "..."

    async def _emit(self, event_name: str, data: dict[str, Any]) -> None:
        if self._event_bus is None:
            return
        try:
            from newgen.events.event_bus import Event, EventType

            await self._event_bus.publish(Event(type=EventType[event_name], data=data))
        except Exception as e:
            logger.debug("Failed to publish %s: %s", event_name, e)


async def collect(chunks: AsyncIterator[str]) -> str:
    """Join a chunk stream into one string (handy for tests and the CLI)."""
    return "".join([c async for c in chunks])
