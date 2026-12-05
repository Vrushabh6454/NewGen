"""Tests for the task layer: graph, resolver, orchestrator, questions and recovery."""

from __future__ import annotations

import pytest

from newgen.decision import DecisionFabric, RuleDecisionProvider
from newgen.question.question_manager import QuestionManager, is_missing
from newgen.recovery.recovery_manager import RecoveryManager
from newgen.task.dependency_resolver import DependencyResolver
from newgen.task.task_graph import TaskGraph
from newgen.task.task_orchestrator import (
    QUESTION_MARKER,
    REPLAN_MARKER,
    StepOutcome,
    TaskOrchestrator,
    collect,
)
from newgen.task.task_state import TaskState, TaskStatus
from newgen.task.task_step import StepStatus, TaskStep


def chain(*steps: TaskStep) -> TaskGraph:
    graph = TaskGraph()
    prev = None
    for s in steps:
        if prev:
            s.dependencies.append(prev)
        graph.add_step(s)
        prev = s.step_id
    return graph


def fabric() -> DecisionFabric:
    f = DecisionFabric()
    f.register_provider(RuleDecisionProvider())
    return f


def orchestrator(execute, questions=None, **kw) -> TaskOrchestrator:
    fab = fabric()
    return TaskOrchestrator(
        execute,
        decision_fabric=fab,
        question_manager=questions,
        recovery_manager=RecoveryManager(fab, question_manager=questions, max_step_retries=1, max_replans=2),
        **kw,
    )


class TestGraph:
    def test_retry_step_is_runnable_again(self):
        a = TaskStep(type="x")
        graph = chain(a)
        a.update_status(StepStatus.READY)  # what recovery does for a retry
        assert DependencyResolver.get_ready_steps(graph) == [a]

    def test_dependencies_gate_readiness(self):
        a, b = TaskStep(type="a"), TaskStep(type="b")
        graph = chain(a, b)
        assert DependencyResolver.get_ready_steps(graph) == [a]
        graph.mark_completed(a.step_id, "ok")
        assert DependencyResolver.get_ready_steps(graph) == [b]

    def test_cycle_rejected(self):
        a, b = TaskStep(type="a"), TaskStep(type="b")
        graph = chain(a, b)
        with pytest.raises(ValueError):
            graph.add_dependency(a.step_id, b.step_id)


class TestOrchestrator:
    @pytest.mark.asyncio
    async def test_chain_runs_in_order_and_completes(self):
        order = []

        async def execute(step):
            order.append(step.type)
            return StepOutcome(result=f"{step.type} done", success=True)

        state = TaskState(raw_input="three steps")
        graph = chain(TaskStep(type="s1"), TaskStep(type="s2"), TaskStep(type="s3"))
        out = await collect(orchestrator(execute).tick(state, graph))
        assert order == ["s1", "s2", "s3"]
        assert state.status == TaskStatus.COMPLETED
        assert "Task failed" not in out

    @pytest.mark.asyncio
    async def test_streamed_respond_step(self):
        async def stream():
            yield "Hello "
            yield "world"

        state = TaskState(raw_input="hi")
        out = await collect(orchestrator(lambda step: stream()).tick(state, chain(TaskStep(type="respond"))))
        assert out == "Hello world"
        assert state.status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_transient_failure_is_retried_once(self):
        attempts = {"n": 0}

        async def execute(step):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("Connection timed out")
            return "ok"

        state = TaskState(raw_input="flaky")
        await collect(orchestrator(execute).tick(state, chain(TaskStep(type="browser.navigate"))))
        assert attempts["n"] == 2
        assert state.status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_failed_result_triggers_recovery_not_success(self):
        async def execute(step):
            return StepOutcome(result="", success=False, error="Cancelled: user denied permission for 'x'.")

        state = TaskState(raw_input="denied")
        out = await collect(orchestrator(execute).tick(state, chain(TaskStep(type="terminal.run"))))
        assert state.status == TaskStatus.FAILED
        assert "couldn't finish" in out

    @pytest.mark.asyncio
    async def test_unknown_tool_asks_for_replan(self):
        async def execute(step):
            raise RuntimeError("Unknown tool: 'email.send'")

        state = TaskState(raw_input="email bob")
        out = await collect(orchestrator(execute).tick(state, chain(TaskStep(type="email.send"))))
        assert state.status == TaskStatus.REPLANNING
        assert out.startswith(REPLAN_MARKER)

    @pytest.mark.asyncio
    async def test_missing_input_pauses_then_resumes_same_task(self):
        ran = []

        async def execute(step):
            ran.append(dict(step.inputs))
            return "written"

        qm = QuestionManager(required_inputs={"file.write": ["target"]})
        orch = orchestrator(execute, questions=qm)
        state = TaskState(raw_input="create a file")
        step = TaskStep(type="file.write", inputs={"target": "", "value": "hi"})
        graph = chain(step)

        out = await collect(orch.tick(state, graph))
        assert out.startswith(QUESTION_MARKER)
        assert state.status == TaskStatus.WAITING_FOR_USER
        assert ran == []

        qm.apply_answer(state, graph, "notes.txt")
        await collect(orch.resume(state, graph))
        assert ran == [{"target": "notes.txt", "value": "hi"}]
        assert state.status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_ask_user_step(self):
        qm = QuestionManager()
        state = TaskState(raw_input="book a table")
        ask = TaskStep(type="ask_user", inputs={"target": "For how many people?"})
        graph = chain(ask)
        out = await collect(orchestrator(lambda s: None, questions=qm).tick(state, graph))
        assert "how many people" in out
        qm.apply_answer(state, graph, "four")
        assert ask.status == StepStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_cancel(self):
        state = TaskState(raw_input="x")
        orch = orchestrator(lambda s: None)
        orch.cancel(state)
        await collect(orch.tick(state, chain(TaskStep(type="a"))))
        assert state.status == TaskStatus.CANCELLED


class TestQuestions:
    @pytest.mark.parametrize("value", ["", "  ", None, "?", "unknown", "<path>", "[filename]", "TBD"])
    def test_placeholders_are_missing(self, value):
        assert is_missing(value)

    def test_either_input_satisfies(self):
        qm = QuestionManager(required_inputs={"screen.type": ["value|target"]})
        assert qm.find_missing(TaskStep(type="screen.type", inputs={"target": "hello", "value": ""})) is None
        assert qm.find_missing(TaskStep(type="screen.type", inputs={"target": "", "value": ""})) == "value"
