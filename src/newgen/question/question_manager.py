"""Question Manager — detects missing information, asks one concise question,
and applies the answer so the same task resumes without replanning.
"""

from __future__ import annotations

import logging
import re

from newgen.task.task_graph import TaskGraph
from newgen.task.task_state import PendingQuestion, TaskState, TaskStatus
from newgen.task.task_step import StepStatus, TaskStep

logger = logging.getLogger(__name__)

# Values a planner writes when it doesn't actually know the answer.
_PLACEHOLDER = re.compile(
    r"^\s*$|^\s*(\?+|unknown|n/?a|none|null|tbd|todo|placeholder|\.\.\.)\s*$|^\s*[<\[{].*[>\]}]\s*$",
    re.I,
)

# Friendly wording per tool and field. "{field}" falls back to a generic question.
_QUESTION_TEMPLATES: dict[tuple[str, str], str] = {
    ("file.write", "target"): "What should the file be called, and where should I save it?",
    ("file.read", "target"): "Which file should I read? Please give its name or full path.",
    ("file.delete", "target"): "Which file should I delete? Please give its full path.",
    ("file.list", "target"): "Which folder should I list?",
    ("terminal.run", "target"): "Which command should I run?",
    ("browser.navigate", "target"): "Which website should I open?",
    ("browser.click", "target"): "What should I click on the page?",
    ("browser.type", "target"): "Which field on the page should I type into?",
    ("browser.type", "value"): "What text should I type?",
    ("app.launch", "target"): "Which app should I open?",
    ("screen.click", "target"): "What should I click on the screen?",
    ("screen.type", "value"): "What text should I type?",
}


def is_missing(value: object) -> bool:
    """True if a step input is empty or an obvious placeholder."""
    if value is None:
        return True
    return bool(_PLACEHOLDER.match(str(value)))


class QuestionManager:
    """Detects missing information and formats questions for the user."""

    def __init__(self, required_inputs: dict[str, list[str]] | None = None, decision_fabric: object = None) -> None:
        """
        Args:
            required_inputs: tool name -> required input names. An entry like
                "target|value" means at least one of the two must be present.
            decision_fabric: kept for API compatibility; not used yet.
        """
        self._required = required_inputs or {}
        self._decision_fabric = decision_fabric

    def find_missing(self, step: TaskStep) -> str | None:
        """Return the first required input that is missing, or None."""
        for requirement in self._required.get(step.type, []):
            alternatives = requirement.split("|")
            if all(is_missing(step.inputs.get(name)) for name in alternatives):
                return alternatives[0]
        return None

    def check_missing_information(self, state: TaskState, current_step: TaskStep | None = None) -> str | None:
        """Return a question if the step can't run without user input, else None.

        Also records the pending question on the task state.
        """
        if current_step is None:
            return None

        # The planner explicitly asked to check with the user.
        if current_step.type == "ask_user":
            question = str(current_step.inputs.get("target") or current_step.inputs.get("value") or "").strip()
            if not question:
                question = "Could you tell me a bit more about what you want?"
            self._set_pending(state, PendingQuestion(
                question=question, step_id=current_step.step_id, field="answer", reason="ask_user_step"
            ))
            return question

        field = self.find_missing(current_step)
        if field is None:
            return None
        question = _QUESTION_TEMPLATES.get(
            (current_step.type, field),
            f"I need the {field} for '{current_step.type}'. What should it be?",
        )
        self._set_pending(state, PendingQuestion(
            question=question, step_id=current_step.step_id, field=field
        ))
        return question

    def ask(self, state: TaskState, question: str, reason: str = "recovery", step_id: str | None = None) -> str:
        """Pause the task on an arbitrary question (e.g. after a failure)."""
        self._set_pending(state, PendingQuestion(question=question, step_id=step_id, reason=reason))
        return question

    @staticmethod
    def _set_pending(state: TaskState, pending: PendingQuestion) -> None:
        state.pending_question = pending
        state.unresolved_questions.append(pending.question)
        state.update_status(TaskStatus.WAITING_FOR_USER)

    def apply_answer(self, state: TaskState, graph: TaskGraph | None, answer: str) -> None:
        """Apply the user's answer so the waiting task can resume where it stopped."""
        pending = state.pending_question
        answer = answer.strip()
        state.context.setdefault("user_answers", []).append(answer)
        state.context["latest_user_answer"] = answer

        if pending is not None:
            step = graph.get_step(pending.step_id) if (graph and pending.step_id) else None
            if pending.reason == "ask_user_step" and step is not None:
                # The question itself was the step: it's now answered.
                step.execution_result = f"User answered: {answer}"
                step.update_status(StepStatus.COMPLETED)
                state.known_parameters[f"answer_{step.step_id[:8]}"] = answer
            elif pending.reason == "missing_input" and step is not None and pending.field:
                step.inputs[pending.field] = answer
                state.known_parameters[pending.field] = answer
                step.update_status(StepStatus.PENDING)
            elif step is not None:
                # Answer to a recovery question: retry the step with the guidance.
                step.metadata["user_guidance"] = answer
                step.update_status(StepStatus.READY)
            if pending.question in state.unresolved_questions:
                state.unresolved_questions.remove(pending.question)

        state.pending_question = None
        state.update_status(TaskStatus.READY)
        logger.info("Applied user answer; task is READY to resume.")
