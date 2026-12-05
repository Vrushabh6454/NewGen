"""Verifier — postcondition verification after action execution (TRD §4.4).

Verification checks the SPECIFIC DECLARED POSTCONDITION, not a generic
before/after diff. A generic diff can pass on an unrelated change;
the postcondition cannot.

Three outcomes:
    success    the postcondition was checked and holds
    failure    the postcondition was checked and does not hold
    uncertain  the postcondition couldn't be checked (free-text expectations
               written by an LLM, for example). The task loop then asks the
               decision fabric instead of guessing.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from newgen.core.contracts import Observation, PlanStep

logger = logging.getLogger(__name__)

_FILE_EXISTS = re.compile(r"file\.exists\(\s*['\"]?(?P<path>[^)'\"]*)['\"]?\s*\)\s*(==\s*(?P<want>\w+))?", re.I)


class Verifier:
    """Verify that an action achieved its expected postcondition."""

    def __init__(self, max_retries: int = 1) -> None:
        self._max_retries = max_retries

    def verify(
        self,
        step: PlanStep,
        before_state: dict[str, Any],
        after_state: dict[str, Any],
    ) -> Observation:
        """Verify that a plan step's postcondition was met."""
        postcondition = step.expect

        if not postcondition:
            logger.debug("Step %d: no postcondition declared — assuming success", step.step)
            return Observation(
                step=step.step,
                expected_postcondition="(none declared)",
                before_state=before_state,
                after_state=after_state,
                success=True,
            )

        success, error = self._evaluate_postcondition(postcondition, after_state, step)
        uncertain = success is None
        if uncertain:
            logger.info("Step %d: postcondition '%s' can't be checked automatically", step.step, postcondition)
        elif success:
            logger.info("Step %d VERIFIED: '%s'", step.step, postcondition)
        else:
            logger.warning("Step %d FAILED verification: '%s' — %s", step.step, postcondition, error)

        return Observation(
            step=step.step,
            expected_postcondition=postcondition,
            before_state=before_state,
            after_state=after_state,
            success=uncertain or success is True,
            uncertain=uncertain,
            error=error,
        )

    def should_retry(self, attempt: int) -> bool:
        """Check if a retry is allowed after verification failure."""
        return attempt < self._max_retries

    def _evaluate_postcondition(
        self, postcondition: str, state: dict[str, Any], step: PlanStep | None = None
    ) -> tuple[bool | None, str]:
        """Return (True|False|None, error). None means "couldn't check"."""
        try:
            # "app.is_running(app) == True"
            if "is_running" in postcondition:
                if state.get("app_launched") or state.get("app_running"):
                    return True, ""
                return False, "Application does not appear to be running"

            # "file.exists(path) == true/false" — actually look at the disk
            match = _FILE_EXISTS.search(postcondition)
            if match:
                path = match.group("path").strip() or (step.target if step else "")
                path = state.get("resolved_path") or path
                if not path:
                    return None, ""
                want = (match.group("want") or "true").lower() != "false"
                exists = os.path.exists(os.path.expanduser(path))
                if exists == want:
                    return True, ""
                return False, f"Expected file.exists({path}) == {want}, got {exists}"

            # "key == value" checked against a key we actually have
            if "==" in postcondition:
                key, _, expected = postcondition.partition("==")
                key = key.strip()
                expected = expected.strip().strip("'\"")
                if key in state:
                    actual = state[key]
                    if str(actual).lower() == expected.lower():
                        return True, ""
                    return False, f"Expected {key} == {expected}, got {actual}"
                return None, ""

            return None, ""
        except Exception as e:
            return False, f"Verification error: {e}"
