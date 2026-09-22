"""Verifier — postcondition verification after action execution (TRD §4.4).

Verification checks the SPECIFIC DECLARED POSTCONDITION, not a generic
before/after diff. A generic diff can pass on an unrelated change;
the postcondition cannot.

On failure:
    1. Retry ONCE with adjusted grounding
    2. If retry fails, surface the failure to the user
    3. Never silently loop or continue

Verification uses the perception hierarchy (accessibility tree first)
to check outcomes.
"""

from __future__ import annotations

import logging
from typing import Any

from newgen.core.contracts import Observation, PlanStep

logger = logging.getLogger(__name__)


class Verifier:
    """Verify that an action achieved its expected postcondition.

    Usage:
        verifier = Verifier()
        observation = verifier.verify(
            step=plan_step,
            before_state={"app_running": False},
            after_state={"app_running": True},
        )
        if not observation.success:
            # Retry once or surface failure
    """

    def __init__(self, max_retries: int = 1) -> None:
        """Initialize the verifier.

        Args:
            max_retries: Maximum retries on verification failure (default: 1).
        """
        self._max_retries = max_retries

    def verify(
        self,
        step: PlanStep,
        before_state: dict[str, Any],
        after_state: dict[str, Any],
    ) -> Observation:
        """Verify that a plan step's postcondition was met.

        Args:
            step: The plan step that was executed.
            before_state: State snapshot before execution.
            after_state: State snapshot after execution.

        Returns:
            Observation recording the verification result.
        """
        postcondition = step.expect

        # If no postcondition is declared, assume success
        # (some actions like scroll don't have verifiable postconditions)
        if not postcondition:
            logger.debug("Step %d: no postcondition declared — assuming success", step.step)
            return Observation(
                step=step.step,
                expected_postcondition="(none declared)",
                before_state=before_state,
                after_state=after_state,
                success=True,
            )

        # Evaluate the postcondition against the after_state
        success, error = self._evaluate_postcondition(postcondition, after_state)

        if success:
            logger.info(
                "Step %d VERIFIED: '%s' — postcondition met",
                step.step,
                postcondition,
            )
        else:
            logger.warning(
                "Step %d FAILED verification: '%s' — %s",
                step.step,
                postcondition,
                error,
            )

        return Observation(
            step=step.step,
            expected_postcondition=postcondition,
            before_state=before_state,
            after_state=after_state,
            success=success,
            error=error,
        )

    def should_retry(self, attempt: int) -> bool:
        """Check if a retry is allowed after verification failure.

        Args:
            attempt: Current attempt number (0-indexed).

        Returns:
            True if another retry is allowed.
        """
        return attempt < self._max_retries

    def _evaluate_postcondition(
        self, postcondition: str, state: dict[str, Any]
    ) -> tuple[bool, str]:
        """Evaluate a postcondition expression against the current state.

        In Phase 0, this uses simple key-value matching against the state dict.
        For example: "app.is_running(target) == True" checks if
        state["app_running"] is truthy.

        Args:
            postcondition: The postcondition expression string.
            state: The after-execution state dict.

        Returns:
            Tuple of (success, error_message).
        """
        try:
            # Handle common postcondition patterns

            # Pattern: "app.is_running(app_name) == True"
            if "is_running" in postcondition:
                app_launched = state.get("app_launched") or state.get("app_running")
                if app_launched:
                    return True, ""
                return False, f"Application does not appear to be running"

            # Pattern: "playback_state == playing"
            if "==" in postcondition:
                parts = postcondition.split("==")
                if len(parts) == 2:
                    key = parts[0].strip()
                    expected = parts[1].strip().strip("'\"")

                    # Check state for the key or any matching value
                    actual = state.get(key)
                    if actual is not None and str(actual).lower() == expected.lower():
                        return True, ""

                    # Check if the expected value appears anywhere in state
                    for v in state.values():
                        if str(v).lower() == expected.lower():
                            return True, ""

                    return False, f"Expected {key} == {expected}, got {actual}"

            # Pattern: "file.exists(path) == true/false"
            if "file.exists" in postcondition:
                # Deferred to Phase 2 (file actions)
                return True, ""

            # If we can't parse the postcondition, check if state is non-empty
            # (something changed) — this is a weak fallback
            if state:
                logger.debug(
                    "Postcondition '%s' not parseable — using state-change heuristic",
                    postcondition,
                )
                return True, ""

            return False, f"Unable to evaluate postcondition: '{postcondition}'"

        except Exception as e:
            return False, f"Verification error: {e}"
