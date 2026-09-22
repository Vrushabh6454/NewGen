"""Tests for verifier — postcondition verification."""

from newgen.core.contracts import PlanStep
from newgen.core.verifier import Verifier


class TestVerifier:
    def setup_method(self):
        self.verifier = Verifier(max_retries=1)

    def test_no_postcondition_assumes_success(self):
        step = PlanStep(step=1, action="screen.scroll", target="down")
        obs = self.verifier.verify(step, {}, {})
        assert obs.success is True

    def test_app_launch_postcondition_met(self):
        step = PlanStep(
            step=1,
            action="app.launch",
            target="Chrome",
            expect="app.is_running(Chrome) == True",
        )
        obs = self.verifier.verify(
            step,
            before_state={},
            after_state={"app_launched": "Chrome"},
        )
        assert obs.success is True

    def test_app_launch_postcondition_failed(self):
        step = PlanStep(
            step=1,
            action="app.launch",
            target="Chrome",
            expect="app.is_running(Chrome) == True",
        )
        obs = self.verifier.verify(
            step,
            before_state={},
            after_state={},
        )
        assert obs.success is False

    def test_equality_postcondition(self):
        step = PlanStep(
            step=1,
            action="verify",
            expect="playback_state == playing",
        )
        obs = self.verifier.verify(
            step,
            before_state={"playback_state": "stopped"},
            after_state={"playback_state": "playing"},
        )
        assert obs.success is True

    def test_retry_allowed_once(self):
        assert self.verifier.should_retry(0) is True
        assert self.verifier.should_retry(1) is False

    def test_no_retry_after_max(self):
        verifier = Verifier(max_retries=0)
        assert verifier.should_retry(0) is False
