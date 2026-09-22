"""Tests for data contracts — validates all Pydantic models."""

from newgen.core.contracts import (
    AuditRecord,
    CostTier,
    Intent,
    IntentCategory,
    Observation,
    Plan,
    PlanStep,
    RiskTier,
    RouteDecision,
    TaskState,
    TaskStatus,
    ToolDescriptor,
    VisionQuery,
    VisionTrigger,
)


class TestIntent:
    def test_create_basic(self):
        intent = Intent(
            raw_input="open Chrome",
            intent_category=IntentCategory.COMPUTER_ACTION,
            confidence=0.95,
        )
        assert intent.raw_input == "open Chrome"
        assert intent.intent_category == IntentCategory.COMPUTER_ACTION
        assert intent.confidence == 0.95
        assert intent.escalate is False

    def test_escalation(self):
        intent = Intent(
            raw_input="find my project docs",
            intent_category=IntentCategory.UNKNOWN,
            confidence=0.3,
            escalate=True,
            reason="multi-step, requires planning",
        )
        assert intent.escalate is True
        assert intent.reason == "multi-step, requires planning"

    def test_confidence_bounds(self):
        intent = Intent(
            raw_input="test",
            intent_category=IntentCategory.UNKNOWN,
            confidence=0.0,
        )
        assert intent.confidence == 0.0

        intent2 = Intent(
            raw_input="test",
            intent_category=IntentCategory.UNKNOWN,
            confidence=1.0,
        )
        assert intent2.confidence == 1.0


class TestToolDescriptor:
    def test_low_risk_tool(self):
        tool = ToolDescriptor(
            name="screen.capture",
            risk_tier=RiskTier.LOW,
        )
        assert tool.risk_tier == RiskTier.LOW
        assert tool.requires_confirmation is False
        assert tool.reversible is False

    def test_reversible_tool(self):
        tool = ToolDescriptor(
            name="files.move",
            risk_tier=RiskTier.MEDIUM,
            requires_confirmation=True,
            inputs=["source_path", "dest_path"],
            expected_postcondition="file.exists(dest_path) == True",
            reversible=True,
            undo_action="files.move(dest_path, source_path)",
        )
        assert tool.reversible is True
        assert tool.undo_action == "files.move(dest_path, source_path)"


class TestPlan:
    def test_deterministic_plan(self):
        plan = Plan(
            steps=[PlanStep(step=1, action="app.launch", target="Chrome")],
            source=RouteDecision.DETERMINISTIC,
        )
        assert len(plan.steps) == 1
        assert plan.source == RouteDecision.DETERMINISTIC
        assert plan.task_id  # UUID should be auto-generated

    def test_multi_step_plan(self):
        plan = Plan(
            steps=[
                PlanStep(step=1, action="app.launch", target="Spotify"),
                PlanStep(step=2, action="screen.find", target="search bar"),
                PlanStep(step=3, action="screen.type", value="workout playlist"),
                PlanStep(step=4, action="screen.click", target="first result"),
                PlanStep(step=5, action="verify", expect="playback_state == playing"),
            ],
            source=RouteDecision.CLOUD,
        )
        assert len(plan.steps) == 5
        assert plan.steps[4].expect == "playback_state == playing"


class TestObservation:
    def test_success(self):
        obs = Observation(
            step=1,
            expected_postcondition="app.is_running(Chrome) == True",
            before_state={"app_running": False},
            after_state={"app_running": True},
            success=True,
        )
        assert obs.success is True

    def test_failure(self):
        obs = Observation(
            step=1,
            expected_postcondition="app.is_running(Chrome) == True",
            before_state={},
            after_state={},
            success=False,
            error="Application not found",
        )
        assert obs.success is False
        assert obs.error == "Application not found"


class TestTaskState:
    def test_lifecycle(self):
        task = TaskState(raw_input="open Chrome")
        assert task.status == TaskStatus.PENDING

        task.update_status(TaskStatus.RUNNING)
        assert task.status == TaskStatus.RUNNING

        task.update_status(TaskStatus.COMPLETED)
        assert task.status == TaskStatus.COMPLETED

    def test_uuid_generated(self):
        task1 = TaskState(raw_input="test 1")
        task2 = TaskState(raw_input="test 2")
        assert task1.id != task2.id


class TestVisionQuery:
    def test_cost_tier_always_high(self):
        query = VisionQuery(
            question="What app is open?",
            trigger=VisionTrigger.USER_QUERY,
        )
        assert query.cost_tier == CostTier.HIGH

    def test_with_frame_hash(self):
        query = VisionQuery(
            question="What's this?",
            frame_hash="abc123def456",
            trigger=VisionTrigger.USER_QUERY,
        )
        assert query.frame_hash == "abc123def456"


class TestAuditRecord:
    def test_create(self):
        record = AuditRecord(
            task_id="test-123",
            raw_input="open Chrome",
            intent_category=IntentCategory.COMPUTER_ACTION,
            route_decision=RouteDecision.DETERMINISTIC,
            success=True,
            latency_ms=150.5,
        )
        assert record.success is True
        assert record.tokens_used == 0  # Deterministic = no tokens
        assert record.cost_usd == 0.0
