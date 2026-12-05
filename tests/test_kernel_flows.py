"""End-to-end kernel flows with a scripted LLM (no network, isolated sandbox)."""

from __future__ import annotations

from pathlib import Path

import pytest

from newgen.core.contracts import RiskTier, TaskStatus, ToolDescriptor
from newgen.security.policy_gate import PolicyDecision, PolicyGate
from tests.conftest import FakeLLM

ACTION = {"intent_category": "computer_action", "confidence": 0.95, "escalate": False}


def last_task(kernel):
    return list(kernel._tasks.values())[-1]


class TestConversation:
    @pytest.mark.asyncio
    async def test_plain_reply_does_not_report_failure(self, make_kernel):
        kernel = make_kernel(llm=FakeLLM(reply="<speak>Hi! How can I help?</speak>"))
        out = await kernel.process("hi")
        assert "How can I help" in out
        assert "failed" not in out.lower()
        assert last_task(kernel).status == TaskStatus.COMPLETED


class TestFileFlows:
    @pytest.mark.asyncio
    async def test_write_in_sandbox_needs_no_confirmation(self, make_kernel, tmp_path):
        llm = FakeLLM(intent=ACTION, plans=[{"steps": [
            {"action": "file.write", "target": "hello.txt", "value": "hello world"},
        ]}])
        kernel = make_kernel(llm=llm)
        out = await kernel.process("create hello.txt in the sandbox")
        written = tmp_path / "sandbox" / "hello.txt"
        assert written.read_text() == "hello world"
        assert "Created hello.txt" in out  # short human summary; details live in the file card
        assert last_task(kernel).status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_missing_filename_asks_then_resumes(self, make_kernel, tmp_path):
        llm = FakeLLM(intent=ACTION, plans=[{"steps": [
            {"action": "file.write", "target": "", "value": "shopping list"},
        ]}])
        kernel = make_kernel(llm=llm)

        out = await kernel.process("make me a file with my shopping list")
        assert out.startswith("[QUESTION]")
        assert kernel.has_pending_question

        out = await kernel.process("list.txt")
        assert (tmp_path / "sandbox" / "list.txt").read_text() == "shopping list"
        assert not kernel.has_pending_question
        assert len(llm.plan_calls) == 1  # resumed, not replanned

    @pytest.mark.asyncio
    async def test_write_outside_sandbox_asks_for_confirmation(self, make_kernel, tmp_path):
        outside = tmp_path / "outside" / "x.txt"
        asked = []

        async def deny(action, target):
            asked.append((action, target))
            return False

        llm = FakeLLM(intent=ACTION, plans=[{"steps": [
            {"action": "file.write", "target": str(outside), "value": "x"},
        ]}])
        kernel = make_kernel(llm=llm, confirm=deny)
        await kernel.process("write x.txt outside")
        assert asked and asked[0][0] == "file.write"
        assert not outside.exists()
        assert last_task(kernel).status == TaskStatus.FAILED

    @pytest.mark.asyncio
    async def test_cancel_drops_pending_question(self, make_kernel):
        llm = FakeLLM(intent=ACTION, plans=[{"steps": [{"action": "file.write", "target": "", "value": "x"}]}])
        kernel = make_kernel(llm=llm)
        await kernel.process("make a file")
        out = await kernel.process("never mind")
        assert "dropped" in out
        assert not kernel.has_pending_question


class TestRiskyActions:
    @pytest.mark.asyncio
    async def test_terminal_refused_without_confirmation_prompt(self, make_kernel, monkeypatch):
        ran = []
        llm = FakeLLM(intent=ACTION, plans=[{"steps": [{"action": "terminal.run", "target": "echo hi"}]}])
        kernel = make_kernel(llm=llm)
        monkeypatch.setattr(kernel._terminal_executor, "run", lambda cmd: ran.append(cmd))
        out = await kernel.process("run echo hi")
        assert ran == []
        assert "confirmation" in out
        assert last_task(kernel).status == TaskStatus.FAILED

    @pytest.mark.asyncio
    async def test_terminal_runs_after_user_confirms(self, make_kernel):
        async def allow(action, target):
            return True

        llm = FakeLLM(intent=ACTION, plans=[{"steps": [{"action": "terminal.run", "target": "echo newgen-ok"}]}])
        kernel = make_kernel(llm=llm, confirm=allow)
        out = await kernel.process("run echo")
        assert "newgen-ok" in out
        assert last_task(kernel).status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_unknown_tool_replans_then_succeeds(self, make_kernel):
        llm = FakeLLM(intent=ACTION, plans=[
            {"steps": [{"action": "email.send", "target": "bob"}]},
            {"steps": [{"action": "respond", "target": "I can't send email yet."}]},
        ], reply="<speak>I can't send email yet.</speak>")
        kernel = make_kernel(llm=llm)
        out = await kernel.process("email bob")
        assert len(llm.plan_calls) == 2
        assert "previous_result" in llm.plan_calls[1]
        assert "email" in out.lower()


class TestPlanning:
    @pytest.mark.asyncio
    async def test_reply_only_local_plan_escalates_to_cloud_planner(self, make_kernel, tmp_path):
        local = FakeLLM(name="local-fake", intent=ACTION,
                        plans=[{"steps": [{"action": "respond", "target": "x"}]}])
        cloud = FakeLLM(name="cloud-fake", intent=ACTION,
                        plans=[{"steps": [{"action": "file.write", "target": "a.txt", "value": "A"}]}])
        kernel = make_kernel(llm=cloud)
        kernel.configure_providers(fallback_llm=local)
        await kernel.process("create a.txt containing A")
        assert len(local.plan_calls) == 1 and len(cloud.plan_calls) == 1
        assert (tmp_path / "sandbox" / "a.txt").read_text() == "A"

    @pytest.mark.asyncio
    async def test_reply_knows_no_action_was_taken(self, make_kernel):
        llm = FakeLLM(intent=ACTION, plans=[{"steps": [{"action": "respond", "target": "make a file"}]}])
        kernel = make_kernel(llm=llm)
        await kernel.process("make a file")
        assert "Actions taken for this request: none." in llm.generated[-1]

    @pytest.mark.asyncio
    async def test_reply_sees_tool_results(self, make_kernel, tmp_path):
        (tmp_path / "sandbox").mkdir(exist_ok=True)
        (tmp_path / "sandbox" / "notes.txt").write_text("secret plan: ship friday")
        llm = FakeLLM(intent=ACTION, plans=[{"steps": [
            {"action": "file.read", "target": "notes.txt"},
            {"action": "respond", "target": "Summarize the notes"},
        ]}])
        kernel = make_kernel(llm=llm)
        await kernel.process("summarize notes.txt")
        assert "ship friday" in llm.generated[-1]


class TestToolAdapters:
    @pytest.mark.asyncio
    async def test_screen_tools_receive_their_arguments(self, make_kernel, monkeypatch):
        from newgen.executor.screen_actions import ActionResult

        kernel = make_kernel()
        launched = []

        def fake_launch(name):
            launched.append(name)
            return ActionResult(success=True, action="app.launch", target=name, message=f"Launched {name}")

        monkeypatch.setattr(kernel._screen_executor, "launch_app", fake_launch)
        result = await kernel._tool_registry.execute("app.launch", target="Notepad", value="")
        assert launched == ["Notepad"] and result == "Launched Notepad"

    @pytest.mark.asyncio
    async def test_failed_tool_raises(self, make_kernel):
        from newgen.core.tool_registry import ToolError

        kernel = make_kernel()
        with pytest.raises(ToolError):
            await kernel._tool_registry.execute("file.read", target="does-not-exist.txt", value="")


class TestPolicySandbox:
    def test_write_inside_sandbox_allowed(self, tmp_path):
        gate = PolicyGate(sandbox_dir=tmp_path)
        tool = ToolDescriptor(name="file.write", risk_tier=RiskTier.MEDIUM)
        assert gate.check(tool, target=str(tmp_path / "a.txt")) == PolicyDecision.ALLOW
        assert gate.check(tool, target="relative.txt") == PolicyDecision.ALLOW

    def test_write_outside_sandbox_confirms(self, tmp_path):
        gate = PolicyGate(sandbox_dir=tmp_path / "sandbox")
        tool = ToolDescriptor(name="file.write", risk_tier=RiskTier.MEDIUM)
        assert gate.check(tool, target=str(Path.home() / "Desktop" / "a.txt")) == PolicyDecision.CONFIRM

    def test_critical_still_blocked_with_target(self, tmp_path):
        gate = PolicyGate(sandbox_dir=tmp_path)
        tool = ToolDescriptor(name="file.write", risk_tier=RiskTier.CRITICAL)
        assert gate.check(tool, target="a.txt") == PolicyDecision.BLOCK


class TestCloudHealth:
    """Cloud is checked at startup and in the background, never per request."""

    class _FlakyCloud(FakeLLM):
        def __init__(self) -> None:
            super().__init__(name="cloud-fake", reply="<speak>from cloud</speak>")
            self.healthy = False
            self.pings = 0
            self.stream_calls = 0

        def ping(self) -> None:
            self.pings += 1
            if not self.healthy:
                raise RuntimeError("503 UNAVAILABLE high demand")

        async def generate_stream(self, prompt: str):
            self.stream_calls += 1
            if not self.healthy:
                raise RuntimeError("503 UNAVAILABLE high demand")
            async for chunk in super().generate_stream(prompt):
                yield chunk

    @pytest.mark.asyncio
    async def test_offline_at_startup_uses_local_without_calling_cloud(self, make_kernel):
        cloud = self._FlakyCloud()
        local = FakeLLM(name="local-fake", reply="<speak>from local</speak>")
        kernel = make_kernel(llm=cloud)
        kernel.configure_providers(fallback_llm=local)

        assert kernel.check_cloud_now() is False
        assert kernel.cloud_online is False
        out = await kernel.process("hello")
        assert "from local" in out
        assert cloud.stream_calls == 0  # requests don't probe the cloud

        cloud.healthy = True
        assert kernel.check_cloud_now() is True  # what the background thread does
        out = await kernel.process("hello again")
        assert "from cloud" in out
        kernel.shutdown()

    @pytest.mark.asyncio
    async def test_failure_mid_session_switches_to_local_without_retry(self, make_kernel):
        cloud = self._FlakyCloud()
        local = FakeLLM(name="local-fake", reply="<speak>from local</speak>")
        kernel = make_kernel(llm=cloud)
        kernel.configure_providers(fallback_llm=local)
        kernel.start_cloud_monitor = lambda *a, **k: None  # no real thread in tests

        out = await kernel.process("hello")
        assert "from local" in out
        assert cloud.stream_calls == 1  # failed once, no retry
        assert kernel.cloud_online is False
        await kernel.process("hello again")
        assert cloud.stream_calls == 1  # benched: not tried again

    def test_without_local_model_cloud_stays_in_use(self, make_kernel):
        cloud = self._FlakyCloud()
        kernel = make_kernel(llm=cloud)
        assert kernel.check_cloud_now() is False
        assert kernel.cloud_online is True  # nothing to switch to

    def test_monitor_rechecks_in_background(self, make_kernel):
        import time as _time

        cloud = self._FlakyCloud()
        kernel = make_kernel(llm=cloud)
        kernel.configure_providers(fallback_llm=FakeLLM(name="local-fake"))
        kernel.check_cloud_now()
        assert kernel.cloud_online is False
        kernel._cloud_monitor_stop.set()  # stop the auto-started 5-min monitor
        kernel._cloud_monitor.join(1)
        kernel._cloud_monitor_stop.clear()
        cloud.healthy = True
        kernel.start_cloud_monitor(interval_seconds=0.05)
        deadline = _time.time() + 2
        while not kernel.cloud_online and _time.time() < deadline:
            _time.sleep(0.02)
        assert kernel.cloud_online is True
        kernel.shutdown()
