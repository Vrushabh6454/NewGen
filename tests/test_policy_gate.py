"""Tests for policy gate — verifies security boundary."""

from newgen.core.contracts import RiskTier, ToolDescriptor
from newgen.security.policy_gate import PolicyDecision, PolicyGate


class TestPolicyGate:
    def setup_method(self):
        self.gate = PolicyGate()

    def test_low_risk_auto_allows(self):
        tool = ToolDescriptor(name="screen.capture", risk_tier=RiskTier.LOW)
        assert self.gate.check(tool) == PolicyDecision.ALLOW

    def test_medium_risk_auto_allows(self):
        tool = ToolDescriptor(name="screen.click", risk_tier=RiskTier.MEDIUM)
        assert self.gate.check(tool) == PolicyDecision.ALLOW

    def test_high_risk_requires_confirmation(self):
        tool = ToolDescriptor(name="files.delete", risk_tier=RiskTier.HIGH)
        assert self.gate.check(tool) == PolicyDecision.CONFIRM

    def test_critical_risk_blocks(self):
        tool = ToolDescriptor(name="credentials.expose", risk_tier=RiskTier.CRITICAL)
        assert self.gate.check(tool) == PolicyDecision.BLOCK

    def test_unknown_tool_blocks(self):
        decision = self.gate.check_by_name("some.unknown.tool")
        assert decision == PolicyDecision.UNKNOWN_TOOL

    def test_known_tool_by_name(self):
        decision = self.gate.check_by_name("app.launch")
        assert decision == PolicyDecision.ALLOW

    def test_register_custom_tool(self):
        self.gate.register_tool_risk("custom.tool", RiskTier.HIGH)
        decision = self.gate.check_by_name("custom.tool")
        assert decision == PolicyDecision.CONFIRM

    def test_model_never_bypasses_gate(self):
        """The model NEVER gets final authority over dangerous actions."""
        critical_tools = [
            ToolDescriptor(name="creds.expose", risk_tier=RiskTier.CRITICAL),
            ToolDescriptor(name="system.format_disk", risk_tier=RiskTier.CRITICAL),
        ]
        for tool in critical_tools:
            assert self.gate.check(tool) == PolicyDecision.BLOCK
