"""Policy gate — sits between every model/tool-call decision and execution (TRD §3.5).

The model NEVER gets final authority over dangerous actions. This gate is a
hard interposition point, not a suggestion the model can override.

Present from Phase 0 in minimal form (allow/confirm/block across risk tiers).
Expands to full fabric (sandboxing, secrets vault, formal risk scoring) in Phase 3.
"""

from __future__ import annotations

import logging
from enum import Enum

from newgen.core.contracts import RiskTier, ToolDescriptor
from newgen.security.risk_tiers import (
    DEFAULT_TOOL_RISKS,
    is_auto_execute,
    is_blocked,
    requires_confirmation,
)

logger = logging.getLogger(__name__)


class PolicyDecision(str, Enum):
    """Result of a policy gate check."""

    ALLOW = "allow"              # Auto-execute (LOW, MEDIUM)
    CONFIRM = "confirm"          # Requires user confirmation (HIGH)
    BLOCK = "block"              # Hard block, no agentic path (CRITICAL)
    UNKNOWN_TOOL = "unknown_tool"  # Tool not in registry — block by default


class PolicyGate:
    """Minimal Phase 0 policy gate.

    Every tool call must pass through check() before execution.
    Unknown tools are blocked by default (fail-closed).

    Usage:
        gate = PolicyGate()
        decision = gate.check(tool_descriptor)

        if decision == PolicyDecision.ALLOW:
            execute(tool)
        elif decision == PolicyDecision.CONFIRM:
            if await get_user_confirmation():
                execute(tool)
        elif decision in (PolicyDecision.BLOCK, PolicyDecision.UNKNOWN_TOOL):
            reject(tool)
    """

    def __init__(self) -> None:
        self._tool_risks: dict[str, RiskTier] = dict(DEFAULT_TOOL_RISKS)
        self._confirmation_callback: ConfirmationCallback | None = None

    def check(self, tool: ToolDescriptor) -> PolicyDecision:
        """Check whether a tool action is allowed.

        Args:
            tool: The tool descriptor to evaluate.

        Returns:
            PolicyDecision indicating whether to allow, confirm, or block.
        """
        risk_tier = tool.risk_tier

        if is_blocked(risk_tier):
            logger.warning(
                "BLOCKED: Tool '%s' is risk tier CRITICAL — no agentic path",
                tool.name,
            )
            return PolicyDecision.BLOCK

        if requires_confirmation(risk_tier):
            logger.info(
                "CONFIRM: Tool '%s' is risk tier %s — requires user confirmation",
                tool.name,
                risk_tier.value,
            )
            return PolicyDecision.CONFIRM

        if is_auto_execute(risk_tier):
            logger.debug(
                "ALLOW: Tool '%s' is risk tier %s — auto-executing",
                tool.name,
                risk_tier.value,
            )
            return PolicyDecision.ALLOW

        # Unreachable if all tiers are covered, but fail-closed
        logger.warning("BLOCK: Unknown risk tier for tool '%s'", tool.name)
        return PolicyDecision.BLOCK

    def check_by_name(self, tool_name: str) -> PolicyDecision:
        """Check policy by tool name using default risk mappings.

        Args:
            tool_name: Dot-notation tool name (e.g., 'screen.click').

        Returns:
            PolicyDecision. Unknown tools are blocked (fail-closed).
        """
        risk_tier = self._tool_risks.get(tool_name)
        if risk_tier is None:
            logger.warning(
                "UNKNOWN_TOOL: '%s' not in registry — blocking by default",
                tool_name,
            )
            return PolicyDecision.UNKNOWN_TOOL

        tool = ToolDescriptor(name=tool_name, risk_tier=risk_tier)
        return self.check(tool)

    def register_tool_risk(self, tool_name: str, risk_tier: RiskTier) -> None:
        """Register or override a tool's risk classification.

        Args:
            tool_name: Dot-notation tool name.
            risk_tier: Risk tier to assign.
        """
        self._tool_risks[tool_name] = risk_tier
        logger.debug("Registered tool '%s' as risk tier %s", tool_name, risk_tier.value)

    def get_tool_risk(self, tool_name: str) -> RiskTier | None:
        """Look up the risk tier for a tool name.

        Returns None if the tool is not registered.
        """
        return self._tool_risks.get(tool_name)


# Type alias for confirmation callbacks
ConfirmationCallback = type(None)  # Placeholder — replaced with proper callback in Phase 0 UX
