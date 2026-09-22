"""Risk tier definitions and classification (TRD §3.5).

Risk tiers:
    LOW:      Auto-execute (read file, screenshot, web search)
    MEDIUM:   Auto-execute + logged + undo available (write file, send message)
    HIGH:     Explicit user confirmation required (delete files, change settings)
    CRITICAL: Hard block — no agentic path (expose credentials, irreversible)
"""

from __future__ import annotations

import logging

from newgen.core.contracts import RiskTier, ToolDescriptor

logger = logging.getLogger(__name__)


def requires_confirmation(risk_tier: RiskTier) -> bool:
    """Check if a risk tier requires explicit user confirmation.

    Returns True for HIGH (confirmation required) and CRITICAL (hard block).
    """
    return risk_tier in (RiskTier.HIGH, RiskTier.CRITICAL)


def is_blocked(risk_tier: RiskTier) -> bool:
    """Check if a risk tier is a hard block (no agentic path).

    CRITICAL actions cannot be executed through any agentic path.
    """
    return risk_tier == RiskTier.CRITICAL


def is_auto_execute(risk_tier: RiskTier) -> bool:
    """Check if a risk tier allows automatic execution."""
    return risk_tier in (RiskTier.LOW, RiskTier.MEDIUM)


def needs_undo_tracking(risk_tier: RiskTier) -> bool:
    """Check if actions at this tier need undo/rollback tracking.

    MEDIUM actions auto-execute but must be logged with undo available.
    """
    return risk_tier == RiskTier.MEDIUM


def classify_tool_risk(tool: ToolDescriptor) -> RiskTier:
    """Return the risk tier for a given tool descriptor.

    Currently uses the tool's declared risk_tier directly. In Phase 3,
    this will be replaced by a weighted risk scorer that considers
    context, history, and additional factors.
    """
    return tool.risk_tier


# Default tool risk classifications for Phase 0 built-in tools
DEFAULT_TOOL_RISKS: dict[str, RiskTier] = {
    # Screen perception (Phase 0) — all LOW
    "screen.capture": RiskTier.LOW,
    "screen.read_accessibility": RiskTier.LOW,
    "screen.ocr": RiskTier.LOW,
    "screen.query_vision": RiskTier.LOW,  # Read-only, but cost_tier is HIGH

    # Screen actions (Phase 0) — LOW to MEDIUM
    "app.launch": RiskTier.LOW,
    "screen.click": RiskTier.MEDIUM,
    "screen.type": RiskTier.MEDIUM,
    "screen.scroll": RiskTier.LOW,

    # System commands
    "system.quit": RiskTier.LOW,
    "system.status": RiskTier.LOW,

    # Dangerous actions that may appear in plans — HIGH/CRITICAL
    "files.delete": RiskTier.HIGH,
    "system.settings_change": RiskTier.HIGH,
    "system.install_package": RiskTier.MEDIUM,
    "credentials.expose": RiskTier.CRITICAL,
}
