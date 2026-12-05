"""Shared fixtures: kernels that never touch ~/.newgen, the network or real tools."""

from __future__ import annotations

import os
from typing import Any

import pytest

# One Qt application for the whole session. If a module-scoped QApplication is
# garbage-collected, Qt's animation timer keeps a driver bound to the dead event
# dispatcher and every later QPropertyAnimation stalls.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["NEWGEN_NO_KEYRING"] = "1"  # never read API keys saved by a real setup
try:
    import sys as _sys

    from PyQt6.QtCore import QtMsgType, qInstallMessageHandler
    from PyQt6.QtWidgets import QApplication as _QApplication

    def _qt_messages(mode: Any, context: Any, message: str) -> None:
        # Surface Qt warnings/fatals in the test output (on Windows they can vanish)
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            _sys.__stderr__.write(f"[Qt {mode.name}] {message}\n")
            _sys.__stderr__.flush()

    qInstallMessageHandler(_qt_messages)
    _QT_APP = _QApplication.instance() or _QApplication([])
except Exception:  # Qt not installed: UI tests skip themselves
    _QT_APP = None


@pytest.fixture(scope="session")
def qapp() -> Any:
    return _QT_APP

from newgen.core.kernel import AgentKernel
from newgen.memory.memory_manager import MemoryManager
from newgen.security.audit_log import AuditLog
from newgen.security.policy_gate import PolicyGate


class FakeLLM:
    """Scriptable stand-in for an LLM provider."""

    def __init__(
        self,
        name: str = "fake-cloud",
        intent: dict[str, Any] | None = None,
        plans: list[dict[str, Any]] | None = None,
        reply: str = "<speak>Hello there.</speak>",
    ) -> None:
        self._name = name
        self.intent = intent or {"intent_category": "information_query", "confidence": 0.95, "escalate": False}
        self.plans = list(plans or [])
        self.reply = reply
        self.plan_calls: list[dict[str, Any]] = []
        self.generated: list[str] = []

    def get_name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return True

    async def classify(self, text: str) -> dict[str, Any]:
        return dict(self.intent)

    async def plan(self, task: str, context: dict[str, Any]) -> dict[str, Any]:
        self.plan_calls.append(dict(context))
        if self.plans:
            return self.plans.pop(0)
        return {"steps": [{"action": "respond", "target": task}]}

    async def generate(self, prompt: str) -> str:
        self.generated.append(prompt)
        return self.reply

    async def generate_stream(self, prompt: str):
        self.generated.append(prompt)
        for word in self.reply.split(" "):
            yield word + " "


@pytest.fixture
def make_kernel(tmp_path, monkeypatch):
    """Build an isolated kernel. Jev is disabled unless a test provides a client."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_API_KEY_FALLBACK", raising=False)

    def _make(llm: Any = None, confirm: Any = None) -> AgentKernel:
        sandbox = tmp_path / "sandbox"
        kernel = AgentKernel(
            policy_gate=PolicyGate(sandbox_dir=sandbox),
            audit_log=AuditLog(db_path=tmp_path / "audit.db"),
            memory_manager=MemoryManager(db_dir=str(tmp_path)),
        )
        kernel._routines_path = tmp_path / "routines.json"  # keep routines out of ~/.newgen
        kernel._reminders_path = tmp_path / "reminders.json"  # and reminders
        kernel._semantic_memory_path = tmp_path / "memories.db"  # and long-term memory
        kernel.initialize()
        # Keep backups/trash inside the temp dir too
        fx = getattr(kernel, "_file_executor", None)
        if fx is not None:
            fx.backup_dir = tmp_path / "backups"
            if hasattr(fx, "trash_dir"):
                fx.trash_dir = tmp_path / "trash"
        if llm is not None:
            kernel.configure_providers(llm_provider=llm)
        if confirm is not None:
            kernel.set_confirmation_callback(confirm)
        return kernel

    return _make


@pytest.fixture
def kernel(make_kernel):
    return make_kernel()
