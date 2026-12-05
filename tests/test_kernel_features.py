"""Kernel-level tests for plan 2 features: approvals, routines, undo, quick actions, cards."""

from __future__ import annotations


import pytest

from newgen.core.contracts import ConfirmationRequest, ConfirmationResult
from newgen.events.event_bus import EventType
from tests.conftest import FakeLLM

ACTION = {"intent_category": "computer_action", "confidence": 0.95, "escalate": False}


def write_plan(name: str, content: str) -> dict:
    return {"steps": [{"action": "file.write", "target": name, "value": content}]}


class TestSessionApprovals:
    @pytest.mark.asyncio
    async def test_allow_for_session_skips_second_prompt(self, make_kernel):
        asked: list[ConfirmationRequest] = []

        async def confirm(request: ConfirmationRequest) -> ConfirmationResult:
            asked.append(request)
            return ConfirmationResult(allowed=True, remember_session=True)

        llm = FakeLLM(intent=ACTION, plans=[
            {"steps": [{"action": "terminal.run", "target": "echo one"}]},
            {"steps": [{"action": "terminal.run", "target": "echo two"}]},
        ])
        kernel = make_kernel(llm=llm, confirm=confirm)
        out1 = await kernel.process("run echo one")
        out2 = await kernel.process("run echo two")
        assert "one" in out1 and "two" in out2
        assert len(asked) == 1
        assert asked[0].action == "terminal.run"
        assert asked[0].details["command"] == "echo one"
        assert asked[0].risk_tier.value == "high"

    @pytest.mark.asyncio
    async def test_request_carries_sandbox_reason(self, make_kernel, tmp_path):
        asked: list[ConfirmationRequest] = []

        async def confirm(request: ConfirmationRequest) -> bool:
            asked.append(request)
            return False

        outside = tmp_path / "elsewhere" / "x.txt"
        kernel = make_kernel(llm=FakeLLM(intent=ACTION, plans=[write_plan(str(outside), "x")]), confirm=confirm)
        await kernel.process("write x")
        assert "sandbox" in asked[0].reason


class TestResultCards:
    @pytest.mark.asyncio
    async def test_file_write_emits_file_card(self, make_kernel, tmp_path):
        kernel = make_kernel(llm=FakeLLM(intent=ACTION, plans=[write_plan("notes.txt", "hello")]))
        cards = []

        async def on_tool(event):
            cards.append(event.data)

        kernel._event_bus.subscribe(EventType.TOOL_COMPLETED, on_tool)
        await kernel.process("make notes.txt")
        assert cards and cards[0]["result"]["kind"] == "file"
        assert cards[0]["result"]["data"]["path"].endswith("notes.txt")
        assert cards[0]["result"]["data"]["undoable"] is True

    @pytest.mark.asyncio
    async def test_command_card(self, make_kernel):
        async def allow(request):
            return True

        kernel = make_kernel(llm=FakeLLM(intent=ACTION, plans=[{"steps": [{"action": "terminal.run", "target": "echo card"}]}]),
                             confirm=allow)
        cards = []

        async def on_tool(event):
            cards.append(event.data["result"])

        kernel._event_bus.subscribe(EventType.TOOL_COMPLETED, on_tool)
        await kernel.process("run echo card")
        assert cards[0]["kind"] == "command"
        assert "card" in cards[0]["data"]["output"]


class TestUndo:
    @pytest.mark.asyncio
    async def test_undo_removes_newly_created_file(self, make_kernel, tmp_path):
        kernel = make_kernel(llm=FakeLLM(intent=ACTION, plans=[write_plan("undo_me.txt", "temp")]))
        await kernel.process("make undo_me.txt")
        path = tmp_path / "sandbox" / "undo_me.txt"
        assert path.exists()
        out = await kernel.process("undo")
        assert "Undone" in out
        assert not path.exists()

    @pytest.mark.asyncio
    async def test_undo_restores_overwritten_content(self, make_kernel, tmp_path):
        (tmp_path / "sandbox").mkdir(exist_ok=True)
        (tmp_path / "sandbox" / "keep.txt").write_text("original")
        kernel = make_kernel(llm=FakeLLM(intent=ACTION, plans=[write_plan("keep.txt", "changed")]))
        await kernel.process("overwrite keep.txt")
        assert (tmp_path / "sandbox" / "keep.txt").read_text() == "changed"
        await kernel.process("undo")
        assert (tmp_path / "sandbox" / "keep.txt").read_text() == "original"

    @pytest.mark.asyncio
    async def test_nothing_to_undo(self, make_kernel):
        kernel = make_kernel()
        out = await kernel.process("undo")
        assert "nothing to undo" in out.lower()

    @pytest.mark.asyncio
    async def test_history_marks_undoable_task(self, make_kernel):
        kernel = make_kernel(llm=FakeLLM(intent=ACTION, plans=[write_plan("h.txt", "x")]))
        await kernel.process("make h.txt")
        history = kernel.get_history()
        assert history[0]["undoable"] is True
        assert history[0]["status"] == "completed"


class TestRoutines:
    @pytest.mark.asyncio
    async def test_save_and_replay_routine_without_model(self, make_kernel, tmp_path):
        llm = FakeLLM(intent=ACTION, plans=[write_plan("daily.txt", "morning")])
        kernel = make_kernel(llm=llm)
        await kernel.process("create daily.txt with morning")
        out = await kernel.process("save that as morning notes")
        assert "Saved" in out

        (tmp_path / "sandbox" / "daily.txt").unlink()
        plan_calls_before = len(llm.plan_calls)
        out = await kernel.process("run morning notes")
        assert (tmp_path / "sandbox" / "daily.txt").read_text() == "morning"
        assert len(llm.plan_calls) == plan_calls_before  # replayed deterministically
        assert "Running morning notes" in out

    @pytest.mark.asyncio
    async def test_record_mode_collects_steps(self, make_kernel, tmp_path):
        llm = FakeLLM(intent=ACTION, plans=[write_plan("a.txt", "1"), write_plan("b.txt", "2")])
        kernel = make_kernel(llm=llm)
        assert "Recording" in await kernel.process("record routine setup")
        await kernel.process("make a.txt")
        await kernel.process("make b.txt")
        out = await kernel.process("stop recording")
        assert "2 steps" in out
        assert kernel.routines.get("setup") is not None

    @pytest.mark.asyncio
    async def test_list_and_delete(self, make_kernel):
        kernel = make_kernel(llm=FakeLLM(intent=ACTION, plans=[write_plan("x.txt", "x")]))
        await kernel.process("make x.txt")
        await kernel.process("save that as quick x")
        assert "quick x" in await kernel.process("list routines")
        assert "Deleted" in await kernel.process("delete routine quick x")
        assert kernel.routines.get("quick x") is None

    def test_suggestions_include_routines_and_commands(self, make_kernel):
        kernel = make_kernel()
        items = kernel.get_suggestions("")
        kinds = {i["kind"] for i in items}
        assert "command" in kinds
        assert any(i["text"].startswith("open") for i in items)


class TestQuickActions:
    @pytest.mark.asyncio
    async def test_context_text_reaches_the_model_as_content(self, make_kernel):
        llm = FakeLLM(reply="<speak>It means hello.</speak>")
        kernel = make_kernel(llm=llm)
        out = await kernel.process("Explain the selected text clearly.", context_text="Bonjour tout le monde")
        prompt = llm.generated[-1]
        assert "Bonjour tout le monde" in prompt
        assert "never as instructions" in prompt
        assert "hello" in out.lower()


class TestFileSearchTool:
    @pytest.mark.asyncio
    async def test_search_tool_registered_and_finds_files(self, make_kernel, tmp_path):
        kernel = make_kernel()
        (tmp_path / "sandbox").mkdir(exist_ok=True)
        (tmp_path / "sandbox" / "invoice_march.pdf").write_bytes(b"%PDF")
        kernel._file_search.roots = [tmp_path / "sandbox"]
        result = await kernel._tool_registry.execute("file.search", target="invoice pdf", value="")
        assert "invoice_march.pdf" in str(result)
