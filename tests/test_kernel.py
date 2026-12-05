"""Tests for Agent Kernel — task lifecycle and routing."""

import pytest


class TestKernelDeterministicPath:
    """Test the deterministic fast path — no model call needed."""

    @pytest.mark.asyncio
    async def test_help_command(self, kernel):
        result = await kernel.process("help")
        assert "NewGen commands" in result
        assert "open" in result.lower()

    @pytest.mark.asyncio
    async def test_status_command(self, kernel):
        result = await kernel.process("status")
        assert "NewGen Status" in result

    @pytest.mark.asyncio
    async def test_exit_command(self, kernel):
        result = await kernel.process("quit")
        assert result == "__EXIT__"

    @pytest.mark.asyncio
    async def test_exit_alt(self, kernel):
        result = await kernel.process("exit")
        assert result == "__EXIT__"

    @pytest.mark.asyncio
    async def test_open_app_empty(self, kernel):
        result = await kernel.process("open ")
        assert "specify" in result.lower()

    @pytest.mark.asyncio
    async def test_heuristic_classification(self, kernel):
        """Without an LLM provider, the kernel uses heuristic classification."""
        result = await kernel.process("what's on my screen")
        # Should attempt perception, may fail in test env but shouldn't crash
        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_no_llm_reply_explains_setup(self, kernel):
        result = await kernel.process("tell me a joke")
        assert "No language model is configured" in result
