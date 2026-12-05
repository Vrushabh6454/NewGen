"""Tests for cloud cost governance: CostGovernor, estimate_cost, VisionGateway caching,
and budget gating in the Gemini providers. No network."""

from __future__ import annotations

import io
import json
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from newgen.governance.cost_budget import (
    BudgetConfig,
    BudgetExceededError,
    CostGovernor,
    estimate_cost,
)
from newgen.perception.vision_gateway import VisionGateway
from newgen.providers.interfaces import VisionProvider

# ── helpers ────────────────────────────────────────────────────────────────


class Clock:
    def __init__(self, d: date) -> None:
        self.d = d

    def __call__(self) -> date:
        return self.d


def make_governor(tmp_path, clock: Clock | None = None, **limits: Any) -> CostGovernor:
    return CostGovernor(
        config=BudgetConfig(**limits),
        state_path=tmp_path / "cost_state.json",
        today_fn=clock,
    )


def png_bytes(color: tuple[int, int, int], pattern: bool = False) -> bytes:
    img = Image.new("RGB", (64, 64), color)
    if pattern:
        for x in range(32):
            for y in range(64):
                img.putpixel((x, y), (255 - color[0], 255 - color[1], 255 - color[2]))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeVisionProvider(VisionProvider):
    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str | None]] = []

    async def describe_screen(self, image_data: bytes, question: str | None = None) -> str:
        self.calls.append((image_data, question))
        return f"answer #{len(self.calls)} to {question}"

    async def find_element(self, image_data: bytes, element_description: str) -> dict[str, Any] | None:
        self.calls.append((image_data, element_description))
        return {"x": 1, "y": 2}

    async def answer_query(self, image_data: bytes, query: str) -> str:
        return await self.describe_screen(image_data, query)

    def get_name(self) -> str:
        return "fake-vision"

    def is_available(self) -> bool:
        return True


# ── CostGovernor ───────────────────────────────────────────────────────────


def test_allows_calls_within_budget(tmp_path):
    gov = make_governor(tmp_path)
    assert gov.can_make_call("text")
    assert gov.can_make_call("vision")


def test_daily_token_limit_blocks(tmp_path):
    gov = make_governor(tmp_path, daily_token_limit=1000)
    gov.record_usage(tokens=999, cost_usd=0.0)
    assert gov.can_make_call("text")
    gov.record_usage(tokens=1, cost_usd=0.0)
    assert not gov.can_make_call("text")
    assert not gov.can_make_call("vision")


def test_daily_cost_limit_blocks(tmp_path):
    gov = make_governor(tmp_path, daily_cost_limit_usd=0.10)
    gov.record_usage(tokens=10, cost_usd=0.10)
    assert not gov.can_make_call("text")


def test_monthly_limits_block(tmp_path):
    gov = make_governor(tmp_path, monthly_token_limit=500, monthly_cost_limit_usd=100.0)
    gov.record_usage(tokens=500)
    assert not gov.can_make_call("text")

    gov2 = CostGovernor(
        config=BudgetConfig(monthly_cost_limit_usd=0.5),
        state_path=tmp_path / "other.json",
    )
    gov2.record_usage(tokens=1, cost_usd=0.5)
    assert not gov2.can_make_call("text")


def test_vision_call_limit_only_blocks_vision(tmp_path):
    gov = make_governor(tmp_path, daily_vision_call_limit=2)
    gov.record_usage(tokens=10, call_type="vision")
    gov.record_usage(tokens=10, call_type="vision")
    assert not gov.can_make_call("vision")
    assert gov.can_make_call("text")


def test_audio_call_limit(tmp_path):
    gov = make_governor(tmp_path, daily_audio_call_limit=1)
    gov.record_usage(call_type="audio")
    assert not gov.can_make_call("audio")
    assert gov.can_make_call("text")


def test_daily_reset_keeps_monthly(tmp_path):
    clock = Clock(date(2026, 3, 10))
    gov = make_governor(tmp_path, clock, daily_token_limit=100, monthly_token_limit=1000)
    gov.record_usage(tokens=100, cost_usd=0.01, call_type="vision")
    assert not gov.can_make_call("text")

    clock.d = date(2026, 3, 11)
    assert gov.can_make_call("text")
    remaining = gov.get_remaining()
    assert remaining["daily_tokens_remaining"] == 100
    assert remaining["monthly_tokens_remaining"] == 900
    assert remaining["daily_vision_calls_remaining"] == BudgetConfig().daily_vision_call_limit


def test_monthly_reset(tmp_path):
    clock = Clock(date(2026, 3, 31))
    gov = make_governor(tmp_path, clock, monthly_token_limit=100)
    gov.record_usage(tokens=100)
    assert not gov.can_make_call("text")
    clock.d = date(2026, 4, 1)
    assert gov.can_make_call("text")
    assert gov.get_remaining()["monthly_tokens_remaining"] == 100


def test_persistence_roundtrip(tmp_path):
    clock = Clock(date(2026, 5, 5))
    state = tmp_path / "nested" / "cost_state.json"
    gov = CostGovernor(BudgetConfig(daily_token_limit=1000), state_path=state, today_fn=clock)
    gov.record_usage(tokens=600, cost_usd=0.25, call_type="vision")
    assert state.exists()
    data = json.loads(state.read_text(encoding="utf-8"))
    assert data["daily_tokens"] == 600
    assert data["daily_vision_calls"] == 1

    gov2 = CostGovernor(BudgetConfig(daily_token_limit=1000), state_path=state, today_fn=clock)
    remaining = gov2.get_remaining()
    assert remaining["daily_tokens_remaining"] == 400
    assert remaining["daily_cost_remaining_usd"] == pytest.approx(0.75)
    gov2.record_usage(tokens=400)
    assert not gov2.can_make_call("text")


def test_persisted_state_from_previous_day_is_reset(tmp_path):
    state = tmp_path / "cost_state.json"
    gov = CostGovernor(state_path=state, today_fn=Clock(date(2026, 5, 5)))
    gov.record_usage(tokens=600)
    gov2 = CostGovernor(state_path=state, today_fn=Clock(date(2026, 5, 6)))
    assert gov2.get_remaining()["daily_tokens_remaining"] == BudgetConfig().daily_token_limit
    assert gov2.get_remaining()["monthly_tokens_remaining"] == BudgetConfig().monthly_token_limit - 600


def test_corrupt_state_file_is_tolerated(tmp_path):
    state = tmp_path / "cost_state.json"
    state.write_text("{not json", encoding="utf-8")
    gov = CostGovernor(state_path=state)
    assert gov.can_make_call("text")


def test_from_settings(tmp_path):
    settings = SimpleNamespace(
        daily_token_limit=10,
        monthly_token_limit=20,
        daily_cost_limit_usd=0.5,
        monthly_cost_limit_usd=5.0,
        daily_vision_call_limit=3,
    )
    gov = CostGovernor.from_settings(settings, state_path=tmp_path / "s.json")
    assert gov.config.daily_token_limit == 10
    assert gov.config.monthly_token_limit == 20
    assert gov.config.daily_cost_limit_usd == 0.5
    assert gov.config.monthly_cost_limit_usd == 5.0
    assert gov.config.daily_vision_call_limit == 3


def test_from_real_settings(tmp_path):
    from newgen.config.settings import Settings

    s = Settings()
    gov = CostGovernor.from_settings(s, state_path=tmp_path / "s.json")
    assert gov.config.daily_token_limit == s.daily_token_limit
    assert gov.config.daily_vision_call_limit == s.daily_vision_call_limit


def test_usage_summary_is_string(tmp_path):
    gov = make_governor(tmp_path)
    gov.record_usage(tokens=1234, cost_usd=0.01)
    assert "1,234" in gov.get_usage_summary()


# ── estimate_cost ─────────────────────────────────────────────────────────


def test_estimate_cost_flash():
    assert estimate_cost("gemini-2.5-flash", 1_000_000, 0) == pytest.approx(0.30)
    assert estimate_cost("gemini-2.5-flash", 0, 1_000_000) == pytest.approx(2.50)


def test_estimate_cost_pro_more_expensive_than_flash():
    pro = estimate_cost("gemini-2.5-pro", 10_000, 2_000)
    flash = estimate_cost("gemini-2.5-flash", 10_000, 2_000)
    assert pro > flash > 0


def test_estimate_cost_lite_not_matched_as_flash():
    assert estimate_cost("gemini-2.5-flash-lite", 1_000_000, 0) == pytest.approx(0.10)


def test_estimate_cost_models_prefix_and_unknown():
    assert estimate_cost("models/gemini-2.5-pro", 1_000_000, 0) == pytest.approx(1.25)
    assert estimate_cost("some-unknown-model", 1000, 1000) == estimate_cost(
        "gemini-2.5-flash", 1000, 1000
    )
    assert estimate_cost("gemini-2.5-flash", 0, 0) == 0.0


# ── VisionGateway ──────────────────────────────────────────────────────────


async def test_same_image_same_question_hits_cache():
    provider = FakeVisionProvider()
    gw = VisionGateway(vision_provider=provider)
    img = png_bytes((10, 20, 30), pattern=True)

    r1 = await gw.query("What app is open?", image_data=img)
    r2 = await gw.query("  what app is OPEN ", image_data=img)
    assert r1 == r2
    assert len(provider.calls) == 1
    assert gw.call_count == 1
    assert gw.cache_size == 1


async def test_same_image_different_question_calls_again():
    provider = FakeVisionProvider()
    gw = VisionGateway(vision_provider=provider)
    img = png_bytes((10, 20, 30), pattern=True)

    r1 = await gw.query("What app is open?", image_data=img)
    r2 = await gw.query("What does the error say?", image_data=img)
    assert r1 != r2
    assert len(provider.calls) == 2
    # Both answers are now cached independently.
    assert await gw.query("What app is open?", image_data=img) == r1
    assert len(provider.calls) == 2


async def test_different_image_same_question_calls_again():
    provider = FakeVisionProvider()
    gw = VisionGateway(vision_provider=provider)
    await gw.query("What is this?", image_data=png_bytes((0, 0, 0), pattern=True))
    await gw.query("What is this?", image_data=png_bytes((200, 10, 10)))
    assert len(provider.calls) == 2


async def test_governor_over_budget_returns_none_without_call(tmp_path):
    provider = FakeVisionProvider()
    gov = make_governor(tmp_path, daily_vision_call_limit=0)
    gw = VisionGateway(vision_provider=provider, cost_governor=gov)

    assert await gw.query("What is this?", image_data=png_bytes((1, 2, 3))) is None
    assert await gw.find_element("OK button", image_data=png_bytes((1, 2, 3))) is None
    assert provider.calls == []


async def test_cache_hit_served_even_when_over_budget(tmp_path):
    provider = FakeVisionProvider()
    gov = make_governor(tmp_path, daily_vision_call_limit=1)
    gw = VisionGateway(vision_provider=provider, cost_governor=gov)
    img = png_bytes((5, 5, 5), pattern=True)

    first = await gw.query("q", image_data=img)
    gov.record_usage(call_type="vision")  # provider would normally record this
    assert not gov.can_make_call("vision")
    assert await gw.query("q", image_data=img) == first
    assert len(provider.calls) == 1


async def test_cache_evicts_lru():
    provider = FakeVisionProvider()
    gw = VisionGateway(vision_provider=provider, max_cache_entries=2)
    img = png_bytes((9, 9, 9), pattern=True)
    await gw.query("a", image_data=img)
    await gw.query("b", image_data=img)
    await gw.query("a", image_data=img)  # touch "a" → "b" is now LRU
    await gw.query("c", image_data=img)  # evicts "b"
    assert gw.cache_size == 2
    assert len(provider.calls) == 3
    await gw.query("a", image_data=img)
    assert len(provider.calls) == 3
    await gw.query("b", image_data=img)
    assert len(provider.calls) == 4


async def test_provider_budget_error_is_none_and_not_cached():
    class RefusingProvider(FakeVisionProvider):
        async def describe_screen(self, image_data, question=None):
            self.calls.append((image_data, question))
            raise BudgetExceededError("nope")

    provider = RefusingProvider()
    gw = VisionGateway(vision_provider=provider)
    assert await gw.query("q", image_data=png_bytes((1, 1, 1))) is None
    assert gw.cache_size == 0


async def test_no_image_returns_none():
    gw = VisionGateway(vision_provider=FakeVisionProvider())
    assert await gw.query("q") is None


# ── Gemini providers: budget gate + usage recording (fake client) ─────────


class _FakeModels:
    def __init__(self, usage: Any) -> None:
        self.usage = usage
        self.calls = 0

    async def generate_content(self, model: str, contents: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(text="  hello  ", usage_metadata=self.usage)

    async def generate_content_stream(self, model: str, contents: Any) -> Any:
        self.calls += 1
        usage = self.usage

        async def gen():
            yield SimpleNamespace(text="he", usage_metadata=None)
            yield SimpleNamespace(text="llo", usage_metadata=usage)

        return gen()


def _fake_client(usage: Any) -> Any:
    return SimpleNamespace(aio=SimpleNamespace(models=_FakeModels(usage)))


def _gemini_llm(gov: CostGovernor, usage: Any):
    from newgen.providers.gemini.llm import GeminiLLMProvider

    llm = GeminiLLMProvider(api_key="", model="gemini-2.5-flash", cost_governor=gov)
    llm._client = _fake_client(usage)
    llm._available = True
    return llm


async def test_gemini_llm_records_usage(tmp_path):
    gov = make_governor(tmp_path)
    usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=50, thoughts_token_count=None)
    llm = _gemini_llm(gov, usage)
    assert await llm.generate("hi") == "hello"
    remaining = gov.get_remaining()
    assert remaining["daily_tokens_remaining"] == BudgetConfig().daily_token_limit - 150
    assert remaining["daily_cost_remaining_usd"] == pytest.approx(
        BudgetConfig().daily_cost_limit_usd - estimate_cost("gemini-2.5-flash", 100, 50)
    )


async def test_gemini_llm_handles_missing_usage(tmp_path):
    gov = make_governor(tmp_path)
    llm = _gemini_llm(gov, None)
    assert await llm.reason("hi") == "hello"
    assert gov.get_remaining()["daily_tokens_remaining"] == BudgetConfig().daily_token_limit


async def test_gemini_llm_raises_when_over_budget(tmp_path):
    gov = make_governor(tmp_path, daily_token_limit=10)
    gov.record_usage(tokens=10)
    llm = _gemini_llm(gov, None)
    with pytest.raises(BudgetExceededError):
        await llm.generate("hi")
    with pytest.raises(BudgetExceededError):
        await llm.plan("do it", {})
    with pytest.raises(BudgetExceededError):
        await llm.classify("hi")
    with pytest.raises(BudgetExceededError):
        async for _ in llm.generate_stream("hi"):
            pass
    assert llm._client.aio.models.calls == 0


async def test_gemini_llm_stream_records_last_chunk_usage(tmp_path):
    gov = make_governor(tmp_path)
    usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=5)
    llm = _gemini_llm(gov, usage)
    chunks = [c async for c in llm.generate_stream("hi")]
    assert "".join(chunks) == "hello"
    assert gov.get_remaining()["daily_tokens_remaining"] == BudgetConfig().daily_token_limit - 15


async def test_gemini_vision_budget_and_async_client(tmp_path):
    from newgen.providers.gemini.vision import GeminiVisionProvider

    gov = make_governor(tmp_path, daily_vision_call_limit=1)
    vision = GeminiVisionProvider(api_key="", cost_governor=gov)
    vision._client = _fake_client(SimpleNamespace(prompt_token_count=258, candidates_token_count=20))
    vision._available = True

    img = png_bytes((1, 2, 3))
    assert await vision.describe_screen(img, "what?") == "hello"
    assert gov.get_remaining()["daily_vision_calls_remaining"] == 0
    with pytest.raises(BudgetExceededError):
        await vision.describe_screen(img, "what?")
    assert vision._client.aio.models.calls == 1
