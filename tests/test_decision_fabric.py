"""Tests for the Decision Fabric and its layers (rules, cache, Jev, generative)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from newgen.decision import (
    DecisionCacheProvider,
    DecisionFabric,
    DecisionKind,
    DecisionRequest,
    DecisionResult,
    GenerativeDecisionProvider,
    JevDecisionProvider,
    RuleDecisionProvider,
)
from newgen.task.task_state import TaskState

YES_NO = {"yes": None, "no": None}


class StaticProvider:
    def __init__(self, name, decision, confidence):
        self._name, self.decision, self.confidence, self.calls = name, decision, confidence, 0

    @property
    def name(self):
        return self._name

    async def evaluate(self, request):
        self.calls += 1
        return DecisionResult(provider_name=self._name, decision=self.decision, confidence=self.confidence)


def request(**kw):
    kw.setdefault("task_state", TaskState(raw_input="do a thing"))
    kw.setdefault("question", "Q?")
    kw.setdefault("choices", YES_NO)
    return DecisionRequest(**kw)


class TestFabric:
    @pytest.mark.asyncio
    async def test_undecided_returns_default_not_fail(self):
        fabric = DecisionFabric()
        result = await fabric.decide(request(default="yes"))
        assert result.undecided is True
        assert result.decision == "yes"
        assert result.decision != "fail"

    @pytest.mark.asyncio
    async def test_low_confidence_escalates_to_next_layer(self):
        fabric = DecisionFabric()
        weak = StaticProvider("weak", "no", 0.3)
        strong = StaticProvider("strong", "yes", 0.9)
        fabric.register_provider(weak)
        fabric.register_provider(strong)
        result = await fabric.decide(request())
        assert result.provider_name == "strong" and result.decision == "yes"

    @pytest.mark.asyncio
    async def test_answer_outside_choices_is_rejected(self):
        fabric = DecisionFabric()
        fabric.register_provider(StaticProvider("bad", "maybe", 1.0))
        result = await fabric.decide(request(default="no"))
        assert result.undecided and result.decision == "no"

    @pytest.mark.asyncio
    async def test_required_confidence_overrides_threshold(self):
        fabric = DecisionFabric()
        fabric.register_provider(StaticProvider("jev", "no", 0.6))
        result = await fabric.decide(request(required_confidence=0.75, default="yes"))
        assert result.decision == "yes" and result.undecided

    @pytest.mark.asyncio
    async def test_broken_provider_does_not_break_decision(self):
        class Broken:
            name = "broken"

            async def evaluate(self, request):
                raise RuntimeError("boom")

        fabric = DecisionFabric()
        fabric.register_provider(Broken())
        fabric.register_provider(StaticProvider("ok", "yes", 1.0))
        assert (await fabric.decide(request())).decision == "yes"

    @pytest.mark.asyncio
    async def test_traces_recorded(self):
        fabric = DecisionFabric()
        await fabric.decide(request(default="yes"))
        assert len(fabric.traces) == 1 and fabric.traces[0]["undecided"] is True


class TestCache:
    @pytest.mark.asyncio
    async def test_only_cacheable_requests_are_cached(self):
        cache = DecisionCacheProvider()
        source = StaticProvider("jev", "yes", 0.9)
        fabric = DecisionFabric()
        fabric.register_provider(cache)
        fabric.register_provider(source)

        await fabric.decide(request(cacheable=False))
        await fabric.decide(request(cacheable=False))
        assert source.calls == 2

        await fabric.decide(request(cacheable=True))
        hit = await fabric.decide(request(cacheable=True))
        assert source.calls == 3
        assert hit.provider_name == "L1_DecisionCache"

    @pytest.mark.asyncio
    async def test_state_change_is_a_miss(self):
        cache = DecisionCacheProvider()
        cache.record(request(cacheable=True, context={"a": 1}),
                     DecisionResult(provider_name="jev", decision="yes", confidence=0.9))
        assert await cache.evaluate(request(cacheable=True, context={"a": 2})) is None
        assert await cache.evaluate(request(cacheable=True, context={"a": 1})) is not None

    @pytest.mark.asyncio
    async def test_ttl_expiry(self):
        cache = DecisionCacheProvider(ttl_seconds=0.0)
        req = request(cacheable=True)
        cache.record(req, DecisionResult(provider_name="jev", decision="yes", confidence=0.9))
        assert await cache.evaluate(req) is None


class TestRules:
    rules = RuleDecisionProvider()

    @pytest.mark.asyncio
    async def test_completion_all_verified(self):
        r = await self.rules.evaluate(request(kind=DecisionKind.COMPLETION,
                                              context={"step_outcomes": [{"ok": True}, {"ok": True}]}))
        assert r.decision == "yes"

    @pytest.mark.asyncio
    async def test_completion_unverified_defers(self):
        r = await self.rules.evaluate(request(kind=DecisionKind.COMPLETION,
                                              context={"step_outcomes": [{"ok": True}, {"ok": None}]}))
        assert r is None

    @pytest.mark.asyncio
    async def test_recovery_never_works_around_denial(self):
        choices = {"retry": None, "replan": None, "ask_user": None, "abort": None}
        r = await self.rules.evaluate(request(kind=DecisionKind.RECOVERY, choices=choices,
                                              context={"error": "Cancelled: user denied permission for 'terminal.run'."}))
        assert r.decision == "abort" and r.confidence == 1.0

    @pytest.mark.asyncio
    async def test_recovery_retries_transient(self):
        choices = {"retry": None, "replan": None, "abort": None}
        r = await self.rules.evaluate(request(kind=DecisionKind.RECOVERY, choices=choices,
                                              context={"error": "Failed to navigate: Timeout 30000ms exceeded"}))
        assert r.decision == "retry"

    @pytest.mark.asyncio
    async def test_recovery_unknown_tool_replans(self):
        choices = {"replan": None, "abort": None}
        r = await self.rules.evaluate(request(kind=DecisionKind.RECOVERY, choices=choices,
                                              context={"error": "Unknown tool: 'email.send'"}))
        assert r.decision == "replan"

    @pytest.mark.asyncio
    async def test_routing_trusts_confident_classifier(self):
        r = await self.rules.evaluate(request(
            kind=DecisionKind.ROUTING, choices={"local": None, "cloud": None},
            context={"intent": {"confidence": 0.95, "escalate": False}, "router_route": "local"},
        ))
        assert r.decision == "local"


# ----------------------------------------------------------------------- Jev

class FakeJevClient:
    def __init__(self, key, answer="yes", confidence=0.8, error=None):
        self.key, self.answer, self.confidence, self.error = key, answer, confidence, error
        self.calls = []

    async def system_one(self, state, questions):
        self.calls.append((state, questions))
        if self.error is not None:
            raise self.error
        answers = {k: SimpleNamespace(choice=self.answer, confidence=self.confidence, probabilities={})
                   for k in questions}
        return SimpleNamespace(choices=answers, model="jev-test")


class TestJev:
    @pytest.mark.asyncio
    async def test_passes_explicit_choices(self):
        clients = []

        def factory(key):
            clients.append(FakeJevClient(key, answer="cloud"))
            return clients[-1]

        jev = JevDecisionProvider(api_key="k1", client_factory=factory)
        r = await jev.evaluate(request(question="local or cloud?", choices={"local": "small", "cloud": "big"}))
        assert r.decision == "cloud" and r.confidence == 0.8
        _, questions = clients[0].calls[0]
        assert set(questions["main"].criteria) == {"local", "cloud"}

    @pytest.mark.asyncio
    async def test_switches_to_backup_key_when_rejected(self, monkeypatch):
        import httpx
        from typesafe_sdk import TypeSafeAuthenticationError

        monkeypatch.setenv("TYPESAFE_API_KEY", "bad")
        monkeypatch.setenv("TYPESAFE_API_KEY_FALLBACK", "good")
        auth_error = TypeSafeAuthenticationError(401, {}, httpx.Headers({}), "invalid key")

        def factory(key):
            return FakeJevClient(key, error=auth_error if key == "bad" else None)

        jev = JevDecisionProvider(client_factory=factory)
        r = await jev.evaluate(request())
        assert r is not None and r.decision == "yes"
        assert jev._client.key == "good"

    @pytest.mark.asyncio
    async def test_batch_questions(self):
        jev = JevDecisionProvider(api_key="k", client_factory=lambda k: FakeJevClient(k, answer="yes"))
        r = await jev.evaluate(request(question=None, questions={"a": "A?", "b": "B?"}))
        assert r.decisions == {"a": "yes", "b": "yes"}

    @pytest.mark.asyncio
    async def test_no_key_means_no_answer(self, monkeypatch):
        monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
        monkeypatch.delenv("TYPESAFE_API_KEY_FALLBACK", raising=False)
        jev = JevDecisionProvider()
        assert jev.is_available() is False
        assert await jev.evaluate(request()) is None

    @pytest.mark.asyncio
    async def test_needs_two_choices(self):
        jev = JevDecisionProvider(api_key="k", client_factory=lambda k: FakeJevClient(k))
        assert await jev.evaluate(request(choices={"only": None})) is None


class TestGenerative:
    @pytest.mark.asyncio
    async def test_parses_choice_and_caps_confidence(self):
        class LLM:
            def get_name(self):
                return "fake"

            async def generate(self, prompt):
                return '{"choice": "no", "confidence": 0.99}'

        gen = GenerativeDecisionProvider(lambda: [LLM()])
        r = await gen.evaluate(request())
        assert r.decision == "no" and r.confidence <= 0.7
