"""Tests for model router — verifies routing logic and escalation."""

from newgen.core.contracts import Intent, IntentCategory, RouteDecision
from newgen.core.router import ModelRouter


class TestPreClassifierRouting:
    """Test route_raw() — pre-classifier deterministic fast path."""

    def test_open_app_is_deterministic(self):
        router = ModelRouter()
        assert router.route_raw("open Chrome") == RouteDecision.DETERMINISTIC

    def test_open_app_case_insensitive(self):
        router = ModelRouter()
        assert router.route_raw("Open Chrome") == RouteDecision.DETERMINISTIC
        assert router.route_raw("OPEN Notepad") == RouteDecision.DETERMINISTIC

    def test_quit_is_deterministic(self):
        router = ModelRouter()
        assert router.route_raw("quit") == RouteDecision.DETERMINISTIC
        assert router.route_raw("exit") == RouteDecision.DETERMINISTIC

    def test_unknown_goes_to_local(self):
        router = ModelRouter()
        assert router.route_raw("find my project docs") == RouteDecision.LOCAL


class TestIntentRouting:
    """Test route() — post-classification routing."""

    def test_high_confidence_computer_action(self):
        router = ModelRouter()
        intent = Intent(
            raw_input="open Chrome",
            intent_category=IntentCategory.COMPUTER_ACTION,
            confidence=0.95,
        )
        # High confidence app launch should be deterministic
        assert router.route(intent) == RouteDecision.DETERMINISTIC

    def test_low_confidence_escalates_to_cloud(self):
        router = ModelRouter(is_online=True)
        intent = Intent(
            raw_input="do something complex",
            intent_category=IntentCategory.UNKNOWN,
            confidence=0.3,
        )
        assert router.route(intent) == RouteDecision.CLOUD

    def test_low_confidence_offline_falls_back_to_local(self):
        router = ModelRouter(is_online=False)
        intent = Intent(
            raw_input="do something complex",
            intent_category=IntentCategory.UNKNOWN,
            confidence=0.3,
        )
        assert router.route(intent) == RouteDecision.LOCAL

    def test_explicit_escalation(self):
        router = ModelRouter(is_online=True)
        intent = Intent(
            raw_input="find and organize my docs",
            intent_category=IntentCategory.COMPUTER_ACTION,
            confidence=0.8,
            escalate=True,
            reason="multi-step",
        )
        assert router.route(intent) == RouteDecision.CLOUD

    def test_system_command_is_deterministic(self):
        router = ModelRouter()
        intent = Intent(
            raw_input="help",
            intent_category=IntentCategory.SYSTEM_COMMAND,
            confidence=1.0,
        )
        assert router.route(intent) == RouteDecision.DETERMINISTIC

    def test_screen_query_is_deterministic(self):
        """Screen queries go through the perception hierarchy, not a model route."""
        router = ModelRouter()
        intent = Intent(
            raw_input="what's on my screen",
            intent_category=IntentCategory.SCREEN_QUERY,
            confidence=0.9,
        )
        assert router.route(intent) == RouteDecision.DETERMINISTIC


class TestConnectivity:
    def test_online_default(self):
        router = ModelRouter()
        assert router.is_online is True

    def test_offline_mode(self):
        router = ModelRouter(is_online=False)
        assert router.is_online is False

    def test_connectivity_toggle(self):
        router = ModelRouter()
        router.is_online = False
        assert router.is_online is False
        router.is_online = True
        assert router.is_online is True
