"""Cost governance — cloud API cost and token budget enforcement (TRD §10).

Requirements:
    - Explicit daily/monthly token and cost budgets, user-configurable
    - Separate frequency ceiling on vision/audio calls (most expensive)
    - Router can reject/queue cloud calls that exceed budget
    - Fall back to local/deterministic or inform user rather than silently overspending

This is a HARD PREREQUISITE before any extended daily use.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from newgen.config.settings import Settings

logger = logging.getLogger(__name__)

DEFAULT_STATE_PATH = Path.home() / ".newgen" / "cost_state.json"


class BudgetExceededError(RuntimeError):
    """Raised when a cloud call is refused because a cost/token budget is exhausted."""


# Rough per-1M-token prices in USD: (input, output). Prefix-matched against the
# model name, longest prefix first. Unknown models fall back to Flash pricing.
# These are estimates for budgeting, not billing.
MODEL_PRICES_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
    # Anthropic Claude (first-party API list prices)
    "claude-fable-5": (10.00, 50.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4": (5.00, 25.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
}
DEFAULT_PRICE_KEY = "gemini-2.5-flash"


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate the USD cost of a call from token counts.

    Args:
        model: Model name (e.g. "gemini-2.5-flash", "models/gemini-2.5-pro").
        input_tokens: Prompt token count.
        output_tokens: Candidate/output token count.

    Returns:
        Estimated cost in USD (unknown models are priced as Gemini 2.5 Flash).
    """
    name = (model or "").lower().strip()
    if name.startswith("models/"):
        name = name[len("models/"):]
    price = MODEL_PRICES_PER_1M[DEFAULT_PRICE_KEY]
    for key in sorted(MODEL_PRICES_PER_1M, key=len, reverse=True):
        if name.startswith(key):
            price = MODEL_PRICES_PER_1M[key]
            break
    in_price, out_price = price
    return (max(0, input_tokens) * in_price + max(0, output_tokens) * out_price) / 1_000_000


@dataclass
class BudgetConfig:
    """User-configurable budget limits."""

    daily_token_limit: int = 100_000           # Max tokens per day
    monthly_token_limit: int = 2_000_000       # Max tokens per month
    daily_cost_limit_usd: float = 1.00         # Max cost per day
    monthly_cost_limit_usd: float = 20.00      # Max cost per month
    daily_vision_call_limit: int = 50          # Max vision calls per day
    daily_audio_call_limit: int = 100          # Max audio calls per day


@dataclass
class UsageCounters:
    """Current usage tracking — reset daily."""

    date: str = ""  # YYYY-MM-DD
    month: str = ""  # YYYY-MM
    daily_tokens: int = 0
    monthly_tokens: int = 0
    daily_cost_usd: float = 0.0
    monthly_cost_usd: float = 0.0
    daily_vision_calls: int = 0
    daily_audio_calls: int = 0


class CostGovernor:
    """Tracks and enforces cloud API cost budgets.

    Usage:
        governor = CostGovernor()
        if governor.can_make_call("text"):
            # proceed with cloud call
            governor.record_usage(tokens=500, cost_usd=0.001, call_type="text")
        else:
            # fall back to local or inform user
    """

    def __init__(
        self,
        config: BudgetConfig | None = None,
        state_path: Path | None = None,
        today_fn: Callable[[], date] | None = None,
    ) -> None:
        """Args:
            config: Budget limits (defaults to ``BudgetConfig()``).
            state_path: Where usage counters are persisted (inject tmp paths in tests).
            today_fn: Clock returning today's date (injectable for tests).
        """
        self._config = config or BudgetConfig()
        self._today_fn = today_fn or date.today
        self._state_path = Path(state_path) if state_path else DEFAULT_STATE_PATH
        self._counters = UsageCounters()
        self._lock = threading.RLock()
        self._load_state()

    @classmethod
    def from_settings(
        cls,
        settings: Settings | Any,
        state_path: Path | None = None,
    ) -> CostGovernor:
        """Build a governor from a ``newgen.config.settings.Settings`` instance."""
        defaults = BudgetConfig()
        config = BudgetConfig(
            daily_token_limit=int(getattr(settings, "daily_token_limit", defaults.daily_token_limit)),
            monthly_token_limit=int(
                getattr(settings, "monthly_token_limit", defaults.monthly_token_limit)
            ),
            daily_cost_limit_usd=float(
                getattr(settings, "daily_cost_limit_usd", defaults.daily_cost_limit_usd)
            ),
            monthly_cost_limit_usd=float(
                getattr(settings, "monthly_cost_limit_usd", defaults.monthly_cost_limit_usd)
            ),
            daily_vision_call_limit=int(
                getattr(settings, "daily_vision_call_limit", defaults.daily_vision_call_limit)
            ),
            daily_audio_call_limit=int(
                getattr(settings, "daily_audio_call_limit", defaults.daily_audio_call_limit)
            ),
        )
        return cls(config=config, state_path=state_path)

    @property
    def config(self) -> BudgetConfig:
        """The active budget configuration."""
        return self._config

    def can_make_call(self, call_type: str = "text") -> bool:
        """Check if a cloud API call is within budget.

        Args:
            call_type: "text", "vision", or "audio".

        Returns:
            True if the call is within all applicable limits.
        """
        with self._lock:
            self._maybe_reset_counters()

            # Check daily token limit
            if self._counters.daily_tokens >= self._config.daily_token_limit:
                logger.warning("Budget exceeded: daily token limit (%d)", self._config.daily_token_limit)
                return False

            # Check monthly token limit
            if self._counters.monthly_tokens >= self._config.monthly_token_limit:
                logger.warning("Budget exceeded: monthly token limit (%d)", self._config.monthly_token_limit)
                return False

            # Check daily cost limit
            if self._counters.daily_cost_usd >= self._config.daily_cost_limit_usd:
                logger.warning("Budget exceeded: daily cost limit ($%.2f)", self._config.daily_cost_limit_usd)
                return False

            # Check monthly cost limit
            if self._counters.monthly_cost_usd >= self._config.monthly_cost_limit_usd:
                logger.warning("Budget exceeded: monthly cost limit ($%.2f)", self._config.monthly_cost_limit_usd)
                return False

            # Check call-type-specific limits
            if call_type == "vision":
                if self._counters.daily_vision_calls >= self._config.daily_vision_call_limit:
                    logger.warning(
                        "Budget exceeded: daily vision call limit (%d)",
                        self._config.daily_vision_call_limit,
                    )
                    return False

            elif call_type == "audio":
                if self._counters.daily_audio_calls >= self._config.daily_audio_call_limit:
                    logger.warning(
                        "Budget exceeded: daily audio call limit (%d)",
                        self._config.daily_audio_call_limit,
                    )
                    return False

            return True

    def record_usage(
        self,
        tokens: int = 0,
        cost_usd: float = 0.0,
        call_type: str = "text",
    ) -> None:
        """Record usage after a cloud API call.

        Args:
            tokens: Number of tokens consumed.
            cost_usd: Estimated cost in USD.
            call_type: "text", "vision", or "audio".
        """
        with self._lock:
            self._maybe_reset_counters()

            self._counters.daily_tokens += tokens
            self._counters.monthly_tokens += tokens
            self._counters.daily_cost_usd += cost_usd
            self._counters.monthly_cost_usd += cost_usd

            if call_type == "vision":
                self._counters.daily_vision_calls += 1
            elif call_type == "audio":
                self._counters.daily_audio_calls += 1

            self._save_state()

            logger.debug(
                "Usage recorded: %d tokens, $%.4f (%s) | daily: %d tokens, $%.4f",
                tokens,
                cost_usd,
                call_type,
                self._counters.daily_tokens,
                self._counters.daily_cost_usd,
            )

    def get_remaining(self) -> dict[str, float]:
        """Get remaining budget as a summary."""
        with self._lock:
            self._maybe_reset_counters()
            return {
                "daily_tokens_remaining": max(0, self._config.daily_token_limit - self._counters.daily_tokens),
                "monthly_tokens_remaining": max(0, self._config.monthly_token_limit - self._counters.monthly_tokens),
                "daily_cost_remaining_usd": max(0.0, self._config.daily_cost_limit_usd - self._counters.daily_cost_usd),
                "monthly_cost_remaining_usd": max(0.0, self._config.monthly_cost_limit_usd - self._counters.monthly_cost_usd),
                "daily_vision_calls_remaining": max(0, self._config.daily_vision_call_limit - self._counters.daily_vision_calls),
            }

    def get_usage_summary(self) -> str:
        """Human-readable usage summary."""
        with self._lock:
            self._maybe_reset_counters()
            remaining = self.get_remaining()
            return (
                f"Today: {self._counters.daily_tokens:,} tokens, "
                f"${self._counters.daily_cost_usd:.4f} | "
                f"Vision calls: {self._counters.daily_vision_calls} | "
                f"Remaining: {remaining['daily_tokens_remaining']:,.0f} tokens, "
                f"${remaining['daily_cost_remaining_usd']:.2f}"
            )

    def _maybe_reset_counters(self) -> None:
        """Reset daily/monthly counters if the date has changed."""
        today = self._today_fn().isoformat()
        month = today[:7]

        if self._counters.date != today:
            # New day — reset daily counters
            self._counters.daily_tokens = 0
            self._counters.daily_cost_usd = 0.0
            self._counters.daily_vision_calls = 0
            self._counters.daily_audio_calls = 0
            self._counters.date = today
            logger.info("Daily budget counters reset")

        if self._counters.month != month:
            # New month — reset monthly counters
            self._counters.monthly_tokens = 0
            self._counters.monthly_cost_usd = 0.0
            self._counters.month = month
            logger.info("Monthly budget counters reset")

    def _save_state(self) -> None:
        """Persist usage counters to disk."""
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "date": self._counters.date,
                        "month": self._counters.month,
                        "daily_tokens": self._counters.daily_tokens,
                        "monthly_tokens": self._counters.monthly_tokens,
                        "daily_cost_usd": self._counters.daily_cost_usd,
                        "monthly_cost_usd": self._counters.monthly_cost_usd,
                        "daily_vision_calls": self._counters.daily_vision_calls,
                        "daily_audio_calls": self._counters.daily_audio_calls,
                    },
                    f,
                    indent=2,
                )
            tmp_path.replace(self._state_path)
        except Exception as e:
            logger.error("Failed to save cost state: %s", e)

    def _load_state(self) -> None:
        """Load persisted usage counters."""
        try:
            if self._state_path.exists():
                with open(self._state_path, encoding="utf-8") as f:
                    data = json.load(f)
                self._counters = UsageCounters(
                    date=data.get("date", ""),
                    month=data.get("month", ""),
                    daily_tokens=data.get("daily_tokens", 0),
                    monthly_tokens=data.get("monthly_tokens", 0),
                    daily_cost_usd=data.get("daily_cost_usd", 0.0),
                    monthly_cost_usd=data.get("monthly_cost_usd", 0.0),
                    daily_vision_calls=data.get("daily_vision_calls", 0),
                    daily_audio_calls=data.get("daily_audio_calls", 0),
                )
                self._maybe_reset_counters()
                logger.info("Loaded cost state from %s", self._state_path)
        except Exception as e:
            logger.warning("Failed to load cost state: %s", e)
