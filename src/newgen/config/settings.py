"""Configuration management for NewGen.

Handles:
    - Provider configuration (configurable model names, API keys)
    - Cost budgets
    - Hardware constraints (VRAM budget)
    - Local model paths

Settings are loaded from environment variables and a local config file.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path.home() / ".newgen" / "config.json"


@dataclass
class Settings:
    """NewGen configuration settings.

    Priority: environment variables > config file > defaults.
    """

    # Gemini provider
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"  # Configurable — not hard-coded

    # Local LLM (llama.cpp)
    local_model_path: str = ""
    local_gpu_layers: int = -1  # -1 = offload all layers to GPU
    local_context_size: int = 2048

    # Cost governance
    daily_token_limit: int = 100_000
    monthly_token_limit: int = 2_000_000
    daily_cost_limit_usd: float = 1.00
    monthly_cost_limit_usd: float = 20.00
    daily_vision_call_limit: int = 50

    # Hardware constraints
    vram_budget_mb: int = 4096  # RTX 3050 4GB

    # Logging
    log_level: str = "INFO"

    @classmethod
    def load(cls, config_path: Path | None = None) -> Settings:
        """Load settings from environment + config file.

        Args:
            config_path: Path to config JSON file.

        Returns:
            Populated Settings instance.
        """
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            logger.debug("python-dotenv not installed, skipping .env file load")

        settings = cls()
        path = config_path or DEFAULT_CONFIG_PATH

        # Load from config file first
        if path.exists():
            try:
                with open(path) as f:
                    data = json.load(f)

                for key, value in data.items():
                    if hasattr(settings, key):
                        setattr(settings, key, value)

                logger.info("Loaded config from %s", path)
            except Exception as e:
                logger.warning("Failed to load config from %s: %s", path, e)

        # Environment variables override config file
        env_mappings = {
            "NEWGEN_GEMINI_API_KEY": "gemini_api_key",
            "NEWGEN_GEMINI_MODEL": "gemini_model",
            "NEWGEN_LOCAL_MODEL_PATH": "local_model_path",
            "NEWGEN_LOCAL_GPU_LAYERS": "local_gpu_layers",
            "NEWGEN_DAILY_TOKEN_LIMIT": "daily_token_limit",
            "NEWGEN_MONTHLY_TOKEN_LIMIT": "monthly_token_limit",
            "NEWGEN_DAILY_COST_LIMIT": "daily_cost_limit_usd",
            "NEWGEN_MONTHLY_COST_LIMIT": "monthly_cost_limit_usd",
            "NEWGEN_LOG_LEVEL": "log_level",
            "GEMINI_API_KEY": "gemini_api_key",  # Common env var name
        }

        for env_var, attr in env_mappings.items():
            value = os.environ.get(env_var)
            if value is not None:
                current = getattr(settings, attr)
                # Type-coerce based on current default type
                if isinstance(current, int):
                    setattr(settings, attr, int(value))
                elif isinstance(current, float):
                    setattr(settings, attr, float(value))
                else:
                    setattr(settings, attr, value)

        return settings

    def save(self, config_path: Path | None = None) -> None:
        """Save current settings to config file.

        API keys are NOT saved to file — use environment variables.
        """
        path = config_path or DEFAULT_CONFIG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "gemini_model": self.gemini_model,
            "local_model_path": self.local_model_path,
            "local_gpu_layers": self.local_gpu_layers,
            "local_context_size": self.local_context_size,
            "daily_token_limit": self.daily_token_limit,
            "monthly_token_limit": self.monthly_token_limit,
            "daily_cost_limit_usd": self.daily_cost_limit_usd,
            "monthly_cost_limit_usd": self.monthly_cost_limit_usd,
            "daily_vision_call_limit": self.daily_vision_call_limit,
            "vram_budget_mb": self.vram_budget_mb,
            "log_level": self.log_level,
            # NOTE: API keys are intentionally excluded — use env vars
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info("Settings saved to %s", path)
