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
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path.home() / ".newgen" / "config.json"

# Settings the desktop UI can change at runtime (persisted to config.json)
UI_SETTING_KEYS = (
    "voice_enabled", "wake_word_enabled", "wake_word", "tts_enabled", "barge_in_enabled",
    "tts_engine", "tts_voice", "tts_speed", "voice_follow_up", "voice_approvals",
    "accent", "ui_position", "ui_monitor", "ui_offset", "theme", "reduced_motion",
    "edge_glow_enabled", "highlight_enabled", "hotkey", "quick_action_hotkey",
    "file_index_enabled", "agent_primary",
)

# The local chat model setup downloads (in models_dir())
DEFAULT_LOCAL_CHAT_MODEL = "Qwen_Qwen3.5-4B-Q4_K_M.gguf"
LLM_MODES = ("local", "cloud", "both")


@dataclass
class Settings:
    """NewGen configuration settings.

    Priority: environment variables > config file > defaults. API keys come from the
    environment (or a developer's .env) first, then Windows Credential Manager.
    """

    # Which models answer: local (on this PC), cloud (one provider), or both (agent_primary
    # picks who goes first; the other takes over automatically). "" = decide from what's configured.
    llm_mode: str = ""
    setup_complete: bool = False

    # Cloud provider: gemini | openai | grok | anthropic | openrouter | custom (see providers/cloud/catalog.py)
    cloud_provider: str = ""
    cloud_model: str = ""
    cloud_base_url: str = ""             # custom OpenAI-compatible endpoint
    cloud_api_key: str = ""              # never written to config.json
    cloud_effort: str = "low"            # Claude effort: low | medium | high

    # Gemini provider
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"  # Configurable — not hard-coded

    # Local LLM (llama.cpp)
    local_model_path: str = ""
    local_gpu_layers: int = -1  # -1 = offload all layers to GPU
    local_context_size: int = 4096  # tokens; falls back to 2048 if it does not fit in memory

    # Agent engine (Phase 4): "loop" = tool-calling agent loop, "pipeline" = classify → plan → execute
    agent_engine: str = "loop"
    agent_primary: str = "local"         # which model starts each task: local | cloud
    llama_server_path: str = ""          # default: ~/.newgen/bin/llama.cpp/llama-server.exe
    local_chat_model_path: str = ""      # model served by llama-server (default: local_model_path)
    local_server_ctx: int = 8192
    local_server_gpu_layers: int = -1    # -1 = all layers on the GPU
    gemini_models: str = ""              # fallback chain, comma-separated (default: gemini_model + newer fallbacks)
    gemini_thinking_level: str = "low"   # minimal | low | medium | high
    gemini_rpm: int = 5                  # free tier: 5 requests/minute per model (0 = no limit)
    gemini_rpd: int = 20                 # free tier: 20 requests/day per model (0 = no limit)
    stt_engine: str = "local"            # local = Parakeet on the CPU (Gemini fallback) | cloud = Gemini only
    stt_model_dir: str = ""              # default: models/parakeet-tdt-0.6b-v2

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

    # Voice
    voice_enabled: bool = True          # mic button / voice input
    wake_word_enabled: bool = False     # always-on "Hey NewGen" (+ "Sleep NewGen", "Shutdown NewGen")
    wake_word: str = "hey_newgen"       # hey_newgen (sherpa keyword spotter) | an openWakeWord name/.onnx path
    tts_enabled: bool = True            # speak replies aloud
    barge_in_enabled: bool = True       # talking over NewGen stops its speech
    tts_engine: str = "kokoro"          # kokoro (natural, CPU) | piper (older, robotic fallback)
    tts_voice: str = "af_heart"         # Kokoro voice, e.g. af_heart, am_michael, bf_emma
    tts_speed: float = 1.0              # 0.8 (slower) .. 1.3 (faster)
    voice_follow_up: bool = True        # after a spoken reply, listen a few seconds for a follow-up (no wake word)
    voice_approvals: bool = True        # answer approvals ("yes" / "no") and questions by voice
    echo_cancel: bool = True            # Windows echo canceller on the mic ("Hey NewGen" while NewGen talks)

    # Desktop UI
    accent: str = "#7C9CFF"
    ui_position: str = "top"            # top | bottom
    ui_monitor: int = -1                # -1 = follow the active screen
    ui_offset: str = ""                 # "x,y": where the notch was dragged, from its default spot
    theme: str = "dark"                 # dark | light
    reduced_motion: bool = False
    edge_glow_enabled: bool = True
    highlight_enabled: bool = True
    hotkey: str = "alt+space"
    quick_action_hotkey: str = "ctrl+shift+space"

    # Memory: search inside the user's files (Documents and Desktop), off until turned on
    file_index_enabled: bool = False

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

            from newgen.config.paths import data_dir, is_frozen

            if is_frozen():
                # The installed app only reads %USERPROFILE%\.newgen\.env (if someone made one), never
                # a .env that happens to sit in a parent folder of the install directory.
                load_dotenv(data_dir() / ".env")
            else:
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
            "NEWGEN_WAKE_WORD": "wake_word",
            "NEWGEN_WAKE_WORD_ENABLED": "wake_word_enabled",
            "NEWGEN_HOTKEY": "hotkey",
            "NEWGEN_AGENT_ENGINE": "agent_engine",
            "NEWGEN_AGENT_PRIMARY": "agent_primary",
            "NEWGEN_LLAMA_SERVER": "llama_server_path",
            "NEWGEN_LOCAL_CHAT_MODEL": "local_chat_model_path",
            "NEWGEN_LOCAL_SERVER_CTX": "local_server_ctx",
            "NEWGEN_LOCAL_SERVER_GPU_LAYERS": "local_server_gpu_layers",
            "NEWGEN_GEMINI_MODELS": "gemini_models",
            "NEWGEN_GEMINI_THINKING": "gemini_thinking_level",
            "NEWGEN_GEMINI_RPM": "gemini_rpm",
            "NEWGEN_GEMINI_RPD": "gemini_rpd",
            "NEWGEN_STT_ENGINE": "stt_engine",
            "NEWGEN_STT_MODEL_DIR": "stt_model_dir",
            "NEWGEN_TTS_ENGINE": "tts_engine",
            "NEWGEN_TTS_VOICE": "tts_voice",
            "NEWGEN_TTS_SPEED": "tts_speed",
            "NEWGEN_ECHO_CANCEL": "echo_cancel",
            "GEMINI_API_KEY": "gemini_api_key",  # Common env var name
            "NEWGEN_LLM_MODE": "llm_mode",
            "NEWGEN_CLOUD_PROVIDER": "cloud_provider",
            "NEWGEN_CLOUD_MODEL": "cloud_model",
            "NEWGEN_CLOUD_BASE_URL": "cloud_base_url",
            "NEWGEN_CLOUD_API_KEY": "cloud_api_key",
            "NEWGEN_CLOUD_EFFORT": "cloud_effort",
        }

        for env_var, attr in env_mappings.items():
            value = os.environ.get(env_var)
            if value is not None:
                current = getattr(settings, attr)
                # Type-coerce based on current default type
                if isinstance(current, bool):
                    setattr(settings, attr, value.strip().lower() in ("1", "true", "yes", "on"))
                elif isinstance(current, int):
                    setattr(settings, attr, int(value))
                elif isinstance(current, float):
                    setattr(settings, attr, float(value))
                else:
                    setattr(settings, attr, value)

        settings._load_secrets()
        settings.resolve()
        return settings

    def _load_secrets(self) -> None:
        """Keys from Windows Credential Manager, where setup saved them (env vars win)."""
        from newgen.config import secrets

        if not self.cloud_api_key:
            self.cloud_api_key = secrets.get_secret(secrets.CLOUD_API_KEY)
        # Jev reads its keys from the environment
        for env, name in (("TYPESAFE_API_KEY", secrets.JEV_API_KEY),
                          ("TYPESAFE_API_KEY_FALLBACK", secrets.JEV_API_KEY_FALLBACK)):
            if not os.environ.get(env):
                value = secrets.get_secret(name)
                if value:
                    os.environ[env] = value

    def resolve(self) -> None:
        """Make the provider, keys, mode and model paths consistent.

        - A Gemini key with no provider chosen means Gemini (how NewGen worked before setup existed).
        - One cloud provider at a time: Gemini's own code paths (vision, speech-to-text) only get a
          key when Gemini is the chosen provider.
        - No mode chosen: both if a cloud key and a local model exist, else whichever exists.
        """
        provider = self.cloud_provider.strip().lower()
        if not provider and self.gemini_api_key:
            provider = "gemini"
        self.cloud_provider = provider
        if provider == "gemini":
            self.gemini_api_key = self.gemini_api_key or self.cloud_api_key
            self.cloud_api_key = self.gemini_api_key
            if self.cloud_model:
                self.gemini_model = self.cloud_model
        else:
            self.gemini_api_key = ""

        if not self.local_chat_model_path and not self.local_model_path:
            from newgen.config.paths import models_dir

            candidate = models_dir() / DEFAULT_LOCAL_CHAT_MODEL
            if candidate.is_file():
                self.local_chat_model_path = str(candidate)

        mode = self.llm_mode.strip().lower()
        if mode not in LLM_MODES:
            has_cloud = bool(provider) and (bool(self.cloud_api_key) or provider == "custom")
            has_local = bool(self.local_chat_model_path or self.local_model_path)
            mode = "both" if has_cloud and has_local else ("cloud" if has_cloud else "local")
        self.llm_mode = mode
        if mode == "local":
            self.gemini_api_key = ""
            self.agent_primary = "local"
        elif mode == "cloud":
            self.agent_primary = "cloud"
        elif self.agent_primary not in ("local", "cloud"):
            self.agent_primary = "local"

    @property
    def uses_local(self) -> bool:
        return self.llm_mode in ("local", "both")

    @property
    def uses_cloud(self) -> bool:
        return self.llm_mode in ("cloud", "both") and bool(self.cloud_provider)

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
            "agent_engine": self.agent_engine,
            "agent_primary": self.agent_primary,
            "local_chat_model_path": self.local_chat_model_path,
            "local_server_ctx": self.local_server_ctx,
            "local_server_gpu_layers": self.local_server_gpu_layers,
            "gemini_models": self.gemini_models,
            "gemini_thinking_level": self.gemini_thinking_level,
            "stt_engine": self.stt_engine,
            "llm_mode": self.llm_mode,
            "setup_complete": self.setup_complete,
            "cloud_provider": self.cloud_provider,
            "cloud_model": self.cloud_model,
            "cloud_base_url": self.cloud_base_url,
            "cloud_effort": self.cloud_effort,
            # NOTE: API keys are intentionally excluded — env vars or Windows Credential Manager
        }
        data.update({k: getattr(self, k) for k in UI_SETTING_KEYS})

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info("Settings saved to %s", path)
