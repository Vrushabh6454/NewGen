"""The cloud providers NewGen can use. The user picks one during setup.

`kind` says which client talks to it:
    gemini     google-genai SDK (GeminiChat, plus Gemini vision and speech-to-text)
    anthropic  the official Anthropic SDK (ClaudeChat)
    openai     any server with an OpenAI-compatible /chat/completions API (OpenAICompatChat)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CloudProvider:
    id: str
    label: str
    kind: str                       # gemini | anthropic | openai
    base_url: str = ""              # OpenAI-compatible endpoint (kind == "openai")
    key_url: str = ""               # where the user gets an API key
    key_hint: str = ""              # what a key looks like, for the setup form
    default_model: str = ""
    preferred_models: tuple[str, ...] = field(default_factory=tuple)  # first one the key can use wins
    needs_base_url: bool = False    # custom endpoint: the user types the URL


PROVIDERS: dict[str, CloudProvider] = {p.id: p for p in (
    CloudProvider(
        "gemini", "Google Gemini", "gemini",
        key_url="https://aistudio.google.com/apikey", key_hint="AIza…",
        default_model="gemini-3.8-flash",
        preferred_models=("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-flash-latest"),
    ),
    CloudProvider(
        "openai", "OpenAI", "openai", base_url="https://api.openai.com/v1",
        key_url="https://platform.openai.com/api-keys", key_hint="sk-…",
        preferred_models=("gpt-5-mini", "gpt-5", "gpt-4.1-mini", "gpt-4o-mini"),
    ),
    CloudProvider(
        "grok", "xAI Grok", "openai", base_url="https://api.x.ai/v1",
        key_url="https://console.x.ai/", key_hint="xai-…",
        preferred_models=("grok-4-fast", "grok-4", "grok-3-mini", "grok-3"),
    ),
    CloudProvider(
        "anthropic", "Anthropic Claude", "anthropic",
        key_url="https://platform.claude.com/settings/keys", key_hint="sk-ant-…",
        default_model="claude-opus-5-5",
        preferred_models=("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"),
    ),
    CloudProvider(
        "openrouter", "OpenRouter (many models, one key)", "openai", base_url="https://openrouter.ai/api/v1",
        key_url="https://openrouter.ai/keys", key_hint="sk-or-…",
        default_model="openrouter/auto", preferred_models=("openrouter/auto",),
    ),
    CloudProvider(
        "custom", "Other (OpenAI-compatible URL)", "openai",
        key_hint="API key (leave empty if the server needs none)", needs_base_url=True,
    ),
)}

# Model ids that aren't chat models (OpenAI's /models lists every kind)
_NOT_CHAT = re.compile(r"embed|tts|whisper|dall-e|moderation|audio|realtime|transcribe|image|davinci|babbage|"
                       r"search|similarity|edit|instruct|computer-use|sora|codex", re.I)


def get_provider(provider_id: str) -> CloudProvider | None:
    return PROVIDERS.get((provider_id or "").strip().lower())


def chat_models(provider: CloudProvider, model_ids: list[str]) -> list[str]:
    """The chat-capable models from a provider's model list, best guesses first."""
    ids = [m for m in dict.fromkeys(model_ids) if m and not _NOT_CHAT.search(m)]
    if provider.id == "gemini":
        ids = [m for m in ids if m.startswith("gemini")]
    preferred = [m for m in provider.preferred_models if m in ids]
    rest = sorted((m for m in ids if m not in preferred), key=str.lower)
    return preferred + rest


def pick_default_model(provider: CloudProvider, available: list[str]) -> str:
    """The model setup suggests: a preferred one the key can use, else the first listed."""
    models = chat_models(provider, available)
    if provider.default_model and (provider.default_model in models or not models):
        return provider.default_model
    return models[0] if models else provider.default_model
