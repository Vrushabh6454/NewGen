"""Build the configured cloud ChatModel, and check API keys for the setup wizard."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from newgen.providers.chat import ChatModelError
from newgen.providers.cloud.catalog import CloudProvider, chat_models, get_provider, pick_default_model

logger = logging.getLogger(__name__)


def build_cloud_chat(settings: Any, governor: Any = None) -> Any:
    """The cloud ChatModel for the configured provider, or None (no provider, key or model)."""
    provider = get_provider(getattr(settings, "cloud_provider", ""))
    key = str(getattr(settings, "cloud_api_key", "") or "")
    if provider is None:
        return None
    if provider.kind == "gemini":
        return _gemini_chat(settings, governor)
    model = str(getattr(settings, "cloud_model", "") or provider.default_model)
    if provider.kind == "anthropic":
        if not key:
            return None
        from newgen.providers.cloud.anthropic_chat import ClaudeChat

        return ClaudeChat(key, model, effort=str(getattr(settings, "cloud_effort", "") or "low"),
                          cost_governor=governor)
    base_url = str(getattr(settings, "cloud_base_url", "") or provider.base_url)
    if not base_url or not model or (not key and not provider.needs_base_url):
        return None
    from newgen.providers.cloud.openai_compat import OpenAICompatChat

    return OpenAICompatChat(provider.id, provider.label.split(" (")[0], base_url, key, model, cost_governor=governor)


def _gemini_chat(settings: Any, governor: Any) -> Any:
    key = str(getattr(settings, "gemini_api_key", "") or "")
    if not key:
        return None
    from newgen.providers.gemini.chat import DEFAULT_MODELS, USAGE_PATH, GeminiChat, RequestBudget

    chain = [m.strip() for m in str(settings.gemini_models).split(",") if m.strip()]
    if not chain:
        chain = [settings.gemini_model] + [m for m in DEFAULT_MODELS if m != settings.gemini_model]
    return GeminiChat(
        key, chain, thinking_level=settings.gemini_thinking_level,
        budget=RequestBudget(rpm=settings.gemini_rpm, rpd=settings.gemini_rpd, path=USAGE_PATH),
        cost_governor=governor,
    )


@dataclass
class KeyCheck:
    ok: bool
    message: str
    models: list[str] = field(default_factory=list)
    suggested: str = ""
    reachable: bool = True  # False: no connection (the key may still be fine)


async def _list_models(provider: CloudProvider, key: str, base_url: str) -> list[str]:
    if provider.kind == "anthropic":
        from newgen.providers.cloud.anthropic_chat import list_claude_models

        return await list_claude_models(key)
    if provider.kind == "gemini":
        return await asyncio.to_thread(_list_gemini_models, key)
    from newgen.providers.cloud.openai_compat import list_openai_models

    return await list_openai_models(base_url or provider.base_url, key)


def _list_gemini_models(key: str) -> list[str]:
    from google import genai  # type: ignore[import-untyped]

    try:
        client = genai.Client(api_key=key)
        names = []
        for m in client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            names.append(str(m.name).removeprefix("models/"))
        return names
    except Exception as e:
        text = str(e)
        if "API_KEY_INVALID" in text or "PERMISSION_DENIED" in text or " 400" in text or " 403" in text:
            raise ChatModelError("The API key was rejected", transient=False) from e
        raise ChatModelError(f"Could not reach Google: {text[:200]}", transient=True) from e


async def check_cloud_key(provider_id: str, key: str, base_url: str = "") -> KeyCheck:
    """Validate a key by listing the provider's models (free, no tokens used)."""
    provider = get_provider(provider_id)
    if provider is None:
        return KeyCheck(False, "Choose a provider first.")
    if not key.strip() and not provider.needs_base_url:
        return KeyCheck(False, "Paste your API key.")
    if provider.needs_base_url and not base_url.strip():
        return KeyCheck(False, "Enter the server URL (for example http://localhost:11434/v1).")
    try:
        available = await _list_models(provider, key, base_url)
    except ChatModelError as e:
        return KeyCheck(False, str(e), reachable=not e.transient)
    except Exception as e:
        logger.warning("Key check for %s failed: %s", provider.id, e)
        return KeyCheck(False, f"Could not check the key: {e}", reachable=False)
    models = chat_models(provider, available) or ([provider.default_model] if provider.default_model else [])
    return KeyCheck(True, f"Key works. {len(models)} models available.", models=models,
                    suggested=pick_default_model(provider, available))


async def check_jev_key(key: str, *, timeout: float = 20.0) -> KeyCheck:
    """Ask Jev one tiny question to confirm the TypeSafe key works."""
    key = key.strip()
    if not key:
        return KeyCheck(False, "The Jev (TypeSafe) API key is required.")
    try:
        from typesafe_sdk import (
            AsyncTypeSafeClient,
            Choice,
            TypeSafeAuthenticationError,
            TypeSafePermissionDeniedError,
        )
    except ImportError:
        return KeyCheck(False, "typesafe-sdk is missing from this installation.", reachable=False)
    try:
        client = AsyncTypeSafeClient(api_key=key)
        await asyncio.wait_for(client.system_one(
            state={"task_goal": "setup check"},
            questions={"main": Choice(instructions="Is this a setup check?",
                                      criteria={"yes": "This is a setup check", "no": "This is not"})}),
            timeout=timeout)
        return KeyCheck(True, "Jev key works.")
    except (TypeSafeAuthenticationError, TypeSafePermissionDeniedError):
        return KeyCheck(False, "The Jev key was rejected.")
    except Exception as e:
        return KeyCheck(False, f"Could not reach Jev to check the key ({str(e)[:120] or type(e).__name__}).",
                        reachable=False)
