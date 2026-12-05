"""NewGen — entry point."""

import asyncio
import logging
import sys
from typing import Any

from newgen.config.settings import Settings
from newgen.core.kernel import AgentKernel

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
# google-genai warns about automatic function calling on every call; we don't use it.
logging.getLogger("google_genai.models").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)


def _log_to_file() -> None:
    """Also keep the log in ~/.newgen/logs/newgen.log (timestamps, last ~5 MB), so problems
    can be looked at after the fact without copying the console."""
    from logging.handlers import RotatingFileHandler
    from pathlib import Path

    try:
        folder = Path.home() / ".newgen" / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(folder / "newgen.log", maxBytes=2_500_000, backupCount=1, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s",
                                               "%Y-%m-%d %H:%M:%S"))
        logging.getLogger().addHandler(handler)
    except OSError as e:
        logger.debug("No log file: %s", e)


_log_to_file()


def create_default_kernel(settings: Settings | None = None) -> AgentKernel:
    """Create and configure the agent kernel from settings / .env."""
    settings = settings or Settings.load()
    settings.resolve()  # mode, provider and keys consistent even for hand-built Settings
    logging.getLogger().setLevel(settings.log_level.upper())

    kernel = AgentKernel()
    kernel.initialize()

    # One budget shared by every cloud call (text, vision, audio).
    from newgen.governance.cost_budget import CostGovernor

    governor = CostGovernor.from_settings(settings)
    kernel.configure_providers(cost_governor=governor)

    if settings.gemini_api_key and settings.uses_cloud:  # Gemini is the chosen cloud provider
        try:
            from newgen.providers.gemini.llm import GeminiLLMProvider
            from newgen.providers.gemini.stt import GeminiSTTProvider
            from newgen.providers.gemini.vision import GeminiVisionProvider

            kernel.configure_providers(
                llm_provider=GeminiLLMProvider(
                    api_key=settings.gemini_api_key, model=settings.gemini_model, cost_governor=governor
                ),
                vision_provider=GeminiVisionProvider(
                    api_key=settings.gemini_api_key, model=settings.gemini_model, cost_governor=governor
                ),
                stt_provider=GeminiSTTProvider(
                    api_key=settings.gemini_api_key, model=settings.gemini_model, cost_governor=governor
                ),
            )
        except Exception as e:
            logger.warning("Failed to configure Gemini providers: %s", e)

    # Speech-to-text: local Parakeet first (fast, offline, no quota), Gemini as the fallback.
    if settings.stt_engine.strip().lower() == "local":
        try:
            from newgen.providers.local.parakeet_stt import FallbackSTT, ParakeetSTTProvider

            parakeet = ParakeetSTTProvider(settings.stt_model_dir or None)
            if parakeet.is_available():
                parakeet.preload_in_background()
                kernel.configure_providers(stt_provider=FallbackSTT(parakeet, kernel._stt_provider))
            else:
                logger.info("Local speech-to-text not installed (run NewGen setup); "
                            "using the cloud.")
        except Exception as e:
            logger.warning("Local speech-to-text unavailable: %s", e)

    local_chat, cloud_chat = None, None
    if settings.agent_engine.strip().lower() == "loop":
        local_chat, cloud_chat = build_chat_models(settings, governor)

    from newgen.providers.chat_adapter import ChatModelLLM

    if cloud_chat is not None and not settings.gemini_api_key:
        # A non-Gemini cloud provider: it also answers the kernel's older code paths.
        kernel.configure_providers(llm_provider=ChatModelLLM(cloud_chat))
    cloud_primary = settings.gemini_api_key or cloud_chat is not None
    if local_chat is not None:
        # The local model already runs in llama-server: serve the older code paths from it
        # instead of loading a second copy into VRAM.
        adapter = ChatModelLLM(local_chat)
        if cloud_primary:
            kernel.configure_providers(fallback_llm=adapter)
        else:
            kernel.configure_providers(llm_provider=adapter)
    elif settings.local_model_path and settings.uses_local and settings.agent_engine.strip().lower() != "loop":
        try:
            from newgen.providers.local.llm import LocalLLMProvider

            local_llm = LocalLLMProvider(
                model_path=settings.local_model_path,
                n_ctx=settings.local_context_size,
                n_gpu_layers=settings.local_gpu_layers,
            )
            # Gemini (if configured) is primary; the local model is the fallback.
            if settings.gemini_api_key:
                kernel.configure_providers(fallback_llm=local_llm)
            else:
                kernel.configure_providers(llm_provider=local_llm)
        except Exception as e:
            logger.warning("Failed to configure local LLM: %s", e)

    if local_chat is not None or cloud_chat is not None:
        kernel.configure_chat_models(local=local_chat, cloud=cloud_chat, primary=settings.agent_primary)
    elif settings.gemini_api_key:
        # Plan pipeline: check the cloud model once at startup. If it's down or overloaded the
        # local model takes over, and a background thread re-checks every 5 minutes.
        # (The agent loop skips this: its Gemini client falls back and cools down per model.)
        if kernel.check_cloud_now():
            logger.info("Cloud LLM reachable; using it as primary.")
        kernel.start_cloud_monitor()

    return kernel


def build_chat_models(settings: Settings, governor: Any = None) -> tuple[Any, Any]:
    """Tool-calling models for the agent loop: (local llama-server chat, cloud chat). Either may be None.

    The mode decides which exist: local only, cloud only (the chosen provider), or both.
    """
    local_chat = cloud_chat = None
    model_path = (settings.local_chat_model_path or settings.local_model_path) if settings.uses_local else ""
    try:
        from newgen.providers.local.llama_server import LlamaServerChat, LlamaServerProcess, find_server

        server = find_server(settings.llama_server_path)
        if server is None:
            if model_path:
                logger.warning("llama-server not found; run setup again (newgen --setup) to install "
                               "the local model.")
        elif model_path:
            process = LlamaServerProcess(
                server, model_path, ctx_size=settings.local_server_ctx,
                gpu_layers=settings.local_server_gpu_layers,
            )
            process.start()  # loads in the background; the first request waits for it
            local_chat = LlamaServerChat(process)
    except Exception as e:
        logger.warning("Local chat model unavailable: %s", e)

    if settings.uses_cloud:
        try:
            from newgen.providers.cloud.factory import build_cloud_chat

            cloud_chat = build_cloud_chat(settings, governor)
            if cloud_chat is None:
                logger.warning("Cloud provider %s is not fully configured (key or model missing).",
                               settings.cloud_provider)
        except Exception as e:
            logger.warning("Cloud chat model unavailable: %s", e)
    return local_chat, cloud_chat


def main() -> None:
    """Main entry point for NewGen."""
    from newgen import __version__

    print(f"NewGen v{__version__} (Agent OS)")
    if "--cli" not in sys.argv:
        from newgen.experience.desktop import instance
        from newgen.setup.first_run import ensure_setup

        only_copy = instance.acquire()
        if not only_copy and "--setup" not in sys.argv:
            instance.tell_user("NewGen is already running. Press Alt+Space to open it.")
            sys.exit(0)
        if not ensure_setup(force="--setup" in sys.argv):
            print("Setup was not finished; exiting.")
            sys.exit(0)
        if not only_copy:  # setup was changed while NewGen runs: it picks the changes up on restart
            instance.tell_user("Setup saved. Quit NewGen from its tray icon and start it again to use "
                               "the new settings.")
            sys.exit(0)
    kernel = create_default_kernel()

    try:
        if "--cli" in sys.argv:
            print("Starting Text-only CLI mode...")
            from newgen.experience.text_interface import TextInterface

            asyncio.run(TextInterface(kernel=kernel).run())
        else:
            print("Starting Desktop Overlay mode (Press Alt+Space to toggle)...")
            from newgen.experience.desktop.app import start_desktop_interface

            start_desktop_interface(kernel, Settings.load())
    except KeyboardInterrupt:
        print("\nShutting down NewGen.")
    finally:
        kernel.shutdown()
        sys.exit(0)


if __name__ == "__main__":
    main()
