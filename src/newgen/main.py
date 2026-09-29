"""NewGen — entry point."""

import asyncio
import sys
import logging

from newgen.core.kernel import AgentKernel
from newgen.config.settings import Settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def create_default_kernel() -> AgentKernel:
    """Create and configure the agent kernel."""
    settings = Settings.load()
    kernel = AgentKernel()
    kernel.initialize()

    # Configure providers if credentials are available
    if settings.gemini_api_key:
        try:
            from newgen.providers.gemini.llm import GeminiLLMProvider
            from newgen.providers.gemini.vision import GeminiVisionProvider

            llm = GeminiLLMProvider(
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
            )
            vision = GeminiVisionProvider(
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
            )
            kernel.configure_providers(llm_provider=llm, vision_provider=vision)
        except Exception as e:
            logger.warning("Failed to configure Gemini providers: %s", e)

    if settings.local_model_path:
        try:
            from newgen.providers.local.llm import LocalLLMProvider

            local_llm = LocalLLMProvider(
                model_path=settings.local_model_path,
                n_gpu_layers=settings.local_gpu_layers,
            )
            # If Gemini is configured, it's primary. Otherwise, Local is primary.
            if settings.gemini_api_key:
                kernel.configure_providers(fallback_llm=local_llm)
            else:
                kernel.configure_providers(llm_provider=local_llm)
        except Exception as e:
            logger.warning("Failed to configure local LLM: %s", e)

    return kernel


def main() -> None:
    """Main entry point for NewGen."""
    print("NewGen v1.0.0 (Agent OS)")

    kernel = create_default_kernel()

    if "--cli" in sys.argv:
        print("Starting Text-only CLI mode...")
        from newgen.experience.text_interface import TextInterface
        interface = TextInterface(kernel=kernel)
        try:
            asyncio.run(interface.run())
        except KeyboardInterrupt:
            print("\nShutting down NewGen.")
        finally:
            kernel.shutdown()
            sys.exit(0)
    else:
        print("Starting Desktop Overlay mode (Press Alt+Space to toggle)...")
        from newgen.experience.desktop.app import start_desktop_interface
        try:
            start_desktop_interface(kernel)
        except KeyboardInterrupt:
            print("\nShutting down NewGen.")
        finally:
            kernel.shutdown()
            sys.exit(0)


if __name__ == "__main__":
    main()

