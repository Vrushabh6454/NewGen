"""Text experience interface — terminal CLI for Phase 0.

Phase 0 is TEXT-ONLY. Voice interface (STT/TTS) ships in Phase 1.
This is the user's primary interaction surface for Phase 0.
"""

from __future__ import annotations

import logging

from newgen.core.kernel import AgentKernel

logger = logging.getLogger(__name__)


class TextInterface:
    """Terminal-based text interface for NewGen.

    Clean input → kernel → text output loop.
    Foundation for voice/desktop UI in later phases.

    Usage:
        interface = TextInterface()
        await interface.run()
    """

    def __init__(self, kernel: AgentKernel | None = None) -> None:
        self._kernel = kernel or self._create_default_kernel()

    def _create_default_kernel(self) -> AgentKernel:
        """Create a kernel with default configuration.

        Providers are configured from settings. If no API key or model
        is set, the kernel works with heuristic classification and
        deterministic actions only.
        """
        from newgen.config.settings import Settings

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
                # Local model is the fallback, not the primary
                if not settings.gemini_api_key:
                    kernel.configure_providers(llm_provider=local_llm)
            except Exception as e:
                logger.warning("Failed to configure local LLM: %s", e)

        return kernel

    async def run(self) -> None:
        """Run the text interface loop."""
        while True:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                break

            if not user_input:
                continue

            response = await self._kernel.process(user_input)

            if response == "__EXIT__":
                print("Goodbye!")
                break

            print(f"\nNewGen: {response}\n")
