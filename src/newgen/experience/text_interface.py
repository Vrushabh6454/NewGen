"""Text experience interface — terminal CLI (`newgen --cli`)."""

from __future__ import annotations

import asyncio
import logging
import re

from newgen.core.kernel import AgentKernel

logger = logging.getLogger(__name__)

_SPEAK_TAGS = re.compile(r"</?speak>")


def clean_output(text: str) -> str:
    """Strip voice markup and control markers for terminal display."""
    text = _SPEAK_TAGS.sub("", text)
    text = text.replace("[QUESTION]", "").strip()
    return text


class TextInterface:
    """Terminal-based text interface for NewGen."""

    def __init__(self, kernel: AgentKernel | None = None) -> None:
        if kernel is None:
            from newgen.main import create_default_kernel

            kernel = create_default_kernel()
        self._kernel = kernel
        # Risky actions need an explicit "yes" typed in the terminal.
        self._kernel.set_confirmation_callback(self._confirm)

    async def _confirm(self, action: str, target: str) -> bool:
        prompt = f"\n[!] NewGen wants to run '{action}' on: {target}\n    Allow? [y/N]: "
        try:
            answer = await asyncio.to_thread(input, prompt)
        except EOFError:
            return False
        return answer.strip().lower() in ("y", "yes")

    async def run(self) -> None:
        """Run the text interface loop."""
        # Model warm-up, reminders and MCP servers, as in the desktop app.
        if hasattr(self._kernel, "start_services"):
            await self._kernel.start_services()
        try:
            while True:
                label = "You (answer)" if self._kernel.has_pending_question else "You"
                try:
                    user_input = (await asyncio.to_thread(input, f"{label}: ")).strip()
                except EOFError:
                    break

                if not user_input:
                    continue

                response = await self._kernel.process(user_input)
                if response == "__EXIT__":
                    print("Goodbye!")
                    break

                print(f"\nNewGen: {clean_output(response)}\n")
        finally:
            if hasattr(self._kernel, "stop_services"):
                await self._kernel.stop_services()
