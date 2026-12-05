from __future__ import annotations

import importlib.util
import logging
from typing import TYPE_CHECKING, Optional

from newgen.core.contracts import ToolDescriptor, RiskTier

if TYPE_CHECKING:
    from playwright.async_api import BrowserContext, Page

logger = logging.getLogger(__name__)

PLAYWRIGHT_MISSING = (
    "Browser tools need Playwright, which isn't installed in this Python environment. "
    "Run NewGen from the project's .venv, or install it: pip install playwright && playwright install chromium"
)


def playwright_available() -> bool:
    return importlib.util.find_spec("playwright") is not None

class BrowserExecutor:
    """Executes browser actions using Playwright."""
    
    def __init__(self) -> None:
        self.playwright = None
        self.browser = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None
        
    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(
                name="browser.navigate",
                description="Navigate to a URL (target = URL).",
                risk_tier=RiskTier.LOW,
                inputs=["target"],
                required_inputs=["target"],
            ),
            ToolDescriptor(
                name="browser.click",
                description="Click an element on the current page (target = visible text or CSS selector).",
                risk_tier=RiskTier.LOW,
                inputs=["target"],
                required_inputs=["target"],
            ),
            ToolDescriptor(
                name="browser.type",
                description="Type text into an input field (target = CSS selector, value = text).",
                risk_tier=RiskTier.LOW,
                inputs=["target", "value"],
                required_inputs=["target", "value"],
            ),
            ToolDescriptor(
                name="browser.extract_text",
                description="Extract visible text from the page.",
                risk_tier=RiskTier.LOW,
                inputs=[]
            ),
            ToolDescriptor(
                name="browser.read_page",
                description="Read the page structure (links, buttons, inputs) to find what to click.",
                risk_tier=RiskTier.LOW,
                inputs=[]
            ),
            ToolDescriptor(
                name="browser.close",
                description="Close the browser.",
                risk_tier=RiskTier.LOW,
                inputs=[]
            )
        ]
        
    async def _ensure_browser(self) -> None:
        if not self.playwright:
            # Imported here so NewGen still starts when Playwright isn't installed.
            try:
                from playwright.async_api import async_playwright
            except ImportError as e:
                raise RuntimeError(PLAYWRIGHT_MISSING) from e
            self.playwright = await async_playwright().start()
        if not self.browser:
            # User requested HEADED mode
            self.browser = await self.playwright.chromium.launch(headless=False)
            self.context = await self.browser.new_context()
            self.page = await self.context.new_page()
            
    async def navigate(self, target: str) -> str:
        """Navigate to URL."""
        await self._ensure_browser()
        if not target.startswith("http"):
            target = "https://" + target
        try:
            await self.page.goto(target)
            await self.page.wait_for_load_state("networkidle")
            return f"Successfully navigated to {self.page.url}"
        except Exception as e:
            return f"Failed to navigate: {str(e)}"
            
    async def click(self, target: str) -> str:
        """Click element by selector or text."""
        await self._ensure_browser()
        try:
            # Try text-based click first if it's not a clear CSS selector
            if not target.startswith(".") and not target.startswith("#"):
                locator = self.page.get_by_text(target, exact=False).first
            else:
                locator = self.page.locator(target).first
                
            await locator.click(timeout=3000)
            return f"Successfully clicked '{target}'"
        except Exception as e:
            return f"Failed to click '{target}': {str(e)}"
            
    async def type_text(self, target: str, value: str) -> str:
        """Type text into element."""
        await self._ensure_browser()
        try:
            locator = self.page.locator(target).first
            await locator.fill(value, timeout=3000)
            return f"Successfully typed into '{target}'"
        except Exception as e:
            return f"Failed to type: {str(e)}"
            
    async def extract_text(self) -> str:
        """Extract text from the whole page."""
        await self._ensure_browser()
        try:
            return await self.page.evaluate("document.body.innerText")
        except Exception as e:
            return f"Failed to extract text: {str(e)}"
            
    async def read_page(self) -> str:
        """Return a compact semantic outline of the current page (DOM perception)."""
        await self._ensure_browser()
        from newgen.perception.dom import DOMPerception

        assert self.page is not None
        tree = await DOMPerception().extract_tree(self.page)
        if len(tree) > 15_000:
            tree = tree[:15_000] + "\n... (page outline truncated)"
        return tree

    async def close(self) -> str:
        """Close browser."""
        if self.browser:
            await self.browser.close()
            self.browser = None
            self.context = None
            self.page = None
        if self.playwright:
            await self.playwright.stop()
            self.playwright = None
        return "Browser closed."
