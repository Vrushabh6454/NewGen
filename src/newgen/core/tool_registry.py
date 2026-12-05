import logging
from typing import Any, Callable, Dict, List, Optional
from newgen.core.contracts import ToolDescriptor

logger = logging.getLogger(__name__)


class ToolError(RuntimeError):
    """A tool ran but failed. The task loop treats this as a step failure."""


class ToolRegistry:
    """Manages available tools, their schemas, and execution bindings.
    
    Acts as the source of truth for what actions the agent can take,
    providing schemas to the LLM and routing execution to the correct functions.
    """
    
    def __init__(self) -> None:
        # Maps tool name -> ToolDescriptor
        self._descriptors: Dict[str, ToolDescriptor] = {}
        # Maps tool name -> async or sync Callable
        self._handlers: Dict[str, Callable[..., Any]] = {}
        # Sync tools that block (shell, disk, process lookups) and are safe off the UI thread
        self._threaded: set[str] = set()

    def register(
        self, descriptor: ToolDescriptor, handler: Callable[..., Any], run_in_thread: bool = False
    ) -> None:
        """Register a tool and its handler function.

        Args:
            run_in_thread: run a blocking sync handler in a worker thread so it
                doesn't freeze the UI event loop. Leave False for tools that must
                stay on the main thread (e.g. Windows UI Automation / COM).
        """
        if descriptor.name in self._descriptors:
            logger.warning("Overwriting existing tool registration: %s", descriptor.name)

        self._descriptors[descriptor.name] = descriptor
        self._handlers[descriptor.name] = handler
        if run_in_thread:
            self._threaded.add(descriptor.name)
        else:
            self._threaded.discard(descriptor.name)
        logger.debug("Registered tool: %s (Risk: %s)", descriptor.name, descriptor.risk_tier.value)
        
    def get_descriptor(self, name: str) -> Optional[ToolDescriptor]:
        """Get the schema descriptor for a tool."""
        return self._descriptors.get(name)
        
    def get_all_descriptors(self) -> List[ToolDescriptor]:
        """Get all registered tool descriptors."""
        return list(self._descriptors.values())
        
    def get_handler(self, name: str) -> Optional[Callable[..., Any]]:
        """Get the executable function for a tool."""
        return self._handlers.get(name)
        
    async def execute(self, name: str, **kwargs: Any) -> Any:
        """Execute a tool by name with the given arguments.
        
        Note: The PolicyGate should be checked BEFORE calling this.
        """
        handler = self._handlers.get(name)
        if not handler:
            raise ValueError(f"Tool not found: {name}")
            
        import inspect
        sig = inspect.signature(handler)
        valid_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
        
        if inspect.iscoroutinefunction(handler):
            return await handler(**valid_kwargs)
        if name in self._threaded:
            import asyncio

            return await asyncio.to_thread(handler, **valid_kwargs)
        return handler(**valid_kwargs)
