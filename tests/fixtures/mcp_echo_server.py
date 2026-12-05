"""Tiny MCP stdio server used by tests/test_mcp.py.

Run as a script: ``python tests/fixtures/mcp_echo_server.py``. Works with both
mcp 2.x (``MCPServer``) and mcp 1.x (``FastMCP``).
"""

from __future__ import annotations

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore[no-redef]

server = _Server("echo")


@server.tool()
def echo(text: str) -> str:
    """Echo the text back."""
    return text


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@server.tool()
def fail(text: str) -> str:
    """Always fails."""
    raise RuntimeError(f"boom: {text}")


if __name__ == "__main__":
    server.run(transport="stdio")
