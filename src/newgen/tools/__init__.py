"""External tool integrations.

`newgen.tools.mcp_client` connects Model Context Protocol servers declared in
``~/.newgen/mcp.json`` and registers their tools as ``mcp.<server>.<tool>``.
The package imports cleanly even when the optional ``mcp`` SDK is missing.
"""

from newgen.tools.mcp_client import (
    DEFAULT_CONFIG_PATH,
    MCPManager,
    MCPServerConfig,
    describe_schema,
    load_mcp_config,
    map_arguments,
)

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "MCPManager",
    "MCPServerConfig",
    "describe_schema",
    "load_mcp_config",
    "map_arguments",
]
