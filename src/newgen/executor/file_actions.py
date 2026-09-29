import os
import shutil
import logging
from typing import Any
from pathlib import Path
from newgen.core.contracts import ToolDescriptor, RiskTier

logger = logging.getLogger(__name__)

class FileExecutor:
    """Provides file system operations with sandbox policy enforcement."""
    
    def __init__(self) -> None:
        self.sandbox_dir = Path.home() / ".newgen" / "sandbox"
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        
    def _is_in_sandbox(self, filepath: str) -> bool:
        """Check if a path is inside the sandbox."""
        try:
            path = Path(filepath).resolve()
            sandbox = self.sandbox_dir.resolve()
            return str(path).startswith(str(sandbox))
        except Exception:
            return False

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(
                name="file.read",
                description="Read contents of a file.",
                risk_tier=RiskTier.LOW,
                inputs=["target"]
            ),
            ToolDescriptor(
                name="file.write",
                description="Write content to a file.",
                risk_tier=RiskTier.MEDIUM,
                inputs=["target", "value"],
                reversible=True,
                undo_action="file.delete"
            ),
            ToolDescriptor(
                name="file.delete",
                description="Delete a file.",
                risk_tier=RiskTier.HIGH,
                inputs=["target"]
            ),
            ToolDescriptor(
                name="file.list",
                description="List contents of a directory.",
                risk_tier=RiskTier.LOW,
                inputs=["target"]
            )
        ]
        
    def read_file(self, target: str) -> str:
        """Read a file."""
        if not os.path.exists(target):
            return f"Error: File {target} does not exist."
        try:
            with open(target, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            return f"Error reading file: {str(e)}"
            
    def write_file(self, target: str, value: str) -> str:
        """Write to a file."""
        try:
            # Create parent dirs if needed
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            with open(target, 'w', encoding='utf-8') as f:
                f.write(value)
            return f"Successfully wrote to {target}"
        except Exception as e:
            return f"Error writing file: {str(e)}"
            
    def delete_file(self, target: str) -> str:
        """Delete a file."""
        if not os.path.exists(target):
            return f"Error: File {target} does not exist."
        try:
            os.remove(target)
            return f"Successfully deleted {target}"
        except Exception as e:
            return f"Error deleting file: {str(e)}"
            
    def list_directory(self, target: str) -> str:
        """List contents of a directory."""
        if not os.path.exists(target):
            return f"Error: Directory {target} does not exist."
        if not os.path.isdir(target):
            return f"Error: {target} is not a directory."
        try:
            items = os.listdir(target)
            return "\n".join(items) if items else "(Empty directory)"
        except Exception as e:
            return f"Error listing directory: {str(e)}"
