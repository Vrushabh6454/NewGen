import subprocess
import logging
import time
from typing import Any
from newgen.core.contracts import ToolDescriptor, RiskTier

logger = logging.getLogger(__name__)

class TerminalExecutor:
    """Provides shell command execution."""
    
    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(
                name="terminal.run",
                description="Run a shell command.",
                risk_tier=RiskTier.HIGH,  # Requires confirmation, not hard-blocked
                inputs=["target"],
                requires_confirmation=True
            )
        ]
        
    def run_command(self, target: str) -> str:
        """Run a shell command with a timeout."""
        try:
            logger.info("Executing shell command: %s", target)
            # Use a timeout to prevent hanging commands
            result = subprocess.run(
                target,
                shell=True,
                capture_output=True,
                text=True,
                timeout=30.0
            )
            
            output = result.stdout
            if result.stderr:
                output += f"\nSTDERR:\n{result.stderr}"
                
            return output if output.strip() else f"Command '{target}' executed successfully with no output."
            
        except subprocess.TimeoutExpired:
            return f"Error: Command '{target}' timed out after 30 seconds."
        except Exception as e:
            return f"Error executing command: {str(e)}"
