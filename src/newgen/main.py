"""NewGen — entry point."""

import asyncio
import sys


def main() -> None:
    """Main entry point for NewGen."""
    # Deferred import to avoid circular dependencies during startup
    from newgen.experience.text_interface import TextInterface

    print("NewGen v0.1.0")
    print("Phase 0 — Text-only interface")
    print("Type 'quit' or 'exit' to stop.\n")

    interface = TextInterface()
    try:
        asyncio.run(interface.run())
    except KeyboardInterrupt:
        print("\nShutting down NewGen.")
        sys.exit(0)


if __name__ == "__main__":
    main()
