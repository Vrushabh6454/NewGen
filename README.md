# NewGen

> A personal, self-hosted agent layer that perceives, understands, and acts on your computer.

NewGen owns execution, state, memory, and security. LLMs (local and cloud) provide intelligence as swappable reasoning components — they are not the architecture.

## Quick Start

```bash
# Install dependencies
pip install -e ".[dev]"

# Run
newgen
```

## Architecture

See [docs/architecture.md](docs/architecture.md) for the full system architecture.

## Hardware Target

- CPU: NewGen core, tools, browser, memory DB
- RAM: 16GB
- GPU: RTX 3050 4GB — small 3–4B quantized LLM, lightweight perception

## Phase 0 Scope

Two reliable use cases:
1. **App launch** — "open Chrome" → deterministic, no model call, < 800ms
2. **Screen query** — "what's on my screen" → perception hierarchy (accessibility tree → OCR → cloud vision as last resort)
