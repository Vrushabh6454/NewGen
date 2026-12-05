# NewGen

> A personal, self-hosted agent layer that perceives, understands, and acts on your computer.

NewGen owns execution, state, memory, and security. LLMs (local and cloud) provide intelligence as swappable reasoning components — they are not the architecture.

## Install (Windows)

Run `NewGen-Setup-<version>.exe` (no admin rights needed). On first launch a setup window asks:

1. **Where NewGen thinks**: *On this PC* (private, offline; ~4.4 GB download), *Cloud* (one provider, API key needed; ~1 GB of voice models), or *Both* (pick which answers first; the other takes over automatically when it's unavailable; switchable later in ⚙ Settings → *Answer first*).
2. **Cloud provider** (Cloud/Both): Google Gemini, OpenAI, xAI Grok, Anthropic Claude, OpenRouter, or any OpenAI-compatible URL. Paste the key, press *Check key*, pick a model.
3. **Jev (TypeSafe) API key**: required.
4. **Downloads**: speech recognition, voice, wake word, memory model and (local/both) llama.cpp + the Qwen3.5-4B model, picked for the PC's GPU (CUDA on NVIDIA, else CPU). Downloads resume after a dropped connection.

Keys are stored in Windows Credential Manager; settings and models live in `%USERPROFILE%\.newgen`. Run *NewGen setup* from the Start menu (or `NewGen.exe --setup`) to change choices. Building the installer: see [packaging/README.md](packaging/README.md).

## Quick Start (from source)

```bash
# Install dependencies (add ,local for llama.cpp or ,voice-local for offline whisper)
pip install -e ".[dev]"

# Configure keys: copy the template and fill in your own values
copy .env.example .env

# Run the desktop notch (top of the screen; Alt+Space or click it)
newgen

# Or the terminal interface
newgen --cli

# Tests
pytest -q
```

### Local model for the agent loop (default engine)

```bash
pip install -e ".[agent]"                      # page reading + semantic memory
python scripts/install_llama_server.py         # llama.cpp server (CUDA build) in ~/.newgen/bin/llama.cpp
# a 3–4B tool-calling GGUF that fits your GPU, e.g. Qwen3.5-4B Q4_K_M (3 GB), into models\
# then in .env: NEWGEN_LOCAL_CHAT_MODEL=models\Qwen_Qwen3.5-4B-Q4_K_M.gguf
python scripts/bench_agent.py --modes agent    # 30-scenario benchmark (pass rate + latency)
```

## Using it

- **Alt+Space** or click the notch at the top of the screen: type or speak a request.
- **Ctrl+Shift+Space** with text selected anywhere: Explain / Translate / Rewrite / Summarize it.
- Say "save that as <name>" after a task, then "run <name>" to replay it instantly. "undo" reverses the last file change.
- "find the invoice pdf from last week" searches your files; results open with one click.
- ⚙ in the notch: model, budget, voice, wake word, theme, position. ◷: history with Undo / Run again.
- Risky actions (shell commands, deletes, writing outside `~/.newgen/sandbox`) show an approval card first.
- Extra tools: add MCP servers to `~/.newgen/mcp.json` (`pip install -e ".[mcp]"`).
- "remind me to stretch in 10 minutes", "remember that my car is a blue Honda City": reminders are spoken when due; memories carry across sessions.

## Architecture

- [docs/architecture.md](docs/architecture.md): original system architecture (v1)
- [docs/Architecture v2.md](docs/Architecture%20v2.md): target architecture with the Decision Fabric (rules → cache → Jev → LLM)
- [docs/walkthroughs/walkthrough_2.md](docs/walkthroughs/walkthrough_2.md): how a request flows through the current implementation
- [docs/walkthroughs/walkthrough_3.md](docs/walkthroughs/walkthrough_3.md): routines, undo, file search, MCP, voice, and the notch UI
- [docs/walkthroughs/phase4_walkthrough.md](docs/walkthroughs/phase4_walkthrough.md): the agent loop (one generic tool-calling loop, local model in llama-server, Gemini escalation, memory)

## Hardware Target

- CPU: NewGen core, tools, browser, memory DB
- RAM: 16GB
- GPU: RTX 3050 4GB — small 3–4B quantized LLM, lightweight perception

## Safety model

- Every tool call passes the policy gate. Risky actions (shell commands, deletes, writing outside `~/.newgen/sandbox`) need your explicit confirmation, and are refused if no confirmation prompt is available.
- Critical actions are hard-blocked.
- Everything is logged locally to `~/.newgen/audit.db`.
- Cloud spending is capped by a daily/monthly budget.
