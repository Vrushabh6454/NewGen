# Phase 2 Walkthrough: Tool Fabric Expansion

We have officially transitioned the core architecture of NewGen (Agent OS) into **Phase 2**. The agent has gained the ability to manipulate the file system, execute terminal commands, and navigate the web!

## What was implemented

### 1. Tool Registry & Architecture
- **Dynamic Tool Dispatch:** Replaced the hardcoded action execution block in `kernel.py` with a dynamic `ToolRegistry`. Tools now self-declare their schemas, risk tiers, and reversibility directly to the registry.

### 2. File & Terminal Actions
- **File System Control (`file_actions.py`):** The agent can read, write, delete files, and list directories. Operations outside the `~/.newgen/sandbox` directory will automatically trigger the Policy Gate for explicit user confirmation.
- **Terminal Execution (`terminal_actions.py`):** Added the ability to execute shell commands with a 30-second timeout. Because of the danger associated with shell access, this tool is marked as **HIGH** risk and always asks for confirmation before executing (it is refused if no confirmation prompt is available).

### 3. Browser & DOM Perception
- **Web Navigation (`browser_actions.py`):** Integrated `playwright` (in **headed** mode, so you can watch) to navigate, click, and type text on web pages.
- **DOM Semantic Tree (`dom.py`):** Added logic to extract a clean, semantic accessibility tree from the DOM. This gives the agent deep perception of web structure without needing to make expensive Cloud Vision API calls!

## How to test it (Once API Key is added)
1. **File Write (Sandbox):** Tell the agent: "Create a file called hello.txt in the sandbox". It should create it without prompting.
2. **Terminal Execution:** Tell the agent: "Run a python script to print hello world". It will pop up the Policy Dialog for confirmation before running the command.
3. **Web Browsing:** Tell the agent: "Search google for the weather in London". You will see a Chromium browser window open and the agent will navigate and extract the text for you!
