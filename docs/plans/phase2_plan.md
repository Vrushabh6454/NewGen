# Phase 2: Tool Fabric Expansion

This plan covers the implementation of **Phase 2** for NewGen (Agent OS), focusing on expanding the agent's capabilities to interact with the broader computer environment through the Browser, File System, and Terminal.

## Goal
Enable multi-step tasks across browser, files, and terminal with a self-describing tool registry that automatically enforces the security policy gates.

## Proposed Changes

### 1. Tool Registry & Architecture
Replacing hardcoded action matching with a dynamic tool registry.

- `core/tool_registry.py`: Implements `ToolRegistry` to register, discover, and retrieve `ToolDescriptor` schemas. Maps tool names (e.g., `browser.navigate`, `file.read`) to their executing functions. The `AgentKernel` will use this registry to provide available tools to the Gemini LLM for function calling.
- `core/kernel.py`: Integrate `ToolRegistry`. Instead of hardcoding `app.launch` and `screen.click` in `_execute_step`, it will dynamically dispatch to the executor mapped in the registry.

### 2. File & Terminal Actions
Expanding the agent's local operating capabilities.

- `executor/file_actions.py`: Implements `read_file`, `write_file`, `delete_file`, `list_directory`. 
  - **Sandbox Policy**: File operations inside a designated sandbox folder (e.g., `~/.newgen/sandbox/`) will be allowed freely, but operations outside the sandbox will trigger a **CONFIRM** policy dialog.
  - Reversible operations (e.g., `write_file` will register an `undo_action` in the ToolDescriptor).
- `executor/terminal_actions.py`: Implements `run_command`. Includes timeout protections and captures `stdout`/`stderr` safely. Any command that mutates state will require user confirmation.

### 3. Browser & DOM Perception
Giving the agent the ability to navigate the web and understand web pages.

- `perception/dom.py`: Extracts structural accessibility trees from web pages (similar to Windows UI Automation but for the DOM) to avoid expensive Cloud Vision calls.
- `executor/browser_actions.py`: Wraps `playwright` to execute `browser.navigate`, `browser.click`, `browser.type`, and `browser.extract_text`. 
  - **Browser Mode**: Playwright will be configured to run in **headed** mode so the user can watch the agent navigate pages.
