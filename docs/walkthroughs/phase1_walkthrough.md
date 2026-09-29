# Phase 1 Walkthrough: Desktop, Voice, & Memory

We have officially transitioned the core architecture of NewGen (Agent OS) into **Phase 1**. The old Text-Only interface is now replaced by a sleek PyQt6 Desktop Overlay that stays hidden in the background and is summonable from anywhere using a global hotkey!

## What was implemented

### 1. PyQt6 Desktop Experience
- **Raycast/Spotlight-style Overlay:** Built a translucent, floating, frameless window (`overlay.py`) that acts as the primary visual interface for the agent.
- **Global Hotkey & System Tray:** The app runs silently in the system tray (`tray.py`). By pressing `Alt + Space`, the overlay is instantly toggled using a background `keyboard` listener hooked natively into PyQt.
- **Async Bridge:** Used `qasync` to marry Python's `asyncio` event loop with PyQt6's blocking `QApplication` loop without needing expensive thread pooling.
- **Policy Dialogs:** When a task requires a `CONFIRM` risk policy (e.g., launching an app), the UI now intercepts the request and pops up an asynchronous `QMessageBox` to get explicit user approval before execution!

### 2. Voice Integration Foundation
- **Audio Manager:** Created `audio_manager.py` using `pyaudio` with a custom RMS energy-based Voice Activity Detection (VAD) algorithm to automatically detect when you start and stop speaking.
- **Local STT & TTS Providers:** Scaffolded the offline transcription capabilities using `openai-whisper` and offline Text-to-Speech using `piper-tts`.

### 3. Preference Memory
- **SQLite Storage:** Built `memory/preference.py` to persist long-term user preferences (with confidence scoring).
- **Context Engine Injection:** The `ContextEngine` now seamlessly pulls in known user preferences from the database during task assembly, passing it along to the routing and planning models.
