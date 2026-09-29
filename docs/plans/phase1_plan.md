# Phase 1: Desktop Experience, Voice, & Memory

This plan covers the implementation of Phase 1 of NewGen (Agent OS), focusing on replacing the Phase 0 Text-only CLI with a full-fledged PyQt6 Desktop UI, Voice interactions, and Preference Memory.

## Proposed Changes

### 1. PyQt6 Desktop Experience
The desktop layer will be built as a strict "dumb UI" that simply routes inputs to `AgentKernel` and reflects events via `EventBus`.

- `app.py`: Main `QApplication` entry point. Wires `qasync` QEventLoop with the `AgentKernel`.
- `overlay.py`: The `OverlayWindow` class. Frameless, translucent, `WindowStaysOnTopHint`. Includes text input field, voice recording state indicator, and a scrolling chat/status log.
- `tray.py`: System tray icon and context menu.
- `hotkey.py`: Global background keyboard listener to show/hide the `OverlayWindow`.
- `dialogs.py`: Confirmation dialogs triggered by `PolicyDecision.CONFIRM` from the kernel.

### 2. Voice Interface Integration
Enabling voice I/O using both Local and Cloud fallback.

- `providers/local/stt.py`: Implements `STTProvider` using Whisper.cpp (or faster Whisper variants) to transcribe audio bytes locally.
- `providers/local/tts.py`: Implements `TTSProvider` using Piper TTS to generate low-latency local speech.
- `experience/audio_manager.py`: Handles microphone stream capture (`pyaudio`), speaker playback, and Local VAD. It routes transcribed text to the kernel, and plays back kernel responses via TTS. 

### 3. Preference Memory
Implementing the start of long-term memory.

- `memory/preference.py`: SQLite-backed storage for user preferences. Stores facts/preferences with confidence scores.
- `core/context_engine.py`: Inject preference memory into the context assembled for the agent, so routing and execution take user preferences into account.
