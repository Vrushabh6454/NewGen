# Phase 3 Implementation Plan: Streaming UI & Piper TTS

Now that Phase 1 (Cloud & Local models + Execution) and Phase 2 (Sandbox & Desktop) are fully stabilized, we are ready for **Phase 3**, which dramatically improves the UX with Streaming and Voice.

## Open Questions

> [!WARNING]
> Since we are using **Piper TTS** (as dictated by the original `plan_1.md`), we need to install the `piper-tts` python package and download a voice model (`.onnx` file). Are you okay with me downloading a lightweight, high-quality Piper voice model into the `models/` folder?

## Proposed Changes

We will implement this by introducing a streaming pipeline from the LLM APIs (both Gemini and Local) all the way up to the PyQt6 Desktop Overlay, and hooking up Piper TTS to read the response.

---

### 1. LLM Providers (Streaming Support)

#### [MODIFY] [providers/gemini/llm.py](file:///d:/project/NewGen/src/newgen/providers/gemini/llm.py)
- Add a new method `generate_stream(prompt: str) -> AsyncGenerator[str, None]`
- Use `await self._client.aio.models.generate_content_stream()` to yield chunks of text.

#### [MODIFY] [providers/local/llm.py](file:///d:/project/NewGen/src/newgen/providers/local/llm.py)
- Add a new method `generate_stream(prompt: str) -> AsyncGenerator[str, None]`
- Use `self._model.create_chat_completion(..., stream=True)` to yield chunks of text instantly as the local Llama 3 model generates them.

---

### 2. Agent Kernel

#### [MODIFY] [core/kernel.py](file:///d:/project/NewGen/src/newgen/core/kernel.py)
- Create a new `process_stream(raw_input: str) -> AsyncGenerator[str, None]` entry point.
- When executing the `respond` action, the kernel will iterate over the LLM's stream and `yield` chunks up to the UI. If the primary LLM fails, it will seamlessly fall back to streaming from the local LLM.
- Non-LLM deterministic actions will just yield a single instantaneous string chunk.

---

### 3. Desktop Overlay UI

#### [MODIFY] [experience/desktop/overlay.py](file:///d:/project/NewGen/src/newgen/experience/desktop/overlay.py)
- Update `handle_input` to iterate over `async for chunk in self.kernel.process_stream(text)`.
- Incrementally append each `chunk` to the `output_field` using `QTextCursor` to create a smooth, real-time typing effect.
- Once the stream finishes, pass the combined string to the `AudioManager`.

---

### 4. Audio Manager (Piper TTS)

#### [MODIFY] [experience/audio_manager.py](file:///d:/project/NewGen/src/newgen/experience/audio_manager.py)
- Add a `speak(text: str)` method.
- Integrate `piper-tts` to generate high-quality offline audio from the text.
- Play the audio using the existing PyAudio playback logic.

## Verification Plan

### Manual Verification
1. Open the UI (`Alt+Space`) and ask: *"Write a 2 paragraph story"*.
2. Verify the text appears instantly and smoothly streams character-by-character.
3. Verify that once the text finishes streaming, Piper TTS automatically reads the story out loud.
