"""Python ↔ JS Bridge — exposes kernel state to the web UI via QWebChannel.

The Bridge object is registered with QWebChannel so JavaScript can:
  - Call Python methods (submitCommand, toggleMic, handleAction)
  - Receive signals when UI state changes (stateChanged, responseChunk, etc.)

All kernel processing happens in Python; the JS side is purely presentational.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot, QTimer
from qasync import asyncSlot

logger = logging.getLogger(__name__)


class WebBridge(QObject):
    """QWebChannel bridge between Python kernel and the HTML/JS overlay."""
    
    # Signals emitted to JS
    stateChanged = pyqtSignal(str)       # JSON-serialized UISnapshot
    responseChunk = pyqtSignal(str)      # Streaming LLM response chunks
    streamFinished = pyqtSignal(str)     # Full response text when done
    desktopContextChanged = pyqtSignal(str)  # JSON desktop info update
    
    def __init__(self, kernel, overlay_window) -> None:
        super().__init__()
        self._kernel = kernel
        self._overlay = overlay_window
        self._current_task_id: str | None = None
        self._confirmation_future: asyncio.Future | None = None
        self._process_command_future: asyncio.Task | None = None
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        
        # Import here to avoid circular
        from newgen.experience.desktop.ui_state import UIStateMachine, UIState
        self._state_machine = UIStateMachine()
        self._UIState = UIState
        
        # Desktop context polling timer
        self._context_timer = QTimer()
        self._context_timer.timeout.connect(self._poll_desktop_context)
        self._context_timer.start(3000)  # Every 3 seconds
        
        # Wire kernel event bus
        self._wire_events()
        
    def _wire_events(self) -> None:
        """Subscribe to kernel events to drive UI state changes."""
        bus = self._kernel._event_bus
        from newgen.events.event_bus import EventType
        
        async def on_task_started(event):
            self._current_task_id = event.data.get("task_id")
            
        async def on_tool_executing(event):
            action = event.data.get("action", "")
            target = event.data.get("target", "")
            task = self._kernel.get_task(self._current_task_id) if self._current_task_id else None
            step_num = task.current_step if task else 0
            total_steps = len(task.plan.steps) if task and task.plan else 0
            
            snap = self._state_machine.transition(
                self._UIState.EXECUTING,
                step_info=f"{action} → {target}" if target else action,
                step_num=step_num,
                total_steps=total_steps,
            )
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            
        async def on_task_completed(event):
            result = event.data.get("result", "Task completed")
            snap = self._state_machine.transition(
                self._UIState.COMPLETED,
                result=result[:120] if len(result) > 120 else result,
            )
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            
        async def on_task_failed(event):
            error = event.data.get("error", "Unknown error")
            snap = self._state_machine.transition(
                self._UIState.ERROR,
                error=error,
            )
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            
        bus.subscribe(EventType.TASK_STARTED, on_task_started)
        bus.subscribe(EventType.TOOL_EXECUTING, on_tool_executing)
        bus.subscribe(EventType.TASK_COMPLETED, on_task_completed)
        bus.subscribe(EventType.TASK_FAILED, on_task_failed)
    
    def _poll_desktop_context(self) -> None:
        """Periodically fetch active window info from accessibility layer."""
        try:
            accessibility = self._kernel._accessibility
            if not accessibility.is_available:
                return
                
            tree = accessibility.get_focused_window_tree(max_depth=1)
            if tree and tree.name:
                import ctypes
                user32 = ctypes.windll.user32
                w = user32.GetSystemMetrics(0)
                h = user32.GetSystemMetrics(1)
                
                self._state_machine.update_desktop_context(
                    active_window=tree.name[:60],
                    window_detail=f"PID {tree.process_id}" if tree.process_id else "",
                    resolution=f"{w} × {h}",
                )
                
                context_data = {
                    "activeWindow": tree.name[:60],
                    "windowDetail": f"PID {tree.process_id}" if tree.process_id else "",
                    "resolution": f"{w} × {h}",
                    "windowClass": tree.class_name[:40] if tree.class_name else "",
                }
                self.desktopContextChanged.emit(json.dumps(context_data))
        except Exception as e:
            logger.debug("Desktop context poll failed: %s", e)
    
    @pyqtSlot(str)
    def submitCommand(self, text: str) -> None:
        """Called from JS when user submits a command."""
        text = text.strip()
        if not text:
            return
            
        logger.info("Overlay command received: %s", text[:80])
        
        # Transition to understanding state
        snap = self._state_machine.transition(
            self._UIState.UNDERSTANDING,
            command=text,
        )
        self.stateChanged.emit(json.dumps(snap.to_dict()))
        
        # Stop any ongoing speech
        if hasattr(self._overlay, '_app') and hasattr(self._overlay._app, 'audio_manager'):
            self._overlay._app.audio_manager.stop_speaking()
        
        # Process asynchronously
        self._process_command_future = asyncio.create_task(self._process_command(text))
    
    async def _process_command(self, text: str) -> None:
        """Process a command through the kernel, streaming results to the UI."""
        try:
            # Brief perceiving state
            snap = self._state_machine.transition(self._UIState.PERCEIVING)
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            await asyncio.sleep(0.3)
            
            # Planning state
            snap = self._state_machine.transition(self._UIState.PLANNING, target=text[:30])
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            
            import re
            import difflib
            
            def clean_for_tts(t: str) -> str:
                t = re.sub(r"```.*?```", " I've put the code on screen. ", t, flags=re.S)
                t = re.sub(r"https?://\S+", "", t)
                t = re.sub(r"[*_#>`]", "", t)
                t = re.sub(r"^\s*(\d+\.|[-•])\s+", "", t, flags=re.M)
                return t.strip()
                
            full_text = ""
            tts_buffer = ""
            chunk_count = 0
            sentences_spoken = 0
            
            has_speak_tag = False
            in_speak_tag = False
            fallback_triggered = False
            
            async for chunk in self._kernel.process_stream(text):
                await self._pause_event.wait()
                
                if chunk == "__EXIT__":
                    from PyQt6.QtWidgets import QApplication
                    QApplication.quit()
                    return
                    
                if chunk.startswith("[QUESTION]"):
                    question_text = chunk.replace("[QUESTION]", "").strip()
                    snap = self._state_machine.transition(self._UIState.AWAITING_INPUT, question=question_text)
                    self.stateChanged.emit(json.dumps(snap.to_dict()))
                    return  # Awaiting input pauses execution; wait for next submitCommand
                    
                if "[Replanning" in chunk:
                    m = re.search(r"\[Replanning (\d+)/(\d+)\]", chunk)
                    if m:
                        snap = self._state_machine.transition(
                            self._UIState.REPLANNING, 
                            attempt=int(m.group(1)), 
                            max_attempts=int(m.group(2))
                        )
                    else:
                        snap = self._state_machine.transition(self._UIState.REPLANNING)
                    self.stateChanged.emit(json.dumps(snap.to_dict()))
                    
                full_text += chunk
                self.responseChunk.emit(chunk)
                chunk_count += 1
                
                # Step 6: Fallback & Step 2: Stream Split
                if not has_speak_tag and not fallback_triggered:
                    if "<speak>" in full_text:
                        has_speak_tag = True
                        in_speak_tag = True
                        tts_buffer = full_text.split("<speak>", 1)[1]
                    elif chunk_count > 40:
                        fallback_triggered = True
                        safe_text = re.sub(r"```.*?```", " I've put the code on screen. ", full_text, flags=re.S)
                        match = re.search(r'^.*?[.!?\n]', safe_text)
                        if match:
                            sentence = match.group(0).strip()
                            cleaned = clean_for_tts(sentence)
                            if cleaned and hasattr(self._overlay, '_app'):
                                self._overlay._app.audio_manager.queue_speak(cleaned)
                                sentences_spoken += 1
                                if len(safe_text) > match.end() + 10:
                                    self._overlay._app.audio_manager.queue_speak("The rest is on your screen.")
                elif in_speak_tag:
                    tts_buffer += chunk
                
                # Step 3: Sentence-level TTS streaming
                if in_speak_tag or (has_speak_tag and "</speak>" in tts_buffer):
                    just_closed = False
                    if "</speak>" in tts_buffer:
                        in_speak_tag = False
                        tts_buffer = tts_buffer.split("</speak>", 1)[0]
                        just_closed = True
                        
                    match = re.search(r'(?<!\bMr)(?<!\bDr)(?<!\bMs)(?<!\bMrs)(?<!\b[A-Z])(?<=[.!?\n])\s+', tts_buffer)
                    while match:
                        split_idx = match.end()
                        sentence = tts_buffer[:split_idx].strip()
                        cleaned = clean_for_tts(sentence)
                        if cleaned and hasattr(self._overlay, '_app'):
                            if sentences_spoken == 0 and difflib.SequenceMatcher(None, cleaned.lower(), text.lower()).ratio() > 0.8:
                                pass # Discard echoed question
                            else:
                                self._overlay._app.audio_manager.queue_speak(cleaned)
                                sentences_spoken += 1
                        tts_buffer = tts_buffer[split_idx:]
                        match = re.search(r'(?<!\bMr)(?<!\bDr)(?<!\bMs)(?<!\bMrs)(?<!\b[A-Z])(?<=[.!?\n])\s+', tts_buffer)
                        
                    if just_closed and tts_buffer.strip():
                        cleaned = clean_for_tts(tts_buffer.strip())
                        if cleaned and hasattr(self._overlay, '_app'):
                            if sentences_spoken == 0 and difflib.SequenceMatcher(None, cleaned.lower(), text.lower()).ratio() > 0.8:
                                pass
                            else:
                                self._overlay._app.audio_manager.queue_speak(cleaned)
                                sentences_spoken += 1
                        tts_buffer = ""
            
            # Flush remaining TTS buffer
            if in_speak_tag and tts_buffer.strip() and hasattr(self._overlay, '_app'):
                cleaned = clean_for_tts(tts_buffer.strip())
                if cleaned:
                    if sentences_spoken == 0 and difflib.SequenceMatcher(None, cleaned.lower(), text.lower()).ratio() > 0.8:
                        pass
                    else:
                        self._overlay._app.audio_manager.queue_speak(cleaned)
            
            self.streamFinished.emit(full_text)
            
            # Fix 3: Second fallback if the LLM put the answer outside the tag
            if sentences_spoken == 0:
                safe_text = re.sub(r'<\/?speak>', '', full_text).strip()
                if 0 < len(safe_text) < 200 and "```" not in safe_text and "http" not in safe_text:
                    cleaned = clean_for_tts(safe_text)
                    if cleaned and hasattr(self._overlay, '_app'):
                        if difflib.SequenceMatcher(None, cleaned.lower(), text.lower()).ratio() < 0.8:
                            self._overlay._app.audio_manager.queue_speak(cleaned)
            
            # Check final status
            final_status = "completed"
            if self._current_task_id:
                task_state = self._kernel.get_task(self._current_task_id)
                if task_state:
                    from newgen.task.task_state import TaskStatus
                    if task_state.status == TaskStatus.FAILED:
                        final_status = "error"
            
            if final_status == "error":
                snap = self._state_machine.transition(self._UIState.ERROR, error=full_text[:120] if full_text else "Failed")
            else:
                snap = self._state_machine.transition(
                    self._UIState.COMPLETED,
                    result=full_text[:120] if full_text else "Done",
                )
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            
        except asyncio.CancelledError:
            logger.info("Command processing cancelled by user.")
            if hasattr(self, '_overlay') and self._overlay and hasattr(self._overlay, '_app') and hasattr(self._overlay._app, 'audio_manager'):
                self._overlay._app.audio_manager.stop_speaking()
            raise
        except Exception as e:
            logger.error("Command processing error: %s", e)
            snap = self._state_machine.transition(self._UIState.ERROR, error=str(e))
            self.stateChanged.emit(json.dumps(snap.to_dict()))
    
    @pyqtSlot()
    def activate(self) -> None:
        """Called from JS when user clicks the idle glyph."""
        snap = self._state_machine.transition(self._UIState.ACTIVATED)
        self.stateChanged.emit(json.dumps(snap.to_dict()))
    
    @pyqtSlot()
    def deactivate(self) -> None:
        """Called from JS when user presses Escape."""
        snap = self._state_machine.transition(self._UIState.IDLE)
        self.stateChanged.emit(json.dumps(snap.to_dict()))
        
    @pyqtSlot()
    def hideWindow(self) -> None:
        """Called from JS to hide the full-screen Qt window."""
        if hasattr(self, '_overlay') and self._overlay:
            self._overlay.hide()
    
    @pyqtSlot()
    def startListening(self) -> None:
        """Called from JS when user clicks the mic button."""
        snap = self._state_machine.transition(self._UIState.LISTENING)
        self.stateChanged.emit(json.dumps(snap.to_dict()))
        # TODO: Wire to AudioManager.record_until_silence + STT
    
    @pyqtSlot()
    def stopListening(self) -> None:
        """Called from JS when user clicks mic again to stop."""
        snap = self._state_machine.transition(self._UIState.ACTIVATED)
        self.stateChanged.emit(json.dumps(snap.to_dict()))
    
    @pyqtSlot(str)
    def handleAction(self, action: str) -> None:
        """Called from JS when user clicks an action button."""
        logger.info("UI action: %s", action)
        
        if action == "pause":
            self._pause_event.clear()
            snap = self._state_machine.transition(self._UIState.PAUSED)
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            
        elif action == "resume":
            self._pause_event.set()
            snap = self._state_machine.transition(self._UIState.EXECUTING)
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            
        elif action == "cancel" or action == "dismiss":
            self._pause_event.set()
            if self._process_command_future:
                self._process_command_future.cancel()
                
            from newgen.events.event_bus import Event, EventType
            if hasattr(self, '_current_task_id') and self._current_task_id:
                # Fire INTERRUPTED to the kernel
                asyncio.create_task(
                    self._kernel._event_bus.publish(
                        Event(type=EventType.TASK_INTERRUPTED, data={"task_id": self._current_task_id})
                    )
                )
            snap = self._state_machine.transition(self._UIState.IDLE)
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            if hasattr(self, '_overlay') and self._overlay:
                self._overlay.hide()
            
        elif action == "restart":
            self._pause_event.set()
            snap = self._state_machine.transition(self._UIState.ACTIVATED)
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            
        elif action == "retry":
            self._pause_event.set()
            snap = self._state_machine.transition(self._UIState.RECOVERY)
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            
        elif action == "confirm":
            if self._confirmation_future and not self._confirmation_future.done():
                self._confirmation_future.set_result(True)
            snap = self._state_machine.transition(self._UIState.EXECUTING)
            self.stateChanged.emit(json.dumps(snap.to_dict()))
            
        elif action == "deny":
            if self._confirmation_future and not self._confirmation_future.done():
                self._confirmation_future.set_result(False)
            snap = self._state_machine.transition(self._UIState.IDLE)
            self.stateChanged.emit(json.dumps(snap.to_dict()))
    
    @pyqtSlot(str)
    def setAccent(self, accent: str) -> None:
        """Called from JS when user changes accent color."""
        logger.debug("Accent changed to: %s", accent)
    
    @pyqtSlot(result=str)
    def getSystemStatus(self) -> str:
        """Return system status as JSON for the settings panel."""
        try:
            status = {
                "accessibility": self._kernel._accessibility.is_available,
                "ocr": self._kernel._ocr.is_available,
                "primaryLLM": self._kernel._primary_llm.get_name() if self._kernel._primary_llm else None,
                "fallbackLLM": self._kernel._fallback_llm.get_name() if self._kernel._fallback_llm else None,
                "visionProvider": self._kernel._vision_provider.get_name() if self._kernel._vision_provider else None,
                "online": self._kernel._router.is_online,
                "tasksInMemory": self._kernel._memory.working.task_count,
            }
        except Exception as e:
            status = {"error": str(e)}
        return json.dumps(status)
    
    @pyqtSlot(result=str)
    def getTaskHistory(self) -> str:
        """Return recent task history as JSON."""
        try:
            tasks = []
            for tid, task in list(self._kernel._tasks.items())[-10:]:
                tasks.append({
                    "id": tid[:8],
                    "input": task.raw_input[:60],
                    "status": task.status.value if task.status else "unknown",
                    "result": (task.result[:80] if task.result else ""),
                    "created": task.created_at.isoformat() if task.created_at else "",
                })
            return json.dumps(tasks)
        except Exception as e:
            return json.dumps([])
    
    async def request_confirmation(self, action: str, target: str) -> bool:
        """Show confirmation dialog in the overlay UI instead of a native dialog."""
        loop = asyncio.get_event_loop()
        self._confirmation_future = loop.create_future()
        
        snap = self._state_machine.transition(
            self._UIState.CONFIRMATION,
            action_title=f"Allow '{action}' on '{target}'?",
        )
        self.stateChanged.emit(json.dumps(snap.to_dict()))
        
        try:
            return await asyncio.wait_for(self._confirmation_future, timeout=30.0)
        except asyncio.TimeoutError:
            return False
        finally:
            self._confirmation_future = None
