"""Bridge between the AgentKernel and the desktop notch.

The notch (notch.py) is purely presentational. Everything it shows comes from
this object's Qt signals, and everything the user does comes back through its
slots. The contract is documented in docs/plans/plan_2.md ("Bridge ↔ notch").

Responsibilities:
  - run commands through the kernel, one at a time, queueing extra ones
  - stream replies to the UI and to text-to-speech (sentence by sentence)
  - approvals (confirmation cards, "allow for this session")
  - result cards from tool results
  - voice: mic sessions, wake word, barge-in, level meter for the waveform
  - quick actions on selected text (hotkey → explain / translate / rewrite / summarize)
  - settings, suggestions and history for the notch panels
  - background notifications when a task finishes while the notch is collapsed
"""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
import difflib
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any

from PyQt6.QtCore import QMetaObject, QObject, Qt, QTimer, QUrl, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QDesktopServices

from newgen.core.contracts import ConfirmationRequest, ConfirmationResult
from newgen.experience.voice.replies import (
    classify_reply,
    is_dismissal,
    is_stop_request,
    strip_wake_phrase,
    system_phrase,
)

logger = logging.getLogger(__name__)

_SPEAK_TAG = re.compile(r"</?speak>")
_SENTENCE_END = re.compile(r"(?<!\bMr)(?<!\bDr)(?<!\bMs)(?<!\bMrs)(?<!\b[A-Z])(?<=[.!?\n])\s+")

_ONLY_TEXT = " Reply with only the new text, nothing before or after it."
QUICK_ACTIONS: dict[str, str] = {
    "explain": "Explain the selected text clearly and briefly.",
    "translate": "Translate the selected text to English (or to Hindi if it is already in English)." + _ONLY_TEXT,
    "rewrite": "Rewrite the selected text so it is clearer and more polished, keeping its meaning." + _ONLY_TEXT,
    "grammar": "Fix the spelling and grammar of the selected text, changing nothing else." + _ONLY_TEXT,
    "shorter": "Make the selected text shorter, keeping what matters." + _ONLY_TEXT,
    "professional": "Rewrite the selected text in a polite, professional tone." + _ONLY_TEXT,
    "summarize": "Summarize the selected text in a few bullet points.",
}
# Actions whose answer can go back in place of the selection
WRITING_ACTIONS = {"translate", "rewrite", "grammar", "shorter", "professional"}
_FENCED = re.compile(r"^```[\w-]*\n(.*?)\n```$", re.S)


def result_text(full_text: str) -> str:
    """The answer as plain text for pasting: no speech tags, no wrapping code fence."""
    text = _SPEAK_TAG.sub("", full_text).strip()
    m = _FENCED.match(text)
    return m.group(1).strip() if m else text

# Settings exposed to the notch (camelCase) → Settings field
_SETTING_FIELDS: dict[str, str] = {
    "voiceEnabled": "voice_enabled",
    "wakeWordEnabled": "wake_word_enabled",
    "wakeWord": "wake_word",
    "ttsEnabled": "tts_enabled",
    "bargeIn": "barge_in_enabled",
    "ttsVoice": "tts_voice",
    "ttsSpeed": "tts_speed",
    "followUp": "voice_follow_up",
    "voiceApprovals": "voice_approvals",
    "accent": "accent",
    "position": "ui_position",
    "monitor": "ui_monitor",
    "notchOffset": "ui_offset",
    "theme": "theme",
    "reducedMotion": "reduced_motion",
    "edgeGlow": "edge_glow_enabled",
    "highlight": "highlight_enabled",
    "fileIndexEnabled": "file_index_enabled",
    "agentPrimary": "agent_primary",
}


def _wake_label(wake: str) -> str:
    """'hey_newgen' → 'Hey NewGen · Sleep NewGen · Shutdown NewGen', 'hey_jarvis' → 'Hey Jarvis'."""
    if wake.lower() in ("hey_newgen", "newgen"):
        return "Hey NewGen · Sleep NewGen · Shutdown NewGen"
    return " ".join(w.capitalize() if w.islower() else w
                    for w in os.path.basename(wake).replace("_", " ").replace(".onnx", "").split())


def clean_for_tts(text: str) -> str:
    text = re.sub(r"```.*?```", " I've put the code on screen. ", text, flags=re.S)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_#>`]", "", text)
    text = re.sub(r"^\s*(\d+\.|[-•])\s+", "", text, flags=re.M)
    return text.strip()


_APPROVAL_PHRASES = {
    "python.run": "run some Python code",
    "python.run_file": "run a Python script",
    "powershell.run": "run a PowerShell script",
    "terminal.run": "run a command",
    "file.write": "save a file",
    "file.append": "change a file",
    "file.delete": "delete a file",
    "file.move": "move a file",
    "file.copy": "copy a file",
}


def _approval_phrase(action: str, target: str = "") -> str:
    """Spoken wording for an approval request: "python.run" → "run some Python code",
    "file.write" on C:/x/table.py → "save table.py"."""
    if action in _APPROVAL_PHRASES:
        phrase = _APPROVAL_PHRASES[action]
        name = os.path.basename(str(target or "").replace("\\", "/").rstrip("/"))
        if name and len(name) <= 40 and (action.startswith("file.") or action == "python.run_file"):
            phrase = phrase.replace("a file", name).replace("a Python script", name)
        return phrase
    if action.startswith("mcp."):
        return "use an external tool"
    return "do that"


class _SpeechStreamer:
    """Turns a streamed reply into spoken sentences as it arrives.

    Speaks what's inside <speak>…</speak>; if the model forgot the tag, speaks
    the first sentence after enough text has arrived, and never echoes the
    user's own question back.
    """

    def __init__(self, speak: Any, question: str) -> None:
        self._speak = speak
        self._question = question.lower()
        self.full = ""
        self._buffer = ""
        self._in_tag = False
        self._seen_tag = False
        self._fallback = False
        self.spoken = 0
        self._chunks = 0

    def _say(self, sentence: str) -> None:
        cleaned = clean_for_tts(sentence)
        if not cleaned:
            return
        if self.spoken == 0 and difflib.SequenceMatcher(None, cleaned.lower(), self._question).ratio() > 0.8:
            return  # the model repeated the question
        self._speak(cleaned)
        self.spoken += 1

    def feed(self, chunk: str) -> None:
        self.full += chunk
        self._chunks += 1
        if not self._seen_tag and not self._fallback:
            if "<speak>" in self.full:
                self._seen_tag = self._in_tag = True
                self._buffer = self.full.split("<speak>", 1)[1]
            elif self._chunks > 40:
                self._fallback = True
                safe = re.sub(r"```.*?```", " I've put the code on screen. ", self.full, flags=re.S)
                match = re.search(r"^.*?[.!?\n]", safe)
                if match:
                    self._say(match.group(0))
                    if len(safe) > match.end() + 10:
                        self._speak("The rest is on your screen.")
                return
            else:
                return
        elif self._in_tag:
            self._buffer += chunk

        if not self._in_tag and "</speak>" not in self._buffer:
            return
        closed = False
        if "</speak>" in self._buffer:
            self._in_tag = False
            self._buffer = self._buffer.split("</speak>", 1)[0]
            closed = True
        match = _SENTENCE_END.search(self._buffer)
        while match:
            self._say(self._buffer[: match.end()])
            self._buffer = self._buffer[match.end():]
            match = _SENTENCE_END.search(self._buffer)
        if closed and self._buffer.strip():
            self._say(self._buffer)
            self._buffer = ""

    def finish(self) -> None:
        if self._in_tag and self._buffer.strip():
            self._say(self._buffer)
            self._buffer = ""
        if self.spoken == 0:
            plain = _SPEAK_TAG.sub("", self.full).strip()
            if 0 < len(plain) < 200 and "```" not in plain and "http" not in plain:
                self._say(plain)


class WebBridge(QObject):
    """Kernel ↔ notch bridge (the name is historical; there is no web view any more)."""

    # ---- signals to the UI
    stateChanged = pyqtSignal(str)             # JSON UISnapshot
    responseChunk = pyqtSignal(str)
    streamFinished = pyqtSignal(str)
    desktopContextChanged = pyqtSignal(str)
    audioLevel = pyqtSignal(float)             # 0..1 while listening / speaking
    speakingChanged = pyqtSignal(bool)
    resultCard = pyqtSignal(str)               # JSON card
    taskFinishedInBackground = pyqtSignal(str)  # JSON {task_id, title, ok}
    queueChanged = pyqtSignal(int)
    settingsChanged = pyqtSignal(str)          # JSON settings dict
    highlightTarget = pyqtSignal(str)          # JSON {x,y,w,h,label,ms} (handled by app.py)
    keywordHeard = pyqtSignal(str)             # from the keyword listener's thread → onKeyword
    jobsChanged = pyqtSignal(str)              # JSON {jobs: [...], running, needs_you} (jobs.py)

    def __init__(self, kernel: Any, overlay_window: Any, settings: Any = None, audio_manager: Any = None) -> None:
        super().__init__()
        self._kernel = kernel
        self._overlay = overlay_window
        self._settings = settings
        self._audio = audio_manager
        self._current_task_id: str | None = None
        self._confirmation_future: asyncio.Future | None = None
        self._process_command_future: asyncio.Task | None = None
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        self._last_command: str = ""
        self._last_context_json: str = ""
        self._queue: deque[tuple[str, str | None, bool]] = deque()  # (text, context, spoken)
        # Tasks: one in front (drives the notch), up to two in the background (jobs.py)
        from newgen.experience.desktop.jobs import JobBoard

        self._jobs = JobBoard()
        self._offer_job: Any = None    # front job showing "keep waiting / do something else"
        self._answer_job: Any = None   # job whose question the user's next message answers
        self._quick_text: str = ""
        self._quick_mode = False       # the quick-action offer is up: typed text is an instruction for it
        self._quick_result = ""        # the last writing result, for "Replace selection"
        self._last_finished_title: str = ""
        self._wake_listener: Any = None
        self._notify: Any = None  # callable(title, body) → tray notification
        self._on_settings_applied: Any = None  # callable(settings) set by app.py

        # Voice input session state (mic button)
        self._voice_task: asyncio.Task | None = None
        self._voice_stop_event: threading.Event | None = None
        self._voice_recording = False
        self._voice_follow_up = False  # the open session is a follow-up window (the wake phrase may restart it)
        self._local_stt = None
        # Hands-free conversation: did the current command come from the user's voice? Then
        # approvals and questions are answered by voice, and NewGen listens for a follow-up.
        self._voice_turn = False
        self._follow_up_task: asyncio.Task | None = None
        self._reply_stop_event: threading.Event | None = None  # a short yes/no recording
        self._last_snap: dict[str, Any] = {}

        from newgen.experience.desktop.ui_state import UIState, UIStateMachine

        self._state_machine = UIStateMachine()
        self._UIState = UIState

        self._context_timer = QTimer()
        self._context_timer.timeout.connect(self._poll_desktop_context)
        self._context_timer.start(3000)

        self._wake_timer = QTimer()
        self._wake_timer.timeout.connect(self._wake_watchdog)
        self._wake_timer.start(2000)

        self._level_last_emit = 0.0
        self.keywordHeard.connect(self.onKeyword)  # queued: the listener emits from its own thread
        controls = getattr(kernel, "_system_controls", None)
        if controls is not None:
            # "Close NewGen" (tool newgen.quit): finish the reply, then quit
            controls.quit_newgen = lambda: asyncio.get_event_loop().call_later(
                1.0, lambda: asyncio.ensure_future(self._quit_after_goodbye()))
        self._wire_events()
        self._wire_audio()

    # ------------------------------------------------------------------ wiring

    def set_notifier(self, notify: Any) -> None:
        """notify(title: str, body: str) shows a system notification (tray)."""
        self._notify = notify

    def set_settings_listener(self, callback: Any) -> None:
        """callback(settings) runs after any setting changes (app wires glow / wake word)."""
        self._on_settings_applied = callback

    def set_wake_listener(self, listener: Any) -> None:
        self._wake_listener = listener

    def _wire_events(self) -> None:
        bus = self._kernel._event_bus
        from newgen.events.event_bus import EventType

        async def on_task_started(event: Any) -> None:
            tid = event.data.get("task_id")
            if tid and self._jobs.by_task(tid) is None:
                self._jobs.assign_task(tid)  # kernels that can't report the task directly
            front = self._jobs.front
            if front is None or front.task_id == tid:
                self._current_task_id = tid

        async def on_tool_executing(event: Any) -> None:
            action = event.data.get("action", "")
            target = event.data.get("target", "")
            info = f"{action} → {target}" if target else action
            tid = event.data.get("task_id")
            job = self._jobs.by_task(tid) if tid else self._jobs.front
            if job is not None:
                job.steps += 1
                job.step = info
                if job is not self._jobs.front:  # a background task: progress goes to the tasks list
                    self._jobs_changed()
                    return
            task = self._kernel.get_task(self._current_task_id) if self._current_task_id else None
            step_num = job.steps if job is not None else (task.current_step if task else 0)
            total_steps = len(task.plan.steps) if task and task.plan else 0
            self._emit_state(
                self._UIState.EXECUTING,
                step_info=info,
                step_num=step_num,
                total_steps=total_steps,
                **self._offer_extra(job),
            )
            self._jobs_changed()

        async def on_tool_completed(event: Any) -> None:
            result = event.data.get("result")
            if result:
                card = json.dumps(self._card_for(event.data))
                job = self._jobs.by_task(event.data.get("task_id"))
                if job is not None and job is not self._jobs.front:
                    job.cards.append(card)  # shown when the user opens that task
                    return
                self.resultCard.emit(card)

        async def on_highlight(event: Any) -> None:
            if self._settings is not None and not getattr(self._settings, "highlight_enabled", True):
                return
            self.highlightTarget.emit(json.dumps(event.data))

        async def on_waiting(event: Any) -> None:
            if self._is_collapsed():
                self._toast(event.data.get("task_id", ""), "NewGen has a question for you", ok=True)

        async def on_reminder(event: Any) -> None:
            text = str(event.data.get("text", "")).strip() or "your reminder"
            late = " (missed while NewGen was closed)" if event.data.get("late") else ""
            self._toast(str(event.data.get("id", "")), f"Reminder: {text}{late}", ok=True)
            self._speak(f"Reminder: {text}")

        bus.subscribe(EventType.TASK_STARTED, on_task_started)
        bus.subscribe(EventType.TOOL_EXECUTING, on_tool_executing)
        bus.subscribe(EventType.TOOL_COMPLETED, on_tool_completed)
        bus.subscribe(EventType.TARGET_HIGHLIGHT, on_highlight)
        bus.subscribe(EventType.TASK_WAITING_FOR_INPUT, on_waiting)
        bus.subscribe(EventType.REMINDER_DUE, on_reminder)

    def _wire_audio(self) -> None:
        audio = self._audio_manager()
        if audio is None:
            return
        try:
            if hasattr(audio, "set_level_callback"):
                audio.set_level_callback(self._on_audio_level)
            if hasattr(audio, "set_speaking_callback"):
                audio.set_speaking_callback(self._on_speaking)
            self._apply_tts_settings(audio)
        except Exception as e:
            logger.debug("Audio wiring: %s", e)

    def _apply_tts_settings(self, audio: Any) -> None:
        tts_on = getattr(self._settings, "tts_enabled", True) if self._settings else True
        barge = getattr(self._settings, "barge_in_enabled", True) if self._settings else True
        if hasattr(audio, "mute"):
            audio.mute = not tts_on
        if self._settings is not None and hasattr(audio, "configure_voice"):
            audio.configure_voice(str(getattr(self._settings, "tts_engine", "kokoro")),
                                  str(getattr(self._settings, "tts_voice", "af_heart")),
                                  float(getattr(self._settings, "tts_speed", 1.0) or 1.0))
        if hasattr(audio, "enable_barge_in"):
            if tts_on and barge:
                audio.enable_barge_in(self._on_barge_in)
            elif hasattr(audio, "disable_barge_in"):
                audio.disable_barge_in()

    # audio-thread callbacks → Qt signals (queued delivery to the UI thread)
    def _on_audio_level(self, level: float) -> None:
        now = time.monotonic()
        if now - self._level_last_emit < 0.04:
            return
        self._level_last_emit = now
        self.audioLevel.emit(float(max(0.0, min(1.0, level))))

    def _on_speaking(self, speaking: bool) -> None:
        self.speakingChanged.emit(bool(speaking))
        self._wake_hold("speaking", speaking)

    def _wake_hold(self, reason: str, on: bool) -> None:
        """Pause (on=True) or release the wake word for one reason: "speaking", "command", "listening"."""
        listener = self._wake_listener
        if listener is None:
            return
        logger.info("Wake word %s '%s'", "pause" if on else "resume", reason)
        try:
            if hasattr(listener, "hold"):
                listener.hold(reason) if on else listener.release(reason)
            else:  # a plain pause()/resume() listener
                listener.pause() if on else listener.resume()
        except Exception as e:
            logger.debug("Wake word %s(%s) failed: %s", "hold" if on else "release", reason, e)

    def _wake_watchdog(self) -> None:
        """Release wake-word holds whose reason is gone (safety net against a missed callback)."""
        listener = self._wake_listener
        if listener is None or not hasattr(listener, "holds"):
            return
        holds = listener.holds()
        if not holds:
            return
        audio = self._audio_manager()
        if "speaking" in holds and getattr(audio, "speaking", False) and hasattr(audio, "_speaking_end_check"):
            audio._speaking_end_check()  # no-op while anything is still queued or playing
        stale = {
            "speaking": not bool(getattr(audio, "speaking", False)),
            "command": not self._busy(),
            "listening": not self._voice_active() and self._reply_stop_event is None,
            "follow_up": not self._voice_active(),
        }
        for reason in holds:
            if stale.get(reason):
                logger.info("Wake word: releasing stale '%s' pause", reason)
                self._wake_hold(reason, False)

    def _on_barge_in(self) -> None:
        """The user talked over NewGen: stop speaking and listen (from the audio thread)."""
        QMetaObject.invokeMethod(self, "onBargeIn", Qt.ConnectionType.QueuedConnection)

    @pyqtSlot()
    def onBargeIn(self) -> None:
        # Never a toggle: "Hey NewGen" (or the mic button) may already have started listening to
        # this very speech, and startListening() on an open session would stop that recording.
        if self._voice_active():
            return
        self.startListening()

    @pyqtSlot()
    def onWakeWord(self) -> None:
        """Wake word detected (marshalled to the UI thread by app.py)."""
        if self._voice_active():
            return
        try:
            self._overlay.expand_by_user(focus=False)
        except Exception:
            pass
        self.startListening()

    @pyqtSlot(str)
    def onKeyword(self, kind: str) -> None:
        """A voice phrase: "wake" (Hey NewGen), "sleep" (Sleep NewGen), "shutdown" (Shutdown NewGen).

        "Hey NewGen" always starts listening: it interrupts NewGen if it's talking, and a
        command given while a task runs is queued after it.
        """
        kind, _, command = kind.partition(":")
        logger.info("Voice phrase: %s%s", kind, " + command" if command else "")
        if kind == "wake":
            if self._settings is not None and not getattr(self._settings, "voice_enabled", True):
                logger.info("Ignoring the wake phrase: voice input is off in settings")
                return
            if self._voice_active():
                if not self._voice_follow_up:
                    logger.info("Ignoring the wake phrase: already listening")
                    return
                # Saying "Hey NewGen" in the follow-up window starts a fresh request.
                self._cancel_voice()
            self._stop_speaking()
            self._cancel_follow_up()
            try:
                self._overlay.expand_by_user(focus=False)
            except Exception:
                pass
            if command:  # "Hey NewGen, open Notepad" heard in one go: run it
                self._submit(command, spoken=True)
            else:
                self._start_voice(from_wake=True)
        elif kind == "sleep":
            self.handleAction("dismiss")  # stop talking, listening and the task; collapse to the pill
            self._speak("Going to sleep.")
        elif kind == "shutdown":
            self.handleAction("dismiss")
            self._speak("Shutting down. Bye!")
            self._follow_up_task = asyncio.create_task(self._quit_after_goodbye())

    async def _quit_after_goodbye(self) -> None:
        audio = self._audio_manager()
        if audio is not None:
            await self._wait_until_quiet(audio, timeout=5.0)
        from PyQt6.QtWidgets import QApplication

        logger.info("Shutting down (voice command)")
        QApplication.quit()

    def _take_wake_audio(self) -> bytes:
        """What the user said right after "Hey NewGen", before the recorder started."""
        take = getattr(self._wake_listener, "take_audio_since_wake", None)
        try:
            return take() if callable(take) else b""
        except Exception:
            return b""

    # ------------------------------------------------------------------ helpers

    def _audio_manager(self) -> Any:
        if self._audio is not None:
            return self._audio
        app = getattr(self._overlay, "_app", None) if self._overlay else None
        return getattr(app, "audio_manager", None) if app else None

    def _emit_state(self, state: Any, headline: str | None = None, buttons: list[dict[str, Any]] | None = None, **kwargs: Any) -> None:
        snap = self._state_machine.transition(state, **kwargs)
        if headline:
            snap.headline = headline
        if buttons is not None:
            snap.buttons = buttons
        snap_dict = snap.to_dict()
        snap_dict["queued"] = len(self._queue)
        # A voice conversation (spoken command, or the mic is open): the notch stays compact,
        # showing the waveform and the steps rather than the text box and the full reply.
        snap_dict["voice"] = bool(self._voice_turn) or state == self._UIState.LISTENING
        self._last_snap = snap_dict
        self.stateChanged.emit(json.dumps(snap_dict))

    def _restore_state(self, state: Any, snap: dict[str, Any]) -> None:
        """Show an earlier snapshot again (the reply, or the question) after a silent follow-up."""
        if not snap:
            self._emit_state(self._UIState.ACTIVATED)
            return
        self._state_machine._current_state = state
        snap = {**snap, "queued": len(self._queue)}
        self._last_snap = snap
        self.stateChanged.emit(json.dumps(snap))

    def _is_collapsed(self) -> bool:
        mode = getattr(self._overlay, "mode", None)
        if mode is None:
            return not (self._overlay and self._overlay.isVisible())
        value = getattr(mode, "value", mode)
        return str(value) == "pill"

    def _speak(self, text: str) -> None:
        audio = self._audio_manager()
        if audio is not None:
            try:
                audio.queue_speak(text)
            except Exception as e:
                logger.debug("TTS queue: %s", e)

    def _stop_speaking(self) -> None:
        audio = self._audio_manager()
        if audio is not None:
            try:
                audio.stop_speaking()
            except Exception:
                pass

    def _toast(self, task_id: str, title: str, ok: bool) -> None:
        self.taskFinishedInBackground.emit(json.dumps({"task_id": task_id, "title": title, "ok": ok}))
        if self._notify is not None:
            try:
                self._notify("NewGen", title)
            except Exception as e:
                logger.debug("Notification failed: %s", e)

    def _poll_desktop_context(self) -> None:
        if not (self._overlay and self._overlay.isVisible()):
            return
        try:
            accessibility = self._kernel._accessibility
            if not accessibility.is_available:
                return
            desktop = getattr(self._kernel, "_desktop_agent", None)
            if desktop is not None:
                # The window the user works in (never NewGen's own), not the focused element
                from types import SimpleNamespace

                from newgen.executor.desktop_agent import _class, _title, _window_pid

                hwnd = desktop.tracker.current()
                tree = SimpleNamespace(name=_title(hwnd), process_id=_window_pid(hwnd),
                                       class_name=_class(hwnd)) if hwnd else None
            else:
                tree = accessibility.get_focused_window_tree(max_depth=0)
            if tree and tree.name:
                import ctypes

                user32 = ctypes.windll.user32
                w, h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
                self._state_machine.update_desktop_context(
                    active_window=tree.name[:60],
                    window_detail=f"PID {tree.process_id}" if tree.process_id else "",
                    resolution=f"{w} × {h}",
                )
                payload = json.dumps({
                    "activeWindow": tree.name[:60],
                    "windowDetail": f"PID {tree.process_id}" if tree.process_id else "",
                    "resolution": f"{w} × {h}",
                    "windowClass": tree.class_name[:40] if tree.class_name else "",
                })
                if payload != self._last_context_json:
                    self._last_context_json = payload
                    self.desktopContextChanged.emit(payload)
        except Exception as e:
            logger.debug("Desktop context poll failed: %s", e)

    # ------------------------------------------------------------------ commands

    def _busy(self) -> bool:
        return self._process_command_future is not None and not self._process_command_future.done()

    @pyqtSlot(str)
    def submitCommand(self, text: str) -> None:
        """Run a command, or queue it if one is already running."""
        self._submit(text, spoken=False)

    def _submit(self, text: str, spoken: bool) -> None:
        text = text.strip()
        if not text:
            return
        self._cancel_follow_up()
        self._cancel_voice()  # a typed command supersedes voice capture
        if self._busy() and not self._kernel.has_pending_question:
            if spoken and is_stop_request(text):
                # "Stop" / "cancel that" while a task runs: stop it (not a new task to queue).
                logger.info("Stopping the running task (voice: %r)", text)
                self.handleAction("cancel")
                self._speak("Okay, I've stopped.")
                return
            self._queue.append((text, None, spoken))
            logger.info("Queued command (%d waiting): %s", len(self._queue), text[:60])
            self.queueChanged.emit(len(self._queue))
            self._emit_state(self._state_machine.current_state)
            if spoken:  # by voice there's no "+1 queued" badge to see: say it
                self._speak("I'm still working on the last task. I'll do that next, or say stop to cancel it.")
            return
        if self._quick_mode and self._quick_text and not self._kernel.has_pending_question:
            # Typed while the quick-action offer is up: an instruction for the selected text.
            self._quick_mode = False
            job = self._jobs.add(text)
            job.quick = True
            self._start_command(text + "\nIf this changes the selected text, reply with only the new text.",
                                self._quick_text, spoken, job=job)
            return
        job = None
        if self._kernel.has_pending_question:  # an answer continues the task that asked
            front = self._jobs.front
            job = self._answer_job or (front if front is not None and front.waiting == "question" else None)
        self._answer_job = None
        self._start_command(text, None, spoken, job=job)

    def _start_command(self, text: str, context_text: str | None, spoken: bool = False, job: Any = None) -> None:
        logger.info("Command: %s", text[:80])
        if job is None:
            job = self._jobs.add(text)
        if not job.quick:
            self._quick_mode = False
        job.status, job.waiting, job.question = "running", "", ""
        self._jobs.front = job
        job.opened.set()
        self._offer_job = None
        if job.task_id:
            self._current_task_id = job.task_id
        self._last_command = text
        self._voice_turn = spoken
        self._pause_event.set()
        self._stop_speaking()
        self._emit_state(self._UIState.UNDERSTANDING, command=text)
        self._process_command_future = asyncio.create_task(self._process_command(text, context_text, job))
        job.atask = self._process_command_future
        self._schedule_offer(job)
        self._jobs_changed()

    def _run_next_queued(self) -> None:
        if self._queue and not self._busy() and not self._kernel.has_pending_question:
            text, context, spoken = self._queue.popleft()
            self.queueChanged.emit(len(self._queue))
            self._start_command(text, context, spoken)

    async def _process_command(self, text: str, context_text: str | None = None, job: Any = None) -> None:
        """Process a command through the kernel, streaming results to the UI and TTS.

        Only the front job talks to the notch; a job sent to the background keeps running and
        records its progress and result for the tasks list."""
        if job is None:
            job = self._jobs.front or self._jobs.add(text)

        def front() -> bool:
            return job is self._jobs.front

        try:
            self._emit_state(self._UIState.PLANNING, target=text[:30])
            self._wake_hold("command", True)

            speech = _SpeechStreamer(lambda sentence: self._speak(sentence) if front() else None, text)
            full_text = ""
            # aclosing: on cancel, pause or an early return, close the kernel's stream (and the
            # model request under it) right here, in this task, not later in the garbage collector.
            async with contextlib.aclosing(self._open_stream(text, context_text, job)) as chunks:
                async for chunk in chunks:
                    if front():
                        await self._pause_event.wait()

                    if chunk == "__EXIT__":
                        from PyQt6.QtWidgets import QApplication

                        QApplication.quit()
                        return
                    if chunk.startswith("[QUESTION]"):
                        question = chunk.replace("[QUESTION]", "").strip()
                        job.waiting, job.question = "question", question
                        if not front():
                            # Never ask over the task in front: set it aside until the user opens it.
                            agent_loop = getattr(self._kernel, "agent_loop", None)
                            if agent_loop is not None and agent_loop.has_pending:
                                agent_loop.park_pending()
                            job.status = "needs_you"
                            self._toast(job.task_id, f"“{job.title}” has a question for you", ok=True)
                            return
                        self._emit_state(self._UIState.AWAITING_INPUT, question=question)
                        self._speak(clean_for_tts(question))
                        if self._voice_turn and self._setting("voice_approvals", True):
                            self._schedule_follow_up(answering=True, after_question=True)
                        return
                    full_text += chunk
                    if front():
                        self.responseChunk.emit(chunk)
                    speech.feed(chunk)

            speech.finish()

            task = self._kernel.get_task(job.task_id) if job.task_id else None
            from newgen.core.contracts import TaskStatus

            failed = task is not None and task.status == TaskStatus.FAILED
            plain = re.sub(r"\s+", " ", _SPEAK_TAG.sub("", full_text).strip())
            job.result = full_text
            job.status = "failed" if failed else "done"
            job.finished = time.monotonic()
            if not front():
                self._toast(job.task_id, ("Failed: " if failed else "Done: ") + job.title, ok=not failed)
                return
            self.streamFinished.emit(full_text)
            if failed:
                self._emit_state(self._UIState.ERROR, error=plain[:120] or "Failed")
            elif job.quick and getattr(self._kernel, "_text_selection", None) is not None:
                self._quick_result = result_text(full_text)
                self._emit_state(self._UIState.COMPLETED, result=plain[:120] or "Done", buttons=[
                    {"label": "Replace selection", "action": "quick_replace", "primary": True},
                    {"label": "Dismiss", "action": "dismiss"}])
            else:
                self._emit_state(self._UIState.COMPLETED, result=plain[:120] or "Done")

            if self._is_collapsed():
                self._toast(self._current_task_id or "", plain[:90] or ("Failed" if failed else "Done"), ok=not failed)
            elif self._voice_turn and speech.spoken and self._setting("voice_follow_up", True) and not self._queue:
                self._schedule_follow_up(answering=False, after_question=plain.rstrip().endswith("?"))

        except asyncio.CancelledError:
            logger.info("Command processing cancelled by user.")
            job.status, job.finished = "cancelled", time.monotonic()
            if front():
                self._stop_speaking()
            raise
        except Exception as e:
            logger.exception("Command processing error")
            job.status, job.finished, job.result = "failed", time.monotonic(), str(e)
            if front():
                self._emit_state(self._UIState.ERROR, error=str(e))
        finally:
            self._wake_hold("command", False)
            if self._offer_job is job:
                self._offer_job = None
            self._jobs_changed()
            asyncio.get_event_loop().call_soon(self._run_next_queued)

    # ------------------------------------------------------------- several tasks

    def _open_stream(self, text: str, context_text: str | None, job: Any) -> Any:
        """The kernel's stream, telling us which task it runs (older kernels: TASK_STARTED)."""
        def on_task(task: Any) -> None:
            job.task_id = task.id
            if job is self._jobs.front:
                self._current_task_id = task.id

        try:
            return self._kernel.process_stream(text, context_text, on_task=on_task)
        except TypeError:
            return self._kernel.process_stream(text, context_text)

    def _jobs_changed(self) -> None:
        self.jobsChanged.emit(json.dumps({"jobs": self._jobs.to_list(), **self._jobs.summary()}))

    @pyqtSlot(result=str)
    def getJobs(self) -> str:
        return json.dumps({"jobs": self._jobs.to_list(), **self._jobs.summary()})

    def _schedule_offer(self, job: Any) -> None:
        from newgen.experience.desktop.jobs import SLOW_SECONDS

        try:
            asyncio.get_event_loop().call_later(SLOW_SECONDS, self._maybe_offer, job)
        except RuntimeError:
            pass

    def _maybe_offer(self, job: Any) -> None:
        """A slow task: offer to keep it going in the background so the user can move on."""
        if (job is not self._jobs.front or job.atask is None or job.atask.done() or job.offered
                or job.waiting or self._confirmation_future is not None or not self._jobs.can_background()):
            return
        job.offered = True
        self._offer_job = job
        logger.info("Offering to move a slow task to the background: %s", job.title)
        self._emit_state(self._UIState.EXECUTING, step_info=job.step, step_num=job.steps,
                         **self._offer_extra(job))

    def _offer_extra(self, job: Any) -> dict[str, Any]:
        if job is None or self._offer_job is not job:
            return {}
        step = f" · step {job.steps}" if job.steps else ""
        return {"headline": f"Still working on “{job.title}”{step}. Keep waiting, or do something else?",
                "buttons": [{"label": "Wait", "action": "job_wait"},
                            {"label": "Do something else", "action": "job_background", "primary": True}]}

    def _send_front_to_background(self) -> None:
        job = self._jobs.front
        if job is None or not job.active or not self._jobs.can_background():
            return
        self._offer_job = None
        self._jobs.front = None
        job.opened.clear()
        self._process_command_future = None
        self._current_task_id = None
        self._stop_speaking()
        self._emit_state(self._UIState.ACTIVATED, headline=f"“{job.title}” continues in the background")
        self._jobs_changed()
        asyncio.get_event_loop().call_soon(self._run_next_queued)

    def _open_job(self, job_id: str) -> None:
        """Bring a task to the front: its question, its approval card, its progress or its result."""
        job = self._jobs.get(job_id)
        if job is None or job is self._jobs.front or self._confirmation_future is not None:
            return
        front = self._jobs.front
        if front is not None and front.atask is not None and not front.atask.done():
            front.opened.clear()  # the current one keeps running in the background
        self._jobs.front = job
        self._offer_job = None
        self._current_task_id = job.task_id or None
        self._process_command_future = job.atask if job.atask is not None and not job.atask.done() else None
        if job.waiting == "question":
            agent_loop = getattr(self._kernel, "agent_loop", None)
            if agent_loop is not None and agent_loop.resume_parked(job.task_id):
                self._answer_job = job
                job.status = "running"
                self._emit_state(self._UIState.AWAITING_INPUT, command=job.text, question=job.question)
        elif job.waiting == "approval":
            job.opened.set()  # request_confirmation shows its card now
        elif job.active:
            job.opened.set()
            self._emit_state(self._UIState.EXECUTING, command=job.text, step_info=job.step, step_num=job.steps)
        else:
            self._emit_state(self._UIState.UNDERSTANDING, command=job.text)
            for card in job.cards:
                self.resultCard.emit(card)
            job.cards = []
            if job.result:
                self.responseChunk.emit(job.result)
                self.streamFinished.emit(job.result)
            plain = re.sub(r"\s+", " ", _SPEAK_TAG.sub("", job.result).strip())
            if job.status == "failed":
                self._emit_state(self._UIState.ERROR, error=plain[:120] or "Failed")
            else:
                self._emit_state(self._UIState.COMPLETED, result=plain[:120] or "Done")
        self._jobs_changed()

    def _cancel_job(self, job_id: str) -> None:
        job = self._jobs.get(job_id)
        if job is None or not job.active:
            return
        if job is self._jobs.front:
            self.handleAction("cancel")
            return
        job.status, job.finished = "cancelled", time.monotonic()
        if job.waiting == "question":
            agent_loop = getattr(self._kernel, "agent_loop", None)
            if agent_loop is not None:
                agent_loop.parked = [st for st in agent_loop.parked if st.task.id != job.task_id]
        job.opened.set()  # a waiting approval returns "denied"
        if job.atask is not None and not job.atask.done():
            job.atask.cancel()
        self._jobs_changed()

    # ------------------------------------------------------------- quick actions

    @pyqtSlot()
    def quickActionHotkey(self) -> None:
        """Hotkey pressed: grab the current selection and offer actions."""
        selection = getattr(self._kernel, "_text_selection", None)
        if selection is not None:
            # UI Automation first, Ctrl+C only outside terminals (executor/text_selection.py)
            async def grab() -> None:
                try:
                    text = await selection.read_text()
                except Exception as e:
                    logger.debug("Selection unavailable: %s", e)
                    text = ""
                self._quick_text = text.strip()
                self._offer_quick_actions()

            asyncio.ensure_future(grab())
            return
        try:
            from PyQt6.QtWidgets import QApplication

            clipboard = QApplication.clipboard()
            before = clipboard.text()
            try:
                import keyboard

                keyboard.send("ctrl+c")
            except Exception as e:
                logger.debug("Could not send Ctrl+C: %s", e)

            def read_selection() -> None:
                text = clipboard.text().strip()
                self._quick_text = text if text else before.strip()
                self._offer_quick_actions()

            QTimer.singleShot(180, read_selection)
        except Exception as e:
            logger.error("Quick action hotkey failed: %s", e)

    def _offer_quick_actions(self) -> None:
        try:
            self._overlay.expand_by_user(focus=True)
        except Exception:
            pass
        if not self._quick_text:
            self._emit_state(self._UIState.ACTIVATED, headline="Select some text first, then press the hotkey.")
            return
        preview = re.sub(r"\s+", " ", self._quick_text)[:80]
        self._quick_mode = True
        self._emit_state(
            self._UIState.ACTIVATED,
            headline=f"“{preview}{'…' if len(self._quick_text) > 80 else ''}” · or type what to do with it",
            buttons=[
                {"label": "Rewrite", "action": "quick:rewrite", "primary": True},
                {"label": "Fix grammar", "action": "quick:grammar"},
                {"label": "Shorter", "action": "quick:shorter"},
                {"label": "Professional", "action": "quick:professional"},
                {"label": "Translate", "action": "quick:translate"},
                {"label": "Explain", "action": "quick:explain"},
            ],
        )

    @pyqtSlot(str)
    def quickAction(self, kind: str) -> None:
        prompt = QUICK_ACTIONS.get(kind)
        if not prompt or not self._quick_text:
            return
        if self._busy() and not self._kernel.has_pending_question:
            self._queue.append((prompt, self._quick_text, False))
            self.queueChanged.emit(len(self._queue))
            return
        self._quick_mode = False
        job = self._jobs.add({"rewrite": "Rewrite the selection", "grammar": "Fix the grammar",
                              "shorter": "Make it shorter", "professional": "Make it professional",
                              "translate": "Translate the selection"}.get(kind, prompt))
        job.quick = kind in WRITING_ACTIONS
        self._start_command(prompt, self._quick_text, job=job)

    async def _quick_replace(self) -> None:
        selection = getattr(self._kernel, "_text_selection", None)
        if selection is None or not self._quick_result:
            return
        try:
            message = await selection.replace_selection(self._quick_result)
            self._emit_state(self._UIState.COMPLETED, result=message)
        except Exception as e:
            self._emit_state(self._UIState.ERROR, error=str(e)[:160])

    # ------------------------------------------------------------------ UI slots

    @pyqtSlot()
    def activate(self) -> None:
        self._emit_state(self._UIState.ACTIVATED)

    @pyqtSlot()
    def deactivate(self) -> None:
        self._cancel_voice()
        self._emit_state(self._UIState.IDLE)

    @pyqtSlot()
    def hideWindow(self) -> None:
        self._collapse_ui()

    def _collapse_ui(self) -> None:
        if not getattr(self, "_overlay", None):
            return
        collapse = getattr(self._overlay, "collapse", None)
        if callable(collapse):
            collapse()
        else:
            self._overlay.hide()

    @pyqtSlot(str, result=str)
    def getSuggestions(self, prefix: str) -> str:
        try:
            return json.dumps(self._kernel.get_suggestions(prefix))
        except Exception as e:
            logger.debug("Suggestions failed: %s", e)
            return "[]"

    @pyqtSlot(result=str)
    def getTaskHistory(self) -> str:
        try:
            return json.dumps(self._kernel.get_history(20))
        except Exception as e:
            logger.debug("History failed: %s", e)
            return "[]"

    # ------------------------------------------------------------------ memories

    def _semantic_memory(self) -> Any:
        return getattr(self._kernel, "_semantic_memory", None)

    @pyqtSlot(result=str)
    def getMemories(self) -> str:
        memory = self._semantic_memory()
        try:
            return json.dumps(memory.all() if memory is not None else [])
        except Exception as e:
            logger.debug("Memories failed: %s", e)
            return "[]"

    @pyqtSlot(str, str)
    def updateMemory(self, mem_id: str, text: str) -> None:
        memory = self._semantic_memory()
        if memory is not None:
            try:
                memory.update(mem_id, text)
            except Exception as e:
                logger.warning("Could not edit memory: %s", e)

    @pyqtSlot(str)
    def deleteMemory(self, mem_id: str) -> None:
        memory = self._semantic_memory()
        if memory is not None:
            try:
                memory.delete(mem_id)
            except Exception as e:
                logger.warning("Could not delete memory: %s", e)

    @pyqtSlot()
    def clearBrowserData(self) -> None:
        """Sign out of every site in NewGen's browser (its own profile; the user's browser is untouched)."""
        browser = getattr(self._kernel, "_browser_executor", None)
        if browser is None or not hasattr(browser, "clear_data"):
            return

        async def run() -> None:
            try:
                await browser.clear_data()
            except Exception as e:
                logger.warning("Could not clear browser data: %s", e)
            self.settingsChanged.emit(json.dumps(self._settings_dict()))

        asyncio.ensure_future(run())

    @pyqtSlot(result=str)
    def getSystemStatus(self) -> str:
        try:
            status = {
                "accessibility": self._kernel._accessibility.is_available,
                "ocr": self._kernel._ocr.is_available,
                "primaryLLM": self._kernel._primary_llm.get_name() if self._kernel._primary_llm else None,
                "fallbackLLM": self._kernel._fallback_llm.get_name() if self._kernel._fallback_llm else None,
                "cloudOnline": getattr(self._kernel, "cloud_online", True),
                "speechToText": (getattr(self._kernel, "_stt_provider", None) or SimpleNamespace(
                    get_name=lambda: None)).get_name(),
                "visionProvider": self._kernel._vision_provider.get_name() if self._kernel._vision_provider else None,
                "online": self._kernel._router.is_online,
                "tasksInMemory": self._kernel._memory.working.task_count,
            }
        except Exception as e:
            status = {"error": str(e)}
        return json.dumps(status)

    # ------------------------------------------------------------------ settings

    @pyqtSlot(result=str)
    def getSettings(self) -> str:
        return json.dumps(self._settings_dict())

    def _settings_dict(self) -> dict[str, Any]:
        s = self._settings
        kernel = self._kernel
        governor = getattr(kernel, "_cost_governor", None)
        used = limit = 0.0
        try:
            if governor is not None:
                counters = getattr(governor, "_counters", None)
                used = float(getattr(counters, "daily_cost_usd", 0.0) or 0.0)
                limit = float(getattr(governor.config, "daily_cost_limit_usd", 0.0) or 0.0)
        except Exception:
            pass
        jev = next((p for p in getattr(kernel, "_decision_fabric").providers if p.name == "L2_Jev"), None)
        primary = getattr(kernel, "_primary_llm", None)
        wake = getattr(s, "wake_word", "hey_newgen") if s else "hey_newgen"
        data: dict[str, Any] = {
            "model": primary.get_name() if primary else "none",
            "cloudOnline": bool(getattr(kernel, "cloud_online", True)),
            "sttLabel": self._stt_label(),
            "budgetUsedUsd": round(used, 4),
            "budgetLimitUsd": limit,
            "budgetPct": round(100.0 * used / limit, 1) if limit else 0.0,
            "jevAvailable": bool(jev is not None and jev.is_available()),
            "wakeWordLabel": _wake_label(str(wake)),
            "llmMode": str(getattr(s, "llm_mode", "") or "") if s is not None else "",
            "cloudLabel": self._cloud_label(),
        }
        try:
            from newgen.providers.local.kokoro_tts import FEATURED_VOICES

            engine = str(getattr(s, "tts_engine", "kokoro")) if s is not None else "kokoro"
            data["ttsVoices"] = [list(v) for v in FEATURED_VOICES] if engine == "kokoro" else []
        except Exception:
            data["ttsVoices"] = []
        for ui_key, field in _SETTING_FIELDS.items():
            data[ui_key] = getattr(s, field, None) if s is not None else None
        browser = getattr(kernel, "_browser_executor", None)
        profile = getattr(browser, "profile_dir", None)
        if profile is not None:
            try:
                from newgen.executor.browser_agent import saved_sign_in_sites

                data["browserSites"] = saved_sign_in_sites(profile)
            except Exception as e:
                logger.debug("Browser sites: %s", e)
        if s is None:
            data.update({"voiceEnabled": True, "wakeWordEnabled": False, "wakeWord": "hey_newgen",
                         "ttsEnabled": True, "bargeIn": True, "accent": "#7C9CFF", "position": "top",
                         "monitor": -1, "theme": "dark", "reducedMotion": False, "edgeGlow": True,
                         "highlight": True})
        return data

    def _cloud_label(self) -> str:
        """The chosen cloud provider's name ("Google Gemini", "OpenAI", ...), or ''."""
        provider_id = str(getattr(self._settings, "cloud_provider", "") or "") if self._settings else ""
        try:
            from newgen.providers.cloud.catalog import get_provider

            provider = get_provider(provider_id)
            return provider.label.split(" (")[0] if provider else ""
        except Exception:
            return ""

    @pyqtSlot(str, str)
    def setSetting(self, key: str, json_value: str) -> None:
        field = _SETTING_FIELDS.get(key)
        if field is None or self._settings is None:
            logger.warning("Unknown setting: %s", key)
            return
        try:
            value = json.loads(json_value)
        except ValueError:
            value = json_value
        current = getattr(self._settings, field)
        if isinstance(current, bool):
            value = bool(value)
        elif isinstance(current, int):
            value = int(value)
        elif isinstance(current, float):
            value = float(value)
        setattr(self._settings, field, value)
        if field == "agent_primary":
            setter = getattr(self._kernel, "set_agent_primary", None)
            if callable(setter):
                setter(str(value))
        try:
            self._settings.save()
        except Exception as e:
            logger.warning("Could not save settings: %s", e)
        audio = self._audio_manager()
        if audio is not None:
            self._apply_tts_settings(audio)
        if self._on_settings_applied is not None:
            try:
                self._on_settings_applied(self._settings)
            except Exception as e:
                logger.debug("Settings listener failed: %s", e)
        self.settingsChanged.emit(json.dumps(self._settings_dict()))

    # ------------------------------------------------------------------ voice

    def _voice_active(self) -> bool:
        return self._voice_task is not None and not self._voice_task.done()

    @pyqtSlot()
    def startListening(self) -> None:
        """Mic button / wake word / barge-in: record one utterance and run it."""
        if self._settings is not None and not getattr(self._settings, "voice_enabled", True):
            self._emit_state(self._UIState.ACTIVATED, headline="Voice input is turned off in settings.")
            return
        if self._voice_active():
            self._stop_voice()
            return
        self._cancel_follow_up()
        self._start_voice()

    def _start_voice(self, follow_up: bool = False, after_question: bool = False, from_wake: bool = False) -> None:
        audio = self._audio_manager()
        if audio is None:
            self._emit_state(self._UIState.ERROR, error="Microphone unavailable (audio manager not initialised)")
            return
        if self._reply_stop_event is not None:
            self._reply_stop_event.set()  # one microphone session at a time
        previous = (self._state_machine.current_state, dict(self._last_snap))
        self._emit_state(self._UIState.LISTENING,
                         headline="Listening for a follow-up..." if follow_up else None)
        self._voice_stop_event = threading.Event()
        self._voice_follow_up = follow_up
        self._voice_task = asyncio.create_task(self._voice_session(
            audio, self._voice_stop_event, follow_up=follow_up, after_question=after_question, previous=previous,
            from_wake=from_wake))

    @pyqtSlot()
    def stopListening(self) -> None:
        if not self._voice_active():
            self.startListening()
            return
        self._stop_voice()

    def _stop_voice(self) -> None:
        if self._voice_recording:
            self._signal_recording_stop()
        else:
            self._cancel_voice()
            self._emit_state(self._UIState.ACTIVATED)

    def _signal_recording_stop(self) -> None:
        if self._voice_stop_event is not None:
            self._voice_stop_event.set()
        audio = self._audio_manager()
        if audio is not None:
            audio.recording = False

    def _cancel_voice(self) -> None:
        if self._voice_task is None:
            return
        self._signal_recording_stop()
        if not self._voice_task.done():
            self._voice_task.cancel()
        self._voice_task = None

    def _pick_stt_provider(self) -> Any:
        """The kernel's speech-to-text (normally local Parakeet with a Gemini fallback).
        The old Whisper provider is only a last resort when nothing else is configured."""
        provider = getattr(self._kernel, "_stt_provider", None)
        try:
            if provider is not None and provider.is_available():
                return provider
        except Exception as e:
            logger.warning("STT provider availability check failed: %s", e)
        return self._local_stt_provider()

    def _stt_label(self) -> str:
        """Where the user's voice is transcribed, for the settings panel."""
        provider = getattr(self._kernel, "_stt_provider", None)
        name = provider.get_name() if provider is not None else ""
        try:
            local_ok = provider is not None and getattr(provider, "primary", provider).is_available()
        except Exception:
            local_ok = False
        if name.startswith("parakeet") and local_ok:
            return "On-device speech recognition (Parakeet)"
        if name:
            return "Speech recognition via the cloud (Gemini)"
        return "No speech recognition installed"

    def _local_stt_provider(self) -> Any:
        if self._local_stt is None:
            from newgen.providers.local.stt import LocalSTTProvider

            self._local_stt = LocalSTTProvider()
        return self._local_stt if self._local_stt.is_available() else None

    async def _voice_session(self, audio: Any, stop_event: threading.Event, *, follow_up: bool = False,
                             after_question: bool = False, previous: tuple[Any, dict[str, Any]] | None = None,
                             from_wake: bool = False) -> None:
        """Record one utterance, transcribe it and run it.

        follow_up: the hands-free window after a spoken reply or question. Silence (or "that's
        all") puts the previous screen back instead of an empty prompt.
        """
        me = asyncio.current_task()

        def nothing_said() -> None:
            if follow_up and previous is not None:
                self._restore_state(*previous)
            else:
                self._emit_state(self._UIState.ACTIVATED)

        hold = "follow_up" if follow_up else "listening"  # the wake phrase stays live in a follow-up
        self._wake_hold(hold, True)
        try:
            self._stop_speaking()
            self._voice_recording = True
            try:
                kwargs: dict[str, Any] = {}
                if follow_up:
                    kwargs["no_speech_timeout"] = self.FOLLOW_UP_SECONDS
                if from_wake:
                    preroll = self._take_wake_audio()  # "Hey NewGen, open Notepad" in one breath
                    if preroll:
                        kwargs["preroll"] = preroll
                pcm = await asyncio.to_thread(audio.record_until_silence, stop_event=stop_event, **kwargs)
            finally:
                self._voice_recording = False

            if not pcm:
                logger.info("Voice input: no speech detected%s", " (follow-up window closed)" if follow_up else "")
                nothing_said()
                return

            provider = self._pick_stt_provider()
            if provider is None:
                self._emit_state(self._UIState.ERROR,
                                 error="Speech recognition isn't installed. Run NewGen setup (NewGen.exe --setup).")
                return

            self._emit_state(self._UIState.LISTENING, headline="Transcribing...")
            try:
                transcript = await provider.transcribe(pcm)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error("STT (%s) failed: %s", provider.get_name(), e)
                # Only a cloud transcription failure says anything about the cloud model.
                if provider.get_name().startswith("gemini"):
                    self._kernel._mark_primary_failed(e)
                fallback = self._local_stt_provider()
                if fallback is None or fallback is provider:
                    self._emit_state(self._UIState.ERROR, error=f"Speech-to-text failed: {e}")
                    return
                transcript = await fallback.transcribe(pcm)

            raw = (transcript or "").strip()
            transcript = strip_wake_phrase(raw)
            logger.info("Voice transcript: %s", transcript[:80])
            if follow_up and raw and not transcript.strip(" ,.!?"):
                # Just "Hey NewGen" in the follow-up window: the user wants to say something new.
                if self._voice_task is me:
                    self._voice_task = None
                self._wake_hold(hold, False)
                self._start_voice()
                return
            phrase = system_phrase(transcript)
            if phrase is not None:  # "sleep NewGen" / "shutdown NewGen" heard in a recording
                if self._voice_task is me:
                    self._voice_task = None
                self.onKeyword(phrase)
                return
            if not transcript:
                nothing_said()
                return
            if follow_up and not self._kernel.has_pending_question and is_dismissal(transcript, after_question):
                logger.info("Follow-up ended by the user (%r)", transcript)
                nothing_said()
                return
            if self._voice_task is me:
                self._voice_task = None
            if (self._kernel.has_pending_question and previous is not None
                    and previous[0] == self._UIState.AWAITING_INPUT):
                self._restore_state(*previous)  # an answer continues the task: keep its context on screen
            self._submit(transcript, spoken=True)
        except asyncio.CancelledError:
            stop_event.set()
            raise
        except Exception as e:
            logger.error("Voice input failed: %s", e)
            self._emit_state(self._UIState.ERROR, error=f"Voice input failed: {e}")
        finally:
            if self._voice_task is me:
                self._voice_task = None
            self._wake_hold(hold, False)

    # ------------------------------------------------------------------ actions

    @pyqtSlot(str)
    def handleAction(self, action: str) -> None:
        logger.info("UI action: %s", action)
        kind, _, arg = action.partition(":")

        if kind == "job_wait":
            job = self._offer_job
            self._offer_job = None
            if job is not None and job is self._jobs.front:
                self._emit_state(self._UIState.EXECUTING, step_info=job.step, step_num=job.steps)
            return
        if kind == "job_background":
            self._send_front_to_background()
            return
        if kind == "job_open":
            self._open_job(arg)
            return
        if kind == "job_cancel":
            self._cancel_job(arg)
            return

        if action == "pause":
            self._pause_event.clear()
            self._emit_state(self._UIState.PAUSED)
        elif action == "resume":
            self._pause_event.set()
            self._emit_state(self._UIState.EXECUTING)
        elif action in ("cancel", "dismiss"):
            self._pause_event.set()
            self._cancel_follow_up()
            self._cancel_voice()
            self._stop_speaking()
            if self._confirmation_future and not self._confirmation_future.done():
                self._confirmation_future.set_result(ConfirmationResult(allowed=False))
            if hasattr(self._kernel, "cancel_pending"):
                self._kernel.cancel_pending()
            if self._busy():
                self._process_command_future.cancel()
            self._queue.clear()
            self.queueChanged.emit(0)
            from newgen.events.event_bus import Event, EventType

            if self._current_task_id:
                asyncio.create_task(self._kernel._event_bus.publish(
                    Event(type=EventType.TASK_INTERRUPTED, data={"task_id": self._current_task_id})
                ))
            self._emit_state(self._UIState.IDLE)
            self._collapse_ui()
        elif action == "cancel_speech":
            self._stop_speaking()
        elif action == "restart":
            self._pause_event.set()
            self._emit_state(self._UIState.ACTIVATED)
        elif action == "retry":
            self._pause_event.set()
            if self._last_command:
                self.submitCommand(self._last_command)
            else:
                self._emit_state(self._UIState.ACTIVATED)
        elif action in ("confirm", "confirm_session"):
            if self._confirmation_future and not self._confirmation_future.done():
                self._confirmation_future.set_result(
                    ConfirmationResult(allowed=True, remember_session=(action == "confirm_session"))
                )
            self._emit_state(self._UIState.EXECUTING, step_info="Approved, continuing...")
        elif action == "deny":
            if self._confirmation_future and not self._confirmation_future.done():
                self._confirmation_future.set_result(ConfirmationResult(allowed=False))
            self._emit_state(self._UIState.EXECUTING, step_info="Denied, stopping...")
        elif action == "undo":
            self.submitCommand("undo")
        elif kind == "undo" and arg:
            self._undo_task(arg)
        elif kind == "rerun" and arg:
            task = self._kernel.get_task(arg)
            if task is not None:
                self.submitCommand(task.raw_input)
        elif kind == "open" and arg:
            self._open_path(arg)
        elif kind == "reveal" and arg:
            self._reveal_path(arg)
        elif kind == "quick" and arg:
            self.quickAction(arg)
        elif action == "quick_replace":
            asyncio.ensure_future(self._quick_replace())
        elif action in ("mute", "unmute"):
            self.setSetting("ttsEnabled", json.dumps(action == "unmute"))
            if action == "mute":
                self._stop_speaking()
        else:
            logger.debug("Unhandled UI action: %s", action)

    def _undo_task(self, task_id: str) -> None:
        try:
            messages = self._kernel.undo_task(task_id)
        except Exception as e:
            messages = [f"Undo failed: {e}"]
        text = "\n".join(messages) if messages else "Nothing to undo for that task."
        self._emit_state(self._UIState.COMPLETED, result=text[:120])
        self.streamFinished.emit(text)

    @staticmethod
    def _open_path(path: str) -> None:
        try:
            if path.startswith(("http://", "https://")):
                QDesktopServices.openUrl(QUrl(path))
            elif sys.platform == "win32":
                os.startfile(path)  # noqa: S606 - user-initiated open of a known path
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        except Exception as e:
            logger.error("Open failed for %s: %s", path, e)

    @staticmethod
    def _reveal_path(path: str) -> None:
        try:
            if sys.platform == "win32":
                subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(path)))
        except Exception as e:
            logger.error("Reveal failed for %s: %s", path, e)

    # ------------------------------------------------------- hands-free replies

    #: How long the microphone stays open after a spoken reply or question.
    FOLLOW_UP_SECONDS = 7.0
    #: Seconds to answer a spoken approval prompt.
    APPROVAL_REPLY_SECONDS = 6.0
    #: Pause after NewGen stops talking before the mic opens (room echo, speaker tail).
    ECHO_TAIL_SECONDS = 0.35

    def _setting(self, name: str, default: Any) -> Any:
        return getattr(self._settings, name, default) if self._settings is not None else default

    def _schedule_follow_up(self, answering: bool, after_question: bool) -> None:
        """Open the mic once NewGen finishes speaking: for a follow-up, or to hear an answer."""
        self._cancel_follow_up()
        self._follow_up_task = asyncio.create_task(self._follow_up(answering, after_question))

    def _cancel_follow_up(self) -> None:
        task = self._follow_up_task
        self._follow_up_task = None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def _wait_until_quiet(self, audio: Any, timeout: float = 90.0) -> bool:
        """Wait until TTS has finished (queue drained, playback over), plus the echo tail."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        quiet_checks = 0
        while loop.time() < deadline:
            pending = bool(getattr(audio, "speaking", False))
            check = getattr(audio, "_tts_pending", None)
            if not pending and callable(check):
                try:
                    pending = bool(check())
                except Exception:
                    pending = False
            quiet_checks = 0 if pending else quiet_checks + 1
            if quiet_checks >= 2:
                await asyncio.sleep(self.ECHO_TAIL_SECONDS)
                return True
            await asyncio.sleep(0.1)
        return False

    async def _follow_up(self, answering: bool, after_question: bool) -> None:
        try:
            audio = self._audio_manager()
            if audio is None or not await self._wait_until_quiet(audio):
                return
            if self._busy() or self._voice_active() or self._confirmation_future is not None:
                return  # the user already moved on (typed, clicked the mic, ...)
            if answering != bool(self._kernel.has_pending_question):
                return
            if self._follow_up_task is asyncio.current_task():
                self._follow_up_task = None
            self._start_voice(follow_up=True, after_question=after_question)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug("Follow-up listening failed: %s", e)

    async def _record_reply(self, audio: Any, seconds: float) -> str | None:
        """Record a short answer and transcribe it (None when nothing was said)."""
        stop = threading.Event()
        self._reply_stop_event = stop
        self._wake_hold("listening", True)
        try:
            pcm = await asyncio.to_thread(audio.record_until_silence, stop_event=stop,
                                          no_speech_timeout=seconds, max_seconds=seconds + 4.0)
        finally:
            stop.set()
            if self._reply_stop_event is stop:
                self._reply_stop_event = None
            self._wake_hold("listening", False)
        if not pcm:
            return None
        provider = self._pick_stt_provider()
        if provider is None:
            return None
        try:
            text = await provider.transcribe(pcm)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("Could not transcribe the spoken reply: %s", e)
            return None
        return (text or "").strip() or None

    async def _listen_for_approval(self, request: Any, future: asyncio.Future) -> None:
        """Hear "yes" / "no" / "always" after the spoken approval prompt. Buttons keep working;
        silence leaves the decision to them, and an unclear answer is asked once more."""
        audio = self._audio_manager()
        try:
            for attempt in range(2):
                if not await self._wait_until_quiet(audio, timeout=20.0) or future.done():
                    return
                text = await self._record_reply(audio, self.APPROVAL_REPLY_SECONDS)
                if future.done() or text is None:
                    return
                answer = classify_reply(text)
                logger.info("Spoken approval reply %r -> %s", text, answer)
                if answer == "yes":
                    self.handleAction("confirm")
                    return
                if answer == "always":
                    self.handleAction("confirm_session" if request.allow_session else "confirm")
                    return
                if answer == "no":
                    self.handleAction("deny")
                    return
                if attempt == 0:
                    self._speak("Sorry, was that a yes or a no?")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.debug("Spoken approval failed: %s", e)

    # --------------------------------------------------------------- approvals

    async def request_confirmation(self, request: Any, target: str | None = None) -> ConfirmationResult:
        """Show the approval card and wait for the user's answer (30 s timeout = deny)."""
        if not isinstance(request, ConfirmationRequest):  # legacy (action, target)
            request = ConfirmationRequest(action=str(request), target=target or "")
        job = self._jobs.by_task(request.details.get("task_id"))
        if job is not None and job is not self._jobs.front:
            # A background task: never put its card over the task in front. Wait until opened.
            job.status, job.waiting = "needs_you", "approval"
            self._toast(job.task_id, f"“{job.title}” needs your approval", ok=True)
            self._jobs_changed()
            await job.opened.wait()
            if job.status == "cancelled":
                return ConfirmationResult(allowed=False)
            job.status, job.waiting = "running", ""
            self._jobs_changed()
        loop = asyncio.get_event_loop()
        self._confirmation_future = loop.create_future()
        try:
            self._overlay.expand_by_user(focus=True)
        except Exception:
            pass
        approval = {
            "action": request.action,
            "target": request.target,
            "value": request.value,
            "risk": request.risk_tier.value,
            "description": request.description,
            "reason": request.reason,
            "cwd": request.cwd,
            "command": request.details.get("command") or request.details.get("path") or request.summary,
            "allowSession": request.allow_session,
        }
        self._emit_state(
            self._UIState.CONFIRMATION,
            action_title=f"Allow '{request.action}'?",
            approval=approval,
        )
        # The answer is a click, not speech: switch barge-in off while the card is up, otherwise
        # the laptop mic hears this spoken question and opens a listening session.
        audio = self._audio_manager()
        barge_paused = False
        if audio is not None and getattr(audio, "_barge_enabled", False) and hasattr(audio, "disable_barge_in"):
            audio.disable_barge_in()
            barge_paused = True
        by_voice = (self._voice_turn and audio is not None and self._setting("voice_approvals", True)
                    and self._setting("tts_enabled", True))
        phrase = _approval_phrase(request.action, request.target)
        if by_voice:
            self._speak(f"Can I {phrase}? Say yes or no.")
        else:
            self._speak(f"Can I {phrase}? Please approve or deny on screen.")
        if self._is_collapsed():
            self._toast(self._current_task_id or "", f"Approval needed: {request.action}", ok=True)
        future = self._confirmation_future
        listener = asyncio.create_task(self._listen_for_approval(request, future)) if by_voice else None
        try:
            result = await asyncio.wait_for(asyncio.shield(future), timeout=30.0)
            return result if isinstance(result, ConfirmationResult) else ConfirmationResult(allowed=bool(result))
        except asyncio.TimeoutError:
            return ConfirmationResult(allowed=False)
        finally:
            self._confirmation_future = None
            if listener is not None:
                if self._reply_stop_event is not None:
                    self._reply_stop_event.set()
                listener.cancel()
            if barge_paused:
                self._apply_tts_settings(audio)  # restore barge-in as configured

    # ------------------------------------------------------------- result cards

    def _card_for(self, data: dict[str, Any]) -> dict[str, Any]:
        result = data.get("result") or {}
        kind = result.get("kind", "text")
        payload = dict(result.get("data") or {})
        task_id = data.get("task_id", "")
        actions: list[dict[str, str]] = []
        title = result.get("title") or data.get("action", "")
        body = result.get("text", "")
        if kind == "file":
            # The card already shows name, folder and size; only keep a note worth reading
            backup = payload.get("backup")
            body = f"Previous version backed up to {backup}" if backup else ""
            path = payload.get("path", "")
            if path:
                payload.setdefault("name", os.path.basename(path))
                payload.setdefault("folder", os.path.dirname(path))
                actions = [{"label": "Open", "action": f"open:{path}"},
                           {"label": "Show in folder", "action": f"reveal:{path}"}]
            if "verb" not in payload:
                if payload.get("trash_path"):
                    payload["verb"] = "deleted"
                else:
                    payload["verb"] = "created" if payload.get("created", True) else "updated"
            payload.setdefault("task_id", task_id)
            if payload.get("undoable") and task_id:
                actions.append({"label": "Undo", "action": f"undo:{task_id}"})
        elif kind == "code":
            payload.setdefault("code", body)
            payload.setdefault("language", payload.get("lang", ""))
        elif kind == "web":
            url = payload.get("url", "")
            if url:
                actions = [{"label": "Open", "action": f"open:{url}"}]
        elif kind == "search":
            hits = payload.get("hits") or []
            payload["hits"] = [
                {**h,
                 "folder": h.get("folder") or os.path.dirname(str(h.get("path", ""))),
                 "actions": [{"label": "Open", "action": f"open:{h.get('path','')}"},
                             {"label": "Reveal", "action": f"reveal:{h.get('path','')}"}]}
                for h in hits[:20]
            ]
        elif kind == "command":
            payload.setdefault("command", data.get("target", ""))
            payload.setdefault("output", body)
        return {"kind": kind, "title": title, "body": body, "data": payload, "actions": actions, "task_id": task_id}
