"""Tests for the kernel ↔ notch bridge (headless Qt, fake kernel, no audio)."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PyQt6.QtWidgets")

from newgen.core.contracts import ConfirmationRequest, ConfirmationResult, RiskTier  # noqa: E402
from newgen.events.event_bus import Event, EventBus, EventType  # noqa: E402
from newgen.experience.desktop.bridge import WebBridge, _SpeechStreamer, clean_for_tts  # noqa: E402


class FakeTask:
    def __init__(self, raw: str) -> None:
        from newgen.core.contracts import TaskState

        self.state = TaskState(raw_input=raw)


class FakeKernel:
    """Enough of AgentKernel for the bridge: streams a scripted reply."""

    def __init__(self) -> None:
        self._event_bus = EventBus()
        self._accessibility = SimpleNamespace(is_available=False)
        self._ocr = SimpleNamespace(is_available=False)
        self._primary_llm = None
        self._fallback_llm = None
        self._vision_provider = None
        self._router = SimpleNamespace(is_online=True)
        self._memory = SimpleNamespace(working=SimpleNamespace(task_count=0))
        self._decision_fabric = SimpleNamespace(providers=[])
        self._cost_governor = None
        self.cloud_online = True
        self.has_pending_question = False
        self.reply = "<speak>Hi there.</speak>\nMore details here."
        self.calls: list[tuple[str, str | None]] = []
        self.tasks: dict[str, Any] = {}
        self.undone: list[str] = []
        self.delay = 0.0

    def get_task(self, task_id: str) -> Any:
        return self.tasks.get(task_id)

    def get_history(self, limit: int = 20) -> list[dict[str, Any]]:
        return [{"id": "t1", "input": "x", "status": "completed", "result": "ok",
                 "created": "", "duration_ms": 5, "undoable": True}]

    def get_suggestions(self, prefix: str = "") -> list[dict[str, str]]:
        return [{"text": "open notepad", "kind": "recent", "hint": "recent"}]

    def undo_task(self, task_id: str) -> list[str]:
        self.undone.append(task_id)
        return ["Restored a.txt"]

    def cancel_pending(self) -> bool:
        return False

    async def process_stream(self, text: str, context_text: str | None = None):
        from newgen.core.contracts import TaskStatus

        self.calls.append((text, context_text))
        task = FakeTask(text).state
        task.update_status(TaskStatus.RUNNING)
        self.tasks[task.id] = task
        await self._event_bus.publish(Event(type=EventType.TASK_STARTED, data={"task_id": task.id}))
        if self.delay:
            await asyncio.sleep(self.delay)
        for word in self.reply.split(" "):
            yield word + " "
        task.update_status(TaskStatus.COMPLETED)


class FakeOverlay:
    def __init__(self) -> None:
        self.mode = SimpleNamespace(value="pill")
        self.expanded = 0

    def isVisible(self) -> bool:
        return True

    def expand_by_user(self, focus: bool = True) -> None:
        self.expanded += 1
        self.mode = SimpleNamespace(value="strip")

    def collapse(self) -> None:
        self.mode = SimpleNamespace(value="pill")


class Settings:
    def __init__(self) -> None:
        self.voice_enabled = True
        self.wake_word_enabled = False
        self.wake_word = "hey_jarvis"
        self.tts_enabled = True
        self.barge_in_enabled = True
        self.accent = "#7C9CFF"
        self.ui_position = "top"
        self.ui_monitor = -1
        self.theme = "dark"
        self.reduced_motion = False
        self.edge_glow_enabled = True
        self.highlight_enabled = True
        self.saved = 0

    def save(self) -> None:
        self.saved += 1


@pytest.fixture
def bridge(qapp):
    kernel = FakeKernel()
    overlay = FakeOverlay()
    b = WebBridge(kernel, overlay, settings=Settings(), audio_manager=None)
    b._context_timer.stop()
    states: list[dict[str, Any]] = []
    cards: list[dict[str, Any]] = []
    toasts: list[dict[str, Any]] = []
    b.stateChanged.connect(lambda s: states.append(json.loads(s)))
    b.resultCard.connect(lambda s: cards.append(json.loads(s)))
    b.taskFinishedInBackground.connect(lambda s: toasts.append(json.loads(s)))
    b.states, b.cards, b.toasts = states, cards, toasts  # type: ignore[attr-defined]
    return b, kernel, overlay


async def settle(b: WebBridge, timeout: float = 2.0) -> None:
    end = asyncio.get_event_loop().time() + timeout
    while b._busy() and asyncio.get_event_loop().time() < end:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)


class TestCommands:
    @pytest.mark.asyncio
    async def test_command_streams_and_completes(self, bridge):
        b, kernel, _ = bridge
        b.submitCommand("hi")
        await settle(b)
        assert kernel.calls == [("hi", None)]
        assert b.states[-1]["state"] == "completed"
        assert "Hi there" in b.states[-1]["headline"]

    @pytest.mark.asyncio
    async def test_second_command_is_queued_then_run(self, bridge):
        b, kernel, _ = bridge
        kernel.delay = 0.2
        queued: list[int] = []
        b.queueChanged.connect(queued.append)
        b.submitCommand("first")
        b.submitCommand("second")
        assert queued == [1]
        assert b.states[-1]["queued"] == 1
        await settle(b, 3.0)
        await settle(b, 3.0)
        assert [c[0] for c in kernel.calls] == ["first", "second"]
        assert queued[-1] == 0

    @pytest.mark.asyncio
    async def test_toast_when_collapsed(self, bridge):
        b, kernel, overlay = bridge
        overlay.mode = SimpleNamespace(value="pill")
        b.submitCommand("hi")
        await settle(b)
        assert b.toasts and b.toasts[0]["ok"] is True

    @pytest.mark.asyncio
    async def test_no_toast_when_expanded(self, bridge):
        b, kernel, overlay = bridge
        overlay.mode = SimpleNamespace(value="strip")
        b.submitCommand("hi")
        await settle(b)
        assert b.toasts == []


class TestApprovals:
    @pytest.mark.asyncio
    async def test_allow_for_session_returns_remember(self, bridge):
        b, _, overlay = bridge
        req = ConfirmationRequest(action="terminal.run", target="echo hi", risk_tier=RiskTier.HIGH,
                                  description="Run a shell command", cwd="C:/x", details={"command": "echo hi"})
        task = asyncio.create_task(b.request_confirmation(req))
        await asyncio.sleep(0.02)
        snap = b.states[-1]
        assert snap["state"] == "confirmation"
        assert snap["approval"]["command"] == "echo hi"
        assert snap["approval"]["risk"] == "high"
        assert overlay.expanded == 1
        b.handleAction("confirm_session")
        result = await task
        assert isinstance(result, ConfirmationResult)
        assert result.allowed and result.remember_session

    @pytest.mark.asyncio
    async def test_deny(self, bridge):
        b, _, _ = bridge
        task = asyncio.create_task(b.request_confirmation(ConfirmationRequest(action="file.delete", target="a")))
        await asyncio.sleep(0.02)
        b.handleAction("deny")
        assert (await task).allowed is False

    @pytest.mark.asyncio
    async def test_legacy_signature_still_works(self, bridge):
        b, _, _ = bridge
        task = asyncio.create_task(b.request_confirmation("app.launch", "notepad"))
        await asyncio.sleep(0.02)
        b.handleAction("confirm")
        assert (await task).allowed is True


class TestCardsAndActions:
    @pytest.mark.asyncio
    async def test_tool_completed_becomes_file_card(self, bridge):
        b, kernel, _ = bridge
        await kernel._event_bus.publish(Event(type=EventType.TOOL_COMPLETED, data={
            "action": "file.write", "target": "a.txt", "task_id": "t9",
            "result": {"kind": "file", "title": "a.txt", "text": "ok",
                       "data": {"path": "C:/s/a.txt", "undoable": True}},
        }))
        assert b.cards and b.cards[0]["kind"] == "file"
        actions = [a["action"] for a in b.cards[0]["actions"]]
        assert "open:C:/s/a.txt" in actions and "undo:t9" in actions

    def test_undo_task_action(self, bridge):
        b, kernel, _ = bridge
        b.handleAction("undo:t9")
        assert kernel.undone == ["t9"]
        assert b.states[-1]["state"] == "completed"

    def test_history_and_suggestions(self, bridge):
        b, _, _ = bridge
        assert json.loads(b.getTaskHistory())[0]["undoable"] is True
        assert json.loads(b.getSuggestions("op"))[0]["text"] == "open notepad"

    @pytest.mark.asyncio
    async def test_highlight_event_forwarded(self, bridge):
        b, kernel, _ = bridge
        got: list[str] = []
        b.highlightTarget.connect(got.append)
        await kernel._event_bus.publish(Event(type=EventType.TARGET_HIGHLIGHT,
                                              data={"x": 1, "y": 2, "w": 3, "h": 4, "label": "Save"}))
        assert json.loads(got[0])["label"] == "Save"


class TestQuickActions:
    @pytest.mark.asyncio
    async def test_quick_action_sends_context_text(self, bridge):
        b, kernel, _ = bridge
        b._quick_text = "Bonjour le monde"
        b.quickAction("translate")
        await settle(b)
        assert kernel.calls[0][1] == "Bonjour le monde"
        assert "Translate" in kernel.calls[0][0]

    def test_offer_shows_buttons(self, bridge):
        b, _, overlay = bridge
        b._quick_text = "some selected text"
        b._offer_quick_actions()
        labels = [x["label"] for x in b.states[-1]["buttons"]]
        assert labels == ["Rewrite", "Fix grammar", "Shorter", "Professional", "Translate", "Explain"]
        assert b._quick_mode  # typed text is now an instruction for the selection
        assert overlay.expanded == 1


class TestSettings:
    def test_get_and_set(self, bridge):
        b, _, _ = bridge
        changed: list[str] = []
        b.settingsChanged.connect(changed.append)
        data = json.loads(b.getSettings())
        assert data["theme"] == "dark" and data["ttsEnabled"] is True
        b.setSetting("theme", json.dumps("light"))
        b.setSetting("ttsEnabled", "false")
        assert b._settings.theme == "light" and b._settings.tts_enabled is False
        assert b._settings.saved == 2
        assert json.loads(changed[-1])["ttsEnabled"] is False

    def test_mute_action_updates_setting(self, bridge):
        b, _, _ = bridge
        b.handleAction("mute")
        assert b._settings.tts_enabled is False
        b.handleAction("unmute")
        assert b._settings.tts_enabled is True


class TestSpeechStreamer:
    def test_speaks_sentences_inside_tag_only(self):
        spoken: list[str] = []
        s = _SpeechStreamer(spoken.append, "what is 2+2")
        for chunk in ["<speak>Two plus two ", "is four. Easy!</speak>\n", "```python\nprint(4)\n```"]:
            s.feed(chunk)
        s.finish()
        assert spoken == ["Two plus two is four.", "Easy!"]

    def test_does_not_echo_question(self):
        spoken: list[str] = []
        s = _SpeechStreamer(spoken.append, "what is your name?")
        s.feed("<speak>What is your name?</speak>")
        s.finish()
        assert spoken == []

    def test_clean_for_tts_strips_markup(self):
        assert clean_for_tts("**Bold** see https://x.y and `code`") == "Bold see  and code"


def test_settings_say_where_speech_is_transcribed(bridge):
    from newgen.providers.local.parakeet_stt import FallbackSTT

    b, kernel, _ = bridge

    class Engine:
        def __init__(self, name: str, ok: bool = True) -> None:
            self.name, self.ok = name, ok

        def get_name(self) -> str:
            return self.name

        def is_available(self) -> bool:
            return self.ok

    kernel._stt_provider = None
    assert json.loads(b.getSettings())["sttLabel"] == "No speech recognition installed"
    kernel._stt_provider = FallbackSTT(Engine("parakeet-tdt-0.6b-v2"), Engine("gemini-stt:x"))
    assert json.loads(b.getSettings())["sttLabel"] == "On-device speech recognition (Parakeet)"
    kernel._stt_provider = FallbackSTT(Engine("parakeet-tdt-0.6b-v2", ok=False), Engine("gemini-stt:x"))
    assert "cloud" in json.loads(b.getSettings())["sttLabel"]
    kernel._stt_provider = Engine("gemini-stt:x")
    assert "cloud" in json.loads(b.getSettings())["sttLabel"]


# ---------------------------------------------------------------------------
# Hands-free voice: follow-up listening, spoken approvals and answers
# ---------------------------------------------------------------------------


class FakeAudio:
    """Records nothing: each record_until_silence() returns the next scripted utterance
    (the bytes are the 'audio', FakeSTT turns them back into text)."""

    _barge_enabled = False

    def __init__(self, recordings: list[bytes]) -> None:
        self.recordings = list(recordings)
        self.spoken: list[str] = []
        self.record_calls: list[dict[str, Any]] = []
        self.speaking = False

    def queue_speak(self, text: str) -> None:
        self.spoken.append(text)

    def stop_speaking(self) -> None:
        pass

    def _tts_pending(self) -> bool:
        return False

    def record_until_silence(self, stop_event: Any = None, **kwargs: Any) -> bytes:
        self.record_calls.append(kwargs)
        return self.recordings.pop(0) if self.recordings else b""


class FakeSTT:
    def get_name(self) -> str:
        return "parakeet-test"

    def is_available(self) -> bool:
        return True

    async def transcribe(self, pcm: bytes) -> str:
        return pcm.decode()


@pytest.fixture
def voice_bridge(qapp):
    kernel = FakeKernel()
    kernel._stt_provider = FakeSTT()
    overlay = FakeOverlay()
    overlay.mode = SimpleNamespace(value="strip")  # expanded: no background toast
    audio = FakeAudio([])
    b = WebBridge(kernel, overlay, settings=Settings(), audio_manager=audio)
    b._context_timer.stop()
    b._wake_timer.stop()
    b.ECHO_TAIL_SECONDS = 0.0
    states: list[dict[str, Any]] = []
    b.stateChanged.connect(lambda s: states.append(json.loads(s)))
    b.states = states  # type: ignore[attr-defined]
    return b, kernel, audio


async def until(cond: Any, timeout: float = 3.0) -> None:
    end = asyncio.get_event_loop().time() + timeout
    while not cond() and asyncio.get_event_loop().time() < end:
        await asyncio.sleep(0.01)
    assert cond()


def _idle(b: WebBridge) -> bool:
    return not b._busy() and not b._voice_active() and (b._follow_up_task is None or b._follow_up_task.done())


class TestHandsFree:
    @pytest.mark.asyncio
    async def test_spoken_command_listens_for_a_follow_up(self, voice_bridge):
        b, kernel, audio = voice_bridge
        audio.recordings = [b"hello", b"tell me more", b""]
        b.startListening()
        await until(lambda: len(kernel.calls) == 2 and not audio.recordings and _idle(b))
        assert [c[0] for c in kernel.calls] == ["hello", "tell me more"]
        # the follow-up windows use the shorter no-speech timeout
        assert audio.record_calls[1] == {"no_speech_timeout": b.FOLLOW_UP_SECONDS}
        # nothing said in the last window: the reply is shown again, not an empty prompt
        assert b.states[-1]["state"] == "completed"

    @pytest.mark.asyncio
    async def test_thats_all_ends_the_conversation(self, voice_bridge):
        b, kernel, audio = voice_bridge
        audio.recordings = [b"hello", b"that's all, thanks"]
        b.startListening()
        await until(lambda: not audio.recordings and _idle(b))
        assert [c[0] for c in kernel.calls] == ["hello"]
        assert b.states[-1]["state"] == "completed"

    @pytest.mark.asyncio
    async def test_typed_command_does_not_open_the_mic(self, voice_bridge):
        b, kernel, audio = voice_bridge
        b.submitCommand("hello")
        await settle(b)
        await asyncio.sleep(0.2)
        assert audio.record_calls == [] and kernel.calls == [("hello", None)]

    @pytest.mark.asyncio
    async def test_follow_up_off_in_settings(self, voice_bridge):
        b, kernel, audio = voice_bridge
        b._settings.voice_follow_up = False
        audio.recordings = [b"hello", b"more"]
        b.startListening()
        await until(lambda: len(kernel.calls) == 1 and _idle(b))
        await asyncio.sleep(0.2)
        assert audio.recordings == [b"more"]  # never listened again

    @pytest.mark.asyncio
    async def test_question_is_answered_by_voice(self, voice_bridge):
        b, kernel, audio = voice_bridge

        async def ask_then_finish(text: str, context_text: str | None = None):
            kernel.calls.append((text, context_text))
            if not kernel.has_pending_question:
                kernel.has_pending_question = True
                yield "[QUESTION] Where should I save it?"
                return
            kernel.has_pending_question = False
            yield "<speak>Saved it.</speak>"

        kernel.process_stream = ask_then_finish
        audio.recordings = [b"make a file", b"documents", b""]
        b.startListening()
        await until(lambda: len(kernel.calls) == 2 and not audio.recordings and _idle(b))
        assert [c[0] for c in kernel.calls] == ["make a file", "documents"]
        assert "Where should I save it?" in audio.spoken

    @pytest.mark.asyncio
    async def test_spoken_yes_approves(self, voice_bridge):
        b, _, audio = voice_bridge
        b._voice_turn = True
        audio.recordings = [b"yes, go ahead"]
        req = ConfirmationRequest(action="file.write", target=r"C:\Users\me\Documents\table.py")
        result = await asyncio.wait_for(b.request_confirmation(req), 3.0)
        assert result.allowed is True and result.remember_session is False
        assert audio.spoken[0] == "Can I save table.py? Say yes or no."

    @pytest.mark.asyncio
    async def test_unclear_answer_is_asked_again_then_no_denies(self, voice_bridge):
        b, _, audio = voice_bridge
        b._voice_turn = True
        audio.recordings = [b"banana bread", b"no, don't"]
        result = await asyncio.wait_for(b.request_confirmation(ConfirmationRequest(action="python.run")), 3.0)
        assert result.allowed is False
        assert "Sorry, was that a yes or a no?" in audio.spoken

    @pytest.mark.asyncio
    async def test_always_allows_for_the_session(self, voice_bridge):
        b, _, audio = voice_bridge
        b._voice_turn = True
        audio.recordings = [b"yes, always"]
        req = ConfirmationRequest(action="python.run", allow_session=True)
        result = await asyncio.wait_for(b.request_confirmation(req), 3.0)
        assert result.allowed and result.remember_session

    @pytest.mark.asyncio
    async def test_silence_leaves_it_to_the_buttons(self, voice_bridge):
        b, _, audio = voice_bridge
        b._voice_turn = True
        task = asyncio.create_task(b.request_confirmation(ConfirmationRequest(action="python.run")))
        await until(lambda: len(audio.record_calls) == 1)
        await asyncio.sleep(0.05)
        assert not task.done()
        b.handleAction("confirm")
        assert (await task).allowed is True

    @pytest.mark.asyncio
    async def test_typed_command_approval_is_click_only(self, voice_bridge):
        b, _, audio = voice_bridge
        b._voice_turn = False
        task = asyncio.create_task(b.request_confirmation(ConfirmationRequest(action="python.run")))
        await asyncio.sleep(0.1)
        assert audio.record_calls == []
        assert audio.spoken == ["Can I run some Python code? Please approve or deny on screen."]
        b.handleAction("deny")
        assert (await task).allowed is False


class TestWakeWordHolds:
    def _listener(self):
        from newgen.experience.voice.wake_word import WakeWordListener

        return WakeWordListener(lambda: None, audio_source=[], model_factory=lambda: None)

    def test_command_end_does_not_resume_while_speaking(self, voice_bridge):
        b, _, audio = voice_bridge
        listener = self._listener()
        b.set_wake_listener(listener)
        b._wake_hold("command", True)
        b._on_speaking(True)
        b._wake_hold("command", False)
        assert listener.paused  # NewGen is still talking
        b._on_speaking(False)
        assert not listener.paused

    def test_watchdog_releases_stale_holds(self, voice_bridge):
        b, _, audio = voice_bridge
        listener = self._listener()
        b.set_wake_listener(listener)
        for reason in ("speaking", "command", "listening"):
            listener.hold(reason)
        audio.speaking = True
        b._wake_watchdog()
        assert listener.holds() == {"speaking"}  # still talking: keep that one
        audio.speaking = False
        b._wake_watchdog()
        assert listener.holds() == set() and not listener.paused


class TestVoicePhrases:
    class Listener:
        def __init__(self, audio: bytes = b"") -> None:
            self.audio = audio

        def take_audio_since_wake(self) -> bytes:
            audio, self.audio = self.audio, b""
            return audio

    @pytest.mark.asyncio
    async def test_hey_newgen_interrupts_speech_and_keeps_what_followed(self, voice_bridge):
        b, kernel, audio = voice_bridge
        stopped: list[int] = []
        audio.stop_speaking = lambda: stopped.append(1)  # type: ignore[method-assign]
        b.set_wake_listener(self.Listener(b"open notepad-ish audio"))
        audio.recordings = [b"open notepad", b""]
        b.onKeyword("wake")
        await until(lambda: kernel.calls and _idle(b))
        assert stopped  # NewGen stopped talking to listen
        assert audio.record_calls[0] == {"preroll": b"open notepad-ish audio"}
        assert kernel.calls[0][0] == "open notepad"

    @pytest.mark.asyncio
    async def test_wake_phrase_in_the_transcript_is_dropped(self, voice_bridge):
        b, kernel, audio = voice_bridge
        b._settings.voice_follow_up = False
        audio.recordings = [b"Hey NewGen, what time is it?"]
        b.startListening()
        await until(lambda: kernel.calls and _idle(b))
        assert kernel.calls[0][0] == "what time is it?"

    @pytest.mark.asyncio
    async def test_sleep_stops_everything(self, voice_bridge):
        b, kernel, audio = voice_bridge
        kernel.delay = 1.0
        b.submitCommand("long task")
        await asyncio.sleep(0.05)
        b.onKeyword("sleep")
        await asyncio.sleep(0.05)
        assert not b._busy()
        assert b.states[-1]["state"] == "idle"
        assert audio.spoken[-1] == "Going to sleep."

    @pytest.mark.asyncio
    async def test_spoken_sleep_newgen_is_not_sent_to_the_agent(self, voice_bridge):
        b, kernel, audio = voice_bridge
        audio.recordings = [b"Sleep NewGen."]
        b.startListening()
        await until(lambda: _idle(b))
        assert kernel.calls == []
        assert audio.spoken[-1] == "Going to sleep."

    @pytest.mark.asyncio
    async def test_shutdown_says_goodbye_then_quits(self, voice_bridge, monkeypatch):
        b, _, audio = voice_bridge
        quits: list[int] = []
        monkeypatch.setattr(QtWidgets.QApplication, "quit", staticmethod(lambda: quits.append(1)))
        b.onKeyword("shutdown")
        await until(lambda: quits == [1])
        assert audio.spoken[-1] == "Shutting down. Bye!"


class TestVoiceWhileBusy:
    @pytest.mark.asyncio
    async def test_spoken_command_during_a_task_is_queued_and_announced(self, voice_bridge):
        b, kernel, audio = voice_bridge
        kernel.delay = 1.0
        b.submitCommand("long task")
        await asyncio.sleep(0.05)
        b._submit("open notepad", spoken=True)
        assert [q[0] for q in b._queue] == ["open notepad"]
        assert any("I'll do that next" in s for s in audio.spoken)

    @pytest.mark.asyncio
    async def test_spoken_stop_during_a_task_cancels_it(self, voice_bridge):
        b, kernel, audio = voice_bridge
        kernel.delay = 5.0
        b.submitCommand("long task")
        await asyncio.sleep(0.05)
        b._submit("Stop.", spoken=True)
        await asyncio.sleep(0.05)
        assert not b._busy() and not b._queue
        assert audio.spoken[-1] == "Okay, I've stopped."

    @pytest.mark.asyncio
    async def test_typed_stop_is_just_a_command(self, voice_bridge):
        b, kernel, _ = voice_bridge
        kernel.delay = 1.0
        b.submitCommand("long task")
        await asyncio.sleep(0.05)
        b.submitCommand("stop")
        assert [q[0] for q in b._queue] == ["stop"]


class TestWakeDuringFollowUp:
    @pytest.mark.asyncio
    async def test_wake_phrase_in_the_follow_up_window_starts_a_fresh_request(self, voice_bridge):
        b, kernel, audio = voice_bridge
        plain_record = audio.record_until_silence

        def record(stop_event: Any = None, **kwargs: Any) -> bytes:
            if "no_speech_timeout" in kwargs and not audio.recordings:  # an open follow-up window
                stop_event.wait(10.0)  # until something stops it
                return b""
            return plain_record(stop_event=stop_event, **kwargs)

        audio.record_until_silence = record  # type: ignore[method-assign]
        audio.recordings = [b"hello"]
        b.startListening()
        await until(lambda: kernel.calls and b._voice_active() and b._voice_follow_up, timeout=15.0)
        # The follow-up window is open: "Hey NewGen" is not muted, and restarts listening.
        b.set_wake_listener(TestVoicePhrases.Listener())
        audio.recordings = [b"what time is it"]
        b._settings.voice_follow_up = False
        b.onKeyword("wake")
        await until(lambda: len(kernel.calls) == 2, timeout=15.0)
        assert kernel.calls[1][0] == "what time is it"

    @pytest.mark.asyncio
    async def test_only_hey_newgen_in_the_follow_up_window_keeps_listening(self, voice_bridge):
        b, kernel, audio = voice_bridge
        audio.recordings = [b"hello", b"Hey NewGen.", b"open notepad", b""]
        b.startListening()
        await until(lambda: len(kernel.calls) == 2 and _idle(b), timeout=5.0)
        assert [c[0] for c in kernel.calls] == ["hello", "open notepad"]

    @pytest.mark.asyncio
    async def test_wake_with_a_command_runs_it_directly(self, voice_bridge):
        b, kernel, audio = voice_bridge
        b._settings.voice_follow_up = False
        b.onKeyword("wake:open notepad")
        await until(lambda: kernel.calls and _idle(b))
        assert kernel.calls[0][0] == "open notepad" and audio.record_calls == []


def test_settings_label_lists_the_newgen_phrases(bridge):
    b, _, _ = bridge
    b._settings.wake_word = "hey_newgen"
    assert json.loads(b.getSettings())["wakeWordLabel"] == "Hey NewGen · Sleep NewGen · Shutdown NewGen"
    b._settings.wake_word = "hey_jarvis"
    assert json.loads(b.getSettings())["wakeWordLabel"] == "Hey Jarvis"


def test_approval_phrase_names_the_file():
    from newgen.experience.desktop.bridge import _approval_phrase

    assert _approval_phrase("file.write", r"C:\x\table.py") == "save table.py"
    assert _approval_phrase("file.delete", "/tmp/old.txt") == "delete old.txt"
    assert _approval_phrase("python.run_file", r"D:\scripts\cal.py") == "run cal.py"
    assert _approval_phrase("python.run", "print(1)") == "run some Python code"
    assert _approval_phrase("file.write", "") == "save a file"
