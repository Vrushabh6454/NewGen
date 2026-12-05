"""Main desktop application entry point for NewGen.

Wires PyQt6 with qasync so the asyncio-based AgentKernel and the Qt event loop
share one thread.

    DesktopApp
      ├─ NotchWindow        the "dynamic island" at the top-centre of the screen
      │    └─ WebBridge     kernel ↔ UI (snapshots, streamed replies, actions, voice)
      ├─ HighlightOverlay   glowing frame around the element NewGen is about to touch
      ├─ EdgeGlow           soft light along the screen edges while a task runs
      ├─ WakeWordListener   optional always-on "Hey Jarvis" (openwakeword)
      ├─ SystemTrayIcon     tray icon, notifications, quit
      ├─ HotkeyManager      Alt+Space (notch) and Ctrl+Shift+Space (quick actions)
      └─ AudioManager       mic capture, Kokoro TTS (Piper fallback), level meter, barge-in
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from typing import Any

from PyQt6.QtCore import QMetaObject, Qt
from PyQt6.QtWidgets import QApplication
from qasync import QEventLoop

from newgen.core.kernel import AgentKernel
from newgen.experience.desktop.hotkey import HotkeyManager
from newgen.experience.desktop.notch import NotchWindow
from newgen.experience.desktop.tray import SystemTrayIcon

logger = logging.getLogger(__name__)


class DesktopApp:
    def __init__(self, kernel: AgentKernel, settings: Any = None) -> None:
        self.kernel = kernel
        if settings is None:
            from newgen.config.settings import Settings

            settings = Settings.load()
        self.settings = settings

        existing = QApplication.instance()
        self.app: QApplication = existing if isinstance(existing, QApplication) else QApplication(sys.argv)
        self.app.setQuitOnLastWindowClosed(False)

        from newgen.experience.audio_manager import AudioManager

        self.audio_manager = AudioManager(
            tts_engine=str(getattr(settings, "tts_engine", "kokoro")),
            tts_voice=str(getattr(settings, "tts_voice", "af_heart")),
            tts_speed=float(getattr(settings, "tts_speed", 1.0) or 1.0),
        )
        # One shared microphone for the wake phrase, recording and barge-in. On Windows it is
        # echo-cancelled, so "Hey NewGen" is heard while NewGen talks or a video plays.
        from newgen.experience.voice.mic_hub import MicHub

        self.mic_hub = MicHub(use_echo_cancel=bool(getattr(settings, "echo_cancel", True)))
        self.audio_manager.mic_hub = self.mic_hub

        self.overlay = NotchWindow()
        self.overlay._app = self

        from newgen.experience.desktop.bridge import WebBridge

        self.bridge = WebBridge(kernel, self.overlay, settings=settings, audio_manager=self.audio_manager)
        self.overlay.attach_bridge(self.bridge)
        self._apply_ui_settings()

        self.tray = SystemTrayIcon(self.app, self.overlay)
        self.bridge.set_notifier(self.tray.notify)

        self.hotkey_manager = HotkeyManager(self.overlay, hotkey=getattr(settings, "hotkey", "alt+space"))
        self.hotkey_manager.add_hotkey(
            getattr(settings, "quick_action_hotkey", "ctrl+shift+space"), self.bridge.quickActionHotkey
        )

        # On-screen highlight + edge glow (both click-through, never take focus)
        self.highlight: Any = None
        self.edge_glow: Any = None
        try:
            from newgen.experience.desktop.highlight import HighlightOverlay

            self.highlight = HighlightOverlay()
            self.bridge.highlightTarget.connect(self._on_highlight)
        except Exception as e:
            logger.warning("Highlight overlay unavailable: %s", e)
        try:
            from newgen.experience.desktop.edge_glow import EdgeGlow

            self.edge_glow = EdgeGlow()
            self.edge_glow.set_enabled(bool(getattr(settings, "edge_glow_enabled", True)))
            self.bridge.stateChanged.connect(self._on_state_for_glow)
        except Exception as e:
            logger.warning("Edge glow unavailable: %s", e)

        # Wake word (optional)
        self.wake_listener: Any = None
        self._setup_wake_word()
        self.bridge.set_settings_listener(self._on_settings_changed)

        self.kernel.set_confirmation_callback(self.bridge.request_confirmation)
        self.overlay.show()

    # ------------------------------------------------------------------ wiring

    def _apply_ui_settings(self) -> None:
        apply = getattr(self.overlay, "applySettings", None) or getattr(self.overlay, "apply_settings", None)
        if callable(apply):
            try:
                apply(json.loads(self.bridge.getSettings()))
            except Exception as e:
                logger.debug("applySettings: %s", e)

    def _on_highlight(self, payload: str) -> None:
        if self.highlight is None:
            return
        try:
            d = json.loads(payload)
            self.highlight.show_target(int(d["x"]), int(d["y"]), int(d["w"]), int(d["h"]),
                                       label=str(d.get("label", "")), ms=int(d.get("ms", 1400)))
        except Exception as e:
            logger.debug("Highlight failed: %s", e)

    def _on_state_for_glow(self, payload: str) -> None:
        if self.edge_glow is None:
            return
        try:
            self.edge_glow.set_state(json.loads(payload).get("state", "idle"))
        except Exception as e:
            logger.debug("Edge glow state: %s", e)

    def _local_transcriber(self) -> Any:
        """On-device speech-to-text (Parakeet) for double-checking the voice phrases, or None.
        Never the cloud: the always-on listener must not send audio anywhere."""
        provider = getattr(self.kernel, "_stt_provider", None)
        local = getattr(provider, "primary", provider)
        try:
            if local is None or not str(local.get_name()).startswith("parakeet") or not local.is_available():
                return None
        except Exception:
            return None
        from newgen.providers.local.parakeet_stt import to_float32

        return lambda pcm: local._transcribe_sync(*to_float32(pcm))

    def _setup_wake_word(self) -> None:
        enabled = bool(getattr(self.settings, "wake_word_enabled", False))
        self._wake_phrase = str(getattr(self.settings, "wake_word", ""))
        if self.wake_listener is not None:
            try:
                self.wake_listener.stop()
            except Exception:
                pass
            self.wake_listener = None
            self.bridge.set_wake_listener(None)
        if not enabled:
            return
        try:
            from newgen.experience.voice.wake_word import WakeWordListener

            def on_wake() -> None:  # called from the listener's thread
                QMetaObject.invokeMethod(self.bridge, "onWakeWord", Qt.ConnectionType.QueuedConnection)

            wake = str(getattr(self.settings, "wake_word", "hey_newgen"))
            listener: Any = None
            if wake.lower() in ("hey_newgen", "newgen"):
                # "Hey NewGen" / "Sleep NewGen" / "Shutdown NewGen" (sherpa-onnx keyword spotter)
                from newgen.experience.voice.keyword_listener import KeywordListener

                listener = KeywordListener(on_phrase=self.bridge.keywordHeard.emit, mic_hub=self.mic_hub,
                                           transcribe=self._local_transcriber())
                if not listener.ensure_available():
                    logger.warning("Hey NewGen unavailable (%s); using Hey Jarvis", listener.unavailable_reason)
                    listener, wake = None, "hey_jarvis"
            if listener is None:
                listener = WakeWordListener(on_wake=on_wake, model=wake)
            self.wake_listener = listener
            self.bridge.set_wake_listener(listener)

            def start_listener() -> None:  # first start may download the model files
                try:
                    if listener.start():
                        logger.info("Wake word listening (%s)", wake)
                    else:
                        logger.warning("Wake word unavailable: %s", getattr(listener, "unavailable_reason", ""))
                except Exception as e:
                    logger.warning("Wake word failed to start: %s", e)

            import threading

            threading.Thread(target=start_listener, name="wake-word-start", daemon=True).start()
        except Exception as e:
            logger.warning("Wake word not started: %s", e)

    def _on_settings_changed(self, settings: Any) -> None:
        if self.edge_glow is not None:
            self.edge_glow.set_enabled(bool(getattr(settings, "edge_glow_enabled", True)))
        want = bool(getattr(settings, "wake_word_enabled", False))
        phrase = str(getattr(settings, "wake_word", ""))
        if want != (self.wake_listener is not None) or (want and phrase != self._wake_phrase):
            self._setup_wake_word()
        enable_files = getattr(self.kernel, "enable_file_index", None)
        if callable(enable_files):
            enable_files(bool(getattr(settings, "file_index_enabled", False)))

    # ------------------------------------------------------------------ run

    async def run(self) -> None:
        logger.info("Desktop Experience starting (Alt+Space or click the notch)...")
        self.hotkey_manager.start()
        # External services (MCP servers) connect in the background
        asyncio.create_task(self.kernel.start_services())
        settings = getattr(self.bridge, "_settings", None)
        if settings is not None and getattr(settings, "file_index_enabled", False):
            enable_files = getattr(self.kernel, "enable_file_index", None)
            if callable(enable_files):
                enable_files(True)  # "Search inside files" was left on
        try:
            while True:
                await asyncio.sleep(3600)
        except asyncio.CancelledError:
            logger.info("Desktop App cancelled, shutting down...")
        finally:
            self.hotkey_manager.stop()
            self.mic_hub.stop()
            if self.wake_listener is not None:
                try:
                    self.wake_listener.stop()
                except Exception:
                    pass
            try:
                await self.kernel.stop_services()
            except Exception:
                pass
            self.app.quit()


def _log_unhandled(exc_type: Any, exc: BaseException, tb: Any) -> None:
    """PyQt aborts the process on an exception inside a Qt callback unless an excepthook
    is installed. A UI glitch must never kill the assistant, so log it instead."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    logger.error("Unhandled error in a UI callback", exc_info=(exc_type, exc, tb))


def start_desktop_interface(kernel: AgentKernel, settings: Any = None) -> None:
    """Entry point to start the Desktop GUI with the kernel."""
    sys.excepthook = _log_unhandled
    app = QApplication.instance() or QApplication(sys.argv)
    loop = QEventLoop(app)
    asyncio.set_event_loop(loop)

    desktop_app = DesktopApp(kernel, settings)

    with loop:
        try:
            loop.run_until_complete(desktop_app.run())
        except RuntimeError as e:
            if "Event loop stopped before Future completed" not in str(e):
                raise
