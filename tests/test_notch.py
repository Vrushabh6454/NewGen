"""Tests for the native notch UI (runs headless with Qt's offscreen platform)."""

from __future__ import annotations

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PyQt6.QtWidgets")
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, pyqtSignal  # noqa: E402
from PyQt6.QtGui import QFocusEvent, QKeyEvent, QMouseEvent  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402

from newgen.experience.desktop.notch import PILL_SIZE, SHADOW, Mode, NotchWindow  # noqa: E402
from newgen.experience.desktop.ui_state import UIState, UIStateMachine  # noqa: E402

APPROVAL = {
    "action": "terminal.run",
    "target": "powershell",
    "value": "Remove-Item -Recurse build",
    "command": "Remove-Item -Recurse build",
    "risk": "high",
    "description": "Run a shell command",
    "reason": "outside the sandbox",
    "cwd": "D:/project/NewGen",
    "allowSession": True,
}
FILE_CARD = {"kind": "file", "title": "notes.txt",
             "data": {"path": "D:/x/notes.txt", "size": 1234, "undoable": True, "task_id": "t9"}}
COMMAND_CARD = {"kind": "command", "title": "python --version", "body": "Python 3.12.3",
                "data": {"command": "python --version", "exit_code": 0, "output": "Python 3.12.3"}}
DEFAULT_SETTINGS = {
    "model": "gemini-3.8-flash", "cloudOnline": True, "budgetUsedUsd": 0.42, "budgetLimitUsd": 2.0,
    "budgetPct": 21, "jevAvailable": True, "voiceEnabled": True, "wakeWordEnabled": False,
    "wakeWord": "Hey NewGen", "accent": "#7C9CFF", "position": "top", "monitor": -1, "theme": "dark",
    "reducedMotion": False, "ttsEnabled": True,
}


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class FakeBridge(QObject):
    stateChanged = pyqtSignal(str)
    responseChunk = pyqtSignal(str)
    streamFinished = pyqtSignal(str)
    audioLevel = pyqtSignal(float)
    speakingChanged = pyqtSignal(bool)
    resultCard = pyqtSignal(str)
    taskFinishedInBackground = pyqtSignal(str)
    queueChanged = pyqtSignal(int)
    settingsChanged = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, str]] = []
        self.machine = UIStateMachine()
        self.settings = dict(DEFAULT_SETTINGS)
        self.history = [
            {"id": "t1", "input": "rename the screenshots", "status": "completed", "result": "ok",
             "created": "2026-10-22T09:00:00", "duration_ms": 4800, "undoable": True},
            {"id": "t2", "input": "check python version", "status": "failed", "result": "",
             "created": "2026-10-21T09:00:00", "duration_ms": 1200, "undoable": False},
        ]
        self.suggestions = [
            {"text": "open notepad", "kind": "recent", "hint": "recent"},
            {"text": "organise downloads", "kind": "routine", "hint": "3 steps"},
            {"text": "find <query>", "kind": "command", "hint": "search files"},
        ]

    def getSuggestions(self, prefix: str) -> str:
        self.calls.append(("suggest", prefix))
        return json.dumps([s for s in self.suggestions if s["text"].startswith(prefix)])

    def getTaskHistory(self) -> str:
        self.calls.append(("history", ""))
        return json.dumps(self.history)

    def getSettings(self) -> str:
        return json.dumps(self.settings)

    def setSetting(self, key: str, value: str) -> None:
        self.calls.append(("setting", f"{key}={value}"))
        self.settings[key] = json.loads(value)

    def handleAction(self, action: str) -> None:
        self.calls.append(("action", action))

    def submitCommand(self, text: str) -> None:
        self.calls.append(("submit", text))

    def activate(self) -> None:
        self.calls.append(("activate", ""))
        self.emit(UIState.ACTIVATED)

    def deactivate(self) -> None:
        self.calls.append(("deactivate", ""))
        self.emit(UIState.IDLE)

    def startListening(self) -> None:
        self.calls.append(("listen", ""))

    def stopListening(self) -> None:
        self.calls.append(("stop_listen", ""))

    def emit(self, state: UIState, voice: bool = False, **kw) -> None:
        if "command" not in kw and not self.machine._current_command:
            kw["command"] = "check python version"
        snap = self.machine.transition(state, **kw).to_dict()
        snap["voice"] = voice
        self.stateChanged.emit(json.dumps(snap))


@pytest.fixture
def ui(qapp):
    bridge = FakeBridge()
    win = NotchWindow()
    win.attach_bridge(bridge)
    win.show()
    yield win, bridge
    win.close()


def click(win: NotchWindow, label: str) -> None:
    btn = next(b for b in win.action_buttons if not b.isHidden() and b.text() == label)
    btn.click()


def last_action(bridge: FakeBridge) -> str:
    return [v for k, v in bridge.calls if k == "action"][-1]


class TestShape:
    def test_starts_as_small_pill(self, ui):
        win, _ = ui
        assert win.mode == Mode.PILL
        size = win._island_size(win.mode)
        assert size.width() <= 220 and size.height() <= 40

    def test_never_covers_the_screen(self, ui):
        """The window is only the island + shadow, so the desktop stays clickable."""
        win, bridge = ui
        for state in UIState:
            bridge.emit(state)
            size = win._island_size(win.mode)
            assert size.width() + 2 * SHADOW <= 720
            assert size.height() + 2 * SHADOW <= 540

    def test_progress_shows_only_the_current_step(self, ui):
        win, bridge = ui
        bridge.emit(UIState.PLANNING, target="python")
        assert win.mode == Mode.STRIP
        card = win.step_card
        assert card.label == "python" and card.status == "active"
        assert (card.index, card.total) == (2, 4)

    def test_long_reply_opens_panel_and_can_be_hidden(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        bridge.responseChunk.emit("<speak>Here's a story.</speak>\n" + "Once upon a time " * 20)
        assert win.mode == Mode.PANEL
        win.toggle_response()
        assert win.mode == Mode.STRIP
        win.toggle_response()
        assert win.mode == Mode.PANEL

    def test_short_reply_stays_in_strip(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        bridge.responseChunk.emit("<speak>7.</speak>")
        bridge.streamFinished.emit("<speak>7.</speak>")
        bridge.emit(UIState.COMPLETED, result="7.")
        assert win.mode == Mode.STRIP
        assert "7." in win.headline.property("fullText")


class TestButtons:
    def test_confirmation_after_executing_sends_right_actions(self, ui):
        """Regression: buttons reused from the previous state kept their old action."""
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        bridge.emit(UIState.CONFIRMATION, action_title="Allow 'terminal.run'?")
        click(win, "Allow once")
        assert last_action(bridge) == "confirm"

        bridge.emit(UIState.CONFIRMATION, action_title="Allow 'terminal.run'?")
        click(win, "Deny")
        assert last_action(bridge) == "deny"

    def test_every_state_pair(self, ui):
        win, bridge = ui
        states = [UIState.PLANNING, UIState.EXECUTING, UIState.PAUSED, UIState.CONFIRMATION,
                  UIState.ERROR, UIState.INTERRUPTED, UIState.REPLANNING, UIState.AWAITING_INPUT]
        for before in states:
            for after in states:
                bridge.emit(before)
                bridge.emit(after)
                expected = json.loads(json.dumps(bridge.machine.transition(after).to_dict()))["buttons"]
                for spec in expected:
                    bridge.emit(after)
                    click(win, spec["label"])
                    assert last_action(bridge) == spec["action"], (before, after, spec)

    def test_double_click_sends_once(self, ui):
        win, bridge = ui
        bridge.emit(UIState.CONFIRMATION)
        click(win, "Allow once")
        click(win, "Allow once")
        assert [v for k, v in bridge.calls if k == "action"] == ["confirm"]


class TestBehaviour:
    def test_step_card_slides_forward_with_plan_progress(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_info="file.read → notes.txt", step_num=1, total_steps=3)
        card = win.step_card
        assert (card.label, card.index, card.total) == ("file.read → notes.txt", 1, 3)

        bridge.emit(UIState.EXECUTING, step_info="respond", step_num=2, total_steps=3)
        assert win.step_card is card  # same widget, updated in place
        assert (card.label, card.index) == ("respond", 2)
        assert card.animating and card._prev is not None
        assert card._prev[:2] == ("done", "file.read → notes.txt")  # old step leaves as done

    def test_same_step_update_does_not_animate(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_info="respond", step_num=1, total_steps=1)
        win.step_card._anim.stop()
        bridge.emit(UIState.EXECUTING, step_info="respond", step_num=1, total_steps=1)
        assert not win.step_card.animating

    def test_new_task_starts_without_slide(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_info="old task", step_num=1, total_steps=1)
        bridge.emit(UIState.COMPLETED, result="done")
        bridge.emit(UIState.EXECUTING, step_info="new task", step_num=1, total_steps=2)
        assert win.step_card.label == "new task" and not win.step_card.animating

    def test_user_minimise_keeps_progress_in_pill(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=2)
        win.collapse_by_user()
        assert win.mode == Mode.PILL
        bridge.emit(UIState.EXECUTING, step_num=2, total_steps=2)
        assert win.mode == Mode.PILL
        assert win.headline.property("fullText") == "Working"

    def test_approval_reopens_minimised_notch(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        win.collapse_by_user()
        bridge.emit(UIState.CONFIRMATION)
        assert win.mode == Mode.STRIP

    def test_submit_sends_command(self, ui):
        win, bridge = ui
        bridge.emit(UIState.ACTIVATED)
        win.input.setText("open notepad")
        win.input.returnPressed.emit()
        assert ("submit", "open notepad") in bridge.calls
        assert win.input.text() == ""

    def test_click_pill_opens_input(self, ui):
        win, bridge = ui
        assert win.mode == Mode.PILL
        win.expand_by_user(focus=False)
        assert ("activate", "") in bridge.calls
        assert win.mode == Mode.STRIP and win.input_row.isVisibleTo(win)

    def test_completed_reply_can_be_reopened_from_pill(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        long = "Line one of a long answer.\n" * 12
        bridge.responseChunk.emit(long)
        bridge.streamFinished.emit(long)
        bridge.emit(UIState.COMPLETED, result="done")
        win._response_open = False
        win._go(Mode.PILL)
        win.expand_by_user(focus=False)
        win.toggle_response()
        assert win.mode == Mode.PANEL
        assert "Line one" in win.response_view.toPlainText()


def key(widget, k, modifier=Qt.KeyboardModifier.NoModifier) -> None:
    QtWidgets.QApplication.sendEvent(widget, QKeyEvent(QEvent.Type.KeyPress, k, modifier))


class TestApprovalCard:
    def test_card_renders_risk_and_command(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        bridge.emit(UIState.CONFIRMATION, approval=APPROVAL)
        card = win.approval_card
        assert win.mode == Mode.STRIP and card.isVisibleTo(win)
        assert card.risk.text() == "HIGH"
        assert card.code.toPlainText() == "Remove-Item -Recurse build"
        assert "D:/project/NewGen" in card.cwd.text()
        assert "outside the sandbox" in card.reason.text()
        assert [b.text() for b in win.action_buttons_visible()] == ["Deny", "Allow once", "Allow for session"]
        assert win.input_row.isHidden()  # the card replaces the input while a decision is pending

    @pytest.mark.parametrize("label,action", [("Allow once", "confirm"), ("Allow for session", "confirm_session"),
                                              ("Deny", "deny")])
    def test_buttons_send_actions(self, ui, label, action):
        win, bridge = ui
        bridge.emit(UIState.CONFIRMATION, approval=APPROVAL)
        click(win, label)
        assert last_action(bridge) == action

    def test_session_button_only_when_allowed(self, ui):
        win, bridge = ui
        bridge.emit(UIState.CONFIRMATION, approval={**APPROVAL, "allowSession": False})
        assert [b.text() for b in win.action_buttons_visible()] == ["Deny", "Allow once"]

    def test_enter_confirms_and_escape_denies(self, ui):
        win, bridge = ui
        bridge.emit(UIState.CONFIRMATION, approval=APPROVAL)
        key(win, Qt.Key.Key_Return)
        assert last_action(bridge) == "confirm"
        bridge.emit(UIState.CONFIRMATION, approval=APPROVAL)
        key(win, Qt.Key.Key_Escape)
        assert last_action(bridge) == "deny"
        assert win.mode == Mode.STRIP  # Esc answered the approval instead of minimising

    def test_critical_risk_badge(self, ui):
        win, bridge = ui
        bridge.emit(UIState.CONFIRMATION, approval={**APPROVAL, "risk": "critical"})
        assert win.approval_card.risk.text().startswith("CRITICAL")


class TestResultCards:
    def test_cards_accumulate_and_clear_on_new_command(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=2)
        bridge.resultCard.emit(json.dumps(FILE_CARD))
        bridge.resultCard.emit(json.dumps(COMMAND_CARD))
        assert win.cards.count == 2
        assert win.cards_summary.text() == "1 file created · 1 command"
        assert win.cards_summary.isVisibleTo(win)
        bridge.emit(UIState.COMPLETED, result="done")
        win.input.setText("next task")
        win.input.returnPressed.emit()
        assert win.cards.count == 0

    def test_answer_to_a_question_keeps_cards(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=2)
        bridge.resultCard.emit(json.dumps(FILE_CARD))
        bridge.emit(UIState.AWAITING_INPUT, question="Which folder?")
        win.input.setText("Documents")
        win.input.returnPressed.emit()
        assert win.cards.count == 1

    def test_file_card_open_sends_open_action(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        bridge.resultCard.emit(json.dumps(FILE_CARD))
        card = win.cards.cards[0]
        card.button("Open").click()
        assert last_action(bridge) == "open:D:/x/notes.txt"
        card.button("Show in folder").click()
        assert last_action(bridge) == "reveal:D:/x/notes.txt"
        card.button("Undo").click()
        assert last_action(bridge) == "undo:t9"

    def test_command_card_copy_uses_clipboard(self, ui, qapp):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        bridge.resultCard.emit(json.dumps(COMMAND_CARD))
        card = win.cards.cards[0]
        assert card.badge.text() == "exit 0"
        before = [v for k, v in bridge.calls if k == "action"]
        card.button("Copy").click()
        assert qapp.clipboard().text() == "Python 3.12.3"
        assert [v for k, v in bridge.calls if k == "action"] == before  # handled locally

    def test_panel_shows_cards_above_reply(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        bridge.resultCard.emit(json.dumps(COMMAND_CARD))
        bridge.responseChunk.emit("Python 3.12.3 is installed.")
        bridge.streamFinished.emit("Python 3.12.3 is installed.")
        bridge.emit(UIState.COMPLETED, result="ok")
        win.toggle_response()
        assert win.mode == Mode.PANEL
        assert win.cards.isVisibleTo(win) and win.response_view.isVisibleTo(win)
        assert win.cards.y() < win.response_view.y()
        win.cards.set_collapsed(True)
        assert win.cards.scroll_area.isHidden()

    def test_all_kinds_render(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        for card in (
            {"kind": "web", "data": {"url": "https://example.com", "title": "Example"}},
            {"kind": "code", "data": {"language": "python", "code": "def f():\n    return 1"}},
            {"kind": "search", "data": {"query": "report", "hits": [{"name": "q3.xlsx", "path": "D:/d/q3.xlsx"}]}},
            {"kind": "text", "body": "All done."},
        ):
            bridge.resultCard.emit(json.dumps(card))
        kinds = [c.kind for c in win.cards.cards]
        assert kinds == ["web", "code", "search", "text"]
        win.cards.cards[0].button("Open").click()
        assert last_action(bridge) == "open:https://example.com"


class TestVoice:
    def test_waveform_appears_while_listening(self, ui):
        win, bridge = ui
        bridge.emit(UIState.LISTENING)
        assert win.waveform.isVisibleTo(win) and win.orb.isHidden()
        bridge.audioLevel.emit(0.8)
        assert win.waveform.level == pytest.approx(0.8)
        win.waveform.clicked.emit()
        assert ("stop_listen", "") in bridge.calls

    def test_waveform_appears_while_speaking(self, ui):
        win, bridge = ui
        bridge.emit(UIState.COMPLETED, result="7.")
        assert win.orb.isVisibleTo(win)
        bridge.speakingChanged.emit(True)
        assert win.waveform.isVisibleTo(win)
        win.waveform.clicked.emit()
        assert last_action(bridge) == "cancel_speech"
        bridge.speakingChanged.emit(False)
        assert win.orb.isVisibleTo(win) and win.waveform.isHidden()

    def test_mute_button(self, ui):
        win, bridge = ui
        bridge.emit(UIState.ACTIVATED)
        win.mute_btn.click()
        assert last_action(bridge) == "mute" and win.mute_btn.text() == "🔇"
        win.mute_btn.click()
        assert last_action(bridge) == "unmute"
        bridge.settingsChanged.emit(json.dumps({"ttsEnabled": False}))
        assert win.mute_btn.text() == "🔇"


class TestSuggestions:
    def test_typing_shows_suggestions_and_tab_accepts(self, ui):
        win, bridge = ui
        bridge.emit(UIState.ACTIVATED)
        win.input.setText("o")
        win.input.textEdited.emit("o")
        QTest.qWait(250)  # 120 ms debounce
        assert ("suggest", "o") in bridge.calls
        assert win.suggestions.isVisible()
        assert [r.text.text() for r in win.suggestions.rows if not r.isHidden()] == ["open notepad", "organise downloads"]
        key(win.input, Qt.Key.Key_Tab)
        assert win.input.text() == "open notepad"
        assert not win.suggestions.isVisible()

    def test_arrows_select_and_enter_submits(self, ui):
        win, bridge = ui
        bridge.emit(UIState.ACTIVATED)
        win._suggest_prefix = "o"
        win._fetch_suggestions()
        key(win.input, Qt.Key.Key_Down)
        key(win.input, Qt.Key.Key_Down)
        assert win.suggestions.current_text() == "organise downloads"
        key(win.input, Qt.Key.Key_Return)
        assert ("submit", "organise downloads") in bridge.calls

    def test_no_suggestions_until_something_is_typed(self, ui):
        """Regression: the list popped up on every focus of an empty input."""
        win, bridge = ui
        bridge.emit(UIState.ACTIVATED)
        win.input.setFocus()
        QtWidgets.QApplication.sendEvent(win.input, QFocusEvent(QEvent.Type.FocusIn))
        QTest.qWait(250)
        assert not win.suggestions.isVisible()
        assert not any(c[0] == "suggest" for c in bridge.calls)

    def test_clearing_the_text_hides_suggestions(self, ui):
        win, bridge = ui
        bridge.emit(UIState.ACTIVATED)
        win.input.setText("o")
        win.input.textEdited.emit("o")
        QTest.qWait(250)
        assert win.suggestions.isVisible()
        win.input.setText("")
        win.input.textEdited.emit("")
        assert not win.suggestions.isVisible()

    def test_escape_closes_only_the_popup(self, ui):
        win, bridge = ui
        bridge.emit(UIState.ACTIVATED)
        win._suggest_prefix = ""
        win._fetch_suggestions()
        assert win.suggestions.isVisible()
        key(win.input, Qt.Key.Key_Escape)
        assert not win.suggestions.isVisible() and win.mode == Mode.STRIP


class TestHistory:
    def test_history_view_lists_entries_and_undo(self, ui):
        win, bridge = ui
        win.open_history()
        assert win.mode == Mode.PANEL and win.view == "history"
        rows = win.history_view.visible_rows()
        assert [r.text.text() for r in rows] == ["rename the screenshots", "check python version"]
        assert rows[0].dot.text() == "✓" and rows[1].dot.text() == "✗"
        assert rows[0].undo.isVisibleTo(win) and rows[1].undo.isHidden()
        rows[0].undo.click()
        assert last_action(bridge) == "undo:t1"
        rows[1].rerun.click()
        assert last_action(bridge) == "rerun:t2"
        assert win.view == "main"  # running again returns to the live view

    def test_close_returns_to_previous_view(self, ui):
        win, bridge = ui
        bridge.emit(UIState.ACTIVATED)
        win.open_history()
        win.history_view.close_btn.click()
        assert win.view == "main" and win.mode == Mode.STRIP
        win.open_history()
        key(win, Qt.Key.Key_Escape)
        assert win.view == "main"

    def test_drag_moves_the_notch_and_double_click_resets_it(self, ui):
        win, bridge = ui
        saved: list[tuple[str, str]] = []
        bridge.setSetting = lambda key, value: saved.append((key, value))  # type: ignore[method-assign]
        home = win.geometry().topLeft()
        start = QPointF(win.width() / 2, SHADOW + 10)
        origin = win.mapToGlobal(start.toPoint()).toPointF()

        def mouse(kind, delta, buttons=Qt.MouseButton.LeftButton):
            glob = QPointF(origin.x() + delta[0], origin.y() + delta[1])
            ev = QMouseEvent(kind, start, glob, Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier)
            QtWidgets.QApplication.sendEvent(win, ev)

        mouse(QEvent.Type.MouseButtonPress, (0, 0))
        mouse(QEvent.Type.MouseMove, (-150, 60))
        mouse(QEvent.Type.MouseButtonRelease, (-150, 60), Qt.MouseButton.NoButton)
        assert win.geometry().topLeft() - home == QPoint(-150, 60)
        assert win.view == "main"  # a drag is not a pull-down any more
        assert saved[-1][0] == "notchOffset" and json.loads(saved[-1][1]) == "-150,60"

        # it keeps that spot when the island changes shape
        bridge.emit(UIState.ACTIVATED)
        assert win._offset == QPoint(-150, 60)

        ev = QMouseEvent(QEvent.Type.MouseButtonDblClick, start, origin, Qt.MouseButton.LeftButton,
                         Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QtWidgets.QApplication.sendEvent(win, ev)
        assert win._offset == QPoint(0, 0) and json.loads(saved[-1][1]) == "0,0"

    def test_drag_is_kept_on_screen(self, ui):
        win, _ = ui
        win._offset = QPoint(-100000, -100000)
        rect = win._geometry_for(win._island_size(win.mode))
        area = win._target_screen().geometry()
        assert rect.left() >= area.left() - SHADOW and rect.top() >= area.top() - SHADOW


class TestBackgroundToast:
    def test_toast_sets_unread_and_headline(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        win.collapse_by_user()
        bridge.responseChunk.emit("Renamed 12 files.")
        bridge.streamFinished.emit("Renamed 12 files.")
        bridge.resultCard.emit(json.dumps(FILE_CARD))
        bridge.emit(UIState.COMPLETED, result="Renamed 12 files.")
        assert win.mode == Mode.PILL
        bridge.taskFinishedInBackground.emit(json.dumps({"task_id": "t9", "title": "rename", "ok": True}))
        assert win.unread == 1
        assert win.headline.property("fullText") == "Done · click to view"
        win.open_unread()  # same as clicking the pill
        assert win.unread == 0 and win.mode == Mode.PANEL
        assert win.cards.isVisibleTo(win) and "Renamed" in win.response_view.toPlainText()

    def test_failed_toast(self, ui):
        win, bridge = ui
        bridge.taskFinishedInBackground.emit(json.dumps({"task_id": "t1", "title": "x", "ok": False}))
        assert win.headline.property("fullText") == "Failed · click to view"

    def test_queue_chip(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        bridge.queueChanged.emit(2)
        assert win.queue_chip.isVisibleTo(win) and win.queue_chip.text() == "+2 queued"
        bridge.queueChanged.emit(0)
        assert win.queue_chip.isHidden()


class TestSettings:
    def test_settings_view_from_bridge(self, ui):
        win, bridge = ui
        win.open_settings()
        view = win.settings_view
        assert win.mode == Mode.PANEL and view.isVisibleTo(win)
        assert view.model.text() == "gemini-3.8-flash" and view.cloud_dot.on and view.jev_dot.on
        assert view.budget.pct == pytest.approx(0.21) and "$0.42 / $2.00" in view.budget_text.text()
        assert view.toggles["ttsEnabled"].isChecked() and not view.toggles["wakeWordEnabled"].isChecked()
        assert "Hey NewGen" in view.toggle_subs["wakeWordEnabled"].text()
        assert view.monitor.count() >= 2  # "Follow cursor" + at least one screen

    def test_settings_show_where_speech_is_transcribed(self, ui):
        win, bridge = ui
        bridge.settings["sttLabel"] = "On-device speech recognition (Parakeet)"
        win.open_settings()
        assert win.settings_view.toggle_subs["voiceEnabled"].text() == "On-device speech recognition (Parakeet)"

    def test_toggle_calls_set_setting(self, ui):
        win, bridge = ui
        win.open_settings()
        win.settings_view.toggles["ttsEnabled"].click()
        assert ("setting", "ttsEnabled=false") in bridge.calls
        assert win.mute_btn.text() == "🔇"
        win.settings_view.toggles["voiceEnabled"].click()
        assert ("setting", "voiceEnabled=false") in bridge.calls and win.mic.isHidden()

    def test_theme_and_accent_apply(self, ui):
        win, bridge = ui
        win.open_settings()
        win.settings_view.theme_seg.buttons["light"].click()
        assert ("setting", 'theme="light"') in bridge.calls
        assert win.theme.name == "light"
        assert "#111827" in win.headline.styleSheet()
        win.settings_view.swatches["#F472B6"].click()
        assert win._accent_override == "#F472B6"
        win.close_view()
        bridge.emit(UIState.IDLE)
        assert win.accent == "#F472B6"  # idle accent follows the chosen colour

    def test_position_bottom_moves_geometry(self, ui):
        win, bridge = ui
        top_y = win.geometry().y()
        win.applySettings({"position": "bottom"})
        screen = win.screen().geometry()
        assert win.geometry().y() > screen.center().y() > top_y
        assert win.geometry().bottom() - SHADOW <= screen.bottom()  # the island (not its shadow) stays on screen
        win.applySettings({"position": "top"})
        assert win.geometry().y() == top_y

    def test_reduced_motion_zeroes_durations(self, ui):
        win, bridge = ui
        bridge.settingsChanged.emit(json.dumps({"reducedMotion": True}))
        assert win.duration(420) == 0
        assert win.step_card._anim.duration() == 0
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=3)
        assert win._morph.duration() == 0
        assert not win._clock.isActive()
        win.applySettings({"reducedMotion": False})
        assert win.duration(420) == 420 and win.step_card._anim.duration() == 420

    def test_monitor_setting_pins_screen(self, ui):
        win, bridge = ui
        win.applySettings({"monitor": 0})
        assert win._target_screen() is QtWidgets.QApplication.screens()[0]
        win.applySettings({"monitor": -1})


class TestPolish:
    def test_hover_peek_widens_pill(self, ui):
        win, _ = ui
        assert win.mode == Mode.PILL
        win._peek = True
        assert win._island_size(Mode.PILL).width() == PILL_SIZE.width() + 24
        win._peek = False
        assert win._island_size(Mode.PILL).width() == PILL_SIZE.width()

    def test_buttons_have_accessible_names(self, ui):
        win, bridge = ui
        bridge.emit(UIState.CONFIRMATION, approval=APPROVAL)
        for b in win.action_buttons_visible():
            assert b.accessibleName() == b.text()
        for b in (win.mute_btn, win.history_btn, win.settings_btn, win.min_btn, win.mic):
            assert b.accessibleName()

    def test_enter_triggers_primary_outside_input(self, ui):
        win, bridge = ui
        bridge.emit(UIState.PAUSED)
        key(win, Qt.Key.Key_Return)
        assert last_action(bridge) == "resume"


class TestCardLifetime:
    def test_copy_then_clear_does_not_touch_deleted_button(self, qapp):
        """Regression: 'Copied' feedback timer fired on a deleted button and PyQt aborted the app."""
        from PyQt6.QtCore import QCoreApplication, QEvent
        from PyQt6.QtTest import QTest

        from newgen.experience.desktop.widgets.result_cards import ResultCardList

        cards = ResultCardList()
        card = cards.add_card({"kind": "command", "title": "echo", "body": "hi",
                               "data": {"command": "echo hi", "exit_code": 0, "output": "hi"}})
        btn = card.button("Copy")
        assert btn is not None
        btn.click()
        assert btn.text() == "Copied"
        cards.clear()  # a new command clears the cards before the 1.2 s timer fires
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        QTest.qWait(1400)  # the old code crashed the whole process here
        assert cards.count == 0


class TestMemories:
    MEMORIES = [
        {"id": "m1", "text": "The user is learning Japanese.", "kind": "note", "created": 3},
        {"id": "m2", "text": "The user's dog is called Bruno.", "kind": "profile", "created": 1},
        {"id": "m3", "text": "The user keeps reports in the work folder.", "kind": "preference", "created": 2},
    ]

    def _bridge(self, bridge):
        store = [dict(m) for m in self.MEMORIES]
        bridge.getMemories = lambda: json.dumps(store)
        bridge.updateMemory = lambda i, t: bridge.calls.append(("memory_edit", f"{i}={t}"))
        bridge.deleteMemory = lambda i: bridge.calls.append(("memory_delete", i))

    def test_opened_from_settings_sorted_by_kind(self, ui):
        win, bridge = ui
        self._bridge(bridge)
        win.open_settings()
        win.settings_view.memories_btn.click()
        assert win.view == "memories" and win.mode == Mode.PANEL
        rows = win.memories_view.visible_rows()
        assert [r.kind.text() for r in rows] == ["PROFILE", "PREFERENCE", "NOTE"]
        assert rows[0].text.text() == "The user's dog is called Bruno."
        assert win.memories_view.title.text() == "Memories · 3"

    def test_edit_delete_filter_and_back(self, ui):
        win, bridge = ui
        self._bridge(bridge)
        win.open_memories()
        row = win.memories_view.visible_rows()[0]
        row.text.setText("The user's dog is called Rocky.")
        row.text.editingFinished.emit()
        assert ("memory_edit", "m2=The user's dog is called Rocky.") in bridge.calls
        win.memories_view.visible_rows()[1].delete_btn.click()
        assert ("memory_delete", "m3") in bridge.calls
        assert len(win.memories_view.visible_rows()) == 2
        win.memories_view.filter.setText("japanese")
        assert [r.mem_id for r in win.memories_view.visible_rows()] == ["m1"]
        win.memories_view.filter.setText("zzz")
        assert win.memories_view.empty.isVisibleTo(win.memories_view)
        win.memories_view.close_btn.click()
        assert win.view == "settings"

    def test_empty_state(self, ui):
        win, bridge = ui
        bridge.getMemories = lambda: "[]"
        win.open_memories()
        assert win.memories_view.visible_rows() == []
        assert "Nothing saved yet" in win.memories_view.empty.text()


class TestBrowserSettings:
    def test_sites_listed_and_sign_out_needs_two_clicks(self, ui):
        win, bridge = ui
        bridge.settings["browserSites"] = ["github.com", "google.com", "amazon.in", "irctc.co.in"]
        bridge.clearBrowserData = lambda: bridge.calls.append(("clear_browser", ""))
        win.open_settings()
        view = win.settings_view
        assert view.browser_sub.text() == "Signed in: github.com, google.com, amazon.in +1"
        view.clear_browser_btn.click()
        assert view.clear_browser_btn.text() == "Click again to confirm"
        assert ("clear_browser", "") not in bridge.calls
        view.clear_browser_btn.click()
        assert ("clear_browser", "") in bridge.calls
        assert view.clear_browser_btn.text() == "Sign out of all"

    def test_no_sites(self, ui):
        win, bridge = ui
        bridge.settings["browserSites"] = []
        win.open_settings()
        assert win.settings_view.browser_sub.text() == "No saved sign-ins"
        assert not win.settings_view.clear_browser_btn.isEnabled()


class TestVoiceMode:
    """Talking hands-free: the notch shows the waveform and the steps, not the text box or a
    reply panel, unless there's a file or a multi-step result to look at."""

    LONG = "Paris is the capital of France. " * 12

    def test_spoken_reply_keeps_the_notch_compact(self, ui):
        win, bridge = ui
        bridge.emit(UIState.LISTENING, voice=True)
        assert win.input_row.isHidden()
        bridge.emit(UIState.EXECUTING, voice=True, step_num=1, total_steps=2)
        bridge.responseChunk.emit(self.LONG)
        bridge.streamFinished.emit(self.LONG)
        bridge.emit(UIState.COMPLETED, voice=True, result="Paris")
        assert win.mode == Mode.STRIP and win.input_row.isHidden()
        assert win.response_view.isHidden()

    def test_typed_reply_still_opens_the_panel(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        bridge.responseChunk.emit(self.LONG)
        assert win.mode == Mode.PANEL

    def test_a_file_result_opens_the_panel_in_voice_mode(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, voice=True, step_num=1, total_steps=1)
        bridge.resultCard.emit(json.dumps(FILE_CARD))
        bridge.responseChunk.emit("I saved table.py in Documents.")
        bridge.streamFinished.emit("I saved table.py in Documents.")
        bridge.emit(UIState.COMPLETED, voice=True, result="Saved")
        assert win.mode == Mode.PANEL and not win.cards.isHidden()

    def test_clicking_the_notch_brings_back_the_full_view(self, ui):
        win, bridge = ui
        bridge.emit(UIState.COMPLETED, voice=True, result="Paris")
        assert win.input_row.isHidden()
        pos = QPointF(win.width() / 2, SHADOW + 10)
        for kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
            buttons = Qt.MouseButton.LeftButton if kind == QEvent.Type.MouseButtonPress else Qt.MouseButton.NoButton
            ev = QMouseEvent(kind, pos, win.mapToGlobal(pos.toPoint()).toPointF(), Qt.MouseButton.LeftButton,
                             buttons, Qt.KeyboardModifier.NoModifier)
            QtWidgets.QApplication.sendEvent(win, ev)
        assert not win.input_row.isHidden()


class TestPanelSize:
    def test_short_reply_gets_a_short_panel(self, ui):
        win, bridge = ui
        bridge.emit(UIState.COMPLETED, result="ok")
        bridge.streamFinished.emit("Short answer.\n\nSecond line.")
        win._response_open = True
        win._apply_snapshot(win._snapshot)
        assert win._panel_size().height() < 300

    def test_collapsed_results_do_not_reserve_room(self, ui):
        win, bridge = ui
        bridge.emit(UIState.EXECUTING, step_num=1, total_steps=1)
        for _ in range(8):
            bridge.resultCard.emit(json.dumps(FILE_CARD))
        expanded = win.cards.content_height()
        win.cards.set_collapsed(True)
        assert win.cards.content_height() < 40 < expanded
