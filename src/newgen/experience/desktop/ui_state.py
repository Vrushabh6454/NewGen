"""UI State Machine — maps kernel lifecycle events to overlay display states.

Each UI state corresponds to a visual configuration of the overlay:
headline text, narration, input visibility, sequence node states, etc.

States:
    idle        → Nothing happening, glyph visible
    activated   → User opened overlay, input shown
    listening   → Mic active, voice animation running
    understanding → Classifying intent  
    perceiving  → Reading screen / accessibility tree
    planning    → Creating execution plan
    executing   → Running plan steps
    verifying   → Checking results
    completed   → Task done, showing result
    paused      → Task paused by user
    interrupted → Task cancelled
    confirmation→ Awaiting user confirmation for risky action
    error       → Task failed
    recovery    → Retrying after error
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class UIState(str, Enum):
    """Visual states for the overlay UI."""
    IDLE = "idle"
    ACTIVATED = "activated"
    LISTENING = "listening"
    UNDERSTANDING = "understanding"
    PERCEIVING = "perceiving"
    PLANNING = "planning"
    REPLANNING = "replanning"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    PAUSED = "paused"
    INTERRUPTED = "interrupted"
    CONFIRMATION = "confirmation"
    ERROR = "error"
    RECOVERY = "recovery"
    AWAITING_INPUT = "awaiting_input"


@dataclass
class SequenceNodeState:
    """State for one node in the spatial sequence (Context/Target/Action/Verify)."""
    status: str = "pending"  # pending, active, done, error
    value: str = ""
    detail: str = ""
    
    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "val": self.value, "det": self.detail}


@dataclass
class UISnapshot:
    """Complete snapshot of what the overlay should display right now."""
    state: UIState = UIState.IDLE
    headline: str = "What would you like to do?"
    narration: str = ""
    
    # Input
    show_input: bool = False
    input_placeholder: str = "Ask NewGen anything..."
    
    # Focus beacon  
    show_focus: bool = False
    focus_text: str = ""
    focus_detail: str = ""
    focus_tone: str = "normal"  # normal, dim, alert
    
    # Sequence nodes
    show_sequence: bool = False
    steps: list[SequenceNodeState] = field(default_factory=list)
    # Overall progress through the plan (0 = unknown)
    step_num: int = 0
    total_steps: int = 0
    
    # Desktop target frame
    show_target_frame: bool = False
    target_title: str = ""
    target_coord: str = ""
    
    # Relational context
    show_relational: bool = False
    rel_context_title: str = ""
    rel_context_note: str = ""
    rel_target_title: str = ""
    rel_target_note: str = ""
    
    # Action buttons
    buttons: list[dict[str, Any]] = field(default_factory=list)
    
    # Streaming response
    show_response: bool = False
    response_text: str = ""

    # Approval request (CONFIRMATION state only):
    # {action, target, value, risk, description, reason, cwd, command, allowSession}
    approval: dict[str, Any] | None = None

    # Queue / background bookkeeping
    queued: int = 0      # commands waiting behind the current one
    unread: int = 0      # tasks that finished in the background and were not viewed yet
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize for transmission to the JS frontend."""
        return {
            "state": self.state.value,
            "headline": self.headline,
            "narration": self.narration,
            "showInput": self.show_input,
            "inputPlaceholder": self.input_placeholder,
            "showFocus": self.show_focus,
            "focusText": self.focus_text,
            "focusDetail": self.focus_detail,
            "focusTone": self.focus_tone,
            "showSequence": self.show_sequence,
            "steps": [s.to_dict() for s in self.steps],
            "stepNum": self.step_num,
            "totalSteps": self.total_steps,
            "showTargetFrame": self.show_target_frame,
            "targetTitle": self.target_title,
            "targetCoord": self.target_coord,
            "showRelational": self.show_relational,
            "relContextTitle": self.rel_context_title,
            "relContextNote": self.rel_context_note,
            "relTargetTitle": self.rel_target_title,
            "relTargetNote": self.rel_target_note,
            "buttons": self.buttons,
            "showResponse": self.show_response,
            "responseText": self.response_text,
            "approval": self.approval,
            "queued": self.queued,
            "unread": self.unread,
        }


class UIStateMachine:
    """Maps kernel events to UISnapshot instances.
    
    The overlay calls `transition()` whenever it receives a kernel event,
    and gets back a full UISnapshot describing what to render.
    """
    
    def __init__(self) -> None:
        self._current_state = UIState.IDLE
        self._current_command: str = ""
        self._active_window: str = ""
        self._active_window_detail: str = ""
        self._screen_resolution: str = ""
        self._task_target: str = ""
        self._error_message: str = ""
        self._result_text: str = ""
        self.queued: int = 0   # copied into every snapshot (bridge keeps it current)
        self.unread: int = 0
        
    @property
    def current_state(self) -> UIState:
        return self._current_state

    def set_queue(self, queued: int) -> None:
        self.queued = max(0, int(queued))

    def set_unread(self, unread: int) -> None:
        self.unread = max(0, int(unread))
    
    def update_desktop_context(
        self,
        active_window: str = "",
        window_detail: str = "",
        resolution: str = "",
    ) -> None:
        """Update cached desktop context from perception layer."""
        if active_window:
            self._active_window = active_window
        if window_detail:
            self._active_window_detail = window_detail
        if resolution:
            self._screen_resolution = resolution
    
    def transition(self, new_state: UIState, **kwargs) -> UISnapshot:
        """Transition to a new UI state and return the snapshot to render.
        
        Args:
            new_state: The target UIState.
            **kwargs: Additional context (command, error, result, etc.)
            
        Returns:
            UISnapshot describing the complete UI configuration.
        """
        self._current_state = new_state
        
        command = kwargs.get("command", self._current_command)
        if command:
            self._current_command = command
            
        error = kwargs.get("error", "")
        if error:
            self._error_message = error
            
        result = kwargs.get("result", "")
        if result:
            self._result_text = result
            
        target = kwargs.get("target", "")
        if target:
            self._task_target = target
            
        cap_headline = self._current_command
        if cap_headline:
            cap_headline = cap_headline[0].upper() + cap_headline[1:]
        
        snap = UISnapshot(state=new_state, queued=self.queued, unread=self.unread)
        
        if new_state == UIState.IDLE:
            snap.headline = "What would you like to do?"
            snap.show_input = False
            return snap
            
        if new_state == UIState.ACTIVATED:
            snap.headline = "What would you like to do?"
            snap.show_input = True
            return snap
            
        if new_state == UIState.LISTENING:
            snap.headline = "Listening..."
            snap.show_input = True
            return snap
            
        if new_state == UIState.UNDERSTANDING:
            snap.headline = cap_headline or "Processing..."
            snap.narration = "Classifying intent..."
            snap.show_focus = True
            snap.focus_text = "Understanding the request"
            snap.focus_detail = f"Analyzing: {self._current_command[:60]}"
            return snap
            
        if new_state == UIState.PERCEIVING:
            snap.headline = cap_headline or "Reading screen..."
            snap.show_focus = True
            snap.focus_text = self._active_window or "Reading screen"
            snap.focus_detail = self._active_window_detail or "Accessibility tree"
            snap.show_target_frame = True
            snap.target_title = self._active_window or "Desktop"
            snap.target_coord = self._screen_resolution or "Screen 1"
            snap.show_relational = True
            snap.rel_context_title = self._active_window or "Desktop"
            snap.rel_context_note = "Active window"
            snap.rel_target_title = self._task_target or self._current_command[:30]
            snap.rel_target_note = "Detected on screen"
            return snap
            
        if new_state == UIState.PLANNING:
            snap.headline = cap_headline or "Planning..."
            snap.show_focus = True
            snap.focus_text = "Creating execution plan"
            snap.focus_detail = self._task_target or self._current_command[:40]
            snap.show_target_frame = bool(self._active_window)
            snap.target_title = self._active_window or ""
            snap.target_coord = self._screen_resolution or ""
            snap.show_sequence = True
            snap.steps = [
                SequenceNodeState("done", self._active_window or "Desktop", "Current context"),
                SequenceNodeState("active", self._task_target or self._current_command[:30], "Selected target"),
                SequenceNodeState("pending", "Execute", "Next"),
                SequenceNodeState("pending", "Confirm result", "Later")
            ]
            snap.buttons = [{"label": "Cancel", "action": "cancel", "danger": True}]
            return snap
            
        if new_state == UIState.EXECUTING:
            step_info = kwargs.get("step_info", "")
            step_num = kwargs.get("step_num", 0)
            total_steps = kwargs.get("total_steps", 0)
            
            snap.headline = cap_headline or "Executing..."
            snap.show_focus = True
            snap.focus_text = step_info or (f"Executing step {step_num}" if step_num else "Executing...")
            snap.focus_detail = f"Step {step_num}/{total_steps}" if step_num and total_steps else ""
            snap.show_target_frame = bool(self._active_window)
            snap.target_title = self._active_window or ""
            snap.target_coord = self._screen_resolution or ""
            snap.show_sequence = True
            
            # Since we may not have the full plan steps here easily,
            # we can show a dynamic progress sequence based on step_num.
            dynamic_steps = []
            if step_num > 1:
                dynamic_steps.append(SequenceNodeState("done", f"Step {step_num-1}", "Completed"))
            dynamic_steps.append(SequenceNodeState("active", step_info or f"Step {step_num}", "In progress"))
            if step_num < total_steps:
                dynamic_steps.append(SequenceNodeState("pending", f"Step {step_num+1}", "Next"))
            
            snap.steps = dynamic_steps
            snap.step_num, snap.total_steps = step_num, total_steps
            snap.buttons = [
                {"label": "Pause", "action": "pause"},
                {"label": "Cancel", "action": "cancel", "danger": True},
            ]
            return snap
            
        if new_state == UIState.VERIFYING:
            snap.headline = cap_headline or "Verifying..."
            snap.show_focus = True
            snap.focus_text = "Checking the result"
            snap.focus_detail = "Verifying execution outcome"
            snap.show_target_frame = bool(self._active_window)
            snap.target_title = self._active_window or ""
            snap.target_coord = self._screen_resolution or ""
            snap.show_sequence = True
            snap.steps = [
                SequenceNodeState("done", "Execution", "Completed"),
                SequenceNodeState("active", "Confirming result", "Checking...")
            ]
            return snap
            
        if new_state == UIState.COMPLETED:
            snap.headline = f"✓ {self._result_text or 'Task completed'}"
            snap.show_response = bool(self._result_text)
            snap.response_text = self._result_text
            return snap
            
        if new_state == UIState.PAUSED:
            snap.headline = cap_headline or "Paused"
            snap.show_focus = True
            snap.focus_text = "Paused"
            snap.focus_detail = "Task state preserved"
            snap.focus_tone = "dim"
            snap.show_sequence = True
            snap.steps = [
                SequenceNodeState("done", "Progress", "Preserved"),
                SequenceNodeState("active", "Paused", "Awaiting resume")
            ]
            snap.buttons = [
                {"label": "Resume", "action": "resume", "primary": True},
                {"label": "Cancel", "action": "cancel", "danger": True},
            ]
            return snap
            
        if new_state == UIState.INTERRUPTED:
            snap.headline = "Task interrupted"
            snap.buttons = [
                {"label": "Restart", "action": "restart", "primary": True},
                {"label": "Dismiss", "action": "dismiss"},
            ]
            return snap
            
        if new_state == UIState.CONFIRMATION:
            approval = kwargs.get("approval")
            approval = dict(approval) if isinstance(approval, dict) else None
            action_title = kwargs.get("action_title", "")
            if approval is not None:
                approval.setdefault("allowSession", False)
                if not action_title:
                    action_title = approval.get("description") or (
                        f"Allow '{approval.get('action', 'this action')}'?")
            snap.headline = action_title or "Authorize this action?"
            snap.show_focus = True
            snap.focus_text = "Confirmation required"
            risk = str((approval or {}).get("risk") or "").lower()
            snap.focus_detail = (
                (approval or {}).get("reason")
                or ({"critical": "This action is irreversible", "high": "This action may have significant effects"}
                    .get(risk, "This action may have significant effects")))
            snap.focus_tone = "alert"
            snap.approval = approval
            snap.buttons = [
                {"label": "Deny", "action": "deny"},
                {"label": "Allow once", "action": "confirm", "primary": True},
            ]
            if approval is not None and approval.get("allowSession"):
                snap.buttons.append({"label": "Allow for session", "action": "confirm_session"})
            return snap
            
        if new_state == UIState.ERROR:
            snap.headline = self._error_message or "Something went wrong"
            snap.show_focus = True
            snap.focus_text = "Error occurred"
            snap.focus_detail = self._error_message[:80] if self._error_message else ""
            snap.focus_tone = "alert"
            snap.buttons = [
                {"label": "Retry", "action": "retry", "primary": True},
                {"label": "Dismiss", "action": "dismiss"},
            ]
            return snap
            
        if new_state == UIState.RECOVERY:
            snap.headline = cap_headline or "Recovering..."
            snap.show_focus = True
            snap.focus_text = "Retrying..."
            snap.focus_detail = "Attempting alternative approach"
            return snap
            
        if new_state == UIState.REPLANNING:
            attempt = kwargs.get("attempt", 1)
            max_attempts = kwargs.get("max_attempts", 3)
            snap.headline = "Replanning..."
            snap.show_focus = True
            snap.focus_text = "Hold on, that didn't work."
            snap.focus_detail = f"I'm rethinking the plan ({attempt}/{max_attempts})..."
            snap.focus_tone = "alert"
            snap.buttons = [{"label": "Cancel", "action": "cancel", "danger": True}]
            return snap
            
        if new_state == UIState.AWAITING_INPUT:
            question = kwargs.get("question", "Need more info...")
            snap.headline = question
            snap.show_input = True
            snap.input_placeholder = "Type your answer..."
            snap.show_focus = True
            snap.focus_text = "Awaiting your input"
            snap.focus_detail = "Paused execution"
            snap.focus_tone = "alert"
            snap.buttons = [{"label": "Cancel", "action": "cancel", "danger": True}]
            return snap
            
        return snap
