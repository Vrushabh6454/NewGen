"""Event bus — internal pub/sub system for NewGen.

The system reacts rather than polls (TRD §3.8). Components publish events
and subscribe to event types they care about.

Event types:
    - User events:   input received, confirmation response
    - System events: connectivity change, resource warning
    - Tool events:   tool execution started/completed/failed
    - Task events:   task state transitions
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Coroutine

logger = logging.getLogger(__name__)


class EventType(str, Enum):
    """Event categories for the internal bus."""

    # User events
    USER_INPUT = "user.input"
    USER_CONFIRMATION = "user.confirmation"

    # Task events
    TASK_CREATED = "task.created"
    TASK_STARTED = "task.started"
    TASK_COMPLETED = "task.completed"
    TASK_FAILED = "task.failed"
    TASK_CANCELLED = "task.cancelled"
    TASK_INTERRUPTED = "task.interrupted"
    TASK_PAUSED = "task.paused"
    TASK_RESUMED = "task.resumed"
    TASK_WAITING_FOR_INPUT = "task.waiting_for_input"
    TASK_REPLANNING = "task.replanning"

    # Decision events
    DECISION_COMPLETED = "decision.completed"

    # Step / recovery events
    STEP_COMPLETED = "step.completed"
    STEP_FAILED = "step.failed"
    RECOVERY_STARTED = "recovery.started"

    # Tool events
    TOOL_EXECUTING = "tool.executing"
    TOOL_COMPLETED = "tool.completed"
    TOOL_FAILED = "tool.failed"

    # System events
    CONNECTIVITY_CHANGED = "system.connectivity_changed"
    RESOURCE_WARNING = "system.resource_warning"
    BUDGET_WARNING = "system.budget_warning"
    BUDGET_EXCEEDED = "system.budget_exceeded"

    # Perception events
    SCREEN_CHANGED = "perception.screen_changed"
    VISION_REQUESTED = "perception.vision_requested"
    # data: {x, y, w, h, label, source: accessibility|ocr|vision, action: click|type|hover}
    TARGET_HIGHLIGHT = "perception.target_highlight"

    # Routines / undo
    ROUTINE_SAVED = "routine.saved"
    ROUTINE_STARTED = "routine.started"
    UNDO_PERFORMED = "undo.performed"

    # Queue
    TASK_QUEUED = "task.queued"

    # Reminders — data: {id, text, due (ISO), late (bool)}
    REMINDER_DUE = "reminder.due"


@dataclass
class Event:
    """An event on the internal bus."""

    type: EventType
    data: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# Type alias for event handler coroutines
EventHandler = Callable[[Event], Coroutine[Any, Any, None]]


class EventBus:
    """Simple async pub/sub event bus.

    Usage:
        bus = EventBus()

        async def on_task_completed(event: Event):
            print(f"Task done: {event.data}")

        bus.subscribe(EventType.TASK_COMPLETED, on_task_completed)
        await bus.publish(Event(type=EventType.TASK_COMPLETED, data={"id": "123"}))
    """

    def __init__(self) -> None:
        self._handlers: dict[EventType, list[EventHandler]] = defaultdict(list)
        self._global_handlers: list[EventHandler] = []

    def subscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Subscribe a handler to a specific event type.

        Args:
            event_type: The type of event to listen for.
            handler: Async callable invoked when the event fires.
        """
        self._handlers[event_type].append(handler)
        logger.debug("Subscribed %s to %s", handler.__name__, event_type.value)

    def subscribe_all(self, handler: EventHandler) -> None:
        """Subscribe a handler to ALL event types (e.g., for audit logging)."""
        self._global_handlers.append(handler)
        logger.debug("Subscribed %s to all events", handler.__name__)

    def unsubscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Remove a handler from an event type."""
        handlers = self._handlers.get(event_type, [])
        if handler in handlers:
            handlers.remove(handler)

    async def publish(self, event: Event) -> None:
        """Publish an event to all subscribed handlers.

        Handlers are invoked concurrently. Errors in one handler do not
        prevent other handlers from executing.

        Args:
            event: The event to publish.
        """
        handlers = list(self._handlers.get(event.type, []))
        handlers.extend(self._global_handlers)

        if not handlers:
            logger.debug("No handlers for event %s", event.type.value)
            return

        logger.debug(
            "Publishing %s to %d handler(s)", event.type.value, len(handlers)
        )

        # Run handlers concurrently, isolating failures
        results = await asyncio.gather(
            *(h(event) for h in handlers),
            return_exceptions=True,
        )

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                handler_name = handlers[i].__name__ if i < len(handlers) else "unknown"
                logger.error(
                    "Event handler '%s' failed for %s: %s",
                    handler_name,
                    event.type.value,
                    result,
                )

    def clear(self) -> None:
        """Remove all subscriptions."""
        self._handlers.clear()
        self._global_handlers.clear()
