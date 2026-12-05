"""Telling a new task from a follow-up, so earlier tasks don't leak into the current one.

A "thread" is one task and its follow-ups. When a message starts a new task, the earlier
thread's turns leave the agent's full history and stay only as one-line summaries.

The test is generic (no intent keywords):
* after a long pause (15 min) it's a new task;
* short messages (under 4 words: "close that", "yes", "the first one") are follow-ups;
* otherwise it's a new task when it's unrelated in meaning to the current thread's recent
  messages (cosine below 0.12 with the semantic-memory embedding model). Calibrated on real
  sessions: unrelated requests scored 0.02–0.09, follow-ups mostly 0.24–0.71. A follow-up that
  is misjudged still has the earlier task's one-line summary to go on.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

NEW_TASK_BELOW = 0.12
MIN_WORDS = 4
GAP_SECONDS = 15 * 60
RECENT_TURNS = 3

Embed = Callable[[list[str]], "np.ndarray | None"]


def thread_texts(turns: list[list[dict[str, Any]]], recent: int = RECENT_TURNS) -> list[str]:
    """The user's messages and the final replies of the last few turns."""
    texts: list[str] = []
    for turn in turns[-recent:]:
        user = next((str(m.get("content") or "") for m in turn if m.get("role") == "user"), "")
        reply = next((str(m.get("content") or "") for m in reversed(turn)
                      if m.get("role") == "assistant" and m.get("content")), "")
        texts += [t[:400] for t in (user, reply) if t.strip()]
    return texts


def is_new_task(text: str, recent_texts: list[str], embed: Embed | None, last_time: float | None,
                now: float | None = None) -> bool:
    if not recent_texts:
        return False
    now = time.time() if now is None else now
    if last_time is not None and now - last_time > GAP_SECONDS:
        return True
    if len(text.split()) < MIN_WORDS:
        return False
    if embed is None:
        return False
    try:
        vecs = embed([text, *recent_texts])
    except Exception as e:
        logger.debug("Task-thread embedding failed: %s", e)
        return False
    if vecs is None:
        return False  # model still loading: keep the thread
    score = float(np.max(vecs[1:] @ vecs[0]))
    logger.debug("Thread similarity %.2f for %r", score, text[:60])
    return score < NEW_TASK_BELOW
