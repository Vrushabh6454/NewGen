import logging
import re

from newgen.memory.working import WorkingMemory
from newgen.memory.conversation_store import ConversationStore
from newgen.memory.fact_memory import FactMemory
from newgen.memory.fact_extractor import FactExtractor

logger = logging.getLogger(__name__)

_SPEAK = re.compile(r"</?speak>")


def _brief(text: str, limit: int) -> str:
    """Shorten text to about `limit` chars, keeping its beginning and its end."""
    text = re.sub(r"\s+", " ", _SPEAK.sub("", text or "")).strip()
    if len(text) <= limit:
        return text
    head = int(limit * 0.4)
    tail = limit - head - 3
    return f"{text[:head].rstrip()} … {text[-tail:].lstrip()}"

class MemoryManager:
    """Coordinates all memory layers: Working (RAM), Conversation (SQLite), Facts (SQLite)."""
    
    def __init__(self, db_dir: str | None = None) -> None:
        """
        Args:
            db_dir: folder for conversations.db and facts.db (default ~/.newgen).
        """
        import os

        conv_path = os.path.join(db_dir, "conversations.db") if db_dir else None
        facts_path = os.path.join(db_dir, "facts.db") if db_dir else None
        self.working = WorkingMemory(max_recent=20)
        self.conversations = ConversationStore(db_path=conv_path)
        self.facts = FactMemory(db_path=facts_path)
        self.extractor = FactExtractor()
        
        # Start a new persistent session
        self.session_id = self.conversations.start_session()
        logger.info(f"MemoryManager initialized with session {self.session_id}")
        
    def record_turn(self, user_input: str, agent_response: str, task_id: str, success: bool = True) -> None:
        """Called after every response to update all memory layers."""
        
        # 1. Save to Working Memory (RAM, for immediate context)
        from newgen.memory.working import TaskSummary
        summary = TaskSummary(
            task_id=task_id,
            raw_input=user_input,
            # Keep the start and the end: a reply often ends with a question the next
            # message answers ("Would you like me to look it up?" → "yup").
            result_summary=_brief(agent_response or "", 600),
            success=success
        )
        self.working.add_task_summary(summary)
        
        # 2. Save to Conversation Store (SQLite, persistent)
        self.conversations.save_turn(self.session_id, user_input, agent_response)
        
        # 3. Auto-extract facts
        extracted_facts = self.extractor.extract_facts(user_input, agent_response)
        for fact in extracted_facts:
            self.facts.set_fact(fact.topic, fact.value)
            
    def get_context_for_prompt(self, current_input: str) -> str:
        """Build smart, minimal context injection for the LLM prompt."""
        parts = []
        
        # 1. ALWAYS inject known facts
        known_facts = self.facts.get_all_facts()
        if known_facts:
            parts.append("Background Facts:")
            for topic, value in known_facts.items():
                parts.append(f"- {topic}: {value}")
                
        # 2. Current session context (last 5 turns)
        recent = self.working.get_recent_context(limit=5)
        if recent:
            parts.append("\nRecent Conversation (oldest first; the last Agent line is what the user is replying to):")
            chronological = list(reversed(recent))  # working memory returns newest first
            for i, turn in enumerate(chronological):
                parts.append(f"User: {turn['input']}")
                # Older replies stay short to avoid repetition loops; the latest keeps more,
                # including its ending, so short answers like "yes" have their context.
                limit = 400 if i == len(chronological) - 1 else 160
                parts.append(f"Agent: {_brief(turn['result'], limit)}\n")
        
        # 3. If no recent turns in THIS session, try to get last session summary
        if not recent:
            last_summary = self.conversations.get_last_session_summary()
            if last_summary:
                parts.append(f"\nLast Session Summary: {last_summary}")
                
        return "\n".join(parts)
        
    def shutdown(self) -> None:
        """Clean up and end session."""
        self.conversations.end_session(self.session_id)
        self.working.clear()
        logger.info("MemoryManager shutdown complete.")
        
    def clear_all_memory(self) -> None:
        """Wipe EVERYTHING. Useful for reset commands."""
        # Wipe facts
        self.facts.clear_all()
        # Wipe conversations by resetting the DB file
        import os
        if os.path.exists(self.conversations.db_path):
            os.remove(self.conversations.db_path)
            self.conversations._init_db()
        # Wipe working memory
        self.working.clear()
        logger.info("ALL MEMORY WIPED.")
