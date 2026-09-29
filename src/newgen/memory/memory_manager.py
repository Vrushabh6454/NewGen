import logging
from typing import Any

from newgen.memory.working import WorkingMemory
from newgen.memory.conversation_store import ConversationStore
from newgen.memory.fact_memory import FactMemory
from newgen.memory.fact_extractor import FactExtractor

logger = logging.getLogger(__name__)

class MemoryManager:
    """Coordinates all memory layers: Working (RAM), Conversation (SQLite), Facts (SQLite)."""
    
    def __init__(self):
        self.working = WorkingMemory(max_recent=20)
        self.conversations = ConversationStore()
        self.facts = FactMemory()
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
            result_summary=agent_response[:100] if agent_response else "",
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
            parts.append("\nRecent Conversation:")
            for turn in recent:
                parts.append(f"User: {turn['input']}")
                
                # Truncate agent response slightly if it's very long, to avoid repetition loop
                result = turn['result']
                if len(result) > 150:
                    result = result[:147] + "..."
                parts.append(f"Agent: {result}\n")
        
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
