# Memory System Redesign — Persistent, Smart, Cross-Session

## Problem Statement

The current memory system has these flaws:
1. **No persistence** — Working memory is RAM-only, wiped on restart
2. **No fact extraction** — The agent never saves facts like "user's name is Vrush" to the SQLite `PreferenceMemory` 
3. **Dumb injection** — Raw conversation history is dumped into the prompt, causing the agent to repeat itself and mix up context
4. **No session boundaries** — The agent can't distinguish between "current session" and "past sessions"

## Architecture

```mermaid
graph TD
    A[User Input] --> B[AgentKernel]
    B --> C[MemoryManager]
    C --> D[WorkingMemory<br/>RAM - current session]
    C --> E[ConversationStore<br/>SQLite - all sessions]
    C --> F[FactMemory<br/>SQLite - extracted facts]
    C --> G[ContextAssembler]
    G --> H[LLM Prompt]
    
    B -->|after response| I[FactExtractor]
    I -->|auto-extract| F
    B -->|after response| E
```

### Memory Layers

| Layer | Storage | Lifetime | Purpose |
|-------|---------|----------|---------|
| **WorkingMemory** | RAM (deque) | Current session | Last N turns for immediate context |
| **ConversationStore** | SQLite | Forever | Full conversation history across sessions |
| **FactMemory** | SQLite | Forever (upsert) | Extracted facts: name, preferences, pet name, etc. |
| **ContextAssembler** | — | — | Builds the minimal, relevant prompt injection |

---

## Proposed Changes

### Memory Module

#### [NEW] [conversation_store.py](file:///d:/project/NewGen/src/newgen/memory/conversation_store.py)

SQLite-backed conversation history that persists across restarts.

```python
class ConversationStore:
    """Persistent conversation history using SQLite."""
    
    # Tables:
    # - sessions(id, started_at, ended_at)
    # - messages(id, session_id, role, content, timestamp)
    
    def save_turn(session_id, user_input, agent_response)
    def get_recent_turns(limit=10) -> list  # across sessions
    def get_session_turns(session_id, limit=20) -> list
    def get_last_session_summary() -> str  # for cross-session recall
    def start_session() -> session_id
    def end_session(session_id)
```

#### [NEW] [fact_extractor.py](file:///d:/project/NewGen/src/newgen/memory/fact_extractor.py)

Regex-based fact extraction (no LLM call needed for common patterns).

```python
class FactExtractor:
    """Extracts user facts from conversation turns using patterns."""
    
    # Patterns like:
    # "my name is X" → fact(user_name, X)
    # "I'm X years old" → fact(user_age, X)
    # "my pet name is X" / "my dog is named X" → fact(pet_name, X)
    # "I live in X" → fact(location, X)
    # "I like X" / "my favorite X is Y" → fact(favorite_X, Y)
    # "I work at X" / "I'm a X" → fact(occupation, X)
    # "my weight is X" → fact(weight, X)
    # "call me X" → fact(nickname, X)
    
    def extract_facts(user_input: str, agent_response: str) -> list[Fact]
```

#### [NEW] [memory_manager.py](file:///d:/project/NewGen/src/newgen/memory/memory_manager.py)

Single entry point that coordinates all memory operations.

```python
class MemoryManager:
    """Coordinates all memory layers."""
    
    def __init__(self):
        self.working = WorkingMemory()          # RAM
        self.conversations = ConversationStore() # SQLite
        self.facts = FactMemory()                # SQLite (renamed from PreferenceMemory)
        self.extractor = FactExtractor()         # Pattern-based
        self.session_id = self.conversations.start_session()
    
    def record_turn(self, user_input: str, agent_response: str):
        """Called after every response. Handles ALL memory recording."""
        # 1. Save to working memory (RAM, current session)
        self.working.add_task_summary(...)
        
        # 2. Save to conversation store (SQLite, persistent)
        self.conversations.save_turn(self.session_id, user_input, agent_response)
        
        # 3. Auto-extract facts from user input
        facts = self.extractor.extract_facts(user_input, agent_response)
        for fact in facts:
            self.facts.set_fact(fact.topic, fact.value)
    
    def get_context_for_prompt(self, current_input: str) -> str:
        """Build smart, minimal context injection for the LLM."""
        parts = []
        
        # 1. ALWAYS: Known facts about the user
        facts = self.facts.get_all_facts()
        if facts:
            parts.append("What I know about you:")
            for topic, value in facts.items():
                parts.append(f"  - {topic}: {value}")
        
        # 2. Current session: last 5 turns (compact format)
        recent = self.working.get_recent_context(limit=5)
        if recent:
            parts.append("\nRecent conversation:")
            for turn in recent:
                parts.append(f"  You: {turn['input']}")
                # Truncate agent response to avoid repetition
                result = turn['result'][:80] + "..." if len(turn['result']) > 80 else turn['result']
                parts.append(f"  Me: {result}")
        
        # 3. Cross-session: if this is a new session and no recent turns,
        #    load a brief summary from the last session
        if not recent:
            last_summary = self.conversations.get_last_session_summary()
            if last_summary:
                parts.append(f"\nLast session summary: {last_summary}")
        
        return "\n".join(parts) if parts else ""
    
    def shutdown(self):
        """Called on app exit."""
        self.conversations.end_session(self.session_id)
```

#### [MODIFY] [preference.py](file:///d:/project/NewGen/src/newgen/memory/preference.py)

Rename to `FactMemory` and add fact categories for better organization.

#### [MODIFY] [working.py](file:///d:/project/NewGen/src/newgen/memory/working.py)

Keep as-is for RAM-based session context. Remove `get_context_string()` — that responsibility moves to `MemoryManager.get_context_for_prompt()`.

---

### Kernel Integration

#### [MODIFY] [kernel.py](file:///d:/project/NewGen/src/newgen/core/kernel.py)

- Replace `self._working_memory` + `self._preference_memory` with single `self._memory = MemoryManager()`
- After every streamed response, call `self._memory.record_turn(user_input, full_result)`
- In `_execute_respond_stream`, replace current memory injection with `self._memory.get_context_for_prompt(step.target)`
- On shutdown, call `self._memory.shutdown()`

---

## Edge Cases Handled

| Case | How It's Handled |
|------|-----------------|
| First launch ever | Facts DB is empty, no injection. Agent behaves normally. |
| Returning after restart | Facts (name, pet, etc.) loaded from SQLite. Agent greets by name. |
| Mid-session recall | Working memory has last N turns. Agent knows what was just said. |
| Long sessions (token limit) | Only last 5 turns injected + truncated responses. Facts are always compact. |
| Fact updates ("my name is now X") | SQLite upsert overwrites old value. |
| Session boundaries | Each session has a unique ID. Cross-session summary is brief. |
| Agent repeating itself | Truncated agent responses in context + instruction "don't repeat previous responses" |
| Privacy / clear memory | `MemoryManager.clear_all()` wipes both SQLite DBs. |
| Multiple facts in one message | FactExtractor returns a list, all saved. |

## Verification Plan

### Automated Tests
```bash
python -m pytest tests/test_memory.py -v
```
- Test fact extraction patterns
- Test conversation store persistence
- Test context assembly output
- Test cross-session fact recall

### Manual Verification
1. Start `newgen`, say "my name is Vrush, my pet name is Dooggy"
2. Ask "whats my name" → should recall (within session)
3. Quit and restart
4. Ask "whats my name" → should STILL recall (cross-session via FactMemory)
5. Ask "do you remember my pet" → should recall Dooggy
6. Have a 10-turn conversation → verify no repetitive responses
