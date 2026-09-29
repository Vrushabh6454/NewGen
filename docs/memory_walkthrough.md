# Memory System Redesign Walkthrough

I have completely overhauled the `NewGen` memory system to solve the issues with context injection, repetition, and session persistence.

## What Changed

The memory system is now split into three distinct, coordinated layers:

1. **`WorkingMemory` (RAM)**
   - Tracks the current active session.
   - We no longer dump raw interactions directly into the prompt. It's now tightly managed.
2. **`ConversationStore` (SQLite)** — [NEW]
   - Persistently saves every message into `~/.newgen/conversations.db`.
   - Organizes conversations by `session_id`.
   - On shutdown, it generates a brief topic summary for the session so the agent remembers what you talked about last time.
3. **`FactMemory` (SQLite)** — [Refactored]
   - Replaces the old `PreferenceMemory`.
   - Dedicated to storing specific, highly confident facts about the user (e.g., name, pet name, location, occupation).

## Smart Fact Extraction
I introduced a **`FactExtractor`** that runs silently in the background after every turn.
Instead of making an expensive, slow LLM call to figure out if it should remember something, it uses smart regex patterns.
- If you say "my name is Vrush" or "my pet is a dog named Dooggy", it automatically catches those facts and saves them to SQLite.
- These facts are injected cleanly at the top of the LLM prompt.

## Context Injection & Repetition Fix
Previously, the context engine was dumping large blocks of old conversation into the prompt, confusing the LLM into repeating old responses.
I built a **`MemoryManager`** that acts as the traffic controller:
- It injects exactly **5 recent turns**, heavily truncating the agent's past responses (so the model doesn't loop).
- It injects the bulleted list of persistent facts.
- If a new session starts, it injects a summary of the last session.

## Verification
I ran a python test to manually invoke the memory stack. It correctly identified the fact `user_name: Vrush`, stored the message history, and formatted it precisely without any duplicated bloat:

```text
Background Facts:
- user_name: Vrush

Recent Conversation:
User: my name is Vrush
Agent: hello Vrush
```

You can now test this by restarting your server. You'll notice it remembers facts across restarts, and it won't repeat itself from previous chat turns!
