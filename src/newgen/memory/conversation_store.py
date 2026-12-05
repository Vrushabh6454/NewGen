import sqlite3
import logging
import os
import time
from typing import Any
import uuid

logger = logging.getLogger(__name__)

class ConversationStore:
    """Persistent conversation history using SQLite."""
    
    def __init__(self, db_path: str | None = None) -> None:
        if db_path is None:
            home = os.path.expanduser("~")
            os.makedirs(os.path.join(home, ".newgen"), exist_ok=True)
            db_path = os.path.join(home, ".newgen", "conversations.db")
            
        self.db_path = db_path
        self._init_db()
        
    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    summary TEXT
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                )
            """)
            conn.commit()

    def start_session(self) -> str:
        """Create a new session and return its ID."""
        session_id = str(uuid.uuid4())
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO sessions (id, started_at) VALUES (?, ?)",
                (session_id, now)
            )
            conn.commit()
        logger.info(f"Started new conversation session: {session_id}")
        return session_id

    def end_session(self, session_id: str) -> None:
        """Mark a session as ended and generate a brief summary if needed."""
        now = time.time()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Simple summary logic: just grab the first few turns to remember the topic
            cursor.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY timestamp ASC LIMIT 4", 
                (session_id,)
            )
            rows = cursor.fetchall()
            summary = ""
            if rows:
                topics = [r[1][:50] for r in rows if r[0] == "user"]
                summary = "Discussed: " + ", ".join(topics)
            else:
                summary = "Empty session"
                
            cursor.execute(
                "UPDATE sessions SET ended_at = ?, summary = ? WHERE id = ?",
                (now, summary, session_id)
            )
            conn.commit()
        logger.info(f"Ended session: {session_id}")

    def save_turn(self, session_id: str, user_input: str, agent_response: str) -> None:
        """Save a complete conversation turn to the database."""
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                (session_id, "user", user_input, now)
            )
            # Add a slight delay to ensure correct ordering if timestamps are identical
            cursor.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                (session_id, "agent", agent_response, now + 0.001)
            )
            conn.commit()

    def get_recent_turns(self, limit: int = 10) -> list[dict[str, Any]]:
        """Get the most recent turns across ALL sessions."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT role, content, timestamp FROM messages ORDER BY timestamp DESC LIMIT ?", 
                (limit * 2,)  # *2 because a turn has 2 messages (user, agent)
            )
            rows = cursor.fetchall()
            
        rows.reverse() # Oldest first
        return [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in rows]

    def get_last_session_summary(self) -> str:
        """Get the summary of the most recently ended session."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT summary FROM sessions WHERE ended_at IS NOT NULL ORDER BY ended_at DESC LIMIT 1"
            )
            row = cursor.fetchone()
            if row and row[0] and row[0] != "Empty session":
                return row[0]
        return ""
