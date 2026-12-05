import sqlite3
import logging
import os
import time
from typing import Optional

logger = logging.getLogger(__name__)

class FactMemory:
    """Long-term fact memory using SQLite."""
    
    def __init__(self, db_path: str | None = None) -> None:
        if db_path is None:
            # Default to .newgen directory in user home
            home = os.path.expanduser("~")
            os.makedirs(os.path.join(home, ".newgen"), exist_ok=True)
            db_path = os.path.join(home, ".newgen", "facts.db")
            
        self.db_path = db_path
        self._init_db()
        
    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT UNIQUE NOT NULL,
                    value TEXT NOT NULL,
                    confidence REAL DEFAULT 1.0,
                    updated_at REAL NOT NULL
                )
            """)
            conn.commit()
            
    def set_fact(self, topic: str, value: str, confidence: float = 1.0) -> None:
        """Set or update a user fact."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            now = time.time()
            
            # Upsert
            cursor.execute("""
                INSERT INTO facts (topic, value, confidence, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(topic) DO UPDATE SET
                    value = excluded.value,
                    confidence = excluded.confidence,
                    updated_at = excluded.updated_at
            """, (topic.lower(), value, confidence, now))
            conn.commit()
            logger.info(f"Fact updated: {topic} = {value}")
            
    def get_fact(self, topic: str) -> Optional[str]:
        """Get a fact value by topic."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM facts WHERE topic = ?", (topic.lower(),))
            row = cursor.fetchone()
            if row:
                return row[0]
        return None
        
    def get_all_facts(self) -> dict[str, str]:
        """Get all facts above a certain confidence threshold."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Only return confident facts to avoid polluting context
            cursor.execute("SELECT topic, value FROM facts WHERE confidence >= 0.5")
            return {row[0]: row[1] for row in cursor.fetchall()}

    def clear_all(self) -> None:
        """Clear all facts."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM facts")
            conn.commit()
        logger.info("FactMemory cleared.")
