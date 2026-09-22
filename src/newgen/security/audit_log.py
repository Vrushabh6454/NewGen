"""Audit log — full trace per task, stored in local SQLite (TRD §3.8).

Every task produces a complete trace: input → intent → plan → tool calls →
observations → result → cost → latency → outcome.

Audit data never leaves the machine — it is stored locally in SQLite.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from newgen.core.contracts import AuditRecord

logger = logging.getLogger(__name__)

# Default audit database path
DEFAULT_DB_PATH = Path.home() / ".newgen" / "audit.db"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    raw_input TEXT NOT NULL,
    intent_category TEXT NOT NULL,
    route_decision TEXT NOT NULL,
    plan_steps INTEGER DEFAULT 0,
    tool_calls TEXT DEFAULT '[]',
    observations_count INTEGER DEFAULT 0,
    success INTEGER NOT NULL,
    result_summary TEXT DEFAULT '',
    error TEXT DEFAULT '',
    tokens_used INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0.0,
    latency_ms REAL DEFAULT 0.0,
    timestamp TEXT NOT NULL
);
"""

CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_audit_task_id ON audit_log(task_id);
CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_audit_success ON audit_log(success);
"""


class AuditLog:
    """SQLite-backed audit log for NewGen.

    Usage:
        audit = AuditLog()
        audit.initialize()
        audit.record(audit_record)
        recent = audit.get_recent(limit=10)
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self._db_path = db_path or DEFAULT_DB_PATH
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None

    def initialize(self) -> None:
        """Create the database and tables if they don't exist."""
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(CREATE_TABLE_SQL)
        self._conn.executescript(CREATE_INDEX_SQL)
        self._conn.commit()
        logger.info("Audit log initialized at %s", self._db_path)

    def record(self, audit: AuditRecord) -> None:
        """Write an audit record to the database.

        Args:
            audit: The complete audit record for a task.
        """
        if self._conn is None:
            self.initialize()

        assert self._conn is not None

        self._conn.execute(
            """
            INSERT INTO audit_log (
                task_id, raw_input, intent_category, route_decision,
                plan_steps, tool_calls, observations_count,
                success, result_summary, error,
                tokens_used, cost_usd, latency_ms, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                audit.task_id,
                audit.raw_input,
                audit.intent_category.value,
                audit.route_decision.value,
                audit.plan_steps,
                json.dumps(audit.tool_calls),
                audit.observations_count,
                int(audit.success),
                audit.result_summary,
                audit.error,
                audit.tokens_used,
                audit.cost_usd,
                audit.latency_ms,
                audit.timestamp.isoformat(),
            ),
        )
        self._conn.commit()
        logger.debug("Recorded audit for task %s (success=%s)", audit.task_id, audit.success)

    def get_recent(self, limit: int = 50) -> list[AuditRecord]:
        """Retrieve the most recent audit records.

        Args:
            limit: Maximum number of records to return.

        Returns:
            List of AuditRecord instances, most recent first.
        """
        if self._conn is None:
            self.initialize()

        assert self._conn is not None

        cursor = self._conn.execute(
            "SELECT * FROM audit_log ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        )
        rows = cursor.fetchall()

        records = []
        for row in rows:
            records.append(
                AuditRecord(
                    task_id=row["task_id"],
                    raw_input=row["raw_input"],
                    intent_category=row["intent_category"],
                    route_decision=row["route_decision"],
                    plan_steps=row["plan_steps"],
                    tool_calls=json.loads(row["tool_calls"]),
                    observations_count=row["observations_count"],
                    success=bool(row["success"]),
                    result_summary=row["result_summary"],
                    error=row["error"],
                    tokens_used=row["tokens_used"],
                    cost_usd=row["cost_usd"],
                    latency_ms=row["latency_ms"],
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                )
            )
        return records

    def get_by_task_id(self, task_id: str) -> AuditRecord | None:
        """Retrieve audit record for a specific task.

        Args:
            task_id: The task UUID to look up.

        Returns:
            AuditRecord or None if not found.
        """
        if self._conn is None:
            self.initialize()

        assert self._conn is not None

        cursor = self._conn.execute(
            "SELECT * FROM audit_log WHERE task_id = ?",
            (task_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None

        return AuditRecord(
            task_id=row["task_id"],
            raw_input=row["raw_input"],
            intent_category=row["intent_category"],
            route_decision=row["route_decision"],
            plan_steps=row["plan_steps"],
            tool_calls=json.loads(row["tool_calls"]),
            observations_count=row["observations_count"],
            success=bool(row["success"]),
            result_summary=row["result_summary"],
            error=row["error"],
            tokens_used=row["tokens_used"],
            cost_usd=row["cost_usd"],
            latency_ms=row["latency_ms"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
        )

    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
