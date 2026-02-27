"""
SQLite checkpointer for LangGraph — persists chat state to disk.

Includes a proper `sessions` metadata table alongside LangGraph's
auto-created `checkpoints` and `writes` tables.

Usage:
    from database.sql_lit import get_checkpointer

    checkpointer = get_checkpointer()
    graph = graph_builder.compile(checkpointer=checkpointer)
"""

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

# Store the DB file in the project root
DEFAULT_DB_PATH = os.path.join(
    Path(__file__).resolve().parent.parent, "chat_history.db"
)

# ─────────────────────────────────────────────────────────
#  Schema definition
# ─────────────────────────────────────────────────────────
SCHEMA_SQL = """
-- Session metadata (our custom table)
CREATE TABLE IF NOT EXISTS sessions (
    session_id    TEXT PRIMARY KEY,
    title         TEXT DEFAULT 'New Chat',
    created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    message_count INTEGER DEFAULT 0,
    summary       TEXT DEFAULT ''
);

-- Indexes for fast lookups
CREATE INDEX IF NOT EXISTS idx_sessions_updated
    ON sessions (updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_sessions_created
    ON sessions (created_at DESC);

-- Indexes on LangGraph tables (created by SqliteSaver, we add indexes)
CREATE INDEX IF NOT EXISTS idx_checkpoints_thread
    ON checkpoints (thread_id);

CREATE INDEX IF NOT EXISTS idx_writes_thread
    ON writes (thread_id);
"""


class ChatDatabase:
    """
    File-based SQLite database for the chatbot.

    Manages two layers:
      1. LangGraph's SqliteSaver (checkpoints + writes tables)
      2. Our custom sessions metadata table

    Schema:
      sessions:     session_id, title, created_at, updated_at, message_count, summary
      checkpoints:  (managed by LangGraph SqliteSaver)
      writes:       (managed by LangGraph SqliteSaver)
    """

    def __init__(self, db_path: str | None = None) -> None:
        self._db_path = db_path or DEFAULT_DB_PATH
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row  # dict-like access
        self._conn.execute("PRAGMA journal_mode=WAL")  # better concurrency
        self._conn.execute("PRAGMA foreign_keys=ON")

        # Initialize LangGraph checkpointer (creates checkpoints + writes tables)
        self._checkpointer = SqliteSaver(self._conn)

        # Apply our schema (sessions table + indexes)
        self._apply_schema()

    def _apply_schema(self) -> None:
        """Create the sessions table and indexes if they don't exist."""
        try:
            self._conn.executescript(SCHEMA_SQL)
        except Exception:
            # Indexes on checkpoints/writes may fail if SqliteSaver
            # hasn't created them yet — that's OK, they'll be created
            # on the next restart after the first checkpoint is saved.
            pass

    @property
    def checkpointer(self) -> SqliteSaver:
        return self._checkpointer

    # ── Session CRUD ─────────────────────────────────────

    def create_session(self, session_id: str, title: str = "New Chat") -> dict:
        """Register a new session in the metadata table."""
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """INSERT OR IGNORE INTO sessions
               (session_id, title, created_at, updated_at, message_count, summary)
               VALUES (?, ?, ?, ?, 0, '')""",
            (session_id, title, now, now),
        )
        self._conn.commit()
        return self.get_session(session_id)

    def get_session(self, session_id: str) -> dict | None:
        """Get metadata for a specific session."""
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row else None

    def update_session(
        self,
        session_id: str,
        title: str | None = None,
        message_count: int | None = None,
        summary: str | None = None,
    ) -> None:
        """Update session metadata fields."""
        updates = []
        params = []
        if title is not None:
            updates.append("title = ?")
            params.append(title)
        if message_count is not None:
            updates.append("message_count = ?")
            params.append(message_count)
        if summary is not None:
            updates.append("summary = ?")
            params.append(summary)

        if not updates:
            return

        updates.append("updated_at = ?")
        params.append(datetime.now(timezone.utc).isoformat())
        params.append(session_id)

        self._conn.execute(
            f"UPDATE sessions SET {', '.join(updates)} WHERE session_id = ?",
            params,
        )
        self._conn.commit()

    def list_sessions(self) -> list[dict]:
        """Return all sessions with metadata, newest first."""
        rows = self._conn.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    def list_session_ids(self) -> list[str]:
        """Return all unique session IDs.

        Falls back to the checkpoints table if the sessions table
        has no entries (backward compatibility).
        """
        # Try sessions table first
        rows = self._conn.execute(
            "SELECT session_id FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
        if rows:
            return [row[0] for row in rows]

        # Fallback: scan checkpoints table (for databases created before
        # the sessions table was introduced)
        try:
            cursor = self._conn.execute(
                "SELECT DISTINCT thread_id FROM checkpoints"
            )
            thread_ids = [row[0] for row in cursor.fetchall()]

            # Migrate: create session records for discovered threads
            for tid in thread_ids:
                self.create_session(tid, title="Imported Chat")

            return thread_ids
        except Exception:
            return []

    def delete_session(self, thread_id: str) -> bool:
        """Delete all data for a session from all tables."""
        try:
            self._conn.execute(
                "DELETE FROM sessions WHERE session_id = ?", (thread_id,)
            )
            self._conn.execute(
                "DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,)
            )
            self._conn.execute(
                "DELETE FROM writes WHERE thread_id = ?", (thread_id,)
            )
            self._conn.commit()
            return True
        except Exception:
            return False


# ─────────────────────────────────────────────────────────
#  Module-level singleton
# ─────────────────────────────────────────────────────────
_db_instance: ChatDatabase | None = None


def _get_db(db_path: str | None = None) -> ChatDatabase:
    global _db_instance
    if _db_instance is None:
        _db_instance = ChatDatabase(db_path)
    return _db_instance


def get_checkpointer(db_path: str | None = None) -> SqliteSaver:
    """Returns a file-based SQLite checkpointer."""
    return _get_db(db_path).checkpointer


def get_all_session_ids(db_path: str | None = None) -> list[str]:
    """Returns all session IDs stored in the database."""
    return _get_db(db_path).list_session_ids()


def get_db_instance(db_path: str | None = None) -> ChatDatabase:
    """Returns the ChatDatabase singleton for direct access."""
    return _get_db(db_path)


def delete_session_by_id(thread_id: str, db_path: str | None = None) -> bool:
    """Delete all data for a session from the database."""
    return _get_db(db_path).delete_session(thread_id)
