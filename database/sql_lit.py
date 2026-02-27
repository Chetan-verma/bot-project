"""
SQLite database layer.

Manages LangGraph's checkpointer tables plus our own `sessions`
metadata table for tracking titles, timestamps, message counts.
"""

import os
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

log = logging.getLogger(__name__)

DB_PATH = os.path.join(Path(__file__).resolve().parent.parent, "chat_history.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id    TEXT PRIMARY KEY,
    title         TEXT DEFAULT 'New Chat',
    created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    message_count INTEGER DEFAULT 0,
    summary       TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions (updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_created ON sessions (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_checkpoints_thread ON checkpoints (thread_id);
CREATE INDEX IF NOT EXISTS idx_writes_thread ON writes (thread_id);
"""


def _now():
    return datetime.now(timezone.utc).isoformat()


class ChatDatabase:
    """Wraps SQLite for both LangGraph checkpointing and session metadata."""

    def __init__(self, db_path=None):
        self._db_path = db_path or DB_PATH
        try:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._checkpointer = SqliteSaver(self._conn)
            self._init_schema()
            log.info("DB ready: %s", self._db_path)
        except Exception as e:
            log.error("DB init failed: %s", e)
            raise

    def _init_schema(self):
        try:
            self._conn.executescript(SCHEMA)
        except Exception:
            pass  # indexes on checkpoint/writes tables might not exist yet, that's fine

    @property
    def checkpointer(self):
        return self._checkpointer

    # --- create ---

    def create_session(self, session_id, title="New Chat"):
        try:
            self._conn.execute(
                "INSERT OR IGNORE INTO sessions "
                "(session_id, title, created_at, updated_at, message_count, summary) "
                "VALUES (?, ?, ?, ?, 0, '')",
                (session_id, title, _now(), _now()),
            )
            self._conn.commit()
            return self.get_session(session_id) or {}
        except Exception as e:
            log.error("create_session failed for '%s': %s", session_id, e)
            return {}

    # --- read ---

    def get_session(self, session_id):
        try:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row else None
        except Exception as e:
            log.error("get_session failed: %s", e)
            return None

    def list_sessions(self):
        """All sessions, newest first."""
        try:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            log.error("list_sessions failed: %s", e)
            return []

    def list_session_ids(self):
        """Get all session IDs. Falls back to checkpoints table for old DBs."""
        try:
            rows = self._conn.execute(
                "SELECT session_id FROM sessions ORDER BY updated_at DESC"
            ).fetchall()
            if rows:
                return [r[0] for r in rows]

            # backward compat: migrate from checkpoints
            cursor = self._conn.execute("SELECT DISTINCT thread_id FROM checkpoints")
            ids = [r[0] for r in cursor.fetchall()]
            for tid in ids:
                self.create_session(tid, title="Imported Chat")
            return ids
        except Exception as e:
            log.error("list_session_ids failed: %s", e)
            return []

    # --- update ---

    def update_session(self, session_id, title=None, message_count=None, summary=None):
        sets, params = [], []
        if title is not None:
            sets.append("title = ?"); params.append(title)
        if message_count is not None:
            sets.append("message_count = ?"); params.append(message_count)
        if summary is not None:
            sets.append("summary = ?"); params.append(summary)
        if not sets:
            return

        sets.append("updated_at = ?")
        params.append(_now())
        params.append(session_id)

        try:
            self._conn.execute(
                f"UPDATE sessions SET {', '.join(sets)} WHERE session_id = ?", params
            )
            self._conn.commit()
        except Exception as e:
            log.error("update_session failed for '%s': %s", session_id, e)

    # --- delete ---

    def delete_session(self, thread_id):
        try:
            self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (thread_id,))
            self._conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
            self._conn.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
            self._conn.commit()
            return True
        except Exception as e:
            log.error("delete_session failed for '%s': %s", thread_id, e)
            return False


# -- module singleton --

_instance = None


def _get_db(db_path=None):
    global _instance
    if _instance is None:
        _instance = ChatDatabase(db_path)
    return _instance


def get_checkpointer(db_path=None):
    return _get_db(db_path).checkpointer


def get_all_session_ids(db_path=None):
    return _get_db(db_path).list_session_ids()


def get_db_instance(db_path=None):
    return _get_db(db_path)


def delete_session_by_id(thread_id, db_path=None):
    return _get_db(db_path).delete_session(thread_id)
