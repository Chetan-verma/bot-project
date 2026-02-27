"""
SQLite checkpointer for LangGraph — persists chat state to disk.

Usage:
    from database.sql_lit import get_checkpointer

    checkpointer = get_checkpointer()
    graph = graph_builder.compile(checkpointer=checkpointer)
"""

import os
import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

# Store the DB file in the project root
DEFAULT_DB_PATH = os.path.join(
    Path(__file__).resolve().parent.parent, "chat_history.db"
)


class ChatDatabase:
    """
    File-based SQLite checkpointer for LangGraph.

    Persists conversation state per thread_id (session_id)
    so chats survive application restarts.
    """

    def __init__(self, db_path: str | None = None) -> None:
        self._db_path = db_path or DEFAULT_DB_PATH
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._checkpointer = SqliteSaver(self._conn)

    @property
    def checkpointer(self) -> SqliteSaver:
        return self._checkpointer

    def list_session_ids(self) -> list[str]:
        """Return all unique thread_ids (session IDs) from the checkpoints table."""
        try:
            cursor = self._conn.execute(
                "SELECT DISTINCT thread_id FROM checkpoints"
            )
            return [row[0] for row in cursor.fetchall()]
        except Exception:
            return []

    def delete_session(self, thread_id: str) -> bool:
        """Delete all data for a session from both checkpoints and writes tables."""
        try:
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


# Module-level singleton so the same connection is reused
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


def delete_session_by_id(thread_id: str, db_path: str | None = None) -> bool:
    """Delete all data for a session from the database."""
    return _get_db(db_path).delete_session(thread_id)
