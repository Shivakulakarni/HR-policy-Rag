"""Persistent SQLite storage for chat threads and knowledge-base document manifests."""

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from hr_assistant import config

DEFAULT_THREAD_TITLE = "New chat"
MAX_TITLE_LENGTH = 44


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _summarize_title(text: str) -> str:
    """Create a concise thread title from the first user prompt."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return DEFAULT_THREAD_TITLE
    if len(cleaned) <= MAX_TITLE_LENGTH:
        return cleaned
    return cleaned[: MAX_TITLE_LENGTH - 1].rstrip() + "…"


@contextmanager
def _connect(db_path: str | None = None):
    path = db_path or config.CHAT_DB_PATH
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        _init_schema(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS threads (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations_json TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (thread_id) REFERENCES threads(id) ON DELETE CASCADE
        )
        """
    )
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(messages)").fetchall()}
    if "citations_json" not in cols:
        conn.execute("ALTER TABLE messages ADD COLUMN citations_json TEXT")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS knowledge_docs (
            source TEXT PRIMARY KEY,
            file_name TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            chunk_count INTEGER NOT NULL,
            file_size INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


def create_thread(title: str = DEFAULT_THREAD_TITLE, db_path: str | None = None) -> str:
    """Create a new conversation thread and return its ID."""
    thread_id = str(uuid.uuid4())
    now = _utc_now()
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO threads (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (thread_id, title, now, now),
        )
    return thread_id


def list_threads(db_path: str | None = None) -> list[dict[str, str]]:
    """Return all threads ordered by most recently updated."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM threads ORDER BY updated_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def get_messages(thread_id: str, db_path: str | None = None) -> list[dict[str, Any]]:
    """Return all messages in chronological order for the given thread."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT role, content, citations_json, created_at FROM messages WHERE thread_id = ? ORDER BY id ASC",
            (thread_id,),
        ).fetchall()
    result: list[dict[str, Any]] = []
    for row in rows:
        citations: list[dict[str, Any]] = []
        if row["citations_json"]:
            try:
                citations = json.loads(row["citations_json"])
            except json.JSONDecodeError:
                citations = []
        result.append(
            {
                "role": row["role"],
                "content": row["content"],
                "citations": citations,
                "created_at": row["created_at"],
            }
        )
    return result


def append_message(
    thread_id: str,
    role: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
    db_path: str | None = None,
) -> None:
    """Persist a message in a thread and auto-title on the first user turn."""
    now = _utc_now()
    citations_json = json.dumps(citations) if citations else None
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO messages (thread_id, role, content, citations_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (thread_id, role, content, citations_json, now),
        )
        if role == "user":
            row = conn.execute("SELECT title FROM threads WHERE id = ?", (thread_id,)).fetchone()
            if row and row["title"] == DEFAULT_THREAD_TITLE:
                conn.execute(
                    "UPDATE threads SET title = ?, updated_at = ? WHERE id = ?",
                    (_summarize_title(content), now, thread_id),
                )
                return
        conn.execute("UPDATE threads SET updated_at = ? WHERE id = ?", (now, thread_id))


def delete_thread(thread_id: str, db_path: str | None = None) -> None:
    """Delete a thread and all its messages."""
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))


def list_knowledge_docs(db_path: str | None = None) -> list[dict[str, Any]]:
    """Return all indexed HR knowledge base documents sorted by source."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT source, file_name, file_hash, chunk_count, file_size, updated_at FROM knowledge_docs ORDER BY source ASC"
        ).fetchall()
    return [dict(row) for row in rows]


def get_knowledge_manifest(db_path: str | None = None) -> dict[str, dict[str, Any]]:
    """Return a dict mapping source path -> manifest record."""
    return {doc["source"]: doc for doc in list_knowledge_docs(db_path=db_path)}


def upsert_knowledge_doc(
    source: str,
    file_name: str,
    file_hash: str,
    chunk_count: int,
    file_size: int,
    db_path: str | None = None,
) -> None:
    """Insert or update a document entry in the knowledge manifest."""
    now = _utc_now()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO knowledge_docs (source, file_name, file_hash, chunk_count, file_size, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(source) DO UPDATE SET
                file_name = excluded.file_name,
                file_hash = excluded.file_hash,
                chunk_count = excluded.chunk_count,
                file_size = excluded.file_size,
                updated_at = excluded.updated_at
            """,
            (source, file_name, file_hash, chunk_count, file_size, now),
        )


def delete_knowledge_doc(source: str, db_path: str | None = None) -> None:
    """Remove a document entry from the knowledge manifest."""
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM knowledge_docs WHERE source = ?", (source,))
