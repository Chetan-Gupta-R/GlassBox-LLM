"""SQLite persistence for LocalGPT conversations and documents."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connect().close()
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def init_schema(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    system_prompt TEXT,
                    settings TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    settings TEXT,
                    sources TEXT,
                    trace TEXT,
                    FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    chat_id TEXT,
                    name TEXT NOT NULL,
                    path TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    metadata TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def upsert_chat(self, chat_id: str, title: str, system_prompt: str,
                    settings: dict[str, Any], created_at: str, updated_at: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO chats(id,title,system_prompt,settings,created_at,updated_at)
                   VALUES(?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET title=excluded.title,
                   system_prompt=excluded.system_prompt,settings=excluded.settings,
                   updated_at=excluded.updated_at""",
                (chat_id, title, system_prompt, json.dumps(settings), created_at, updated_at),
            )

    def list_chats(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM chats ORDER BY updated_at DESC").fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["settings"] = json.loads(item["settings"] or "{}")
            result.append(item)
        return result

    def get_chat(self, chat_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM chats WHERE id=?", (chat_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["settings"] = json.loads(item["settings"] or "{}")
        return item

    def delete_chat(self, chat_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM chats WHERE id=?", (chat_id,))

    def rename_chat(self, chat_id: str, title: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE chats SET title=?, updated_at=? WHERE id=?",
                (title, datetime.utcnow().isoformat(timespec="seconds") + "Z", chat_id),
            )

    def update_chat_system_prompt(self, chat_id: str, system_prompt: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE chats SET system_prompt=?, updated_at=? WHERE id=?",
                (system_prompt, datetime.utcnow().isoformat(timespec="seconds") + "Z", chat_id),
            )

    def add_message(self, chat_id: str, role: str, content: str, created_at: str,
                    settings: dict[str, Any] | None = None,
                    sources: list[dict[str, Any]] | None = None,
                    trace: dict[str, Any] | None = None) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """INSERT INTO messages(chat_id,role,content,created_at,settings,sources,trace)
                   VALUES(?,?,?,?,?,?,?)""",
                (chat_id, role, content, created_at,
                 json.dumps(settings or {}), json.dumps(sources or []),
                 json.dumps(trace or {})),
            )
            return int(cursor.lastrowid)

    def get_messages(self, chat_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM messages WHERE chat_id=? ORDER BY id", (chat_id,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["settings"] = json.loads(item["settings"] or "{}")
            item["sources"] = json.loads(item["sources"] or "[]")
            item["trace"] = json.loads(item["trace"] or "{}")
            result.append(item)
        return result

    def truncate_messages_after(self, chat_id: str, message_id: int) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM messages WHERE chat_id=? AND id>?", (chat_id, message_id)
            )

    def edit_branch(self, chat_id: str, message_id: int, content: str) -> None:
        """Update a user turn and remove that turn's reply and every later turn."""
        with self._connect() as connection:
            connection.execute(
                "UPDATE messages SET content=? WHERE id=? AND chat_id=?",
                (content, message_id, chat_id),
            )
            connection.execute(
                "DELETE FROM messages WHERE chat_id=? AND id>=?", (chat_id, message_id)
            )
            connection.execute(
                """INSERT INTO messages(chat_id,role,content,created_at,settings,sources,trace)
                   VALUES(?,?,?,?,?,?,?)""",
                (chat_id, "user", content, datetime.utcnow().isoformat(timespec="seconds") + "Z",
                 "{}", "[]", "{}"),
            )

    def update_message(self, message_id: int, content: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE messages SET content=? WHERE id=?", (content, message_id)
            )

    def update_message_full(self, message_id: int, content: str,
                            settings: dict[str, Any] | None = None,
                            sources: list[dict[str, Any]] | None = None,
                            trace: dict[str, Any] | None = None) -> None:
        with self._connect() as connection:
            connection.execute(
                """UPDATE messages SET content=?,settings=?,sources=?,trace=? WHERE id=?""",
                (content, json.dumps(settings or {}), json.dumps(sources or []),
                 json.dumps(trace or {}), message_id),
            )

    def delete_message_from(self, chat_id: str, message_id: int) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM messages WHERE chat_id=? AND id>=?", (chat_id, message_id)
            )

    def delete_message(self, message_id: int) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM messages WHERE id=?", (message_id,))

    def add_document(self, document_id: str, chat_id: str, name: str, path: str,
                     checksum: str, metadata: dict[str, Any] | None, created_at: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """INSERT OR REPLACE INTO documents(id,chat_id,name,path,checksum,metadata,created_at)
                   VALUES(?,?,?,?,?,?,?)""",
                (document_id, chat_id, name, path, checksum, json.dumps(metadata or {}), created_at),
            )

    def list_documents(self, chat_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM documents WHERE chat_id=? ORDER BY created_at", (chat_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_document(self, document_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM documents WHERE id=?", (document_id,))

    def find_document_by_checksum(self, chat_id: str, checksum: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE chat_id=? AND checksum=?",
                (chat_id, checksum),
            ).fetchone()
        return dict(row) if row else None
