from datetime import datetime, timezone
from pathlib import Path

import aiosqlite

from bot.storage.base import MessageStore
from bot.storage.models import ChatMessage, ChatStyle


class SQLiteMessageStore(MessageStore):
    def __init__(self, db_path: str, max_buffer_per_chat: int = 500) -> None:
        self._db_path = db_path
        self._max_buffer_per_chat = max_buffer_per_chat
        self._conn: aiosqlite.Connection | None = None

    async def init(self) -> None:
        if self._db_path != ':memory:':
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute('PRAGMA journal_mode=WAL')
        await self._conn.execute('PRAGMA synchronous=NORMAL')
        await self._conn.execute(
            '''
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                thread_id INTEGER NOT NULL DEFAULT 0,
                message_id INTEGER NOT NULL,
                user_id INTEGER,
                author_name TEXT NOT NULL,
                text TEXT NOT NULL,
                reply_to_author TEXT,
                reply_to_message_id INTEGER,
                created_at TEXT NOT NULL,
                UNIQUE(chat_id, message_id)
            )
            '''
        )
        await self._conn.execute(
            '''
            CREATE INDEX IF NOT EXISTS idx_messages_chat_thread_msgid
            ON messages (chat_id, thread_id, message_id DESC)
            '''
        )
        await self._conn.execute(
            '''
            CREATE INDEX IF NOT EXISTS idx_messages_chat_msgid
            ON messages (chat_id, message_id DESC)
            '''
        )
        await self._conn.execute(
            '''
            CREATE TABLE IF NOT EXISTS chat_styles (
                chat_id INTEGER PRIMARY KEY,
                instructions TEXT NOT NULL,
                previous_instructions TEXT,
                updated_by TEXT,
                updated_at TEXT NOT NULL
            )
            '''
        )
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _require_connection(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError('SQLiteMessageStore is not initialized')
        return self._conn

    async def save_message(self, message: ChatMessage) -> None:
        conn = self._require_connection()
        created_at_iso = message.created_at.astimezone(timezone.utc).isoformat()
        await conn.execute(
            '''
            INSERT INTO messages (
                chat_id,
                thread_id,
                message_id,
                user_id,
                author_name,
                text,
                reply_to_author,
                reply_to_message_id,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(chat_id, message_id) DO UPDATE SET
                text = excluded.text,
                author_name = excluded.author_name
            ''',
            (
                message.chat_id,
                message.thread_id,
                message.message_id,
                message.user_id,
                message.author_name,
                message.text,
                message.reply_to_author,
                message.reply_to_message_id,
                created_at_iso,
            ),
        )
        await conn.execute(
            '''
            DELETE FROM messages
            WHERE chat_id = ?
              AND id NOT IN (
                  SELECT id FROM messages
                  WHERE chat_id = ?
                  ORDER BY message_id DESC, id DESC
                  LIMIT ?
              )
            ''',
            (message.chat_id, message.chat_id, self._max_buffer_per_chat),
        )
        await conn.commit()

    async def save_messages_batch(self, messages: list[ChatMessage]) -> int:
        if not messages:
            return 0
        conn = self._require_connection()
        rows = [
            (
                msg.chat_id,
                msg.thread_id,
                msg.message_id,
                msg.user_id,
                msg.author_name,
                msg.text,
                msg.reply_to_author,
                msg.reply_to_message_id,
                msg.created_at.astimezone(timezone.utc).isoformat(),
            )
            for msg in messages
        ]
        await conn.executemany(
            '''
            INSERT INTO messages (
                chat_id,
                thread_id,
                message_id,
                user_id,
                author_name,
                text,
                reply_to_author,
                reply_to_message_id,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(chat_id, message_id) DO UPDATE SET
                text = excluded.text,
                author_name = excluded.author_name
            ''',
            rows,
        )
        chat_ids = {msg.chat_id for msg in messages}
        for chat_id in chat_ids:
            await conn.execute(
                '''
                DELETE FROM messages
                WHERE chat_id = ?
                  AND id NOT IN (
                      SELECT id FROM messages
                      WHERE chat_id = ?
                      ORDER BY message_id DESC, id DESC
                      LIMIT ?
                  )
                ''',
                (chat_id, chat_id, self._max_buffer_per_chat),
            )
        await conn.commit()
        return len(messages)

    async def update_message_text(self, chat_id: int, message_id: int, new_text: str) -> None:
        conn = self._require_connection()
        await conn.execute(
            'UPDATE messages SET text = ? WHERE chat_id = ? AND message_id = ?',
            (new_text, chat_id, message_id),
        )
        await conn.commit()

    async def get_recent_messages(
        self,
        chat_id: int,
        limit: int,
        thread_id: int | None = None,
    ) -> list[ChatMessage]:
        conn = self._require_connection()
        if thread_id is not None and thread_id > 0:
            cursor = await conn.execute(
                '''
                SELECT chat_id, thread_id, message_id, user_id, author_name,
                       text, reply_to_author, reply_to_message_id, created_at
                FROM messages
                WHERE chat_id = ? AND thread_id = ?
                ORDER BY message_id DESC, id DESC
                LIMIT ?
                ''',
                (chat_id, thread_id, limit),
            )
        else:
            cursor = await conn.execute(
                '''
                SELECT chat_id, thread_id, message_id, user_id, author_name,
                       text, reply_to_author, reply_to_message_id, created_at
                FROM messages
                WHERE chat_id = ?
                ORDER BY message_id DESC, id DESC
                LIMIT ?
                ''',
                (chat_id, limit),
            )
        rows = await cursor.fetchall()
        messages = [self._row_to_message(row) for row in rows]
        messages.reverse()
        return messages

    async def get_message_by_id(
        self,
        chat_id: int,
        message_id: int,
    ) -> ChatMessage | None:
        conn = self._require_connection()
        cursor = await conn.execute(
            '''
            SELECT chat_id, thread_id, message_id, user_id, author_name,
                   text, reply_to_author, reply_to_message_id, created_at
            FROM messages
            WHERE chat_id = ? AND message_id = ?
            LIMIT 1
            ''',
            (chat_id, message_id),
        )
        row = await cursor.fetchone()
        return self._row_to_message(row) if row is not None else None

    async def count_messages(
        self,
        chat_id: int,
        thread_id: int | None = None,
    ) -> int:
        conn = self._require_connection()
        if thread_id is not None and thread_id > 0:
            cursor = await conn.execute(
                'SELECT COUNT(*) FROM messages WHERE chat_id = ? AND thread_id = ?',
                (chat_id, thread_id),
            )
        else:
            cursor = await conn.execute(
                'SELECT COUNT(*) FROM messages WHERE chat_id = ?',
                (chat_id,),
            )
        row = await cursor.fetchone()
        return int(row[0]) if row is not None else 0

    async def clear_chat(
        self,
        chat_id: int,
        thread_id: int | None = None,
    ) -> int:
        conn = self._require_connection()
        if thread_id is not None and thread_id > 0:
            cursor = await conn.execute(
                'DELETE FROM messages WHERE chat_id = ? AND thread_id = ?',
                (chat_id, thread_id),
            )
        else:
            cursor = await conn.execute(
                'DELETE FROM messages WHERE chat_id = ?',
                (chat_id,),
            )
        await conn.commit()
        return cursor.rowcount if cursor.rowcount is not None else 0

    async def get_chat_style(self, chat_id: int) -> ChatStyle | None:
        conn = self._require_connection()
        cursor = await conn.execute(
            '''
            SELECT chat_id, instructions, previous_instructions, updated_by, updated_at
            FROM chat_styles
            WHERE chat_id = ?
            LIMIT 1
            ''',
            (chat_id,),
        )
        row = await cursor.fetchone()
        return self._row_to_style(row) if row is not None else None

    async def save_chat_style(
        self,
        chat_id: int,
        instructions: str,
        updated_by: str | None = None,
    ) -> ChatStyle:
        conn = self._require_connection()
        existing = await self.get_chat_style(chat_id)
        previous_instructions = existing.instructions if existing is not None else ''
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        await conn.execute(
            '''
            INSERT INTO chat_styles (
                chat_id,
                instructions,
                previous_instructions,
                updated_by,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(chat_id) DO UPDATE SET
                instructions = excluded.instructions,
                previous_instructions = excluded.previous_instructions,
                updated_by = excluded.updated_by,
                updated_at = excluded.updated_at
            ''',
            (chat_id, instructions, previous_instructions, updated_by, now_iso),
        )
        await conn.commit()
        return ChatStyle(
            chat_id=chat_id,
            instructions=instructions,
            previous_instructions=previous_instructions,
            updated_by=updated_by,
            updated_at=now,
        )

    async def undo_chat_style(
        self,
        chat_id: int,
        updated_by: str | None = None,
    ) -> ChatStyle | None:
        conn = self._require_connection()
        existing = await self.get_chat_style(chat_id)
        if existing is None or existing.previous_instructions is None:
            return None
        restored = existing.previous_instructions
        now = datetime.now(timezone.utc)
        await conn.execute(
            '''
            UPDATE chat_styles
            SET instructions = ?,
                previous_instructions = NULL,
                updated_by = ?,
                updated_at = ?
            WHERE chat_id = ?
            ''',
            (restored, updated_by, now.isoformat(), chat_id),
        )
        await conn.commit()
        return ChatStyle(
            chat_id=chat_id,
            instructions=restored,
            previous_instructions=None,
            updated_by=updated_by,
            updated_at=now,
        )

    async def reset_chat_style(self, chat_id: int) -> bool:
        conn = self._require_connection()
        cursor = await conn.execute(
            'DELETE FROM chat_styles WHERE chat_id = ?',
            (chat_id,),
        )
        await conn.commit()
        return bool(cursor.rowcount and cursor.rowcount > 0)

    @staticmethod
    def _row_to_style(row: aiosqlite.Row) -> ChatStyle:
        return ChatStyle(
            chat_id=int(row['chat_id']),
            instructions=str(row['instructions']),
            previous_instructions=(
                str(row['previous_instructions'])
                if row['previous_instructions'] is not None
                else None
            ),
            updated_by=str(row['updated_by']) if row['updated_by'] is not None else None,
            updated_at=datetime.fromisoformat(str(row['updated_at'])),
        )

    @staticmethod
    def _row_to_message(row: aiosqlite.Row) -> ChatMessage:
        return ChatMessage(
            chat_id=int(row['chat_id']),
            thread_id=int(row['thread_id']),
            message_id=int(row['message_id']),
            user_id=int(row['user_id']) if row['user_id'] is not None else None,
            author_name=str(row['author_name']),
            text=str(row['text']),
            reply_to_author=str(row['reply_to_author']) if row['reply_to_author'] is not None else None,
            reply_to_message_id=(
                int(row['reply_to_message_id']) if row['reply_to_message_id'] is not None else None
            ),
            created_at=datetime.fromisoformat(str(row['created_at'])),
        )
