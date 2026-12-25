from datetime import datetime, timezone

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from bot.storage.base import MessageStore
from bot.storage.models import ChatMessage, ChatStyle


def _normalize_dsn(dsn: str) -> str:
    if dsn.startswith('postgres://'):
        return 'postgresql://' + dsn[len('postgres://'):]
    return dsn


class PostgresMessageStore(MessageStore):
    def __init__(self, dsn: str, max_buffer_per_chat: int = 500) -> None:
        self._dsn = _normalize_dsn(dsn)
        self._max_buffer_per_chat = max_buffer_per_chat
        self._pool: AsyncConnectionPool | None = None

    async def init(self) -> None:
        self._pool = AsyncConnectionPool(
            conninfo=self._dsn,
            min_size=0,
            max_size=5,
            max_idle=240,
            max_lifetime=1800,
            open=False,
            kwargs={
                'row_factory': dict_row,
                'prepare_threshold': None,
                'connect_timeout': 15,
            },
            check=AsyncConnectionPool.check_connection,
        )
        await self._pool.open()
        async with self._pool.connection() as conn:
            await conn.execute(
                '''
                CREATE TABLE IF NOT EXISTS messages (
                    id BIGSERIAL PRIMARY KEY,
                    chat_id BIGINT NOT NULL,
                    thread_id BIGINT NOT NULL DEFAULT 0,
                    message_id BIGINT NOT NULL,
                    user_id BIGINT,
                    author_name TEXT NOT NULL,
                    text TEXT NOT NULL,
                    reply_to_author TEXT,
                    reply_to_message_id BIGINT,
                    created_at TIMESTAMPTZ NOT NULL,
                    UNIQUE(chat_id, message_id)
                )
                '''
            )
            await conn.execute(
                '''
                CREATE INDEX IF NOT EXISTS idx_messages_chat_thread_msgid
                ON messages (chat_id, thread_id, message_id DESC)
                '''
            )
            await conn.execute(
                '''
                CREATE INDEX IF NOT EXISTS idx_messages_chat_msgid
                ON messages (chat_id, message_id DESC)
                '''
            )
            await conn.execute(
                '''
                CREATE TABLE IF NOT EXISTS chat_styles (
                    chat_id BIGINT PRIMARY KEY,
                    instructions TEXT NOT NULL,
                    previous_instructions TEXT,
                    updated_by TEXT,
                    updated_at TIMESTAMPTZ NOT NULL
                )
                '''
            )
            await conn.commit()

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    def _require_pool(self) -> AsyncConnectionPool:
        if self._pool is None:
            raise RuntimeError('PostgresMessageStore is not initialized')
        return self._pool

    async def save_message(self, message: ChatMessage) -> None:
        pool = self._require_pool()
        created_at_utc = message.created_at.astimezone(timezone.utc)
        async with pool.connection() as conn:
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
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (chat_id, message_id) DO UPDATE SET
                    text = EXCLUDED.text,
                    author_name = EXCLUDED.author_name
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
                    created_at_utc,
                ),
            )
            await conn.execute(
                '''
                DELETE FROM messages
                WHERE chat_id = %s
                  AND id NOT IN (
                      SELECT id FROM messages
                      WHERE chat_id = %s
                      ORDER BY message_id DESC, id DESC
                      LIMIT %s
                  )
                ''',
                (message.chat_id, message.chat_id, self._max_buffer_per_chat),
            )
            await conn.commit()

    async def save_messages_batch(self, messages: list[ChatMessage]) -> int:
        if not messages:
            return 0
        pool = self._require_pool()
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
                msg.created_at.astimezone(timezone.utc),
            )
            for msg in messages
        ]
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(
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
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chat_id, message_id) DO UPDATE SET
                        text = EXCLUDED.text,
                        author_name = EXCLUDED.author_name
                    ''',
                    rows,
                )
            chat_ids = {msg.chat_id for msg in messages}
            for chat_id in chat_ids:
                await conn.execute(
                    '''
                    DELETE FROM messages
                    WHERE chat_id = %s
                      AND id NOT IN (
                          SELECT id FROM messages
                          WHERE chat_id = %s
                          ORDER BY message_id DESC, id DESC
                          LIMIT %s
                      )
                    ''',
                    (chat_id, chat_id, self._max_buffer_per_chat),
                )
            await conn.commit()
        return len(messages)

    async def update_message_text(self, chat_id: int, message_id: int, new_text: str) -> None:
        pool = self._require_pool()
        async with pool.connection() as conn:
            await conn.execute(
                'UPDATE messages SET text = %s WHERE chat_id = %s AND message_id = %s',
                (new_text, chat_id, message_id),
            )
            await conn.commit()

    async def get_recent_messages(
        self,
        chat_id: int,
        limit: int,
        thread_id: int | None = None,
    ) -> list[ChatMessage]:
        pool = self._require_pool()
        async with pool.connection() as conn:
            if thread_id is not None and thread_id > 0:
                cursor = await conn.execute(
                    '''
                    SELECT chat_id, thread_id, message_id, user_id, author_name,
                           text, reply_to_author, reply_to_message_id, created_at
                    FROM messages
                    WHERE chat_id = %s AND thread_id = %s
                    ORDER BY message_id DESC, id DESC
                    LIMIT %s
                    ''',
                    (chat_id, thread_id, limit),
                )
            else:
                cursor = await conn.execute(
                    '''
                    SELECT chat_id, thread_id, message_id, user_id, author_name,
                           text, reply_to_author, reply_to_message_id, created_at
                    FROM messages
                    WHERE chat_id = %s
                    ORDER BY message_id DESC, id DESC
                    LIMIT %s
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
        pool = self._require_pool()
        async with pool.connection() as conn:
            cursor = await conn.execute(
                '''
                SELECT chat_id, thread_id, message_id, user_id, author_name,
                       text, reply_to_author, reply_to_message_id, created_at
                FROM messages
                WHERE chat_id = %s AND message_id = %s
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
        pool = self._require_pool()
        async with pool.connection() as conn:
            if thread_id is not None and thread_id > 0:
                cursor = await conn.execute(
                    'SELECT COUNT(*) AS total FROM messages WHERE chat_id = %s AND thread_id = %s',
                    (chat_id, thread_id),
                )
            else:
                cursor = await conn.execute(
                    'SELECT COUNT(*) AS total FROM messages WHERE chat_id = %s',
                    (chat_id,),
                )
            row = await cursor.fetchone()
        return int(row['total']) if row is not None else 0

    async def clear_chat(
        self,
        chat_id: int,
        thread_id: int | None = None,
    ) -> int:
        pool = self._require_pool()
        async with pool.connection() as conn:
            if thread_id is not None and thread_id > 0:
                cursor = await conn.execute(
                    'DELETE FROM messages WHERE chat_id = %s AND thread_id = %s',
                    (chat_id, thread_id),
                )
            else:
                cursor = await conn.execute(
                    'DELETE FROM messages WHERE chat_id = %s',
                    (chat_id,),
                )
            await conn.commit()
            return cursor.rowcount if cursor.rowcount is not None else 0

    async def get_chat_style(self, chat_id: int) -> ChatStyle | None:
        pool = self._require_pool()
        async with pool.connection() as conn:
            cursor = await conn.execute(
                '''
                SELECT chat_id, instructions, previous_instructions, updated_by, updated_at
                FROM chat_styles
                WHERE chat_id = %s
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
        pool = self._require_pool()
        existing = await self.get_chat_style(chat_id)
        previous_instructions = existing.instructions if existing is not None else ''
        now = datetime.now(timezone.utc)
        async with pool.connection() as conn:
            await conn.execute(
                '''
                INSERT INTO chat_styles (
                    chat_id,
                    instructions,
                    previous_instructions,
                    updated_by,
                    updated_at
                )
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (chat_id) DO UPDATE SET
                    instructions = EXCLUDED.instructions,
                    previous_instructions = EXCLUDED.previous_instructions,
                    updated_by = EXCLUDED.updated_by,
                    updated_at = EXCLUDED.updated_at
                ''',
                (chat_id, instructions, previous_instructions, updated_by, now),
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
        pool = self._require_pool()
        existing = await self.get_chat_style(chat_id)
        if existing is None or existing.previous_instructions is None:
            return None
        restored = existing.previous_instructions
        now = datetime.now(timezone.utc)
        async with pool.connection() as conn:
            await conn.execute(
                '''
                UPDATE chat_styles
                SET instructions = %s,
                    previous_instructions = NULL,
                    updated_by = %s,
                    updated_at = %s
                WHERE chat_id = %s
                ''',
                (restored, updated_by, now, chat_id),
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
        pool = self._require_pool()
        async with pool.connection() as conn:
            cursor = await conn.execute(
                'DELETE FROM chat_styles WHERE chat_id = %s',
                (chat_id,),
            )
            await conn.commit()
            return bool(cursor.rowcount and cursor.rowcount > 0)

    @staticmethod
    def _row_to_style(row: dict) -> ChatStyle:
        updated_at = row['updated_at']
        if isinstance(updated_at, str):
            updated_at = datetime.fromisoformat(updated_at)
        return ChatStyle(
            chat_id=int(row['chat_id']),
            instructions=str(row['instructions']),
            previous_instructions=(
                str(row['previous_instructions'])
                if row['previous_instructions'] is not None
                else None
            ),
            updated_by=str(row['updated_by']) if row['updated_by'] is not None else None,
            updated_at=updated_at,
        )

    @staticmethod
    def _row_to_message(row: dict) -> ChatMessage:
        created_at = row['created_at']
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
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
            created_at=created_at,
        )
