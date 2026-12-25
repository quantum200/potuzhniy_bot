from bot.config import Config
from bot.storage.base import MessageStore
from bot.storage.sqlite_store import SQLiteMessageStore


def create_message_store(config: Config) -> MessageStore:
    if config.database_url:
        from bot.storage.postgres_store import PostgresMessageStore

        return PostgresMessageStore(
            dsn=config.database_url,
            max_buffer_per_chat=config.max_buffer_per_chat,
        )
    return SQLiteMessageStore(
        db_path=config.sqlite_path,
        max_buffer_per_chat=config.max_buffer_per_chat,
    )
