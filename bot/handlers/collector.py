from datetime import datetime, timezone
import logging

from aiogram import Router
from aiogram.types import Message

from bot.config import Config
from bot.storage.base import MessageStore
from bot.storage.models import ChatMessage

logger = logging.getLogger(__name__)
router = Router(name='collector')


def extract_author_name(message: Message) -> str:
    if message.sender_chat is not None:
        return message.sender_chat.title or message.sender_chat.username or 'Канал'
    if message.from_user is not None:
        full_name = message.from_user.full_name.strip()
        if full_name:
            return full_name
        if message.from_user.username:
            return f'@{message.from_user.username}'
    return 'Учасник'


def extract_message_text(message: Message) -> str | None:
    raw_text = message.text
    prefix_parts: list[str] = []

    if raw_text is None and message.caption is not None:
        raw_text = message.caption
        if message.photo:
            prefix_parts.append('[фото]')
        elif message.video:
            prefix_parts.append('[відео]')
        elif message.document:
            prefix_parts.append('[файл]')
        elif message.audio or message.voice:
            prefix_parts.append('[аудіо]')
        else:
            prefix_parts.append('[медіа]')

    if raw_text is None:
        return None

    cleaned = raw_text.strip()
    if not cleaned:
        return None

    if message.forward_origin is not None and not message.is_automatic_forward:
        prefix_parts.append('[переслано]')

    if prefix_parts:
        return f'{" ".join(prefix_parts)} {cleaned}'
    return cleaned


def resolve_storage_thread_id(message: Message) -> int:
    if message.is_topic_message and message.message_thread_id:
        return message.message_thread_id
    return 0


def build_chat_message(message: Message) -> ChatMessage | None:
    text = extract_message_text(message)
    if text is None:
        return None

    reply_author: str | None = None
    reply_msg_id: int | None = None
    if message.reply_to_message is not None and message.reply_to_message.forum_topic_created is None:
        reply_author = extract_author_name(message.reply_to_message)
        reply_msg_id = message.reply_to_message.message_id

    created_at = message.date or datetime.now(timezone.utc)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)

    return ChatMessage(
        chat_id=message.chat.id,
        thread_id=resolve_storage_thread_id(message),
        message_id=message.message_id,
        user_id=message.from_user.id if message.from_user is not None else None,
        author_name=extract_author_name(message),
        text=text,
        reply_to_author=reply_author,
        reply_to_message_id=reply_msg_id,
        created_at=created_at,
    )


def _should_ignore_message(message: Message, config: Config) -> bool:
    if config.allowed_chat_ids and message.chat.id not in config.allowed_chat_ids:
        return True
    if message.from_user is not None and message.from_user.is_bot and not message.is_automatic_forward:
        return True
    if message.text is not None and message.text.lstrip().startswith('/'):
        return True
    if message.caption is not None and message.caption.lstrip().startswith('/'):
        return True
    return False


@router.message()
async def collect_message(message: Message, store: MessageStore, config: Config) -> None:
    if _should_ignore_message(message, config):
        return
    record = build_chat_message(message)
    if record is None:
        return
    try:
        await store.save_message(record)
    except Exception:
        logger.exception('Failed to save message %s from chat %s', message.message_id, message.chat.id)


@router.edited_message()
async def collect_edited_message(message: Message, store: MessageStore, config: Config) -> None:
    if _should_ignore_message(message, config):
        return
    new_text = extract_message_text(message)
    if new_text is None:
        return
    try:
        await store.update_message_text(message.chat.id, message.message_id, new_text)
    except Exception:
        logger.exception('Failed to update edited message %s in chat %s', message.message_id, message.chat.id)
