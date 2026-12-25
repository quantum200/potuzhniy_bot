from datetime import datetime, timedelta, timezone

import pytest

from bot.storage.models import ChatMessage
from bot.storage.sqlite_store import SQLiteMessageStore


def _make_message(
    message_id: int,
    text: str,
    *,
    chat_id: int = -100100,
    thread_id: int = 0,
    author: str = 'Іван',
    offset_minutes: int = 0,
) -> ChatMessage:
    return ChatMessage(
        chat_id=chat_id,
        thread_id=thread_id,
        message_id=message_id,
        user_id=101,
        author_name=author,
        text=text,
        reply_to_author=None,
        reply_to_message_id=None,
        created_at=datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc) + timedelta(minutes=offset_minutes),
    )


@pytest.mark.asyncio
async def test_ring_buffer_prunes_oldest_messages() -> None:
    store = SQLiteMessageStore(':memory:', max_buffer_per_chat=5)
    await store.init()
    try:
        for idx in range(1, 9):
            await store.save_message(_make_message(idx, f'Повідомлення {idx}', offset_minutes=idx))

        total = await store.count_messages(-100100)
        recent = await store.get_recent_messages(-100100, limit=10)

        assert total == 5
        assert [m.message_id for m in recent] == [4, 5, 6, 7, 8]
        assert recent[0].text == 'Повідомлення 4'
        assert recent[-1].text == 'Повідомлення 8'
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_thread_isolation_and_update_and_clear() -> None:
    store = SQLiteMessageStore(':memory:', max_buffer_per_chat=50)
    await store.init()
    try:
        await store.save_message(_make_message(10, 'Допис каналу', thread_id=10))
        await store.save_message(_make_message(11, 'Коментар до допису 10', thread_id=10))
        await store.save_message(_make_message(20, 'Допис каналу 2', thread_id=20))
        await store.save_message(_make_message(21, 'Коментар до допису 20', thread_id=20))

        await store.update_message_text(-100100, 11, 'Виправлений коментар до допису 10')

        thread_10 = await store.get_recent_messages(-100100, limit=10, thread_id=10)
        assert [m.message_id for m in thread_10] == [10, 11]
        assert thread_10[1].text == 'Виправлений коментар до допису 10'

        all_messages = await store.get_recent_messages(-100100, limit=10)
        assert len(all_messages) == 4

        deleted = await store.clear_chat(-100100, thread_id=10)
        assert deleted == 2
        assert await store.count_messages(-100100, thread_id=10) == 0
        assert await store.count_messages(-100100, thread_id=20) == 2
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_save_messages_batch_inserts_and_prunes_to_buffer_limit() -> None:
    store = SQLiteMessageStore(':memory:', max_buffer_per_chat=4)
    await store.init()
    try:
        batch = [_make_message(idx, f'Історія {idx}', offset_minutes=idx) for idx in range(1, 7)]
        saved = await store.save_messages_batch(batch)

        assert saved == 6
        assert await store.count_messages(-100100) == 4
        recent = await store.get_recent_messages(-100100, limit=10)
        assert [m.message_id for m in recent] == [3, 4, 5, 6]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_chat_style_save_undo_and_reset() -> None:
    store = SQLiteMessageStore(':memory:', max_buffer_per_chat=50)
    await store.init()
    try:
        assert await store.get_chat_style(-100100) is None
        assert await store.undo_chat_style(-100100) is None

        v1 = await store.save_chat_style(-100100, '- Правило 1', updated_by='Коля')
        assert v1.instructions == '- Правило 1'
        assert v1.previous_instructions == ''

        v2 = await store.save_chat_style(-100100, '- Правило 1\n- Правило 2', updated_by='Саша')
        assert v2.previous_instructions == '- Правило 1'

        reverted = await store.undo_chat_style(-100100, updated_by='Олег')
        assert reverted is not None
        assert reverted.instructions == '- Правило 1'
        assert reverted.previous_instructions is None

        assert await store.undo_chat_style(-100100) is None
        assert await store.reset_chat_style(-100100) is True
        assert await store.get_chat_style(-100100) is None
        assert await store.reset_chat_style(-100100) is False
    finally:
        await store.close()
