from datetime import datetime, timezone
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from aiogram.enums import ChatMemberStatus, ChatType
from aiogram.filters import CommandObject
from aiogram.types import Message
import pytest

from bot.config import Config
from bot.handlers.collector import (
    collect_edited_message,
    collect_message,
    resolve_storage_thread_id,
)
from bot.handlers.commands import (
    _parse_count_and_note,
    _resolve_query_thread_id,
    handle_ask,
    handle_factcheck,
    handle_import,
    handle_menu,
    handle_menu_action_callback,
    handle_style,
    handle_style_reset,
    handle_style_undo,
    handle_summary,
)
from bot.keyboards import build_menu_keyboard
from bot.services.gemini_service import AnalysisResult
from bot.storage.sqlite_store import SQLiteMessageStore
from bot.utils.formatting import SourceLink
from bot.utils.rate_limit import ChatBusyError, ChatCooldownError, ChatExecutionGuard


def _test_config() -> Config:
    return Config(
        bot_token='123:test',
        gemini_api_key='key',
        gemini_model='gemini-2.5-flash',
        database_url=None,
        sqlite_path=':memory:',
        max_buffer_per_chat=500,
        max_messages_per_request=500,
        default_factcheck_count=15,
        cooldown_seconds=0,
        allowed_chat_ids=frozenset(),
        webhook_base_url=None,
        webhook_path='/webhook',
        webhook_secret='secret',
        host='0.0.0.0',
        port=8080,
    )


def _fake_tg_message(
    *,
    message_id: int,
    text: str | None = None,
    caption: str | None = None,
    chat_id: int = -100500,
    chat_type: str = ChatType.SUPERGROUP,
    user_id: int = 42,
    full_name: str = 'Іван',
    is_bot: bool = False,
    thread_id: int | None = None,
    is_topic_message: bool = False,
    reply_to_message: object | None = None,
) -> SimpleNamespace:
    status_msg = SimpleNamespace(
        edit_text=AsyncMock(),
        answer=AsyncMock(),
    )
    return SimpleNamespace(
        message_id=message_id,
        text=text,
        caption=caption,
        photo=None,
        video=None,
        document=None,
        audio=None,
        voice=None,
        chat=SimpleNamespace(id=chat_id, type=chat_type),
        from_user=SimpleNamespace(id=user_id, full_name=full_name, username=None, is_bot=is_bot),
        sender_chat=None,
        forward_origin=None,
        is_automatic_forward=False,
        is_topic_message=is_topic_message,
        message_thread_id=thread_id,
        reply_to_message=reply_to_message,
        forum_topic_created=None,
        date=datetime(2026, 5, 1, 15, 0, tzinfo=timezone.utc),
        reply=AsyncMock(return_value=status_msg),
        _status_msg=status_msg,
    )


def test_parse_count_and_note_handles_presets_topics_and_clamping() -> None:
    assert _parse_count_and_note(None, 200) == (None, None, None)
    assert _parse_count_and_note('15', 200) == (15, None, None)
    assert _parse_count_and_note('500', 200) == (200, None, None)
    assert _parse_count_and_note('50 про поїздку', 200) == (50, 'про поїздку', None)
    assert _parse_count_and_note('про поїздку', 200) == (None, 'про поїздку', None)

    count, note, err = _parse_count_and_note('0', 200)
    assert count is None
    assert note is None
    assert err is not None


@pytest.mark.asyncio
async def test_execution_guard_blocks_concurrent_and_enforces_cooldown() -> None:
    guard = ChatExecutionGuard(cooldown_seconds=5)

    async with guard.acquire(-100):
        with pytest.raises(ChatBusyError):
            async with guard.acquire(-100):
                pass

    with pytest.raises(ChatCooldownError) as exc_info:
        async with guard.acquire(-100):
            pass
    assert exc_info.value.remaining_seconds >= 1

    async with guard.acquire(-200):
        pass


@pytest.mark.asyncio
async def test_collector_saves_user_messages_and_ignores_bots_and_commands() -> None:
    config = _test_config()
    store = SQLiteMessageStore(':memory:', max_buffer_per_chat=50)
    await store.init()
    try:
        user_msg = _fake_tg_message(message_id=1, text='Усі депутати крадуть', full_name='Артем')
        cmd_msg = _fake_tg_message(message_id=2, text='/fact 15', full_name='Дмитро')
        bot_msg = _fake_tg_message(message_id=3, text='Відповідь бота', full_name='Бот', is_bot=True)

        await collect_message(user_msg, store=store, config=config)
        await collect_message(cmd_msg, store=store, config=config)
        await collect_message(bot_msg, store=store, config=config)

        edited = _fake_tg_message(message_id=1, text='Усі депутати крадуть (виправлено)', full_name='Артем')
        await collect_edited_message(edited, store=store, config=config)

        stored = await store.get_recent_messages(-100500, limit=10)
        assert len(stored) == 1
        assert stored[0].text == 'Усі депутати крадуть (виправлено)'
        assert stored[0].author_name == 'Артем'
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_summary_without_args_shows_preset_buttons_and_fact_runs_with_sources() -> None:
    config = _test_config()
    store = SQLiteMessageStore(':memory:', max_buffer_per_chat=50)
    await store.init()
    try:
        await collect_message(
            _fake_tg_message(message_id=1, text='Усі депутати крадуть', full_name='Артем'),
            store=store,
            config=config,
        )
        await collect_message(
            _fake_tg_message(message_id=2, text='Ні, статистика свідчить про інше', full_name='Олег'),
            store=store,
            config=config,
        )

        fake_bot = SimpleNamespace(send_chat_action=AsyncMock())
        fake_gemini = SimpleNamespace(
            summarize=AsyncMock(),
            factcheck=AsyncMock(
                return_value=AnalysisResult(
                    text='**Вердикт**\n- За офіційними даними, частка фігурантів справ значно нижча за 100%.',
                    sources=[SourceLink(title='Звіт 2026', uri='https://example.org/report')],
                    used_search=True,
                )
            ),
        )
        guard = ChatExecutionGuard(cooldown_seconds=0)

        summary_cmd_msg = _fake_tg_message(message_id=3, text='/summary')
        await handle_summary(
            message=summary_cmd_msg,
            command=CommandObject(prefix='/', command='summary', args=None),
            bot=fake_bot,
            store=store,
            gemini=fake_gemini,
            guard=guard,
            config=config,
        )
        fake_gemini.summarize.assert_not_awaited()
        reply_kwargs = summary_cmd_msg.reply.await_args.kwargs
        button_texts = [btn.text for btn in reply_kwargs['reply_markup'].inline_keyboard[0]]
        assert button_texts == ['10', '50', '100', '200', '500']

        fact_cmd_msg = _fake_tg_message(message_id=4, text='/fact 15')
        await handle_factcheck(
            message=fact_cmd_msg,
            command=CommandObject(prefix='/', command='fact', args='15'),
            bot=fake_bot,
            store=store,
            gemini=fake_gemini,
            guard=guard,
            config=config,
        )
        fake_gemini.factcheck.assert_awaited_once()
        final_edit_text = fact_cmd_msg._status_msg.edit_text.await_args_list[-1].args[0]
        assert '<b>Розбір фактів (останні 2 повід.)</b>' in final_edit_text
        assert '<b>Джерела:</b>' in final_edit_text
        assert 'https://example.org/report' in final_edit_text
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_menu_keyboard_includes_500_and_menu_callback_preserves_pinned_message() -> None:
    keyboard = build_menu_keyboard(500)
    all_callbacks = [btn.callback_data for row in keyboard.inline_keyboard for btn in row]
    assert 'menu:summary:500' in all_callbacks
    assert 'menu:fact:15' in all_callbacks
    assert 'menu:status' in all_callbacks

    config = _test_config()
    store = SQLiteMessageStore(':memory:', max_buffer_per_chat=500)
    await store.init()
    try:
        await collect_message(
            _fake_tg_message(message_id=1, text='Привіт усім', full_name='Коля'),
            store=store,
            config=config,
        )

        menu_cmd = _fake_tg_message(message_id=2, text='/menu')
        menu_cmd.answer = AsyncMock()
        await handle_menu(menu_cmd, config=config)
        menu_cmd.answer.assert_awaited_once()

        fresh_status = SimpleNamespace(edit_text=AsyncMock(), answer=AsyncMock())
        pinned_message = MagicMock(spec=Message)
        pinned_message.chat = SimpleNamespace(id=-100500, type=ChatType.SUPERGROUP)
        pinned_message.is_topic_message = False
        pinned_message.message_thread_id = None
        pinned_message.answer = AsyncMock(return_value=fresh_status)
        pinned_message.edit_text = AsyncMock()
        callback = SimpleNamespace(
            data='menu:summary:500',
            message=pinned_message,
            answer=AsyncMock(),
        )
        fake_bot = SimpleNamespace(send_chat_action=AsyncMock())
        fake_gemini = SimpleNamespace(
            summarize=AsyncMock(
                return_value=AnalysisResult(
                    text='**Головні теми**\n- Вітання в чаті',
                    sources=[],
                    used_search=False,
                )
            ),
        )
        guard = ChatExecutionGuard(cooldown_seconds=0)

        await handle_menu_action_callback(
            callback=callback,
            bot=fake_bot,
            store=store,
            gemini=fake_gemini,
            guard=guard,
            config=config,
        )

        pinned_message.edit_text.assert_not_awaited()
        pinned_message.answer.assert_awaited_once()
        final_text = fresh_status.edit_text.await_args_list[-1].args[0]
        assert 'Короткий підсумок чату' in final_text
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_import_command_loads_messages_from_telegram_json() -> None:
    config = _test_config()
    store = SQLiteMessageStore(':memory:', max_buffer_per_chat=500)
    await store.init()
    try:
        export_payload = json.dumps(
            {
                'name': 'Чат',
                'messages': [
                    {
                        'id': 10,
                        'type': 'message',
                        'date_unixtime': '1766660000',
                        'from': 'Коля',
                        'from_id': 'user1',
                        'text': 'Старе повідомлення 1',
                    },
                    {
                        'id': 11,
                        'type': 'message',
                        'date_unixtime': '1766660060',
                        'from': 'Олег',
                        'from_id': 'user2',
                        'text': 'Старе повідомлення 2',
                    },
                ],
            }
        ).encode('utf-8')

        async def fake_download(document, destination) -> None:
            destination.write(export_payload)

        fake_bot = SimpleNamespace(
            get_chat_member=AsyncMock(return_value=SimpleNamespace(status=ChatMemberStatus.CREATOR)),
            download=AsyncMock(side_effect=fake_download),
        )
        import_msg = _fake_tg_message(message_id=20, caption='/import')
        import_msg.document = SimpleNamespace(file_id='doc1', file_size=len(export_payload))

        await handle_import(message=import_msg, bot=fake_bot, store=store, config=config)

        assert await store.count_messages(-100500) == 2
        final_edit = import_msg._status_msg.edit_text.await_args_list[-1].args[0]
        assert 'Імпортовано <b>2</b> повідомлень.' in final_edit
    finally:
        await store.close()


def test_thread_id_ignored_for_non_forum_reply_chains() -> None:
    non_forum_reply = _fake_tg_message(
        message_id=16310,
        text='/summary',
        thread_id=16308,
        is_topic_message=False,
    )
    forum_topic_msg = _fake_tg_message(
        message_id=16311,
        text='/summary',
        thread_id=42,
        is_topic_message=True,
    )

    assert resolve_storage_thread_id(non_forum_reply) == 0
    assert _resolve_query_thread_id(non_forum_reply) is None
    assert resolve_storage_thread_id(forum_topic_msg) == 42
    assert _resolve_query_thread_id(forum_topic_msg) == 42


@pytest.mark.asyncio
async def test_ask_with_reply_answers_directly_to_highlighted_message() -> None:
    config = _test_config()
    store = SQLiteMessageStore(':memory:', max_buffer_per_chat=500)
    await store.init()
    try:
        highlighted = _fake_tg_message(
            message_id=50,
            text='Ти справжній Зеленський?',
            full_name='Саша',
        )
        ask_cmd = _fake_tg_message(
            message_id=51,
            text='/ask',
            full_name='Коля',
            reply_to_message=highlighted,
        )
        fake_bot = SimpleNamespace(send_chat_action=AsyncMock())
        fake_gemini = SimpleNamespace(
            reply_to_message=AsyncMock(
                return_value=AnalysisResult(
                    text='Сашо, ситуація контрольована — найпотужніший бот на звʼязку.',
                    sources=[],
                    used_search=False,
                )
            ),
        )
        guard = ChatExecutionGuard(cooldown_seconds=0)

        await handle_ask(
            message=ask_cmd,
            command=CommandObject(prefix='/', command='ask', args=None),
            bot=fake_bot,
            store=store,
            gemini=fake_gemini,
            guard=guard,
            config=config,
        )

        highlighted.reply.assert_awaited_once()
        ask_cmd.reply.assert_not_awaited()
        call_kwargs = fake_gemini.reply_to_message.await_args.kwargs
        assert call_kwargs['target_message'].text == 'Ти справжній Зеленський?'
        assert call_kwargs['target_message'].author_name == 'Саша'
        final_reply = highlighted._status_msg.edit_text.await_args_list[-1].args[0]
        assert 'Сашо' in final_reply
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_style_edit_undo_reset_and_injection_flow() -> None:
    config = _test_config()
    store = SQLiteMessageStore(':memory:', max_buffer_per_chat=500)
    await store.init()
    try:
        fake_bot = SimpleNamespace(
            send_chat_action=AsyncMock(),
            get_chat_member=AsyncMock(return_value=SimpleNamespace(status=ChatMemberStatus.ADMINISTRATOR)),
        )
        fake_gemini = SimpleNamespace(
            update_style_instructions=AsyncMock(return_value='- Жартуй про сервер Колі'),
            reply_to_message=AsyncMock(
                return_value=AnalysisResult(text='Сервер Колі тримається потужно!', sources=[], used_search=False)
            ),
        )
        guard = ChatExecutionGuard(cooldown_seconds=0)

        edit_msg = _fake_tg_message(message_id=60, text='/style жартуй про сервер Колі', full_name='Саша')
        await handle_style(
            message=edit_msg,
            command=CommandObject(prefix='/', command='style', args='жартуй про сервер Колі'),
            bot=fake_bot,
            store=store,
            gemini=fake_gemini,
            guard=guard,
            config=config,
        )
        saved = await store.get_chat_style(-100500)
        assert saved is not None
        assert saved.instructions == '- Жартуй про сервер Колі'

        ask_msg = _fake_tg_message(message_id=61, text='/ask як там сервер?', full_name='Коля')
        await handle_ask(
            message=ask_msg,
            command=CommandObject(prefix='/', command='ask', args='як там сервер?'),
            bot=fake_bot,
            store=store,
            gemini=fake_gemini,
            guard=guard,
            config=config,
        )
        assert fake_gemini.reply_to_message.await_args.kwargs['custom_style'] == '- Жартуй про сервер Колі'

        undo_msg = _fake_tg_message(message_id=62, text='/style_undo', full_name='Коля')
        await handle_style_undo(message=undo_msg, store=store, config=config)
        reverted = await store.get_chat_style(-100500)
        assert reverted is not None
        assert reverted.instructions == ''

        reset_msg = _fake_tg_message(message_id=63, text='/style_reset', full_name='Коля')
        await handle_style_reset(message=reset_msg, bot=fake_bot, store=store, config=config)
        assert await store.get_chat_style(-100500) is None
    finally:
        await store.close()
