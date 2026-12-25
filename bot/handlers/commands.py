import html
import io
import logging

from aiogram import Bot, F, Router
from aiogram.enums import ChatAction, ChatMemberStatus, ChatType, ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import CallbackQuery, Document, LinkPreviewOptions, Message

from bot.config import Config
from bot.handlers.collector import build_chat_message, extract_author_name
from bot.keyboards import (
    FACTCHECK_PRESETS,
    SUMMARY_PRESETS,
    build_count_keyboard,
    build_menu_keyboard,
)
from bot.services.gemini_service import AnalysisResult, GeminiService, GeminiServiceError
from bot.storage.base import MessageStore
from bot.storage.models import ChatMessage, ChatStyle
from bot.utils.export_parser import ExportParseError, parse_telegram_export_json
from bot.utils.formatting import (
    format_sources_html,
    markdown_to_telegram_html,
    split_html_message,
)
from bot.utils.rate_limit import ChatBusyError, ChatCooldownError, ChatExecutionGuard

logger = logging.getLogger(__name__)
router = Router(name='commands')

NO_LINK_PREVIEW = LinkPreviewOptions(is_disabled=True)
MAX_IMPORT_FILE_BYTES = 20 * 1024 * 1024


def _is_chat_allowed(chat_id: int, config: Config) -> bool:
    return not config.allowed_chat_ids or chat_id in config.allowed_chat_ids


def _resolve_query_thread_id(message: Message) -> int | None:
    if message.is_topic_message and message.message_thread_id:
        return message.message_thread_id
    return None


def _parse_count_and_note(
    raw_args: str | None,
    max_count: int,
) -> tuple[int | None, str | None, str | None]:
    if not raw_args or not raw_args.strip():
        return None, None, None

    parts = raw_args.strip().split(maxsplit=1)
    first_token = parts[0]
    remainder = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None

    try:
        parsed_count = int(first_token)
    except ValueError:
        return None, raw_args.strip(), None

    if parsed_count < 1:
        return None, None, 'Вкажіть додатне число повідомлень (наприклад: /summary 50 або /fact 15).'

    clamped = min(parsed_count, max_count)
    return clamped, remainder, None


def _empty_buffer_hint(chat_type: str) -> str:
    if chat_type in (ChatType.GROUP, ChatType.SUPERGROUP):
        return (
            'У буфері поки немає збережених повідомлень.\n\n'
            'Бот бачить лише повідомлення після його додавання в чат. '
            'Щоб завантажити попередні 500 повідомлень, експортуйте історію в Telegram Desktop '
            'у форматі JSON (<code>result.json</code>) та надішліть файл із підписом <code>/import</code>.'
        )
    return 'У буфері поки немає збережених повідомлень. Напишіть кілька повідомлень і викличте команду знову.'


def _help_text(config: Config) -> str:
    return (
        '<b>Бот для короткого підсумку чату та перевірки фактів</b>\n\n'
        'Я мовчу в чаті й не відповідаю сам по собі — працюю виключно за командою.\n\n'
        '<b>Основні команди:</b>\n'
        '• <code>/menu</code> — панель керування з кнопками (можна <b>закріпити</b> в чаті, щоб завжди була на виду)\n'
        '• <code>/summary</code> — обрати кнопками (10 / 50 / 100 / 200 / 500) та отримати короткий підсумок\n'
        '• <code>/summary 50</code> — одразу підсумок за останні 50 повідомлень\n'
        '• <code>/summary 100 про поїздку</code> — підсумок із фокусом на конкретну тему\n'
        '• <code>/fact</code> — обрати кнопками кількість повідомлень для розбору суперечки через інтернет\n'
        '• <code>/fact 15</code> — перевірити факти та статистику за останніми 15 повідомленнями\n'
        '• Відповідайте реплаєм на конкретне повідомлення й напишіть <code>/ask</code> (або <code>/ask питання</code>) — відповім саме на це повідомлення\n'
        '• <code>/ask ваше питання</code> — пряме запитання до бота\n'
        '• Відповідайте реплаєм на суперечливе повідомлення й напишіть <code>/fact</code> — перевірю саме це твердження\n'
        '• <code>/style</code> — переглянути поточні додаткові інструкції стилю чату\n'
        '• <code>/style правка</code> — оновити стиль, меми чи локальні жарти (ШІ сам структурує правила)\n'
        '• <code>/style_undo</code> — відкотити останню правку стилю\n'
        '• <code>/style_reset</code> — скинути додатковий стиль до базового (лише адміни)\n'
        '• <code>/import</code> — завантажити старі повідомлення з експорту Telegram Desktop (<code>result.json</code>)\n'
        '• <code>/status</code> — скільки повідомлень зараз у буфері\n'
        '• <code>/clear</code> — очистити буфер повідомлень (у групі — лише адміністратори)\n\n'
        f'Максимум за один запит: <b>{config.max_messages_per_request}</b> повід.'
    )


def _format_style_card(style: ChatStyle | None) -> str:
    if style is None or not style.instructions.strip():
        return (
            '<b>Додаткові інструкції стилю чату</b>\n\n'
            'Поки порожньо — діє лише базовий мемний стиль.\n\n'
            '<b>Як додати або змінити правила прямо тут:</b>\n'
            '• <code>/style додай мем: коли згадують Колю, жартуй про його сервер</code>\n'
            '• <code>/style відповідай коротше і частіше кажи "потужно"</code>\n'
            '• <code>/style прибери звернення "шановні українці"</code>\n'
            '• <code>/style_undo</code> — відкотити останню правку\n'
            '• <code>/style_reset</code> — скинути до базового (лише адміни)'
        )

    body_html = markdown_to_telegram_html(style.instructions)
    footer_parts: list[str] = []
    if style.updated_by:
        footer_parts.append(f'Оновив: {html.escape(style.updated_by, quote=False)}')
    footer_parts.append('Правка: <code>/style текст</code> · Відкат: <code>/style_undo</code>')
    footer = '\n'.join(footer_parts)
    return f'<b>Додаткові інструкції стилю чату</b>\n\n{body_html}\n\n<i>{footer}</i>'


async def _load_custom_style(store: MessageStore, chat_id: int) -> str | None:
    style = await store.get_chat_style(chat_id)
    if style is None or not style.instructions.strip():
        return None
    return style.instructions


def _format_final_html(
    mode: str,
    analyzed_count: int,
    result: AnalysisResult,
    focus_note: str | None = None,
) -> str:
    if mode == 'fact':
        header = f'<b>Розбір фактів (останні {analyzed_count} повід.)</b>'
    else:
        header = f'<b>Короткий підсумок чату (останні {analyzed_count} повід.)</b>'

    if focus_note:
        header = f'{header}\n<i>Фокус: {html.escape(focus_note, quote=False)}</i>'

    body_html = markdown_to_telegram_html(result.text)
    sources_html = format_sources_html(result.sources) if mode == 'fact' else ''
    return f'{header}\n\n{body_html}{sources_html}'.strip()


async def _is_group_admin(message: Message, bot: Bot) -> bool:
    if message.chat.type not in (ChatType.GROUP, ChatType.SUPERGROUP):
        return True
    if message.from_user is None:
        return True
    member = await bot.get_chat_member(message.chat.id, message.from_user.id)
    return member.status in (ChatMemberStatus.ADMINISTRATOR, ChatMemberStatus.CREATOR)


async def _deliver_html_response(
    status_message: Message,
    html_text: str,
    plain_fallback: str,
) -> None:
    chunks = split_html_message(html_text)
    try:
        await status_message.edit_text(
            chunks[0],
            parse_mode=ParseMode.HTML,
            link_preview_options=NO_LINK_PREVIEW,
        )
        for chunk in chunks[1:]:
            await status_message.answer(
                chunk,
                parse_mode=ParseMode.HTML,
                link_preview_options=NO_LINK_PREVIEW,
            )
    except TelegramBadRequest:
        logger.warning('Telegram rejected HTML formatting, falling back to plain text')
        fallback_chunks = split_html_message(plain_fallback, max_length=3900)
        await status_message.edit_text(
            fallback_chunks[0],
            parse_mode=None,
            link_preview_options=NO_LINK_PREVIEW,
        )
        for chunk in fallback_chunks[1:]:
            await status_message.answer(
                chunk,
                parse_mode=None,
                link_preview_options=NO_LINK_PREVIEW,
            )


async def _execute_analysis(
    *,
    bot: Bot,
    status_message: Message,
    chat_id: int,
    chat_type: str,
    thread_id: int | None,
    mode: str,
    requested_count: int,
    store: MessageStore,
    gemini: GeminiService,
    guard: ChatExecutionGuard,
    focus_message: ChatMessage | None = None,
    focus_note: str | None = None,
) -> None:
    try:
        async with guard.acquire(chat_id):
            messages = await store.get_recent_messages(
                chat_id=chat_id,
                limit=requested_count,
                thread_id=thread_id,
            )

            if not messages and focus_message is None:
                await status_message.edit_text(
                    _empty_buffer_hint(chat_type),
                    parse_mode=ParseMode.HTML,
                )
                return

            if not messages and focus_message is not None:
                messages = [focus_message]

            actual_count = len(messages)
            loading_text = (
                f'Шукаю факти в інтернеті за останніми {actual_count} повідомленнями...'
                if mode == 'fact'
                else f'Готую короткий підсумок за останніми {actual_count} повідомленнями...'
            )
            await status_message.edit_text(loading_text, parse_mode=None)

            try:
                await bot.send_chat_action(
                    chat_id=chat_id,
                    action=ChatAction.TYPING,
                    message_thread_id=thread_id,
                )
            except Exception:
                pass

            custom_style = await _load_custom_style(store, chat_id)
            if mode == 'fact':
                result = await gemini.factcheck(
                    messages=messages,
                    focus_message=focus_message,
                    custom_question=focus_note,
                    custom_style=custom_style,
                )
            else:
                result = await gemini.summarize(
                    messages=messages,
                    focus_topic=focus_note,
                    custom_style=custom_style,
                )

            final_html = _format_final_html(
                mode=mode,
                analyzed_count=actual_count,
                result=result,
                focus_note=focus_note,
            )
            await _deliver_html_response(
                status_message=status_message,
                html_text=final_html,
                plain_fallback=result.text,
            )
    except ChatBusyError:
        await status_message.edit_text(
            'У цьому чаті вже виконується аналіз. Дочекайтеся завершення поточного запиту.',
            parse_mode=None,
        )
    except ChatCooldownError as exc:
        await status_message.edit_text(
            f'Занадто часто. Повторіть через {exc.remaining_seconds} сек.',
            parse_mode=None,
        )
    except GeminiServiceError as exc:
        await status_message.edit_text(exc.user_message, parse_mode=None)
    except Exception:
        logger.exception('Unexpected error while executing %s in chat %s', mode, chat_id)
        await status_message.edit_text(
            'Сталася внутрішня помилка під час аналізу повідомлень. Спробуйте пізніше.',
            parse_mode=None,
        )


@router.message(CommandStart())
@router.message(Command('help'))
async def handle_help(message: Message, config: Config) -> None:
    if not _is_chat_allowed(message.chat.id, config):
        return
    await message.reply(_help_text(config), parse_mode=ParseMode.HTML)


@router.message(Command('menu'))
async def handle_menu(message: Message, config: Config) -> None:
    if not _is_chat_allowed(message.chat.id, config):
        return

    text = (
        '<b>Панель керування ботом</b>\n\n'
        'Натисніть кнопку нижче — відповідь прийде окремим повідомленням, а це меню залишиться на місці '
        '(можна <b>закріпити</b> його в шапці чату).\n\n'
        '• <b>Підсумок</b> — коротко, про що спілкувалися і хто якої думки\n'
        '• <b>Фактчек</b> — розбір суперечки з пошуком фактів та цифр в інтернеті\n'
        '• Своя кількість: <code>/summary 35</code> або <code>/fact 20</code>\n'
        '• Відповісти на конкретне повідомлення: зробіть reply і напишіть <code>/ask</code>\n'
        '• Перевірити конкретне повідомлення: зробіть reply і напишіть <code>/fact</code>\n'
        '• Навчити новим мемам/правилам: <code>/style ваша правка</code>'
    )
    await message.answer(
        text,
        reply_markup=build_menu_keyboard(config.max_messages_per_request),
        parse_mode=ParseMode.HTML,
    )


@router.message(Command('status'))
async def handle_status(
    message: Message,
    store: MessageStore,
    gemini: GeminiService,
    config: Config,
) -> None:
    if not _is_chat_allowed(message.chat.id, config):
        return

    thread_id = _resolve_query_thread_id(message)
    buffered = await store.count_messages(message.chat.id, thread_id=thread_id)
    storage_label = 'PostgreSQL' if config.database_url else 'SQLite'
    scope_label = f'гілка #{thread_id}' if thread_id else 'увесь чат'

    lines = [
        '<b>Статус буфера</b>',
        f'• Область: {scope_label}',
        f'• Повідомлень у буфері: <b>{buffered}</b> / {config.max_buffer_per_chat}',
        f'• Сховище: {storage_label}',
        f'• Модель: <code>{html.escape(gemini.model_name, quote=False)}</code>',
        f'• Chat ID: <code>{message.chat.id}</code>',
    ]
    if buffered == 0 and message.chat.type in (ChatType.GROUP, ChatType.SUPERGROUP):
        lines.append('')
        lines.append(
            'Якщо в чаті вже переписувалися, переконайтеся, що в @BotFather вимкнено Group Privacy '
            '(<code>/setprivacy</code> -> <b>Disable</b>), або завантажте історію через <code>/import</code>.'
        )

    await message.reply('\n'.join(lines), parse_mode=ParseMode.HTML)


@router.message(Command('clear'))
async def handle_clear(message: Message, bot: Bot, store: MessageStore, config: Config) -> None:
    if not _is_chat_allowed(message.chat.id, config):
        return

    try:
        is_admin = await _is_group_admin(message, bot)
    except Exception:
        await message.reply('Не вдалося перевірити права адміністратора.')
        return
    if not is_admin:
        await message.reply('Очищати буфер історії в групі можуть лише адміністратори.')
        return

    thread_id = _resolve_query_thread_id(message)
    deleted = await store.clear_chat(message.chat.id, thread_id=thread_id)
    await message.reply(f'Буфер очищено. Видалено повідомлень: {deleted}.')


def _extract_import_document(message: Message) -> Document | None:
    if message.document is not None:
        return message.document
    if message.reply_to_message is not None and message.reply_to_message.document is not None:
        return message.reply_to_message.document
    return None


@router.message(Command('import'))
async def handle_import(
    message: Message,
    bot: Bot,
    store: MessageStore,
    config: Config,
) -> None:
    if not _is_chat_allowed(message.chat.id, config):
        return

    try:
        is_admin = await _is_group_admin(message, bot)
    except Exception:
        await message.reply('Не вдалося перевірити права адміністратора.')
        return
    if not is_admin:
        await message.reply('Імпортувати історію чату в групі можуть лише адміністратори.')
        return

    document = _extract_import_document(message)
    if document is None:
        guide = (
            '<b>Як завантажити попередні 500 повідомлень у памʼять бота:</b>\n\n'
            '1. У <b>Telegram Desktop</b> відкрийте цей чат -> три крапки справа зверху -> '
            '<b>Export chat history</b> (Експорт історії чату).\n'
            '2. Зніміть усі галочки з фото/відео/файлів (залиште лише текст), оберіть формат '
            '<b>Machine-readable JSON</b> та за потреби звузьте дати (наприклад, останні 14–30 днів).\n'
            '3. Надішліть отриманий файл <code>result.json</code> у цей чат із підписом <code>/import</code> '
            '(або відповідайте реплаєм <code>/import</code> на вже надісланий файл).'
        )
        await message.reply(guide, parse_mode=ParseMode.HTML)
        return

    if document.file_size is not None and document.file_size > MAX_IMPORT_FILE_BYTES:
        await message.reply(
            'Файл перевищує ліміт 20 МБ. Під час експорту в Telegram Desktop зніміть галочки з медіа '
            'та оберіть коротший діапазон дат (наприклад, останні 14–30 днів).'
        )
        return

    status_message = await message.reply('Завантажую та обробляю історію з файлу...')
    try:
        buffer = io.BytesIO()
        await bot.download(document, destination=buffer)
        thread_id = _resolve_query_thread_id(message) or 0
        records = parse_telegram_export_json(
            buffer.getvalue(),
            chat_id=message.chat.id,
            thread_id=thread_id,
            limit=config.max_buffer_per_chat,
        )
    except ExportParseError as exc:
        await status_message.edit_text(str(exc), parse_mode=None)
        return
    except Exception:
        logger.exception('Failed to download or parse history export in chat %s', message.chat.id)
        await status_message.edit_text(
            'Не вдалося завантажити файл експорту. Перевірте, що це коректний result.json до 20 МБ.',
            parse_mode=None,
        )
        return

    if not records:
        await status_message.edit_text(
            'У файлі не знайдено текстових повідомлень для імпорту.',
            parse_mode=None,
        )
        return

    imported_count = await store.save_messages_batch(records)
    total_buffered = await store.count_messages(message.chat.id, thread_id=_resolve_query_thread_id(message))
    keyboard = build_count_keyboard('summary', SUMMARY_PRESETS, config.max_messages_per_request)
    await status_message.edit_text(
        f'Імпортовано <b>{imported_count}</b> повідомлень.\n'
        f'У буфері зараз <b>{total_buffered}</b> / {config.max_buffer_per_chat} повід.\n\n'
        'Одразу зробити підсумок? Оберіть кількість:',
        reply_markup=keyboard,
        parse_mode=ParseMode.HTML,
    )


@router.message(Command('summary', 'tldr', 'recap'))
async def handle_summary(
    message: Message,
    command: CommandObject,
    bot: Bot,
    store: MessageStore,
    gemini: GeminiService,
    guard: ChatExecutionGuard,
    config: Config,
) -> None:
    if not _is_chat_allowed(message.chat.id, config):
        return

    count, focus_note, error_msg = _parse_count_and_note(
        command.args,
        config.max_messages_per_request,
    )
    if error_msg:
        await message.reply(error_msg)
        return

    thread_id = _resolve_query_thread_id(message)

    if count is None and focus_note is None:
        buffered = await store.count_messages(message.chat.id, thread_id=thread_id)
        if buffered == 0:
            await message.reply(_empty_buffer_hint(message.chat.type), parse_mode=ParseMode.HTML)
            return
        keyboard = build_count_keyboard('summary', SUMMARY_PRESETS, config.max_messages_per_request)
        await message.reply(
            f'У буфері зараз <b>{buffered}</b> повід.\nСкільки останніх повідомлень зібрати в підсумок?',
            reply_markup=keyboard,
            parse_mode=ParseMode.HTML,
        )
        return

    effective_count = count if count is not None else min(50, config.max_messages_per_request)
    status_message = await message.reply('Готую короткий підсумок...')
    await _execute_analysis(
        bot=bot,
        status_message=status_message,
        chat_id=message.chat.id,
        chat_type=message.chat.type,
        thread_id=thread_id,
        mode='summary',
        requested_count=effective_count,
        store=store,
        gemini=gemini,
        guard=guard,
        focus_note=focus_note,
    )


async def _reply_safely(primary_target: Message, fallback_target: Message, text: str) -> Message:
    try:
        return await primary_target.reply(text)
    except Exception:
        return await fallback_target.reply(text)


@router.message(Command('ask', 'say', 'reply'))
async def handle_ask(
    message: Message,
    command: CommandObject,
    bot: Bot,
    store: MessageStore,
    gemini: GeminiService,
    guard: ChatExecutionGuard,
    config: Config,
) -> None:
    if not _is_chat_allowed(message.chat.id, config):
        return

    question = (command.args or '').strip() or None
    reply_target: Message | None = None
    target_record: ChatMessage | None = None

    if message.reply_to_message is not None and message.reply_to_message.forum_topic_created is None:
        reply_target = message.reply_to_message
        target_record = build_chat_message(reply_target)
        if target_record is None:
            target_record = await store.get_message_by_id(
                message.chat.id,
                reply_target.message_id,
            )

    if target_record is None and question is None:
        await message.reply(
            'Зробіть <b>Відповідь (Reply)</b> на конкретне повідомлення й напишіть <code>/ask</code> '
            '(або <code>/ask ваше уточнення</code>) — відповім прямо на нього.\n'
            'Або запитайте напряму: <code>/ask Ти справжній Зеленський?</code>',
            parse_mode=ParseMode.HTML,
        )
        return

    anchor_message = reply_target if reply_target is not None else message
    status_message = await _reply_safely(anchor_message, message, 'Думаю над відповіддю...')
    thread_id = _resolve_query_thread_id(message)
    requester_name = extract_author_name(message)

    try:
        async with guard.acquire(message.chat.id):
            try:
                await bot.send_chat_action(
                    chat_id=message.chat.id,
                    action=ChatAction.TYPING,
                    message_thread_id=thread_id,
                )
            except Exception:
                pass

            custom_style = await _load_custom_style(store, message.chat.id)
            result = await gemini.reply_to_message(
                target_message=target_record,
                question=question,
                requester_name=requester_name,
                custom_style=custom_style,
            )
            html_body = markdown_to_telegram_html(result.text)
            await _deliver_html_response(
                status_message=status_message,
                html_text=html_body,
                plain_fallback=result.text,
            )
    except ChatBusyError:
        await status_message.edit_text(
            'У цьому чаті вже виконується запит. Дочекайтеся завершення.',
            parse_mode=None,
        )
    except ChatCooldownError as exc:
        await status_message.edit_text(
            f'Занадто часто. Повторіть через {exc.remaining_seconds} сек.',
            parse_mode=None,
        )
    except GeminiServiceError as exc:
        await status_message.edit_text(exc.user_message, parse_mode=None)
    except Exception:
        logger.exception('Unexpected error while executing /ask in chat %s', message.chat.id)
        await status_message.edit_text(
            'Сталася внутрішня помилка під час відповіді. Спробуйте пізніше.',
            parse_mode=None,
        )


@router.message(Command('style', 'rules', 'prompt'))
async def handle_style(
    message: Message,
    command: CommandObject,
    bot: Bot,
    store: MessageStore,
    gemini: GeminiService,
    guard: ChatExecutionGuard,
    config: Config,
) -> None:
    if not _is_chat_allowed(message.chat.id, config):
        return

    edit_request = (command.args or '').strip()
    if (
        not edit_request
        and message.reply_to_message is not None
        and message.reply_to_message.forum_topic_created is None
    ):
        replied = build_chat_message(message.reply_to_message)
        if replied is not None:
            edit_request = replied.text

    current_style = await store.get_chat_style(message.chat.id)
    if not edit_request:
        await message.reply(_format_style_card(current_style), parse_mode=ParseMode.HTML)
        return

    status_message = await message.reply('Структурую й оновлюю інструкції стилю...')
    thread_id = _resolve_query_thread_id(message)
    author_name = extract_author_name(message)

    try:
        async with guard.acquire(message.chat.id):
            try:
                await bot.send_chat_action(
                    chat_id=message.chat.id,
                    action=ChatAction.TYPING,
                    message_thread_id=thread_id,
                )
            except Exception:
                pass

            updated_text = await gemini.update_style_instructions(
                current_instructions=current_style.instructions if current_style is not None else '',
                edit_request=edit_request,
                author_name=author_name,
            )
            saved_style = await store.save_chat_style(
                chat_id=message.chat.id,
                instructions=updated_text,
                updated_by=author_name,
            )
            card_html = _format_style_card(saved_style)
            await _deliver_html_response(
                status_message=status_message,
                html_text=f'<b>Стиль оновлено.</b>\n\n{card_html}',
                plain_fallback=saved_style.instructions or 'Додаткові інструкції очищено.',
            )
    except ChatBusyError:
        await status_message.edit_text(
            'У цьому чаті вже виконується запит. Дочекайтеся завершення.',
            parse_mode=None,
        )
    except ChatCooldownError as exc:
        await status_message.edit_text(
            f'Занадто часто. Повторіть через {exc.remaining_seconds} сек.',
            parse_mode=None,
        )
    except GeminiServiceError as exc:
        await status_message.edit_text(exc.user_message, parse_mode=None)
    except Exception:
        logger.exception('Unexpected error while updating chat style in chat %s', message.chat.id)
        await status_message.edit_text(
            'Не вдалося оновити інструкції стилю. Спробуйте пізніше.',
            parse_mode=None,
        )


@router.message(Command('style_undo'))
async def handle_style_undo(
    message: Message,
    store: MessageStore,
    config: Config,
) -> None:
    if not _is_chat_allowed(message.chat.id, config):
        return

    restored = await store.undo_chat_style(
        chat_id=message.chat.id,
        updated_by=extract_author_name(message),
    )
    if restored is None:
        await message.reply('Немає попередньої версії стилю для відкату.')
        return
    if not restored.instructions.strip():
        await message.reply('Останню правку скасовано. Додаткові інструкції тепер порожні (діє базовий стиль).')
        return
    await message.reply(
        f'<b>Повернуто попередню версію стилю.</b>\n\n{_format_style_card(restored)}',
        parse_mode=ParseMode.HTML,
    )


@router.message(Command('style_reset'))
async def handle_style_reset(
    message: Message,
    bot: Bot,
    store: MessageStore,
    config: Config,
) -> None:
    if not _is_chat_allowed(message.chat.id, config):
        return

    try:
        is_admin = await _is_group_admin(message, bot)
    except Exception:
        await message.reply('Не вдалося перевірити права адміністратора.')
        return
    if not is_admin:
        await message.reply('Скидати додаткові інструкції стилю в групі можуть лише адміністратори.')
        return

    deleted = await store.reset_chat_style(message.chat.id)
    if deleted:
        await message.reply('Додаткові інструкції стилю скинуто. Тепер діє базовий стиль.')
    else:
        await message.reply('Додаткових інструкцій і так не було — діє базовий стиль.')


@router.message(Command('fact', 'check', 'debate'))
async def handle_factcheck(
    message: Message,
    command: CommandObject,
    bot: Bot,
    store: MessageStore,
    gemini: GeminiService,
    guard: ChatExecutionGuard,
    config: Config,
) -> None:
    if not _is_chat_allowed(message.chat.id, config):
        return

    count, custom_question, error_msg = _parse_count_and_note(
        command.args,
        config.max_messages_per_request,
    )
    if error_msg:
        await message.reply(error_msg)
        return

    thread_id = _resolve_query_thread_id(message)
    focus_message: ChatMessage | None = None
    if message.reply_to_message is not None and message.reply_to_message.forum_topic_created is None:
        focus_message = build_chat_message(message.reply_to_message)
        if focus_message is None:
            focus_message = await store.get_message_by_id(
                message.chat.id,
                message.reply_to_message.message_id,
            )

    if count is None and custom_question is None and focus_message is None:
        buffered = await store.count_messages(message.chat.id, thread_id=thread_id)
        if buffered == 0:
            await message.reply(_empty_buffer_hint(message.chat.type), parse_mode=ParseMode.HTML)
            return
        keyboard = build_count_keyboard('fact', FACTCHECK_PRESETS, config.max_messages_per_request)
        await message.reply(
            f'У буфері зараз <b>{buffered}</b> повід.\nСкільки останніх повідомлень розібрати та перевірити в інтернеті?',
            reply_markup=keyboard,
            parse_mode=ParseMode.HTML,
        )
        return

    effective_count = (
        count if count is not None else min(config.default_factcheck_count, config.max_messages_per_request)
    )
    anchor_message = (
        message.reply_to_message
        if focus_message is not None and message.reply_to_message is not None
        else message
    )
    status_message = await _reply_safely(anchor_message, message, 'Готую перевірку фактів...')
    await _execute_analysis(
        bot=bot,
        status_message=status_message,
        chat_id=message.chat.id,
        chat_type=message.chat.type,
        thread_id=thread_id,
        mode='fact',
        requested_count=effective_count,
        store=store,
        gemini=gemini,
        guard=guard,
        focus_message=focus_message,
        focus_note=custom_question,
    )


@router.callback_query(F.data == 'digest:cancel')
async def handle_cancel_callback(callback: CallbackQuery) -> None:
    await callback.answer('Скасовано')
    if callback.message is not None and isinstance(callback.message, Message):
        try:
            await callback.message.delete()
        except Exception:
            await callback.message.edit_text('Скасовано.')


@router.callback_query(F.data.startswith('digest:'))
async def handle_preset_callback(
    callback: CallbackQuery,
    bot: Bot,
    store: MessageStore,
    gemini: GeminiService,
    guard: ChatExecutionGuard,
    config: Config,
) -> None:
    if callback.data is None or callback.message is None or not isinstance(callback.message, Message):
        await callback.answer()
        return

    if not _is_chat_allowed(callback.message.chat.id, config):
        await callback.answer('Чат не дозволено.', show_alert=True)
        return

    parts = callback.data.split(':')
    if len(parts) != 3 or parts[1] not in ('summary', 'fact'):
        await callback.answer('Некоректна кнопка.')
        return

    mode = parts[1]
    try:
        requested_count = min(max(1, int(parts[2])), config.max_messages_per_request)
    except ValueError:
        await callback.answer('Некоректне число.')
        return

    await callback.answer('Запускаю аналіз...')
    await _execute_analysis(
        bot=bot,
        status_message=callback.message,
        chat_id=callback.message.chat.id,
        chat_type=callback.message.chat.type,
        thread_id=_resolve_query_thread_id(callback.message),
        mode=mode,
        requested_count=requested_count,
        store=store,
        gemini=gemini,
        guard=guard,
    )


@router.callback_query(F.data == 'menu:status')
async def handle_menu_status_callback(
    callback: CallbackQuery,
    store: MessageStore,
    gemini: GeminiService,
    config: Config,
) -> None:
    if callback.message is None or not isinstance(callback.message, Message):
        await callback.answer()
        return
    if not _is_chat_allowed(callback.message.chat.id, config):
        await callback.answer('Чат не дозволено.', show_alert=True)
        return

    thread_id = _resolve_query_thread_id(callback.message)
    buffered = await store.count_messages(callback.message.chat.id, thread_id=thread_id)
    storage_label = 'PostgreSQL' if config.database_url else 'SQLite'
    alert_text = (
        f'Повідомлень у буфері: {buffered} / {config.max_buffer_per_chat}\n'
        f'Сховище: {storage_label}\n'
        f'Модель: {gemini.model_name}\n'
        f'Chat ID: {callback.message.chat.id}'
    )
    await callback.answer(alert_text, show_alert=True)


@router.callback_query(F.data == 'menu:style')
async def handle_menu_style_callback(
    callback: CallbackQuery,
    store: MessageStore,
    config: Config,
) -> None:
    if callback.message is None or not isinstance(callback.message, Message):
        await callback.answer()
        return
    if not _is_chat_allowed(callback.message.chat.id, config):
        await callback.answer('Чат не дозволено.', show_alert=True)
        return

    await callback.answer()
    current_style = await store.get_chat_style(callback.message.chat.id)
    await callback.message.answer(_format_style_card(current_style), parse_mode=ParseMode.HTML)


@router.callback_query(F.data == 'menu:help')
async def handle_menu_help_callback(callback: CallbackQuery, config: Config) -> None:
    if callback.message is None or not isinstance(callback.message, Message):
        await callback.answer()
        return
    if not _is_chat_allowed(callback.message.chat.id, config):
        await callback.answer('Чат не дозволено.', show_alert=True)
        return

    await callback.answer()
    await callback.message.answer(_help_text(config), parse_mode=ParseMode.HTML)


@router.callback_query(F.data.startswith('menu:'))
async def handle_menu_action_callback(
    callback: CallbackQuery,
    bot: Bot,
    store: MessageStore,
    gemini: GeminiService,
    guard: ChatExecutionGuard,
    config: Config,
) -> None:
    if callback.data is None or callback.message is None or not isinstance(callback.message, Message):
        await callback.answer()
        return

    if not _is_chat_allowed(callback.message.chat.id, config):
        await callback.answer('Чат не дозволено.', show_alert=True)
        return

    parts = callback.data.split(':')
    if len(parts) != 3 or parts[1] not in ('summary', 'fact'):
        await callback.answer('Некоректна кнопка.')
        return

    mode = parts[1]
    try:
        requested_count = min(max(1, int(parts[2])), config.max_messages_per_request)
    except ValueError:
        await callback.answer('Некоректне число.')
        return

    await callback.answer('Запускаю аналіз...')
    placeholder = 'Готую перевірку фактів...' if mode == 'fact' else 'Готую короткий підсумок...'
    status_message = await callback.message.answer(placeholder)
    await _execute_analysis(
        bot=bot,
        status_message=status_message,
        chat_id=callback.message.chat.id,
        chat_type=callback.message.chat.type,
        thread_id=_resolve_query_thread_id(callback.message),
        mode=mode,
        requested_count=requested_count,
        store=store,
        gemini=gemini,
        guard=guard,
    )
