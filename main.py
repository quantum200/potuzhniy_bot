import asyncio
import logging
import sys

from aiohttp import web
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand, BotCommandScopeAllGroupChats, BotCommandScopeDefault
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application

from bot.config import Config, load_config
from bot.handlers import collector_router, commands_router
from bot.services.gemini_service import GeminiService
from bot.storage.base import MessageStore
from bot.storage.factory import create_message_store
from bot.utils.rate_limit import ChatExecutionGuard

logger = logging.getLogger(__name__)

BOT_COMMANDS = [
    BotCommand(command='menu', description='Панель керування з кнопками (можна закріпити)'),
    BotCommand(command='summary', description='Короткий підсумок чату (10/50/100/200/500)'),
    BotCommand(command='fact', description='Перевірка фактів у суперечці через інтернет'),
    BotCommand(command='ask', description='Відповісти на виділене повідомлення (Reply) або питання'),
    BotCommand(command='style', description='Переглянути або доповнити інструкції стилю чату'),
    BotCommand(command='style_undo', description='Відкотити останню правку стилю'),
    BotCommand(command='style_reset', description='Скинути стиль до базового (лише адміни)'),
    BotCommand(command='import', description='Імпорт старих повідомлень із result.json'),
    BotCommand(command='status', description='Скільки повідомлень у буфері чату'),
    BotCommand(command='clear', description='Очистити буфер повідомлень чату'),
    BotCommand(command='help', description='Інструкція з команд'),
]


def build_dispatcher(
    config: Config,
    store: MessageStore,
    gemini: GeminiService,
    guard: ChatExecutionGuard,
) -> Dispatcher:
    dp = Dispatcher()
    dp['config'] = config
    dp['store'] = store
    dp['gemini'] = gemini
    dp['guard'] = guard
    dp.include_router(commands_router)
    dp.include_router(collector_router)

    background_tasks: set[asyncio.Task[None]] = set()

    async def _sync_telegram_setup(bot: Bot) -> None:
        try:
            await bot.set_my_commands(BOT_COMMANDS, scope=BotCommandScopeDefault())
            await bot.set_my_commands(BOT_COMMANDS, scope=BotCommandScopeAllGroupChats())
        except Exception:
            logger.exception('Failed to register bot command menu')

        if config.use_webhook and config.webhook_url:
            try:
                info = await bot.get_webhook_info()
                if info.url != config.webhook_url or info.pending_update_count > 0:
                    await bot.set_webhook(
                        url=config.webhook_url,
                        secret_token=config.webhook_secret,
                        allowed_updates=['message', 'edited_message', 'callback_query'],
                    )
                    logger.info('Webhook configured at %s', config.webhook_url)
                else:
                    logger.info('Webhook already active at %s', config.webhook_url)
            except Exception:
                logger.exception('Failed to synchronize Telegram webhook')

    async def on_startup(bot: Bot) -> None:
        await store.init()
        if config.use_webhook and config.webhook_url:
            task = asyncio.create_task(_sync_telegram_setup(bot))
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)
        else:
            await _sync_telegram_setup(bot)
            await bot.delete_webhook(drop_pending_updates=False)
            logger.info('Running in long polling mode')

    async def on_shutdown(bot: Bot) -> None:
        for task in list(background_tasks):
            task.cancel()
        await gemini.close()
        await store.close()
        logger.info('Resources closed cleanly')

    dp.startup.register(on_startup)
    dp.shutdown.register(on_shutdown)
    return dp


async def _health_handler(request: web.Request) -> web.Response:
    return web.json_response({'status': 'ok', 'mode': 'webhook'})


def run_webhook(bot: Bot, dp: Dispatcher, config: Config) -> None:
    app = web.Application()
    app.router.add_get('/', _health_handler)
    app.router.add_get('/health', _health_handler)

    webhook_handler = SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
        secret_token=config.webhook_secret,
    )
    webhook_handler.register(app, path=config.webhook_path)
    setup_application(app, dp, bot=bot)

    logger.info('Starting aiohttp server on %s:%s', config.host, config.port)
    web.run_app(app, host=config.host, port=config.port)


async def run_polling(bot: Bot, dp: Dispatcher) -> None:
    await dp.start_polling(
        bot,
        allowed_updates=['message', 'edited_message', 'callback_query'],
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        stream=sys.stdout,
    )
    config = load_config()
    store = create_message_store(config)
    gemini = GeminiService(api_key=config.gemini_api_key, model=config.gemini_model)
    guard = ChatExecutionGuard(cooldown_seconds=config.cooldown_seconds)

    bot = Bot(
        token=config.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = build_dispatcher(config=config, store=store, gemini=gemini, guard=guard)

    if config.use_webhook:
        run_webhook(bot=bot, dp=dp, config=config)
    elif sys.platform == 'win32' and config.database_url:
        asyncio.run(run_polling(bot=bot, dp=dp), loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(run_polling(bot=bot, dp=dp))


if __name__ == '__main__':
    main()
