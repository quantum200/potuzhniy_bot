from dataclasses import dataclass
import hashlib
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    bot_token: str
    gemini_api_key: str
    gemini_model: str
    database_url: str | None
    sqlite_path: str
    max_buffer_per_chat: int
    max_messages_per_request: int
    default_factcheck_count: int
    cooldown_seconds: int
    allowed_chat_ids: frozenset[int]
    webhook_base_url: str | None
    webhook_path: str
    webhook_secret: str
    host: str
    port: int

    @property
    def use_webhook(self) -> bool:
        return bool(self.webhook_base_url)

    @property
    def webhook_url(self) -> str | None:
        if not self.webhook_base_url:
            return None
        base = self.webhook_base_url.rstrip('/')
        path = self.webhook_path if self.webhook_path.startswith('/') else f'/{self.webhook_path}'
        return f'{base}{path}'


def _parse_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f'Environment variable {name} must be an integer, got: {raw!r}') from exc
    if value < minimum:
        raise ValueError(f'Environment variable {name} must be >= {minimum}, got: {value}')
    return value


def _parse_allowed_chat_ids(raw: str | None) -> frozenset[int]:
    if not raw or not raw.strip():
        return frozenset()
    result: set[int] = set()
    for chunk in raw.split(','):
        cleaned = chunk.strip()
        if not cleaned:
            continue
        try:
            result.add(int(cleaned))
        except ValueError as exc:
            raise ValueError(f'Invalid chat ID in ALLOWED_CHAT_IDS: {cleaned!r}') from exc
    return frozenset(result)


def _derive_webhook_secret(bot_token: str) -> str:
    return hashlib.sha256(f'tg-digest-webhook:{bot_token}'.encode('utf-8')).hexdigest()[:48]


def load_config() -> Config:
    load_dotenv()

    bot_token = os.getenv('TELEGRAM_BOT_TOKEN', '').strip()
    if not bot_token:
        raise ValueError('TELEGRAM_BOT_TOKEN is required')

    gemini_api_key = os.getenv('GEMINI_API_KEY', '').strip()
    if not gemini_api_key:
        raise ValueError('GEMINI_API_KEY is required')

    gemini_model = os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite').strip() or 'gemini-3.5-flash-lite'
    database_url = os.getenv('DATABASE_URL', '').strip() or None
    sqlite_path = os.getenv('SQLITE_PATH', 'data/messages.db').strip() or 'data/messages.db'

    webhook_base_url = (
        os.getenv('WEBHOOK_URL', '').strip()
        or os.getenv('RENDER_EXTERNAL_URL', '').strip()
        or None
    )
    webhook_path = os.getenv('WEBHOOK_PATH', '/webhook').strip() or '/webhook'
    if not webhook_path.startswith('/'):
        webhook_path = f'/{webhook_path}'

    webhook_secret = os.getenv('WEBHOOK_SECRET', '').strip() or _derive_webhook_secret(bot_token)

    return Config(
        bot_token=bot_token,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        database_url=database_url,
        sqlite_path=sqlite_path,
        max_buffer_per_chat=_parse_int('MAX_BUFFER_PER_CHAT', 500, minimum=20),
        max_messages_per_request=_parse_int('MAX_MESSAGES_PER_REQUEST', 500, minimum=5),
        default_factcheck_count=_parse_int('DEFAULT_FACTCHECK_COUNT', 15, minimum=1),
        cooldown_seconds=_parse_int('COOLDOWN_SECONDS', 10, minimum=0),
        allowed_chat_ids=_parse_allowed_chat_ids(os.getenv('ALLOWED_CHAT_IDS')),
        webhook_base_url=webhook_base_url,
        webhook_path=webhook_path,
        webhook_secret=webhook_secret,
        host=os.getenv('HOST', '0.0.0.0').strip() or '0.0.0.0',
        port=_parse_int('PORT', 8080, minimum=1),
    )
