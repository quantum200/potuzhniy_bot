from datetime import datetime, timezone
import json

from bot.storage.models import ChatMessage


class ExportParseError(Exception):
    pass


def _flatten_export_text(raw_text: object) -> str:
    if isinstance(raw_text, str):
        return raw_text.strip()
    if isinstance(raw_text, list):
        parts: list[str] = []
        for item in raw_text:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                value = item.get('text')
                if isinstance(value, str):
                    parts.append(value)
        return ''.join(parts).strip()
    return ''


def _parse_export_timestamp(item: dict) -> datetime:
    unix_raw = item.get('date_unixtime')
    if unix_raw is not None:
        try:
            return datetime.fromtimestamp(int(unix_raw), tz=timezone.utc)
        except (ValueError, TypeError, OSError):
            pass

    date_raw = item.get('date')
    if isinstance(date_raw, str) and date_raw.strip():
        try:
            parsed = datetime.fromisoformat(date_raw.strip())
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except ValueError:
            pass

    return datetime.now(timezone.utc)


def _parse_user_id(raw_from_id: object) -> int | None:
    if isinstance(raw_from_id, int):
        return raw_from_id
    if isinstance(raw_from_id, str) and raw_from_id.startswith('user'):
        suffix = raw_from_id[4:]
        if suffix.isdigit():
            return int(suffix)
    return None


def _media_prefix(item: dict) -> str:
    if item.get('photo'):
        return '[фото] '
    media_type = str(item.get('media_type') or '')
    if media_type == 'video_file':
        return '[відео] '
    if media_type in ('voice_message', 'audio_file'):
        return '[аудіо] '
    if item.get('file'):
        return '[файл] '
    return ''


def parse_telegram_export_json(
    raw_bytes: bytes,
    *,
    chat_id: int,
    thread_id: int = 0,
    limit: int = 500,
) -> list[ChatMessage]:
    try:
        payload = json.loads(raw_bytes.decode('utf-8-sig'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExportParseError(
            'Не вдалося прочитати JSON. Експортуйте історію в Telegram Desktop у форматі JSON (result.json).'
        ) from exc

    if not isinstance(payload, dict) or not isinstance(payload.get('messages'), list):
        raise ExportParseError(
            'Невідомий формат файлу. Очікується файл result.json з експорту історії Telegram Desktop.'
        )

    raw_messages = payload['messages']
    author_by_id: dict[int, str] = {}
    parsed: list[ChatMessage] = []

    for item in raw_messages:
        if not isinstance(item, dict) or item.get('type') != 'message':
            continue
        msg_id = item.get('id')
        if not isinstance(msg_id, int):
            continue

        author_raw = item.get('from') or item.get('actor') or 'Учасник'
        author_name = str(author_raw).strip() or 'Учасник'
        author_by_id[msg_id] = author_name

        text = _flatten_export_text(item.get('text'))
        if not text or text.startswith('/'):
            continue

        prefix = _media_prefix(item)
        if item.get('forwarded_from'):
            prefix = f'{prefix}[переслано] '
        final_text = f'{prefix}{text}'

        reply_to_id = item.get('reply_to_message_id')
        if not isinstance(reply_to_id, int):
            reply_to_id = None
        reply_to_author = author_by_id.get(reply_to_id) if reply_to_id is not None else None

        parsed.append(
            ChatMessage(
                chat_id=chat_id,
                thread_id=thread_id,
                message_id=msg_id,
                user_id=_parse_user_id(item.get('from_id')),
                author_name=author_name,
                text=final_text,
                reply_to_author=reply_to_author,
                reply_to_message_id=reply_to_id,
                created_at=_parse_export_timestamp(item),
            )
        )

    if len(parsed) > limit:
        return parsed[-limit:]
    return parsed
