import json

import pytest

from bot.utils.export_parser import ExportParseError, parse_telegram_export_json


def test_parse_telegram_export_json_handles_rich_text_replies_and_limit() -> None:
    payload = {
        'name': 'Друзі',
        'type': 'private_supergroup',
        'id': 2685564530,
        'messages': [
            {
                'id': 1,
                'type': 'service',
                'action': 'create_group',
                'text': '',
            },
            {
                'id': 2,
                'type': 'message',
                'date_unixtime': '1766660000',
                'from': 'Коля',
                'from_id': 'user100',
                'text': '/status',
            },
            {
                'id': 3,
                'type': 'message',
                'date_unixtime': '1766660060',
                'from': 'Артем',
                'from_id': 'user101',
                'text': 'Перше повідомлення',
            },
            {
                'id': 4,
                'type': 'message',
                'date_unixtime': '1766660120',
                'from': 'Олег',
                'from_id': 'user102',
                'reply_to_message_id': 3,
                'text': [
                    'Дивись ',
                    {'type': 'link', 'text': 'https://example.com'},
                    ' тут цифри',
                ],
            },
            {
                'id': 5,
                'type': 'message',
                'date': '2026-12-25T12:00:00',
                'from': 'Дмитро',
                'from_id': 'user103',
                'photo': 'photos/1.jpg',
                'text': 'Ось скрін',
            },
        ],
    }

    parsed = parse_telegram_export_json(
        json.dumps(payload).encode('utf-8'),
        chat_id=-1002685564530,
        limit=2,
    )

    assert len(parsed) == 2
    assert [m.message_id for m in parsed] == [4, 5]
    assert parsed[0].author_name == 'Олег'
    assert parsed[0].reply_to_author == 'Артем'
    assert parsed[0].text == 'Дивись https://example.com тут цифри'
    assert parsed[1].text == '[фото] Ось скрін'


def test_parse_telegram_export_json_rejects_invalid_payload() -> None:
    with pytest.raises(ExportParseError):
        parse_telegram_export_json(b'not-json', chat_id=-1)

    with pytest.raises(ExportParseError):
        parse_telegram_export_json(b'{"foo": "bar"}', chat_id=-1)
