from datetime import datetime, timezone

from bot.storage.models import ChatMessage
from bot.utils.formatting import (
    SourceLink,
    format_sources_html,
    format_transcript_for_llm,
    markdown_to_telegram_html,
    split_html_message,
)


def test_markdown_to_telegram_html_escapes_and_formats() -> None:
    raw = (
        '### Підсумки\n'
        '**Важливо:** значення < 10% & > 5%\n'
        '- Пункт із *курсивом* та `inline <tag>`\n'
        '* Другий пункт\n'
    )
    rendered = markdown_to_telegram_html(raw)

    assert '<b>Підсумки</b>' in rendered
    assert '<b>Важливо:</b> значення &lt; 10% &amp; &gt; 5%' in rendered
    assert '• Пункт із <i>курсивом</i> та <code>inline &lt;tag&gt;</code>' in rendered
    assert '• Другий пункт' in rendered


def test_format_sources_html_escapes_attributes() -> None:
    sources = [
        SourceLink(title='Статистика <2026>', uri='https://example.com/a?x=1&y=2'),
    ]
    rendered = format_sources_html(sources)

    assert '<b>Джерела:</b>' in rendered
    assert '<a href="https://example.com/a?x=1&amp;y=2">Статистика &lt;2026&gt;</a>' in rendered


def test_split_html_message_preserves_balanced_tags_and_anchors() -> None:
    anchor = '<a href="https://example.com/report">Довга назва джерела</a>'
    body = '<b>' + ('Слово ' * 40) + '</b>\n\n' + anchor + '\n' + ('Текст ' * 40)

    chunks = split_html_message(body, max_length=120)

    assert len(chunks) > 2
    for chunk in chunks:
        assert chunk.count('<b>') == chunk.count('</b>')
        assert chunk.count('<a ') == chunk.count('</a>')
        assert len(chunk) <= 135


def test_format_transcript_includes_replies_and_focus() -> None:
    focus = ChatMessage(
        chat_id=-1,
        thread_id=0,
        message_id=1,
        user_id=10,
        author_name='Сашко',
        text='Усі депутати крадуть',
        reply_to_author=None,
        reply_to_message_id=None,
        created_at=datetime(2026, 5, 1, 14, 5, tzinfo=timezone.utc),
    )
    reply = ChatMessage(
        chat_id=-1,
        thread_id=0,
        message_id=2,
        user_id=11,
        author_name='Дмитро',
        text='Не всі, є статистика справ',
        reply_to_author='Сашко',
        reply_to_message_id=1,
        created_at=datetime(2026, 5, 1, 14, 6, tzinfo=timezone.utc),
    )
    transcript = format_transcript_for_llm([focus, reply], focus_message=focus)

    assert 'ЦІЛЬОВЕ ПОВІДОМЛЕННЯ ДЛЯ ПЕРЕВІРКИ' in transcript
    assert '[14:06] Дмитро (у відповідь Сашко): Не всі, є статистика справ' in transcript
