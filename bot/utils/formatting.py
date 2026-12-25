from dataclasses import dataclass
import html
import re

from bot.storage.models import ChatMessage


@dataclass(frozen=True)
class SourceLink:
    title: str
    uri: str


_FENCED_CODE_RE = re.compile(r'```(?:[a-zA-Z0-9_+-]+)?\n?(.*?)```', re.DOTALL)
_INLINE_CODE_RE = re.compile(r'`([^`\n]+)`')
_HEADING_RE = re.compile(r'^#{1,6}\s+(.+)$', re.MULTILINE)
_BOLD_DOUBLE_ASTERISK_RE = re.compile(r'\*\*(.+?)\*\*', re.DOTALL)
_BOLD_DOUBLE_UNDERSCORE_RE = re.compile(r'__(.+?)__', re.DOTALL)
_ITALIC_ASTERISK_RE = re.compile(r'(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)')
_BULLET_LINE_RE = re.compile(r'^[ \t]*[-*]\s+', re.MULTILINE)
_HTML_TAG_TOKEN_RE = re.compile(r'<(/?)([a-z]+)(?:\s[^>]*)?>')


def markdown_to_telegram_html(text: str) -> str:
    escaped = html.escape(text.strip(), quote=False)
    placeholders: list[str] = []

    def store_fenced(match: re.Match[str]) -> str:
        index = len(placeholders)
        placeholders.append(f'<pre>{match.group(1).strip()}</pre>')
        return f'\x00CODEBLOCK{index}\x00'

    def store_inline(match: re.Match[str]) -> str:
        index = len(placeholders)
        placeholders.append(f'<code>{match.group(1)}</code>')
        return f'\x00CODEBLOCK{index}\x00'

    formatted = _FENCED_CODE_RE.sub(store_fenced, escaped)
    formatted = _INLINE_CODE_RE.sub(store_inline, formatted)
    formatted = _HEADING_RE.sub(r'<b>\1</b>', formatted)
    formatted = _BOLD_DOUBLE_ASTERISK_RE.sub(r'<b>\1</b>', formatted)
    formatted = _BOLD_DOUBLE_UNDERSCORE_RE.sub(r'<b>\1</b>', formatted)
    formatted = _BULLET_LINE_RE.sub('• ', formatted)
    formatted = _ITALIC_ASTERISK_RE.sub(r'<i>\1</i>', formatted)

    for index, snippet in enumerate(placeholders):
        formatted = formatted.replace(f'\x00CODEBLOCK{index}\x00', snippet)

    return formatted


def format_sources_html(sources: list[SourceLink], limit: int = 5) -> str:
    if not sources:
        return ''
    lines = ['', '<b>Джерела:</b>']
    for index, source in enumerate(sources[:limit], start=1):
        safe_title = html.escape(source.title.strip() or source.uri, quote=False)
        safe_uri = html.escape(source.uri.strip(), quote=True)
        lines.append(f'{index}. <a href="{safe_uri}">{safe_title}</a>')
    return '\n'.join(lines)


def format_transcript_for_llm(
    messages: list[ChatMessage],
    focus_message: ChatMessage | None = None,
) -> str:
    lines: list[str] = []
    if focus_message is not None:
        focus_time = focus_message.created_at.strftime('%Y-%m-%d %H:%M')
        lines.append('=== ЦІЛЬОВЕ ПОВІДОМЛЕННЯ ДЛЯ ПЕРЕВІРКИ ===')
        lines.append(f'[{focus_time}] {focus_message.author_name}: {focus_message.text}')
        lines.append('')
        lines.append('=== КОНТЕКСТ ЛИСТУВАННЯ ===')

    for msg in messages:
        timestamp = msg.created_at.strftime('%H:%M')
        reply_hint = f' (у відповідь {msg.reply_to_author})' if msg.reply_to_author else ''
        lines.append(f'[{timestamp}] {msg.author_name}{reply_hint}: {msg.text}')

    return '\n'.join(lines)


def _find_unclosed_tags(chunk: str) -> list[str]:
    stack: list[str] = []
    for match in _HTML_TAG_TOKEN_RE.finditer(chunk):
        is_closing = bool(match.group(1))
        tag_name = match.group(2)
        if not is_closing:
            stack.append(tag_name)
        elif stack and stack[-1] == tag_name:
            stack.pop()
    return stack


def split_html_message(text: str, max_length: int = 3900) -> list[str]:
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    remaining = text

    while len(remaining) > max_length:
        split_at = remaining.rfind('\n\n', 0, max_length)
        if split_at < max_length // 3:
            split_at = remaining.rfind('\n', 0, max_length)
        if split_at < max_length // 3:
            split_at = remaining.rfind(' ', 0, max_length)
        if split_at <= 0:
            split_at = max_length

        last_open_bracket = remaining.rfind('<', 0, split_at)
        last_close_bracket = remaining.rfind('>', 0, split_at)
        if last_open_bracket > last_close_bracket:
            split_at = last_open_bracket

        last_open_anchor = remaining.rfind('<a ', 0, split_at)
        last_close_anchor = remaining.rfind('</a>', 0, split_at)
        if last_open_anchor > last_close_anchor and last_open_anchor > 0:
            split_at = last_open_anchor

        if split_at <= 0:
            split_at = max_length

        piece = remaining[:split_at].rstrip()
        unclosed = _find_unclosed_tags(piece)
        if unclosed:
            closing_suffix = ''.join(f'</{tag}>' for tag in reversed(unclosed))
            reopening_prefix = ''.join(f'<{tag}>' for tag in unclosed)
            piece = piece + closing_suffix
            remaining = reopening_prefix + remaining[split_at:].lstrip()
        else:
            remaining = remaining[split_at:].lstrip()

        if piece:
            chunks.append(piece)

    if remaining:
        chunks.append(remaining)

    return chunks
