import asyncio
from dataclasses import dataclass
import html
import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET

import aiohttp
from ddgs import DDGS

logger = logging.getLogger(__name__)

_HTTP_HEADERS = {
    'User-Agent': 'TGChatDigestBot/1.0 (+https://github.com/quantum200/potuzhniy_bot)',
}
_HTML_TAG_RE = re.compile(r'<[^>]+>')
_CYRILLIC_RE = re.compile(r'[А-Яа-яІіЇїЄєҐґ]')


@dataclass(frozen=True)
class WebSearchHit:
    title: str
    uri: str
    snippet: str


def _is_valid_http_url(uri: str) -> bool:
    return uri.startswith('https://') or uri.startswith('http://')


def _is_cyrillic_query(query: str) -> bool:
    return bool(_CYRILLIC_RE.search(query))


def _clean_html_snippet(raw: str) -> str:
    stripped = _HTML_TAG_RE.sub('', raw)
    return html.unescape(stripped).strip()


def _parse_google_news_rss(xml_text: str, limit: int) -> list[WebSearchHit]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    hits: list[WebSearchHit] = []
    for item in root.findall('.//item'):
        title = (item.findtext('title') or '').strip()
        uri = (item.findtext('link') or '').strip()
        if not _is_valid_http_url(uri):
            continue
        source = (item.findtext('source') or '').strip()
        pub_date = (item.findtext('pubDate') or '').strip()
        description = _clean_html_snippet(item.findtext('description') or '')
        meta_parts = [part for part in (source, pub_date) if part]
        snippet = ' | '.join(meta_parts)
        if description and description != title:
            snippet = f'{snippet} — {description[:220]}' if snippet else description[:220]
        hits.append(WebSearchHit(title=title or uri, uri=uri, snippet=snippet))
        if len(hits) >= limit:
            break
    return hits


def _parse_wikipedia_json(data: object, lang: str, limit: int) -> list[WebSearchHit]:
    if not isinstance(data, dict):
        return []
    entries = data.get('query', {}).get('search', [])
    if not isinstance(entries, list):
        return []

    wiki_label = 'Вікіпедія' if lang == 'uk' else 'Wikipedia'
    hits: list[WebSearchHit] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        title = str(entry.get('title') or '').strip()
        page_id = entry.get('pageid')
        if not title or page_id is None:
            continue
        uri = f'https://{lang}.wikipedia.org/?curid={page_id}'
        snippet = _clean_html_snippet(str(entry.get('snippet') or ''))
        hits.append(WebSearchHit(title=f'{title} — {wiki_label}', uri=uri, snippet=snippet))
        if len(hits) >= limit:
            break
    return hits


def _search_ddgs_sync(queries: list[str], max_results_per_query: int) -> list[WebSearchHit]:
    hits: list[WebSearchHit] = []
    try:
        with DDGS() as ddgs:
            for query in queries:
                try:
                    raw_results = ddgs.text(query, max_results=max_results_per_query) or []
                except Exception:
                    logger.warning('DDGS query failed: %s', query)
                    continue
                for item in raw_results:
                    if not isinstance(item, dict):
                        continue
                    uri = str(item.get('href') or item.get('url') or '').strip()
                    if not _is_valid_http_url(uri):
                        continue
                    title = str(item.get('title') or '').strip()
                    snippet = str(item.get('body') or item.get('snippet') or '').strip()
                    hits.append(WebSearchHit(title=title or uri, uri=uri, snippet=snippet))
    except Exception:
        logger.warning('DDGS search backend unavailable')
    return hits


async def _search_google_news(
    session: aiohttp.ClientSession,
    queries: list[str],
    limit_per_query: int,
) -> list[WebSearchHit]:
    hits: list[WebSearchHit] = []
    timeout = aiohttp.ClientTimeout(total=8)
    for query in queries:
        encoded = urllib.parse.quote(query)
        if _is_cyrillic_query(query):
            url = f'https://news.google.com/rss/search?q={encoded}&hl=uk&gl=UA&ceid=UA:uk'
        else:
            url = f'https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en'
        try:
            async with session.get(url, headers=_HTTP_HEADERS, timeout=timeout) as resp:
                if resp.status != 200:
                    continue
                xml_text = await resp.text()
            hits.extend(_parse_google_news_rss(xml_text, limit=limit_per_query))
        except Exception:
            logger.warning('Google News RSS query failed: %s', query)
    return hits


async def _search_wikipedia(
    session: aiohttp.ClientSession,
    queries: list[str],
    limit_per_query: int,
) -> list[WebSearchHit]:
    hits: list[WebSearchHit] = []
    timeout = aiohttp.ClientTimeout(total=8)
    for query in queries:
        lang = 'uk' if _is_cyrillic_query(query) else 'en'
        params = {
            'action': 'query',
            'list': 'search',
            'srsearch': query,
            'srlimit': str(limit_per_query),
            'utf8': '1',
            'format': 'json',
        }
        url = f'https://{lang}.wikipedia.org/w/api.php'
        try:
            async with session.get(url, params=params, headers=_HTTP_HEADERS, timeout=timeout) as resp:
                if resp.status != 200:
                    continue
                data = await resp.json()
            hits.extend(_parse_wikipedia_json(data, lang=lang, limit=limit_per_query))
        except Exception:
            logger.warning('Wikipedia API query failed: %s', query)
    return hits


def _merge_hits(groups: list[list[WebSearchHit]], max_total: int) -> list[WebSearchHit]:
    seen_uris: set[str] = set()
    merged: list[WebSearchHit] = []
    max_len = max((len(group) for group in groups), default=0)
    for idx in range(max_len):
        for group in groups:
            if idx >= len(group):
                continue
            hit = group[idx]
            if hit.uri in seen_uris:
                continue
            seen_uris.add(hit.uri)
            merged.append(hit)
            if len(merged) >= max_total:
                return merged
    return merged


async def search_web(
    queries: list[str],
    max_results_per_query: int = 4,
    max_total: int = 8,
) -> list[WebSearchHit]:
    cleaned_queries = [q.strip() for q in queries if q and q.strip()]
    if not cleaned_queries:
        return []

    async with aiohttp.ClientSession() as session:
        ddgs_task = asyncio.to_thread(_search_ddgs_sync, cleaned_queries, max_results_per_query)
        news_task = _search_google_news(session, cleaned_queries, limit_per_query=max_results_per_query)
        wiki_task = _search_wikipedia(session, cleaned_queries, limit_per_query=2)
        ddgs_hits, news_hits, wiki_hits = await asyncio.gather(ddgs_task, news_task, wiki_task)

    return _merge_hits([ddgs_hits, news_hits, wiki_hits], max_total=max_total)
