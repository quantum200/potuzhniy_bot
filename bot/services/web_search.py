import asyncio
from dataclasses import dataclass
import logging

from ddgs import DDGS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WebSearchHit:
    title: str
    uri: str
    snippet: str


def _search_sync(
    queries: list[str],
    max_results_per_query: int,
    max_total: int,
) -> list[WebSearchHit]:
    seen_uris: set[str] = set()
    hits: list[WebSearchHit] = []

    with DDGS() as ddgs:
        for query in queries:
            cleaned_query = query.strip()
            if not cleaned_query:
                continue
            try:
                raw_results = ddgs.text(cleaned_query, max_results=max_results_per_query) or []
            except Exception:
                logger.warning('Web search query failed: %s', cleaned_query)
                continue

            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                uri = str(item.get('href') or item.get('url') or '').strip()
                title = str(item.get('title') or '').strip()
                snippet = str(item.get('body') or item.get('snippet') or '').strip()
                if not (uri.startswith('https://') or uri.startswith('http://')):
                    continue
                if uri in seen_uris:
                    continue
                seen_uris.add(uri)
                hits.append(WebSearchHit(title=title or uri, uri=uri, snippet=snippet))
                if len(hits) >= max_total:
                    return hits

    return hits


async def search_web(
    queries: list[str],
    max_results_per_query: int = 4,
    max_total: int = 8,
) -> list[WebSearchHit]:
    if not queries:
        return []
    return await asyncio.to_thread(
        _search_sync,
        queries,
        max_results_per_query,
        max_total,
    )
