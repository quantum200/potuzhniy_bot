from bot.services.web_search import (
    WebSearchHit,
    _merge_hits,
    _parse_google_news_rss,
    _parse_wikipedia_json,
)


def test_parse_google_news_rss_extracts_valid_items() -> None:
    xml_payload = '''<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Статистика НАБУ за 2026 рік</title>
        <link>https://news.google.com/rss/articles/abc</link>
        <pubDate>Mon, 10 Aug 2026 07:00:00 GMT</pubDate>
        <source url="https://nabu.gov.ua">НАБУ</source>
      </item>
      <item>
        <title>Невалідне посилання</title>
        <link>/relative/path</link>
      </item>
    </channel></rss>'''

    hits = _parse_google_news_rss(xml_payload, limit=4)

    assert len(hits) == 1
    assert hits[0].title == 'Статистика НАБУ за 2026 рік'
    assert hits[0].uri == 'https://news.google.com/rss/articles/abc'
    assert 'НАБУ' in hits[0].snippet


def test_parse_wikipedia_json_unescapes_and_strips_tags() -> None:
    payload = {
        'query': {
            'search': [
                {
                    'title': 'Конституція України',
                    'pageid': 12345,
                    'snippet': 'Стаття <span class="searchmatch">108</span> &amp; повноваження',
                }
            ]
        }
    }

    hits = _parse_wikipedia_json(payload, lang='uk', limit=3)

    assert len(hits) == 1
    assert hits[0].title == 'Конституція України — Вікіпедія'
    assert hits[0].uri == 'https://uk.wikipedia.org/?curid=12345'
    assert hits[0].snippet == 'Стаття 108 & повноваження'


def test_merge_hits_interleaves_and_deduplicates() -> None:
    g1 = [WebSearchHit('A', 'https://a.test', 's1'), WebSearchHit('B', 'https://b.test', 's2')]
    g2 = [WebSearchHit('A dup', 'https://a.test', 's1'), WebSearchHit('C', 'https://c.test', 's3')]

    merged = _merge_hits([g1, g2], max_total=3)

    assert [h.uri for h in merged] == ['https://a.test', 'https://b.test', 'https://c.test']
