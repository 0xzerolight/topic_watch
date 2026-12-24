"""News search provider definitions.

Each provider knows how to build a feed URL for a topic. The
``NewsProvider`` Protocol defines the interface; concrete classes
implement it for specific news sources.
"""

from typing import Protocol
from urllib.parse import quote_plus

from app.models import Topic
from app.scraping.source import SourceIdentity


def _build_search_query(topic: Topic) -> str:
    """The topic's own search query, or one built from its name and description.

    Shared by all providers that use keyword-based search URLs.
    The built query includes the topic name plus the first 6 words of the
    description (if any) for additional context.
    """
    if topic.search_query:
        return topic.search_query
    query_parts = [topic.name]
    if topic.description:
        desc_words = topic.description.split()[:6]
        if desc_words:
            query_parts.append(" ".join(desc_words))
    return " ".join(query_parts)


class NewsProvider(Protocol):
    """Interface for news search providers."""

    name: str
    requires_api_key: bool

    def build_feed_url(self, topic: Topic) -> str: ...

    def needs_url_resolution(self) -> bool: ...


def provider_identity(provider: NewsProvider) -> SourceIdentity:
    """The identity and capabilities a provider's responses are stamped with.

    Providers are URL builders; the pipeline only ever learns which one answered
    from the response, because AUTO mode can cascade to a second provider
    mid-fetch. This is the one place that conversion happens.
    """
    return SourceIdentity(name=provider.name, needs_url_resolution=provider.needs_url_resolution())


class BingNewsProvider:
    """Bing News RSS provider.

    Bing <link>s are ``apiclick.aspx`` redirects wrapping the real publisher URL
    in their ``url`` query param. That is unwrapped synchronously at parse time
    (``rss._resolve_bing_news_url``, zero-network), so no *async* HTTP resolution
    is needed — hence ``needs_url_resolution()`` returns False (it gates only the
    async resolver path, which Bing, unlike Google News, does not require).
    """

    name = "bing_news"
    requires_api_key = False

    def build_feed_url(self, topic: Topic) -> str:
        query = _build_search_query(topic)
        return f"https://www.bing.com/news/search?q={quote_plus(query)}&format=rss"

    def needs_url_resolution(self) -> bool:
        return False


class GoogleNewsProvider:
    """Google News RSS provider. Requires async URL resolution."""

    name = "google_news"
    requires_api_key = False

    _TEMPLATE = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"

    def build_feed_url(self, topic: Topic) -> str:
        query = _build_search_query(topic)
        return self._TEMPLATE.format(query=quote_plus(query))

    def needs_url_resolution(self) -> bool:
        return True
