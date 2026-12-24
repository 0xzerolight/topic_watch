"""Find the feed behind a web page: Source Recipes, then ``<link>`` autodiscovery.

Users paste the address of a site; the pipeline needs the address of its feed.
Both halves only ever *suggest* URLs, and a suggestion is returned once it has
been fetched and parsed as a feed.

Which addresses get fetched is decided by the page, so nothing here opens a
connection of its own: the page goes through ``safe_get`` and every candidate
through ``fetch_feed_outcome``, which check the first address and every redirect
hop against private networks.
"""

import asyncio
import logging
import re
from html.parser import HTMLParser
from urllib.parse import urldefrag, urljoin, urlparse

import httpx

from app.log_redaction import redact_url
from app.scraping.rss import fetch_feed_outcome, is_feed_document
from app.scraping.source import (
    USER_AGENT,
    Deadline,
    SourceDeadlineExceeded,
    bounded,
    fetch_error_label,
    host_matches,
    url_hostname,
)
from app.url_validation import is_absolute_http_url, safe_get

logger = logging.getLogger(__name__)

MAX_DISCOVERED_FEEDS = 5
"""Feed links taken from one page; each costs a request to confirm."""

_MAX_HREF_CHARS = 2048
"""Longest link or base address read from a page. A long base is repeated in every address joined to it."""

_REQUEST_TIMEOUT = 10.0
_DISCOVERY_BUDGET_SECONDS = 20.0

_FEED_TYPES = frozenset({"application/rss+xml", "application/atom+xml"})

# (site, path pattern, feed URL built from the pattern's one group)
# No Reddit entry: it shut its feeds off in November 2026, and every one answers 404.
_RECIPES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "github.com",
        re.compile(r"/([\w.-]+/[\w.-]+?)(?:\.git|/releases)?/?"),
        "https://github.com/{}/releases.atom",
    ),
    (
        "youtube.com",
        re.compile(r"/channel/([\w-]+)(?:/\w*)?"),
        "https://www.youtube.com/feeds/videos.xml?channel_id={}",
    ),
    (
        "arxiv.org",
        re.compile(r"/(?:list|archive)/([A-Za-z-]+(?:\.[A-Za-z-]+)?)(?:/\w*)?"),
        "https://rss.arxiv.org/rss/{}",
    ),
    ("news.ycombinator.com", re.compile(r"/?((?:news)?)"), "https://news.ycombinator.com/rss"),
)


def known_feed_url(url: str) -> str | None:
    """The feed address a well-known site keeps for this page, or ``None``.

    A rewrite of the address alone, for sites whose feed follows from it and is
    not advertised on the page. Nothing is fetched.
    """
    if not is_absolute_http_url(url):
        return None
    host, path = url_hostname(url), urlparse(url).path
    for site, pattern, feed in _RECIPES:
        match = pattern.fullmatch(path) if host_matches(host, site) else None
        if match:
            return feed.format(match.group(1))
    return None


class _FeedLinkParser(HTMLParser):
    """Collect the first few feed links and the first ``<base href>`` of an HTML page."""

    def __init__(self, page_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self._page_url = page_url
        self.base: str | None = None
        # Keyed by the address as far as it is known here: a base may still follow.
        self.hrefs: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in ("base", "link"):
            return
        values = {name: (value or "").strip() for name, value in reversed(attrs)}
        href = values.get("href")
        if not href or len(href) > _MAX_HREF_CHARS:
            return
        if tag == "base":
            self.base = self.base or href
            return
        if len(self.hrefs) >= MAX_DISCOVERED_FEEDS:
            return
        media_type = values.get("type", "").partition(";")[0].strip().lower()
        if "alternate" in values.get("rel", "").lower().split() and media_type in _FEED_TYPES:
            url = _absolute(self._page_url, href)
            if url:
                self.hrefs.setdefault(url, href)


def _absolute(base: str, href: str) -> str | None:
    """``href`` resolved against ``base`` without its fragment, when that is a web address."""
    try:
        url = urldefrag(urljoin(base, href)).url
    except ValueError:  # malformed netloc
        return None
    return url if is_absolute_http_url(url) else None


def _candidate_urls(response: httpx.Response) -> list[str]:
    """The feed addresses a fetched document names. CPU-bound, so it runs in a worker thread."""
    # The address the document came from, after redirects: what its links are relative to.
    page_url = str(response.url)
    if is_feed_document(response):
        return [page_url]
    parser = _FeedLinkParser(page_url)
    try:
        parser.feed(response.text)
    except AssertionError:  # html.parser on some malformed declarations; keep what came before
        logger.debug("HTML parse stopped early: %s", redact_url(page_url), exc_info=True)
    base = (_absolute(page_url, parser.base) if parser.base else None) or page_url
    urls = [url for href in parser.hrefs.values() if (url := _absolute(base, href))]
    return list(dict.fromkeys(urls))


async def discover_feeds(url: str) -> list[str]:
    """Working feed URLs for the page at ``url``, best first. Empty when there are none."""
    deadline = Deadline.after(_DISCOVERY_BUDGET_SECONDS)
    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT}, timeout=_REQUEST_TIMEOUT, follow_redirects=False
    ) as client:

        async def confirmed(candidates: list[str]) -> list[str]:
            results = await asyncio.gather(
                *(
                    fetch_feed_outcome(candidate, client, timeout=_REQUEST_TIMEOUT, max_attempts=1, deadline=deadline)
                    for candidate in candidates
                )
            )
            return [c for c, result in zip(candidates, results, strict=True) if result.status.succeeded]

        known = known_feed_url(url)
        if known is not None and (feeds := await confirmed([known])):
            return feeds

        try:
            response = await bounded(deadline, "feed discovery", safe_get(client, url))
            response.raise_for_status()
        except (httpx.HTTPError, httpx.InvalidURL, SourceDeadlineExceeded) as exc:
            logger.info("Feed discovery could not read %s: %s", redact_url(url), fetch_error_label(exc))
            return []
        return await confirmed(await asyncio.to_thread(_candidate_urls, response))
