"""Article content extraction.

Fetches HTML pages via httpx and extracts main article text
using trafilatura. Falls back to RSS summary when extraction fails.
"""

import asyncio
import codecs
import logging
import re
from typing import cast

import httpx
import trafilatura

from app.log_redaction import redact_url
from app.scraping.source import USER_AGENT, fetch_error_label
from app.url_validation import PrivateRedirectError, safe_get

logger = logging.getLogger(__name__)

_ARTICLE_FETCH_TIMEOUT = 20.0
_DEFAULT_MAX_CONTENT_LENGTH = 5000

# Where a page may declare its own encoding. HTML asks for it in the first 1024
# bytes; real pages overshoot that a little.
_META_SCAN_BYTES = 4096
_META_CHARSET_RE = re.compile(rb"""<meta\b[^<>]*\bcharset\s*=\s*["']?\s*([\w:.-]+)""", re.IGNORECASE)


def _charset_override(response: httpx.Response) -> str | None:
    """The encoding to read a page in instead of what httpx picks from its header, or None.

    A byte order mark outranks both labels, and the header outranks the ``<meta>`` tag.
    """
    if response.content.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    return _declared_charset(response.content) if response.charset_encoding is None else None


def _declared_charset(body: bytes) -> str | None:
    """The usable text encoding a page's ``<meta>`` tag names, or None."""
    match = _META_CHARSET_RE.search(body, 0, _META_SCAN_BYTES)
    if match is None:
        return None
    label = match.group(1).decode("ascii", errors="replace")
    # The tag itself was read as ASCII, so a charset that cannot read ASCII back is
    # a wrong label (UTF-16), an unknown one, or a codec that is not a text
    # encoding at all (zlib).
    try:
        return label if b"<".decode(label) == "<" else None
    except (LookupError, UnicodeError):
        return None


def _truncate(text: str, max_length: int = _DEFAULT_MAX_CONTENT_LENGTH) -> str:
    """Truncate text at a word boundary, appending '...' if needed."""
    if len(text) <= max_length:
        return text
    truncated = text[:max_length]
    # Find last space to break at word boundary
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated + "..."


async def _fetch_html(
    url: str,
    client: httpx.AsyncClient | None = None,
    timeout: float = _ARTICLE_FETCH_TIMEOUT,
) -> str | None:
    """Fetch a URL and return HTML text, or None on error."""
    # No is_private_url() preflight: safe_get() applies the same check to the
    # initial URL before its first send (OVH-140), so preflighting resolved every
    # article's hostname twice (AUG-035). A blocked target arrives below as
    # PrivateRedirectError.
    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=False)
    assert client is not None
    max_attempts = 2
    try:
        for attempt in range(max_attempts):
            try:
                response = await safe_get(client, url)
                response.raise_for_status()
                if charset := _charset_override(response):
                    response.encoding = charset
                return response.text
            except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                is_server_error = isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500
                is_timeout = isinstance(exc, httpx.TimeoutException)
                if (is_timeout or is_server_error) and attempt < max_attempts - 1:
                    logger.debug("Article fetch attempt %d failed for %s, retrying", attempt + 1, redact_url(url))
                    await asyncio.sleep(2)
                    continue
                logger.warning("Failed to fetch article: %s — %s", redact_url(url), fetch_error_label(exc))
                return None
            except PrivateRedirectError:
                # Deterministic, so never retried. Logged with the redacted URL
                # rather than the exception text, which carries the full one.
                logger.warning("Blocked article fetch to private/reserved URL: %s", redact_url(url))
                return None
            except Exception as exc:
                logger.warning("Failed to fetch article: %s — %s", redact_url(url), fetch_error_label(exc))
                return None
        return None  # pragma: no cover
    finally:
        if owns_client:
            await client.aclose()


def _extract_text(html: str) -> str | None:
    """Run trafilatura over a page. CPU-bound, so it runs in a worker thread."""
    # OVH-115: parse the DOM once and reuse the tree across both extraction
    # passes instead of re-parsing the raw HTML each time (verified
    # output-identical at trafilatura 2.0.0). load_html returns None on
    # unparseable input, in which case both passes return None too.
    tree = trafilatura.load_html(html)
    # Second attempt: favor recall over precision for JS-heavy or complex sites
    return cast(
        str | None,
        trafilatura.extract(tree, favor_precision=True) or trafilatura.extract(tree, favor_recall=True),
    )


async def extract_article_content(
    url: str,
    fallback_summary: str = "",
    client: httpx.AsyncClient | None = None,
    max_content_length: int = _DEFAULT_MAX_CONTENT_LENGTH,
    timeout: float = _ARTICLE_FETCH_TIMEOUT,
    prefetched: str | None = None,
) -> str:
    """Extract article text from a URL, falling back to the text its feed carried.

    ``fallback_summary`` also wins when it is the longer of the two: a full-text
    feed says more than a page that yields only its paywall or consent notice.

    ``prefetched`` short-circuits the network fetch when the source already provides
    full text (e.g. Exa search): a non-empty value is truncated and returned directly.
    An empty/None ``prefetched`` falls through to the normal fetch → summary path.
    """
    if prefetched:
        return _truncate(prefetched, max_content_length)

    html = await _fetch_html(url, client, timeout=timeout)
    if html:
        extracted = await asyncio.to_thread(_extract_text, html)
        if extracted:
            return _truncate(max(extracted, fallback_summary, key=len), max_content_length)
        # OVH-045: HTML fetched but both passes extracted nothing (JS-heavy,
        # paywall, anti-bot). Surface the summary-degradation so an operator can
        # tell the LLM is reasoning over the short RSS summary, not full text.
        logger.info("trafilatura extracted nothing for %s, using RSS summary", redact_url(url))
    else:
        logger.debug("No HTML fetched for %s, using RSS summary", redact_url(url))

    return _truncate(fallback_summary, max_content_length)
