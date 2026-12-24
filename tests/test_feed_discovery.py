"""Tests for Source Recipes and site autodiscovery (``app/scraping/discovery.py``)."""

import re
import socket
import tracemalloc
from collections.abc import AsyncGenerator, Iterator
from html import unescape
from unittest.mock import patch

import httpx
import pytest

from app.config import LLMSettings, Settings
from app.main import app
from app.scraping.discovery import _candidate_urls, discover_feeds, known_feed_url
from app.web.dependencies import get_db_conn, get_settings
from app.web.state import _rate_limit_store
from tests.helpers.run_js import node_available, run_scenario

_RSS = """<?xml version="1.0"?><rss version="2.0"><channel><title>F</title>
<item><title>One</title><link>https://site.example/1</link></item></channel></rss>"""


def _page(*links: str, head: str = "") -> str:
    tags = "".join(f'<link rel="alternate" type="application/rss+xml" href="{href}">' for href in links)
    return f"<!DOCTYPE html><html><head>{head}{tags}</head><body><p>Hello</p></body></html>"


class _Site:
    """Canned responses by exact URL, recording every request that is sent."""

    def __init__(self) -> None:
        self.responses: dict[str, httpx.Response] = {}
        self.requested: list[str] = []

    def html(self, url: str, body: str) -> None:
        self.responses[url] = httpx.Response(200, html=body)

    def feed(self, url: str) -> None:
        self.responses[url] = httpx.Response(200, text=_RSS, headers={"content-type": "application/rss+xml"})

    def redirect(self, url: str, target: str) -> None:
        self.responses[url] = httpx.Response(302, headers={"location": target})

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requested.append(url)
        canned = self.responses.get(url)
        if canned is None:
            return httpx.Response(404, text="Not found")
        return httpx.Response(canned.status_code, headers=canned.headers, content=canned.content)


@pytest.fixture
def site() -> Iterator[_Site]:
    fake = _Site()
    original_init = httpx.AsyncClient.__init__

    def patched_init(self: httpx.AsyncClient, **kwargs: object) -> None:
        kwargs.setdefault("transport", httpx.MockTransport(fake.handle))
        original_init(self, **kwargs)  # type: ignore[arg-type]

    with patch.object(httpx.AsyncClient, "__init__", patched_init):
        yield fake


class TestKnownFeedUrl:
    @pytest.mark.parametrize(
        ("url", "feed"),
        [
            ("https://github.com/python/cpython", "https://github.com/python/cpython/releases.atom"),
            ("https://github.com/python/cpython/releases", "https://github.com/python/cpython/releases.atom"),
            ("https://github.com/python/cpython.git", "https://github.com/python/cpython/releases.atom"),
            (
                "https://www.youtube.com/channel/UC_x5XG1OV2P6uZZ5FSM9Ttw",
                "https://www.youtube.com/feeds/videos.xml?channel_id=UC_x5XG1OV2P6uZZ5FSM9Ttw",
            ),
            (
                "https://m.youtube.com/channel/UC_x5XG1OV2P6uZZ5FSM9Ttw/videos",
                "https://www.youtube.com/feeds/videos.xml?channel_id=UC_x5XG1OV2P6uZZ5FSM9Ttw",
            ),
            ("https://arxiv.org/list/cs.AI/recent", "https://rss.arxiv.org/rss/cs.AI"),
            ("https://arxiv.org/list/hep-th/new", "https://rss.arxiv.org/rss/hep-th"),
            ("https://arxiv.org/archive/cs", "https://rss.arxiv.org/rss/cs"),
            ("https://news.ycombinator.com", "https://news.ycombinator.com/rss"),
            ("https://news.ycombinator.com/news", "https://news.ycombinator.com/rss"),
        ],
    )
    def test_rewrites_a_known_page(self, url: str, feed: str) -> None:
        assert known_feed_url(url) == feed
        assert known_feed_url(feed) is None

    @pytest.mark.parametrize(
        "url",
        [
            "https://www.reddit.com/r/selfhosted/",
            "https://github.com/python",
            "https://github.com/python/cpython/issues/1",
            "https://www.youtube.com/@GoogleDevelopers",
            "https://www.youtube.com/watch?v=abc",
            "https://arxiv.org/abs/2401.00001",
            "https://news.ycombinator.com/item?id=1",
            "https://github.com.evil.example/a/b",
            "https://evil.example/github.com/a/b",
            "ftp://github.com/a/b",
            "https://[oops/r/x",
            "not a url",
            "",
        ],
    )
    def test_leaves_everything_else_alone(self, url: str) -> None:
        assert known_feed_url(url) is None


class TestDiscoverFeeds:
    async def test_recipe_is_confirmed_without_reading_the_page(self, site: _Site) -> None:
        site.feed("https://github.com/a/b/releases.atom")
        assert await discover_feeds("https://github.com/a/b") == ["https://github.com/a/b/releases.atom"]
        assert site.requested == ["https://github.com/a/b/releases.atom"]

    async def test_a_dead_recipe_falls_back_to_the_page(self, site: _Site) -> None:
        site.html("https://github.com/a/b", _page("/a/b/commits.atom"))
        site.feed("https://github.com/a/b/commits.atom")
        assert await discover_feeds("https://github.com/a/b") == ["https://github.com/a/b/commits.atom"]

    async def test_a_url_that_is_already_a_feed_is_returned(self, site: _Site) -> None:
        site.feed("https://site.example/feed")
        assert await discover_feeds("https://site.example/feed") == ["https://site.example/feed"]

    async def test_relative_links_resolve_against_the_final_url(self, site: _Site) -> None:
        site.redirect("https://site.example/", "https://www.site.example/blog/")
        site.html("https://www.site.example/blog/", _page("feed.xml"))
        site.feed("https://www.site.example/blog/feed.xml")
        assert await discover_feeds("https://site.example/") == ["https://www.site.example/blog/feed.xml"]

    async def test_base_href_is_honoured_wherever_it_appears(self, site: _Site) -> None:
        body = (
            '<html><head><link rel="alternate" type="application/atom+xml" href="feed.xml">'
            '<base target="_blank"><base href="/en/"><base href="/ignored/"></head></html>'
        )
        site.html("https://site.example/", body)
        site.feed("https://site.example/en/feed.xml")
        assert await discover_feeds("https://site.example/") == ["https://site.example/en/feed.xml"]

    async def test_only_feed_links_count(self, site: _Site) -> None:
        body = """<html><head>
            <!-- <link rel="alternate" type="application/rss+xml" href="/commented"> -->
            <link rel="alternate" hreflang="de" href="/de/">
            <link rel="stylesheet" type="application/rss+xml" href="/style">
            <link rel="alternate" type="application/json" href="/json">
            <link rel="alternate" type="application/rss+xml">
            <link rel="alternate" type="application/rss+xml" href="javascript:alert(1)">
            <link rel="alternate" type="application/rss+xml" href="http://[oops/feed">
            <link rel="Alternate Home" type="Application/RSS+XML; charset=utf-8" href=" /feed#top "/>
            </head></html>"""
        site.html("https://site.example/", body)
        site.feed("https://site.example/feed")
        assert await discover_feeds("https://site.example/") == ["https://site.example/feed"]
        assert site.requested == ["https://site.example/", "https://site.example/feed"]

    async def test_candidates_are_deduplicated_capped_and_confirmed(self, site: _Site) -> None:
        links = ["/f0", "/f0"] + [f"/f{i}" for i in range(1, 9)]
        site.html("https://site.example/", _page(*links))
        for i in (0, 2, 7):
            site.feed(f"https://site.example/f{i}")
        # f1 is a 404, and f7 lies past the cap of five.
        assert await discover_feeds("https://site.example/") == ["https://site.example/f0", "https://site.example/f2"]
        assert len(site.requested) == 6

    async def test_unusable_links_take_no_candidate_slot(self, site: _Site) -> None:
        links = [f"javascript:void({i})" for i in range(6)] + ["/feed#a", "/feed#b", "/feed#c", "/feed#d", "/last"]
        site.html("https://site.example/", _page(*links))
        site.feed("https://site.example/last")
        assert await discover_feeds("https://site.example/") == ["https://site.example/last"]
        assert sorted(site.requested[1:]) == ["https://site.example/feed", "https://site.example/last"]

    def test_a_page_full_of_links_stays_cheap(self) -> None:
        base = f'<base href="https://site.example/{"b" * 100_000}/">'
        page = _page(*(f"f{i}" for i in range(2000)), head=base)
        response = httpx.Response(200, html=page, request=httpx.Request("GET", "https://site.example/"))
        assert response.text
        tracemalloc.start()
        try:
            urls = _candidate_urls(response)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # The over-long base is ignored, so the links resolve against the page.
        assert urls == [f"https://site.example/f{i}" for i in range(5)]
        # Most of this is the feed sniff; joining every link to the base took 200 MB.
        assert peak < 20_000_000

    async def test_an_over_long_link_is_ignored(self, site: _Site) -> None:
        site.html("https://site.example/", _page("/" + "a" * 3000, "/feed"))
        site.feed("https://site.example/feed")
        assert await discover_feeds("https://site.example/") == ["https://site.example/feed"]
        assert site.requested == ["https://site.example/", "https://site.example/feed"]

    async def test_an_unreachable_page_yields_nothing(self, site: _Site) -> None:
        assert await discover_feeds("https://site.example/") == []
        assert await discover_feeds("not a url") == []
        assert await discover_feeds("http://[oops/") == []


class TestDiscoveryCannotReachPrivateAddresses:
    async def test_a_page_cannot_name_a_private_candidate(self, site: _Site) -> None:
        site.html(
            "https://site.example/",
            _page("http://127.0.0.1:8000/feed", "http://169.254.169.254/latest", "http://[::1]/f", "//localhost/f"),
        )
        assert await discover_feeds("https://site.example/") == []
        assert site.requested == ["https://site.example/"]

    async def test_a_base_href_cannot_move_candidates_onto_a_private_host(self, site: _Site) -> None:
        site.html("https://site.example/", _page("feed.xml", head='<base href="http://10.0.0.1/">'))
        assert await discover_feeds("https://site.example/") == []
        assert site.requested == ["https://site.example/"]

    async def test_a_candidate_cannot_redirect_to_a_private_address(self, site: _Site) -> None:
        site.html("https://site.example/", _page("/feed"))
        site.redirect("https://site.example/feed", "http://192.168.1.1/feed")
        site.feed("http://192.168.1.1/feed")
        assert await discover_feeds("https://site.example/") == []
        assert "http://192.168.1.1/feed" not in site.requested

    async def test_the_page_itself_cannot_redirect_to_a_private_address(self, site: _Site) -> None:
        site.redirect("https://site.example/", "http://127.0.0.1/")
        assert await discover_feeds("https://site.example/") == []
        assert site.requested == ["https://site.example/"]

    async def test_a_candidate_name_that_resolves_to_a_private_address_is_refused(
        self, site: _Site, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def resolve(host: str, *_args: object, **_kwargs: object) -> list:
            address = "10.1.2.3" if host == "intranet.example" else "93.184.216.34"
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0))]

        monkeypatch.setattr(socket, "getaddrinfo", resolve)
        site.html("https://site.example/", _page("https://intranet.example/feed"))
        site.feed("https://intranet.example/feed")
        assert await discover_feeds("https://site.example/") == []
        assert site.requested == ["https://site.example/"]


@pytest.fixture
async def client(db_conn) -> AsyncGenerator[httpx.AsyncClient, None]:
    _rate_limit_store.clear()
    app.dependency_overrides[get_db_conn] = lambda: db_conn
    app.dependency_overrides[get_settings] = lambda: Settings(llm=LLMSettings(model="openai/x", api_key="k" * 12))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        cookies={"csrf_token": "t"},
        headers={"X-CSRF-Token": "t"},
    ) as ac:
        yield ac
    app.dependency_overrides.clear()
    _rate_limit_store.clear()


class TestValidateOffersDiscoveredFeeds:
    async def test_the_form_names_the_recipes(self, client: httpx.AsyncClient) -> None:
        text = (await client.get("/topics/new")).text
        for site_name in ("GitHub", "YouTube", "arXiv", "Hacker News"):
            assert site_name in text
        assert "/static/feed_source.js" in text

    async def _validate(self, client: httpx.AsyncClient, url: str) -> str:
        response = await client.post("/feeds/validate", data={"feed_urls": url})
        assert response.status_code == 200
        return response.text

    async def test_a_site_url_offers_its_feed(self, client: httpx.AsyncClient, site: _Site) -> None:
        site.html("https://site.example/", _page("/feed?a=1&amp;b=2"))
        site.feed("https://site.example/feed?a=1&b=2")
        text = await self._validate(client, "https://site.example/")
        assert "Not a feed. Found:" in text
        assert 'data-line="https://site.example/"' in text
        assert 'data-feed="https://site.example/feed?a=1&amp;b=2"' in text
        assert "Use this" in text

    async def test_a_hostile_feed_url_stays_inside_its_attribute(self, client: httpx.AsyncClient, site: _Site) -> None:
        hostile = "https://site.example/f?x=\"onclick='alert(1)'<script>"
        with patch("app.scraping.discovery.discover_feeds", return_value=[hostile]):
            site.html("https://site.example/", _page())
            text = await self._validate(client, "https://site.example/")
        attribute = re.search(r'data-feed="([^"]*)"', text)
        assert attribute is not None
        assert unescape(attribute.group(1)) == hostile
        assert "<script>" not in text

    async def test_a_recipe_page_is_not_fetched_before_its_feed(self, client: httpx.AsyncClient, site: _Site) -> None:
        site.feed("https://github.com/a/b/releases.atom")
        text = await self._validate(client, "https://github.com/a/b")
        assert 'data-feed="https://github.com/a/b/releases.atom"' in text
        assert site.requested == ["https://github.com/a/b/releases.atom"]

    async def test_a_site_without_a_feed_says_so(self, client: httpx.AsyncClient, site: _Site) -> None:
        site.html("https://site.example/", _page())
        text = await self._validate(client, "https://site.example/")
        assert "Not a feed" in text
        assert "Use this" not in text

    async def test_a_source_that_failed_is_not_searched(self, client: httpx.AsyncClient, site: _Site) -> None:
        text = await self._validate(client, "https://site.example/missing")
        assert "HTTP 404" in text
        assert site.requested == ["https://site.example/missing"]


@pytest.mark.skipif(not node_available(), reason="node executable not found on PATH")
class TestUseThisButton:
    _SCENARIO = """
        const path = NOTIFICATIONS_JS.replace("notifications.js", "feed_source.js");
        harness.loadScript(path);
        const box = harness.document.createElement("textarea");
        box.id = "feed_urls";
        box.value = OPTS.text;
        harness.document.body.appendChild(box);
        const row = harness.document.createElement("div");
        row.setAttribute("data-line", OPTS.line);
        const click = (feed) => {
            const button = harness.document.createElement("button");
            button.setAttribute("data-feed", feed);
            button.closest = () => row;
            harness.context.useDiscoveredFeed(button);
        };
        OPTS.feeds.forEach(click);
        result = { text: box.value };
    """

    def _run(self, text: str, line: str, *feeds: str) -> str:
        return run_scenario(self._SCENARIO, opts={"text": text, "line": line, "feeds": list(feeds)})["text"]

    def test_replaces_only_the_matching_line(self) -> None:
        text = "https://site.example/a\n  https://site.example/ \nhttps://other.example/feed"
        assert self._run(text, "https://site.example/", "https://site.example/feed") == (
            "https://site.example/a\nhttps://site.example/feed\nhttps://other.example/feed"
        )

    def test_a_second_choice_replaces_the_first(self) -> None:
        assert self._run("https://s.example/", "https://s.example/", "https://s.example/1", "https://s.example/2") == (
            "https://s.example/2"
        )

    def test_a_line_that_is_gone_changes_nothing(self) -> None:
        assert self._run("https://b.example/", "https://a.example/", "https://a.example/feed") == "https://b.example/"
