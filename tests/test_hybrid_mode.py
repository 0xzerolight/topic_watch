"""Hybrid feed mode: news search and the topic's own feeds in one check."""

import sqlite3
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.config import LLMSettings, Settings
from app.crud import (
    create_topic,
    get_feed_health,
    get_topic,
    get_topic_by_name,
    get_topic_feed_validators,
    upsert_feed_health_failure,
    upsert_feed_health_success,
)
from app.main import app
from app.models import FeedHealth, FeedMode, Topic, TopicStatus
from app.opml import export_opml, parse_opml
from app.scraping import FetchResult, _select_candidates, all_sources_failed, fetch_new_articles_for_topic
from app.scraping.routing import ProviderRouter, router, topic_owned_feed_urls
from app.scraping.rss import fetch_feeds_for_topic
from app.scraping.source import Deadline, FeedEntry, FeedFetchResult, FetchStatus
from app.web.dependencies import get_db_conn, get_settings
from app.web.routers._validation import validate_topic_form

OWN = "https://own.example/feed"
OTHER = "https://other.example/feed"


def _topic(**overrides) -> Topic:
    fields = {"name": "Hybrid", "description": "d", "feed_mode": FeedMode.HYBRID, "feed_urls": [OWN]}
    return Topic(**{**fields, **overrides})


def _saved(conn: sqlite3.Connection, **overrides) -> Topic:
    topic = create_topic(conn, _topic(**overrides))
    conn.commit()
    return topic


def _entry(title: str, feed: str = "feed", **fields) -> FeedEntry:
    return FeedEntry(title=title, url=f"https://news.example/{title}", source_feed=feed, summary="s", **fields)


def _fetches(outcomes: dict[str, FeedFetchResult], calls: list[tuple[str, dict]] | None = None):
    """Stand in for ``fetch_feed_outcome``: outcomes by substring of the feed URL."""

    async def fake(url: str, client: object = None, **kwargs: object) -> FeedFetchResult:
        if calls is not None:
            calls.append((url, kwargs))
        return next((result for part, result in outcomes.items() if part in url), FeedFetchResult())

    return patch("app.scraping.rss.fetch_feed_outcome", side_effect=fake)


def _ok(*titles: str) -> FeedFetchResult:
    return FeedFetchResult(entries=[_entry(title) for title in titles], status=FetchStatus.OK)


_FAILED = FeedFetchResult(status=FetchStatus.FAILED)


class TestFetchHybrid:
    async def test_both_halves_are_fetched_under_one_deadline(self) -> None:
        deadline = Deadline.after(60)
        calls: list[tuple[str, dict]] = []
        with _fetches({"bing.com": _ok("search"), OWN: _ok("own")}, calls):
            response = await fetch_feeds_for_topic(
                _topic(), router=ProviderRouter(), validator_loader=lambda url: (f"etag {url}", None), deadline=deadline
            )

        assert {e.title: e.provider for e in response.entries} == {"own": None, "search": "bing_news"}
        assert response.provider_name is None
        assert (response.feeds_total, response.feeds_failed, response.feeds_skipped) == (2, 0, 0)
        assert all(kwargs["deadline"] is deadline for _, kwargs in calls)
        assert all(kwargs["etag"] == f"etag {url}" for url, kwargs in calls)

    async def test_google_links_are_still_resolved(self) -> None:
        with _fetches({"bing.com": _FAILED, "news.google.com": _ok("search"), OWN: _ok("own")}):
            response = await fetch_feeds_for_topic(_topic(), router=ProviderRouter())
        assert {e.title: e.provider for e in response.entries} == {"own": None, "search": "google_news"}
        assert response.needs_url_resolution is True

    async def test_a_story_in_both_halves_is_the_own_feeds(self) -> None:
        """Its feed then keeps the validators straight: a search may stop listing it."""
        search = FeedFetchResult(entries=[_entry("same", published=datetime.now(UTC))], status=FetchStatus.OK)
        with _fetches({"bing.com": search, OWN: _ok("same")}):
            response = await fetch_feeds_for_topic(_topic(), router=ProviderRouter())
        assert [(e.title, e.provider) for e in response.entries] == [("same", None)]

    async def test_counters_add_up(self) -> None:
        dead = FeedHealth(
            feed_url=OTHER, consecutive_failures=9, total_failures=9, total_fetches=9, last_error_at=datetime.now(UTC)
        )
        topic = _topic(feed_urls=[OWN, "https://broken.example/feed", OTHER])
        with _fetches({"bing.com": _FAILED, "google.com": _ok("search"), OWN: _ok("own"), "broken": _FAILED}):
            response = await fetch_feeds_for_topic(
                topic, router=ProviderRouter(), feed_state_loader=lambda url: dead if url == OTHER else None
            )
        assert (response.feeds_total, response.feeds_failed, response.feeds_skipped) == (4, 2, 1)

    @pytest.mark.parametrize(
        ("own", "search", "failed"),
        [(_ok("own"), _FAILED, False), (_FAILED, _ok("s"), False), (_FAILED, _FAILED, True)],
    )
    async def test_one_working_half_is_a_working_source(
        self, own: FeedFetchResult, search: FeedFetchResult, failed: bool
    ) -> None:
        with _fetches({OWN: own, "bing.com": search, "google.com": search}):
            response = await fetch_feeds_for_topic(_topic(), router=ProviderRouter())
        assert all_sources_failed(response.feeds_total, response.feeds_failed) is failed


class TestCandidateSelection:
    _NOW = datetime(2026, 6, 1, tzinfo=UTC)

    def _pairs(self, prefix: str, count: int, provider: str | None, age_days: int) -> list[tuple[FeedEntry, str]]:
        published = self._NOW - timedelta(days=age_days)
        return [
            (_entry(f"{prefix}{i}", feed=prefix, provider=provider, published=published - timedelta(minutes=i)), "h")
            for i in range(count)
        ]

    def _select(self, candidates: list[tuple[FeedEntry, str]], cap: int) -> tuple[list[str], frozenset[str]]:
        _, batch, truncated = _select_candidates(candidates, [], cap)
        return [entry.title for entry, _ in batch], truncated

    def test_half_the_slots_are_kept_for_the_users_own_feeds(self) -> None:
        own, search = self._pairs("own", 5, None, age_days=3), self._pairs("search", 9, "bing_news", age_days=0)
        titles, truncated = self._select(search + own, 4)
        assert titles == ["search0", "search1", "own0", "own1"]
        assert truncated == {"own", "search"}

    def test_slots_the_own_feeds_leave_go_to_search(self) -> None:
        own, search = self._pairs("own", 1, None, age_days=3), self._pairs("search", 9, "bing_news", age_days=0)
        titles, truncated = self._select(search + own, 4)
        assert titles == ["search0", "search1", "search2", "own0"]
        assert truncated == {"search"}

    def test_slots_search_leaves_go_to_the_own_feeds(self) -> None:
        own, search = self._pairs("own", 5, None, age_days=3), self._pairs("search", 1, "bing_news", age_days=0)
        assert self._select(search + own, 4)[0] == ["search0", "own0", "own1", "own2"]

    def test_a_single_slot_goes_to_the_own_feeds(self) -> None:
        own, search = self._pairs("own", 1, None, age_days=3), self._pairs("search", 1, "bing_news", age_days=0)
        assert self._select(search + own, 1)[0] == ["own0"]

    def test_one_kind_of_source_is_ranked_by_date_alone(self) -> None:
        old, new = self._pairs("old", 3, None, age_days=3), self._pairs("new", 3, None, age_days=0)
        assert self._select(old + new, 4)[0] == ["new0", "new1", "new2", "old0"]


class TestHybridPipeline:
    """The fetch pipeline over real responses: attribution, cutoff and validators."""

    async def test_check_stores_attributes_and_revalidates_both_halves(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        topic = _saved(db_conn)
        now = datetime.now(UTC)
        fresh, stale = now - timedelta(hours=1), now - timedelta(days=30)

        def feed(host: str) -> str:
            items = "".join(
                f"<item><title>{host} {label}</title><link>https://{host}/{label}</link>"
                f"<pubDate>{stamp:%a, %d %b %Y %H:%M:%S} GMT</pubDate></item>"
                for label, stamp in (("fresh", fresh), ("stale", stale))
            )
            return f'<?xml version="1.0"?><rss version="2.0"><channel><title>F</title>{items}</channel></rss>'

        conditional: list[tuple[str, str | None]] = []

        def handle(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            conditional.append((host, request.headers.get("if-none-match")))
            if request.headers.get("if-none-match"):
                return httpx.Response(304)
            return httpx.Response(200, text=feed(host), headers={"etag": f'"{host}"'})

        original_init = httpx.AsyncClient.__init__

        def patched_init(client: httpx.AsyncClient, **kwargs) -> None:
            original_init(client, **{**kwargs, "transport": httpx.MockTransport(handle)})

        async def check() -> FetchResult:
            with (
                patch.object(httpx.AsyncClient, "__init__", patched_init),
                patch.object(router, "_health", {}),
                patch("app.scraping.extract_article_content", AsyncMock(return_value="Body")),
            ):
                return await fetch_new_articles_for_topic(
                    topic, db_path=db_path, published_after=now - timedelta(days=2)
                )

        first = await check()
        assert {a.title: a.source_provider for a in first.articles} == {
            "own.example fresh": None,
            "www.bing.com fresh": "bing_news",
        }
        search_url = router.providers[0].build_feed_url(topic)
        assert get_topic_feed_validators(db_conn, topic.id, OWN)[0] == '"own.example"'
        assert get_topic_feed_validators(db_conn, topic.id, search_url)[0] == '"www.bing.com"'
        assert get_feed_health(db_conn, OWN) is not None
        assert get_feed_health(db_conn, search_url) is not None

        conditional.clear()
        second = await check()
        assert second.articles == []
        assert sorted(conditional) == [("own.example", '"own.example"'), ("www.bing.com", '"www.bing.com"')]


class TestOwnership:
    def test_a_hybrid_topic_owns_its_feeds_and_every_provider(self) -> None:
        topic = _topic(feed_urls=[OWN, OTHER])
        owned = topic_owned_feed_urls(topic, "https://exa.example/search")
        assert owned == [*(p.build_feed_url(topic) for p in router.providers), OWN, OTHER]

    def test_a_provider_url_listed_by_hand_is_owned_once(self) -> None:
        search_url = router.providers[0].build_feed_url(_topic())
        owned = topic_owned_feed_urls(_topic(feed_urls=[search_url]), "https://exa.example/search")
        assert owned.count(search_url) == 1


class TestValidation:
    async def test_hybrid_keeps_its_urls(self) -> None:
        mode, urls, _, errors = await validate_topic_form("hybrid", f"{OWN}\n{OWN}\n", "")
        assert (mode, urls, errors) == (FeedMode.HYBRID, [OWN], [])

    async def test_hybrid_needs_a_url(self) -> None:
        _, _, _, errors = await validate_topic_form("hybrid", " \n", "")
        assert len(errors) == 1
        assert "at least one feed URL" in errors[0]


class TestOpml:
    def test_mode_round_trips(self) -> None:
        topics = [
            {"name": "Both", "feed_urls": [OWN, OTHER], "tags": [], "feed_mode": FeedMode.HYBRID},
            {"name": "Mine", "feed_urls": [OWN], "tags": [], "feed_mode": FeedMode.MANUAL},
        ]
        with patch("app.opml.validate_feed_url", return_value=None):
            result = parse_opml(export_opml(topics), set())
        assert {t["name"]: t["feed_mode"] for t in result.topics} == {
            "Both": FeedMode.HYBRID,
            "Mine": FeedMode.MANUAL,
        }

    @pytest.mark.parametrize("value", ["exa", "auto", "bogus", ""])
    def test_a_mode_that_would_ignore_the_feed_reads_as_manual(self, value: str) -> None:
        content = (
            f'<opml version="2.0"><body><outline text="T" xmlUrl="{OWN}" '
            f'topicWatchTopic="T" topicWatchMode="{value}"/></body></opml>'
        )
        with patch("app.opml.validate_feed_url", return_value=None):
            result = parse_opml(content, set())
        assert result.topics[0]["feed_mode"] is FeedMode.MANUAL


@pytest.fixture
async def client(db_conn: sqlite3.Connection) -> AsyncGenerator[httpx.AsyncClient, None]:
    app.dependency_overrides[get_db_conn] = lambda: db_conn
    app.dependency_overrides[get_settings] = lambda: Settings(llm=LLMSettings(model="openai/x", api_key="k" * 12))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        cookies={"csrf_token": "t"},
        headers={"X-CSRF-Token": "t"},
        follow_redirects=False,
    ) as ac:
        yield ac


class TestWeb:
    async def test_create_and_edit(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        form = {"name": "Both", "description": "d", "feed_mode": "hybrid", "feed_urls": OWN}
        with patch("app.web.routers.background._run_init", new_callable=AsyncMock):
            assert (await client.post("/topics", data=form)).status_code == 303
        topic = get_topic_by_name(db_conn, "Both")
        assert topic is not None
        assert (topic.feed_mode, topic.feed_urls) == (FeedMode.HYBRID, [OWN])

        page = (await client.get(f"/topics/{topic.id}/edit")).text
        chosen = page.split('value="hybrid"')[1].split(">")[0]
        assert "checked" in chosen
        assert '<div id="manual-feeds" aria-hidden="false" style="display:block">' in page
        assert OWN in page

        form["feed_urls"] = f"{OWN}\n{OTHER}"
        assert (await client.post(f"/topics/{topic.id}/edit", data=form)).status_code == 303
        updated = get_topic(db_conn, topic.id)
        assert updated is not None
        assert updated.feed_urls == [OWN, OTHER]

    async def test_auto_stays_the_default(self, client: httpx.AsyncClient) -> None:
        page = (await client.get("/topics/new")).text
        assert page.count("checked\n") == 1
        assert "checked" in page.split('value="auto"')[1].split(">")[0]
        assert '<div id="manual-feeds" aria-hidden="true" style="display:none">' in page

    async def test_detail_lists_both_sources(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        topic = _saved(db_conn, status=TopicStatus.READY)
        upsert_feed_health_success(db_conn, OWN)
        upsert_feed_health_success(db_conn, router.providers[0].build_feed_url(topic))
        db_conn.commit()
        page = (await client.get(f"/topics/{topic.id}")).text
        assert "Automatic + my feeds" in page
        assert page.count("Healthy (1 fetches") == 2
        assert "Standby provider" in page
        assert OWN in page

    async def test_feed_health_shows_backoff_for_own_feeds(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        _saved(db_conn)
        for _ in range(5):
            upsert_feed_health_failure(db_conn, OWN, "HTTP 500")
        db_conn.commit()
        assert "next retry" in (await client.get("/feeds")).text

    async def test_opml_backup_restores_the_mode(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        original = _saved(db_conn, name="Both")
        backup = (await client.get("/export/opml")).content
        db_conn.execute("DELETE FROM topics WHERE id = ?", (original.id,))
        db_conn.commit()
        response = await client.post("/import/opml", files={"opml_file": ("b.opml", backup, "text/xml")})
        assert response.status_code == 303
        restored = get_topic_by_name(db_conn, "Both")
        assert restored is not None
        assert (restored.feed_mode, restored.feed_urls) == (FeedMode.HYBRID, [OWN])
        # The placeholder description an import writes must not end up in the news search.
        assert restored.search_query == "Both"
