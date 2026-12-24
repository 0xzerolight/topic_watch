"""Tests for feed health display in the UI."""

import re
import sqlite3
from collections.abc import AsyncGenerator

import httpx
import pytest

from app.config import LLMSettings, NotificationSettings, Settings
from app.crud import (
    create_check_result,
    create_topic,
    get_feed_health,
    get_topic_by_name,
    upsert_feed_health_failure,
    upsert_feed_health_success,
)
from app.main import app
from app.models import CheckResult, FeedMode, Topic, TopicStatus
from app.web.dependencies import get_db_conn, get_settings

CSRF_TEST_TOKEN = "test-csrf-token-for-tests"


def _make_settings(**overrides) -> Settings:
    defaults = {
        "llm": LLMSettings(model="openai/gpt-4o-mini", api_key="test-key-12345678"),
        "notifications": NotificationSettings(urls=["json://localhost"]),
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_topic(conn: sqlite3.Connection, **overrides) -> Topic:
    defaults = {
        "name": "Test Topic",
        "description": "A test topic",
        "feed_urls": ["https://example.com/feed.xml"],
        "feed_mode": FeedMode.MANUAL,
        "status": TopicStatus.READY,
    }
    defaults.update(overrides)
    topic = create_topic(conn, Topic(**defaults))
    conn.commit()
    return topic


@pytest.fixture
async def client(
    db_conn: sqlite3.Connection,
) -> AsyncGenerator[httpx.AsyncClient, None]:
    """Create a test client with database dependency overridden."""
    settings = _make_settings()

    def override_db():
        yield db_conn

    def override_settings():
        return settings

    app.dependency_overrides[get_db_conn] = override_db
    app.dependency_overrides[get_settings] = override_settings

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        cookies={"csrf_token": CSRF_TEST_TOKEN},
        headers={"X-CSRF-Token": CSRF_TEST_TOKEN},
    ) as ac:
        yield ac

    app.dependency_overrides.clear()


# --- Feed Health page tests ---


class TestFeedHealthPage:
    """Tests for GET /feeds."""

    async def test_feed_health_page_returns_200(self, client: httpx.AsyncClient) -> None:
        """GET /feeds returns 200 with empty feed health data."""
        response = await client.get("/feeds")
        assert response.status_code == 200

    async def test_feed_health_page_empty_message(self, client: httpx.AsyncClient) -> None:
        """Page shows an empty-state message when no feed health records exist."""
        response = await client.get("/feeds")
        assert response.status_code == 200
        assert "No feed health data yet" in response.text

    async def test_feed_health_page_shows_healthy_feed(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Page shows healthy status for feeds with no failures."""
        upsert_feed_health_success(db_conn, "https://healthy.example.com/feed.xml")
        db_conn.commit()

        response = await client.get("/feeds")
        assert response.status_code == 200
        assert "Healthy" in response.text
        assert "healthy.example.com" in response.text

    async def test_feed_health_page_shows_degraded_feed(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Page shows degraded status for feeds with 1-2 consecutive failures."""
        url = "https://flaky.example.com/feed.xml"
        upsert_feed_health_success(db_conn, url)
        upsert_feed_health_failure(db_conn, url, "timeout")
        db_conn.commit()

        response = await client.get("/feeds")
        assert response.status_code == 200
        assert "Degraded" in response.text

    async def test_feed_health_page_shows_unhealthy_feed(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Page shows unhealthy status for feeds with 3+ consecutive failures."""
        url = "https://broken.example.com/feed.xml"
        upsert_feed_health_failure(db_conn, url, "connection refused")
        upsert_feed_health_failure(db_conn, url, "connection refused")
        upsert_feed_health_failure(db_conn, url, "connection refused")
        db_conn.commit()

        response = await client.get("/feeds")
        assert response.status_code == 200
        assert "Unhealthy" in response.text
        assert "broken.example.com" in response.text

    async def test_feed_health_page_shows_failure_rate(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Page shows failure rate percentage for feeds with fetches."""
        url = "https://example.com/feed.xml"
        upsert_feed_health_success(db_conn, url)
        upsert_feed_health_success(db_conn, url)
        upsert_feed_health_failure(db_conn, url, "error")
        db_conn.commit()

        response = await client.get("/feeds")
        assert response.status_code == 200
        # 1/3 failures = 33%
        assert "33%" in response.text

    async def test_feed_health_page_has_nav_link(self, client: httpx.AsyncClient) -> None:
        """Navigation includes a Feed Health link."""
        response = await client.get("/feeds")
        assert response.status_code == 200
        assert 'href="/feeds"' in response.text
        assert "Feed Health" in response.text

    async def test_feed_health_page_shows_backing_off(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """A persistently-failing MANUAL feed shows a 'Backing off' note alongside its status."""
        url = "https://dead.example.com/feed.xml"
        # AUG-213: the backoff formula only applies to URLs a MANUAL topic owns —
        # needs an owning topic, not just a bare feed_health row.
        _make_topic(db_conn, name="Dead Feed Owner", feed_urls=[url])
        for _ in range(10):
            upsert_feed_health_failure(db_conn, url, "boom")
        db_conn.commit()

        response = await client.get("/feeds")
        assert response.status_code == 200
        assert "Backing off" in response.text
        # Status label is preserved (additive badge), not replaced.
        assert "Unhealthy" in response.text

    async def test_auto_mode_feed_never_shows_backing_off(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """AUG-213: AUTO uses its own provider cooldown, not the MANUAL backoff formula."""
        from app.scraping.routing import router as provider_router

        topic = _make_topic(db_conn, name="Auto Dead", feed_mode=FeedMode.AUTO, feed_urls=[])
        auto_url = provider_router.get_provider().build_feed_url(topic)
        for _ in range(10):
            upsert_feed_health_failure(db_conn, auto_url, "boom")
        db_conn.commit()

        response = await client.get("/feeds")
        assert response.status_code == 200
        assert "Unhealthy" in response.text
        assert "Backing off" not in response.text

    async def test_sub_hour_retry_shows_minutes_not_an_hour(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """AUG-123: the default 15-minute first backoff must not round up to '~1h'."""
        url = "https://flaky-backoff.example.com/feed.xml"
        _make_topic(db_conn, name="Flaky Backoff Owner", feed_urls=[url])
        # threshold=3: exactly 3 consecutive failures triggers the base 15-minute delay.
        for _ in range(3):
            upsert_feed_health_failure(db_conn, url, "boom")
        db_conn.commit()

        response = await client.get("/feeds")
        assert response.status_code == 200
        assert "next retry ~1h" not in response.text
        assert "next retry ~15m" in response.text


class TestRetryNow:
    """F-I1: a feed the user has just repaired need not sit out its backoff."""

    _URL = "https://dead.example.com/feed.xml?key=a&n=1"

    def _back_off(self, conn: sqlite3.Connection) -> None:
        _make_topic(conn, name="Dead Feed Owner", feed_urls=[self._URL])
        for _ in range(5):
            upsert_feed_health_failure(conn, self._URL, "boom")
        conn.commit()

    async def test_the_button_ends_the_backoff(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        self._back_off(db_conn)
        assert "Retry now" in (await client.get("/feeds")).text

        response = await client.post("/feeds/retry", data={"feed_url": self._URL}, follow_redirects=True)

        assert response.status_code == 200
        assert "Backing off" not in response.text
        assert "Retry now" not in response.text
        # Allowed to try again is not the same as working again.
        assert "Awaiting retry" in response.text
        assert "status-healthy" not in response.text
        health = get_feed_health(db_conn, self._URL)
        assert health is not None and health.consecutive_failures == 0
        assert health.last_error_message == "boom"

    async def test_the_topic_page_does_not_call_it_healthy_yet(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        self._back_off(db_conn)
        await client.post("/feeds/retry", data={"feed_url": self._URL})
        topic = get_topic_by_name(db_conn, "Dead Feed Owner")
        assert topic is not None

        waiting = (await client.get(f"/topics/{topic.id}/feed-source")).text
        assert "Awaiting retry" in waiting
        assert "Healthy" not in waiting

        upsert_feed_health_success(db_conn, self._URL)
        db_conn.commit()
        assert "Healthy" in (await client.get(f"/topics/{topic.id}/feed-source")).text

    async def test_an_unknown_feed_creates_no_row(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        response = await client.post("/feeds/retry", data={"feed_url": "https://nobody.example/feed"})

        assert response.status_code == 404
        assert get_feed_health(db_conn, "https://nobody.example/feed") is None

    async def test_it_needs_a_csrf_token(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        self._back_off(db_conn)
        response = await client.post("/feeds/retry", data={"feed_url": self._URL}, headers={"X-CSRF-Token": "wrong"})

        assert response.status_code == 403
        health = get_feed_health(db_conn, self._URL)
        assert health is not None and health.consecutive_failures == 5


class TestFeedHealthOwnership:
    """AUG-105: Feed Health rows are derived from current topic ownership.

    Exa's shared search endpoint renders as a typed search source (not a
    clickable "feed URL"), every row links back to the topic(s) that use it,
    and a row nothing references anymore is labeled orphaned rather than
    presented — or silently dropped — as if it still belonged to a topic.
    """

    async def test_manual_feed_links_to_owning_topic(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """A feed_health row for a URL a topic still uses shows a link to it."""
        url = "https://example.com/feed.xml"
        topic = _make_topic(db_conn, name="Owner Topic", feed_urls=[url])
        upsert_feed_health_success(db_conn, url)
        db_conn.commit()

        response = await client.get("/feeds")
        assert response.status_code == 200
        assert f'href="/topics/{topic.id}"' in response.text
        assert "Owner Topic" in response.text
        assert "Orphaned" not in response.text

    async def test_orphaned_feed_is_labeled_not_dropped(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """A feed_health row no topic references anymore (deleted/edited away) is labeled."""
        url = "https://gone.example.com/feed.xml"
        upsert_feed_health_success(db_conn, url)
        db_conn.commit()

        response = await client.get("/feeds")
        assert response.status_code == 200
        assert "Orphaned" in response.text
        assert "gone.example.com" in response.text

    async def test_exa_endpoint_renders_as_search_source(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Exa's shared POST /search endpoint is a typed search source, not a fake feed URL."""
        topic = _make_topic(db_conn, name="Exa Topic", feed_mode=FeedMode.EXA, feed_urls=[])
        upsert_feed_health_success(db_conn, "https://api.exa.ai/search")
        db_conn.commit()

        response = await client.get("/feeds")
        assert response.status_code == 200
        assert "Exa search" in response.text
        assert f'href="/topics/{topic.id}"' in response.text
        assert "Exa Topic" in response.text
        # Not rendered as a clickable RSS feed link like a manual/auto row.
        assert 'class="feed-url"' not in response.text

    async def test_repair_links_to_owning_topic_edit_page(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """A failing owned feed's repair action points at its topic's edit page."""
        url = "https://broken.example.com/feed.xml"
        topic = _make_topic(db_conn, name="Broken Owner", feed_urls=[url])
        upsert_feed_health_failure(db_conn, url, "connection refused")
        upsert_feed_health_failure(db_conn, url, "connection refused")
        upsert_feed_health_failure(db_conn, url, "connection refused")
        db_conn.commit()

        response = await client.get("/feeds")
        assert response.status_code == 200
        assert f'href="/topics/{topic.id}/edit"' in response.text


# --- Topic detail page feed health indicators tests ---


class TestTopicDetailFeedHealthIndicators:
    """Tests for feed health indicators on the topic detail page."""

    async def test_topic_detail_shows_gray_dot_when_no_health_data(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Feed URLs with no health data show a gray indicator."""
        topic = _make_topic(db_conn, feed_urls=["https://example.com/feed.xml"])

        response = await client.get(f"/topics/{topic.id}")
        assert response.status_code == 200
        assert "No health data" in response.text

    async def test_topic_detail_shows_green_dot_for_healthy_feed(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Feed URLs that are healthy show a green indicator."""
        url = "https://example.com/feed.xml"
        topic = _make_topic(db_conn, feed_urls=[url])
        upsert_feed_health_success(db_conn, url)
        db_conn.commit()

        response = await client.get(f"/topics/{topic.id}")
        assert response.status_code == 200
        assert "status-healthy" in response.text
        assert "Healthy" in response.text

    async def test_topic_detail_shows_orange_dot_for_degraded_feed(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Feed URLs with 1-2 consecutive failures show an orange indicator."""
        url = "https://flaky.example.com/feed.xml"
        topic = _make_topic(db_conn, feed_urls=[url])
        upsert_feed_health_success(db_conn, url)
        upsert_feed_health_failure(db_conn, url, "timeout")
        db_conn.commit()

        response = await client.get(f"/topics/{topic.id}")
        assert response.status_code == 200
        assert "status-degraded" in response.text
        assert "Degraded" in response.text

    async def test_topic_detail_shows_red_dot_for_unhealthy_feed(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Feed URLs with 3+ consecutive failures show a red indicator."""
        url = "https://broken.example.com/feed.xml"
        topic = _make_topic(db_conn, feed_urls=[url])
        upsert_feed_health_failure(db_conn, url, "err1")
        upsert_feed_health_failure(db_conn, url, "err2")
        upsert_feed_health_failure(db_conn, url, "err3")
        db_conn.commit()

        response = await client.get(f"/topics/{topic.id}")
        assert response.status_code == 200
        assert "status-error" in response.text
        assert "Unhealthy" in response.text

    async def test_topic_detail_auto_mode_shows_health_indicator(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Auto-mode topic detail shows health indicator next to provider URL."""
        from app.scraping.routing import router as provider_router

        topic = _make_topic(db_conn, name="Auto Topic", feed_mode=FeedMode.AUTO, feed_urls=[])
        auto_url = provider_router.get_provider().build_feed_url(topic)
        upsert_feed_health_success(db_conn, auto_url)
        db_conn.commit()

        response = await client.get(f"/topics/{topic.id}")
        assert response.status_code == 200
        assert "status-healthy" in response.text
        assert "Healthy" in response.text

    async def test_topic_detail_auto_mode_gray_when_no_health(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Auto-mode topic detail shows gray dot when no health data exists."""
        topic = _make_topic(db_conn, name="Auto No Health", feed_mode=FeedMode.AUTO, feed_urls=[])

        response = await client.get(f"/topics/{topic.id}")
        assert response.status_code == 200
        assert "No health data" in response.text

    async def test_topic_detail_auto_mode_shows_source_names_and_standby(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Auto mode shows friendly source names; the non-active provider reads 'Standby', not 'Unknown'."""
        from app.scraping.routing import router as provider_router

        topic = _make_topic(db_conn, name="Auto Names", feed_mode=FeedMode.AUTO, feed_urls=[])
        active_url = provider_router.get_provider().build_feed_url(topic)
        upsert_feed_health_success(db_conn, active_url)
        db_conn.commit()

        response = await client.get(f"/topics/{topic.id}")
        assert response.status_code == 200
        # Friendly source names render for both providers (filter applied to the list).
        assert "Bing News" in response.text
        assert "Google News" in response.text
        # Active provider shows its real health.
        assert "status-healthy" in response.text
        # The never-fetched standby provider reads 'Standby' exactly once as the visible
        # badge label (anchored on the >Standby< structure, not the title= tooltip which
        # also contains the word), and the alarming visible 'Unknown' is gone.
        assert response.text.count(">Standby<") == 1
        assert "Unknown" not in response.text

    async def test_topic_detail_auto_mode_active_reads_not_yet_checked(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """A fresh auto topic with no health rows shows 'Not yet checked' for the active provider."""
        topic = _make_topic(db_conn, name="Auto Pending", feed_mode=FeedMode.AUTO, feed_urls=[])

        response = await client.get(f"/topics/{topic.id}")
        assert response.status_code == 200
        assert "Not yet checked" in response.text
        assert "Unknown" not in response.text

    async def test_topic_detail_manual_shows_source_name(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Manual mode renders the cleaned-hostname source name next to the feed."""
        url = "https://example.com/feed.xml"
        topic = _make_topic(db_conn, feed_urls=[url])
        upsert_feed_health_success(db_conn, url)
        db_conn.commit()

        response = await client.get(f"/topics/{topic.id}")
        assert response.status_code == 200
        assert "<strong>example.com</strong>" in response.text
        assert "Healthy" in response.text

    async def test_topic_detail_manual_no_health_reads_not_yet_checked(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """Manual feed with no health row reads 'Not yet checked' (gray), not 'Unknown'."""
        topic = _make_topic(db_conn, feed_urls=["https://example.com/feed.xml"])

        response = await client.get(f"/topics/{topic.id}")
        assert response.status_code == 200
        assert "Not yet checked" in response.text
        assert "status-unknown" in response.text
        assert "Unknown" not in response.text


class TestFeedSourceFragment:
    """Tests for GET /topics/{id}/feed-source (HTMX poll fragment).

    The fragment refreshes the Feed Source badges live (every 30s) without a page
    reload; these tests prove the endpoint contract and the self-re-arm loop. The
    no-reload behaviour itself is verified manually in a browser (see the plan's DoD).
    """

    async def test_fragment_re_arms(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        """The fragment response re-emits all four HTMX attrs so the poll re-arms each cycle."""
        topic = _make_topic(db_conn)
        response = await client.get(f"/topics/{topic.id}/feed-source")
        assert response.status_code == 200
        # Anchored on the self-referential hx-get target, proven from the endpoint body
        # (not the page) so a fragment that drops the trigger on the poll response fails here.
        assert f'hx-get="/topics/{topic.id}/feed-source"' in response.text
        assert 'hx-trigger="every 30s"' in response.text
        assert 'hx-target="#feed-source-area"' in response.text
        assert 'hx-swap="innerHTML"' in response.text

    async def test_fragment_is_inner_only(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        """The fragment must NOT re-emit id="feed-source-area" (else innerHTML nests it every 30s)."""
        topic = _make_topic(db_conn)
        response = await client.get(f"/topics/{topic.id}/feed-source")
        assert response.status_code == 200
        assert response.text.count('id="feed-source-area"') == 0
        assert response.text.count("hx-get=") == 1

    async def test_fragment_auto_standby(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        """Auto mode: the never-fetched non-active provider reads 'Standby' exactly once."""
        from app.scraping.routing import router as provider_router

        topic = _make_topic(db_conn, name="Auto Frag", feed_mode=FeedMode.AUTO, feed_urls=[])
        # Derive the active URL at runtime — provider_router is a process-global singleton
        # (routing.py) that other test modules mutate; never hardcode which provider is primary.
        active_url = provider_router.get_provider().build_feed_url(topic)
        upsert_feed_health_success(db_conn, active_url)
        db_conn.commit()

        response = await client.get(f"/topics/{topic.id}/feed-source")
        assert response.status_code == 200
        assert "status-healthy" in response.text
        assert response.text.count(">Standby<") == 1
        assert "Unknown" not in response.text

    async def test_fragment_manual_healthy(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        """Manual mode: a healthy feed shows the source name and Healthy badge, live from the DB."""
        url = "https://example.com/feed.xml"
        topic = _make_topic(db_conn, feed_urls=[url])
        upsert_feed_health_success(db_conn, url)
        db_conn.commit()

        response = await client.get(f"/topics/{topic.id}/feed-source")
        assert response.status_code == 200
        assert "<strong>example.com</strong>" in response.text
        assert "status-healthy" in response.text
        assert "Healthy" in response.text

    async def test_fragment_manual_degraded(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        """Manual mode: 1-2 consecutive failures render Degraded."""
        url = "https://flaky.example.com/feed.xml"
        topic = _make_topic(db_conn, feed_urls=[url])
        upsert_feed_health_success(db_conn, url)
        upsert_feed_health_failure(db_conn, url, "timeout")
        db_conn.commit()

        response = await client.get(f"/topics/{topic.id}/feed-source")
        assert response.status_code == 200
        assert "status-degraded" in response.text
        assert "Degraded" in response.text

    async def test_fragment_manual_unhealthy(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        """Manual mode: 3+ consecutive failures render Unhealthy."""
        url = "https://broken.example.com/feed.xml"
        topic = _make_topic(db_conn, feed_urls=[url])
        upsert_feed_health_failure(db_conn, url, "err1")
        upsert_feed_health_failure(db_conn, url, "err2")
        upsert_feed_health_failure(db_conn, url, "err3")
        db_conn.commit()

        response = await client.get(f"/topics/{topic.id}/feed-source")
        assert response.status_code == 200
        assert "status-error" in response.text
        assert "Unhealthy" in response.text

    async def test_failing_feed_shows_reason_and_retry_time(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """F-I5: the reason is page text, not only a tooltip; a recovered feed shows neither."""
        broken, recovered = "https://broken.example.com/feed.xml", "https://ok.example.com/feed.xml"
        topic = _make_topic(db_conn, feed_urls=[broken, recovered])
        for _ in range(3):
            upsert_feed_health_failure(db_conn, broken, "HTTP 503 <gone>")
        upsert_feed_health_failure(db_conn, recovered, "old problem")
        upsert_feed_health_success(db_conn, recovered)
        db_conn.commit()

        html = (await client.get(f"/topics/{topic.id}/feed-source")).text
        assert "<p>HTTP 503 &lt;gone&gt;</p>" in html
        assert re.search(r"Backing off \(next retry ~\d+m\)", html)
        assert "old problem" not in html

    @pytest.mark.parametrize("mode", [FeedMode.AUTO, FeedMode.EXA])
    async def test_only_manual_feeds_claim_a_backoff(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection, mode: FeedMode
    ) -> None:
        """AUG-213: AUTO and Exa sources are retried on their own rules."""
        from app.config import ExaSettings
        from app.scraping.exa import exa_search_endpoint
        from app.scraping.routing import router as provider_router

        topic = _make_topic(db_conn, feed_mode=mode, feed_urls=[])
        url = (
            exa_search_endpoint(ExaSettings())
            if mode is FeedMode.EXA
            else provider_router.get_provider().build_feed_url(topic)
        )
        for _ in range(3):
            upsert_feed_health_failure(db_conn, url, "HTTP 401")
        db_conn.commit()

        html = (await client.get(f"/topics/{topic.id}/feed-source")).text
        assert "Unhealthy" in html
        assert "<p>HTTP 401</p>" in html
        assert "Backing off" not in html

    async def test_failing_check_reason_is_in_the_callout(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        topic = _make_topic(db_conn)
        create_check_result(db_conn, CheckResult(topic_id=topic.id, stage_error="sources_failed: all feeds timed out"))
        db_conn.commit()
        assert "all feeds timed out" in (await client.get(f"/topics/{topic.id}/feed-source")).text

    async def test_fragment_manual_not_checked(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        """Manual mode: a feed with no health row reads 'Not yet checked', not 'Unknown'."""
        topic = _make_topic(db_conn, feed_urls=["https://example.com/feed.xml"])
        response = await client.get(f"/topics/{topic.id}/feed-source")
        assert response.status_code == 200
        assert "Not yet checked" in response.text
        assert "Unknown" not in response.text

    async def test_fragment_manual_empty(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        """Manual mode with no feed URLs renders the 'No feed URLs configured' branch."""
        topic = _make_topic(db_conn, name="Empty Feeds", feed_urls=[])
        response = await client.get(f"/topics/{topic.id}/feed-source")
        assert response.status_code == 200
        assert "No feed URLs configured" in response.text

    async def test_fragment_deleted_topic_stops_poll(self, client: httpx.AsyncClient) -> None:
        """A deleted/nonexistent topic returns a 200 terminal fragment that stops the poll."""
        response = await client.get("/topics/9999/feed-source")
        # 200 so HTMX swaps the fragment in rather than leaving a stale section polling forever.
        assert response.status_code == 200
        assert "no longer exists" in response.text.lower()
        # No trigger remains, so the every-30s poll stops.
        assert "hx-trigger" not in response.text


# --- Navigation tests ---


class TestNavigation:
    """Tests for Feed Health navigation link."""

    async def test_dashboard_has_feed_health_nav_link(self, client: httpx.AsyncClient) -> None:
        """Dashboard page includes the Feed Health nav link."""
        response = await client.get("/")
        assert response.status_code == 200
        assert 'href="/feeds"' in response.text
        assert "Feed Health" in response.text

    async def test_settings_page_has_feed_health_nav_link(self, client: httpx.AsyncClient) -> None:
        """Settings page includes the Feed Health nav link."""
        response = await client.get("/settings")
        assert response.status_code == 200
        assert 'href="/feeds"' in response.text
