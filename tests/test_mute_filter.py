"""Tests for the per-topic Mute Filter: title keywords dropped before storage."""

import logging
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from app.crud import create_topic, get_feed_health, get_topic_feed_validators, update_topic_config
from app.models import MUTE_TERM_MAX_CHARS, MUTE_TERMS_MAX, FeedMode, Topic
from app.scraping import FetchResult, _drop_muted, all_sources_failed, fetch_new_articles_for_topic
from app.scraping.source import FeedEntry
from tests.helpers import RssEntry, build_rss_xml


def _is_muted(title: str, *terms: str) -> bool:
    entry = FeedEntry(title=title, url="https://e.example/a", source_feed="feed", summary=" ".join(terms))
    return _drop_muted([entry], list(terms)) == []


class TestMuteMatching:
    @pytest.mark.parametrize(
        ("title", "term"),
        [
            ("Big RUMOR about the launch", "rumor"),
            ("Rumor: launch next week", "Rumor"),
            ("The leak  report is out", "leak report"),
            ("New C++ standard approved", "c++"),
            ("Episode (sponsored) today", "(sponsored)"),
            ("Strasse closed", "straße"),
            ("Deals at Amazon.com today", ".com"),
            ("Appleが新製品を発表", "apple"),
            ("【速報】新製品を発表", "速報"),
            ("삼성전자가 발표했다", "삼성전자"),
            ("新型iPhoneの噂まとめ", "iPhoneの噂"),
            ("Acme Widget™ review", "widget"),
            ("Acme Widget℠ Pro review", "Widget Pro"),
            ("Acme Widget review", "Widget™"),
            ("ข่าวลือเรื่องใหม่วันนี้", "เรื่องใหม่"),
            ("ข่าวiPhoneใหม่", "iphone"),
            ("ຂ່າວລືເລື່ອງໃໝ່ມື້ນີ້", "ເລື່ອງໃໝ່"),
            ("ព័ត៌មានថ្មីថ្ងៃនេះ", "ថ្មី"),
            ("ယနေ့သတင်းအသစ်များ", "သတင်း"),
        ],
    )
    def test_matches(self, title: str, term: str) -> None:
        assert _is_muted(title, term)

    @pytest.mark.parametrize(
        ("title", "term"),
        [
            ("Rumors swirl", "rumor"),
            ("Said the chairman", "ai"),
            ("Version 1x5 released", "1.5"),
            ("Anything at all", ".*"),
            ("A report on the leak", "leak report"),
            ("新製品を発表", "速報"),
            ("Anything at all", "™"),
        ],
    )
    def test_does_not_match(self, title: str, term: str) -> None:
        assert not _is_muted(title, term)

    def test_no_terms_mutes_nothing(self) -> None:
        assert not _is_muted("Anything")

    def test_a_hostile_term_list_stays_linear(self) -> None:
        terms = [("a" * i + "(a+)+$").ljust(MUTE_TERM_MAX_CHARS, "a") for i in range(MUTE_TERMS_MAX)]
        started = time.process_time()
        assert not _is_muted("a" * 100_000 + "!", *terms)
        assert time.process_time() - started < 5


class _Feed:
    """A conditional-GET-aware feed that counts article page requests."""

    URL = "https://muted.example/feed.xml"

    def __init__(self, titles: list[str], *, conditional: bool = True) -> None:
        self.titles = titles
        self.conditional = conditional
        self.statuses: list[int] = []
        self.pages: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if "feed.xml" not in str(request.url):
            title = request.url.path.strip("/")
            self.pages.append(title)
            return httpx.Response(200, text=f"<html><body><article><p>{title} body text.</p></article></body></html>")
        if self.conditional and request.headers.get("if-none-match") == 'W/"v1"':
            self.statuses.append(304)
            return httpx.Response(304)
        self.statuses.append(200)
        items = [RssEntry(title=t, link=f"https://muted.example/{t.replace(' ', '-')}", summary=t) for t in self.titles]
        return httpx.Response(200, text=build_rss_xml(items), headers={"ETag": 'W/"v1"'} if self.conditional else {})


class TestMuteInPipeline:
    def _topic(self, conn: sqlite3.Connection, *terms: str) -> Topic:
        topic = create_topic(
            conn,
            Topic(
                name="Muted",
                description="d",
                feed_mode=FeedMode.MANUAL,
                feed_urls=[_Feed.URL],
                mute_terms=list(terms),
            ),
        )
        conn.commit()
        return topic

    async def _fetch(
        self, feed: _Feed, topic: Topic, db_path: Path, *, check: bool = True, cap: int = 10
    ) -> FetchResult:
        original_init = httpx.AsyncClient.__init__

        def patched_init(self_client, **kwargs):
            kwargs["transport"] = httpx.MockTransport(feed)
            original_init(self_client, **kwargs)

        with patch.object(httpx.AsyncClient, "__init__", patched_init):
            return await fetch_new_articles_for_topic(
                topic,
                db_path=db_path,
                max_articles=cap,
                published_after=datetime.now(UTC) - timedelta(days=2) if check else None,
            )

    @pytest.mark.parametrize("check", [True, False], ids=["check", "init"])
    async def test_a_muted_entry_is_neither_fetched_nor_stored(
        self, db_conn: sqlite3.Connection, db_path: Path, caplog: pytest.LogCaptureFixture, check: bool
    ) -> None:
        feed = _Feed(["secret rumor", "launch"])
        with caplog.at_level(logging.INFO, logger="app.scraping"):
            result = await self._fetch(feed, self._topic(db_conn, "rumor"), db_path, check=check)

        assert [a.title for a in result.articles] == ["launch"]
        assert feed.pages == ["launch"]
        muted_lines = [r.getMessage() for r in caplog.records if "muted" in r.getMessage()]
        assert len(muted_lines) == 1
        assert "1" in muted_lines[0] and "secret" not in muted_lines[0]

    async def test_a_recurring_muted_entry_never_costs_a_page_fetch(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        feed = _Feed(["rumor"], conditional=False)
        topic = self._topic(db_conn, "rumor")
        for _ in range(3):
            assert (await self._fetch(feed, topic, db_path)).articles == []
        assert feed.statuses == [200, 200, 200]
        assert feed.pages == []

    async def test_an_all_muted_feed_stays_healthy_and_conditional(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        feed = _Feed(["rumor", "another rumor"])
        topic = self._topic(db_conn, "rumor")
        result = await self._fetch(feed, topic, db_path)

        assert (result.feeds_total, result.feeds_failed, result.total_feed_entries) == (1, 0, 2)
        assert not all_sources_failed(result.feeds_total, result.feeds_failed)
        health = get_feed_health(db_conn, _Feed.URL)
        assert health is not None and health.consecutive_failures == 0 and health.last_success_at is not None
        assert topic.id is not None
        assert get_topic_feed_validators(db_conn, topic.id, _Feed.URL)[0] == 'W/"v1"'

        await self._fetch(feed, topic, db_path)
        assert feed.statuses == [200, 304]

    async def test_changing_the_terms_reconsiders_entries_the_old_ones_muted(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        feed = _Feed(["rumor", "launch"])
        topic = self._topic(db_conn, "rumor")
        await self._fetch(feed, topic, db_path)

        topic.description = "An edit that leaves the terms alone"
        update_topic_config(db_conn, topic)
        db_conn.commit()
        await self._fetch(feed, topic, db_path)
        assert feed.statuses == [200, 304]

        topic.mute_terms = []
        update_topic_config(db_conn, topic)
        db_conn.commit()
        assert [a.title for a in (await self._fetch(feed, topic, db_path)).articles] == ["rumor"]
        assert feed.statuses == [200, 304, 200]

    async def test_muted_entries_take_no_article_slot_and_do_not_mark_the_feed_unfinished(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        feed = _Feed(["rumor one", "rumor two", "launch"])
        topic = self._topic(db_conn, "rumor")
        assert [a.title for a in (await self._fetch(feed, topic, db_path, cap=1)).articles] == ["launch"]
        await self._fetch(feed, topic, db_path, cap=1)
        assert feed.statuses == [200, 304]

    async def test_the_cap_still_withholds_validators_when_unmuted_entries_remain(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        feed = _Feed(["rumor", "one", "two"])
        topic = self._topic(db_conn, "rumor")
        seen = [a.title for _ in range(3) for a in (await self._fetch(feed, topic, db_path, cap=1)).articles]
        assert sorted(seen) == ["one", "two"]
        assert feed.statuses == [200, 200, 304]
