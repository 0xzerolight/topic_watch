"""Digest Mode: a daily or weekly topic queues its findings and sends one message."""

import sqlite3
import time
from collections.abc import AsyncGenerator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app import crud
from app.analysis.knowledge import KnowledgeUpdatePlan
from app.analysis.llm import NoveltyResult, TokenUsage
from app.checker import check_all_topics, check_topic, deliver_notification_intents, retry_pending_notifications
from app.config import LLMSettings, NotificationSettings, Settings
from app.digest import digest_boundary, digest_targets, send_due_digests
from app.main import app
from app.models import (
    Article,
    CheckResult,
    DeliveryStatus,
    NotificationDelivery,
    NotificationKind,
    NotifyDisposition,
    NotifyFrequency,
    PendingNotification,
    PendingWebhook,
    Topic,
    TopicStatus,
)
from app.notifications import NOTIFICATION_BODY_CHAR_LIMIT, NOTIFICATION_TITLE_CHAR_LIMIT, format_digest
from app.scraping import FetchResult
from app.web.dependencies import get_db_conn, get_settings
from app.webhooks import WebhookOutcome

URLS = ["json://a.example", "json://b.example"]
HOOK = "https://h.example/hook"

# A Wednesday. The daily boundary is that morning, the weekly one Monday the 5th.
NOW = datetime(2026, 1, 7, 9, 0, tzinfo=UTC)
YESTERDAY = datetime(2026, 1, 6, 12, 0, tzinfo=UTC)
LAST_WEEK = datetime(2026, 1, 3, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _utc(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The process runs in UTC unless a test sets another zone with ``_local``."""
    with monkeypatch.context() as patched:
        patched.setenv("TZ", "UTC")
        time.tzset()
        yield
    time.tzset()


def _local(monkeypatch: pytest.MonkeyPatch, zone: str) -> None:
    monkeypatch.setenv("TZ", zone)
    time.tzset()


def _settings(urls: list[str] | None = None, webhooks: list[str] | None = None) -> Settings:
    return Settings(
        llm=LLMSettings(model="openai/gpt-4o-mini", api_key="test-key"),
        notifications=NotificationSettings(urls=URLS if urls is None else urls, webhook_urls=webhooks or []),
        silence_heartbeat_checks=0,
    )


def _topic(conn: sqlite3.Connection, name: str = "Chips", **fields: object) -> Topic:
    defaults: dict = {
        "description": "d",
        "feed_urls": ["https://example.com/feed.xml"],
        "status": TopicStatus.READY,
        "notify_frequency": NotifyFrequency.DAILY,
    }
    topic = crud.create_topic(conn, Topic(name=name, **(defaults | fields)))
    conn.commit()
    return topic


def _novelty(summary: str | None = "Prices rise", **fields: object) -> NoveltyResult:
    defaults: dict = {
        "source_urls": ["https://news.example/a", "https://news.example/b"],
        "confidence": 0.9,
        "relevance": 0.9,
        "importance": 3,
    }
    return NoveltyResult(has_new_info=True, summary=summary, **(defaults | fields))


def _queue(conn: sqlite3.Connection, topic: Topic, checked_at: datetime = YESTERDAY, **novelty: object) -> int:
    assert topic.id is not None
    created = crud.create_check_result(
        conn,
        CheckResult(
            topic_id=topic.id,
            checked_at=checked_at,
            has_new_info=True,
            llm_response=_novelty(**novelty).model_dump_json(),  # type: ignore[arg-type]
            notify_disposition=NotifyDisposition.DIGEST_QUEUED,
        ),
    )
    conn.commit()
    assert created.id is not None
    return created.id


def _check(conn: sqlite3.Connection, check_id: int) -> CheckResult:
    stored = crud.get_check_result(conn, check_id)
    assert stored is not None
    return stored


def _digests(conn: sqlite3.Connection) -> list[PendingNotification]:
    rows = conn.execute("SELECT * FROM pending_notifications WHERE kind = 'digest' ORDER BY id").fetchall()
    return [PendingNotification.from_row(row) for row in rows]


def _send(*, ok: bool = True) -> AsyncMock:
    async def _one(title: str, body: str, url: str, timeout_s: float) -> NotificationDelivery:
        return NotificationDelivery(url=url, ok=ok, error=None if ok else "down")

    return AsyncMock(side_effect=_one)


class TestBoundary:
    @pytest.mark.parametrize(
        ("now", "daily", "weekly"),
        [
            # Wednesday, after and before 08:00.
            (datetime(2026, 1, 7, 8, 0), datetime(2026, 1, 7, 8, 0), datetime(2026, 1, 5, 8, 0)),
            (datetime(2026, 1, 7, 7, 59), datetime(2026, 1, 6, 8, 0), datetime(2026, 1, 5, 8, 0)),
            # Monday, after and before 08:00.
            (datetime(2026, 1, 5, 8, 0), datetime(2026, 1, 5, 8, 0), datetime(2026, 1, 5, 8, 0)),
            (datetime(2026, 1, 5, 7, 59), datetime(2026, 1, 4, 8, 0), datetime(2025, 12, 29, 8, 0)),
        ],
    )
    def test_is_the_latest_eight_oclock(self, now: datetime, daily: datetime, weekly: datetime) -> None:
        aware = now.replace(tzinfo=UTC)
        assert digest_boundary(NotifyFrequency.DAILY, aware) == daily.replace(tzinfo=UTC)
        assert digest_boundary(NotifyFrequency.WEEKLY, aware) == weekly.replace(tzinfo=UTC)

    def test_uses_the_process_timezone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _local(monkeypatch, "America/New_York")
        # 12:30 UTC is 07:30 in New York: this morning's digest is not due yet.
        assert digest_boundary(NotifyFrequency.DAILY, datetime(2026, 1, 7, 12, 30, tzinfo=UTC)) == datetime(
            2026, 1, 6, 13, 0, tzinfo=UTC
        )
        # Monday evening in New York is already Tuesday in UTC.
        assert digest_boundary(NotifyFrequency.WEEKLY, datetime(2026, 1, 6, 1, 0, tzinfo=UTC)) == datetime(
            2026, 1, 5, 13, 0, tzinfo=UTC
        )

    def test_keeps_eight_oclock_across_a_clock_change(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The clocks went forward on Sunday the 29th; the boundary before it is in the old offset."""
        _local(monkeypatch, "Europe/Berlin")
        sunday_early = datetime(2026, 3, 29, 5, 0, tzinfo=UTC)  # 07:00 summer time
        assert digest_boundary(NotifyFrequency.DAILY, sunday_early) == datetime(2026, 3, 28, 7, 0, tzinfo=UTC)
        assert digest_boundary(NotifyFrequency.DAILY, sunday_early + timedelta(hours=1)) == datetime(
            2026, 3, 29, 6, 0, tzinfo=UTC
        )


class TestCheck:
    """What C3 records for a finding on a digest topic."""

    async def _run(
        self,
        db_path: Path,
        topic: Topic,
        settings: Settings,
        *,
        articles: list[Article] | None = None,
        merge_fails: bool = False,
        importance: int = 3,
    ) -> tuple[CheckResult, AsyncMock, AsyncMock]:
        send = _send()
        webhook = AsyncMock(return_value=WebhookOutcome(ok=True, status=200))
        plan = KnowledgeUpdatePlan(
            summary_text="state", token_count=0, usage=TokenUsage(prompt_tokens=0, completion_tokens=0)
        )
        merge: dict = {"side_effect": RuntimeError("boom")} if merge_fails else {"return_value": plan}
        fetched = articles or []
        with (
            patch(
                "app.checker.fetch_new_articles_for_topic",
                new_callable=AsyncMock,
                return_value=FetchResult(articles=fetched, total_feed_entries=len(fetched), feeds_total=1),
            ),
            patch("app.checker.analyze_articles", new_callable=AsyncMock, return_value=_novelty(importance=importance)),
            patch("app.checker.prepare_knowledge_update", new_callable=AsyncMock, **merge),
            patch("app.checker.send_single_notification", send),
            patch("app.webhooks.send_webhook", webhook),
        ):
            return await check_topic(topic, settings, db_path=db_path), send, webhook

    def _article(self, conn: sqlite3.Connection, topic: Topic) -> Article:
        assert topic.id is not None
        article = crud.create_article(
            conn,
            Article(topic_id=topic.id, title="A", url="https://news.example/a", content_hash="a", source_feed="f"),
        )
        conn.commit()
        return article

    async def test_queues_the_finding_and_sends_no_notification(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        topic = _topic(db_conn)
        result, send, _ = await self._run(db_path, topic, _settings(), articles=[self._article(db_conn, topic)])

        send.assert_not_awaited()
        assert result.id is not None
        stored = _check(db_conn, result.id)
        assert stored.notify_disposition == NotifyDisposition.DIGEST_QUEUED
        assert stored.notification_sent is False
        assert db_conn.execute("SELECT COUNT(*) FROM pending_notifications").fetchone()[0] == 0

    async def test_webhooks_stay_instant_and_do_not_mark_the_finding_sent(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        topic = _topic(db_conn)
        article = self._article(db_conn, topic)
        result, _, webhook = await self._run(db_path, topic, _settings(webhooks=[HOOK]), articles=[article])

        webhook.assert_awaited_once()
        assert result.id is not None
        stored = _check(db_conn, result.id)
        assert stored.notify_disposition == NotifyDisposition.DIGEST_QUEUED
        assert stored.notification_sent is False

        # Once the digest has gone out too, every channel has delivered.
        send_due_digests(_settings(webhooks=[HOOK]), db_path, now=datetime.now(UTC) + timedelta(days=1))
        with patch("app.checker.send_single_notification", _send()):
            await retry_pending_notifications(settings=_settings(webhooks=[HOOK]), db_path=db_path)
        assert _check(db_conn, result.id).notification_sent is True

    async def test_a_webhook_only_setup_has_nothing_to_queue(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        topic = _topic(db_conn)
        settings = _settings(urls=[], webhooks=[HOOK])
        result, _, _ = await self._run(db_path, topic, settings, articles=[self._article(db_conn, topic)])
        assert (result.notify_disposition, result.notification_sent) == (NotifyDisposition.SENT, True)

    async def test_a_muted_finding_is_not_queued(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        topic = _topic(db_conn, importance_threshold=5)
        result, _, _ = await self._run(db_path, topic, _settings(), articles=[self._article(db_conn, topic)])
        assert result.notify_disposition == NotifyDisposition.SUPPRESSED_IMPORTANCE

    async def test_an_instant_topic_is_unchanged(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        topic = _topic(db_conn, notify_frequency=NotifyFrequency.INSTANT)
        result, send, _ = await self._run(db_path, topic, _settings(), articles=[self._article(db_conn, topic)])
        assert send.await_count == len(URLS)
        assert result.notify_disposition == NotifyDisposition.SENT

    async def test_a_finding_is_queued_once_while_its_merge_retries(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        topic = _topic(db_conn)
        article = self._article(db_conn, topic)
        first, _, _ = await self._run(db_path, topic, _settings(), articles=[article], merge_fails=True)
        assert first.notify_disposition == NotifyDisposition.DIGEST_QUEUED
        assert "knowledge_update_failed" in (first.stage_error or "")

        again, _, _ = await self._run(db_path, topic, _settings())
        assert again.notify_disposition == NotifyDisposition.ALREADY_ALERTED

        send_due_digests(_settings(), db_path, now=datetime.now(UTC) + timedelta(days=1))
        assert {digest.title for digest in _digests(db_conn)} == {"Chips: 1 update"}


class TestSendDueDigests:
    async def test_one_message_per_topic_covers_every_queued_finding(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        chips, boats = _topic(db_conn), _topic(db_conn, "Boats")
        checks = [_queue(db_conn, chips, summary="One"), _queue(db_conn, chips, summary="Two")]
        _queue(db_conn, boats, summary="Three")

        send_due_digests(_settings(), db_path, now=NOW)

        digests = _digests(db_conn)
        assert [(d.title, d.url) for d in digests] == [
            ("Chips: 2 updates", URLS[0]),
            ("Chips: 2 updates", URLS[1]),
            ("Boats: 1 update", URLS[0]),
            ("Boats: 1 update", URLS[1]),
        ]
        assert "One" in digests[0].body
        assert "Two" in digests[0].body
        assert "Three" not in digests[0].body
        assert {d.status for d in digests} == {DeliveryStatus.PENDING}
        for check_id in checks:
            stored = _check(db_conn, check_id)
            assert (stored.notify_disposition, stored.notification_sent) == (NotifyDisposition.DIGESTED, False)

        send_due_digests(_settings(), db_path, now=NOW)
        assert len(_digests(db_conn)) == 4

    async def test_waits_for_the_boundary(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        daily = _topic(db_conn)
        weekly = _topic(db_conn, "Weekly", notify_frequency=NotifyFrequency.WEEKLY)
        this_morning = datetime(2026, 1, 7, 8, 30, tzinfo=UTC)
        _queue(db_conn, daily, this_morning)
        _queue(db_conn, weekly, YESTERDAY)

        send_due_digests(_settings(), db_path, now=NOW)
        assert _digests(db_conn) == []

        # Down over the weekend: Tuesday's first drain sends what Monday 08:00 owed.
        send_due_digests(_settings(), db_path, now=datetime(2026, 1, 13, 15, 0, tzinfo=UTC))
        assert [d.title for d in _digests(db_conn)] == ["Chips: 1 update"] * 2 + ["Weekly: 1 update"] * 2

    async def test_a_check_that_straddles_the_boundary_waits_for_the_next_digest(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        """It started before 08:00 and committed after that morning's digest had gone."""
        topic = _topic(db_conn)
        _queue(db_conn, topic, summary="On time")
        just_after = datetime(2026, 1, 7, 8, 1, tzinfo=UTC)
        send_due_digests(_settings(), db_path, now=just_after)
        _queue(db_conn, topic, datetime(2026, 1, 7, 7, 59, tzinfo=UTC), summary="Straggler")

        send_due_digests(_settings(), db_path, now=just_after + timedelta(minutes=1))
        assert len(_digests(db_conn)) == 2

        send_due_digests(_settings(), db_path, now=just_after + timedelta(days=1))
        later = _digests(db_conn)[2:]
        assert len(later) == 2
        assert "Straggler" in later[0].body

        # A topic set back to instant does not wait, whatever went out that morning.
        _queue(db_conn, topic, just_after + timedelta(days=1))
        topic.notify_frequency = NotifyFrequency.INSTANT
        crud.update_topic_config(db_conn, topic)
        db_conn.commit()
        send_due_digests(_settings(), db_path, now=just_after + timedelta(days=1, minutes=1))
        assert len(_digests(db_conn)) == 6

    async def test_switching_back_to_instant_flushes_the_queue(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        topic = _topic(db_conn)
        _queue(db_conn, topic, NOW - timedelta(minutes=5))
        topic.notify_frequency = NotifyFrequency.INSTANT
        crud.update_topic_config(db_conn, topic)
        db_conn.commit()

        send_due_digests(_settings(), db_path, now=NOW)
        assert len(_digests(db_conn)) == 2

    async def test_a_paused_topic_still_sends_what_it_found(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        topic = _topic(db_conn, is_active=False)
        _queue(db_conn, topic)
        send_due_digests(_settings(), db_path, now=NOW)
        assert len(_digests(db_conn)) == 2

    async def test_a_deleted_topic_takes_its_queue_and_its_digest_with_it(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        queued, digested = _topic(db_conn), _topic(db_conn, "Boats")
        _queue(db_conn, digested)
        send_due_digests(_settings(), db_path, now=NOW)
        _queue(db_conn, queued)
        assert queued.id is not None
        assert digested.id is not None
        crud.delete_topic(db_conn, queued.id)
        crud.delete_topic(db_conn, digested.id)
        db_conn.commit()

        # Both rowids are free again, and the topic that takes one owes nothing.
        _topic(db_conn, "Replacement")
        send_due_digests(_settings(), db_path, now=NOW)
        assert _digests(db_conn) == []
        assert db_conn.execute("SELECT COUNT(*) FROM digest_findings").fetchone()[0] == 0

    async def test_keeps_the_queue_while_no_target_is_configured(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        check_id = _queue(db_conn, _topic(db_conn))
        send_due_digests(_settings(urls=[]), db_path, now=NOW)
        assert _check(db_conn, check_id).notify_disposition == NotifyDisposition.DIGEST_QUEUED

        send_due_digests(_settings(), db_path, now=NOW)
        assert len(_digests(db_conn)) == 2

    async def test_the_intents_and_the_flip_are_one_commit(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        """A failure between them must not leave a message owed for findings still queued."""
        broken, healthy = _topic(db_conn), _topic(db_conn, "Boats")
        check_id = _queue(db_conn, broken)
        _queue(db_conn, healthy)
        db_conn.execute(
            f"CREATE TRIGGER boom BEFORE UPDATE ON check_results WHEN old.id = {check_id} "
            "BEGIN SELECT RAISE(ABORT, 'boom'); END"
        )
        db_conn.commit()

        send_due_digests(_settings(), db_path, now=NOW)

        assert _check(db_conn, check_id).notify_disposition == NotifyDisposition.DIGEST_QUEUED
        # The other topic is not held up by it.
        assert {d.title for d in _digests(db_conn)} == {"Boats: 1 update"}

    async def test_the_check_cycle_sends_it(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        # Inactive, so the cycle has no due topic and only drains.
        topic = _topic(db_conn, is_active=False)
        check_id = _queue(db_conn, topic, datetime.now(UTC) - timedelta(days=2))
        send = _send()
        with patch("app.checker.send_single_notification", send):
            await check_all_topics(_settings(), db_path)
        assert send.await_count == len(URLS)
        stored = _check(db_conn, check_id)
        assert (stored.notify_disposition, stored.notification_sent) == (NotifyDisposition.DIGESTED, True)

    def test_targets_are_every_configured_url(self) -> None:
        assert digest_targets(Topic(name="T", description="d"), _settings(), 5) == URLS

    def test_targets_follow_the_topic_routing_rules(self) -> None:
        settings = _settings(["json://a.example", "phone=json://b.example"])
        topic = Topic(name="T", description="d", notify_rules={"phone": 4})
        assert digest_targets(topic, settings, 3) == ["json://a.example"]
        assert digest_targets(topic, settings, 4) == ["json://a.example", "json://b.example"]

    async def test_a_digest_is_routed_by_its_most_important_finding(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        settings = _settings(["json://a.example", "phone=json://b.example"])
        quiet = _topic(db_conn, "Quiet", notify_rules={"phone": 4})
        loud = _topic(db_conn, "Loud", notify_rules={"phone": 4})
        _queue(db_conn, quiet, importance=2)
        _queue(db_conn, loud, importance=2)
        _queue(db_conn, loud, importance=5)

        send_due_digests(settings, db_path, now=NOW)

        assert [(d.title, d.url) for d in _digests(db_conn)] == [
            ("Quiet: 1 update", "json://a.example"),
            ("Loud: 2 updates", "json://a.example"),
            ("Loud: 2 updates", "json://b.example"),
        ]

    async def test_a_digest_links_to_its_topic(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        settings = _settings().model_copy(update={"public_url": "https://tw.example"})
        topic = _topic(db_conn)
        _queue(db_conn, topic)

        send_due_digests(settings, db_path, now=NOW)

        assert _digests(db_conn)[0].body.endswith(f"\n\nhttps://tw.example/topics/{topic.id}")


class TestOutcome:
    """The findings a digest covers follow its delivery."""

    async def _digest(self, conn: sqlite3.Connection, db_path: Path, urls: list[str] = URLS[:1]) -> list[int]:
        topic = _topic(conn)
        checks = [_queue(conn, topic), _queue(conn, topic)]
        send_due_digests(_settings(urls), db_path, now=NOW)
        return checks

    async def test_an_abandoned_digest_leaves_its_findings_undelivered(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        checks = await self._digest(db_conn, db_path)
        db_conn.execute("UPDATE pending_notifications SET max_retries = 1")
        db_conn.commit()

        with patch("app.checker.send_single_notification", _send(ok=False)):
            await retry_pending_notifications(settings=_settings(), db_path=db_path)

        assert [d.status for d in _digests(db_conn)] == [DeliveryStatus.ABANDONED]
        for check_id in checks:
            stored = _check(db_conn, check_id)
            assert stored.notification_sent is False
            assert stored.notification_error == "json://a.example: down"
            assert stored.notify_disposition == NotifyDisposition.DIGESTED

    async def test_a_digest_swept_out_of_retries_is_reported_on_its_findings(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        checks = await self._digest(db_conn, db_path)
        db_conn.execute("UPDATE pending_notifications SET retry_count = max_retries")
        db_conn.commit()
        await retry_pending_notifications(settings=_settings(), db_path=db_path)
        assert [_check(db_conn, c).notification_error for c in checks] == ["json://a.example: delivery failed"] * 2

    async def test_every_target_has_to_receive_it(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        checks = await self._digest(db_conn, db_path, URLS)
        first, second = _digests(db_conn)
        with patch("app.checker.send_single_notification", _send()):
            await deliver_notification_intents([first], _settings(), db_path)
            assert _check(db_conn, checks[0]).notification_sent is False
            await deliver_notification_intents([second], _settings(), db_path)
        assert [_check(db_conn, c).notification_sent for c in checks] == [True, True]

    async def test_a_resend_after_an_abandoned_digest_clears_the_failure(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        checks = await self._digest(db_conn, db_path)
        db_conn.execute("UPDATE pending_notifications SET status = 'abandoned'")
        resend = PendingNotification(topic_id=1, check_result_id=checks[0], title="T", body="B", url=URLS[0])
        crud.create_notification_intents(db_conn, [resend])
        db_conn.commit()
        with patch("app.checker.send_single_notification", _send()):
            await deliver_notification_intents([resend], _settings(), db_path)
        assert _check(db_conn, checks[0]).notification_sent is True
        assert _check(db_conn, checks[1]).notification_sent is False

    async def test_the_outcome_outlives_the_ledger(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        checks = await self._digest(db_conn, db_path)
        with patch("app.checker.send_single_notification", _send()):
            await retry_pending_notifications(settings=_settings(), db_path=db_path)
        db_conn.execute("UPDATE pending_notifications SET created_at = '2020-01-01T00:00:00+00:00'")
        crud.delete_old_delivery_intents(db_conn, 30)
        assert db_conn.execute("SELECT COUNT(*) FROM digest_findings").fetchone()[0] == 0
        assert _check(db_conn, checks[0]).notification_sent is True


class TestQueuedFinding:
    def test_counts_as_suppressed_until_it_is_digested(self) -> None:
        assert CheckResult(topic_id=1, notify_disposition="digest_queued").notification_intended is False
        assert CheckResult(topic_id=1, notify_disposition="digested").notification_intended is True

    def test_survives_the_daily_cleanup(self, db_conn: sqlite3.Connection) -> None:
        check_id = _queue(db_conn, _topic(db_conn), datetime(2020, 1, 1, tzinfo=UTC))
        crud.clear_old_quiet_llm_responses(db_conn, 30)
        crud.delete_old_articles(db_conn, 30)
        assert _check(db_conn, check_id).llm_response is not None

    def test_a_webhook_resend_leaves_it_queued(self, db_conn: sqlite3.Connection) -> None:
        check_id = _queue(db_conn, _topic(db_conn))
        crud.create_webhook_intents(
            db_conn, [PendingWebhook(topic_id=1, check_result_id=check_id, url=HOOK, status=DeliveryStatus.SENT)]
        )
        crud.refresh_check_delivery(db_conn, check_id, {HOOK})
        stored = _check(db_conn, check_id)
        assert (stored.notify_disposition, stored.notification_sent) == (NotifyDisposition.DIGEST_QUEUED, False)

    def test_a_heartbeat_message_leaves_it_queued(self, db_conn: sqlite3.Connection) -> None:
        check_id = _queue(db_conn, _topic(db_conn))
        crud.create_notification_intents(
            db_conn,
            [
                PendingNotification(
                    topic_id=1, check_result_id=check_id, title="T", body="B", kind=NotificationKind.HEARTBEAT_ALERT
                )
            ],
        )
        assert _check(db_conn, check_id).notify_disposition == NotifyDisposition.DIGEST_QUEUED

    def test_the_queue_is_read_from_its_own_index(self, db_conn: sqlite3.Connection) -> None:
        """It is read on every minute tick, over a table that only grows."""
        statements: list[str] = []
        db_conn.set_trace_callback(statements.append)
        crud.list_digest_queues(db_conn)
        crud.list_digest_queue_findings(db_conn, 1)
        db_conn.set_trace_callback(None)
        assert len(statements) == 2
        for statement in statements:
            plan = " ".join(row["detail"] for row in db_conn.execute(f"EXPLAIN QUERY PLAN {statement}"))
            assert "idx_check_results_digest_queue" in plan


@pytest.fixture
async def client(db_conn: sqlite3.Connection) -> AsyncGenerator[httpx.AsyncClient, None]:
    token = "test-csrf-token-for-digest-tests"
    app.dependency_overrides[get_db_conn] = lambda: db_conn
    app.dependency_overrides[get_settings] = _settings
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        cookies={"csrf_token": token},
        headers={"X-CSRF-Token": token},
    ) as ac:
        yield ac


class TestWeb:
    async def test_notify_now_takes_the_finding_out_of_the_queue(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        topic = _topic(db_conn)
        check_id = _queue(db_conn, topic)
        send = _send()
        with patch("app.checker.send_single_notification", send):
            response = await client.post(f"/topics/{topic.id}/checks/{check_id}/notify")
        assert "Sent!" in response.text
        stored = _check(db_conn, check_id)
        assert (stored.notify_disposition, stored.notification_sent) == (NotifyDisposition.SENT, True)

        send_due_digests(_settings(), db_path, now=NOW)
        assert _digests(db_conn) == []

    async def test_detail_page_shows_the_frequency_and_the_queued_finding(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        topic = _topic(db_conn, notify_frequency=NotifyFrequency.WEEKLY)
        _queue(db_conn, topic)
        page = (await client.get(f"/topics/{topic.id}")).text
        assert "In digest" in page
        assert "weekly digest" in page


class TestFormatDigest:
    def test_lists_date_summary_and_first_source_by_importance(self) -> None:
        title, body = format_digest(
            "Chips",
            [
                (datetime(2026, 1, 5, 12, tzinfo=UTC), _novelty("Minor", importance=2)),
                (datetime(2026, 1, 6, 12, tzinfo=UTC), _novelty("Major", importance=5)),
                (datetime(2026, 1, 7, 12, tzinfo=UTC), _novelty("Minor, newer", importance=2, source_urls=[])),
            ],
        )
        assert title == "Chips: 3 updates"
        assert body == (
            "2026-01-06: Major\n  https://news.example/a\n\n"
            "2026-01-07: Minor, newer\n\n"
            "2026-01-05: Minor\n  https://news.example/a"
        )

    def test_dates_are_local(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _local(monkeypatch, "Asia/Tokyo")
        _, body = format_digest("T", [(datetime(2026, 1, 5, 20, tzinfo=UTC), _novelty())])
        assert body.startswith("2026-01-06: ")

    def test_long_findings_share_the_budget(self) -> None:
        findings = [(YESTERDAY, _novelty(f"Finding {n} " + "x" * 600)) for n in range(8)]
        title, body = format_digest("T" * 400, findings)
        assert len(title) == NOTIFICATION_TITLE_CHAR_LIMIT
        assert title.endswith("...: 8 updates")
        assert len(body) <= NOTIFICATION_BODY_CHAR_LIMIT
        for n in range(8):
            assert f"Finding {n} " in body
        assert body.count("https://news.example/a") == 8
        assert body.endswith("[trimmed to fit the notification channel]")

    def test_the_topic_link_closes_the_message_inside_the_budget(self) -> None:
        link = "https://tw.example/topics/7"
        findings = [(YESTERDAY, _novelty(f"Finding {n} " + "x" * 600)) for n in range(8)]
        _, body = format_digest("T", findings, link)
        assert body.endswith(f"[trimmed to fit the notification channel]\n\n{link}")
        assert len(body) <= NOTIFICATION_BODY_CHAR_LIMIT

    def test_a_short_finding_leaves_its_room_to_the_others(self) -> None:
        long = "y" * 1200
        _, body = format_digest("T", [(YESTERDAY, _novelty(importance=5)), (YESTERDAY, _novelty(long, importance=1))])
        assert long in body

    def test_drops_the_least_important_when_there_are_too_many(self) -> None:
        findings = [(YESTERDAY, _novelty(f"[{n}] " + "x" * 300, importance=1 + (n == 59) * 4)) for n in range(60)]
        title, body = format_digest("T", findings)
        assert title == "T: 60 updates"
        assert body.startswith("2026-01-06: [59] ")
        assert len(body) <= NOTIFICATION_BODY_CHAR_LIMIT
        assert body.endswith("[trimmed to fit the notification channel]")

    def test_a_source_too_long_to_fit_is_dropped_whole(self) -> None:
        url = "https://news.example/" + "z" * 3000
        _, body = format_digest("T", [(YESTERDAY, _novelty(source_urls=[url]))])
        assert "zzz" not in body
        assert body.startswith("2026-01-06: Prices rise\n")
        assert body.endswith("[trimmed to fit the notification channel]")
