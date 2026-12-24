"""What the user was already told reaches the novelty prompt, and nothing else does."""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.analysis.knowledge import KnowledgeUpdatePlan
from app.analysis.llm import NoveltyResult, TokenUsage
from app.checker import check_topic
from app.config import LLMSettings, NotificationSettings, Settings
from app.crud import create_article, create_check_result, create_topic, list_recent_alert_summaries
from app.models import Article, CheckResult, NotifyDisposition, NotifyFrequency, Topic, TopicStatus
from app.notifications import NotificationDelivery
from app.scraping import FetchResult

_START = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


def _topic(conn: sqlite3.Connection) -> Topic:
    topic = create_topic(conn, Topic(name="Bridge", description="d", status=TopicStatus.READY))
    conn.commit()
    return topic


def _check(conn: sqlite3.Connection, topic: Topic, day: int, summary: str | None = None, **overrides) -> None:
    fields: dict = {
        "topic_id": topic.id,
        "checked_at": _START + timedelta(days=day),
        "has_new_info": True,
        "notify_disposition": NotifyDisposition.PENDING,
        "llm_response": NoveltyResult(has_new_info=True, summary=summary, confidence=0.9).model_dump_json(),
    }
    create_check_result(conn, CheckResult(**{**fields, **overrides}))
    conn.commit()


class TestListRecentAlertSummaries:
    def test_newest_first_and_limited(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        for day in range(7):
            _check(db_conn, topic, day, f"finding {day}")

        assert list_recent_alert_summaries(db_conn, topic.id) == [
            f"2026-03-0{day + 1}: finding {day}" for day in (6, 5, 4, 3, 2)
        ]

    @pytest.mark.parametrize(
        "overrides",
        [
            {"has_new_info": False, "notify_disposition": NotifyDisposition.NO_NEW_INFO},
            {"notify_disposition": NotifyDisposition.BELOW_CONFIDENCE},
            {"notify_disposition": NotifyDisposition.SUPPRESSED_IMPORTANCE},
            {"llm_response": None},
        ],
    )
    def test_checks_that_told_the_user_nothing_are_left_out(self, db_conn: sqlite3.Connection, overrides: dict) -> None:
        topic = _topic(db_conn)
        _check(db_conn, topic, 0, "finding", **overrides)

        assert list_recent_alert_summaries(db_conn, topic.id) == []

    @pytest.mark.parametrize(
        "overrides",
        [
            {"notify_disposition": NotifyDisposition.PENDING_KNOWLEDGE_STALE},
            {"stage_error": "knowledge_update_failed: Timeout"},
            {"stage_error": "knowledge_insufficient: findings too vague to merge"},
            {"stage_error": "fetch_partial: 1 of 2 sources failed; knowledge_update_failed: Timeout"},
            {
                "notify_disposition": NotifyDisposition.DIGEST_QUEUED,
                "stage_error": "knowledge_update_failed: Timeout",
            },
            {
                "notify_disposition": NotifyDisposition.ALREADY_ALERTED,
                "stage_error": "knowledge_update_failed: Timeout",
            },
        ],
    )
    def test_alert_whose_merge_did_not_land_is_left_out(self, db_conn: sqlite3.Connection, overrides: dict) -> None:
        """Its articles are analyzed again so the baseline can absorb the finding;
        calling it already reported would end that with the baseline still wrong."""
        topic = _topic(db_conn)
        _check(db_conn, topic, 0, "landed")
        _check(db_conn, topic, 1, "not landed", **overrides)

        assert list_recent_alert_summaries(db_conn, topic.id) == ["2026-03-01: landed"]

    @pytest.mark.parametrize("disposition", [NotifyDisposition.DIGEST_QUEUED, NotifyDisposition.DIGESTED])
    def test_digest_finding_counts_as_reported(self, db_conn: sqlite3.Connection, disposition: str) -> None:
        topic = _topic(db_conn)
        _check(db_conn, topic, 0, "queued", notify_disposition=disposition)

        assert list_recent_alert_summaries(db_conn, topic.id) == ["2026-03-01: queued"]

    def test_alert_counts_once_its_retried_merge_lands(self, db_conn: sqlite3.Connection) -> None:
        """The alert went out with the failed merge; the retry that lands sends nothing
        and is the only row left to say the finding was reported."""
        topic = _topic(db_conn)
        _check(db_conn, topic, 0, "sent", notify_disposition=NotifyDisposition.PENDING_KNOWLEDGE_STALE)
        _check(db_conn, topic, 1, "sent, merged", notify_disposition=NotifyDisposition.ALREADY_ALERTED)

        assert list_recent_alert_summaries(db_conn, topic.id) == ["2026-03-02: sent, merged"]

    def test_other_topics_are_left_out(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        other = create_topic(db_conn, Topic(name="Other", description="d", status=TopicStatus.READY))
        _check(db_conn, other, 0, "other finding")

        assert list_recent_alert_summaries(db_conn, topic.id) == []


async def test_check_passes_the_date_and_the_alerts(db_conn: sqlite3.Connection, db_path: Path) -> None:
    topic = _topic(db_conn)
    _check(db_conn, topic, 0, "Bridge closed.")
    article = Article(topic_id=topic.id, title="t", url="https://example.com/a", content_hash="h", source_feed="f")

    with (
        patch(
            "app.checker.fetch_new_articles_for_topic",
            AsyncMock(return_value=FetchResult(articles=[article], total_feed_entries=1)),
        ),
        patch(
            "app.checker.analyze_articles", AsyncMock(return_value=NoveltyResult(has_new_info=False, confidence=0.5))
        ) as analyze,
    ):
        await check_topic(topic, Settings(llm=LLMSettings(api_key="k")), db_path=db_path)

    assert analyze.call_args.kwargs == {
        "today": datetime.now(UTC).date(),
        "recent_alerts": ["2026-03-01: Bridge closed."],
    }


@pytest.mark.parametrize("frequency", [NotifyFrequency.INSTANT, NotifyFrequency.DAILY])
async def test_alert_whose_merge_failed_is_not_called_reported_on_the_retry(
    db_conn: sqlite3.Connection, db_path: Path, frequency: NotifyFrequency
) -> None:
    """The retry analyzes the same articles so the knowledge can absorb the finding.
    Told "already reported", the model would call it old and the merge would never run."""
    topic = create_topic(
        db_conn, Topic(name="Bridge", description="d", status=TopicStatus.READY, notify_frequency=frequency)
    )
    article = Article(topic_id=topic.id, title="t", url="https://example.com/a", content_hash="h", source_feed="f")
    create_article(db_conn, article)
    db_conn.commit()
    settings = Settings(
        llm=LLMSettings(api_key="k"),
        notifications=NotificationSettings(urls=["json://a.example"]),
        silence_heartbeat_checks=0,
    )
    novelty = NoveltyResult(
        has_new_info=True, summary="Bridge closed.", confidence=0.9, relevance=0.9, source_urls=[article.url]
    )

    async def send(title: str, body: str, url: str, timeout_s: float) -> NotificationDelivery:
        return NotificationDelivery(url=url, ok=True)

    async def run(fresh: list[Article], **merge: object) -> tuple[CheckResult, AsyncMock, AsyncMock]:
        sender = AsyncMock(side_effect=send)
        with (
            patch(
                "app.checker.fetch_new_articles_for_topic",
                AsyncMock(return_value=FetchResult(articles=fresh, total_feed_entries=len(fresh), feeds_total=1)),
            ),
            patch("app.checker.analyze_articles", AsyncMock(return_value=novelty)) as analyze,
            patch("app.checker.prepare_knowledge_update", AsyncMock(**merge)),
            patch("app.checker.send_single_notification", sender),
        ):
            return await check_topic(topic, settings, db_path=db_path), analyze, sender

    first, _, _ = await run([article], side_effect=RuntimeError("boom"))
    assert first.notification_intended or first.notify_disposition == NotifyDisposition.DIGEST_QUEUED

    landed = KnowledgeUpdatePlan(summary_text="state", token_count=0, usage=TokenUsage(0, 0), sufficient_data=True)
    retry, analyze, sender = await run([], return_value=landed)

    assert analyze.call_args.kwargs["recent_alerts"] == []
    sender.assert_not_awaited()
    assert retry.notify_disposition == NotifyDisposition.ALREADY_ALERTED
    assert retry.stage_error is None
    assert db_conn.execute("SELECT COUNT(*) FROM knowledge_revisions").fetchone()[0] == 1
    assert list_recent_alert_summaries(db_conn, topic.id) == [f"{datetime.now(UTC).date()}: Bridge closed."]
