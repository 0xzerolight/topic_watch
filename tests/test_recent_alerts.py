"""What the user was already told reaches the novelty prompt, and nothing else does."""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.analysis.llm import NoveltyResult
from app.checker import check_topic
from app.config import LLMSettings, Settings
from app.crud import create_check_result, create_topic, list_recent_alert_summaries
from app.models import Article, CheckResult, NotifyDisposition, Topic, TopicStatus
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
