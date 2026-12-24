"""Digest Mode: one message a day or a week for everything a topic found.

A check on a daily or weekly topic records its finding as ``digest_queued`` and
creates no notification intent. This module decides when a queue is due and turns
it into ordinary delivery intents; the retry drain sends them like any other.

There is no "last sent" state beyond the delivery ledger. A queue is due when it
holds a finding from before the latest 08:00 and no digest was created since, so a
digest missed during downtime goes out on the first drain afterwards, and a check
that was still running at 08:00 does not cause a second message minutes after the
first. A finding leaves the queue in the commit that creates its message.
"""

import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.analysis.llm import NoveltyResult
from app.config import Settings
from app.crud import create_digest, digest_created_since, list_digest_queue_findings, list_digest_queues
from app.database import get_db
from app.models import NotificationKind, NotifyFrequency, PendingNotification, Topic, to_db_utc
from app.notifications import format_digest, route_targets

logger = logging.getLogger(__name__)

DIGEST_HOUR = 8


def digest_boundary(frequency: NotifyFrequency, now: datetime) -> datetime:
    """The latest 08:00 at or before ``now``; for a weekly topic, the latest Monday 08:00.

    08:00 is wall time in the process's local timezone. The arithmetic is done on
    naive local time and converted back at the end, so the boundary on the far side
    of a clock change gets the offset that applied then.
    """
    local = now.astimezone().replace(tzinfo=None)
    boundary = local.replace(hour=DIGEST_HOUR, minute=0, second=0, microsecond=0)
    if frequency is NotifyFrequency.WEEKLY:
        boundary -= timedelta(days=boundary.weekday())
    if boundary > local:
        boundary -= timedelta(days=7 if frequency is NotifyFrequency.WEEKLY else 1)
    return boundary.astimezone(UTC)


def digest_targets(topic: Topic, settings: Settings, max_importance: int) -> list[str]:
    """The notification URLs that receive this topic's digest.

    ``max_importance`` is the highest importance among the findings it covers: a
    digest is one message, so it goes wherever its most important finding would.
    """
    return route_targets(settings.notifications.urls, topic.notify_rules, max_importance)


def send_due_digests(settings: Settings, db_path: Path | None = None, *, now: datetime | None = None) -> None:
    """Turn every due digest queue into delivery intents.

    Runs right before the notification drain, which does the sending. A topic set
    back to instant is due at once, whatever is in its queue.
    """
    moment = now or datetime.now(UTC)
    with get_db(db_path) as conn:
        for topic, oldest in list_digest_queues(conn):
            boundary = None
            if topic.notify_frequency is not NotifyFrequency.INSTANT:
                boundary = to_db_utc(digest_boundary(topic.notify_frequency, moment))
                if oldest > boundary:
                    continue
            try:
                _queue_digest(conn, topic, settings, moment, boundary)
            except Exception:
                # One topic's unreadable row must not hold up the other digests, nor
                # the delivery retries that run after this.
                conn.rollback()
                logger.warning("Could not create the digest for topic '%s'", topic.name, exc_info=True)


def _queue_digest(
    conn: sqlite3.Connection, topic: Topic, settings: Settings, moment: datetime, boundary: str | None
) -> None:
    """Commit one topic's digest: its intents, and its findings leaving the queue.

    The queue is read again under the write lock, because another process (a CLI
    check-all beside the server) may have sent it since the listing. ``boundary`` is
    the 08:00 this digest is for, or None for a topic that no longer waits for one.
    """
    if topic.id is None:
        raise ValueError("Topic must have an ID")
    conn.execute("BEGIN IMMEDIATE")
    if boundary is not None and digest_created_since(conn, topic.id, boundary):
        conn.rollback()
        return
    findings = [
        (check, NoveltyResult.model_validate_json(check.llm_response or ""))
        for check in list_digest_queue_findings(conn, topic.id)
    ]
    urls = digest_targets(topic, settings, max(novelty.importance for _, novelty in findings)) if findings else []
    if not urls:
        # Nothing left to send, or no channel to send it to. In the second case the
        # findings wait for one rather than being recorded as sent to nobody.
        conn.rollback()
        return
    title, body = format_digest(
        topic.name,
        [(check.checked_at, novelty) for check, novelty in findings],
        settings.topic_url(topic.id),
    )
    create_digest(
        conn,
        [
            PendingNotification(
                topic_id=topic.id, title=title, body=body, url=url, kind=NotificationKind.DIGEST, created_at=moment
            )
            for url in urls
        ],
        [check.id for check, _ in findings if check.id is not None],
    )
    conn.commit()
    logger.info("Digest for topic '%s': %d finding(s) to %d target(s)", topic.name, len(findings), len(urls))
