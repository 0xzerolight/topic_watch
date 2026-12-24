"""A check's stored delivery columns follow its delivery intents."""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.checker import deliver_notification_intents, retry_pending_notifications
from app.config import LLMSettings, NotificationSettings, Settings
from app.crud import (
    claim_heartbeat_alert,
    clear_heartbeat_alert,
    create_check_result,
    create_notification_intents,
    create_topic,
    create_webhook_intents,
    delete_old_delivery_intents,
    get_check_result,
    list_sent_heartbeat_alert_targets,
    list_sent_heartbeat_alert_webhooks,
    refresh_check_delivery,
)
from app.models import (
    CheckResult,
    DeliveryStatus,
    NotificationDelivery,
    NotificationKind,
    NotifyDisposition,
    PendingNotification,
    PendingWebhook,
    Topic,
    TopicStatus,
    to_db_utc,
)
from app.webhooks import WebhookOutcome, deliver_webhook_intents, retry_pending_webhooks

SETTINGS = Settings(
    llm=LLMSettings(model="openai/gpt-4o-mini", api_key="test-key"),
    notifications=NotificationSettings(urls=["json://a.example"]),
)
TARGETS = {"json://a.example", "https://h.example/hook"}


@pytest.fixture
def check(db_conn: sqlite3.Connection) -> CheckResult:
    topic = create_topic(db_conn, Topic(name="T", description="d", status=TopicStatus.READY))
    assert topic.id is not None
    created = create_check_result(
        db_conn, CheckResult(topic_id=topic.id, has_new_info=True, notify_disposition=NotifyDisposition.PENDING)
    )
    db_conn.commit()
    return created


def _notification(check: CheckResult, url: str = "json://a.example", **overrides) -> PendingNotification:
    fields = {"topic_id": check.topic_id, "check_result_id": check.id, "title": "T", "body": "B", "url": url}
    return PendingNotification(**(fields | overrides))


def _webhook(check: CheckResult, **overrides) -> PendingWebhook:
    fields = {"topic_id": check.topic_id, "check_result_id": check.id, "url": "https://h.example/hook", "payload": {}}
    return PendingWebhook(**(fields | overrides))


def _stored(conn: sqlite3.Connection, check: CheckResult) -> CheckResult:
    assert check.id is not None
    stored = get_check_result(conn, check.id)
    assert stored is not None
    return stored


def _sends(*outcomes: NotificationDelivery) -> AsyncMock:
    return AsyncMock(side_effect=list(outcomes))


FAILED = NotificationDelivery(url="json://a.example", ok=False, error="down")
SENT = NotificationDelivery(url="json://a.example", ok=True)


async def test_a_retry_that_lands_later_clears_the_recorded_failure(
    db_conn: sqlite3.Connection, db_path: Path, check: CheckResult
) -> None:
    intents = [_notification(check)]
    create_notification_intents(db_conn, intents)
    db_conn.commit()

    with patch("app.checker.send_single_notification", _sends(FAILED, SENT)):
        await deliver_notification_intents(intents, SETTINGS, db_path)
        after_failure = _stored(db_conn, check)
        db_conn.execute("UPDATE pending_notifications SET next_attempt_at = NULL")
        db_conn.commit()
        await retry_pending_notifications(settings=SETTINGS, db_path=db_path)

    assert after_failure.notification_sent is False
    assert after_failure.notification_error == "json://a.example: down"
    assert after_failure.notify_disposition == NotifyDisposition.PENDING
    stored = _stored(db_conn, check)
    assert (stored.notification_sent, stored.notification_error) == (True, None)
    assert stored.notify_disposition == NotifyDisposition.SENT


async def test_a_webhook_only_setup_is_recorded_as_sent(
    db_conn: sqlite3.Connection, db_path: Path, check: CheckResult
) -> None:
    intents = [_webhook(check)]
    create_webhook_intents(db_conn, intents)
    db_conn.commit()

    outcomes = [WebhookOutcome(ok=False, status=503, error="HTTP 503"), WebhookOutcome(ok=True, status=200)]
    with patch("app.webhooks.send_webhook", new_callable=AsyncMock, side_effect=outcomes):
        await deliver_webhook_intents(intents, SETTINGS, db_path)
        assert _stored(db_conn, check).notification_error == "https://h.example/hook: HTTP 503"
        db_conn.execute("UPDATE pending_webhooks SET next_attempt_at = NULL")
        db_conn.commit()
        await retry_pending_webhooks(settings=SETTINGS, db_path=db_path)

    stored = _stored(db_conn, check)
    assert (stored.notification_sent, stored.notification_error) == (True, None)


async def test_a_timed_out_send_says_so_until_it_is_resolved(
    db_conn: sqlite3.Connection, db_path: Path, check: CheckResult
) -> None:
    intents = [_notification(check)]
    create_notification_intents(db_conn, intents)
    db_conn.commit()
    timed_out = NotificationDelivery(url="json://a.example", ok=False, error="timed out", timed_out=True)

    with patch("app.checker.send_single_notification", _sends(timed_out)):
        await deliver_notification_intents(intents, SETTINGS, db_path)

    stored = _stored(db_conn, check)
    assert (stored.notification_sent, stored.notification_error) == (False, "json://a.example: timed out")
    assert db_conn.execute("SELECT status FROM pending_notifications").fetchone()["status"] == "sending"


def test_every_target_has_to_deliver_and_the_newest_attempt_counts(
    db_conn: sqlite3.Connection, check: CheckResult
) -> None:
    gave_up = {"status": DeliveryStatus.ABANDONED, "last_error": "down"}
    sent = {"status": DeliveryStatus.SENT}
    create_notification_intents(db_conn, [_notification(check, **gave_up)])
    create_webhook_intents(db_conn, [_webhook(check, **sent)])
    refresh_check_delivery(db_conn, check.id, TARGETS)
    assert _stored(db_conn, check).notification_sent is False

    # A manual resend inserts newer rows rather than touching the abandoned one.
    create_notification_intents(db_conn, [_notification(check, **sent)])
    refresh_check_delivery(db_conn, check.id, TARGETS)
    stored = _stored(db_conn, check)
    assert (stored.notification_sent, stored.notification_error) == (True, None)


async def test_a_resend_to_the_corrected_url_clears_the_failure_of_the_old_one(
    db_conn: sqlite3.Connection, db_path: Path, check: CheckResult
) -> None:
    gave_up = {"status": DeliveryStatus.ABANDONED, "last_error": "down"}
    create_notification_intents(db_conn, [_notification(check, "json://typo.example", **gave_up)])
    create_webhook_intents(db_conn, [_webhook(check, url="https://typo.example/hook", **gave_up)])
    resend = [_notification(check)]
    create_notification_intents(db_conn, resend)
    db_conn.commit()

    with patch("app.checker.send_single_notification", _sends(SENT)):
        await deliver_notification_intents(resend, SETTINGS, db_path)

    stored = _stored(db_conn, check)
    assert (stored.notification_sent, stored.notification_error) == (True, None)


async def test_a_webhook_resend_to_the_corrected_url_clears_the_failure_of_the_old_one(
    db_conn: sqlite3.Connection, db_path: Path, check: CheckResult
) -> None:
    gave_up = {"status": DeliveryStatus.ABANDONED, "last_error": "HTTP 404"}
    create_webhook_intents(db_conn, [_webhook(check, url="https://typo.example/hook", **gave_up)])
    resend = [_webhook(check)]
    create_webhook_intents(db_conn, resend)
    db_conn.commit()
    settings = SETTINGS.model_copy(
        update={"notifications": NotificationSettings(webhook_urls=["https://h.example/hook"])}
    )

    with patch("app.webhooks.send_webhook", new_callable=AsyncMock, return_value=WebhookOutcome(ok=True, status=200)):
        await deliver_webhook_intents(resend, settings, db_path)

    stored = _stored(db_conn, check)
    assert (stored.notification_sent, stored.notification_error) == (True, None)


def test_the_failure_of_a_removed_target_stands_while_nothing_else_was_sent(
    db_conn: sqlite3.Connection, check: CheckResult
) -> None:
    gave_up = {"status": DeliveryStatus.ABANDONED, "last_error": "down"}
    create_notification_intents(db_conn, [_notification(check, "json://typo.example", **gave_up)])
    refresh_check_delivery(db_conn, check.id, TARGETS)
    stored = _stored(db_conn, check)
    assert (stored.notification_sent, stored.notification_error) == (False, "json://typo.example: down")


def test_a_heartbeat_message_does_not_describe_the_check_that_triggered_it(
    db_conn: sqlite3.Connection, check: CheckResult
) -> None:
    heartbeat = _notification(check, kind=NotificationKind.HEARTBEAT_RECOVERY, status=DeliveryStatus.SENT)
    create_notification_intents(db_conn, [heartbeat])
    hook = _webhook(check, kind=NotificationKind.HEARTBEAT_ALERT, status=DeliveryStatus.ABANDONED)
    create_webhook_intents(db_conn, [hook])
    refresh_check_delivery(db_conn, check.id, TARGETS)
    refresh_check_delivery(db_conn, None, TARGETS)

    stored = _stored(db_conn, check)
    assert stored.notification_sent is False
    assert stored.notify_disposition == NotifyDisposition.PENDING


def test_a_stale_knowledge_marker_survives_delivery(db_conn: sqlite3.Connection, check: CheckResult) -> None:
    db_conn.execute("UPDATE check_results SET notify_disposition = 'pending_knowledge_stale'")
    create_notification_intents(db_conn, [_notification(check, status=DeliveryStatus.SENT)])
    refresh_check_delivery(db_conn, check.id, TARGETS)

    stored = _stored(db_conn, check)
    assert stored.notification_sent is True
    assert stored.notify_disposition == NotifyDisposition.PENDING_KNOWLEDGE_STALE


def test_the_live_outage_alert_outlives_ledger_retention(db_conn: sqlite3.Connection, check: CheckResult) -> None:
    """The recovery notice is addressed from that row, however long the outage lasts."""
    began = datetime.now(UTC) - timedelta(days=45)
    earlier = to_db_utc(began - timedelta(days=60))
    alert = {"kind": NotificationKind.HEARTBEAT_ALERT, "status": DeliveryStatus.SENT, "created_at": began}
    assert claim_heartbeat_alert(db_conn, check.topic_id, began)
    create_notification_intents(
        db_conn,
        [
            _notification(check, latch_value=to_db_utc(began), **alert),
            _notification(check, latch_value=earlier, **alert),
        ],
    )
    create_webhook_intents(
        db_conn,
        [_webhook(check, latch_value=to_db_utc(began), **alert), _webhook(check, latch_value=earlier, **alert)],
    )

    assert delete_old_delivery_intents(db_conn, 30) == 2
    assert list_sent_heartbeat_alert_targets(db_conn, check.topic_id, to_db_utc(began)) == {"json://a.example"}
    assert list_sent_heartbeat_alert_webhooks(db_conn, check.topic_id, to_db_utc(began)) == {"https://h.example/hook"}

    # Once the outage is over the row is ordinary history again.
    assert clear_heartbeat_alert(db_conn, check.topic_id)
    assert delete_old_delivery_intents(db_conn, 30) == 2
