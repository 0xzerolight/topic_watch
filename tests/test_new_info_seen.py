"""Tests for the "new info" seen/acknowledged mechanism.

The dashboard "Ready · new info" badge shows while a topic has findings nobody
opened: ``has_new_info``, a send that was intended, and ``seen_at IS NULL``.
Acknowledging a topic's detail page stamps ``seen_at`` on every finding up to the
newest check it displayed, without mutating ``has_new_info`` (which still drives
the detail-page history column and the Notify button). TW-AUD-024: the GET route
itself is query-only — ``mark_check_seen`` is called by a POST the rendered page
fires after content has loaded.

Covered here: the m020 column, the m035 backfill, the unseen count and the
``mark_check_seen`` guards. Render-path regressions live in test_web.py /
test_toggle_active.py; the dashboard-alias mapping lives in
test_models_from_row.py.
"""

import sqlite3
from datetime import UTC, datetime, timedelta

from app.crud import (
    count_unseen_findings,
    create_check_result,
    create_topic,
    get_check_result,
    get_dashboard_data,
    mark_check_seen,
)
from app.migrations.m020_check_result_seen_at import up as m020_up
from app.migrations.m035_seen_backfill import up as m035_up
from app.models import CheckResult, NotifyDisposition, Topic, TopicStatus


def _topic(conn: sqlite3.Connection, name: str = "Topic") -> Topic:
    topic = create_topic(conn, Topic(name=name, description="d", status=TopicStatus.READY))
    conn.commit()
    return topic


def _check(
    conn: sqlite3.Connection,
    topic_id: int,
    *,
    has_new_info: bool,
    checked_at: datetime,
    notify_disposition: str | None = None,
) -> CheckResult:
    result = create_check_result(
        conn,
        CheckResult(
            topic_id=topic_id,
            has_new_info=has_new_info,
            checked_at=checked_at,
            articles_found=1,
            notify_disposition=notify_disposition,
        ),
    )
    conn.commit()
    return result


class TestSeenAtMigration:
    def test_column_present_after_init(self, db_conn: sqlite3.Connection) -> None:
        cols = {row[1] for row in db_conn.execute("PRAGMA table_info(check_results)").fetchall()}
        assert "seen_at" in cols

    def test_up_is_idempotent(self, db_conn: sqlite3.Connection) -> None:
        # Re-running on an already-migrated DB must be a no-op, not an error.
        m020_up(db_conn)
        m020_up(db_conn)
        cols = {row[1] for row in db_conn.execute("PRAGMA table_info(check_results)").fetchall()}
        assert "seen_at" in cols


class TestMarkCheckSeen:
    """TW-AUD-024: keyed to an explicit check_id, not "whatever is latest now"."""

    def test_marks_the_given_check_when_it_is_latest(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        now = datetime.now(UTC)
        check = _check(db_conn, topic.id, has_new_info=True, checked_at=now)

        mark_check_seen(db_conn, topic.id, check.id)
        db_conn.commit()

        reloaded = get_check_result(db_conn, check.id)
        assert reloaded is not None
        assert reloaded.seen_at is not None
        assert reloaded.has_new_info is True

    def test_acknowledges_older_findings_but_not_newer_ones(self, db_conn: sqlite3.Connection) -> None:
        """W-B3: the badge counts every unseen finding, so the ack clears them all —
        except one that landed after the page rendered."""
        topic = _topic(db_conn)
        now = datetime.now(UTC)
        older = _check(db_conn, topic.id, has_new_info=True, checked_at=now - timedelta(hours=2))
        displayed = _check(db_conn, topic.id, has_new_info=False, checked_at=now - timedelta(hours=1))
        newer = _check(db_conn, topic.id, has_new_info=True, checked_at=now)

        mark_check_seen(db_conn, topic.id, displayed.id)
        db_conn.commit()

        assert get_check_result(db_conn, older.id).seen_at is not None
        assert get_check_result(db_conn, newer.id).seen_at is None

    def test_wrong_topic_id_is_a_noop(self, db_conn: sqlite3.Connection) -> None:
        topic_a = _topic(db_conn, "A")
        topic_b = _topic(db_conn, "B")
        check = _check(db_conn, topic_a.id, has_new_info=True, checked_at=datetime.now(UTC))

        mark_check_seen(db_conn, topic_b.id, check.id)
        db_conn.commit()

        reloaded = get_check_result(db_conn, check.id)
        assert reloaded is not None
        assert reloaded.seen_at is None

    def test_idempotent_timestamp_unchanged_on_recall(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        check = _check(db_conn, topic.id, has_new_info=True, checked_at=datetime.now(UTC))

        mark_check_seen(db_conn, topic.id, check.id)
        db_conn.commit()
        first = get_check_result(db_conn, check.id)
        assert first is not None and first.seen_at is not None

        mark_check_seen(db_conn, topic.id, check.id)
        db_conn.commit()
        second = get_check_result(db_conn, check.id)
        assert second is not None
        assert second.seen_at == first.seen_at

    def test_noop_when_no_new_info(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        check = _check(db_conn, topic.id, has_new_info=False, checked_at=datetime.now(UTC))

        mark_check_seen(db_conn, topic.id, check.id)
        db_conn.commit()

        reloaded = get_check_result(db_conn, check.id)
        assert reloaded is not None
        assert reloaded.seen_at is None


class TestUnseenCount:
    """W-B3: the badge must survive the quiet checks that follow a finding."""

    def test_quiet_check_does_not_hide_an_unseen_finding(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        now = datetime.now(UTC)
        _check(db_conn, topic.id, has_new_info=True, checked_at=now - timedelta(hours=1), notify_disposition="pending")
        _check(db_conn, topic.id, has_new_info=False, checked_at=now, notify_disposition="no_new_info")

        assert count_unseen_findings(db_conn, topic.id) == 1
        assert get_dashboard_data(db_conn)[0]["unseen_count"] == 1

    def test_only_intended_findings_count(self, db_conn: sqlite3.Connection) -> None:
        """Same gate as ``CheckResult.notification_intended``, for every disposition."""
        topic = _topic(db_conn)
        now = datetime.now(UTC)
        expected = 0
        for disposition in [None, *NotifyDisposition]:
            check = _check(
                db_conn,
                topic.id,
                has_new_info=True,
                checked_at=now,
                notify_disposition=disposition and str(disposition),
            )
            expected += check.notification_intended

        assert 0 < expected < len(NotifyDisposition) + 1
        assert count_unseen_findings(db_conn, topic.id) == expected
        assert get_dashboard_data(db_conn)[0]["unseen_count"] == expected

    def test_count_uses_the_partial_index(self, db_conn: sqlite3.Connection) -> None:
        statements: list[str] = []
        db_conn.set_trace_callback(statements.append)
        count_unseen_findings(db_conn, 1)
        db_conn.set_trace_callback(None)
        plan = db_conn.execute(f"EXPLAIN QUERY PLAN {statements[0]}").fetchall()
        assert "idx_check_results_unseen" in plan[0]["detail"]


class TestSeenBackfillMigration:
    def test_history_is_stamped_and_the_newest_check_is_not(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        quiet_topic = _topic(db_conn, "Quiet since")
        now = datetime.now(UTC)
        old = _check(db_conn, topic.id, has_new_info=True, checked_at=now - timedelta(days=30))
        old_quiet = _check(db_conn, topic.id, has_new_info=False, checked_at=now - timedelta(days=20))
        newest = _check(db_conn, topic.id, has_new_info=True, checked_at=now)
        # Its badge was already gone before the upgrade, so it must stay gone.
        superseded = _check(db_conn, quiet_topic.id, has_new_info=True, checked_at=now - timedelta(days=1))
        _check(db_conn, quiet_topic.id, has_new_info=False, checked_at=now)

        m035_up(db_conn)
        db_conn.commit()

        assert get_check_result(db_conn, old.id).seen_at is not None
        assert get_check_result(db_conn, old_quiet.id).seen_at is None
        assert get_check_result(db_conn, newest.id).seen_at is None
        assert get_check_result(db_conn, superseded.id).seen_at is not None

    def test_rerun_keeps_the_first_stamp(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        now = datetime.now(UTC)
        old = _check(db_conn, topic.id, has_new_info=True, checked_at=now - timedelta(days=30))
        _check(db_conn, topic.id, has_new_info=False, checked_at=now)

        m035_up(db_conn)
        first = get_check_result(db_conn, old.id).seen_at
        m035_up(db_conn)
        assert get_check_result(db_conn, old.id).seen_at == first
