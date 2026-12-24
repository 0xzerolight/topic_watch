"""Silence Heartbeat: streak evaluation and message copy."""

import sqlite3
from datetime import UTC, datetime, timedelta

from app.crud import (
    claim_heartbeat_alert,
    create_check_result,
    create_topic,
    get_heartbeat_latch_raw,
    get_topic,
)
from app.heartbeat import evaluate_heartbeat
from app.models import CheckResult, HeartbeatKind, Topic, TopicStatus


def _topic(conn: sqlite3.Connection, **overrides) -> Topic:
    base = {"name": "Fusion", "description": "desc", "status": TopicStatus.READY}
    base.update(overrides)
    topic = create_topic(conn, Topic(**base))
    conn.commit()
    return topic


def _record(
    conn: sqlite3.Connection,
    topic_id: int,
    stage_error: str | None,
    minutes_ago: int,
    disposition: str | None = None,
) -> None:
    create_check_result(
        conn,
        CheckResult(
            topic_id=topic_id,
            checked_at=datetime.now(UTC) - timedelta(minutes=minutes_ago),
            stage_error=stage_error,
            notify_disposition=disposition,
        ),
    )
    conn.commit()


def _fail_analyses(conn: sqlite3.Connection, topic_id: int, count: int, *, oldest_minutes: int = 120) -> None:
    for i in range(count):
        _record(conn, topic_id, "analysis_failed: invalid API key", oldest_minutes - i * 5, "analysis_failed")


def _fail_run(conn: sqlite3.Connection, topic_id: int, count: int, *, oldest_minutes: int = 120) -> None:
    for i in range(count):
        _record(conn, topic_id, "sources_failed: all feed source(s) failed (see logs)", oldest_minutes - i * 5)


def _latched(conn: sqlite3.Connection, topic: Topic, kind: HeartbeatKind = HeartbeatKind.SOURCES) -> Topic:
    claim_heartbeat_alert(conn, topic.id, datetime.now(UTC), kind=kind)
    conn.commit()
    return get_topic(conn, topic.id)


def _corrupt_latch(conn: sqlite3.Connection, topic_id: int, value: str = "not-a-timestamp") -> str:
    """Store a latch value no datetime parser accepts (AUG-144)."""
    conn.execute("UPDATE topics SET heartbeat_alerted_at = ? WHERE id = ?", (value, topic_id))
    conn.commit()
    return value


class TestEvaluateHeartbeat:
    def test_below_threshold_is_silent(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 2)
        assert evaluate_heartbeat(db_conn, topic, threshold=3) is None

    def test_alert_at_the_threshold(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 3)
        action = evaluate_heartbeat(db_conn, topic, threshold=3)
        assert action is not None
        assert action.kind == "alert"
        assert "Fusion" in action.title
        assert "Fusion" in action.body
        assert "at least 3 consecutive checks" in action.body
        assert "sources_failed" in action.body

    def test_alerts_on_an_outage_already_in_progress(self, db_conn: sqlite3.Connection) -> None:
        """Upgrading into, or enabling mid-outage, must still announce it once."""
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 12, oldest_minutes=300)
        action = evaluate_heartbeat(db_conn, topic, threshold=3)
        assert action is not None and action.kind == "alert"
        assert "at least 12 consecutive checks" in action.body

    def test_latched_outage_does_not_re_alert(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 8)
        assert evaluate_heartbeat(db_conn, _latched(db_conn, topic), threshold=3) is None

    def test_mixed_source_failure_kinds_count_together(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _record(db_conn, topic.id, "sources_failed: x", 30)
        _record(db_conn, topic.id, "sources_unavailable: no source attempted (2 feed(s) in backoff)", 20)
        _record(db_conn, topic.id, "scrape_failed: TimeoutError: boom", 10)
        action = evaluate_heartbeat(db_conn, topic, threshold=3)
        assert action is not None and action.kind == "alert"

    def test_healthy_check_breaks_the_streak(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 3, oldest_minutes=60)
        _record(db_conn, topic.id, None, 30)
        _fail_run(db_conn, topic.id, 2, oldest_minutes=20)
        assert evaluate_heartbeat(db_conn, topic, threshold=3) is None

    def test_analysis_failure_is_not_a_source_failure(self, db_conn: sqlite3.Connection) -> None:
        """Articles arrived, so the sources are fine — an LLM failure is not source silence."""
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 3, oldest_minutes=60)
        _record(db_conn, topic.id, "analysis_failed: timeout", 10)
        assert evaluate_heartbeat(db_conn, topic, threshold=3) is None

    def test_recovery_after_an_announced_outage(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 4)
        latched = _latched(db_conn, topic)
        _record(db_conn, topic.id, None, 1)
        action = evaluate_heartbeat(db_conn, latched, threshold=3)
        assert action is not None
        assert action.kind == "recovered"
        assert "Fusion" in action.title
        assert "recovered" in action.title.lower()

    def test_no_recovery_without_an_announced_outage(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 2)
        _record(db_conn, topic.id, None, 1)
        assert evaluate_heartbeat(db_conn, topic, threshold=3) is None

    def test_no_recovery_while_the_newest_check_still_fails(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 4)
        assert evaluate_heartbeat(db_conn, _latched(db_conn, topic), threshold=3) is None

    def test_no_checks_yet_is_silent(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        assert evaluate_heartbeat(db_conn, topic, threshold=3) is None

    def test_threshold_zero_disables_everything(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 5)
        assert evaluate_heartbeat(db_conn, topic, threshold=0) is None
        latched = _latched(db_conn, topic)
        _record(db_conn, topic.id, None, 1)
        assert evaluate_heartbeat(db_conn, latched, threshold=0) is None

    def test_threshold_one_alerts_on_the_first_failure(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _record(db_conn, topic.id, "sources_failed: x", 1)
        action = evaluate_heartbeat(db_conn, topic, threshold=1)
        assert action is not None and action.kind == "alert"

    def test_alert_body_points_at_a_shared_cause(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 3)
        action = evaluate_heartbeat(db_conn, topic, threshold=3)
        assert action is not None
        assert "several topics" in action.body


class TestAnalysisOutage:
    """An LLM that cannot read the articles is as silent as a dead source (P-I1)."""

    def test_alert_at_the_threshold(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_analyses(db_conn, topic.id, 2)
        assert evaluate_heartbeat(db_conn, topic, threshold=3) is None
        _record(db_conn, topic.id, "analysis_failed: quota exhausted", 1, "analysis_failed")
        decision = evaluate_heartbeat(db_conn, topic, threshold=3)
        assert decision is not None
        assert (decision.kind, decision.outage) == ("alert", HeartbeatKind.ANALYSIS)
        assert decision.title == "Topic Watch: Fusion (LLM analysis failing)"
        assert "Last error: analysis_failed: quota exhausted" in decision.body

    def test_checks_without_an_llm_call_neither_break_nor_extend_the_streak(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_analyses(db_conn, topic.id, 2, oldest_minutes=60)
        for minutes_ago in (40, 35, 30):
            _record(db_conn, topic.id, None, minutes_ago)
        assert evaluate_heartbeat(db_conn, topic, threshold=3) is None
        _fail_analyses(db_conn, topic.id, 1, oldest_minutes=10)
        decision = evaluate_heartbeat(db_conn, topic, threshold=3)
        assert decision is not None and "at least 3 consecutive attempts" in decision.body

    def test_a_quiet_check_is_not_a_recovery(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_analyses(db_conn, topic.id, 3)
        latched = _latched(db_conn, topic, HeartbeatKind.ANALYSIS)
        _record(db_conn, topic.id, None, 5)
        assert evaluate_heartbeat(db_conn, latched, threshold=3) is None

    def test_an_analysis_that_works_is_the_recovery(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_analyses(db_conn, topic.id, 3)
        latched = _latched(db_conn, topic, HeartbeatKind.ANALYSIS)
        _record(db_conn, topic.id, None, 5, "no_new_info")
        decision = evaluate_heartbeat(db_conn, latched, threshold=3)
        assert decision is not None and decision.kind == "recovered"
        assert decision.title == "Topic Watch: Fusion (LLM analysis recovered)"

    def test_a_source_outage_takes_the_latch_over(self, db_conn: sqlite3.Connection) -> None:
        """Otherwise an analysis alert on a quiet topic would hide a dead source for good."""
        topic = _topic(db_conn)
        _fail_analyses(db_conn, topic.id, 3)
        latched = _latched(db_conn, topic, HeartbeatKind.ANALYSIS)
        _fail_run(db_conn, topic.id, 3, oldest_minutes=20)
        decision = evaluate_heartbeat(db_conn, latched, threshold=3)
        assert decision is not None
        assert (decision.kind, decision.outage) == ("alert", HeartbeatKind.SOURCES)
        assert decision.latch_value == get_heartbeat_latch_raw(db_conn, topic.id)

    def test_an_analysis_outage_waits_for_an_announced_source_outage(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 3)
        latched = _latched(db_conn, topic)
        for minutes_ago in (15, 10, 5):
            _record(
                db_conn, topic.id, "sources_failed: x; analysis_failed: invalid key", minutes_ago, "analysis_failed"
            )
        assert evaluate_heartbeat(db_conn, latched, threshold=3) is None

    def test_a_latch_from_before_the_kind_column_is_a_source_outage(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 3)
        latched = _latched(db_conn, topic)
        db_conn.execute("UPDATE topics SET heartbeat_kind = NULL WHERE id = ?", (topic.id,))
        db_conn.commit()
        _record(db_conn, topic.id, None, 1)
        decision = evaluate_heartbeat(db_conn, latched, threshold=3)
        assert decision is not None and decision.title.endswith("(sources recovered)")


class TestDecisionIsFencedToItsHeadCheck:
    """AUG-131/AUG-258: the decision names the exact check it was computed from."""

    def test_alert_reports_the_head_check_id(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 3)
        head_id = db_conn.execute(
            "SELECT id FROM check_results WHERE topic_id = ? ORDER BY checked_at DESC, id DESC LIMIT 1",
            (topic.id,),
        ).fetchone()[0]
        decision = evaluate_heartbeat(db_conn, topic, threshold=3)
        assert decision is not None
        assert decision.head_check_id == head_id

    def test_tied_timestamps_break_by_id(self, db_conn: sqlite3.Connection) -> None:
        """Two checks at the same instant: the higher id is the head (AUG-258)."""
        topic = _topic(db_conn)
        stamp = datetime.now(UTC) - timedelta(minutes=5)
        for _ in range(3):
            create_check_result(
                db_conn,
                CheckResult(topic_id=topic.id, checked_at=stamp, stage_error="sources_failed: x"),
            )
        db_conn.commit()
        highest = db_conn.execute("SELECT MAX(id) FROM check_results WHERE topic_id = ?", (topic.id,)).fetchone()[0]
        decision = evaluate_heartbeat(db_conn, topic, threshold=3)
        assert decision is not None
        assert decision.head_check_id == highest

    def test_recovery_carries_the_latch_it_clears(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 4)
        latched = _latched(db_conn, topic)
        _record(db_conn, topic.id, None, 1)
        decision = evaluate_heartbeat(db_conn, latched, threshold=3)
        assert decision is not None and decision.kind == "recovered"
        assert decision.latch_value == get_heartbeat_latch_raw(db_conn, topic.id)


class TestMalformedLatchStaysClearable:
    """AUG-144: corrupt latch text must not wedge the topic's heartbeat."""

    def test_raw_latch_survives_hydration(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        raw = _corrupt_latch(db_conn, topic.id)
        # The model degrades the unparseable cell to None; the raw read does not.
        assert get_topic(db_conn, topic.id).heartbeat_alerted_at is None
        assert get_heartbeat_latch_raw(db_conn, topic.id) == raw

    def test_raw_latch_is_none_when_unset(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        assert get_heartbeat_latch_raw(db_conn, topic.id) is None
        assert get_heartbeat_latch_raw(db_conn, 9999) is None

    def test_corrupt_latch_does_not_re_alert(self, db_conn: sqlite3.Connection) -> None:
        """An outage is already announced, whatever the stored text says."""
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 5)
        _corrupt_latch(db_conn, topic.id)
        assert evaluate_heartbeat(db_conn, get_topic(db_conn, topic.id), threshold=3) is None

    def test_corrupt_latch_recovers(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 4)
        raw = _corrupt_latch(db_conn, topic.id)
        _record(db_conn, topic.id, None, 1)
        decision = evaluate_heartbeat(db_conn, get_topic(db_conn, topic.id), threshold=3)
        assert decision is not None and decision.kind == "recovered"
        assert decision.latch_value == raw


class TestInternalFailuresAreNeutral:
    """A crash inside our own pipeline says nothing about the sources (AUG-133)."""

    def test_internal_failure_does_not_break_an_outage_streak(self, db_conn: sqlite3.Connection) -> None:
        """The check never observed the feeds, so it neither confirms nor clears the outage."""
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 3, oldest_minutes=60)
        _record(db_conn, topic.id, "pipeline_failed: OperationalError: database is locked", 10)
        action = evaluate_heartbeat(db_conn, topic, threshold=3)
        assert action is not None
        assert action.kind == "alert"

    def test_internal_failure_does_not_claim_recovery(self, db_conn: sqlite3.Connection) -> None:
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 3, oldest_minutes=60)
        latched = _latched(db_conn, topic)
        _record(db_conn, topic.id, "pipeline_failed: OperationalError: database is locked", 10)
        assert evaluate_heartbeat(db_conn, latched, threshold=3) is None

    def test_internal_failure_never_advances_the_streak(self, db_conn: sqlite3.Connection) -> None:
        """Repeated storage failures must not be announced as failing sources."""
        topic = _topic(db_conn)
        for i in range(5):
            _record(db_conn, topic.id, "pipeline_failed: OperationalError: database is locked", 50 - i * 5)
        assert evaluate_heartbeat(db_conn, topic, threshold=3) is None


class TestHeadFenceUsesTheCanonicalOrder:
    """AUG-258: heartbeat and UI must agree on which check is the latest one."""

    def test_a_backdated_row_does_not_wedge_the_latch(self, db_conn: sqlite3.Connection) -> None:
        """A newer id with an older timestamp is not the head, so it blocks nothing."""
        topic = _topic(db_conn)
        _fail_run(db_conn, topic.id, 3, oldest_minutes=30)
        # A clock step backwards (or a restored row) writes a high id with an old
        # timestamp. Fencing on MAX(id) would refuse every future transition for
        # this topic, silently killing its heartbeat.
        create_check_result(
            db_conn,
            CheckResult(
                topic_id=topic.id,
                checked_at=datetime.now(UTC) - timedelta(days=1),
                stage_error="sources_failed: backdated",
            ),
        )
        db_conn.commit()

        decision = evaluate_heartbeat(db_conn, topic, threshold=3)
        assert decision is not None and decision.kind == "alert"
        assert (
            claim_heartbeat_alert(
                db_conn,
                topic.id,
                datetime.now(UTC),
                head_check_id=decision.head_check_id,
            )
            is True
        )
