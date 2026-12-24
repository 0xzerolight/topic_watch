"""Tests for CheckingState async-safe check tracking and retry-drain claims."""

import asyncio
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.config import LLMSettings, Settings
from app.crud import (
    MAX_UNCONFIRMED_SENDS,
    abandon_expired_webhooks,
    apply_check_intent_outcome,
    apply_notification_outcome,
    apply_webhook_outcome,
    claim_check_intent,
    claim_new_topic_for_init,
    claim_notification_intent,
    claim_topic_for_init,
    claim_webhook_intent,
    create_check_intents,
    create_pending_notification,
    create_pending_webhook,
    create_topic,
    get_new_topics,
    get_topic,
    list_pending_webhooks,
    release_stale_check_intent_claims,
    release_stale_notification_claims,
    release_stale_webhook_claims,
)
from app.models import DELIVERY_MAX_RETRIES, CheckIntent, CheckIntentStatus, PendingNotification, Topic, TopicStatus
from app.web.state import CheckingState, _checking_state


def _make_settings(**overrides) -> Settings:
    defaults = {"llm": LLMSettings(model="openai/gpt-4o-mini", api_key="test-key-12345678")}
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture
def state() -> CheckingState:
    return CheckingState()


# --- start_check / finish_check ---


async def test_start_check_returns_token_first_time(state: CheckingState) -> None:
    token = await state.start_check(1)
    assert isinstance(token, str) and token


async def test_start_check_returns_none_when_already_checking(state: CheckingState) -> None:
    await state.start_check(1)
    assert await state.start_check(1) is None


async def test_start_check_allows_different_topics(state: CheckingState) -> None:
    assert await state.start_check(1) is not None
    assert await state.start_check(2) is not None


async def test_start_check_tokens_are_unique(state: CheckingState) -> None:
    first = await state.start_check(1)
    await state.finish_check(1, first)
    second = await state.start_check(1)
    assert first != second


async def test_is_checking_true_after_start(state: CheckingState) -> None:
    await state.start_check(42)
    assert await state.is_checking(42) is True


async def test_is_checking_false_before_start(state: CheckingState) -> None:
    assert await state.is_checking(99) is False


async def test_finish_check_releases(state: CheckingState) -> None:
    token = await state.start_check(1)
    await state.finish_check(1, token)
    assert await state.is_checking(1) is False


async def test_finish_check_allows_restart(state: CheckingState) -> None:
    token = await state.start_check(1)
    await state.finish_check(1, token)
    assert await state.start_check(1) is not None


async def test_finish_check_nonexistent_is_noop(state: CheckingState) -> None:
    # Should not raise
    await state.finish_check(999, "no-such-token")


async def test_finish_check_with_foreign_token_keeps_guard(state: CheckingState) -> None:
    """A release presenting someone else's token leaves the live owner in place."""
    await state.start_check(1)
    await state.finish_check(1, "not-the-owner")
    assert await state.is_checking(1) is True


async def test_evicted_owner_release_does_not_steal_successor_slot(state: CheckingState) -> None:
    """A-evict-B-A-release leaves B's guard held (AUG-264 ABA hole).

    A claims the slot and outlives the stale-eviction threshold; ``clear_stale``
    frees it and B takes it. When A finally releases, the id-only release used to
    drop B's guard too, admitting a third concurrent check of the same topic.
    """
    a_token = await state.start_check(7)
    state._start_times[7] = time.monotonic() - 700
    assert await state.clear_stale(600) == [7]

    b_token = await state.start_check(7)
    assert b_token is not None and b_token != a_token

    await state.finish_check(7, a_token)

    assert await state.is_checking(7) is True
    assert await state.start_check(7) is None
    # Only B can release its own slot.
    await state.finish_check(7, b_token)
    assert await state.is_checking(7) is False


# --- start_check_all / finish_check_all / is_checking_all ---


async def test_start_check_all_returns_token_first_time(state: CheckingState) -> None:
    token = state.start_check_all()
    assert isinstance(token, str) and token


async def test_start_check_all_returns_none_when_running(state: CheckingState) -> None:
    state.start_check_all()
    assert state.start_check_all() is None


async def test_is_checking_all_false_initially(state: CheckingState) -> None:
    assert await state.is_checking_all() is False


async def test_is_checking_all_true_after_start(state: CheckingState) -> None:
    state.start_check_all()
    assert await state.is_checking_all() is True


async def test_finish_check_all_resets_flag(state: CheckingState) -> None:
    token = state.start_check_all()
    state.finish_check_all(token)
    assert await state.is_checking_all() is False


async def test_finish_check_all_with_foreign_token_is_noop(state: CheckingState) -> None:
    state.start_check_all()
    state.finish_check_all("not-the-owner")
    assert await state.is_checking_all() is True


async def test_finish_check_all_allows_restart(state: CheckingState) -> None:
    token = state.start_check_all()
    state.finish_check_all(token)
    assert state.start_check_all() is not None


# --- clear_stale ---


async def test_clear_stale_removes_old_entries(state: CheckingState) -> None:
    await state.start_check(10)
    # Backdate the start time so the entry appears stale
    state._start_times[10] = time.monotonic() - 700
    cleared = await state.clear_stale(600)
    assert 10 in cleared
    assert await state.is_checking(10) is False


async def test_clear_stale_keeps_fresh_entries(state: CheckingState) -> None:
    await state.start_check(20)
    cleared = await state.clear_stale(600)
    assert 20 not in cleared
    assert await state.is_checking(20) is True


async def test_clear_stale_returns_empty_when_nothing_stale(state: CheckingState) -> None:
    await state.start_check(30)
    cleared = await state.clear_stale(600)
    assert cleared == []


async def test_clear_stale_multiple_topics(state: CheckingState) -> None:
    await state.start_check(1)
    await state.start_check(2)
    await state.start_check(3)
    # Make topics 1 and 3 stale
    state._start_times[1] = time.monotonic() - 700
    state._start_times[3] = time.monotonic() - 700
    cleared = await state.clear_stale(600)
    assert set(cleared) == {1, 3}
    assert await state.is_checking(2) is True
    assert await state.is_checking(1) is False
    assert await state.is_checking(3) is False


# --- Concurrent access ---


async def test_concurrent_start_check_only_one_wins(state: CheckingState) -> None:
    """Only one coroutine should win the start_check race."""
    results = await asyncio.gather(*[state.start_check(5) for _ in range(10)])
    assert len([r for r in results if r is not None]) == 1
    assert results.count(None) == 9


def test_concurrent_start_check_all_only_one_wins(state: CheckingState) -> None:
    """Only one caller wins the whole-cycle gate (no await between test and set)."""
    results = [state.start_check_all() for _ in range(10)]
    assert len([r for r in results if r is not None]) == 1
    assert results.count(None) == 9


async def test_concurrent_different_topics_all_win(state: CheckingState) -> None:
    """Each different topic_id should be able to start independently."""
    topic_ids = list(range(100, 110))
    results = await asyncio.gather(*[state.start_check(tid) for tid in topic_ids])
    assert all(r is not None for r in results)


async def test_state_not_corrupted_after_concurrent_finish(state: CheckingState) -> None:
    """Concurrent finish_check calls should not corrupt internal state."""
    tokens = {tid: await state.start_check(tid) for tid in range(5)}
    await asyncio.gather(*[state.finish_check(tid, tokens[tid]) for tid in range(5)])
    for tid in range(5):
        assert await state.is_checking(tid) is False
    # All entries should be startable again
    for tid in range(5):
        assert await state.start_check(tid) is not None


# --- Retry-drain atomic claim (cross-process double-delivery guard, OVH-017) ---


def _make_topic(conn: sqlite3.Connection) -> Topic:
    topic = create_topic(conn, Topic(name="Claimed", description="d", status=TopicStatus.READY))
    conn.commit()
    return topic


def test_notification_claim_succeeds_once_then_fails(db_conn: sqlite3.Connection) -> None:
    """Only the first claim of an unclaimed notification wins; a second loses."""
    topic = _make_topic(db_conn)
    n = create_pending_notification(db_conn, PendingNotification(topic_id=topic.id, title="T", body="B"))
    db_conn.commit()

    assert claim_notification_intent(db_conn, n.id, "tok", "2025-01-01T00:00:00+00:00") is True
    # Second claim of the now-claimed row loses (would have caused a double-send).
    assert claim_notification_intent(db_conn, n.id, "tok", "2025-01-01T00:00:01+00:00") is False


def test_webhook_claim_succeeds_once_then_fails(db_conn: sqlite3.Connection) -> None:
    """Only the first claim of an unclaimed webhook wins; a second loses."""
    topic = _make_topic(db_conn)
    webhook_id = create_pending_webhook(db_conn, topic.id, "https://a.com/hook", {"k": "v"})
    db_conn.commit()

    assert claim_webhook_intent(db_conn, webhook_id, "tok", "2025-01-01T00:00:00+00:00") is True
    assert claim_webhook_intent(db_conn, webhook_id, "tok", "2025-01-01T00:00:01+00:00") is False


def test_release_stale_notification_claim_rearms_row(db_conn: sqlite3.Connection) -> None:
    """A claim older than the cutoff is released so the row can be re-claimed."""
    topic = _make_topic(db_conn)
    n = create_pending_notification(db_conn, PendingNotification(topic_id=topic.id, title="T", body="B"))
    db_conn.commit()
    assert claim_notification_intent(db_conn, n.id, "tok", "2020-01-01T00:00:00+00:00") is True
    db_conn.commit()

    # A fresh claim (newer) is NOT released; an old one is.
    released = release_stale_notification_claims(db_conn, "2020-06-01T00:00:00+00:00")
    db_conn.commit()
    assert released == 1
    # Re-claimable now.
    assert claim_notification_intent(db_conn, n.id, "tok", "2025-01-01T00:00:00+00:00") is True


def test_release_stale_webhook_claim_rearms_row(db_conn: sqlite3.Connection) -> None:
    """Stale webhook claims are released; recent ones are left alone."""
    topic = _make_topic(db_conn)
    webhook_id = create_pending_webhook(db_conn, topic.id, "https://a.com/hook", {"k": "v"})
    db_conn.commit()
    assert claim_webhook_intent(db_conn, webhook_id, "tok", "2020-01-01T00:00:00+00:00") is True
    db_conn.commit()

    # Cutoff before the claim time: nothing released.
    assert release_stale_webhook_claims(db_conn, "2019-01-01T00:00:00+00:00") == 0
    # Cutoff after the claim time: released and re-claimable.
    assert release_stale_webhook_claims(db_conn, "2020-06-01T00:00:00+00:00") == 1
    db_conn.commit()
    assert claim_webhook_intent(db_conn, webhook_id, "tok", "2025-01-01T00:00:00+00:00") is True


def test_a_webhook_that_never_gets_an_outcome_is_abandoned(db_conn: sqlite3.Connection) -> None:
    """A POST that keeps taking the process down with it is not repeated for ever."""
    topic = _make_topic(db_conn)
    webhook_id = create_pending_webhook(db_conn, topic.id, "https://a.com/hook", {"k": "v"})
    claims = 0
    while claim_webhook_intent(db_conn, webhook_id, "tok", "2020-01-01T00:00:00+00:00"):
        claims += 1
        assert abandon_expired_webhooks(db_conn) == []
        release_stale_webhook_claims(db_conn, "2020-06-01T00:00:00+00:00")
        assert claims <= MAX_UNCONFIRMED_SENDS

    assert claims == MAX_UNCONFIRMED_SENDS
    assert list_pending_webhooks(db_conn) == []
    assert [item.id for item in abandon_expired_webhooks(db_conn)] == [webhook_id]
    row = db_conn.execute("SELECT status, retry_count, max_retries FROM pending_webhooks").fetchone()
    assert tuple(row) == ("abandoned", 0, DELIVERY_MAX_RETRIES)


def test_a_live_senders_claim_survives_a_forward_clock_step(db_conn: sqlite3.Connection) -> None:
    """AUG-277: a wall-clock jump must not re-arm a claim whose send is in flight.

    Re-arming it lets a second drainer send the same message again — the token
    fence stops the duplicate WRITE, but nothing un-sends the duplicate message.
    """
    from app.web.state import live_claim, live_claim_tokens

    topic = _make_topic(db_conn)
    n = create_pending_notification(db_conn, PendingNotification(topic_id=topic.id, title="T", body="B"))
    db_conn.commit()
    assert claim_notification_intent(db_conn, n.id, "live-token", "2020-01-01T00:00:00+00:00") is True
    db_conn.commit()

    with live_claim("live-token"):
        # The host clock steps a decade forward: every claim now looks stale.
        released = release_stale_notification_claims(db_conn, "2030-01-01T00:00:00+00:00", live_claim_tokens())
        db_conn.commit()
        assert released == 0
        assert claim_notification_intent(db_conn, n.id, "other", "2030-01-01T00:00:00+00:00") is False

    # Once the send returns — including the timed-out, outcome-unknown case —
    # the row is recoverable exactly as before.
    assert release_stale_notification_claims(db_conn, "2030-01-01T00:00:00+00:00", live_claim_tokens()) == 1


def test_a_live_senders_webhook_claim_survives_a_forward_clock_step(db_conn: sqlite3.Connection) -> None:
    from app.web.state import live_claim, live_claim_tokens

    topic = _make_topic(db_conn)
    webhook_id = create_pending_webhook(db_conn, topic.id, "https://a.com/hook", {"k": "v"})
    db_conn.commit()
    assert claim_webhook_intent(db_conn, webhook_id, "live-token", "2020-01-01T00:00:00+00:00") is True
    db_conn.commit()

    with live_claim("live-token"):
        assert release_stale_webhook_claims(db_conn, "2030-01-01T00:00:00+00:00", live_claim_tokens()) == 0
    assert release_stale_webhook_claims(db_conn, "2030-01-01T00:00:00+00:00", live_claim_tokens()) == 1


def test_a_dead_processs_claim_is_still_recovered(db_conn: sqlite3.Connection) -> None:
    """The wall-clock rule stays the recovery path for claims nobody holds."""
    from app.web.state import live_claim, live_claim_tokens

    topic = _make_topic(db_conn)
    mine = create_pending_notification(db_conn, PendingNotification(topic_id=topic.id, title="T", body="B"))
    theirs = create_pending_notification(db_conn, PendingNotification(topic_id=topic.id, title="T2", body="B2"))
    db_conn.commit()
    assert claim_notification_intent(db_conn, mine.id, "live-token", "2020-01-01T00:00:00+00:00") is True
    assert claim_notification_intent(db_conn, theirs.id, "gone-with-the-process", "2020-01-01T00:00:00+00:00") is True
    db_conn.commit()

    with live_claim("live-token"):
        released = release_stale_notification_claims(db_conn, "2030-01-01T00:00:00+00:00", live_claim_tokens())
    assert released == 1
    db_conn.commit()
    row = db_conn.execute("SELECT status FROM pending_notifications WHERE id = ?", (theirs.id,)).fetchone()
    assert row["status"] == "pending"


# --- check_topic per-topic guard authoritative across entry points (OVH-096) ---


@pytest.fixture
def clean_state():
    """Ensure the process-global _checking_state singleton is empty around a test."""
    _checking_state._topics.clear()
    _checking_state._start_times.clear()
    _checking_state._checking_all = None
    yield _checking_state
    _checking_state._topics.clear()
    _checking_state._start_times.clear()
    _checking_state._checking_all = None


def _patch_empty_fetch(monkeypatch):
    """Patch the scraper so check_topic returns early at 'no new articles' (no LLM)."""
    from app.scraping import FetchResult

    async def _no_articles(*args, **kwargs):
        return FetchResult(articles=[], total_feed_entries=0)

    monkeypatch.setattr("app.checker.fetch_new_articles_for_topic", _no_articles)


async def test_check_topic_skips_when_already_in_flight(
    db_conn: sqlite3.Connection, monkeypatch, clean_state, db_path: Path
) -> None:
    """A second check_topic on an already-claimed topic skips the pipeline (OVH-096)."""
    from app.checker import check_topic

    topic = create_topic(db_conn, Topic(name="Guarded", description="d", status=TopicStatus.READY))
    db_conn.commit()
    settings = _make_settings()

    fetch_spy = AsyncMock(side_effect=AssertionError("pipeline must not run while in flight"))
    monkeypatch.setattr("app.checker.fetch_new_articles_for_topic", fetch_spy)

    # Simulate an in-flight check by pre-claiming the per-topic slot.
    assert await clean_state.start_check(topic.id) is not None
    result = await check_topic(topic, settings, db_path=db_path)

    assert result.stage_error == "skipped: already in flight"
    fetch_spy.assert_not_awaited()


async def test_check_topic_acquires_and_releases_guard(
    db_conn: sqlite3.Connection, monkeypatch, clean_state, db_path: Path
) -> None:
    """check_topic claims the per-topic guard for the run and releases it after (OVH-096)."""
    from app.checker import check_topic

    topic = create_topic(db_conn, Topic(name="Solo", description="d", status=TopicStatus.READY))
    db_conn.commit()
    settings = _make_settings()
    _patch_empty_fetch(monkeypatch)

    assert await clean_state.is_checking(topic.id) is False
    await check_topic(topic, settings, db_path=db_path)
    # Released in finally -> startable again.
    assert await clean_state.is_checking(topic.id) is False
    assert await clean_state.start_check(topic.id) is not None


async def test_check_topic_guard_false_does_not_touch_state(
    db_conn: sqlite3.Connection,
    monkeypatch,
    clean_state,
    db_path: Path,
) -> None:
    """guard=False runs even when the slot is taken (caller owns the guard)."""
    from app.checker import check_topic

    topic = create_topic(db_conn, Topic(name="Owned", description="d", status=TopicStatus.READY))
    db_conn.commit()
    settings = _make_settings()
    _patch_empty_fetch(monkeypatch)

    # Caller already holds the slot; guard=False must still execute the pipeline.
    assert await clean_state.start_check(topic.id) is not None
    result = await check_topic(topic, settings, db_path=db_path, guard=False)
    assert result.stage_error != "skipped: already in flight"
    # The slot the caller owns is untouched by the inner run.
    assert await clean_state.is_checking(topic.id) is True


async def test_concurrent_check_topic_only_one_runs_pipeline(
    db_conn: sqlite3.Connection, monkeypatch, tmp_path, clean_state
) -> None:
    """Two concurrent check_topic calls on the same topic: only one runs the pipeline."""
    from app.checker import check_topic
    from app.database import get_db, init_db
    from app.scraping import FetchResult

    db_path = tmp_path / "race.db"
    init_db(db_path)
    with get_db(db_path) as seed:
        topic = create_topic(seed, Topic(name="Racer", description="d", status=TopicStatus.READY))
        seed.commit()
    settings = _make_settings()

    runs = 0

    async def _slow_fetch(*args, **kwargs):
        nonlocal runs
        runs += 1
        await asyncio.sleep(0.05)
        return FetchResult(articles=[], total_feed_entries=0)

    monkeypatch.setattr("app.checker.fetch_new_articles_for_topic", _slow_fetch)

    async def _do_check():
        return await check_topic(topic, settings, db_path=db_path)

    results = await asyncio.gather(_do_check(), _do_check())
    skipped = [r for r in results if r.stage_error == "skipped: already in flight"]
    assert runs == 1
    assert len(skipped) == 1


# --- check_all_topics whole-cycle gate shared with web check-all (OVH-034) ---


async def test_check_all_skips_when_cycle_already_in_flight(monkeypatch, clean_state) -> None:
    """A check_all_topics run while a cycle is in flight skips (OVH-034)."""
    from app.checker import check_all_topics

    settings = _make_settings()
    inner = AsyncMock(side_effect=AssertionError("cycle must not run twice"))
    monkeypatch.setattr("app.checker._check_all_topics_inner", inner)

    # Simulate a web check-all already holding the whole-cycle gate.
    assert clean_state.start_check_all() is not None
    result = await check_all_topics(settings)
    assert result == []
    inner.assert_not_awaited()


async def test_check_all_releases_gate_after_run(monkeypatch, clean_state) -> None:
    """check_all_topics releases the whole-cycle gate so the next caller proceeds."""
    from app.checker import check_all_topics

    settings = _make_settings()
    monkeypatch.setattr("app.checker._check_all_topics_inner", AsyncMock(return_value=[]))

    await check_all_topics(settings)
    assert await clean_state.is_checking_all() is False
    # Gate is free again.
    assert clean_state.start_check_all() is not None


async def test_check_all_guard_false_skips_gate(monkeypatch, clean_state) -> None:
    """guard=False runs the inner cycle even if the gate is held (caller owns it)."""
    from app.checker import check_all_topics

    settings = _make_settings()
    inner = AsyncMock(return_value=[])
    monkeypatch.setattr("app.checker._check_all_topics_inner", inner)

    assert clean_state.start_check_all() is not None
    await check_all_topics(settings, guard=False)
    inner.assert_awaited_once()


async def test_check_all_bounds_each_topic_below_the_eviction_threshold(
    db_conn: sqlite3.Connection, monkeypatch, clean_state, db_path: Path
) -> None:
    """AUG-264 residual: a topic checked inside a cycle must not outlive its own guard.

    ``clear_stale`` evicts a slot whose holder passed the callers' threshold and
    hands it to the next checker, so an unbounded per-topic hold inside check-all
    admits a second checker of the same topic — two commits, two notifications.
    """
    import app.checker as checker_mod
    from app.checker import check_all_topics

    topic = create_topic(db_conn, Topic(name="Slow", description="d", status=TopicStatus.READY))
    db_conn.commit()
    assert topic.id is not None

    started = asyncio.Event()

    async def _hang(*args, **kwargs):
        started.set()
        await asyncio.sleep(9999)

    monkeypatch.setattr(checker_mod, "check_topic", _hang)
    monkeypatch.setattr(checker_mod, "CHECK_TIMEOUT_SECONDS", 0.05)

    # The cycle returns instead of hanging: the per-topic wait_for cancels it.
    results = await asyncio.wait_for(check_all_topics(_make_settings(), db_path), timeout=5)
    assert started.is_set()
    assert len(results) == 1
    assert results[0].id is not None
    assert (results[0].stage_error or "").startswith("pipeline_failed: check timed out")
    # Recorded, so the topic waits its interval instead of coming due every minute.
    with patch("app.checker.check_topic", new_callable=AsyncMock) as mock_check:
        assert await check_all_topics(_make_settings(), db_path) == []
    mock_check.assert_not_awaited()


async def test_the_per_topic_bound_is_under_the_eviction_threshold() -> None:
    from app.checker import CHECK_TIMEOUT_SECONDS

    assert CHECK_TIMEOUT_SECONDS < 600


# --- Atomic NEW -> RESEARCHING init claim (OVH-032) ---


def test_claim_new_topic_for_init_wins_once(db_conn: sqlite3.Connection) -> None:
    """Only the first claim transitions NEW -> RESEARCHING; a second loses."""
    topic = create_topic(db_conn, Topic(name="ToInit", description="d", status=TopicStatus.NEW))
    db_conn.commit()

    assert claim_new_topic_for_init(db_conn, topic.id) is True
    # Row is now RESEARCHING, not NEW -> second claim fails.
    assert claim_new_topic_for_init(db_conn, topic.id) is False
    refreshed = get_topic(db_conn, topic.id)
    assert refreshed.status == TopicStatus.RESEARCHING


def test_claim_new_topic_for_init_noop_when_not_new(db_conn: sqlite3.Connection) -> None:
    """A topic that is not NEW (already READY) cannot be claimed for init."""
    topic = create_topic(db_conn, Topic(name="Ready", description="d", status=TopicStatus.READY))
    db_conn.commit()
    assert claim_new_topic_for_init(db_conn, topic.id) is False


def test_claim_new_topic_for_init_refuses_paused_topic(db_conn: sqlite3.Connection) -> None:
    """A paused NEW topic is never claimed for automatic initialization (AUG-140)."""
    topic = create_topic(db_conn, Topic(name="Paused", description="d", status=TopicStatus.NEW, is_active=False))
    db_conn.commit()

    assert claim_new_topic_for_init(db_conn, topic.id) is False
    assert get_topic(db_conn, topic.id).status == TopicStatus.NEW


def test_get_new_topics_excludes_paused_topics(db_conn: sqlite3.Connection) -> None:
    """The gradual-init selection skips paused topics, so no LLM/Exa spend (AUG-140)."""
    create_topic(db_conn, Topic(name="Off", description="d", status=TopicStatus.NEW, is_active=False))
    active = create_topic(db_conn, Topic(name="On", description="d", status=TopicStatus.NEW))
    db_conn.commit()

    selected = get_new_topics(db_conn, limit=10)
    assert [t.id for t in selected] == [active.id]


def test_claim_topic_for_init_requires_the_expected_status(db_conn: sqlite3.Connection) -> None:
    """The claim is a compare-and-set: a stale expectation loses (AUG-288)."""
    topic = create_topic(db_conn, Topic(name="Stale", description="d", status=TopicStatus.ERROR))
    db_conn.commit()

    # A caller that read READY before the row became ERROR must not claim it.
    assert claim_topic_for_init(db_conn, topic.id, TopicStatus.READY) is False
    assert get_topic(db_conn, topic.id).status == TopicStatus.ERROR
    # The caller that read the live status wins.
    assert claim_topic_for_init(db_conn, topic.id, TopicStatus.ERROR) is True
    assert get_topic(db_conn, topic.id).status == TopicStatus.RESEARCHING


def test_claim_topic_for_init_refuses_paused_topic(db_conn: sqlite3.Connection) -> None:
    """Pausing a topic between the read and the claim stops the init (AUG-140)."""
    topic = create_topic(db_conn, Topic(name="PausedError", description="d", status=TopicStatus.ERROR))
    db_conn.commit()
    db_conn.execute("UPDATE topics SET is_active = 0 WHERE id = ?", (topic.id,))
    db_conn.commit()

    assert claim_topic_for_init(db_conn, topic.id, TopicStatus.ERROR) is False
    assert get_topic(db_conn, topic.id).status == TopicStatus.ERROR


async def test_concurrent_reinit_claim_only_one_wins(tmp_path) -> None:
    """Two processes re-initializing the same READY topic: exactly one claims it."""
    from app.database import get_db, init_db

    db_path = tmp_path / "reinit.db"
    init_db(db_path)
    with get_db(db_path) as seed:
        topic = create_topic(seed, Topic(name="Reinit", description="d", status=TopicStatus.READY))
        seed.commit()

    def _claim() -> bool:
        with get_db(db_path) as conn:
            return claim_topic_for_init(conn, topic.id, TopicStatus.READY)

    results = await asyncio.gather(asyncio.to_thread(_claim), asyncio.to_thread(_claim))
    assert results.count(True) == 1
    assert results.count(False) == 1


async def test_concurrent_init_claim_only_one_wins(tmp_path) -> None:
    """Two connections racing claim_new_topic_for_init: exactly one wins."""
    from app.database import get_db, init_db

    db_path = tmp_path / "init.db"
    init_db(db_path)
    with get_db(db_path) as seed:
        topic = create_topic(seed, Topic(name="Race", description="d", status=TopicStatus.NEW))
        seed.commit()

    def _claim() -> bool:
        with get_db(db_path) as conn:
            return claim_new_topic_for_init(conn, topic.id)

    results = await asyncio.gather(asyncio.to_thread(_claim), asyncio.to_thread(_claim))
    assert results.count(True) == 1
    assert results.count(False) == 1


# --- Cross-entry-point race: pipeline check_topic vs JSON API (OVH-086) ---


async def test_cross_entry_point_check_topic_blocks_api_trigger(
    db_conn: sqlite3.Connection,
    monkeypatch,
    clean_state,
    db_path: Path,
) -> None:
    """The real shared ``_checking_state`` singleton dedups across entry points.

    Earlier lock tests exercised either the mutex object alone or two calls
    through the SAME entry point. This drives the genuine hazard: a slow
    ``check_topic`` (pipeline entry, e.g. a scheduler minute-tick) is in flight,
    and the JSON ``api_trigger_check`` entry point (a manual API call) hits the
    SAME topic mid-flight. Both reach ``app.web.state._checking_state``, so the
    second entry point must be deduped — here a 409 — instead of launching a
    duplicate fetch+analyze+notify that double-spends the LLM and double-notifies.
    """
    from types import SimpleNamespace

    from fastapi import HTTPException

    from app.checker import check_topic
    from app.scraping import FetchResult
    from app.web.api import api_trigger_check

    def _request_with_db(path: Path) -> SimpleNamespace:
        """Minimal stand-in for the Request the handler reads ``db_path`` from.

        ``api_trigger_check`` no longer takes a request-scoped connection
        (AUG-202); it opens short ones from ``app.state.db_path``.
        """
        return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db_path=path)))

    topic = create_topic(db_conn, Topic(name="CrossEntry", description="d", status=TopicStatus.READY))
    db_conn.commit()
    settings = _make_settings()

    in_flight = asyncio.Event()
    release = asyncio.Event()

    async def _slow_fetch(*args, **kwargs):
        # Signal that check_topic now HOLDS the per-topic guard, then block so
        # the API entry point races it mid-flight.
        in_flight.set()
        await release.wait()
        return FetchResult(articles=[], total_feed_entries=0)

    monkeypatch.setattr("app.checker.fetch_new_articles_for_topic", _slow_fetch)

    pipeline = asyncio.create_task(check_topic(topic, settings, db_path=db_path))
    try:
        await asyncio.wait_for(in_flight.wait(), timeout=1.0)
        # check_topic is mid-flight and owns the slot. The API entry point shares
        # the same singleton, so it must reject with 409 (not run the pipeline).
        with pytest.raises(HTTPException) as exc_info:
            await api_trigger_check(_request_with_db(db_path), topic.id, settings=settings)
        assert exc_info.value.status_code == 409
    finally:
        release.set()
        await pipeline

    # The pipeline run completed normally (its slot released in finally).
    result = pipeline.result()
    assert result.stage_error != "skipped: already in flight"
    assert await clean_state.is_checking(topic.id) is False


# --- Lifecycle fencing across a delete + rowid reuse (AUG-020 / TW-AUD-007) ---


def _recreate_reusing_rowid(
    conn: sqlite3.Connection, original: Topic, status: TopicStatus = TopicStatus.READY
) -> Topic:
    """Delete a topic and create a replacement that reuses its freed rowid."""
    from app.crud import delete_topic

    delete_topic(conn, original.id)
    conn.commit()
    replacement = create_topic(conn, Topic(name="Replacement", description="d", status=status))
    conn.commit()
    assert replacement.id == original.id
    assert replacement.generation != original.generation
    return replacement


def test_heartbeat_claim_refuses_a_stale_generation(db_conn: sqlite3.Connection) -> None:
    """A check holding a deleted topic cannot latch the replacement (AUG-020)."""
    from app.crud import claim_heartbeat_alert

    original = create_topic(db_conn, Topic(name="Doomed", description="d", status=TopicStatus.READY))
    db_conn.commit()
    replacement = _recreate_reusing_rowid(db_conn, original)

    won = claim_heartbeat_alert(db_conn, original.id, datetime(2026, 1, 1, tzinfo=UTC), generation=original.generation)
    db_conn.commit()

    assert won is False
    assert get_topic(db_conn, replacement.id).heartbeat_alerted_at is None


def test_heartbeat_clear_refuses_a_stale_generation(db_conn: sqlite3.Connection) -> None:
    """Nor can it clear the replacement's own outage latch (AUG-020)."""
    from app.crud import claim_heartbeat_alert, clear_heartbeat_alert

    original = create_topic(db_conn, Topic(name="Doomed", description="d", status=TopicStatus.READY))
    db_conn.commit()
    replacement = _recreate_reusing_rowid(db_conn, original)

    # The replacement has its own, live outage announced.
    assert claim_heartbeat_alert(
        db_conn, replacement.id, datetime(2026, 1, 2, tzinfo=UTC), generation=replacement.generation
    )
    db_conn.commit()

    assert clear_heartbeat_alert(db_conn, original.id, generation=original.generation) is False
    db_conn.commit()
    assert get_topic(db_conn, replacement.id).heartbeat_alerted_at is not None


def test_heartbeat_claim_refuses_a_superseded_head_check(db_conn: sqlite3.Connection) -> None:
    """A decision computed from check N does not land once check N+1 exists."""
    from app.crud import claim_heartbeat_alert, create_check_result
    from app.models import CheckResult

    topic = create_topic(db_conn, Topic(name="Streaky", description="d", status=TopicStatus.READY))
    db_conn.commit()
    first = create_check_result(db_conn, CheckResult(topic_id=topic.id))
    second = create_check_result(db_conn, CheckResult(topic_id=topic.id))
    db_conn.commit()

    stale = claim_heartbeat_alert(db_conn, topic.id, datetime(2026, 1, 1, tzinfo=UTC), head_check_id=first.id)
    db_conn.commit()
    assert stale is False

    fresh = claim_heartbeat_alert(db_conn, topic.id, datetime(2026, 1, 1, tzinfo=UTC), head_check_id=second.id)
    db_conn.commit()
    assert fresh is True


async def test_stale_check_aborts_and_leaves_the_replacement_untouched(tmp_path, monkeypatch, clean_state) -> None:
    """A check whose topic is deleted mid-flight writes nothing to its successor.

    The rowid is recycled by the next INSERT, so without the generation fence the
    stale worker files its CheckResult against — and latches the heartbeat of — a
    topic it never looked at (TW-AUD-007).
    """
    from app.checker import check_topic
    from app.crud import list_check_results
    from app.database import get_db, init_db
    from app.scraping import FetchResult

    db_path = tmp_path / "recycled.db"
    init_db(db_path)
    with get_db(db_path) as seed:
        original = create_topic(seed, Topic(name="Doomed", description="d", status=TopicStatus.READY))
        seed.commit()

    replacement_holder: dict[str, Topic] = {}

    async def _delete_and_recreate(*args, **kwargs):
        # The user deletes the topic and adds a new one while the fetch is running.
        with get_db(db_path) as conn:
            replacement_holder["topic"] = _recreate_reusing_rowid(conn, original)
        return FetchResult(articles=[], total_feed_entries=0)

    monkeypatch.setattr("app.checker.fetch_new_articles_for_topic", _delete_and_recreate)

    result = await check_topic(original, _make_settings(), db_path=db_path)

    replacement = replacement_holder["topic"]
    assert result.stage_error is not None and result.stage_error.startswith("transition_aborted:")
    with get_db(db_path) as conn:
        assert list_check_results(conn, replacement.id) == []
        assert get_topic(conn, replacement.id).heartbeat_alerted_at is None


async def test_stale_initializer_cannot_write_onto_a_rowid_reused_replacement(tmp_path, monkeypatch) -> None:
    """An initializer that outlived its topic writes nothing to its successor.

    A topic created from the UI is already RESEARCHING, so fencing the terminal
    init write to ``expected_status`` alone matched the replacement that recycled
    the deleted topic's rowid: the stale worker moved a stranger to ERROR, with
    the deleted topic's error message.
    """
    from app.checker import initialize_new_topic
    from app.database import get_db, init_db
    from app.scraping import FetchResult

    db_path = tmp_path / "stale_init.db"
    init_db(db_path)
    with get_db(db_path) as seed:
        original = create_topic(seed, Topic(name="Doomed", description="d", status=TopicStatus.RESEARCHING))
        seed.commit()
        replacement = _recreate_reusing_rowid(seed, original, status=TopicStatus.RESEARCHING)

    async def _empty(*args, **kwargs):
        return FetchResult(articles=[], total_feed_entries=0, feeds_total=1, feeds_failed=0)

    monkeypatch.setattr("app.checker.fetch_new_articles_for_topic", _empty)

    # The stale worker was started with the claim already made (web/scheduler path).
    await initialize_new_topic(original, _make_settings(), db_path=db_path, claimed=True)

    with get_db(db_path) as conn:
        survivor = get_topic(conn, replacement.id)
    assert survivor.name == "Replacement"
    assert survivor.status == TopicStatus.RESEARCHING
    assert survivor.error_message is None


async def test_replacements_own_initialization_survives_a_stale_initializer(tmp_path, monkeypatch) -> None:
    """The replacement's completed research is kept, not rolled back.

    Full consequence of the missing fence: the stale ERROR passed the status
    fence, so the replacement's own initializer then failed the same fence in
    ``_commit_init_transition`` and its whole knowledge write was rolled back.
    """
    from app.analysis.knowledge import KnowledgeUpdatePlan
    from app.checker import initialize_new_topic
    from app.crud import get_knowledge_state
    from app.database import get_db, init_db
    from app.models import Article
    from app.scraping import FetchResult

    db_path = tmp_path / "stale_init_loss.db"
    init_db(db_path)
    with get_db(db_path) as seed:
        original = create_topic(seed, Topic(name="Doomed", description="d", status=TopicStatus.RESEARCHING))
        seed.commit()
        replacement = _recreate_reusing_rowid(seed, original, status=TopicStatus.RESEARCHING)

    article = Article(
        topic_id=replacement.id,
        title="A story",
        url="https://example.com/a",
        content_hash="h1",
        raw_content="body",
        source_feed="https://example.com/feed.xml",
    )
    empty = FetchResult(articles=[], total_feed_entries=0, feeds_total=1, feeds_failed=0)
    full = FetchResult(articles=[article], total_feed_entries=1, feeds_total=1, feeds_failed=0)

    async def _fetch(*args, **kwargs):
        return full

    async def _fetch_empty(*args, **kwargs):
        # The stale worker finds nothing: every article is already stored and the
        # scraper deduplicates against stored hashes.
        return empty

    async def _prepare(*args, **kwargs):
        # While the replacement is in its LLM phase, the stale worker finishes and
        # lands its terminal write.
        monkeypatch.setattr("app.checker.fetch_new_articles_for_topic", _fetch_empty)
        await initialize_new_topic(original, _make_settings(), db_path=db_path, claimed=True)
        monkeypatch.setattr("app.checker.fetch_new_articles_for_topic", _fetch)
        return KnowledgeUpdatePlan(summary_text="Baseline for the replacement", token_count=10, sufficient_data=True)

    monkeypatch.setattr("app.checker.fetch_new_articles_for_topic", _fetch)
    monkeypatch.setattr("app.checker.prepare_initial_knowledge", _prepare)

    await initialize_new_topic(replacement, _make_settings(), db_path=db_path, claimed=True)

    with get_db(db_path) as conn:
        survivor = get_topic(conn, replacement.id)
        knowledge = get_knowledge_state(conn, replacement.id)
    assert survivor.status == TopicStatus.READY
    assert knowledge is not None and knowledge.summary_text == "Baseline for the replacement"


# --- Retry claims recheck eligibility and fence late applies (TW-AUD-006) ---


def test_exhausted_notification_cannot_be_claimed(db_conn: sqlite3.Connection) -> None:
    """A row already at max_retries is rejected by the claim, not just by the list query."""
    topic = _make_topic(db_conn)
    n = create_pending_notification(
        db_conn,
        PendingNotification(topic_id=topic.id, title="T", body="B", retry_count=3, max_retries=3),
    )
    db_conn.commit()

    assert claim_notification_intent(db_conn, n.id, "tok", "2026-01-01T00:00:00+00:00") is False


def test_exhausted_webhook_cannot_be_claimed(db_conn: sqlite3.Connection) -> None:
    """Same predicate on the webhook queue."""
    topic = _make_topic(db_conn)
    webhook_id = create_pending_webhook(db_conn, topic.id, "https://a.com/hook", {"k": "v"}, max_retries=1)
    db_conn.commit()
    db_conn.execute("UPDATE pending_webhooks SET retry_count = 1 WHERE id = ?", (webhook_id,))
    db_conn.commit()

    assert claim_webhook_intent(db_conn, webhook_id, "tok", "2026-01-01T00:00:00+00:00") is False


def test_late_notification_apply_with_a_stale_token_is_a_noop(db_conn: sqlite3.Connection) -> None:
    """A drainer whose claim was released and re-taken cannot consume the new owner's attempt."""
    first_owner, second_owner = "owner-a", "owner-b"
    topic = _make_topic(db_conn)
    n = create_pending_notification(db_conn, PendingNotification(topic_id=topic.id, title="T", body="B"))
    db_conn.commit()

    assert claim_notification_intent(db_conn, n.id, first_owner, "2020-01-01T00:00:00+00:00") is True
    db_conn.commit()
    # The first owner is declared stale and a second drainer takes the row.
    release_stale_notification_claims(db_conn, "2020-06-01T00:00:00+00:00")
    db_conn.commit()
    assert claim_notification_intent(db_conn, n.id, second_owner, "2026-01-01T00:00:00+00:00") is True
    db_conn.commit()

    # The first owner finally comes back with both possible applies.
    assert apply_notification_outcome(db_conn, n.id, first_owner, sent=False, error="late failure") is False
    assert apply_notification_outcome(db_conn, n.id, first_owner, sent=True) is False
    db_conn.commit()

    row = db_conn.execute("SELECT retry_count, claim_token FROM pending_notifications WHERE id = ?", (n.id,)).fetchone()
    assert row is not None
    assert row["retry_count"] == 0
    assert row["claim_token"] == second_owner


def test_late_webhook_apply_with_a_stale_token_is_a_noop(db_conn: sqlite3.Connection) -> None:
    """Same fence on the webhook queue."""
    first_owner, second_owner = "owner-a", "owner-b"
    topic = _make_topic(db_conn)
    webhook_id = create_pending_webhook(db_conn, topic.id, "https://a.com/hook", {"k": "v"})
    db_conn.commit()

    assert claim_webhook_intent(db_conn, webhook_id, first_owner, "2020-01-01T00:00:00+00:00") is True
    db_conn.commit()
    release_stale_webhook_claims(db_conn, "2020-06-01T00:00:00+00:00")
    db_conn.commit()
    assert claim_webhook_intent(db_conn, webhook_id, second_owner, "2026-01-01T00:00:00+00:00") is True
    db_conn.commit()

    assert apply_webhook_outcome(db_conn, webhook_id, first_owner, sent=False) is False
    assert apply_webhook_outcome(db_conn, webhook_id, first_owner, sent=True) is False
    db_conn.commit()

    row = db_conn.execute("SELECT retry_count FROM pending_webhooks WHERE id = ?", (webhook_id,)).fetchone()
    assert row is not None and row["retry_count"] == 0


# --- Check intents: the same claim/apply/release contract over accepted checks (AUG-286) ---


def _make_check_intent(conn: sqlite3.Connection, topic: Topic, **overrides) -> CheckIntent:
    defaults = {"request_id": "req-1", "topic_id": topic.id}
    defaults.update(overrides)
    intent = CheckIntent(**defaults)
    create_check_intents(conn, [intent])
    conn.commit()
    return intent


def test_check_intent_claim_succeeds_once_then_fails(db_conn: sqlite3.Connection) -> None:
    """Only the first claim wins, and the claim itself counts the attempt."""
    topic = _make_topic(db_conn)
    intent = _make_check_intent(db_conn, topic)

    assert claim_check_intent(db_conn, intent.id, "tok", "2025-01-01T00:00:00+00:00") is True
    db_conn.commit()
    row = db_conn.execute("SELECT attempts, status FROM check_intents WHERE id = ?", (intent.id,)).fetchone()
    assert row["attempts"] == 1
    assert row["status"] == "running"

    # A second claimant loses even though its own snapshot said the row was free.
    assert claim_check_intent(db_conn, intent.id, "tok2", "2025-01-01T00:00:01+00:00") is False


def test_release_stale_check_intent_claim_rearms_row(db_conn: sqlite3.Connection) -> None:
    """A claim older than the cutoff is released so the row can be re-claimed."""
    topic = _make_topic(db_conn)
    intent = _make_check_intent(db_conn, topic)
    assert claim_check_intent(db_conn, intent.id, "tok", "2020-01-01T00:00:00+00:00") is True
    db_conn.commit()

    # Cutoff before the claim time: nothing released.
    assert release_stale_check_intent_claims(db_conn, "2019-01-01T00:00:00+00:00") == 0
    assert release_stale_check_intent_claims(db_conn, "2020-06-01T00:00:00+00:00") == 1
    db_conn.commit()
    assert claim_check_intent(db_conn, intent.id, "tok2", "2025-01-01T00:00:00+00:00") is True


def test_a_live_runners_check_claim_survives_a_forward_clock_step(db_conn: sqlite3.Connection) -> None:
    """AUG-277: a wall-clock jump must not re-arm a claim whose check is running.

    Re-arming it lets a second drainer run the same check again, spending the
    provider budget twice and racing the first check's commit.
    """
    from app.web.state import live_claim, live_claim_tokens

    topic = _make_topic(db_conn)
    intent = _make_check_intent(db_conn, topic)
    assert claim_check_intent(db_conn, intent.id, "live-token", "2020-01-01T00:00:00+00:00") is True
    db_conn.commit()

    with live_claim("live-token"):
        released = release_stale_check_intent_claims(db_conn, "2999-01-01T00:00:00+00:00", live_claim_tokens())
        db_conn.commit()
        assert released == 0
        assert claim_check_intent(db_conn, intent.id, "other", "2999-01-01T00:00:00+00:00") is False

    assert release_stale_check_intent_claims(db_conn, "2999-01-01T00:00:00+00:00", live_claim_tokens()) == 1


def test_a_dead_processs_check_claim_is_still_recovered(db_conn: sqlite3.Connection) -> None:
    """The wall-clock rule stays the recovery path for claims nobody holds."""
    from app.web.state import live_claim, live_claim_tokens

    topic = _make_topic(db_conn)
    mine = _make_check_intent(db_conn, topic, request_id="mine")
    theirs = _make_check_intent(db_conn, topic, request_id="theirs")
    assert claim_check_intent(db_conn, mine.id, "live-token", "2020-01-01T00:00:00+00:00") is True
    assert claim_check_intent(db_conn, theirs.id, "gone-with-the-process", "2020-01-01T00:00:00+00:00") is True
    db_conn.commit()

    with live_claim("live-token"):
        released = release_stale_check_intent_claims(db_conn, "2999-01-01T00:00:00+00:00", live_claim_tokens())
    assert released == 1
    db_conn.commit()
    row = db_conn.execute("SELECT status FROM check_intents WHERE id = ?", (theirs.id,)).fetchone()
    assert row["status"] == "pending"


def test_a_stale_release_at_the_cap_abandons_instead_of_rearming(db_conn: sqlite3.Connection) -> None:
    """A row re-armed at its cap would sit 'pending' forever, undue to every claim."""
    topic = _make_topic(db_conn)
    intent = _make_check_intent(db_conn, topic, attempts=3, max_attempts=3)
    db_conn.execute(
        "UPDATE check_intents SET status = 'running', claimed_at = ?, claim_token = ? WHERE id = ?",
        ("2020-01-01T00:00:00+00:00", "dead", intent.id),
    )
    db_conn.commit()

    assert release_stale_check_intent_claims(db_conn, "2999-01-01T00:00:00+00:00") == 1
    db_conn.commit()

    row = db_conn.execute("SELECT status, last_error FROM check_intents WHERE id = ?", (intent.id,)).fetchone()
    assert row["status"] == "abandoned"
    assert row["last_error"] == "claim expired"


def test_apply_with_a_stale_token_is_a_noop(db_conn: sqlite3.Connection) -> None:
    """A runner whose claim was released and re-taken cannot mutate the new owner's row."""
    first_owner, second_owner = "owner-a", "owner-b"
    topic = _make_topic(db_conn)
    intent = _make_check_intent(db_conn, topic)

    assert claim_check_intent(db_conn, intent.id, first_owner, "2020-01-01T00:00:00+00:00") is True
    db_conn.commit()
    release_stale_check_intent_claims(db_conn, "2020-06-01T00:00:00+00:00")
    db_conn.commit()
    assert claim_check_intent(db_conn, intent.id, second_owner, "2026-01-01T00:00:00+00:00") is True
    db_conn.commit()

    assert (
        apply_check_intent_outcome(db_conn, intent.id, first_owner, status=CheckIntentStatus.DONE, check_result_id=9)
        is False
    )
    assert (
        apply_check_intent_outcome(db_conn, intent.id, first_owner, status=CheckIntentStatus.ABANDONED, error="late")
        is False
    )
    db_conn.commit()

    row = db_conn.execute(
        "SELECT status, claim_token, check_result_id FROM check_intents WHERE id = ?", (intent.id,)
    ).fetchone()
    assert row["status"] == "running"
    assert row["claim_token"] == second_owner
    assert row["check_result_id"] is None


def test_claim_rejects_an_exhausted_intent(db_conn: sqlite3.Connection) -> None:
    """A row already at max_attempts is rejected by the claim, not just by the list query."""
    topic = _make_topic(db_conn)
    intent = _make_check_intent(db_conn, topic, attempts=3, max_attempts=3)

    assert claim_check_intent(db_conn, intent.id, "tok", "2026-01-01T00:00:00+00:00") is False


def test_claim_rejects_an_undue_intent(db_conn: sqlite3.Connection) -> None:
    """A backoff that has not elapsed is enforced inside the claim too."""
    topic = _make_topic(db_conn)
    intent = _make_check_intent(db_conn, topic)
    db_conn.execute(
        "UPDATE check_intents SET next_attempt_at = ? WHERE id = ?",
        ("2999-01-01T00:00:00+00:00", intent.id),
    )
    db_conn.commit()

    assert claim_check_intent(db_conn, intent.id, "tok", "2026-01-01T00:00:00+00:00") is False


def test_a_pending_apply_at_the_cap_lands_abandoned(db_conn: sqlite3.Connection) -> None:
    """The cap is decided in the apply statement, never from a caller's stale row."""
    topic = _make_topic(db_conn)
    intent = _make_check_intent(db_conn, topic)

    for attempt in range(3):
        assert claim_check_intent(db_conn, intent.id, f"tok-{attempt}", "2026-01-01T00:00:00+00:00") is True
        assert (
            apply_check_intent_outcome(
                db_conn,
                intent.id,
                f"tok-{attempt}",
                status=CheckIntentStatus.PENDING,
                error="boom",
                next_attempt_at="2020-01-01T00:00:00+00:00",
            )
            is True
        )
        db_conn.commit()

    row = db_conn.execute(
        "SELECT status, attempts, next_attempt_at FROM check_intents WHERE id = ?", (intent.id,)
    ).fetchone()
    assert row["attempts"] == 3
    assert row["status"] == "abandoned"
    assert row["next_attempt_at"] is None
