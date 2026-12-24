"""Background-task helpers for topic initialization and checks.

These run after the request connection is closed, so each opens its own
database connection. State is tracked via the shared ``_checking_state``.
"""

import asyncio
import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from app.checker import retry_pending_check_intents, run_check_intent
from app.config import Settings
from app.crud import get_topic, topic_ids_awaiting_check, update_topic_init_status
from app.models import CheckIntent, TopicStatus
from app.web.state import _checking_state

logger = logging.getLogger(__name__)

_INIT_TIMEOUT_SECONDS = 600  # 10 minutes


async def topic_ids_in_progress(conn: sqlite3.Connection) -> set[int]:
    """Topics with a check running or accepted, however it was started.

    What every "Checking…" state is rendered from. The guard alone misses a check
    that is accepted but not claimed yet; the intents alone miss a scheduled one.
    """
    return await _checking_state.checking_ids() | topic_ids_awaiting_check(conn)


async def _run_init(
    topic_id: int,
    settings: Settings,
    db_path: Path | None = None,
    owner: str | None = None,
    *,
    claimed: bool = False,
) -> None:
    """Background task: fetch articles and build initial knowledge state.

    Creates its own database connection since the request connection
    is closed by the time this runs. Delegates to initialize_new_topic()
    for the actual init logic.

    ``owner`` is the in-flight guard token the enqueueing handler already holds:
    the Retry handler takes ownership *before* it commits RESEARCHING, so a live
    check of the same topic makes it refuse visibly instead of leaving this task
    to discover the busy slot and exit silently, stranding the topic in
    RESEARCHING (AUG-137). Without a token this task takes the guard itself.
    ``claimed`` says the caller already made the durable RESEARCHING claim.
    """
    from app.checker import TopicInitRefused, initialize_new_topic
    from app.database import get_db

    held = owner
    if held is None:
        held = await _checking_state.start_check(topic_id)
        if held is None:
            logger.info("Init background task: topic %d already being initialized, skipping", topic_id)
            return

    try:
        with get_db(db_path) as conn:
            topic = get_topic(conn, topic_id)
        if topic is None:
            logger.error("Init background task: topic %d not found", topic_id)
            return

        try:
            await asyncio.wait_for(
                initialize_new_topic(topic, settings, db_path=db_path, claimed=claimed),
                timeout=_INIT_TIMEOUT_SECONDS,
            )
        except TopicInitRefused as exc:
            logger.info("Init background task: %s", exc)
        except TimeoutError:
            logger.error(
                "Init timed out for topic '%s' after %d seconds",
                topic.name,
                _INIT_TIMEOUT_SECONDS,
            )
            # ``wait_for`` cancelled the initializer, which hands its claim back on
            # the way out — so the row is already ERROR here and this write only
            # replaces the generic interruption message with the specific reason.
            # Fencing it to ERROR is what keeps it off a topic somebody has since
            # re-claimed (AUG-139), and a targeted write means it cannot restore
            # name/feeds/thresholds the user edited while the init ran (AUG-022).
            with get_db(db_path) as conn:
                landed = update_topic_init_status(
                    conn,
                    topic_id,
                    status=TopicStatus.ERROR,
                    status_changed_at=datetime.now(UTC),
                    error_message="Research timed out. Click Retry.",
                    init_attempts=topic.init_attempts,
                    expected_status=TopicStatus.ERROR,
                    generation=topic.generation,
                )
                conn.commit()
            if not landed:
                # A refused fence is the normal outcome of a race, not a bug — but
                # silently dropping a terminal write leaves nothing to read when a
                # topic ends up with a status nobody can account for.
                logger.warning(
                    "Timeout reason for topic %d not recorded: it left ERROR or was replaced",
                    topic_id,
                )
    finally:
        await _checking_state.finish_check(topic_id, held)


async def _run_single_check(intent: CheckIntent, settings: Settings, db_path: Path | None = None) -> None:
    """Background task: run the check the handler already admitted (AUG-286).

    A thin wrapper now. ``run_check_intent`` owns the whole lifecycle — the claim,
    the per-topic guard (via ``check_topic``), the timeout, and the outcome it
    records on the row — so an interrupted run is resumed by the next scheduler
    check cycle instead of being lost with this task.
    """
    try:
        await run_check_intent(intent, settings, db_path)
    except Exception:
        logger.error("Background check failed for topic %s", intent.topic_id, exc_info=True)


async def _run_admitted_checks(settings: Settings, db_path: Path | None = None) -> None:
    """Background task: start on the checks Check All just admitted.

    One drain, not one task per topic: the drain runs a bounded number at the
    configured concurrency, and the scheduler's own drain takes the rest on the
    following ticks. A drain already in progress makes this a no-op for the same
    reason.
    """
    try:
        await retry_pending_check_intents(settings, db_path=db_path)
    except Exception:
        logger.error("Check all background task failed", exc_info=True)
