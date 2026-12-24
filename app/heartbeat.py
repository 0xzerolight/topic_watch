"""Silence Heartbeat: decide when a topic has stopped being watched.

topic_watch's promise is "silence means nothing new". That only holds while the
sources actually work and the LLM actually reads what they return, so a run of
checks in which no source produced usable results, or in which every analysis
failed, must be announced once — and its recovery announced once — instead of
being indistinguishable from a genuinely quiet topic.

Pure decision layer: this module reads the outcomes the pipeline already records and returns a message to send, or nothing. The checker owns the
latch write (``claim_heartbeat_alert`` / ``clear_heartbeat_alert``) and the
irreversible send, so the "announce once per outage" guarantee is a conditional
UPDATE rather than a property of this arithmetic.
"""

import logging
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import takewhile
from typing import Literal

from app.crud import get_heartbeat_kind, get_heartbeat_latch_raw, list_recent_check_stage_errors
from app.models import HeartbeatKind, NotifyDisposition, Topic, is_internal_failure, is_source_failure

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HeartbeatDecision:
    """A heartbeat message to dispatch, tied to the state it was decided from.

    ``head_check_id`` is the newest check this decision saw: the latch UPDATE is
    fenced to it, so a decision computed from check N never lands once check N+1
    exists (AUG-131). ``latch_value`` is the raw latch this decision clears. For a
    recovery it is what the alert intents for that outage were stamped with, which
    is how the recovery finds the targets that actually received the alert. On an
    alert it is None, or the latch of the lesser outage the alert replaces.
    """

    kind: Literal["alert", "recovered"]
    title: str
    body: str
    head_check_id: int
    latch_value: str | None = None
    outage: HeartbeatKind = HeartbeatKind.SOURCES


def _leading(failures: Iterable[bool]) -> int:
    """Count the leading True entries of a newest-first sequence."""
    return sum(1 for _ in takewhile(bool, failures))


def _format_source_alert(topic: Topic, streak: int, last_error: str | None) -> tuple[str, str]:
    title = f"Topic Watch: {topic.name} (sources failing)"
    # "at least": the streak is counted over a bounded window, so a very long
    # outage is reported as the window size rather than its true length.
    parts = [f'No source returned results for "{topic.name}" in at least {streak} consecutive checks.']
    if last_error:
        parts.append(f"Last error: {last_error}")
    parts.extend(
        [
            "",
            "If several topics report this at once, check the shared cause first "
            "(API key, network) on the Feed Health page.",
        ]
    )
    return title, "\n".join(parts)


def _format_analysis_alert(topic: Topic, streak: int, last_error: str) -> tuple[str, str]:
    title = f"Topic Watch: {topic.name} (LLM analysis failing)"
    return title, "\n".join(
        [
            f'The LLM could not analyze the articles for "{topic.name}" in at least {streak} consecutive attempts, '
            "so new information may be missed.",
            f"Last error: {last_error}",
            "",
            "If several topics report this at once, check the shared cause first "
            "(API key, provider credit, model) on the Settings page.",
        ]
    )


def _format_recovery(topic: Topic, outage: HeartbeatKind) -> tuple[str, str]:
    if outage is HeartbeatKind.ANALYSIS:
        return (
            f"Topic Watch: {topic.name} (LLM analysis recovered)",
            f'The LLM is analyzing articles for "{topic.name}" again.',
        )
    return (
        f"Topic Watch: {topic.name} (sources recovered)",
        f'Sources for "{topic.name}" are returning results again.',
    )


def evaluate_heartbeat(
    conn: sqlite3.Connection,
    topic: Topic,
    threshold: int,
) -> HeartbeatDecision | None:
    """Decide whether this topic should raise or clear a Silence Heartbeat.

    Call this only after the current check has been recorded and committed: the
    streak is read back from the stored rows, so the just-recorded check must be
    the head of the run.

    Returns ``None`` whenever nothing should be sent — not yet at the threshold,
    an outage already announced (latch set), a healthy check with no announced
    outage behind it, or ``threshold <= 0`` (disabled).

    A topic has one latch. A source outage takes it over from an analysis outage,
    because nothing is fetched at all and because an analysis latch can sit there for
    weeks on a quiet topic, waiting for an article that proves the LLM works. The
    reverse never happens: an analysis outage waits until the sources are back.
    """
    if threshold <= 0 or topic.id is None:
        return None

    # One row past the threshold is all the DECISION needs; the wider floor exists
    # only so the message can report a realistic outage length. The count is
    # reported as "at least N" because it saturates at this window.
    recent = list_recent_check_stage_errors(conn, topic.id, limit=max(threshold + 1, 50))
    if not recent:
        return None
    # The head is the newest row under the canonical order, internal failures
    # included: it is what the latch write is fenced against, not what the streak
    # is counted from.
    head_check_id = recent[0][0]
    latch = get_heartbeat_latch_raw(conn, topic.id)
    outage = get_heartbeat_kind(conn, topic.id)

    # Checks that broke inside the pipeline never reached the sources, so they are
    # dropped rather than counted either way: keeping them would let a run of
    # locked-database failures either announce a source outage or claim a recovery
    # nobody observed (AUG-133).
    sources = [stage_error for _, stage_error, _ in recent if not is_internal_failure(stage_error)]
    source_streak = _leading(is_source_failure(stage_error) for stage_error in sources)

    # Only checks that called the LLM say anything about the LLM, one that ran out of
    # time in that call included. A quiet check is no recovery: articles that failed
    # MAX_ANALYSIS_ATTEMPTS times are given up on, and the empty check that follows
    # would otherwise announce that all is well.
    analyses = [(stage_error or "", disposition) for _, stage_error, disposition in recent if disposition is not None]
    analysis_streak = _leading(disposition == NotifyDisposition.ANALYSIS_FAILED for _, disposition in analyses)

    def _alert(kind: HeartbeatKind, streak: int, message: tuple[str, str]) -> HeartbeatDecision:
        logger.warning(
            "Silence Heartbeat: topic '%s' has had %d consecutive check(s) with failing %s", topic.name, streak, kind
        )
        title, body = message
        return HeartbeatDecision(
            kind="alert", title=title, body=body, head_check_id=head_check_id, latch_value=latch, outage=kind
        )

    # ``latch`` is read raw, not through the hydrated model: a corrupt cell must read
    # as "set" here exactly as it does in the latch SQL's IS NULL guard (AUG-144).
    if source_streak >= threshold and (latch is None or outage is HeartbeatKind.ANALYSIS):
        return _alert(HeartbeatKind.SOURCES, source_streak, _format_source_alert(topic, source_streak, sources[0]))

    if latch is None:
        if analysis_streak >= threshold:
            # The newest one may be a check whose sources failed too.
            stage_error = analyses[0][0]
            last_error = stage_error[max(stage_error.find("analysis_failed:"), 0) :]
            return _alert(
                HeartbeatKind.ANALYSIS, analysis_streak, _format_analysis_alert(topic, analysis_streak, last_error)
            )
        return None

    observed, streak = (analyses, analysis_streak) if outage is HeartbeatKind.ANALYSIS else (sources, source_streak)
    if observed and streak == 0:
        logger.info("Silence Heartbeat: topic '%s' %s recovered", topic.name, outage)
        title, body = _format_recovery(topic, outage)
        return HeartbeatDecision(
            kind="recovered", title=title, body=body, head_check_id=head_check_id, latch_value=latch, outage=outage
        )

    return None
