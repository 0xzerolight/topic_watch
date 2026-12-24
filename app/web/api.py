"""JSON API endpoints for Topic Watch (v1).

For scripting and monitoring: read access to everything, plus creating a topic,
enabling or disabling one, and triggering a check. Every write depends on
verify_api_csrf. Reuses existing CRUD functions and Pydantic models.
"""

import sqlite3
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from app.checker import CHECK_TIMEOUT_SECONDS, CheckRunFailed, run_bounded_check
from app.config import Settings
from app.crud import (
    count_check_results,
    get_knowledge_state,
    get_topic,
    list_check_results,
    list_findings,
    list_topic_rows,
    max_check_result_id,
    update_topic,
)
from app.database import get_db
from app.models import FeedMode, KnowledgeState, NotifyDisposition, NotifyFrequency, Topic, TopicStatus, normalize_tag
from app.web.csrf import verify_api_csrf
from app.web.dependencies import get_db_conn, get_settings
from app.web.findings import stored_findings
from app.web.routers._topic_create import TopicForm, TopicRejected, create_topic_from_form
from app.web.state import _checking_state

router = APIRouter(prefix="/api/v1", tags=["api"])

# SQLite binds signed 64-bit integers; anything larger raises at bind time.
_SQLITE_MAX_INT = 2**63 - 1

_DIGEST_DISPOSITIONS = frozenset({NotifyDisposition.DIGEST_QUEUED, NotifyDisposition.DIGESTED})


class CheckTriggerResponse(BaseModel):
    """Outcome of a triggered check.

    The pipeline is deliberately fail-safe: an unreachable source, a failed
    analysis and a failed delivery all record themselves on the CheckResult and
    return HTTP 200 with ``has_new_info`` false. Returning only status,
    ``has_new_info`` and the row id therefore gave automation the same shape for
    a broken run and a clean quiet one (AUG-203). The recorded outcome fields
    are carried here so a script can tell them apart without a second request.
    """

    status: str
    check_result_id: int | None
    has_new_info: bool
    articles_found: int
    articles_new: int
    stage_error: str | None
    notification_sent: bool
    notification_error: str | None
    notify_disposition: str | None


class Finding(BaseModel):
    """One check that found new information. ``reasoning`` is deliberately absent."""

    id: int
    topic_id: int
    topic_name: str
    checked_at: datetime
    summary: str | None
    key_facts: list[str]
    source_urls: list[str]
    confidence: float | None
    relevance: float | None
    importance: int | None
    digest: bool = Field(description="Reported in the topic's daily or weekly digest instead of its own message")


class FindingsResponse(BaseModel):
    """A page of findings, oldest first, plus the cursor for the next one."""

    findings: list[Finding]
    last_id: int


class LastCheck(BaseModel):
    """What a topic's latest check recorded."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    checked_at: datetime
    articles_found: int
    articles_new: int
    has_new_info: bool
    stage_error: str | None
    notification_sent: bool
    notification_error: str | None
    notify_disposition: str | None


class TopicRow(Topic):
    """A listed topic, with its latest check and how many findings are unopened."""

    last_check: LastCheck | None
    unseen_count: int


class TopicCreate(BaseModel):
    """The Add Topic form as JSON. Unknown fields are refused, so a typo cannot be lost."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = Field(min_length=1)
    feed_mode: str = "auto"
    feed_urls: list[str] = Field(default_factory=list)
    check_interval: str = ""
    tags: list[str] = Field(default_factory=list)
    confidence_threshold: float | None = None
    relevance_threshold: float | None = None
    novelty_instruction: str = ""
    importance_threshold: int | None = None
    mute_terms: list[str] = Field(default_factory=list)
    search_query: str = ""
    notify_frequency: str = NotifyFrequency.INSTANT.value
    notify_rules: dict[str, int] = Field(default_factory=dict)

    def as_form(self) -> TopicForm:
        """The same values as the form would submit them, so one validator serves both."""

        def text(value: float | None) -> str:
            return "" if value is None else str(value)

        return TopicForm(
            name=self.name,
            description=self.description,
            feed_mode=self.feed_mode,
            feed_urls="\n".join(self.feed_urls),
            check_interval=self.check_interval,
            tags="\n".join(self.tags),
            confidence_threshold=text(self.confidence_threshold),
            relevance_threshold=text(self.relevance_threshold),
            novelty_instruction=self.novelty_instruction,
            importance_threshold=text(self.importance_threshold),
            mute_terms="\n".join(self.mute_terms),
            search_query=self.search_query,
            notify_frequency=self.notify_frequency,
            notify_rules="\n".join(f"{tag}={level}" for tag, level in self.notify_rules.items()),
        )


class SetActiveRequest(BaseModel):
    active: bool


@router.get("/findings")
async def api_list_findings(
    after_id: int | None = Query(default=None, ge=0, le=_SQLITE_MAX_INT),
    limit: int = 50,
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
) -> FindingsResponse:
    """New information across every topic, for polling.

    Only findings the user was meant to hear about are listed: one that a threshold
    muted is not news here either. A finding of a daily or weekly topic is listed as
    soon as it is recorded, not when its digest goes out, and has ``digest`` set.

    Without ``after_id`` the newest ``limit`` findings come back. Pass ``last_id``
    as the next request's ``after_id`` to receive every later finding once. It is
    never higher than the newest check on record, because deleting a topic or
    restoring a backup lets check ids be handed out again: a cursor left above them
    would hide every finding until the ids caught up.
    """
    limit = max(1, min(limit, 100))
    findings = []
    for check, topic_name in list_findings(conn, after_id=after_id, limit=limit, include_queued=True):
        assert check.id is not None
        novelty = stored_findings(check)
        findings.append(
            Finding(
                id=check.id,
                topic_id=check.topic_id,
                topic_name=topic_name,
                checked_at=check.checked_at,
                summary=novelty.summary if novelty else None,
                key_facts=novelty.key_facts if novelty else [],
                source_urls=novelty.source_urls if novelty else [],
                confidence=novelty.confidence if novelty else None,
                relevance=novelty.relevance if novelty else None,
                importance=novelty.importance if novelty else None,
                digest=check.notify_disposition in _DIGEST_DISPOSITIONS,
            )
        )
    last_id = findings[-1].id if findings else min(after_id or 0, max_check_result_id(conn) or 0)
    return FindingsResponse(findings=findings, last_id=last_id)


@router.get("/topics")
async def api_list_topics(
    active: bool | None = None,
    tag: str | None = None,
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
) -> list[TopicRow]:
    """List all topics with optional filters, each with its latest check and unseen findings.

    ``active`` is a tri-state filter: ``true`` returns only active topics,
    ``false`` returns only inactive topics, and omitting it returns all topics.

    ``tag`` is canonicalized the same way stored tags are, so a query differing
    only in Unicode form or spacing still matches (AUG-338).
    """
    if tag is not None:
        tag = normalize_tag(tag)
    return [
        TopicRow(
            **row["topic"].model_dump(),
            last_check=LastCheck.model_validate(row["last_check"]) if row["last_check"] else None,
            unseen_count=row["unseen_count"],
        )
        for row in list_topic_rows(conn, is_active=active, tag=tag)
    ]


@router.post("/topics", status_code=201, dependencies=[Depends(verify_api_csrf)])
async def api_create_topic(
    request: Request,
    body: TopicCreate,
    background_tasks: BackgroundTasks,
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
    settings: Settings = Depends(get_settings),
) -> Topic:
    """Create a topic and start its initial research in the background.

    422 lists what is wrong with the submission; 409 means the name is taken.
    """
    # The form keeps the URLs of a mode the user switched away from, so its validator
    # ignores them. Here they were sent on purpose.
    if body.feed_mode in (FeedMode.AUTO, FeedMode.EXA) and any(url.strip() for url in body.feed_urls):
        raise HTTPException(status_code=422, detail=["feed_urls needs feed_mode manual or hybrid."])
    db_path = getattr(request.app.state, "db_path", None)
    try:
        return await create_topic_from_form(conn, body.as_form(), settings, background_tasks, db_path)
    except TopicRejected as rejected:
        if rejected.duplicate:
            raise HTTPException(status_code=409, detail=rejected.errors[0]) from rejected
        raise HTTPException(status_code=422, detail=rejected.errors) from rejected


@router.get("/topics/{topic_id}")
async def api_get_topic(
    topic_id: int,
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
) -> dict:
    """Get a single topic with its knowledge state."""
    topic = get_topic(conn, topic_id)
    if topic is None:
        raise HTTPException(status_code=404, detail="Topic not found")
    knowledge = get_knowledge_state(conn, topic_id)
    return {"topic": topic, "knowledge": knowledge}


@router.get("/topics/{topic_id}/checks")
async def api_list_checks(
    topic_id: int,
    page: int = 1,
    per_page: int = 20,
    cutoff_id: int | None = None,
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
) -> dict:
    """Get check history for a topic with pagination.

    ``cutoff_id`` pins the traversal to the check set as of the first page: it
    is minted from the current max id when omitted and returned in the
    response so callers carry it on later requests. Without it, a check
    committing between page requests shifts every row underneath the
    OFFSET-based traversal — page 2 can repeat page 1's last row or skip a
    tail row, and totals can change mid-browse (AUG-314).
    """
    topic = get_topic(conn, topic_id)
    if topic is None:
        raise HTTPException(status_code=404, detail="Topic not found")

    per_page = max(1, min(per_page, 100))
    if cutoff_id is None:
        cutoff_id = max_check_result_id(conn, topic_id)
    total = count_check_results(conn, topic_id, cutoff_id=cutoff_id)
    pages = max(1, (total + per_page - 1) // per_page)
    # Clamp into range before deriving the offset: an out-of-range page returned an
    # empty list indistinguishable from "no history", and a very large one produced
    # an OFFSET too big for SQLite to bind (TW-AUD-023).
    page = min(max(1, page), pages)
    offset = (page - 1) * per_page

    checks = list_check_results(conn, topic_id, limit=per_page, offset=offset, cutoff_id=cutoff_id)

    return {
        "checks": checks,
        "total": total,
        "page": page,
        "per_page": per_page,
        "pages": pages,
        "cutoff_id": cutoff_id,
    }


@router.get("/topics/{topic_id}/knowledge")
async def api_get_knowledge(
    topic_id: int,
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
) -> KnowledgeState:
    """Get the current knowledge state for a topic."""
    topic = get_topic(conn, topic_id)
    if topic is None:
        raise HTTPException(status_code=404, detail="Topic not found")
    knowledge = get_knowledge_state(conn, topic_id)
    if knowledge is None:
        raise HTTPException(status_code=404, detail="No knowledge state for this topic")
    return knowledge


@router.post("/topics/{topic_id}/active", dependencies=[Depends(verify_api_csrf)])
async def api_set_active(
    topic_id: int,
    body: SetActiveRequest,
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
) -> Topic:
    """Enable or disable a topic, like the web toggle. Repeating a request changes nothing."""
    topic = get_topic(conn, topic_id)
    if topic is None:
        raise HTTPException(status_code=404, detail="Topic not found")
    if topic.is_active != body.active:
        topic.is_active = body.active
        update_topic(conn, topic)
        conn.commit()
    return topic


@router.post("/topics/{topic_id}/check", dependencies=[Depends(verify_api_csrf)])
async def api_trigger_check(
    request: Request,
    topic_id: int,
    settings: Settings = Depends(get_settings),
) -> CheckTriggerResponse:
    """Trigger a check for a specific topic.

    Runs synchronously and may take several seconds; returns the check result, or
    504 when it did not finish within the per-check time limit.
    Honors the same per-topic in-flight guard the web/UI path uses: a second
    concurrent check of the same topic (two API POSTs, or an API call racing a
    UI 'Check now') returns 409 instead of launching a duplicate pipeline that
    would double-spend the LLM and double-notify (OVH-019).

    AUG-202: this handler takes no request-scoped connection. Passing one into
    ``check_topic`` pinned it for the whole pipeline — feed, content, LLM and
    notification awaits — which is minutes of held request and SQLite resources
    on the one path the web remediation had left behind. The precondition reads
    below use a short connection and ``check_topic`` opens its own per phase.
    """
    db_path = getattr(request.app.state, "db_path", None)
    with get_db(db_path) as conn:
        topic = get_topic(conn, topic_id)
    if topic is None:
        raise HTTPException(status_code=404, detail="Topic not found")
    if topic.status != TopicStatus.READY:
        raise HTTPException(status_code=409, detail=f"Topic is not ready (status: {topic.status.value})")

    # Clear entries from a crashed prior run (mirrors the UI handler) before
    # claiming the guard, so a stale slot can never wedge the endpoint.
    await _checking_state.clear_stale(600)
    owner = await _checking_state.start_check(topic_id)
    if owner is None:
        raise HTTPException(status_code=409, detail="A check for this topic is already in progress")
    try:
        result = await run_bounded_check(topic, settings, db_path=db_path, guard=False)
    except CheckRunFailed as exc:
        if not exc.timed_out:
            raise
        raise HTTPException(
            status_code=504, detail=f"The check did not finish within {CHECK_TIMEOUT_SECONDS} seconds"
        ) from exc
    finally:
        await _checking_state.finish_check(topic_id, owner)
    return CheckTriggerResponse(
        status="checked",
        check_result_id=result.id,
        has_new_info=result.has_new_info,
        articles_found=result.articles_found,
        articles_new=result.articles_new,
        stage_error=result.stage_error,
        notification_sent=result.notification_sent,
        notification_error=result.notification_error,
        notify_disposition=result.notify_disposition,
    )
