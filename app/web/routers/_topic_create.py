"""Topic creation, shared by the Add Topic form and ``POST /api/v1/topics``."""

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fastapi import BackgroundTasks

from app.config import Settings
from app.crud import create_topic, get_topic_by_name
from app.models import FeedMode, Topic, TopicStatus, normalize_tags
from app.web.routers import background
from app.web.routers._validation import (
    parse_importance,
    parse_mute_terms,
    parse_notify_frequency,
    parse_notify_rules,
    parse_novelty_instruction,
    parse_search_query,
    parse_threshold,
    parse_topic_name,
    validate_topic_form,
)


@dataclass(frozen=True, kw_only=True)
class TopicForm:
    """The Add Topic form exactly as submitted: every field is unparsed text."""

    name: str
    description: str
    feed_urls: str = ""
    feed_mode: str = "auto"
    check_interval: str = ""
    tags: str = ""
    confidence_threshold: str = ""
    relevance_threshold: str = ""
    novelty_instruction: str = ""
    importance_threshold: str = ""
    mute_terms: str = ""
    search_query: str = ""
    notify_frequency: str = ""
    notify_rules: str = ""


class TopicRejected(Exception):
    """The submission cannot become a topic. ``errors`` are messages for the user."""

    def __init__(self, errors: list[str], *, interval_minutes: int | None = None, duplicate: bool = False) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors
        # The parsed interval, so a re-rendered form can preview it without parsing again.
        self.interval_minutes = interval_minutes
        # Another topic already has the name; everything else about the submission was valid.
        self.duplicate = duplicate


async def create_topic_from_form(
    conn: sqlite3.Connection,
    form: TopicForm,
    settings: Settings,
    background_tasks: BackgroundTasks,
    db_path: Path | None,
) -> Topic:
    """Validate a submission, store the topic and queue its initial research.

    Commits. Raises :class:`TopicRejected` when nothing was stored.
    """
    mode, urls, interval, errors = await validate_topic_form(form.feed_mode, form.feed_urls, form.check_interval)
    topic = Topic(
        name=parse_topic_name(form.name, errors),
        description=" ".join(form.description.split()),
        feed_urls=urls,
        feed_mode=mode,
        status=TopicStatus.RESEARCHING,
        status_changed_at=datetime.now(UTC),
        check_interval_minutes=interval,
        tags=normalize_tags(form.tags.splitlines()),
        confidence_threshold=parse_threshold(form.confidence_threshold, "Confidence threshold", errors),
        relevance_threshold=parse_threshold(form.relevance_threshold, "Relevance threshold", errors),
        novelty_instruction=parse_novelty_instruction(form.novelty_instruction, errors),
        importance_threshold=parse_importance(form.importance_threshold, errors),
        mute_terms=parse_mute_terms(form.mute_terms, errors),
        search_query=parse_search_query(form.search_query, errors),
        notify_frequency=parse_notify_frequency(form.notify_frequency, errors),
        notify_rules=parse_notify_rules(form.notify_rules, errors),
    )

    # Guard: a brand-new EXA topic while Exa is disabled would instantly ERROR (no source).
    if mode == FeedMode.EXA and not settings.exa.enabled:
        errors.append("Exa search is not enabled. Configure an Exa API key in Settings first.")
    if errors:
        raise TopicRejected(errors, interval_minutes=interval)

    duplicate = TopicRejected(["A topic with that name already exists"], interval_minutes=interval, duplicate=True)
    if get_topic_by_name(conn, topic.name) is not None:
        raise duplicate
    try:
        created = create_topic(conn, topic)
        conn.commit()
    except sqlite3.IntegrityError:
        # Defense-in-depth against a name race between the pre-check and INSERT.
        conn.rollback()
        raise duplicate from None

    assert created.id is not None
    # The INSERT above created the row already in RESEARCHING, so this request owns
    # the claim outright — nobody else can have seen the topic yet.
    background_tasks.add_task(background._run_init, created.id, settings, db_path, None, claimed=True)
    return created
