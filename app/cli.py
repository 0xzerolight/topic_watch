"""CLI entrypoint for Topic Watch.

Provides manual access to the check pipeline, topic initialization,
and topic listing. Run as: python -m app.cli <command>

Concurrency constraint (OVH-097): the per-topic and whole-cycle in-flight
guards (``app.web.state._checking_state``) are process-local. A CLI invocation
gets its own fresh, empty guard state, so ``check``/``check-all``/``init`` do
NOT coordinate with a running server's scheduler or UI. Running them against the
SAME database as a live server can double-check a topic, double-spend the LLM,
and emit duplicate notifications — directly against the novelty-only promise.
They therefore refuse to start while another process holds ``scheduler.lock``
beside the database, unless ``--force`` is given.
"""

import argparse
import asyncio
import logging
import os
import platform
import re
import sqlite3
import sys
import unicodedata
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlparse

import httpx

from app.config import (
    DEFAULT_CONFIG_PATH,
    Settings,
    is_api_key_env_sourced,
    is_exa_key_env_sourced,
    load_settings,
    resolve_db_path,
)
from app.crud import (
    count_deliveries_by_status,
    get_check_diagnostics,
    get_knowledge_state,
    get_topic,
    get_topic_by_name,
    list_all_feed_health,
    list_topics,
)
from app.database import BackupVerificationError, create_manual_backup, get_db, get_schema_version, init_db
from app.log_redaction import redact_url
from app.logging_config import setup_logging
from app.models import CheckResult, DeliveryStatus, TopicStatus, is_internal_failure, is_source_failure

logger = logging.getLogger(__name__)

# Width of the Name column in `list`.
_NAME_COLUMN = 30

# Bound on the per-item detail lists `doctor` and `check-all` print, so one
# imported OPML file with hundreds of dead feeds can no longer flood a terminal
# or an issue form and bury the summary above it (AUG-332).
_MAX_LISTED_ITEMS = 10

# Final per-line cap for a redacted feed URL in the `doctor` report.
_FEED_URL_WIDTH = 100

# Concurrency restriction, shown in `--help` for the whole CLI and for each
# command that runs the pipeline. It used to live only in this module's
# docstring, which no user ever sees (AUG-077).
CONCURRENCY_WARNING = (
    "Run 'check', 'check-all' and 'init' only while the server (and its scheduler) "
    "is stopped, or against a separate database. The in-flight guards are "
    "process-local, so a CLI run against a live server's database can double-check "
    "a topic, double-spend the LLM and send duplicate notifications. On Linux and "
    "macOS these commands refuse to run beside a live server unless --force is given."
)

# Where ``doctor`` asks a running server for its monitoring state: the port the
# server listens on in the image and under ``make run``.
_LOCAL_HEALTH_URL = "http://127.0.0.1:8000/health"

# Characters a terminal acts on rather than draws: C0/C1 controls (line breaks,
# ESC), the bidirectional formatting set, zero-width marks and the BOM. A topic
# name arrives from an OPML file a third party wrote (app/opml.py keeps whatever
# the attribute contained), so any of these can forge a row, reverse the visible
# order of a line, or hide text outright (AUG-330).
_TERMINAL_UNSAFE = re.compile(
    "["
    "\x00-\x1f\x7f-\x9f"  # C0 and C1 controls: line breaks, ESC, CSI
    "؜"  # Arabic letter mark
    "​-‏"  # zero-width space/joiners, LRM, RLM
    "  "  # line and paragraph separators
    "‪-‮"  # bidi embeddings and overrides
    "⁠-⁤"  # word joiner and invisible operators
    "⁦-⁩"  # bidi isolates
    "﻿"  # BOM / zero-width no-break space
    "]"
)


def display_width(text: str) -> int:
    """Columns ``text`` occupies in a monospaced terminal.

    East Asian wide and fullwidth characters take two cells; combining marks
    take none. Without this a CJK name silently doubles its column and shears
    the table.
    """
    width = 0
    for char in text:
        if unicodedata.combining(char):
            continue
        width += 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
    return width


def terminal_safe(text: str, *, width: int | None) -> str:
    """Render untrusted text as a single, bounded, literally-displayed line.

    Control and directional-formatting characters become visible ``\\uXXXX``
    escapes; ordinary Unicode (accents, CJK, emoji) is left alone. When ``width``
    is given the result is truncated to that many terminal columns.
    """
    cleaned = _TERMINAL_UNSAFE.sub(lambda match: f"\\u{ord(match.group()):04x}", text)
    if width is None or display_width(cleaned) <= width:
        return cleaned

    kept: list[str] = []
    used = 0
    for char in cleaned:
        char_width = (
            0 if unicodedata.combining(char) else (2 if unicodedata.east_asian_width(char) in ("W", "F") else 1)
        )
        if used + char_width > width - 1:
            break
        kept.append(char)
        used += char_width
    return "".join(kept) + "…"


def _open_database(settings: Settings) -> Path:
    """Resolve the CONFIGURED database, create/migrate it, and return its path.

    Every command threads this path into ``get_db`` and into the pipeline.
    Letting them fall through to ``db_path=None`` meant a supported non-default
    ``db_path`` was honored by the server but ignored by the CLI, which then
    created and operated on an empty default database (TW-AUD-027).
    """
    db_path = resolve_db_path(settings)
    init_db(db_path)
    return db_path


def _open_database_for_checks(settings: Settings, *, force: bool) -> Path:
    """``_open_database`` for the commands that run the pipeline (see the module docstring).

    Refuses before touching the database, because opening it also migrates it.
    """
    from app.scheduler import scheduler_lease_held

    db_path = resolve_db_path(settings)
    if not force and scheduler_lease_held(db_path):
        print(
            f"Refusing to run: a Topic Watch server is using {db_path}, and running checks beside it can send "
            "duplicate notifications and pay for the same LLM calls twice.\n"
            "Use Check Now in the web UI, stop the server first, or pass --force to run anyway.",
            file=sys.stderr,
        )
        sys.exit(1)
    return _open_database(settings)


def summarize_check(result: CheckResult) -> tuple[str, bool]:
    """Render one finished check as ``(summary, failed)``.

    ``has_new_info`` alone cannot tell a clean quiet check from a check that
    never saw its sources, failed inside the pipeline, could not be analyzed, or
    whose alert was never delivered — every one of those leaves ``has_new_info``
    false. Printing them all as "no change" and exiting 0 let a cron job report a
    broken monitor as healthy (AUG-075). ``failed`` drives a non-zero exit.
    """
    label = "NEW INFO" if result.has_new_info else "no change"
    problems: list[str] = []

    stage = result.stage_error
    if stage:
        if stage.startswith("skipped:"):
            # Nothing ran at all, so there is no outcome to qualify.
            return stage, True
        if is_source_failure(stage):
            label = "SOURCE FAILURE"
        elif is_internal_failure(stage):
            label = "PIPELINE FAILURE"
        problems.append(stage)
    if result.notification_error:
        problems.append(f"delivery failed: {result.notification_error}")

    if problems:
        return f"{label} — {'; '.join(problems)}", True
    return label, False


async def _cmd_check(topic_name: str, *, force: bool = False) -> None:
    """Check a single topic for new information."""
    from app.checker import check_topic

    settings = load_settings()
    db_path = _open_database_for_checks(settings, force=force)

    with get_db(db_path) as conn:
        topic = get_topic_by_name(conn, topic_name)
    if topic is None:
        logger.error("Topic not found: '%s'", topic_name)
        sys.exit(1)

    # No connection is held across the pipeline: check_topic opens its own per
    # phase (AUG-136).
    result = await check_topic(topic, settings, db_path=db_path)
    summary, failed = summarize_check(result)

    print(f"Check complete for '{terminal_safe(topic_name, width=None)}':")
    print(f"  Articles found: {result.articles_found}")
    print(f"  New articles: {result.articles_new}")
    print(f"  New info: {result.has_new_info}")
    print(f"  Notification sent: {result.notification_sent}")
    print(f"  Outcome: {summary}")
    if failed:
        sys.exit(1)


async def _cmd_check_all(*, force: bool = False) -> None:
    """Check every active, ready topic whose interval has elapsed."""
    from app.checker import check_all_topics

    settings = load_settings()
    db_path = _open_database_for_checks(settings, force=force)

    results = await check_all_topics(settings, db_path)

    with get_db(db_path) as conn:
        active_ready = [t for t in list_topics(conn, is_active=True) if t.status == TopicStatus.READY]

    checked_ids = {r.topic_id for r in results}
    names = {t.id: t.name for t in active_ready}
    # The command checks DUE topics, never every active one. Saying so — and
    # naming the topics it left alone — is the difference between a manual
    # refresh the user can trust and a silently partial run (AUG-076).
    skipped = [t for t in active_ready if t.id not in checked_ids]

    print(f"Check cycle complete: {len(results)} due topic(s) checked")
    failed = 0
    for r in results:
        summary, is_failed = summarize_check(r)
        failed += is_failed
        name = names.get(r.topic_id) or f"id={r.topic_id}"
        print(f"  {terminal_safe(name, width=_NAME_COLUMN)}: {summary}")

    if skipped:
        print(f"Not checked: {len(skipped)} active topic(s) not due yet")
        for topic in skipped[:_MAX_LISTED_ITEMS]:
            print(f"  {terminal_safe(topic.name, width=_NAME_COLUMN)}")
        if len(skipped) > _MAX_LISTED_ITEMS:
            print(f"  ... and {len(skipped) - _MAX_LISTED_ITEMS} more")

    if failed:
        print(f"{failed} of {len(results)} check(s) failed")
        sys.exit(1)


async def _cmd_init(topic_name: str, *, force: bool = False) -> None:
    """Run initial knowledge research for a topic.

    Delegates to ``checker.initialize_new_topic`` — the same initializer the web
    layer and the scheduler use. The CLI previously carried its own copy of that
    workflow, which claimed the topic itself, passed the fetch only two of the
    eight settings the canonical path threads through, and re-implemented the
    transition commit. Its only real job is turning the outcome into text and an
    exit code (TW-AUD-027).
    """
    from app.checker import TopicInitRefused, initialize_new_topic

    settings = load_settings()
    db_path = _open_database_for_checks(settings, force=force)

    with get_db(db_path) as conn:
        topic = get_topic_by_name(conn, topic_name)

    if topic is None:
        logger.error("Topic not found: '%s'", topic_name)
        sys.exit(1)

    topic_id = topic.id
    assert topic_id is not None
    verb = "Re-initializing" if topic.status == TopicStatus.READY else "Initializing"
    print(f"{verb} knowledge for '{terminal_safe(topic_name, width=None)}'...")

    # The status check that used to live here was a read followed by an
    # unconditional write, so two CLI runs (or a CLI racing the scheduler) could
    # both pass it. ``initialize_new_topic`` now decides ownership with one
    # conditional UPDATE and refuses out loud (AUG-288).
    try:
        await initialize_new_topic(topic, settings, db_path=db_path)
    except TopicInitRefused as exc:
        logger.error("Cannot initialize '%s': %s", topic_name, exc)
        print(f"  Cannot initialize: {exc}")
        sys.exit(1)

    with get_db(db_path) as conn:
        final = get_topic(conn, topic_id)
        knowledge = get_knowledge_state(conn, topic_id) if final is not None else None

    if final is None:
        logger.error("Topic '%s' disappeared during initialization", topic_name)
        sys.exit(1)

    if final.status == TopicStatus.READY:
        if knowledge is not None:
            print(f"  Knowledge state built ({knowledge.token_count} tokens)")
        print(f"  Topic '{terminal_safe(topic_name, width=None)}' is now READY")
        return

    if final.status == TopicStatus.NEW:
        # A re-init that found no fresh articles is not a failure: the topic keeps
        # waiting for a later cycle.
        print("  No new articles this run — topic stays NEW and will retry.")
        return

    reason = final.error_message or "unknown error"
    logger.error("Initialization failed for '%s': %s", topic_name, reason)
    print(f"  Initialization failed: {reason}")
    sys.exit(1)


def _in_docker() -> bool:
    """Best-effort container detection for the diagnostic report."""
    return os.path.exists("/.dockerenv")


def _config_error_location(exc: BaseException) -> str | None:
    """Line/column of a YAML syntax error, or ``None`` when unavailable.

    Reads only a ``MarkedYAMLError``'s ``problem_mark.line``/``.column`` — never
    the mark itself (``str(mark)``/``.get_snippet()`` render the offending
    source line) and never ``problem``/``context`` (free text that can quote a
    bad value verbatim). Safe to print.
    """
    mark = getattr(exc, "problem_mark", None)
    line = getattr(mark, "line", None)
    column = getattr(mark, "column", None)
    if not isinstance(line, int) or not isinstance(column, int):
        return None
    return f"line {line + 1}, column {column + 1}"


# Config keys that carry secrets (or are rendered specially); never dumped raw.
_SECRET_CONFIG_KEYS = frozenset({"api_key", "base_url", "urls", "webhook_urls"})


def _url_scheme(url: str) -> str | None:
    """Scheme of a configured URL, or ``None`` when it cannot be parsed.

    Notification settings accept arbitrary strings, and some of them (an
    unmatched IPv6 bracket, say) make ``urlparse`` raise. That raise happened
    outside ``doctor``'s ``load_settings`` handler, so one malformed entry
    defeated the very command meant to diagnose it (AUG-328).
    """
    try:
        return urlparse(url).scheme or "?"
    except ValueError:
        return None


def _render_config(settings: Settings) -> list[str]:
    """Build secret-safe configuration lines for ``doctor``.

    Secrets are never emitted: ``api_key`` is shown as a boolean, ``base_url``
    is redacted to scheme+host, and notification/webhook URLs are reduced to
    per-scheme counts (no host or path). All remaining settings are dumped by
    key via a *denylist* (``_SECRET_CONFIG_KEYS``), so a newly-added setting is
    surfaced automatically rather than silently dropped from bug reports.
    """
    from app.notifications import split_target

    lines: list[str] = []
    llm = settings.llm
    lines.append(f"  llm.model: {llm.model or '(unset)'}")
    key_state = "set" if llm.api_key else "not set"
    if is_api_key_env_sourced():
        key_state += " (from env)"
    lines.append(f"  llm.api_key: {key_state}")
    if llm.base_url:
        lines.append(f"  llm.base_url: {redact_url(llm.base_url)}")

    exa = settings.exa
    lines.append(f"  exa.enabled: {exa.enabled}")
    exa_key_state = "set" if exa.api_key else "not set"
    if is_exa_key_env_sourced():
        exa_key_state += " (from env)"
    lines.append(f"  exa.api_key: {exa_key_state}")
    if exa.base_url:
        lines.append(f"  exa.base_url: {redact_url(exa.base_url)}")

    for label, urls in (
        ("notifications.urls", [split_target(line)[1] for line in settings.notifications.urls]),
        ("notifications.webhook_urls", settings.notifications.webhook_urls),
    ):
        if urls:
            schemes = [_url_scheme(u) for u in urls]
            counts = Counter(s for s in schemes if s is not None)
            invalid = sum(1 for s in schemes if s is None)
            parts = [f"{scheme} x{n}" for scheme, n in sorted(counts.items())]
            if invalid:
                parts.append(f"{invalid} unparseable")
            lines.append(f"  {label}: {len(urls)} ({', '.join(parts)})")
        else:
            lines.append(f"  {label}: none")

    # Not its value: this report is pasted into public issues, and the app behind that
    # address has no login of its own.
    lines.append(f"  public_url: {'set' if settings.public_url else 'not set'}")
    lines.append(f"  is_configured: {'yes' if settings.is_configured() else 'no'}")

    dumped = settings.model_dump()
    for key, value in dumped.items():
        if key in ("llm", "notifications", "exa", "public_url"):
            continue  # rendered above
        if isinstance(value, (str, int, float, bool)):
            lines.append(f"  {key}: {value}")
    # Nested llm.* scalars beyond the three handled above (forward-compatible).
    for key, value in (dumped.get("llm") or {}).items():
        if key in _SECRET_CONFIG_KEYS or key == "model":
            continue
        if isinstance(value, (str, int, float, bool)):
            lines.append(f"  llm.{key}: {value}")
    return lines


def _render_topics(conn: sqlite3.Connection) -> list[str]:
    """Per-status topic counts; degrades to 'unavailable' if the table is absent."""
    try:
        topics = list_topics(conn)
    except sqlite3.Error:
        return ["  topics: unavailable"]
    counts = Counter(t.status.value for t in topics)
    summary = ", ".join(f"{status.value} {counts.get(status.value, 0)}" for status in TopicStatus)
    return [f"  topics: {summary}"]


def _render_feeds(conn: sqlite3.Connection, settings: Settings) -> list[str]:
    """Feed-health summary with redacted failing-feed URLs; degrades cleanly.

    Only feeds a topic currently monitors are counted and listed. ``feed_health``
    has no topic column, so a removed manual feed, a renamed AUTO query or a
    deleted topic leaves its row behind, and reporting those as live failures
    told the user sources they no longer monitor are breaking (AUG-148). They are
    kept as history until the daily cleanup prunes them, and named as such rather
    than dropped silently.
    """
    from app.scraping.exa import exa_search_endpoint
    from app.scraping.routing import topic_owned_feed_urls

    try:
        feeds = list_all_feed_health(conn)
        endpoint = exa_search_endpoint(settings.exa)
        owned = {url for topic in list_topics(conn) for url in topic_owned_feed_urls(topic, endpoint)}
    except sqlite3.Error:
        return ["  feeds: unavailable"]
    monitored = [f for f in feeds if f.feed_url in owned]
    failing = [f for f in monitored if f.consecutive_failures > 0]
    ok = len(monitored) - len(failing)
    retired = len(feeds) - len(monitored)
    summary = f"  feeds: {ok} OK / {len(failing)} failing"
    lines = [f"{summary} ({retired} no longer monitored)" if retired else summary]
    # A bounded sample plus an omitted count: an OPML import admits 500 topics at
    # a time, so the unbounded loop this replaces could bury the summary under hundreds of URLs and push far more
    # feed metadata into a pasted bug report than troubleshooting needs (AUG-332).
    for feed in failing[:_MAX_LISTED_ITEMS]:
        url = terminal_safe(redact_url(feed.feed_url), width=_FEED_URL_WIDTH)
        lines.append(f"    failing: {url} (x{feed.consecutive_failures})")
    if len(failing) > _MAX_LISTED_ITEMS:
        lines.append(f"    ... and {len(failing) - _MAX_LISTED_ITEMS} more failing feed(s)")
    return lines


def _format_counts(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{terminal_safe(label, width=40)} {n}" for label, n in counts.items()) or "none"


def _render_checks(conn: sqlite3.Connection) -> list[str]:
    """Last check, and how the last 24 hours of checks ended; degrades cleanly."""
    try:
        checks = get_check_diagnostics(conn)
    except sqlite3.Error:
        return ["  checks: unavailable"]
    return [
        f"  last check: {checks['last_checked_at'] or 'never'}",
        f"  check errors (24 h): {_format_counts(checks['stage_errors'])}",
        f"  check outcomes (24 h): {_format_counts(checks['dispositions'])}",
    ]


def _render_deliveries(conn: sqlite3.Connection) -> list[str]:
    """Deliveries still owed and given up on; degrades cleanly."""
    try:
        by_channel = count_deliveries_by_status(conn)
    except sqlite3.Error:
        return ["  deliveries: unavailable"]
    lines = []
    for channel, counts in by_channel.items():
        # A claimed row still owes its delivery, so it counts as pending here.
        pending = counts.get(DeliveryStatus.PENDING, 0) + counts.get(DeliveryStatus.SENDING, 0)
        lines.append(f"  {channel}: {pending} pending, {counts.get(DeliveryStatus.ABANDONED, 0)} abandoned")
    return lines


def _render_storage(db_path: Path) -> list[str]:
    """Database size and whether this account can write beside it."""
    # The WAL holds commits not yet folded into the main file, and can dwarf it.
    size = db_path.stat().st_size
    wal = db_path.with_name(db_path.name + "-wal")
    if wal.exists():
        size += wal.stat().st_size
    writable = os.access(db_path, os.W_OK) and os.access(db_path.parent, os.W_OK)
    return [f"  size: {size / 1_048_576:.1f} MB", f"  data directory writable: {'yes' if writable else 'no'}"]


def _render_monitoring(db_path: Path) -> list[str]:
    """The running server's own monitoring verdict, from its ``/health``.

    Asked only when a server holds this database's scheduler lock (or the platform
    cannot tell), so an unrelated instance on the same port is not reported as this
    one. Job errors are left out: their text can quote a URL.
    """
    from app.scheduler import scheduler_lease_held

    if scheduler_lease_held(db_path) is False:
        return ["monitoring: stopped (no running server is checking topics in this database)"]
    unavailable = f"monitoring: unknown (no usable answer from {_LOCAL_HEALTH_URL})"
    try:
        # trust_env off: a proxy configured for feeds must not receive a loopback URL.
        scheduler = httpx.get(_LOCAL_HEALTH_URL, timeout=3, trust_env=False).json()["scheduler"]
        state, last_cycle, jobs = scheduler["monitoring"], scheduler["last_cycle_at"], scheduler["jobs"]
        failing = {name: job["consecutive_failures"] for name, job in jobs.items() if job["consecutive_failures"]}
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        # Down, still starting, on another port, or something else entirely is there.
        return [unavailable]
    lines = [f"monitoring: {terminal_safe(str(state), width=40)}"]
    lines.append(f"  last cycle: {terminal_safe(str(last_cycle or 'never'), width=40)}")
    if failing:
        lines.append(f"  failing jobs: {_format_counts(failing)}")
    return lines


def _render_database(settings: Settings) -> list[str]:
    """Build read-only database diagnostics.

    Opens the DB ``mode=ro`` and never creates or migrates it (no ``get_db`` /
    ``init_db``). Reading an *existing* WAL database via ``mode=ro`` may create
    transient ``-wal`` / ``-shm`` sidecars — acceptable and unavoidable for a
    live-correct read — but this never creates the primary ``.db`` or its parent
    directory, nor mutates existing content.
    """
    db_path = resolve_db_path(settings)
    lines = [f"database: {db_path}"]
    if not db_path.exists():
        lines.append("  unavailable (file not found)")
        return lines
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        lines.append(f"  schema: {get_schema_version(conn)}")
        lines.extend(_render_storage(db_path))
        lines.extend(_render_topics(conn))
        lines.extend(_render_feeds(conn, settings))
        lines.extend(_render_checks(conn))
        lines.extend(_render_deliveries(conn))
    except sqlite3.Error as exc:
        lines.append(f"  unavailable ({exc})")
    finally:
        if conn is not None:
            conn.close()
    return lines


def _cmd_doctor() -> None:
    """Print a secret-safe diagnostic report for bug reports.

    Read-only with respect to the primary database: never calls
    ``init_db`` / ``get_db`` / ``run_migrations`` (each would ``mkdir`` ``data/``
    and create a WAL ``.db``). Safe to run against a live server.
    """
    from app import __version__

    print(f"version: {__version__}")
    print(f"python: {platform.python_version()}")
    print(f"os: {platform.platform()}")
    print(f"deployment: {'docker' if _in_docker() else 'local'}")

    try:
        settings = load_settings()
    except Exception as exc:  # noqa: BLE001 - diagnostics must never crash
        # str(exc) is unsafe here: PyYAML embeds a snippet of the offending
        # source line and Pydantic's ValidationError echoes each failing
        # field's raw input value — either can reproduce an api_key or
        # notification/webhook URL straight from a malformed config line into
        # what README tells users to paste into bug reports (AUG-009). Only
        # the exception type, config path, and a YAML mark's line/column
        # (never its snippet or the surrounding free text) are safe to print.
        print(f"configuration: unavailable ({type(exc).__name__}, {DEFAULT_CONFIG_PATH})")
        location = _config_error_location(exc)
        if location:
            print(f"  at: {location}")
        return

    print("configuration:")
    for line in _render_config(settings):
        print(line)
    for line in _render_database(settings):
        print(line)
    for line in _render_monitoring(resolve_db_path(settings)):
        print(line)


def _cmd_backup(destination: str | None) -> None:
    """Write a verified copy of the database, safely beside a running server."""
    db_path = resolve_db_path(load_settings())
    if not db_path.exists():
        print(f"No database found at {db_path}", file=sys.stderr)
        sys.exit(1)
    try:
        created = create_manual_backup(db_path, Path(destination).expanduser() if destination else None)
    except (OSError, sqlite3.Error, BackupVerificationError) as exc:
        print(f"Backup failed: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"Backup written to {created}")


def _cmd_list() -> None:
    """List all topics with their status."""
    db_path = _open_database(load_settings())

    with get_db(db_path) as conn:
        topics = list_topics(conn)

    if not topics:
        print("No topics configured.")
        return

    print(f"{'Name':<30} {'Status':<15} {'Active':<8} {'Interval':<10}")
    print("-" * 63)
    for topic in topics:
        active = "yes" if topic.is_active else "no"
        if topic.check_interval_minutes:
            from app.interval import format_interval

            interval = format_interval(topic.check_interval_minutes)
        else:
            interval = "default"
        name = terminal_safe(topic.name, width=_NAME_COLUMN)
        padding = " " * (_NAME_COLUMN - display_width(name))
        print(f"{name}{padding} {topic.status.value:<15} {active:<8} {interval:<10}")


def main() -> None:
    """CLI entrypoint."""
    from app import __version__

    parser = argparse.ArgumentParser(
        prog="topic-watch",
        description=f"Topic Watch — AI-powered news monitoring\n\n{CONCURRENCY_WARNING}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"topic-watch {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    force_help = "Run even though a server is using this database"

    # check <topic_name>
    check_parser = subparsers.add_parser(
        "check",
        help="Check a single topic for new information",
        description=CONCURRENCY_WARNING,
    )
    check_parser.add_argument("topic_name", help="Name of the topic to check")
    check_parser.add_argument("--force", action="store_true", help=force_help)

    # check-all
    check_all_parser = subparsers.add_parser(
        "check-all",
        # The command runs one scheduler cycle: active READY topics whose interval
        # has elapsed. It never forced every active topic through the pipeline, and
        # saying it did made a partial run look complete (AUG-076).
        help="Check every active topic that is due for a check",
        description=(
            "Checks every active topic whose check interval has elapsed, and lists the "
            f"active topics it left alone because they are not due yet.\n\n{CONCURRENCY_WARNING}"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    check_all_parser.add_argument("--force", action="store_true", help=force_help)

    # init <topic_name>
    init_parser = subparsers.add_parser(
        "init",
        help="Run initial knowledge research for a topic",
        description=CONCURRENCY_WARNING,
    )
    init_parser.add_argument("topic_name", help="Name of the topic to initialize")
    init_parser.add_argument("--force", action="store_true", help=force_help)

    # list
    subparsers.add_parser("list", help="List all topics and their status")

    # doctor
    subparsers.add_parser("doctor", help="Print a secret-safe diagnostic report for bug reports")

    # backup [path]
    backup_parser = subparsers.add_parser(
        "backup",
        help="Write a verified copy of the database",
        description="Writes a verified copy of the database. Safe to run while the server is running.",
    )
    backup_parser.add_argument(
        "path",
        nargs="?",
        help="File to create, or a directory to write into (default: backups/ beside the database)",
    )

    args = parser.parse_args()
    setup_logging()

    if args.command == "check":
        asyncio.run(_cmd_check(args.topic_name, force=args.force))
    elif args.command == "check-all":
        asyncio.run(_cmd_check_all(force=args.force))
    elif args.command == "init":
        asyncio.run(_cmd_init(args.topic_name, force=args.force))
    elif args.command == "list":
        _cmd_list()
    elif args.command == "doctor":
        _cmd_doctor()
    elif args.command == "backup":
        _cmd_backup(args.path)


if __name__ == "__main__":
    main()
