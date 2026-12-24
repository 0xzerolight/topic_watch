"""Dashboard, health check, and topic search routes."""

import sqlite3

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse

from app.config import Settings
from app.crud import (
    count_abandoned_deliveries,
    get_dashboard_data,
    get_dashboard_stats,
    get_token_usage_30d,
    llm_tokens_this_month,
    next_check_at,
    search_dashboard_data,
)
from app.models import normalize_tag
from app.scheduler import scheduler_health
from app.web.dependencies import get_db_conn, get_settings
from app.web.routers import background
from app.web.routers.templates import templates

router = APIRouter()

# OPML import banners (AUG-197) are bounded so a pathological message can't
# visually flood the dashboard.
_MAX_DASHBOARD_MSG_LEN = 300


def _with_next_check(topic_data: list[dict], settings: Settings) -> list[dict]:
    """Add when each listed topic is due next; the interval default lives in settings, not the database."""
    default_interval = settings.check_interval_minutes
    return [
        {**item, "next_check_at": next_check_at(item["topic"], item["schedule_anchor"], default_interval)}
        for item in topic_data
    ]


@router.get("/health")
async def health_check(conn: sqlite3.Connection = Depends(get_db_conn, scope="function")):
    """Health check endpoint for load balancers and container orchestrators.

    ``status`` stays liveness — this process answered, and its database is
    reachable. The ``scheduler`` block reports whether background monitoring is
    actually happening: a process whose check cycle had been failing every
    minute for days used to report a bare ``ok``, because every scheduled
    callback catches its own failures and returns normally (TW-AUD-008). The
    status code is deliberately unchanged by it, so a container healthcheck
    never restarts a serviceable web process over a feed outage.
    """
    topic_count = conn.execute("SELECT COUNT(*) FROM topics").fetchone()[0]
    return {"status": "ok", "topics": topic_count, "scheduler": scheduler_health()}


@router.get("/", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
    settings: Settings = Depends(get_settings),
    tag: str | None = None,
    error: str | None = None,
    msg: str | None = None,
):
    """Dashboard showing all topics with status and last check time."""
    topic_data = get_dashboard_data(conn)

    # Collect all unique tags across all topics for the filter bar
    all_tags: list[str] = []
    seen: set[str] = set()
    for item in topic_data:
        for t in item["topic"].tags:
            if t not in seen:
                all_tags.append(t)
                seen.add(t)
    all_tags.sort()

    # Filter topic_data by tag if requested. Stored tags are already
    # canonicalized (AUG-338); normalizing the incoming param too means a
    # hand-typed ?tag= with odd spacing or Unicode form still matches.
    if tag:
        tag = normalize_tag(tag)
        topic_data = [item for item in topic_data if tag in item["topic"].tags]

    status_counts = {"ready": 0, "researching": 0, "error": 0, "new": 0}
    for item in topic_data:
        status_counts[item["topic"].status.value] += 1

    # Dashboard stats: a handful of COUNT/MAX subqueries over topics + check_results,
    # run only on this page load. Query directly so the numbers are always fresh
    # (a TTL cache here lagged every stat card for up to 60s after any mutation).
    stats = get_dashboard_stats(conn)

    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "topic_data": _with_next_check(topic_data, settings),
            "topics_in_progress": await background.topic_ids_in_progress(conn),
            "status_counts": status_counts,
            "all_tags": all_tags,
            "active_tag": tag,
            "stats": stats,
            "token_usage_30d": get_token_usage_30d(conn),
            "abandoned_deliveries": count_abandoned_deliveries(conn),
            "monitoring": scheduler_health()["monitoring"],
            "has_notification_target": bool(settings.notifications.urls or settings.notifications.webhook_urls),
            "llm_tokens_used": llm_tokens_this_month(conn),
            "llm_token_limit": settings.llm_monthly_token_limit,
            "error": error,
            "msg": msg[:_MAX_DASHBOARD_MSG_LEN] if msg else None,
        },
    )


@router.get("/topics/search", response_class=HTMLResponse)
async def search_topics(
    request: Request,
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
    q: str = "",
    status: str = "all",
    tag: str = "",
    settings: Settings = Depends(get_settings),
):
    """HTMX partial: filtered topic list for search/filter.

    ``tag`` carries the dashboard's active tag chip (AUG-220): without it, a
    search or status change replaced the list with globally-scoped results
    while the chip and tag-scoped counts stayed as they were.
    """
    topic_data = search_dashboard_data(
        conn,
        query=q if q.strip() else None,
        status=status if status != "all" else None,
    )
    if tag:
        tag = normalize_tag(tag)
        topic_data = [item for item in topic_data if tag in item["topic"].tags]
    return templates.TemplateResponse(
        request,
        "_topic_list.html",
        {
            "topic_data": _with_next_check(topic_data, settings),
            "topics_in_progress": await background.topic_ids_in_progress(conn),
        },
    )
