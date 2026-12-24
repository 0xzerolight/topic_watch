"""The 30-day activity totals and the thin-baseline notice."""

import sqlite3
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from app import crud
from app.config import Settings
from app.main import app
from app.models import CheckResult, KnowledgeRevision, KnowledgeRevisionSource, Topic, TopicStatus
from app.web.dependencies import get_db_conn, get_settings

NOTICE = "The first research found too little"


@pytest.fixture
async def client(db_conn: sqlite3.Connection) -> AsyncGenerator[httpx.AsyncClient, None]:
    app.dependency_overrides[get_db_conn] = lambda: db_conn
    app.dependency_overrides[get_settings] = lambda: Settings()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


def _topic(conn: sqlite3.Connection, name: str, status: TopicStatus = TopicStatus.READY) -> int:
    topic = crud.create_topic(conn, Topic(name=name, description="d", status=status))
    conn.commit()
    assert topic.id is not None
    return topic.id


def _check(conn: sqlite3.Connection, topic_id: int, *, days_ago: int, tokens: int, new: bool = False) -> None:
    crud.create_check_result(
        conn,
        CheckResult(
            topic_id=topic_id,
            checked_at=datetime.now(UTC) - timedelta(days=days_ago),
            has_new_info=new,
            prompt_tokens=tokens - 1,
            completion_tokens=1,
        ),
    )
    conn.commit()


def _revision(conn: sqlite3.Connection, topic_id: int, source: KnowledgeRevisionSource) -> None:
    crud.create_knowledge_revision(
        conn, KnowledgeRevision(topic_id=topic_id, summary_text="s", token_count=1, source=source)
    )
    conn.commit()


class TestActivityTotals:
    def test_topic_activity_counts_the_last_30_days(self, db_conn) -> None:
        topic_id, other = _topic(db_conn, "A"), _topic(db_conn, "B")
        _check(db_conn, topic_id, days_ago=1, tokens=100, new=True)
        _check(db_conn, topic_id, days_ago=29, tokens=20)
        _check(db_conn, topic_id, days_ago=31, tokens=5000, new=True)
        _check(db_conn, other, days_ago=1, tokens=7)
        assert crud.get_topic_activity_30d(db_conn, topic_id) == (2, 1, 120)
        assert crud.get_topic_activity_30d(db_conn, 999) == (0, 0, 0)

    def test_dashboard_tokens_and_the_topic_that_used_most(self, db_conn) -> None:
        assert crud.get_token_usage_30d(db_conn) == (0, None)
        first, second = _topic(db_conn, "A"), _topic(db_conn, "B")
        assert crud.get_token_usage_30d(db_conn) == (0, None)
        _check(db_conn, first, days_ago=2, tokens=60)
        _check(db_conn, second, days_ago=2, tokens=50)
        _check(db_conn, second, days_ago=3, tokens=50)
        _check(db_conn, first, days_ago=40, tokens=9000)
        assert crud.get_token_usage_30d(db_conn) == (160, "B")

    @pytest.mark.parametrize("sql", ["_TOPIC_ACTIVITY_SQL", "_USAGE_BY_TOPIC_SQL"])
    def test_queries_use_an_index_on_the_cutoff(self, db_conn, sql) -> None:
        params = {"topic_id": 1, "cutoff": "2026-01-01"}
        plan = [row["detail"] for row in db_conn.execute(f"EXPLAIN QUERY PLAN {getattr(crud, sql)}", params)]
        checks = [step for step in plan if "check_results" in step or " cr " in f"{step} "]
        assert checks and all(step.startswith("SEARCH") and "checked_at>" in step for step in checks), plan

    async def test_shown_on_the_topic_page(self, client, db_conn) -> None:
        topic_id = _topic(db_conn, "A")
        assert "Last 30 days" not in (await client.get(f"/topics/{topic_id}")).text
        _check(db_conn, topic_id, days_ago=1, tokens=1200, new=True)
        _check(db_conn, topic_id, days_ago=2, tokens=34)
        text = " ".join((await client.get(f"/topics/{topic_id}")).text.split())
        assert "Last 30 days: 2 checks &middot; 1 new info &middot; 1,234 tokens" in text

    async def test_shown_on_the_dashboard(self, client, db_conn) -> None:
        topic_id = _topic(db_conn, "Rust <3")
        text = (await client.get("/")).text
        assert "Tokens &middot; 30d" in text
        assert "none used" in text
        _check(db_conn, topic_id, days_ago=1, tokens=1234)
        text = (await client.get("/")).text
        assert "1,234" in text
        assert "most: Rust &lt;3" in text


class TestThinBaselineNotice:
    async def test_only_while_the_flagged_init_is_newest(self, client, db_conn) -> None:
        topic_id = _topic(db_conn, "A")
        url = f"/topics/{topic_id}"
        assert NOTICE not in (await client.get(url)).text

        _revision(db_conn, topic_id, KnowledgeRevisionSource.INIT)
        assert NOTICE not in (await client.get(url)).text

        crud.flag_thin_baseline(db_conn, topic_id)
        db_conn.commit()
        page = (await client.get(url)).text
        assert NOTICE in page
        notice = page[page.index('id="thin-baseline"') :].split("</div>")[0]
        assert f'action="{url}/init"' in notice
        assert 'name="csrf_token"' in notice

        _revision(db_conn, topic_id, KnowledgeRevisionSource.UPDATE)
        assert NOTICE not in (await client.get(url)).text

    async def test_hidden_while_research_is_running_again(self, client, db_conn) -> None:
        topic_id = _topic(db_conn, "A", status=TopicStatus.RESEARCHING)
        _revision(db_conn, topic_id, KnowledgeRevisionSource.INIT)
        crud.flag_thin_baseline(db_conn, topic_id)
        db_conn.commit()
        assert NOTICE not in (await client.get(f"/topics/{topic_id}")).text
