"""LLM Budget Cap: the monthly token ledger, the scheduler gates, the alert and the dashboard line."""

import asyncio
import sqlite3
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from instructor.core import InstructorRetryException
from litellm import Usage
from pydantic import ValidationError

from app import checker
from app.analysis.knowledge import KnowledgeUpdatePlan
from app.analysis.llm import NoveltyResult, TokenUsage
from app.checker import CheckRunFailed, check_all_topics, check_topic, initialize_new_topic, run_bounded_check
from app.config import LLMSettings, NotificationSettings, Settings, load_settings
from app.crud import (
    add_llm_usage,
    create_check_result,
    create_topic,
    get_topic,
    list_check_results,
    llm_tokens_this_month,
)
from app.database import get_connection, init_db
from app.main import app
from app.models import Article, CheckResult, NotificationDelivery, Topic, TopicStatus
from app.scheduler import _init_new_topics, _scheduled_check
from app.scraping import FetchResult
from app.web.dependencies import get_db_conn, get_settings
from app.webhooks import WebhookOutcome

_ARTICLE = Article(id=1, topic_id=1, title="T", url="https://example.com/a", content_hash="h", source_feed="f")


def _make_settings(**overrides) -> Settings:
    defaults: dict = {
        "llm": LLMSettings(model="openai/gpt-4o-mini", api_key="test-key"),
        "notifications": NotificationSettings(urls=["json://one.example", "json://two.example"]),
        "silence_heartbeat_checks": 0,
        "llm_monthly_token_limit": 1000,
    }
    return Settings(**{**defaults, **overrides})


def _make_topic(conn: sqlite3.Connection, name: str = "Topic", status: TopicStatus = TopicStatus.READY) -> Topic:
    topic = create_topic(conn, Topic(name=name, description="d", feed_urls=["https://e.com/f.xml"], status=status))
    conn.commit()
    return topic


def _spend(conn: sqlite3.Connection, tokens: int, at: datetime | None = None) -> None:
    add_llm_usage(conn, tokens, 0, at or datetime.now(UTC))
    conn.commit()


def _failed_call(prompt: int, completion: int) -> InstructorRetryException:
    return InstructorRetryException(
        n_attempts=2,
        total_usage=Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion),
    )


def _fetch(*articles: Article):
    return patch(
        "app.checker.fetch_new_articles_for_topic",
        new_callable=AsyncMock,
        return_value=FetchResult(articles=list(articles), total_feed_entries=len(articles), feeds_total=1),
    )


def _analysis(**fields):
    defaults = {"has_new_info": True, "summary": "News", "confidence": 0.9, "relevance": 0.9}
    novelty = NoveltyResult(**{**defaults, **fields})
    return patch("app.checker.analyze_articles", new_callable=AsyncMock, return_value=novelty)


def _plan(prompt: int, completion: int) -> KnowledgeUpdatePlan:
    return KnowledgeUpdatePlan(
        summary_text="state", token_count=1, usage=TokenUsage(prompt, completion), sufficient_data=True
    )


def _sender() -> AsyncMock:
    async def _send(title: str, body: str, url: str, timeout_s: float) -> NotificationDelivery:
        return NotificationDelivery(url=url, ok=True)

    return AsyncMock(side_effect=_send)


class TestMigration039:
    def test_registered(self) -> None:
        from app.migrations import MIGRATIONS

        versions = [m[0] for m in MIGRATIONS]
        assert versions == sorted(versions)
        assert 39 in versions

    def test_backfills_monthly_totals_and_reruns_safely(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import app.migrations as migrations_mod

        real = list(migrations_mod.MIGRATIONS)
        path = tmp_path / "old.db"
        monkeypatch.setattr(migrations_mod, "MIGRATIONS", [m for m in real if m[0] < 39])
        init_db(path)
        conn = get_connection(path)
        topic = _make_topic(conn)
        conn.executemany(
            "INSERT INTO check_results (topic_id, checked_at, prompt_tokens, completion_tokens) VALUES (?, ?, ?, ?)",
            [
                (topic.id, "2026-01-10T00:00:00+00:00", 10, 1),
                (topic.id, "2026-01-20T00:00:00+00:00", 20, 2),
                # 23:30 on January 31 in UTC.
                (topic.id, "2026-02-01T01:30:00+02:00", 40, 4),
                (topic.id, "2026-02-02T00:00:00+00:00", 100, 5),
                (topic.id, "2026-03-02T00:00:00+00:00", 0, 0),
            ],
        )
        conn.commit()
        conn.close()

        monkeypatch.setattr(migrations_mod, "MIGRATIONS", real)
        init_db(path)
        conn = get_connection(path)
        try:
            from app.migrations.m039_llm_usage import up

            up(conn)
            rows = conn.execute("SELECT * FROM llm_usage ORDER BY month").fetchall()
        finally:
            conn.close()
        assert [tuple(row) for row in rows] == [("2026-01", 70, 7, None), ("2026-02", 100, 5, None)]


class TestLedger:
    def test_usage_adds_up_per_utc_month(self, db_conn: sqlite3.Connection) -> None:
        january = datetime(2026, 1, 31, 23, 59, tzinfo=UTC)
        february = datetime(2026, 2, 1, tzinfo=UTC)
        add_llm_usage(db_conn, 10, 1, january)
        add_llm_usage(db_conn, 20, 2, january)
        add_llm_usage(db_conn, 5, 0, february)
        assert llm_tokens_this_month(db_conn, january) == 33
        assert llm_tokens_this_month(db_conn, february) == 5
        assert llm_tokens_this_month(db_conn, datetime(2026, 3, 1, tzinfo=UTC)) == 0

    def test_a_recorded_check_reaches_the_ledger_in_the_same_transaction(self, db_conn: sqlite3.Connection) -> None:
        topic = _make_topic(db_conn)
        create_check_result(db_conn, CheckResult(topic_id=topic.id, prompt_tokens=7, completion_tokens=3))
        assert llm_tokens_this_month(db_conn) == 10
        db_conn.rollback()
        assert llm_tokens_this_month(db_conn) == 0

    async def test_check_counts_analysis_and_merge(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        topic = _make_topic(db_conn)
        with (
            _fetch(_ARTICLE),
            _analysis(prompt_tokens=100, completion_tokens=10),
            patch("app.checker.prepare_knowledge_update", new_callable=AsyncMock, return_value=_plan(50, 5)),
            patch("app.checker.send_single_notification", _sender()),
        ):
            result = await check_topic(topic, _make_settings(), db_path=db_path)
        assert result.id is not None
        assert llm_tokens_this_month(db_conn) == 165

    async def test_failed_analysis_counts(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        topic = _make_topic(db_conn)
        with _fetch(_ARTICLE), _analysis(has_new_info=False, error="boom", prompt_tokens=100, completion_tokens=10):
            await check_topic(topic, _make_settings(), db_path=db_path)
        assert llm_tokens_this_month(db_conn) == 110

    async def test_failed_merge_counts_on_the_check_and_the_ledger(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        topic = _make_topic(db_conn)
        with (
            _fetch(_ARTICLE),
            _analysis(prompt_tokens=100, completion_tokens=10),
            patch("app.checker.prepare_knowledge_update", new_callable=AsyncMock, side_effect=_failed_call(40, 4)),
            patch("app.checker.send_single_notification", _sender()),
        ):
            result = await check_topic(topic, _make_settings(), db_path=db_path)
        assert (result.prompt_tokens, result.completion_tokens) == (140, 14)
        assert llm_tokens_this_month(db_conn) == 154

    async def test_a_check_that_times_out_in_the_merge_keeps_its_analysis_cost(
        self, db_conn: sqlite3.Connection, db_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        topic = _make_topic(db_conn)

        async def _hang(*args, **kwargs):
            await asyncio.sleep(9999)

        monkeypatch.setattr(checker, "CHECK_TIMEOUT_SECONDS", 0.2)
        with (
            _fetch(_ARTICLE),
            _analysis(prompt_tokens=100, completion_tokens=10),
            patch("app.checker.prepare_knowledge_update", side_effect=_hang),
            pytest.raises(CheckRunFailed),
        ):
            await run_bounded_check(topic, _make_settings(), db_path=db_path)
        assert llm_tokens_this_month(db_conn) == 110

    @pytest.mark.parametrize(
        "error", [checker.CheckTransitionAborted("moved"), sqlite3.OperationalError("disk is full")]
    )
    async def test_a_check_whose_commit_fails_still_counts(
        self, db_conn: sqlite3.Connection, db_path: Path, error: Exception
    ) -> None:
        topic = _make_topic(db_conn)
        with (
            _fetch(_ARTICLE),
            _analysis(has_new_info=False, prompt_tokens=100, completion_tokens=10),
            patch("app.checker.mark_articles_processed", side_effect=error),
        ):
            if isinstance(error, checker.CheckTransitionAborted):
                await check_topic(topic, _make_settings(), db_path=db_path)
            else:
                with pytest.raises(sqlite3.OperationalError):
                    await check_topic(topic, _make_settings(), db_path=db_path)
        assert list_check_results(db_conn, topic.id) == []
        assert llm_tokens_this_month(db_conn) == 110

    async def test_init_counts(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        topic = _make_topic(db_conn, status=TopicStatus.NEW)
        with (
            _fetch(_ARTICLE),
            patch("app.checker.prepare_initial_knowledge", new_callable=AsyncMock, return_value=_plan(300, 30)),
        ):
            await initialize_new_topic(topic, _make_settings(), db_path=db_path)
        assert get_topic(db_conn, topic.id).status is TopicStatus.READY
        assert llm_tokens_this_month(db_conn) == 330

    async def test_failed_init_call_counts(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        topic = _make_topic(db_conn, status=TopicStatus.NEW)
        with (
            _fetch(_ARTICLE),
            patch("app.checker.prepare_initial_knowledge", new_callable=AsyncMock, side_effect=_failed_call(200, 20)),
        ):
            await initialize_new_topic(topic, _make_settings(), db_path=db_path)
        assert get_topic(db_conn, topic.id).status is TopicStatus.ERROR
        assert llm_tokens_this_month(db_conn) == 220

    async def test_init_whose_commit_is_refused_counts_once(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        topic = _make_topic(db_conn, status=TopicStatus.NEW)
        with (
            _fetch(_ARTICLE),
            patch("app.checker.prepare_initial_knowledge", new_callable=AsyncMock, return_value=_plan(300, 30)),
            patch("app.checker.apply_knowledge_update", return_value=False),
        ):
            await initialize_new_topic(topic, _make_settings(), db_path=db_path)
        assert get_topic(db_conn, topic.id).status is TopicStatus.ERROR
        assert llm_tokens_this_month(db_conn) == 330


class TestScheduledGate:
    async def _tick(self, settings: Settings, db_path: Path, send: AsyncMock | None = None) -> tuple:
        """One scheduler tick. Returns the mocks a check and an init would have called."""
        with (
            patch("app.checker.check_topic", new_callable=AsyncMock, return_value=CheckResult(topic_id=1)) as check,
            patch("app.scheduler.initialize_new_topic", new_callable=AsyncMock) as init,
            patch("app.checker.send_single_notification", send or _sender()),
        ):
            await _scheduled_check(settings, db_path)
        return check, init

    async def test_over_the_limit_nothing_scheduled_calls_the_llm(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        ready = _make_topic(db_conn, "Ready")
        new = _make_topic(db_conn, "New", TopicStatus.NEW)
        _spend(db_conn, 1000)
        check, init = await self._tick(_make_settings(), db_path)
        check.assert_not_awaited()
        init.assert_not_awaited()
        assert get_topic(db_conn, ready.id).is_active
        assert get_topic(db_conn, new.id).status is TopicStatus.NEW

    @pytest.mark.parametrize(("spent", "limit"), [(999, 1000), (10**9, 0)])
    async def test_under_the_limit_or_switched_off_everything_runs(
        self, db_conn: sqlite3.Connection, db_path: Path, spent: int, limit: int
    ) -> None:
        _make_topic(db_conn, "Ready")
        _make_topic(db_conn, "New", TopicStatus.NEW)
        _spend(db_conn, spent)
        send = _sender()
        check, init = await self._tick(_make_settings(llm_monthly_token_limit=limit), db_path, send)
        check.assert_awaited_once()
        init.assert_awaited_once()
        send.assert_not_awaited()

    async def test_last_months_spend_does_not_hold_this_month(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        _make_topic(db_conn)
        _spend(db_conn, 5000, datetime(2020, 1, 1, tzinfo=UTC))
        check, _ = await self._tick(_make_settings(), db_path)
        check.assert_awaited_once()

    async def test_retry_drains_still_run(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        _make_topic(db_conn)
        _spend(db_conn, 1000)
        with (
            _fetch(),
            patch("app.checker.retry_pending_notifications", new_callable=AsyncMock) as notifications,
            patch("app.checker.retry_pending_webhooks", new_callable=AsyncMock) as webhooks,
            patch("app.checker.retry_pending_check_intents", new_callable=AsyncMock) as intents,
        ):
            await _scheduled_check(_make_settings(), db_path)
        notifications.assert_awaited_once()
        webhooks.assert_awaited_once()
        intents.assert_awaited_once()

    async def test_a_manual_check_all_is_not_held(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        _make_topic(db_conn)
        _spend(db_conn, 1000)
        with _fetch():
            results = await check_all_topics(_make_settings(), db_path)
        assert len(results) == 1

    async def test_init_gate_reads_the_ledger_itself(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        """A cycle earlier in the same tick may be what crossed the limit."""
        _make_topic(db_conn, status=TopicStatus.NEW)
        _spend(db_conn, 1000)
        with patch("app.scheduler.initialize_new_topic", new_callable=AsyncMock) as init:
            await _init_new_topics(_make_settings(), db_path)
        init.assert_not_awaited()

    async def test_one_alert_a_month_to_every_target(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        _make_topic(db_conn)
        _spend(db_conn, 1234)
        send = _sender()
        for _ in range(3):
            await self._tick(_make_settings(), db_path, send)
        assert sorted(call.args[2] for call in send.await_args_list) == ["json://one.example", "json://two.example"]
        body = send.await_args_list[0].args[1]
        assert "1,234" in body
        assert "1,000" in body
        assert "imported topics still waiting" in body
        assert "research of a topic you add yourself still work" in body
        rows = db_conn.execute("SELECT kind, status, check_result_id FROM pending_notifications").fetchall()
        assert [tuple(row) for row in rows] == [("llm_budget", "sent", None)] * 2

        # The next month is a new latch.
        db_conn.execute("UPDATE llm_usage SET month = '2020-01'")
        _spend(db_conn, 1234)
        await self._tick(_make_settings(), db_path, send)
        assert send.await_count == 4

    async def test_the_alert_is_recorded_before_it_is_sent(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        """A process that dies before the drain leaves the alert to the next one."""
        _make_topic(db_conn)
        _spend(db_conn, 1000)
        with _fetch(), patch("app.checker.retry_pending_notifications", side_effect=RuntimeError("killed")):
            await _scheduled_check(_make_settings(), db_path)
        assert db_conn.execute("SELECT COUNT(*) FROM pending_notifications WHERE status = 'pending'").fetchone()[0] == 2
        send = _sender()
        await self._tick(_make_settings(), db_path, send)
        assert send.await_count == 2

    async def test_webhooks_get_the_alert_too(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        _make_topic(db_conn)
        _spend(db_conn, 1234)
        settings = _make_settings(
            notifications=NotificationSettings(webhook_urls=["https://h.example/hook"]),
            public_url="https://watch.example",
        )
        with patch(
            "app.webhooks.send_webhook", new_callable=AsyncMock, return_value=WebhookOutcome(ok=True, status=200)
        ) as post:
            for _ in range(3):
                await self._tick(settings, db_path)
        post.assert_awaited_once()
        url, payload = post.await_args.args
        assert url == "https://h.example/hook"
        # The row borrows a topic, but the message is about none.
        assert {key: payload[key] for key in ("event", "topic_id", "check_result_id", "topic")} == {
            "event": "llm_budget",
            "topic_id": None,
            "check_result_id": None,
            "topic": None,
        }
        assert "topic_url" not in payload
        assert "1,234" in payload["summary"]
        assert tuple(db_conn.execute("SELECT kind, status FROM pending_webhooks").fetchone()) == ("llm_budget", "sent")

    async def test_without_a_target_the_banner_is_the_only_signal(
        self, db_conn: sqlite3.Connection, db_path: Path
    ) -> None:
        _make_topic(db_conn)
        _spend(db_conn, 1000)
        await self._tick(_make_settings(notifications=NotificationSettings(urls=[])), db_path)
        assert db_conn.execute("SELECT cap_alerted_at FROM llm_usage").fetchone()[0] is not None
        send = _sender()
        await self._tick(_make_settings(), db_path, send)
        send.assert_not_awaited()

    async def test_no_topics_no_alert(self, db_conn: sqlite3.Connection, db_path: Path) -> None:
        _spend(db_conn, 1000)
        send = _sender()
        await self._tick(_make_settings(), db_path, send)
        send.assert_not_awaited()


class TestSetting:
    def test_off_by_default_and_never_negative(self) -> None:
        assert Settings().llm_monthly_token_limit == 0
        with pytest.raises(ValidationError):
            Settings(llm_monthly_token_limit=-1)

    def test_example_config_documents_it(self) -> None:
        path = Path(__file__).parent.parent / "config.example.yml"
        assert "# llm_monthly_token_limit: 0" in path.read_text()
        assert load_settings(path).llm_monthly_token_limit == 0


class TestDashboard:
    @pytest.fixture
    async def client(self, db_conn: sqlite3.Connection) -> AsyncGenerator[httpx.AsyncClient, None]:
        app.dependency_overrides[get_db_conn] = lambda: db_conn
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            yield c

    async def _page(self, client: httpx.AsyncClient, limit: int) -> str:
        settings = _make_settings(llm_monthly_token_limit=limit)
        app.state.settings = settings
        app.dependency_overrides[get_settings] = lambda: settings
        response = await client.get("/")
        assert response.status_code == 200
        return response.text

    async def test_line_under_the_limit_banner_over_it(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        _spend(db_conn, 250_000)
        page = await self._page(client, 1_000_000)
        assert "250,000 of 1,000,000 LLM tokens used this month (25%)" in page
        assert "Scheduled checks are paused" not in page

        page = await self._page(client, 250_000)
        assert "250,000 of 250,000 LLM tokens used this month (100%)" in page
        assert "Scheduled checks are paused" in page

    async def test_nothing_shown_without_a_limit(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        _spend(db_conn, 250_000)
        assert "LLM tokens used this month" not in await self._page(client, 0)
