"""Tests for the JSON API endpoints."""

import asyncio
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.config import LLMSettings, Settings
from app.crud import create_check_result, create_knowledge_state, create_topic, mark_latest_check_seen
from app.main import app
from app.models import CheckResult, KnowledgeState, Topic, TopicStatus


def _make_settings(**overrides) -> Settings:
    defaults = {
        "llm": LLMSettings(model="openai/gpt-4o-mini", api_key="test-key"),
        "check_interval_hours": 6,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _seed_topic(
    conn: sqlite3.Connection,
    name: str = "Test Topic",
    status: str = "ready",
    is_active: bool = True,
    tags: list[str] | None = None,
) -> Topic:
    topic = Topic(
        name=name,
        description=f"About {name}",
        status=TopicStatus(status),
        is_active=is_active,
        tags=tags or [],
    )
    return create_topic(conn, topic)


def _seed_check(conn: sqlite3.Connection, topic_id: int, has_new_info: bool = False) -> CheckResult:
    result = CheckResult(topic_id=topic_id, has_new_info=has_new_info, articles_found=5, articles_new=2)
    return create_check_result(conn, result)


def _seed_knowledge(conn: sqlite3.Connection, topic_id: int) -> KnowledgeState:
    state = KnowledgeState(topic_id=topic_id, summary_text="Test knowledge", token_count=50)
    return create_knowledge_state(conn, state)


class TestAPIListTopics:
    def test_list_all_topics(self, db_conn: sqlite3.Connection):
        _seed_topic(db_conn, "Topic A")
        _seed_topic(db_conn, "Topic B", is_active=False)
        db_conn.commit()

        with TestClient(app) as client:
            # Override dependency to use test db
            from app.web.dependencies import get_db_conn

            app.dependency_overrides[get_db_conn] = lambda: db_conn
            try:
                resp = client.get("/api/v1/topics")
                assert resp.status_code == 200
                data = resp.json()
                # No active filter -> both active and inactive topics returned.
                assert len(data) == 2
                names = {t["name"] for t in data}
                assert names == {"Topic A", "Topic B"}
            finally:
                app.dependency_overrides.pop(get_db_conn, None)

    def test_filter_active_only(self, db_conn: sqlite3.Connection):
        _seed_topic(db_conn, "Active")
        _seed_topic(db_conn, "Inactive", is_active=False)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get("/api/v1/topics?active=true")
                assert resp.status_code == 200
                data = resp.json()
                assert len(data) == 1
                assert data[0]["name"] == "Active"
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_filter_active_false_returns_only_inactive(self, db_conn: sqlite3.Connection):
        # OVH-028 / OVH-159: ?active=false must return inactive-only, not all.
        _seed_topic(db_conn, "Active")
        _seed_topic(db_conn, "Inactive", is_active=False)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get("/api/v1/topics?active=false")
                assert resp.status_code == 200
                data = resp.json()
                assert len(data) == 1
                assert data[0]["name"] == "Inactive"
                assert data[0]["is_active"] is False
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_filter_by_tag(self, db_conn: sqlite3.Connection):
        # OVH-080: ?tag=X returns only topics carrying that tag.
        _seed_topic(db_conn, "Tagged", tags=["alpha"])
        _seed_topic(db_conn, "Other", tags=["beta"])
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get("/api/v1/topics?tag=alpha")
                assert resp.status_code == 200
                data = resp.json()
                assert len(data) == 1
                assert data[0]["name"] == "Tagged"
        finally:
            app.dependency_overrides.pop(get_db_conn, None)


class TestAPIChecksClamp:
    def test_per_page_upper_clamp(self, db_conn: sqlite3.Connection):
        # OVH-080: per_page is clamped to 100 (DoS guard) in the response.
        topic = _seed_topic(db_conn)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get(f"/api/v1/topics/{topic.id}/checks?per_page=500")
                assert resp.status_code == 200
                data = resp.json()
                assert data["per_page"] == 100
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_above_final_page_clamps(self, db_conn: sqlite3.Connection):
        """TW-AUD-023: an out-of-range page returns the last page, not an empty set."""
        topic = _seed_topic(db_conn)
        _seed_check(db_conn, topic.id)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get(f"/api/v1/topics/{topic.id}/checks?page={2**63}")
                assert resp.status_code == 200
                data = resp.json()
                assert data["page"] == 1
                assert len(data["checks"]) == 1
        finally:
            app.dependency_overrides.pop(get_db_conn, None)


class TestAPIChecksCutoff:
    """AUG-314: OFFSET pagination stays stable across a moving check-history set."""

    def test_cutoff_stabilizes_traversal_across_new_checks(self, db_conn: sqlite3.Connection):
        topic = _seed_topic(db_conn)
        for _ in range(3):
            _seed_check(db_conn, topic.id)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                page1 = client.get(f"/api/v1/topics/{topic.id}/checks?per_page=2&page=1")
                assert page1.status_code == 200
                data1 = page1.json()
                assert len(data1["checks"]) == 2
                assert data1["total"] == 3
                cutoff_id = data1["cutoff_id"]
                assert cutoff_id is not None

                # A new check commits between page requests.
                _seed_check(db_conn, topic.id)
                db_conn.commit()

                # Carrying the page-1 cutoff keeps the traversal stable: same
                # total as page 1 saw, and page 2 is exactly the tail page 1
                # didn't cover (no repeat, no gap from the new row shifting it).
                page2 = client.get(f"/api/v1/topics/{topic.id}/checks?per_page=2&page=2&cutoff_id={cutoff_id}")
                assert page2.status_code == 200
                data2 = page2.json()
                assert data2["total"] == 3
                assert data2["cutoff_id"] == cutoff_id
                ids_page1 = {c["id"] for c in data1["checks"]}
                ids_page2 = {c["id"] for c in data2["checks"]}
                assert ids_page1.isdisjoint(ids_page2)
                assert len(ids_page2) == 1
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_omitted_cutoff_is_minted_and_returned(self, db_conn: sqlite3.Connection):
        topic = _seed_topic(db_conn)
        check = _seed_check(db_conn, topic.id)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get(f"/api/v1/topics/{topic.id}/checks")
                assert resp.status_code == 200
                assert resp.json()["cutoff_id"] == check.id
        finally:
            app.dependency_overrides.pop(get_db_conn, None)


class TestAPITagFilterNormalization:
    """AUG-338: a tag query differing only in spacing/Unicode form still matches."""

    def test_equivalent_tag_query_matches(self, db_conn: sqlite3.Connection):
        _seed_topic(db_conn, "Tagged", tags=["Tech News"])
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get("/api/v1/topics", params={"tag": "  Tech   News "})
                assert resp.status_code == 200
                data = resp.json()
                assert len(data) == 1
                assert data[0]["name"] == "Tagged"
        finally:
            app.dependency_overrides.pop(get_db_conn, None)


class TestAPIChecksSeenAt:
    def test_marking_seen_does_not_mutate_has_new_info(self, db_conn: sqlite3.Connection):
        # Seen/acknowledged is a separate field: the API must still report the raw
        # has_new_info, and expose the new nullable seen_at, after a topic is opened.
        topic = _seed_topic(db_conn)
        _seed_check(db_conn, topic.id, has_new_info=True)
        db_conn.commit()

        mark_latest_check_seen(db_conn, topic.id)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get(f"/api/v1/topics/{topic.id}/checks")
                assert resp.status_code == 200
                checks = resp.json()["checks"]
                assert len(checks) == 1
                assert checks[0]["has_new_info"] is True
                assert checks[0]["seen_at"] is not None
        finally:
            app.dependency_overrides.pop(get_db_conn, None)


class TestAPIGetTopic:
    def test_get_existing_topic(self, db_conn: sqlite3.Connection):
        topic = _seed_topic(db_conn)
        _seed_knowledge(db_conn, topic.id)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get(f"/api/v1/topics/{topic.id}")
                assert resp.status_code == 200
                data = resp.json()
                assert data["topic"]["name"] == "Test Topic"
                assert data["knowledge"]["summary_text"] == "Test knowledge"
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_get_nonexistent_topic(self, db_conn: sqlite3.Connection):
        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get("/api/v1/topics/9999")
                assert resp.status_code == 404
        finally:
            app.dependency_overrides.pop(get_db_conn, None)


class TestAPIChecks:
    def test_list_checks_with_pagination(self, db_conn: sqlite3.Connection):
        topic = _seed_topic(db_conn)
        for _ in range(5):
            _seed_check(db_conn, topic.id)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get(f"/api/v1/topics/{topic.id}/checks?per_page=2&page=1")
                assert resp.status_code == 200
                data = resp.json()
                assert len(data["checks"]) == 2
                assert data["total"] == 5
                assert data["pages"] == 3
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_checks_nonexistent_topic(self, db_conn: sqlite3.Connection):
        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get("/api/v1/topics/9999/checks")
                assert resp.status_code == 404
        finally:
            app.dependency_overrides.pop(get_db_conn, None)


class TestAPIKnowledge:
    def test_get_knowledge(self, db_conn: sqlite3.Connection):
        topic = _seed_topic(db_conn)
        _seed_knowledge(db_conn, topic.id)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get(f"/api/v1/topics/{topic.id}/knowledge")
                assert resp.status_code == 200
                data = resp.json()
                assert data["summary_text"] == "Test knowledge"
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_knowledge_not_found(self, db_conn: sqlite3.Connection):
        topic = _seed_topic(db_conn)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get(f"/api/v1/topics/{topic.id}/knowledge")
                assert resp.status_code == 404
        finally:
            app.dependency_overrides.pop(get_db_conn, None)


class TestAPITriggerCheck:
    @pytest.fixture(autouse=True)
    def _lifespan_uses_test_db(self, db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The trigger endpoint opens its own short connections from app.state.db_path.

        It no longer takes a request-scoped connection (AUG-202), so overriding
        get_db_conn no longer points it at the test database — the lifespan does.
        """
        monkeypatch.setattr("app.main.resolve_db_path", lambda settings: db_path)

    def test_trigger_check_happy_path(self, db_conn: sqlite3.Connection, monkeypatch):
        # OVH-016: the only mutation endpoint's success-path response contract.
        topic = _seed_topic(db_conn, status="ready")
        db_conn.commit()

        fake_result = CheckResult(id=42, topic_id=topic.id, has_new_info=True, articles_found=3, articles_new=1)

        async def _fake_check_topic(t, settings, *, db_path=None, guard=True):
            assert t.id == topic.id
            # API path holds the in-flight guard itself, so it calls with guard=False.
            assert guard is False
            return fake_result

        monkeypatch.setattr("app.checker.check_topic", _fake_check_topic)

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                home = client.get("/")
                csrf_token = home.cookies.get("csrf_token", "")
                resp = client.post(
                    f"/api/v1/topics/{topic.id}/check",
                    headers={"X-CSRF-Token": csrf_token},
                )
                assert resp.status_code == 200
                data = resp.json()
                assert data == {
                    "status": "checked",
                    "check_result_id": 42,
                    "has_new_info": True,
                    "articles_found": 3,
                    "articles_new": 1,
                    "stage_error": None,
                    "notification_sent": False,
                    "notification_error": None,
                    "notify_disposition": None,
                }
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_trigger_check_reports_a_recorded_pipeline_failure(self, db_conn: sqlite3.Connection, monkeypatch) -> None:
        """AUG-203: a fail-safe 200 must not look identical to clean silence."""
        topic = _seed_topic(db_conn, status="ready")
        db_conn.commit()

        fake_result = CheckResult(
            id=7,
            topic_id=topic.id,
            has_new_info=False,
            stage_error="sources_failed: all feed source(s) failed (see logs)",
            notification_error="apprise refused",
            notify_disposition="analysis_failed",
        )

        async def _fake_check_topic(t, settings, *, db_path=None, guard=True):
            return fake_result

        monkeypatch.setattr("app.checker.check_topic", _fake_check_topic)

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                home = client.get("/")
                csrf_token = home.cookies.get("csrf_token", "")
                resp = client.post(
                    f"/api/v1/topics/{topic.id}/check",
                    headers={"X-CSRF-Token": csrf_token},
                )
                assert resp.status_code == 200
                data = resp.json()
                assert data["stage_error"].startswith("sources_failed:")
                assert data["notification_error"] == "apprise refused"
                assert data["notify_disposition"] == "analysis_failed"
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_trigger_answers_504_when_the_check_times_out(self, db_conn: sqlite3.Connection, monkeypatch) -> None:
        """The API check is bounded like every other one, and leaves a row saying why."""
        topic = _seed_topic(db_conn, status="ready")
        db_conn.commit()

        async def _hang(t, settings, *, db_path=None, guard=True):
            await asyncio.sleep(9999)

        monkeypatch.setattr("app.checker.check_topic", _hang)
        monkeypatch.setattr("app.checker.CHECK_TIMEOUT_SECONDS", 0.05)

        with TestClient(app) as client:
            csrf_token = client.get("/").cookies.get("csrf_token", "")
            url = f"/api/v1/topics/{topic.id}/check"
            assert client.post(url, headers={"X-CSRF-Token": csrf_token}).status_code == 504
            # The slot is free again, so a second attempt is not refused with 409.
            assert client.post(url, headers={"X-CSRF-Token": csrf_token}).status_code == 504

        rows = db_conn.execute("SELECT stage_error FROM check_results WHERE topic_id = ?", (topic.id,)).fetchall()
        assert len(rows) == 2
        assert all(row["stage_error"].startswith("pipeline_failed: check timed out") for row in rows)

    def test_trigger_requires_csrf(self, db_conn: sqlite3.Connection):
        topic = _seed_topic(db_conn)
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.post(f"/api/v1/topics/{topic.id}/check")
                # CSRF should block without token
                assert resp.status_code in (403, 422)
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_trigger_nonexistent_topic(self, db_conn: sqlite3.Connection):
        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                # Get CSRF token first
                home = client.get("/")
                csrf_token = home.cookies.get("csrf_token", "")
                resp = client.post(
                    "/api/v1/topics/9999/check",
                    headers={"X-CSRF-Token": csrf_token},
                )
                assert resp.status_code == 404
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_trigger_non_ready_topic(self, db_conn: sqlite3.Connection):
        topic = _seed_topic(db_conn, status="new")
        db_conn.commit()

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                home = client.get("/")
                csrf_token = home.cookies.get("csrf_token", "")
                resp = client.post(
                    f"/api/v1/topics/{topic.id}/check",
                    headers={"X-CSRF-Token": csrf_token},
                )
                assert resp.status_code == 409
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_trigger_returns_409_when_already_checking(self, db_conn: sqlite3.Connection, monkeypatch):
        # OVH-019: a second concurrent same-topic check via the JSON API must be
        # rejected (409), not launch a duplicate pipeline. Simulate contention by
        # making the per-topic guard report the slot taken (avoids cross-event-loop
        # lock interaction with the TestClient portal).
        topic = _seed_topic(db_conn, status="ready")
        db_conn.commit()

        async def _slot_taken(topic_id: int) -> str | None:
            return None

        async def _noop(topic_id: int, token: str) -> None:
            return None

        async def _should_not_run(t, settings, *, db_path=None, guard=True):
            raise AssertionError("check_topic must not run while topic is already in flight")

        monkeypatch.setattr("app.web.api._checking_state.start_check", _slot_taken)
        monkeypatch.setattr("app.web.api._checking_state.finish_check", _noop)
        monkeypatch.setattr("app.web.api._checking_state.clear_stale", AsyncMock(return_value=[]))
        monkeypatch.setattr("app.checker.check_topic", _should_not_run)

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                home = client.get("/")
                csrf_token = home.cookies.get("csrf_token", "")
                resp = client.post(
                    f"/api/v1/topics/{topic.id}/check",
                    headers={"X-CSRF-Token": csrf_token},
                )
                assert resp.status_code == 409
                assert "in progress" in resp.json()["detail"].lower()
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    def test_trigger_releases_guard_via_finally(self, db_conn: sqlite3.Connection, monkeypatch):
        # OVH-019: even when check_topic raises, the per-topic guard is released
        # (finally), so the slot never wedges.
        topic = _seed_topic(db_conn, status="ready")
        db_conn.commit()

        start = AsyncMock(return_value="owner-token")
        finish = AsyncMock(return_value=None)
        monkeypatch.setattr("app.web.api._checking_state.start_check", start)
        monkeypatch.setattr("app.web.api._checking_state.finish_check", finish)
        monkeypatch.setattr("app.web.api._checking_state.clear_stale", AsyncMock(return_value=[]))

        async def _boom(t, settings, *, db_path=None, guard=True):
            raise RuntimeError("pipeline blew up")

        monkeypatch.setattr("app.checker.check_topic", _boom)

        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                home = client.get("/")
                csrf_token = home.cookies.get("csrf_token", "")
                client.post(f"/api/v1/topics/{topic.id}/check", headers={"X-CSRF-Token": csrf_token})
                start.assert_awaited_once_with(topic.id)
                finish.assert_awaited_once_with(topic.id, "owner-token")
        finally:
            app.dependency_overrides.pop(get_db_conn, None)
