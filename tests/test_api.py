"""Tests for the JSON API endpoints."""

import asyncio
import sqlite3
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.analysis.llm import NoveltyResult
from app.config import LLMSettings, Settings
from app.crud import create_check_result, create_knowledge_state, create_topic, mark_check_seen, set_topic_feed_token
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

    def test_rows_carry_last_check_and_unseen_count(self, db_conn: sqlite3.Connection):
        from app.web.dependencies import get_db_conn

        busy = _seed_topic(db_conn, "Busy", tags=["alpha"])
        _seed_topic(db_conn, "Quiet", is_active=False)
        assert busy.id is not None
        _seed_check(db_conn, busy.id, has_new_info=True)
        _seed_check(db_conn, busy.id, has_new_info=True)
        latest = create_check_result(db_conn, CheckResult(topic_id=busy.id, stage_error="sources_failed: down"))
        set_topic_feed_token(db_conn, busy.id, "secret-token")
        db_conn.commit()

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as client:
                resp = client.get("/api/v1/topics")
                tagged = client.get("/api/v1/topics?tag=alpha&active=true").json()
                assert client.get("/api/v1/topics?tag=alpha&active=false").json() == []
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

        busy_row, quiet_row = resp.json()
        assert tagged == [busy_row]
        assert busy_row["unseen_count"] == 2
        assert busy_row["last_check"]["id"] == latest.id
        assert datetime.fromisoformat(busy_row["last_check"]["checked_at"]) == latest.checked_at
        assert busy_row["last_check"]["stage_error"] == "sources_failed: down"
        assert "llm_response" not in busy_row["last_check"]
        assert (quiet_row["last_check"], quiet_row["unseen_count"]) == (None, 0)
        assert "secret-token" not in resp.text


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
        check = _seed_check(db_conn, topic.id, has_new_info=True)
        db_conn.commit()

        mark_check_seen(db_conn, topic.id, check.id)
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


class TestAPIFindings:
    """GET /api/v1/findings: the cross-topic feed browser alerts and scripts poll."""

    @pytest.fixture
    def client(self, db_conn: sqlite3.Connection):
        from app.web.dependencies import get_db_conn

        app.dependency_overrides[get_db_conn] = lambda: db_conn
        try:
            with TestClient(app) as test_client:
                yield test_client
        finally:
            app.dependency_overrides.pop(get_db_conn, None)

    @staticmethod
    def _finding(conn: sqlite3.Connection, topic_id: int, summary: str = "News", **overrides) -> CheckResult:
        novelty = NoveltyResult(
            has_new_info=True,
            summary=summary,
            key_facts=["Fact"],
            source_urls=["https://example.com/a"],
            confidence=0.9,
            relevance=0.8,
            importance=4,
            reasoning="private chain of thought",
        )
        fields = {
            "topic_id": topic_id,
            "has_new_info": True,
            "llm_response": novelty.model_dump_json(),
            "notify_disposition": "pending",
            **overrides,
        }
        result = create_check_result(conn, CheckResult(**fields))
        conn.commit()
        return result

    def test_finding_shape(self, client: TestClient, db_conn: sqlite3.Connection) -> None:
        topic = _seed_topic(db_conn, "Launches")
        check = self._finding(db_conn, topic.id, "It launched.")

        response = client.get("/api/v1/findings")
        assert response.status_code == 200
        assert "private chain of thought" not in response.text
        data = response.json()
        checked_at = data["findings"][0].pop("checked_at")
        assert datetime.fromisoformat(checked_at) == check.checked_at
        assert data == {
            "findings": [
                {
                    "id": check.id,
                    "topic_id": topic.id,
                    "topic_name": "Launches",
                    "summary": "It launched.",
                    "key_facts": ["Fact"],
                    "source_urls": ["https://example.com/a"],
                    "confidence": 0.9,
                    "relevance": 0.8,
                    "importance": 4,
                    "digest": False,
                }
            ],
            "last_id": check.id,
        }

    def test_only_intended_findings_are_listed(self, client: TestClient, db_conn: sqlite3.Connection) -> None:
        topic = _seed_topic(db_conn)
        listed = [
            self._finding(db_conn, topic.id).id,
            self._finding(db_conn, topic.id, notify_disposition="pending_knowledge_stale").id,
        ]
        # Opening the topic clears the badge, not the feed.
        mark_check_seen(db_conn, topic.id, listed[0])
        self._finding(db_conn, topic.id, notify_disposition="suppressed_importance")
        self._finding(db_conn, topic.id, notify_disposition="below_confidence")
        _seed_check(db_conn, topic.id)
        db_conn.commit()

        assert [f["id"] for f in client.get("/api/v1/findings").json()["findings"]] == listed

    def test_a_digest_finding_is_listed_before_its_digest(
        self, client: TestClient, db_conn: sqlite3.Connection
    ) -> None:
        """Once the digest is out, the finding's id is below the cursor of every client."""
        topic = _seed_topic(db_conn)
        queued = self._finding(db_conn, topic.id, notify_disposition="digest_queued")
        digested = self._finding(db_conn, topic.id, notify_disposition="digested")
        instant = self._finding(db_conn, topic.id)

        for query in ("", "?after_id=0"):
            findings = client.get(f"/api/v1/findings{query}").json()["findings"]
            assert [(f["id"], f["digest"]) for f in findings] == [
                (queued.id, True),
                (digested.id, True),
                (instant.id, False),
            ]

    def test_cursor_walks_every_finding_once(self, client: TestClient, db_conn: sqlite3.Connection) -> None:
        first_topic, second_topic = _seed_topic(db_conn, "One"), _seed_topic(db_conn, "Two")
        ids = [self._finding(db_conn, t.id).id for t in (first_topic, second_topic, first_topic, second_topic)]

        newest = client.get("/api/v1/findings?limit=1").json()
        assert [f["id"] for f in newest["findings"]] == ids[-1:]

        page = client.get("/api/v1/findings?after_id=0&limit=3").json()
        assert [f["id"] for f in page["findings"]] == ids[:3]
        rest = client.get(f"/api/v1/findings?after_id={page['last_id']}&limit=3").json()
        assert [f["id"] for f in rest["findings"]] == ids[3:]
        assert client.get(f"/api/v1/findings?after_id={rest['last_id']}").json() == {
            "findings": [],
            "last_id": ids[-1],
        }

    def test_cursor_above_every_check_is_lowered(self, client: TestClient, db_conn: sqlite3.Connection) -> None:
        """Check ids are reused after a delete, so a stale cursor must not hide news."""
        assert client.get("/api/v1/findings?after_id=50").json() == {"findings": [], "last_id": 0}
        topic = _seed_topic(db_conn)
        newest = _seed_check(db_conn, topic.id)
        db_conn.commit()
        assert client.get("/api/v1/findings?after_id=50").json()["last_id"] == newest.id

    def test_unreadable_findings_still_list(self, client: TestClient, db_conn: sqlite3.Connection) -> None:
        topic = _seed_topic(db_conn)
        self._finding(db_conn, topic.id, llm_response="{not json")
        finding = client.get("/api/v1/findings").json()["findings"][0]
        assert (finding["summary"], finding["key_facts"], finding["importance"]) == (None, [], None)

    @pytest.mark.parametrize("query", ["after_id=-1", f"after_id={2**63}", "after_id=x"])
    def test_bad_cursor_is_a_422(self, client: TestClient, query: str) -> None:
        assert client.get(f"/api/v1/findings?{query}").status_code == 422

    @pytest.mark.parametrize("limit", [-5, 0, 10**9])
    def test_limit_is_clamped(self, client: TestClient, db_conn: sqlite3.Connection, limit: int) -> None:
        topic = _seed_topic(db_conn)
        self._finding(db_conn, topic.id)
        assert len(client.get(f"/api/v1/findings?limit={limit}").json()["findings"]) == 1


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
