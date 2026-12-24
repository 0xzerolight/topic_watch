"""API writes: script authentication, topic creation, enable/disable."""

import importlib
import pkgutil
import socket
import sqlite3
from collections.abc import AsyncGenerator
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.routing import APIRoute

from app.config import ExaSettings, LLMSettings, Settings
from app.crud import create_topic, get_topic, get_topic_by_name
from app.main import app
from app.models import FeedMode, NotifyFrequency, Topic, TopicStatus
from app.web import routers
from app.web.api import router as api_router
from app.web.csrf import issue_token, verify_api_csrf, verify_csrf
from app.web.dependencies import get_db_conn, get_settings

SCRIPT = {"X-Topic-Watch": "1"}
_BODY = {"name": "Scripted", "description": "What changed"}


def _settings(**overrides) -> Settings:
    return Settings(**{"llm": LLMSettings(model="openai/gpt-4o-mini", api_key="test-key"), **overrides})


@pytest.fixture
def run_init(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr("app.web.routers.background._run_init", mock)
    return mock


@pytest.fixture
async def client(db_conn: sqlite3.Connection, db_path: Path, run_init: AsyncMock) -> AsyncGenerator[httpx.AsyncClient]:
    """A client with no CSRF credentials of any kind, like a fresh ``curl``."""
    app.dependency_overrides[get_db_conn] = lambda: db_conn
    app.dependency_overrides[get_settings] = lambda: _settings()
    app.state.db_path = db_path
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.fixture
def topic(db_conn: sqlite3.Connection) -> Topic:
    created = create_topic(db_conn, Topic(name="Seeded", description="d", status=TopicStatus.READY))
    db_conn.commit()
    return created


class TestScriptAuth:
    """``X-Topic-Watch: 1`` replaces the CSRF token only for what no browser can send."""

    async def _status(self, client: httpx.AsyncClient, topic: Topic, headers: dict[str, str], **kwargs) -> int:
        url = f"/api/v1/topics/{topic.id}/active"
        return (await client.post(url, json={"active": False}, headers=headers, **kwargs)).status_code

    async def test_header_alone_passes(self, client: httpx.AsyncClient, topic: Topic) -> None:
        assert await self._status(client, topic, SCRIPT) == 200

    async def test_no_header_fails(self, client: httpx.AsyncClient, topic: Topic, db_conn: sqlite3.Connection) -> None:
        assert await self._status(client, topic, {}) == 403
        assert topic.id is not None
        unchanged = get_topic(db_conn, topic.id)
        assert unchanged is not None and unchanged.is_active

    @pytest.mark.parametrize("value", ["", "0", "true", "1, 1"])
    async def test_other_header_values_fail(self, client: httpx.AsyncClient, topic: Topic, value: str) -> None:
        assert await self._status(client, topic, {"X-Topic-Watch": value}) == 403

    @pytest.mark.parametrize(
        "browser_header",
        [
            {"Origin": "http://evil.example"},
            {"Origin": "http://test"},
            {"Origin": "null"},
            {"Origin": ""},
            {"Sec-Fetch-Site": "cross-site"},
            {"Sec-Fetch-Site": "same-origin"},
            {"Sec-Fetch-Site": "none"},
            {"Sec-Fetch-Site": ""},
            {"Cookie": "csrf_token=anything"},
            {"Cookie": "csrf_token="},
            {"Cookie": f"csrf_token={issue_token()}"},
        ],
    )
    async def test_anything_browser_like_still_needs_the_token(
        self, client: httpx.AsyncClient, topic: Topic, browser_header: dict[str, str]
    ) -> None:
        assert await self._status(client, topic, {**SCRIPT, **browser_header}) == 403

    async def test_token_flow_still_passes(self, client: httpx.AsyncClient, topic: Topic) -> None:
        token = issue_token()
        browser = {
            "Cookie": f"csrf_token={token}",
            "X-CSRF-Token": token,
            "Origin": "http://test",
            "Sec-Fetch-Site": "same-origin",
        }
        assert await self._status(client, topic, browser) == 200
        assert await self._status(client, topic, {**browser, **SCRIPT}) == 200

    async def test_a_cookie_jar_does_not_lock_the_script_out(self, client: httpx.AsyncClient, topic: Topic) -> None:
        """A stored CSRF cookie would make the next call look like a browser's."""
        assert (await client.get("/api/v1/topics", headers=SCRIPT)).status_code == 200
        assert not client.cookies
        assert await self._status(client, topic, SCRIPT) == 200
        assert await self._status(client, topic, SCRIPT) == 200

    @pytest.mark.parametrize(
        "headers",
        [
            {},
            {"X-Topic-Watch": "0"},
            {**SCRIPT, "Origin": "http://test"},
            {**SCRIPT, "Sec-Fetch-Site": "same-origin"},
            {**SCRIPT, "Cookie": f"csrf_token={issue_token()}"},
        ],
    )
    async def test_everyone_else_still_gets_the_cookie(
        self, client: httpx.AsyncClient, headers: dict[str, str]
    ) -> None:
        response = await client.get("/api/v1/topics", headers=headers)
        assert "csrf_token" in response.cookies

    async def test_header_does_nothing_outside_the_api(self, client: httpx.AsyncClient, topic: Topic) -> None:
        response = await client.post(f"/topics/{topic.id}/toggle-active", data={"active": "false"}, headers=SCRIPT)
        assert response.status_code == 403

    async def test_a_cors_preflight_is_never_approved(self, client: httpx.AsyncClient, topic: Topic) -> None:
        """A page elsewhere must preflight a custom header; no answer means no request."""
        response = await client.options(
            f"/api/v1/topics/{topic.id}/active",
            headers={
                "Origin": "http://evil.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "x-topic-watch",
            },
        )
        assert response.status_code == 405
        assert not [name for name in response.headers if name.startswith("access-control-")]

    def test_every_write_route_declares_the_right_check(self) -> None:
        def checks(route: APIRoute) -> set:
            return {dep.call for dep in route.dependant.dependencies} & {verify_csrf, verify_api_csrf}

        def writes(routes: list) -> list[APIRoute]:
            return [r for r in routes if isinstance(r, APIRoute) and r.methods - {"GET", "HEAD", "OPTIONS"}]

        modules = [importlib.import_module(f"app.web.routers.{m.name}") for m in pkgutil.iter_modules(routers.__path__)]
        web_writes = [route for m in modules if hasattr(m, "router") for route in writes(m.router.routes)]
        api_writes = writes(api_router.routes)
        assert len(api_writes) >= 3
        assert len(web_writes) >= 10
        for route in api_writes:
            assert route.path.startswith("/api/v1/")
            assert checks(route) == {verify_api_csrf}, route.path
        for route in web_writes:
            assert checks(route) == {verify_csrf}, route.path


class TestSetActive:
    async def test_sets_the_state_and_is_idempotent(
        self, client: httpx.AsyncClient, topic: Topic, db_conn: sqlite3.Connection
    ) -> None:
        assert topic.id is not None
        url = f"/api/v1/topics/{topic.id}/active"
        for active in (False, False, True):
            client.cookies.clear()
            response = await client.post(url, json={"active": active}, headers=SCRIPT)
            assert response.status_code == 200
            assert response.json()["is_active"] is active
            stored = get_topic(db_conn, topic.id)
            assert stored is not None and stored.is_active is active

    async def test_unknown_topic_is_a_404(self, client: httpx.AsyncClient) -> None:
        response = await client.post("/api/v1/topics/999/active", json={"active": True}, headers=SCRIPT)
        assert response.status_code == 404

    async def test_missing_state_is_a_422(self, client: httpx.AsyncClient, topic: Topic) -> None:
        response = await client.post(f"/api/v1/topics/{topic.id}/active", json={}, headers=SCRIPT)
        assert response.status_code == 422


class TestCreateTopic:
    async def test_minimal_body_creates_and_starts_init(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection, db_path: Path, run_init: AsyncMock
    ) -> None:
        response = await client.post("/api/v1/topics", json=_BODY, headers=SCRIPT)
        assert response.status_code == 201
        body = response.json()
        stored = get_topic(db_conn, body["id"])
        assert stored is not None
        assert (stored.name, stored.feed_mode, stored.status) == ("Scripted", FeedMode.AUTO, TopicStatus.RESEARCHING)
        assert "feed_token" not in body
        run_init.assert_awaited_once()
        assert run_init.await_args is not None
        assert run_init.await_args.args[0] == body["id"]
        assert run_init.await_args.args[2] == db_path
        assert run_init.await_args.kwargs == {"claimed": True}

    async def test_every_field_is_stored(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        fields = {
            "feed_mode": "manual",
            "feed_urls": ["https://example.com/a.xml", "https://example.com/b.xml"],
            "check_interval": "1d",
            "tags": ["Policy, Europe", "tech"],
            "confidence_threshold": 0.0,
            "relevance_threshold": 0.75,
            "novelty_instruction": "Official only",
            "importance_threshold": 3,
            "mute_terms": ["rumor", "leak"],
            "search_query": "query",
            "notify_frequency": "daily",
            "notify_rules": {"phone": 4},
        }
        response = await client.post("/api/v1/topics", json={**_BODY, **fields}, headers=SCRIPT)
        assert response.status_code == 201
        stored = get_topic(db_conn, response.json()["id"])
        assert stored is not None
        assert stored.check_interval_minutes == 1440
        assert stored.feed_mode is FeedMode.MANUAL
        assert stored.notify_frequency is NotifyFrequency.DAILY
        for name in fields.keys() - {"check_interval", "feed_mode", "notify_frequency"}:
            assert getattr(stored, name) == fields[name], name

    async def test_blank_mute_terms_are_dropped(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        """The title filter trusts stored terms: a blank one would mute every article."""
        body = {**_BODY, "mute_terms": ["", "   ", "\n", " big   rumor ", "Big Rumor"]}
        response = await client.post("/api/v1/topics", json=body, headers=SCRIPT)
        assert response.status_code == 201
        stored = get_topic(db_conn, response.json()["id"])
        assert stored is not None and stored.mute_terms == ["big rumor"]

    async def test_every_error_is_listed(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection, run_init: AsyncMock
    ) -> None:
        bad = {"name": " ", "confidence_threshold": 2, "importance_threshold": 9, "notify_rules": {"phone": 9}}
        response = await client.post("/api/v1/topics", json={**_BODY, **bad}, headers=SCRIPT)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert len(detail) == 4
        assert "Topic name is required." in detail
        assert db_conn.execute("SELECT COUNT(*) FROM topics").fetchone()[0] == 0
        run_init.assert_not_awaited()

    async def test_private_feed_url_is_refused(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 0))]
        )
        body = {**_BODY, "feed_mode": "manual", "feed_urls": ["https://internal.example/feed.xml"]}
        response = await client.post("/api/v1/topics", json=body, headers=SCRIPT)
        assert response.status_code == 422
        assert len(response.json()["detail"]) == 1
        assert get_topic_by_name(db_conn, "Scripted") is None

    async def test_exa_needs_to_be_enabled(self, client: httpx.AsyncClient) -> None:
        body = {**_BODY, "feed_mode": "exa"}
        refused = await client.post("/api/v1/topics", json=body, headers=SCRIPT)
        assert refused.status_code == 422
        assert "Exa search is not enabled" in refused.json()["detail"][0]

        client.cookies.clear()
        app.dependency_overrides[get_settings] = lambda: _settings(exa=ExaSettings(enabled=True, api_key="exa-key"))
        assert (await client.post("/api/v1/topics", json=body, headers=SCRIPT)).status_code == 201

    async def test_duplicate_name_is_a_409(self, client: httpx.AsyncClient, topic: Topic, run_init: AsyncMock) -> None:
        response = await client.post("/api/v1/topics", json={**_BODY, "name": " Seeded "}, headers=SCRIPT)
        assert response.status_code == 409
        assert response.json()["detail"] == "A topic with that name already exists"
        run_init.assert_not_awaited()

    async def test_name_taken_after_the_check_is_still_a_409(
        self, client: httpx.AsyncClient, topic: Topic, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("app.web.routers._topic_create.get_topic_by_name", lambda conn, name: None)
        response = await client.post("/api/v1/topics", json={**_BODY, "name": "Seeded"}, headers=SCRIPT)
        assert response.status_code == 409

    @pytest.mark.parametrize("body", [{"name": "x"}, {**_BODY, "description": ""}, {**_BODY, "mute_term": ["typo"]}])
    async def test_malformed_body_is_a_422(self, client: httpx.AsyncClient, body: dict) -> None:
        assert (await client.post("/api/v1/topics", json=body, headers=SCRIPT)).status_code == 422

    @pytest.mark.parametrize(
        ("content", "content_type", "loc"),
        [
            (
                b'{"name": "x", "description": "d", "confidence_threshold": NaN, "extra": NaN}',
                "application/json",
                "extra",
            ),
            (b"\xff\xfe", "text/plain", None),
        ],
    )
    async def test_a_value_json_cannot_carry_is_still_a_422(
        self, client: httpx.AsyncClient, content: bytes, content_type: str, loc: str | None
    ) -> None:
        headers = {**SCRIPT, "Content-Type": content_type}
        response = await client.post("/api/v1/topics", content=content, headers=headers)
        assert response.status_code == 422
        (error,) = response.json()["detail"]
        assert error.keys() == {"type", "loc", "msg"}
        assert error["loc"] == (["body", loc] if loc else ["body"])

    @pytest.mark.parametrize("mode", [{}, {"feed_mode": "auto"}, {"feed_mode": "exa"}])
    async def test_feed_urls_need_a_mode_that_reads_them(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection, mode: dict[str, str]
    ) -> None:
        app.dependency_overrides[get_settings] = lambda: _settings(exa=ExaSettings(enabled=True, api_key="exa-key"))
        body = {**_BODY, **mode, "feed_urls": ["https://example.com/feed.xml"]}
        response = await client.post("/api/v1/topics", json=body, headers=SCRIPT)
        assert response.status_code == 422
        assert response.json()["detail"] == ["feed_urls needs feed_mode manual or hybrid."]
        assert get_topic_by_name(db_conn, "Scripted") is None
