"""The per-topic Atom feed: a capability URL the user turns on, rotates and revokes."""

import io
import logging
import sqlite3
import xml.etree.ElementTree as ET
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from app import crud
from app.analysis.llm import NoveltyResult
from app.config import Settings
from app.log_redaction import redact_url
from app.logging_config import setup_logging
from app.main import app
from app.models import CheckResult, NotifyDisposition, Topic, TopicStatus
from app.web.dependencies import get_db_conn, get_settings

NS = {"a": "http://www.w3.org/2005/Atom"}
CSRF = "test-csrf-token"
NOW = datetime(2026, 12, 1, 12, 0, 0, 123456, tzinfo=UTC)


@pytest.fixture
async def client(db_conn: sqlite3.Connection) -> AsyncGenerator[httpx.AsyncClient, None]:
    app.dependency_overrides[get_db_conn] = lambda: db_conn
    app.dependency_overrides[get_settings] = lambda: Settings()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
        cookies={"csrf_token": CSRF},
    ) as ac:
        yield ac


@pytest.fixture
def topic(db_conn: sqlite3.Connection) -> Topic:
    created = crud.create_topic(db_conn, Topic(name="Rust & C++", description="d", status=TopicStatus.READY))
    assert created.id is not None
    crud.set_topic_feed_token(db_conn, created.id, "tok-1")
    db_conn.commit()
    return created


def _finding(conn: sqlite3.Connection, topic: Topic, at: datetime = NOW, **overrides) -> CheckResult:
    disposition = overrides.pop("disposition", None)
    novelty = {
        "reasoning": "PRIVATE-REASONING",
        "error": "PRIVATE-ERROR",
        "raw_response": "PRIVATE-RAW",
        "has_new_info": True,
        "summary": "Version 2 shipped",
        "key_facts": ["Fact <one>"],
        "source_urls": ["https://example.com/a?x=1&y=2", "https://example.org/b"],
        "confidence": 0.9,
        **overrides,
    }
    result = crud.create_check_result(
        conn,
        CheckResult(
            topic_id=topic.id,
            checked_at=at,
            has_new_info=True,
            notify_disposition=disposition,
            stage_error="PRIVATE-STAGE",
            notification_error="PRIVATE-NOTIFY",
            llm_response=NoveltyResult(**novelty).model_dump_json(),
        ),
    )
    conn.commit()
    return result


def _parse(response: httpx.Response) -> ET.Element:
    return ET.fromstring(response.content)  # noqa: S314 - our own output


def _token(conn: sqlite3.Connection, topic: Topic) -> str | None:
    loaded = crud.get_topic(conn, topic.id)
    assert loaded is not None
    return loaded.feed_token


async def _entries(client: httpx.AsyncClient, name: str = "tok-1") -> list[ET.Element]:
    response = await client.get(f"/atom/{name}.xml")
    assert response.status_code == 200
    return _parse(response).findall("a:entry", NS)


class TestFeedContent:
    async def test_entry_carries_the_stored_finding(self, client, db_conn, topic) -> None:
        _finding(db_conn, topic)
        response = await client.get("/atom/tok-1.xml")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/atom+xml")
        feed = _parse(response)
        assert feed.findtext("a:title", namespaces=NS) == "Topic Watch: Rust & C++"
        assert feed.findtext("a:id", namespaces=NS).startswith("urn:uuid:")
        assert feed.findtext("a:author/a:name", namespaces=NS) == "Topic Watch"
        assert feed.findtext("a:updated", namespaces=NS) == NOW.isoformat()
        (entry,) = feed.findall("a:entry", NS)
        assert entry.findtext("a:title", namespaces=NS) == "Version 2 shipped"
        assert entry.findtext("a:updated", namespaces=NS) == NOW.isoformat()
        assert entry.find("a:link", NS).attrib == {"rel": "alternate", "href": "https://example.com/a?x=1&y=2"}
        content = entry.find("a:content", NS)
        assert content.get("type") == "html"
        html = content.text
        assert "Version 2 shipped" in html
        assert "<li>Fact &lt;one&gt;</li>" in html
        assert 'href="https://example.org/b"' in html

    async def test_internal_fields_never_appear(self, client, db_conn, topic) -> None:
        _finding(db_conn, topic)
        body = (await client.get("/atom/tok-1.xml")).text
        assert "PRIVATE" not in body
        assert "tok-1" not in body

    async def test_same_gate_as_the_unseen_badge_and_this_topic_only(self, client, db_conn, topic) -> None:
        other = crud.create_topic(db_conn, Topic(name="Other", description="d", status=TopicStatus.READY))
        _finding(db_conn, other, summary="other topic")
        _finding(db_conn, topic, summary="muted", disposition=NotifyDisposition.SUPPRESSED_IMPORTANCE)
        _finding(db_conn, topic, summary="queued", disposition=NotifyDisposition.DIGEST_QUEUED)
        _finding(db_conn, topic, summary="kept")
        assert [e.findtext("a:title", namespaces=NS) for e in await _entries(client)] == ["kept"]

    async def test_newest_fifty_first(self, client, db_conn, topic) -> None:
        for i in range(52):
            _finding(db_conn, topic, at=NOW + timedelta(minutes=i), summary=f"n{i}")
        titles = [e.findtext("a:title", namespaces=NS) for e in await _entries(client)]
        assert titles == [f"n{i}" for i in range(51, 1, -1)]

    async def test_entry_ids_are_unique_and_survive_rotation(self, client, db_conn, topic) -> None:
        _finding(db_conn, topic)
        _finding(db_conn, topic, at=NOW + timedelta(hours=1))
        before = [e.findtext("a:id", namespaces=NS) for e in await _entries(client)]
        crud.set_topic_feed_token(db_conn, topic.id, "tok-2")
        after = [e.findtext("a:id", namespaces=NS) for e in await _entries(client, "tok-2")]
        assert before == after
        assert len(set(before)) == 2
        assert all(i.startswith("urn:uuid:") for i in before)

    async def test_control_characters_and_bad_schemes_do_not_break_the_feed(self, client, db_conn, topic) -> None:
        _finding(
            db_conn,
            topic,
            summary="a\x00b\x0bc",
            key_facts=["\x1f"],
            source_urls=["javascript:alert(1)", "https://ok.example/"],
        )
        (entry,) = await _entries(client)
        assert entry.findtext("a:title", namespaces=NS) == "ab c"
        assert entry.find("a:link", NS).get("href") == "https://ok.example/"
        assert "javascript" not in entry.findtext("a:content", namespaces=NS)

    async def test_long_and_missing_summaries_still_get_a_title(self, client, db_conn, topic) -> None:
        _finding(db_conn, topic, summary=None, source_urls=[])
        _finding(db_conn, topic, summary="長" * 500)
        long, missing = await _entries(client)
        assert missing.findtext("a:title", namespaces=NS) == "New information"
        assert missing.find("a:link", NS) is None
        title = long.findtext("a:title", namespaces=NS)
        assert title.startswith("長長") and title.endswith("…") and len(title) <= 200

    async def test_unreadable_finding_is_left_out(self, client, db_conn, topic) -> None:
        """An entry a reader already shows must not be overwritten by an empty one."""
        broken = _finding(db_conn, topic)
        db_conn.execute("UPDATE check_results SET llm_response = NULL WHERE id = ?", (broken.id,))
        assert await _entries(client) == []

    async def test_empty_feed_is_valid(self, client, topic) -> None:
        feed = _parse(await client.get("/atom/tok-1.xml"))
        assert feed.findtext("a:updated", namespaces=NS) == topic.created_at.isoformat()


class TestCapabilityUrl:
    @pytest.mark.parametrize(
        "name", ["nope.xml", pytest.param("x" * 5000 + ".xml", id="long"), "%00.xml", "..%2e.xml", "None.xml"]
    )
    async def test_unknown_and_malformed_tokens_look_the_same(self, client, topic, name) -> None:
        response = await client.get(f"/atom/{name}")
        assert response.status_code == 404
        assert response.text == "Not found\n"

    async def test_disabled_feed_is_404(self, client, db_conn, topic) -> None:
        crud.set_topic_feed_token(db_conn, topic.id, None)
        assert (await client.get("/atom/tok-1.xml")).status_code == 404

    @pytest.mark.parametrize("path", ["", "tok-1", "tok-1.rss", "a/b.xml", "tok-1.xml/"])
    async def test_every_other_path_is_the_same_plain_404(self, client, topic, path) -> None:
        response = await client.get(f"/atom/{path}", headers={"Accept": "text/html"})
        assert response.status_code == 404
        assert response.headers["content-type"].startswith("text/plain")
        assert response.headers["cache-control"] == "private, no-cache"
        assert response.text == "Not found\n"

    @pytest.mark.parametrize("method", ["POST", "PUT", "DELETE"])
    async def test_get_only(self, client, topic, method) -> None:
        assert (await client.request(method, "/atom/tok-1.xml")).status_code == 405

    async def test_if_modified_since(self, client, db_conn, topic) -> None:
        _finding(db_conn, topic)
        first = await client.get("/atom/tok-1.xml")
        assert first.headers["last-modified"] == "Tue, 01 Dec 2026 12:00:00 GMT"
        headers = {"If-Modified-Since": first.headers["last-modified"]}
        unchanged = await client.get("/atom/tok-1.xml", headers=headers)
        assert unchanged.status_code == 304
        assert unchanged.content == b""
        assert unchanged.headers["cache-control"] == first.headers["cache-control"]

        # A finding that lands later under an OLDER check time (AUG-279) is still a change.
        _finding(db_conn, topic, at=NOW - timedelta(minutes=5))
        assert (await client.get("/atom/tok-1.xml", headers=headers)).status_code == 200

    async def test_a_readers_own_clock_never_hides_a_finding(self, client, db_conn, topic) -> None:
        _finding(db_conn, topic)
        headers = {"If-Modified-Since": "Tue, 01 Dec 2026 12:00:30 GMT"}
        assert (await client.get("/atom/tok-1.xml", headers=headers)).status_code == 200

    async def test_revoked_token_is_404_even_when_revalidating(self, client, db_conn, topic) -> None:
        first = await client.get("/atom/tok-1.xml")
        crud.set_topic_feed_token(db_conn, topic.id, "tok-2")
        headers = {"If-Modified-Since": first.headers["last-modified"]}
        assert (await client.get("/atom/tok-1.xml", headers=headers)).status_code == 404

    @pytest.mark.parametrize("token", ["tok-1", "nope"])
    async def test_responses_stay_out_of_shared_caches_and_set_no_cookie(self, client, topic, token) -> None:
        response = await client.get(f"/atom/{token}.xml")
        assert response.headers["cache-control"] == "private, no-cache"
        assert "set-cookie" not in response.headers

    async def test_works_while_setup_is_required(self, client, db_conn, topic) -> None:
        """A reader must never be redirected into the setup wizard."""
        app.state.setup_required = True
        assert (await client.get("/atom/tok-1.xml")).status_code == 200
        assert (await client.get("/atom/nope.xml")).status_code == 404
        assert (await client.post(f"/topics/{topic.id}/feed/rotate")).headers["location"] == "/setup"
        assert _token(db_conn, topic) == "tok-1"

    async def test_host_allowlist_still_applies(self, topic, db_conn) -> None:
        from app.web.host_allowlist import HostAllowlistMiddleware

        guarded = HostAllowlistMiddleware(app, allowed_hosts=())
        app.dependency_overrides[get_db_conn] = lambda: db_conn
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=guarded), base_url="http://evil.test") as ac:
            assert (await ac.get("/atom/tok-1.xml")).status_code == 400
            assert (await ac.get("/atom/tok-1.xml", headers={"Host": "localhost"})).status_code == 200


class TestTokenStaysPrivate:
    @pytest.fixture(autouse=True)
    def _restore_loggers(self, monkeypatch: pytest.MonkeyPatch):
        access = logging.getLogger("uvicorn.access")
        monkeypatch.setattr(access, "filters", [])
        monkeypatch.setattr(logging.root, "handlers", logging.root.handlers[:])

    @pytest.mark.parametrize("path", ["/atom/tok-1.xml", "/atom/tok-1.xml/?x=tok-1", "/proxy/atom/tok-1.xml"])
    def test_access_log(self, monkeypatch, path) -> None:
        setup_logging()
        access = logging.getLogger("uvicorn.access")
        stream = io.StringIO()
        monkeypatch.setattr(access, "handlers", [logging.StreamHandler(stream)])
        monkeypatch.setattr(access, "level", logging.INFO)
        access.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5000", "GET", path, "1.1", 200)
        access.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5000", "GET", "/topics/1", "1.1", 200)
        out = stream.getvalue()
        assert "tok-1" not in out
        assert "/atom/*** HTTP/1.1" in out
        assert "GET /topics/1 HTTP/1.1" in out

    async def test_server_error(self, client, topic, monkeypatch, caplog) -> None:
        def _boom(*_args, **_kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr("app.web.routers.atom.list_findings", _boom)
        with caplog.at_level(logging.DEBUG):
            response = await client.get("/atom/tok-1.xml")
        assert response.status_code == 500
        assert "tok-1" not in response.text
        assert "/atom/***" in caplog.text
        assert "tok-1" not in caplog.text

    def test_topic_repr(self, db_conn, topic) -> None:
        loaded = crud.get_topic(db_conn, topic.id)
        assert loaded is not None and loaded.feed_token == "tok-1"
        assert "tok-1" not in repr(loaded)

    def test_redact_url(self) -> None:
        token = "A" * 43
        assert token not in redact_url(f"https://watch.example.com/atom/{token}.xml")

    async def test_exports_and_api(self, client, db_conn, topic) -> None:
        _finding(db_conn, topic)
        for path in (
            "/export/topics/json",
            "/export/opml",
            f"/topics/{topic.id}/export/json",
            f"/topics/{topic.id}/export/csv",
            "/api/v1/topics",
            f"/api/v1/topics/{topic.id}",
            "/api/v1/findings",
            "/",
        ):
            response = await client.get(path)
            assert response.status_code == 200, path
            assert "tok-1" not in response.text, path


class TestFeedCard:
    async def _post(self, client: httpx.AsyncClient, topic: Topic, action: str) -> httpx.Response:
        return await client.post(f"/topics/{topic.id}/feed/{action}", data={"csrf_token": CSRF})

    async def test_enable_rotate_disable(self, client, db_conn, topic) -> None:
        crud.set_topic_feed_token(db_conn, topic.id, None)
        page = (await client.get(f"/topics/{topic.id}")).text
        assert f'action="/topics/{topic.id}/feed/enable"' in page
        assert "/feed/rotate" not in page

        response = await self._post(client, topic, "enable")
        assert response.status_code == 303
        assert response.headers["location"] == f"/topics/{topic.id}#atom-feed"
        first = _token(db_conn, topic)
        assert first is not None and len(first) >= 43
        page = (await client.get(f"/topics/{topic.id}")).text
        assert f'href="/atom/{first}.xml"' in page
        assert "Anyone with this link can read" in page
        assert "Rotate" in page and "old link stops working" in page

        await self._post(client, topic, "enable")
        assert _token(db_conn, topic) == first, "a replayed Enable must not break the link"

        await self._post(client, topic, "rotate")
        second = _token(db_conn, topic)
        assert second is not None and second != first
        assert (await client.get(f"/atom/{first}.xml")).status_code == 404
        assert (await client.get(f"/atom/{second}.xml")).status_code == 200

        await self._post(client, topic, "disable")
        assert _token(db_conn, topic) is None

        await self._post(client, topic, "rotate")
        assert _token(db_conn, topic) is None, "Rotate from a stale tab must not turn the feed back on"

    @pytest.mark.parametrize("action", ["enable", "rotate", "disable"])
    async def test_csrf_and_missing_topic(self, client, db_conn, topic, action) -> None:
        assert (await client.post(f"/topics/{topic.id}/feed/{action}")).status_code == 403
        assert _token(db_conn, topic) == "tok-1"
        response = await client.post(f"/topics/999/feed/{action}", data={"csrf_token": CSRF})
        assert response.status_code == 404
