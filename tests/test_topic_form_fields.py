"""The mute terms, search query, frequency and routing fields on the topic forms."""

import re
import sqlite3
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock

import httpx
import pytest

from app.config import LLMSettings, Settings
from app.crud import create_topic, get_topic, get_topic_by_name
from app.main import app
from app.models import SEARCH_QUERY_MAX_CHARS, NotifyFrequency, Topic, TopicStatus
from app.web.dependencies import get_db_conn, get_settings

CSRF_TOKEN = "test-csrf-token-for-topic-form-fields"

_BASE = {"name": "Form Topic", "description": "What changed", "feed_mode": "auto"}
_FIELDS = {
    "mute_terms": "rumor\nleak",
    "search_query": '"elden ring" dlc',
    "notify_frequency": "weekly",
    "notify_rules": "phone=4\nmail=2",
}


@pytest.fixture
async def client(db_conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[httpx.AsyncClient]:
    settings = Settings(llm=LLMSettings(model="openai/gpt-4o-mini", api_key="test-key"))
    app.dependency_overrides[get_db_conn] = lambda: db_conn
    app.dependency_overrides[get_settings] = lambda: settings
    monkeypatch.setattr("app.web.routers.background._run_init", AsyncMock())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        cookies={"csrf_token": CSRF_TOKEN},
        headers={"X-CSRF-Token": CSRF_TOKEN},
    ) as ac:
        yield ac


def _seed(conn: sqlite3.Connection, **overrides) -> Topic:
    topic = create_topic(
        conn, Topic(**{"name": "Seeded", "description": "d", "status": TopicStatus.READY, **overrides})
    )
    conn.commit()
    return topic


def _assert_echoed(html: str) -> None:
    assert re.search(r'<textarea id="mute_terms"[^>]*>rumor\nleak</textarea>', html)
    assert re.search(r'<input type="text" id="search_query"[^>]*value="&#34;elden ring&#34; dlc"', html)
    assert re.search(r'<option value="weekly"\s+selected>', html)
    assert len(re.findall(r"<option [^>]*selected", html)) == 1
    assert re.search(r'<textarea id="notify_rules"[^>]*>phone=4\nmail=2</textarea>', html)


def _assert_stored(topic: Topic | None) -> None:
    assert topic is not None
    assert topic.mute_terms == ["rumor", "leak"]
    assert topic.search_query == '"elden ring" dlc'
    assert topic.notify_frequency is NotifyFrequency.WEEKLY
    assert topic.notify_rules == {"phone": 4, "mail": 2}


async def test_thresholds_accept_any_step(client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
    """The server stores 0.755; a step of 0.01 made the browser refuse to submit it."""
    topic = _seed(db_conn, confidence_threshold=0.755)
    for path in ("/topics/new", f"/topics/{topic.id}/edit"):
        html = (await client.get(path)).text
        for name in ("confidence_threshold", "relevance_threshold"):
            assert re.search(rf'<input type="number" id="{name}"[^>]*min="0" max="1" step="any"', html), (path, name)


class TestAddForm:
    async def test_blank_form_defaults_to_instant(self, client: httpx.AsyncClient) -> None:
        html = (await client.get("/topics/new")).text
        assert re.search(r'<textarea id="mute_terms"[^>]*></textarea>', html)
        assert re.search(r'<textarea id="notify_rules"[^>]*></textarea>', html)
        assert re.search(r'<option value="instant"\s+selected>', html)
        assert f'maxlength="{SEARCH_QUERY_MAX_CHARS}"' in html

    async def test_create_saves_every_field(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        response = await client.post("/topics", data={**_BASE, **_FIELDS})
        assert response.status_code == 303
        _assert_stored(get_topic_by_name(db_conn, "Form Topic"))

    async def test_rejected_form_echoes_every_field(self, client: httpx.AsyncClient) -> None:
        response = await client.post("/topics", data={**_BASE, **_FIELDS, "importance_threshold": "9"})
        assert response.status_code == 422
        _assert_echoed(response.text)


class TestEditForm:
    async def test_form_shows_the_stored_values(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        topic = _seed(
            db_conn,
            mute_terms=["rumor", "leak"],
            search_query='"elden ring" dlc',
            notify_frequency=NotifyFrequency.WEEKLY,
            notify_rules={"phone": 4, "mail": 2},
        )
        _assert_echoed((await client.get(f"/topics/{topic.id}/edit")).text)

    async def test_edit_saves_then_clears_every_field(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        topic = _seed(db_conn)
        assert topic.id is not None
        response = await client.post(f"/topics/{topic.id}/edit", data={**_BASE, **_FIELDS})
        assert response.status_code == 303
        _assert_stored(get_topic(db_conn, topic.id))

        blank = dict.fromkeys(_FIELDS, "")
        await client.post(f"/topics/{topic.id}/edit", data={**_BASE, **blank})
        cleared = get_topic(db_conn, topic.id)
        assert cleared is not None
        assert (cleared.mute_terms, cleared.search_query, cleared.notify_rules) == ([], None, {})
        assert cleared.notify_frequency is NotifyFrequency.INSTANT

    async def test_rejected_edit_echoes_the_submission(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection
    ) -> None:
        """What was typed comes back, not what is stored."""
        topic = _seed(db_conn, mute_terms=["stored"], search_query="stored", notify_rules={"stored": 1})
        assert topic.id is not None
        response = await client.post(f"/topics/{topic.id}/edit", data={**_BASE, **_FIELDS, "importance_threshold": "9"})
        assert response.status_code == 422
        _assert_echoed(response.text)
        stored = get_topic(db_conn, topic.id)
        assert stored is not None and stored.mute_terms == ["stored"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("mute_terms", "x" * 51, "Each mute term"),
        ("search_query", "x" * (SEARCH_QUERY_MAX_CHARS + 1), "Search query must be"),
        ("notify_frequency", "hourly", "Invalid notify frequency"),
        ("notify_rules", "phone=9", "Routing rule"),
    ],
)
@pytest.mark.parametrize("editing", [False, True])
async def test_bad_value_is_a_422(
    client: httpx.AsyncClient, db_conn: sqlite3.Connection, editing: bool, field: str, value: str, message: str
) -> None:
    url = f"/topics/{_seed(db_conn).id}/edit" if editing else "/topics"
    response = await client.post(url, data={**_BASE, field: value})
    assert response.status_code == 422
    assert message in response.text
    assert get_topic_by_name(db_conn, "Form Topic") is None
