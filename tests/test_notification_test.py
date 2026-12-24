"""Tests for POST /notifications/test route."""

import sqlite3
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.config import LLMSettings, NotificationSettings, Settings
from app.main import app
from app.notifications import NotificationDelivery
from app.web.dependencies import get_db_conn, get_settings
from app.webhooks import WebhookOutcome

_DELIVERED = NotificationDelivery(url="json://localhost", ok=True)

CSRF_TEST_TOKEN = "test-csrf-token-for-notification-tests"


def _make_settings(**overrides) -> Settings:
    defaults = {
        "llm": LLMSettings(model="openai/gpt-4o-mini", api_key="test-key-12345678"),
        "notifications": NotificationSettings(urls=["json://localhost"]),
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture
async def client(
    db_conn: sqlite3.Connection,
) -> AsyncGenerator[httpx.AsyncClient, None]:
    """Create a test client with database and settings dependencies overridden."""
    settings = _make_settings()

    def override_db():
        yield db_conn

    def override_settings():
        return settings

    app.dependency_overrides[get_db_conn] = override_db
    app.dependency_overrides[get_settings] = override_settings

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        cookies={"csrf_token": CSRF_TEST_TOKEN},
        headers={"X-CSRF-Token": CSRF_TEST_TOKEN},
    ) as ac:
        yield ac

    app.dependency_overrides.clear()


@pytest.fixture
async def client_no_urls(
    db_conn: sqlite3.Connection,
) -> AsyncGenerator[httpx.AsyncClient, None]:
    """Test client with no notification URLs configured."""
    settings = _make_settings(notifications=NotificationSettings(urls=[]))

    def override_db():
        yield db_conn

    def override_settings():
        return settings

    app.dependency_overrides[get_db_conn] = override_db
    app.dependency_overrides[get_settings] = override_settings

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        cookies={"csrf_token": CSRF_TEST_TOKEN},
        headers={"X-CSRF-Token": CSRF_TEST_TOKEN},
    ) as ac:
        yield ac

    app.dependency_overrides.clear()


# --- Success case ---


async def test_test_notification_success(client: httpx.AsyncClient) -> None:
    """A delivered test returns a green success message."""
    with patch("app.web.routers.settings.send_notification_per_url", new_callable=AsyncMock) as mock_send:
        mock_send.return_value = [_DELIVERED]
        response = await client.post("/notifications/test")

    assert response.status_code == 200
    assert "Notification sent successfully" in response.text
    assert "alert-success" in response.text


async def test_test_notification_calls_send_with_correct_args(client: httpx.AsyncClient) -> None:
    """Route sends the expected title and body."""
    with patch("app.web.routers.settings.send_notification_per_url", new_callable=AsyncMock) as mock_send:
        mock_send.return_value = [_DELIVERED]
        await client.post("/notifications/test")

    mock_send.assert_called_once()
    call_args = mock_send.call_args
    title, body = call_args.args[0], call_args.args[1]
    assert title == "Topic Watch Test"
    assert "test notification" in body.lower()


# --- Failure case ---


async def test_test_notification_delivery_failure(client: httpx.AsyncClient) -> None:
    """When a target refuses the test, a red failure message is shown."""
    with patch("app.web.routers.settings.send_notification_per_url", new_callable=AsyncMock) as mock_send:
        mock_send.return_value = [NotificationDelivery(url="json://localhost", ok=False, error="delivery failed")]
        response = await client.post("/notifications/test")

    assert response.status_code == 200
    assert "Notification delivery failed" in response.text
    assert "alert-warning" in response.text


# --- Exception case ---


async def test_test_notification_exception(client: httpx.AsyncClient) -> None:
    """When the send raises, a red error message is shown."""
    with patch("app.web.routers.settings.send_notification_per_url", new_callable=AsyncMock) as mock_send:
        mock_send.side_effect = RuntimeError("connection refused")
        response = await client.post("/notifications/test")

    assert response.status_code == 200
    assert "Notification error" in response.text
    assert "alert-error" in response.text


# --- No URLs configured ---


async def test_test_notification_no_urls(client_no_urls: httpx.AsyncClient) -> None:
    """When no notification URLs are configured, returns an informative message."""
    response = await client_no_urls.post("/notifications/test")

    assert response.status_code == 200
    assert "No notification URLs configured" in response.text
    assert "alert-warning" in response.text


# --- CSRF protection ---


async def test_test_notification_requires_csrf(db_conn: sqlite3.Connection) -> None:
    """POST /notifications/test returns 403 without a valid CSRF token."""
    settings = _make_settings()

    def override_db():
        yield db_conn

    def override_settings():
        return settings

    app.dependency_overrides[get_db_conn] = override_db
    app.dependency_overrides[get_settings] = override_settings

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as ac:
            response = await ac.post("/notifications/test")

        assert response.status_code == 403
    finally:
        app.dependency_overrides.clear()


# --- webhook parity (AUG-108) ---


@pytest.fixture
async def client_webhooks_only(
    db_conn: sqlite3.Connection,
) -> AsyncGenerator[httpx.AsyncClient, None]:
    """Test client with a webhook target and no Apprise URLs."""
    settings = _make_settings(notifications=NotificationSettings(urls=[], webhook_urls=["https://hooks.example.com/x"]))

    def override_db():
        yield db_conn

    def override_settings():
        return settings

    app.dependency_overrides[get_db_conn] = override_db
    app.dependency_overrides[get_settings] = override_settings

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        cookies={"csrf_token": CSRF_TEST_TOKEN},
        headers={"X-CSRF-Token": CSRF_TEST_TOKEN},
    ) as ac:
        yield ac

    app.dependency_overrides.clear()


async def test_webhook_only_setup_is_tested_not_refused(client_webhooks_only: httpx.AsyncClient) -> None:
    """A webhook-only configuration must be testable, not reported as unconfigured."""
    with patch("app.web.routers.settings.send_webhook", new_callable=AsyncMock) as mock_hook:
        mock_hook.return_value = WebhookOutcome(ok=True, status=200)
        response = await client_webhooks_only.post("/notifications/test")

    assert response.status_code == 200
    assert "No notification URLs configured" not in response.text
    assert "Notification sent successfully" in response.text
    assert "Webhook <code>https://**** [1]</code>: delivered" in response.text
    mock_hook.assert_awaited_once()


async def test_webhook_failure_is_reported_per_channel(client_webhooks_only: httpx.AsyncClient) -> None:
    with patch("app.web.routers.settings.send_webhook", new_callable=AsyncMock) as mock_hook:
        mock_hook.return_value = WebhookOutcome(ok=False, status=500, error="HTTP 500")
        response = await client_webhooks_only.post("/notifications/test")

    assert "Notification delivery failed" in response.text
    assert "Webhook <code>https://**** [1]</code>: failed (HTTP 500)" in response.text


async def test_both_channels_are_exercised(client: httpx.AsyncClient) -> None:
    """With both configured, each channel is attempted and reported separately."""
    settings = _make_settings(
        notifications=NotificationSettings(urls=["json://localhost"], webhook_urls=["https://hooks.example.com/x"])
    )
    app.dependency_overrides[get_settings] = lambda: settings

    with (
        patch("app.web.routers.settings.send_notification_per_url", new_callable=AsyncMock, return_value=[_DELIVERED]),
        patch(
            "app.web.routers.settings.send_webhook",
            new_callable=AsyncMock,
            return_value=WebhookOutcome(ok=True, status=200),
        ) as mock_hook,
    ):
        response = await client.post("/notifications/test")

    assert "Apprise <code>json://**** [1]</code>: delivered" in response.text
    assert "Webhook <code>https://**** [1]</code>: delivered" in response.text
    mock_hook.assert_awaited_once()


async def test_unexpected_error_is_logged(client: httpx.AsyncClient, caplog) -> None:  # noqa: ANN001
    """The 'check the logs' copy must correspond to a log line that exists."""
    import logging

    with (
        caplog.at_level(logging.WARNING, logger="app.web.routers.settings"),
        patch("app.web.routers.settings.send_notification_per_url", new_callable=AsyncMock) as mock_send,
    ):
        mock_send.side_effect = RuntimeError("connection refused")
        response = await client.post("/notifications/test")

    assert "Notification error" in response.text
    assert any("Test notification failed" in r.getMessage() for r in caplog.records)


# --- testing what is in the form, not what is saved (W-I5, D-I9) ---


async def _post_form(client: httpx.AsyncClient, saved: NotificationSettings, form: dict) -> tuple[str, list[str]]:
    """Test ``form`` against ``saved``; returns the page and the Apprise URLs that were sent to."""
    settings = _make_settings(notifications=saved)
    app.dependency_overrides[get_settings] = lambda: settings
    sent: list[str] = []

    async def _send(title: str, body: str, used: Settings) -> list[NotificationDelivery]:
        sent.extend(used.notifications.urls)
        return [NotificationDelivery(url=url, ok="bad" not in url, error="delivery failed") for url in sent]

    with (
        patch("app.web.routers.settings._disk_settings", return_value=settings),
        patch("app.web.routers.settings.send_notification_per_url", side_effect=_send),
    ):
        response = await client.post("/notifications/test", data=form)
    assert response.status_code == 200
    return response.text, sent


async def test_unsaved_urls_are_tested_and_reported_one_by_one(client: httpx.AsyncClient) -> None:
    html, sent = await _post_form(
        client,
        NotificationSettings(urls=["ntfy://saved-secret"]),
        {"notification_urls": "ntfy://**** [1]\ndiscord://bad/token-value", "webhook_urls": ""},
    )
    assert sent == ["ntfy://saved-secret", "discord://bad/token-value"]
    assert "<code>ntfy://**** [1]</code>: delivered" in html
    assert "<code>discord://**** [2]</code>: failed (delivery failed)" in html
    assert "not saved yet" in html
    assert "saved-secret" not in html and "token-value" not in html


async def test_saved_urls_are_not_called_unsaved(client: httpx.AsyncClient) -> None:
    html, _ = await _post_form(
        client, NotificationSettings(urls=["ntfy://alerts"]), {"notification_urls": "ntfy://**** [1]"}
    )
    assert "sent successfully" in html and "not saved yet" not in html


async def test_cleared_boxes_test_nothing(client: httpx.AsyncClient) -> None:
    html, sent = await _post_form(
        client, NotificationSettings(urls=["ntfy://alerts"]), {"notification_urls": "", "webhook_urls": ""}
    )
    assert sent == []
    assert "No notification URLs configured" in html


async def test_stale_placeholder_is_refused(client: httpx.AsyncClient) -> None:
    html, sent = await _post_form(
        client, NotificationSettings(urls=["ntfy://alerts"]), {"notification_urls": "slack://**** [1]"}
    )
    assert sent == []
    assert "Nothing was sent" in html and "does not match a saved URL" in html


async def test_error_text_repeating_the_url_is_withheld(client: httpx.AsyncClient) -> None:
    """An exception's text can quote the credential it choked on."""
    failed = NotificationDelivery(url="json://localhost", ok=False, error="'hunter2[' does not look like an address")
    app.dependency_overrides[get_settings] = lambda: _make_settings(
        notifications=NotificationSettings(urls=["mailto://me:hunter2%5B@example.com"])
    )
    with patch("app.web.routers.settings.send_notification_per_url", new_callable=AsyncMock, return_value=[failed]):
        response = await client.post("/notifications/test")
    assert "hunter2" not in response.text
    assert "see the server logs" in response.text


async def test_settings_page_submits_the_boxes(client: httpx.AsyncClient) -> None:
    with patch("app.web.routers.settings.load_settings", return_value=_make_settings()):
        html = (await client.get("/settings")).text
    assert 'hx-include="#notification_urls, #webhook_urls"' in html
