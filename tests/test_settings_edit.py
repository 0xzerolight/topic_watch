"""Tests for settings editing (POST /settings and save_settings_to_yaml)."""

import html
import re
import sqlite3
from collections.abc import AsyncGenerator
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import yaml

from app.config import ExaSettings, LLMSettings, NotificationSettings, Settings
from app.main import app
from app.web.dependencies import get_db_conn, get_settings


def _make_settings(**overrides) -> Settings:
    defaults = {
        "llm": LLMSettings(model="openai/gpt-4o-mini", api_key="test-key-12345678"),
        "notifications": NotificationSettings(urls=["json://localhost"]),
    }
    defaults.update(overrides)
    return Settings(**defaults)


CSRF_TEST_TOKEN = "test-csrf-token-for-settings-tests"


@pytest.fixture(autouse=True)
def _yaml_owned_llm_credentials(monkeypatch: pytest.MonkeyPatch):
    """Make the LLM block YAML-owned for these tests.

    conftest (like CI) exports TOPIC_WATCH_LLM__MODEL / __API_KEY so the app counts
    as configured. Those exports make both fields environment-owned, which correctly
    keeps them out of the file (AUG-241) — but the subject of most tests here is the
    ordinary YAML-owned path. Tests that are about env ownership set the variable
    they need themselves.
    """
    monkeypatch.delenv("TOPIC_WATCH_LLM__MODEL", raising=False)
    monkeypatch.delenv("TOPIC_WATCH_LLM__API_KEY", raising=False)


def valid_form_data(**overrides) -> dict:
    """A complete, valid POST /settings form payload (override individual fields).

    ``config_revision`` mirrors what GET /settings would have rendered for the
    config file this app state points at (AUG-291); a stale one is refused.
    """
    from app.config import config_revision

    data = {
        "config_revision": config_revision(app.state.config_path),
        "llm_model": "openai/gpt-4o-mini",
        "llm_api_key": "",
        "llm_base_url": "",
        "notification_urls": "",
        "webhook_urls": "",
        "check_interval": "6h",
        "max_articles_per_check": "10",
        "knowledge_state_max_tokens": "2000",
        "article_retention_days": "90",
        "feed_fetch_timeout": "15.0",
        "article_fetch_timeout": "20.0",
        "llm_analysis_timeout": "60",
        "llm_knowledge_timeout": "120",
        "web_page_size": "20",
        "min_confidence_threshold": "0.7",
        "min_relevance_threshold": "0.5",
        "silence_heartbeat_checks": "3",
        "llm_monthly_token_limit": "0",
        "secure_cookies": "true",
        "feed_max_retries": "2",
        "content_fetch_concurrency": "3",
        "scheduler_misfire_grace_time": "300",
        "scheduler_jitter_seconds": "30",
        "llm_max_retries": "2",
        "llm_temperature": "0.2",
        "apprise_timeout_seconds": "30",
    }
    data.update(overrides)
    return data


@pytest.fixture
async def client(
    db_conn: sqlite3.Connection,
) -> AsyncGenerator[httpx.AsyncClient, None]:
    """Test client with DB and settings overrides and CSRF token pre-set."""
    settings = _make_settings()

    # POST /settings reads request.app.state.settings directly, so set it here.
    app.state.settings = settings

    def override_db():
        yield db_conn

    def override_settings():
        return settings

    app.dependency_overrides[get_db_conn] = override_db
    app.dependency_overrides[get_settings] = override_settings

    # Both /settings routes read the config file through load_settings() instead of
    # Depends; with no real file here, stand in the app's own state for the disk
    # generation so a test can drive both by assigning app.state.settings.
    with patch("app.web.routers.settings.load_settings", side_effect=lambda *_a, **_kw: app.state.settings):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            cookies={"csrf_token": CSRF_TEST_TOKEN},
            headers={"X-CSRF-Token": CSRF_TEST_TOKEN},
        ) as ac:
            yield ac

    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Unit tests for save_settings_to_yaml
# ---------------------------------------------------------------------------


class TestValidationHelpers:
    """OVH-153: the _validation seam shared by setup and settings handlers."""

    def test_normalize_base_url_blank_is_none(self) -> None:
        from app.web.routers._validation import normalize_base_url

        assert normalize_base_url("   ") is None

    def test_normalize_base_url_kept_for_local_provider(self) -> None:
        from app.web.routers._validation import normalize_base_url

        assert normalize_base_url("http://localhost:11434") == "http://localhost:11434"

    def test_normalize_base_url_kept_for_cloud_provider(self) -> None:
        from app.web.routers._validation import normalize_base_url

        # base_url is honored for every provider now (OVH-104 reversal); e.g. an
        # OpenAI-compatible gateway configured as openai/<model>.
        assert normalize_base_url("https://opencode.ai/zen/go/v1") == "https://opencode.ai/zen/go/v1"

    def test_format_validation_errors_renders_field_path(self) -> None:
        from pydantic import ValidationError

        from app.web.routers._validation import format_validation_errors

        with pytest.raises(ValidationError) as excinfo:
            _make_settings(max_articles_per_check=0)  # ge=1 constraint trips
        messages = format_validation_errors(excinfo.value)
        assert messages
        assert all(": " in m for m in messages)
        assert any("max_articles_per_check" in m for m in messages)


class TestSaveSettingsToYaml:
    """Direct unit tests for the save_settings_to_yaml function."""

    async def test_writes_valid_yaml(self, tmp_path: Path) -> None:
        """save_settings_to_yaml writes a readable YAML file."""
        from app.config import save_settings_to_yaml

        settings = _make_settings()
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        assert config_file.exists()
        data = yaml.safe_load(config_file.read_text())
        assert isinstance(data, dict)
        assert data["llm"]["model"] == "openai/gpt-4o-mini"
        assert data["llm"]["api_key"] == "test-key-12345678"

    async def test_omits_none_base_url(self, tmp_path: Path) -> None:
        """base_url key should be absent from YAML when it is None."""
        from app.config import save_settings_to_yaml

        settings = _make_settings()
        assert settings.llm.base_url is None
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert "base_url" not in data.get("llm", {})

    async def test_includes_base_url_when_set(self, tmp_path: Path) -> None:
        """base_url should appear in YAML when it is set for a local provider."""
        from app.config import save_settings_to_yaml

        settings = _make_settings(
            llm=LLMSettings(
                model="ollama/llama3",
                api_key="dummy",
                base_url="http://localhost:11434",
            )
        )
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert data["llm"]["base_url"] == "http://localhost:11434"

    async def test_writes_notification_urls_as_list(self, tmp_path: Path) -> None:
        """Notification URLs are written as a YAML list."""
        from app.config import save_settings_to_yaml

        settings = _make_settings(notifications=NotificationSettings(urls=["ntfy://alerts", "discord://webhook/123"]))
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert data["notifications"]["urls"] == ["ntfy://alerts", "discord://webhook/123"]

    async def test_empty_notification_urls_written_as_empty_list(self, tmp_path: Path) -> None:
        """An emptied URL list is written, not omitted.

        The writer patches the existing document (TW-AUD-028), so omitting the key
        would leave the previous targets on disk and resurrect them at the next load.
        """
        from app.config import save_settings_to_yaml

        config_file = tmp_path / "config.yml"
        config_file.write_text('notifications:\n  urls:\n    - "ntfy://previous"\n')
        settings = _make_settings(notifications=NotificationSettings(urls=[]))
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert data["notifications"]["urls"] == []

    async def test_writes_scalar_settings(self, tmp_path: Path) -> None:
        """Scalar settings (interval, max articles, etc.) are written correctly."""
        from app.config import save_settings_to_yaml

        settings = _make_settings(check_interval="12h", max_articles_per_check=25)
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert data["check_interval"] == "12h"
        assert data["max_articles_per_check"] == 25

    async def test_feed_backoff_settings_persist(self, tmp_path: Path) -> None:
        """Feed-backoff tuning survives a save.

        Both fields are documented as user-settable, but were missing from the
        write dict — so any Settings save silently reset a user's values to the
        15/24 defaults.
        """
        from app.config import save_settings_to_yaml

        settings = _make_settings(feed_backoff_base_minutes=45, feed_backoff_cap_hours=72)
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert data["feed_backoff_base_minutes"] == 45
        assert data["feed_backoff_cap_hours"] == 72

    async def test_every_scalar_setting_is_written(self, tmp_path: Path) -> None:
        """No scalar setting may be silently dropped on save.

        Guards the whole class of bug rather than one instance: a field added to
        Settings but forgotten in the write dict reverts to its default the next
        time the user saves anything, with no error.
        """
        from app.config import save_settings_to_yaml

        settings = _make_settings()
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        nested = {"llm", "notifications", "exa"}
        expected = set(Settings.model_fields) - nested
        missing = sorted(expected - set(data))
        assert not missing, f"settings dropped by save_settings_to_yaml: {missing}"


class TestExaSettingsPersistence:
    """Exa config persists through save_settings_to_yaml (each field asserted independently)."""

    async def test_exa_defaults_written(self, tmp_path: Path) -> None:
        """A default (unconfigured) Exa block is always present so it never silently drops."""
        from app.config import save_settings_to_yaml

        settings = _make_settings()
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert data["exa"] == {"enabled": False, "api_key": ""}

    async def test_exa_enabled_persists(self, tmp_path: Path) -> None:
        from app.config import save_settings_to_yaml

        settings = _make_settings(exa=ExaSettings(enabled=True, api_key="exa-key-123"))
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert data["exa"]["enabled"] is True

    async def test_exa_api_key_persists(self, tmp_path: Path) -> None:
        from app.config import save_settings_to_yaml

        settings = _make_settings(exa=ExaSettings(enabled=True, api_key="exa-key-123"))
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert data["exa"]["api_key"] == "exa-key-123"

    async def test_exa_base_url_omitted_when_none(self, tmp_path: Path) -> None:
        from app.config import save_settings_to_yaml

        settings = _make_settings(exa=ExaSettings(enabled=True, api_key="k"))
        assert settings.exa.base_url is None
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert "base_url" not in data["exa"]

    async def test_exa_base_url_written_when_set(self, tmp_path: Path) -> None:
        from app.config import save_settings_to_yaml

        settings = _make_settings(exa=ExaSettings(enabled=True, api_key="k", base_url="https://proxy.example/exa"))
        config_file = tmp_path / "config.yml"
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert data["exa"]["base_url"] == "https://proxy.example/exa"

    async def test_env_exa_key_keeps_on_disk_value(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """An env-sourced Exa key leaves the on-disk key alone (OVH-003/AUG-241)."""
        from app.config import save_settings_to_yaml

        monkeypatch.setenv("TOPIC_WATCH_EXA__API_KEY", "exa-env-secret")
        config_file = tmp_path / "config.yml"
        config_file.write_text('exa:\n  enabled: true\n  api_key: "exa-on-disk"\n')
        settings = _make_settings(exa=ExaSettings(enabled=True, api_key="exa-env-secret"))
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert data["exa"]["api_key"] == "exa-on-disk"
        assert data["exa"]["api_key"] != "exa-env-secret"

    async def test_corrupt_config_does_not_raise(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A corrupt file still saves, and an env-owned secret is left out entirely."""
        from app.config import save_settings_to_yaml

        monkeypatch.setenv("TOPIC_WATCH_LLM__API_KEY", "llm-env-secret")
        monkeypatch.setenv("TOPIC_WATCH_EXA__API_KEY", "exa-env-secret")
        config_file = tmp_path / "config.yml"
        # Unparseable YAML — there is no prior value to preserve, so the key is
        # simply not written. Writing it would materialize the env secret.
        config_file.write_text("llm: [unterminated\n  exa: :::\n")
        settings = _make_settings(
            llm=LLMSettings(model="openai/gpt-4o-mini", api_key="llm-env-secret"),
            exa=ExaSettings(enabled=True, api_key="exa-env-secret"),
        )
        save_settings_to_yaml(settings, config_file)

        data = yaml.safe_load(config_file.read_text())
        assert "api_key" not in data["llm"]
        assert "api_key" not in data["exa"]


# ---------------------------------------------------------------------------
# Route tests for GET /settings
# ---------------------------------------------------------------------------


class TestSettingsGet:
    """Tests for GET /settings."""

    async def test_settings_page_loads(self, client: httpx.AsyncClient) -> None:
        """GET /settings returns 200 with form elements."""
        response = await client.get("/settings")
        assert response.status_code == 200
        assert "<form" in response.text

    async def test_settings_page_shows_model(self, client: httpx.AsyncClient) -> None:
        """Settings page pre-populates the LLM model field."""
        response = await client.get("/settings")
        assert "openai/gpt-4o-mini" in response.text

    async def test_settings_page_has_interval_field(self, client: httpx.AsyncClient) -> None:
        """Settings page includes check_interval field."""
        response = await client.get("/settings")
        assert "check_interval" in response.text

    # ---------------------------------------------------------------------------
    # Route tests for POST /settings
    # ---------------------------------------------------------------------------

    async def test_missing_exa_key_is_not_shown_as_a_masked_one(self, client: httpx.AsyncClient) -> None:
        """W-I10: '...****' looked like a stored key."""
        assert 'placeholder="No key set"' in (await client.get("/settings")).text
        app.state.settings = _make_settings(exa=ExaSettings(api_key="exa-key-123456"))
        assert 'placeholder="exa-...3456"' in (await client.get("/settings")).text


class TestNumericControlsMatchConfig:
    """W-B6: a control stricter than ``Settings`` blocks the whole form from saving."""

    async def test_every_number_input_accepts_what_config_accepts(self, client: httpx.AsyncClient) -> None:
        html = (await client.get("/settings")).text
        inputs = [dict(re.findall(r'(\w+)="([^"]*)"', tag)) for tag in re.findall(r'<input type="number"[^>]*>', html)]
        assert {"llm_temperature", "feed_fetch_timeout", "llm_analysis_timeout"} <= {i["name"] for i in inputs}

        for control in inputs:
            field = Settings.model_fields[control["name"]]
            bounds = {name: getattr(m, name) for m in field.metadata for name in ("ge", "gt", "le") if hasattr(m, name)}
            if field.annotation is float:
                # No step grid: the browser rejects any stored value that is off it.
                assert control["step"] == "any", control["name"]
                assert float(control["min"]) == bounds.get("ge", bounds.get("gt")), control["name"]
            else:
                assert control.get("step", "1") == "1", control["name"]
                lowest = bounds["ge"] if "ge" in bounds else bounds["gt"] + 1
                assert int(control["min"]) == lowest, control["name"]
            assert float(control.get("max", "inf")) == bounds.get("le", float("inf")), control["name"]


class TestSettingsPost:
    """Tests for POST /settings."""

    def _valid_form_data(self, **overrides) -> dict:
        return valid_form_data(**overrides)

    async def test_valid_post_redirects(self, client: httpx.AsyncClient) -> None:
        """POST /settings with valid data redirects to /settings?saved=1."""
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            response = await client.post(
                "/settings",
                data=self._valid_form_data(),
                follow_redirects=False,
            )

        assert response.status_code == 303
        assert response.headers["location"] == "/settings?saved=1"

    async def test_valid_post_updates_app_state(self, client: httpx.AsyncClient, db_conn: sqlite3.Connection) -> None:
        """POST /settings updates app.state.settings with the new values."""
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=self._valid_form_data(
                    llm_model="anthropic/claude-3-haiku-20240307",
                    check_interval="12h",
                ),
                follow_redirects=False,
            )

        assert app.state.settings.llm.model == "anthropic/claude-3-haiku-20240307"
        assert app.state.settings.check_interval == "12h"

    async def test_valid_post_calls_save(self, client: httpx.AsyncClient) -> None:
        """POST /settings calls save_settings_to_yaml."""
        with patch("app.web.routers.settings.save_settings_to_yaml") as mock_save:
            await client.post(
                "/settings",
                data=self._valid_form_data(),
                follow_redirects=False,
            )
            mock_save.assert_called_once()

    async def test_invalid_interval_returns_error(self, client: httpx.AsyncClient) -> None:
        """POST with invalid check_interval returns 422 with an error."""
        response = await client.post(
            "/settings",
            data=self._valid_form_data(check_interval="bogus"),
            follow_redirects=False,
        )
        assert response.status_code == 422
        assert "error" in response.text.lower()

    async def test_empty_llm_model_returns_error(self, client: httpx.AsyncClient) -> None:
        """POST with empty llm_model returns 422."""
        response = await client.post(
            "/settings",
            data=self._valid_form_data(llm_model=""),
            follow_redirects=False,
        )
        assert response.status_code == 422

    async def test_requires_csrf(self, db_conn: sqlite3.Connection) -> None:
        """POST /settings without CSRF token returns 403."""
        settings = _make_settings()
        app.state.settings = settings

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
                response = await ac.post(
                    "/settings",
                    data={
                        "llm_model": "openai/gpt-4o-mini",
                        "check_interval": "6h",
                        "max_articles_per_check": "10",
                    },
                    follow_redirects=False,
                )
            assert response.status_code == 403
        finally:
            app.dependency_overrides.clear()

    async def test_parses_notification_urls_from_textarea(self, client: httpx.AsyncClient) -> None:
        """Newline-separated notification URLs are parsed into a list."""
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=self._valid_form_data(
                    notification_urls="ntfy://topic1\ndiscord://webhook/123\n",
                ),
                follow_redirects=False,
            )

        assert app.state.settings.notifications.urls == [
            "ntfy://topic1",
            "discord://webhook/123",
        ]

    async def test_empty_notification_urls_results_in_empty_list(self, client: httpx.AsyncClient) -> None:
        """Empty notification_urls textarea results in an empty list."""
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=self._valid_form_data(notification_urls=""),
                follow_redirects=False,
            )

        assert app.state.settings.notifications.urls == []

    async def test_saves_to_yaml_with_correct_content(self, client: httpx.AsyncClient, tmp_path: Path) -> None:
        """POST /settings writes the correct content to the YAML file."""
        config_file = tmp_path / "config.yml"

        def save_to_tmp(settings, config_path=None, **kwargs):
            from app.config import save_settings_to_yaml as _real_save

            _real_save(settings, config_file)

        with patch("app.web.routers.settings.save_settings_to_yaml", side_effect=save_to_tmp):
            await client.post(
                "/settings",
                data=self._valid_form_data(
                    llm_model="openai/gpt-4o-mini",
                    check_interval="8h",
                ),
                follow_redirects=False,
            )

        assert config_file.exists()
        data = yaml.safe_load(config_file.read_text())
        assert data["llm"]["model"] == "openai/gpt-4o-mini"
        assert data["check_interval"] == "8h"

    async def test_yaml_parse_error_returns_422(self, client: httpx.AsyncClient) -> None:
        """Non-ValidationError (e.g. YAML ScannerError) returns 422, not 500."""
        import yaml as _yaml

        error = _yaml.scanner.ScannerError("while scanning", None, "could not find expected ':'", None)
        with patch("app.web.routers.settings.Settings", side_effect=error):
            response = await client.post(
                "/settings",
                data=self._valid_form_data(),
                follow_redirects=False,
            )
        assert response.status_code == 422
        assert "failed to save settings" in response.text.lower()

    async def test_save_io_error_returns_422(self, client: httpx.AsyncClient) -> None:
        """I/O error during save_settings_to_yaml returns 422, not 500."""
        with patch(
            "app.web.routers.settings.save_settings_to_yaml",
            side_effect=PermissionError("[Errno 13] Permission denied"),
        ):
            response = await client.post(
                "/settings",
                data=self._valid_form_data(),
                follow_redirects=False,
            )
        assert response.status_code == 422
        assert "failed to save settings" in response.text.lower()

    async def test_settings_page_calls_load_settings(self, db_conn: sqlite3.Connection) -> None:
        """GET /settings calls load_settings() to show fresh values from disk."""
        fresh_settings = _make_settings(check_interval="1d")
        app.state.settings = _make_settings(check_interval="6h")

        def override_db():
            yield db_conn

        app.dependency_overrides[get_db_conn] = override_db

        try:
            with patch("app.web.routers.settings.load_settings", return_value=fresh_settings) as mock_load:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://test",
                    cookies={"csrf_token": CSRF_TEST_TOKEN},
                ) as ac:
                    response = await ac.get("/settings")
                mock_load.assert_called_once()
                assert response.status_code == 200
                # Fresh value (1d) should appear, not stale value (6h)
                assert "1d" in response.text
        finally:
            app.dependency_overrides.clear()

    async def test_min_relevance_threshold_persisted(self, client: httpx.AsyncClient) -> None:
        """min_relevance_threshold from the form is saved, not reset to default."""
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=self._valid_form_data(min_relevance_threshold="0.85"),
                follow_redirects=False,
            )
        assert app.state.settings.min_relevance_threshold == 0.85

    async def test_silence_heartbeat_checks_persisted(self, client: httpx.AsyncClient) -> None:
        """silence_heartbeat_checks from the form is saved, not reset to default."""
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=self._valid_form_data(silence_heartbeat_checks="7"),
                follow_redirects=False,
            )
        assert app.state.settings.silence_heartbeat_checks == 7

    async def test_llm_monthly_token_limit_persisted(self, client: httpx.AsyncClient) -> None:
        """llm_monthly_token_limit from the form is saved, and the page offers the field."""
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data={**self._valid_form_data(), "llm_monthly_token_limit": "1500000"},
                follow_redirects=False,
            )
        assert app.state.settings.llm_monthly_token_limit == 1_500_000
        page = await client.get("/settings")
        assert 'name="llm_monthly_token_limit"' in page.text

    async def test_secure_cookies_persisted(self, client: httpx.AsyncClient) -> None:
        """secure_cookies checkbox from the form is saved, not silently reset to False."""
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=self._valid_form_data(secure_cookies="true"),
                follow_redirects=False,
            )
        assert app.state.settings.secure_cookies is True

    async def test_unchecked_secure_cookies_is_false(self, client: httpx.AsyncClient) -> None:
        """An absent secure_cookies checkbox results in False."""
        data = self._valid_form_data()
        data.pop("secure_cookies")
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post("/settings", data=data, follow_redirects=False)
        assert app.state.settings.secure_cookies is False

    async def test_advanced_fields_round_trip(self, client: httpx.AsyncClient) -> None:
        """Advanced fields editable in the full UI persist their submitted values."""
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=self._valid_form_data(
                    feed_max_retries="5",
                    content_fetch_concurrency="7",
                    scheduler_misfire_grace_time="600",
                    scheduler_jitter_seconds="10",
                    llm_max_retries="4",
                    llm_temperature="0.9",
                    apprise_timeout_seconds="45",
                ),
                follow_redirects=False,
            )
        s = app.state.settings
        assert s.feed_max_retries == 5
        assert s.content_fetch_concurrency == 7
        assert s.scheduler_misfire_grace_time == 600
        assert s.scheduler_jitter_seconds == 10
        assert s.llm_max_retries == 4
        assert s.llm_temperature == 0.9
        assert s.apprise_timeout_seconds == 45

    async def test_unspecified_field_not_silently_changed(self, client: httpx.AsyncClient) -> None:
        """Saving a form preserves current values for fields the form leaves at defaults."""
        app.state.settings = _make_settings(min_relevance_threshold=0.42, secure_cookies=True)
        data = self._valid_form_data(min_relevance_threshold="0.42", secure_cookies="true")
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post("/settings", data=data, follow_redirects=False)
        assert app.state.settings.min_relevance_threshold == 0.42
        assert app.state.settings.secure_cookies is True

    async def test_edit_takes_effect_without_scheduler_restart(self, client: httpx.AsyncClient) -> None:
        """OVH-015/036: a settings edit updates app.state (read live by the tick) without restart.

        The scheduler reads settings from app.state at tick time, so update_settings must NOT
        tear down / restart the scheduler — it only refreshes app.state.settings.
        """
        with (
            patch("app.web.routers.settings.save_settings_to_yaml"),
            patch("app.scheduler.start_scheduler") as mock_start,
            patch("app.scheduler.stop_scheduler") as mock_stop,
        ):
            await client.post(
                "/settings",
                data=self._valid_form_data(check_interval="12h"),
                follow_redirects=False,
            )
        # New value is live in app.state for the next tick.
        assert app.state.settings.check_interval == "12h"
        # No scheduler churn: reload is via app.state, not a restart.
        mock_start.assert_not_called()
        mock_stop.assert_not_called()

    async def test_cloud_provider_base_url_kept(self, client: httpx.AsyncClient) -> None:
        """POST /settings with a cloud provider model keeps base_url (OpenAI-compatible gateway)."""
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=self._valid_form_data(
                    llm_model="openai/glm-5.2",
                    llm_base_url="https://opencode.ai/zen/go/v1",
                ),
                follow_redirects=False,
            )
        assert app.state.settings.llm.base_url == "https://opencode.ai/zen/go/v1"


class TestApiKeyRetention:
    """OVH-081: a blank api-key field retains the existing key; a non-blank one overwrites."""

    async def test_blank_key_retains_existing(self, client: httpx.AsyncClient) -> None:
        """Submitting an empty llm_api_key keeps the current (sentinel) key."""
        sentinel = "sk-sentinel-do-not-wipe"
        app.state.settings = _make_settings(llm=LLMSettings(model="openai/gpt-4o-mini", api_key=sentinel))
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=valid_form_data(llm_api_key=""),
                follow_redirects=False,
            )
        assert app.state.settings.llm.api_key == sentinel

    async def test_nonblank_key_overwrites(self, client: httpx.AsyncClient) -> None:
        """Submitting a non-blank llm_api_key replaces the existing key."""
        app.state.settings = _make_settings(llm=LLMSettings(model="openai/gpt-4o-mini", api_key="sk-old"))
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=valid_form_data(llm_api_key="sk-new-explicit"),
                follow_redirects=False,
            )
        assert app.state.settings.llm.api_key == "sk-new-explicit"


class TestPublicUrlField:
    async def test_saved_and_shown(self, client: httpx.AsyncClient) -> None:
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post("/settings", data=valid_form_data(public_url="https://watch.example.com/"))
        assert app.state.settings.public_url == "https://watch.example.com"
        assert 'value="https://watch.example.com"' in (await client.get("/settings")).text

        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post("/settings", data=valid_form_data(public_url=""))
        assert app.state.settings.public_url == ""

    async def test_a_relative_url_is_refused(self, client: httpx.AsyncClient) -> None:
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            response = await client.post("/settings", data=valid_form_data(public_url="watch.example.com"))
        assert response.status_code == 422
        assert "full http:// or https:// address" in response.text


class TestDeliveryUrlMasking:
    """AUG-127: saved Apprise/webhook URLs are never rendered in clear text."""

    _SECRET_APPRISE = "ntfy://user:s3cr3t-token@ntfy.example.com/alerts"
    _SECRET_WEBHOOK = "https://hooks.example.com/services/T000/B111/xoxb-secret"

    def _with_targets(self) -> None:
        app.state.settings = _make_settings(
            notifications=NotificationSettings(
                urls=[self._SECRET_APPRISE, "discord://id/other-token"],
                webhook_urls=[self._SECRET_WEBHOOK],
            )
        )

    async def test_get_settings_masks_saved_targets(self, client: httpx.AsyncClient) -> None:
        self._with_targets()
        # GET /settings renders from the on-disk config, not app.state.
        with patch("app.web.routers.settings.load_settings", return_value=app.state.settings):
            response = await client.get("/settings")
        assert response.status_code == 200
        assert "s3cr3t-token" not in response.text
        assert "other-token" not in response.text
        assert "xoxb-secret" not in response.text
        assert "ntfy://**** [1]" in response.text
        assert "discord://**** [2]" in response.text
        assert "https://**** [1]" in response.text

    async def test_untouched_masked_entries_are_preserved_on_save(self, client: httpx.AsyncClient) -> None:
        """Saving an unrelated field does not wipe the delivery targets."""
        self._with_targets()
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=valid_form_data(
                    notification_urls="ntfy://**** [1]\ndiscord://**** [2]",
                    webhook_urls="https://**** [1]",
                ),
                follow_redirects=False,
            )
        assert app.state.settings.notifications.urls == [self._SECRET_APPRISE, "discord://id/other-token"]
        assert app.state.settings.notifications.webhook_urls == [self._SECRET_WEBHOOK]

    async def test_a_tag_stays_visible_and_survives_an_untouched_save(self, client: httpx.AsyncClient) -> None:
        app.state.settings = _make_settings(notifications=NotificationSettings(urls=[f"phone={self._SECRET_APPRISE}"]))
        page = (await client.get("/settings")).text
        assert "phone=ntfy://**** [1]" in page
        assert "s3cr3t-token" not in page
        assert "To send only important findings somewhere" in page

        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post("/settings", data=valid_form_data(notification_urls="phone=ntfy://**** [1]"))
        assert app.state.settings.notifications.urls == [f"phone={self._SECRET_APPRISE}"]

    @pytest.mark.parametrize(
        ("submitted", "saved"),
        [
            ("desk=ntfy://**** [1]", "desk=ntfy://user:s3cr3t-token@ntfy.example.com/alerts"),
            ("ntfy://**** [1]", "ntfy://user:s3cr3t-token@ntfy.example.com/alerts"),
        ],
    )
    async def test_a_tag_can_change_without_retyping_the_url(
        self, client: httpx.AsyncClient, submitted: str, saved: str
    ) -> None:
        app.state.settings = _make_settings(notifications=NotificationSettings(urls=[f"phone={self._SECRET_APPRISE}"]))
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post("/settings", data=valid_form_data(notification_urls=submitted))
        assert app.state.settings.notifications.urls == [saved]

    @pytest.mark.parametrize(
        ("line", "tag"),
        [
            ("Phone=ntfy://secret-topic", "Phone"),
            ("my phone = ntfy://secret-topic", "my phone"),
            ("=ntfy://secret-topic", ""),
            ("Phone=ntfy://**** [1]", "Phone"),
        ],
    )
    async def test_an_invalid_tag_is_refused_with_the_allowed_form(
        self, client: httpx.AsyncClient, line: str, tag: str
    ) -> None:
        """Read as untagged, the whole line would be saved as a URL that can never deliver."""
        self._with_targets()
        with patch("app.web.routers.settings.save_settings_to_yaml") as save:
            response = await client.post("/settings", data=valid_form_data(notification_urls=line))
        assert response.status_code == 422
        page = html.unescape(response.text)
        assert f"notification_urls: '{tag}' is not a valid tag" in page
        assert "lowercase letters, digits, - and _" in page
        save.assert_not_called()
        assert app.state.settings.notifications.urls == [self._SECRET_APPRISE, "discord://id/other-token"]

    async def test_an_invalid_tag_from_the_config_file_is_refused_behind_its_mask(
        self, client: httpx.AsyncClient
    ) -> None:
        stored = f"Phone={self._SECRET_APPRISE}"
        app.state.settings = _make_settings(notifications=NotificationSettings(urls=[stored]))
        with patch("app.web.routers.settings.save_settings_to_yaml") as save:
            response = await client.post("/settings", data=valid_form_data(notification_urls="**** [1]"))
        assert response.status_code == 422
        assert "'Phone' is not a valid tag" in html.unescape(response.text)
        assert "s3cr3t-token" not in response.text
        save.assert_not_called()

    async def test_a_url_with_an_equals_sign_of_its_own_is_not_taken_for_a_tag(self, client: httpx.AsyncClient) -> None:
        urls = ["ntfy://alerts?priority=high", "mailto://me:a=b@example.com", "phone=json://host/?+X-Token=abc"]
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            response = await client.post("/settings", data=valid_form_data(notification_urls="\n".join(urls)))
        assert response.status_code == 303
        assert app.state.settings.notifications.urls == urls

    async def test_deleting_a_masked_line_removes_that_target(self, client: httpx.AsyncClient) -> None:
        self._with_targets()
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=valid_form_data(notification_urls="discord://**** [2]"),
                follow_redirects=False,
            )
        assert app.state.settings.notifications.urls == ["discord://id/other-token"]

    async def test_typing_a_real_url_replaces_the_masked_one(self, client: httpx.AsyncClient) -> None:
        self._with_targets()
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=valid_form_data(notification_urls="ntfy://replacement\ndiscord://**** [2]"),
                follow_redirects=False,
            )
        assert app.state.settings.notifications.urls == ["ntfy://replacement", "discord://id/other-token"]

    async def test_a_mask_that_does_not_match_its_index_is_rejected(self, client: httpx.AsyncClient) -> None:
        """A placeholder pointing at a different scheme is never silently resolved."""
        self._with_targets()
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            response = await client.post(
                "/settings",
                data=valid_form_data(notification_urls="slack://**** [1]"),
                follow_redirects=False,
            )
        assert response.status_code == 422
        assert "does not match a saved URL" in response.text
        assert app.state.settings.notifications.urls == [self._SECRET_APPRISE, "discord://id/other-token"]

    async def test_out_of_range_index_is_rejected(self, client: httpx.AsyncClient) -> None:
        """A placeholder is never stored as if it were a delivery URL."""
        self._with_targets()
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            response = await client.post(
                "/settings",
                data=valid_form_data(notification_urls="ntfy://**** [9]"),
                follow_redirects=False,
            )
        assert response.status_code == 422
        assert app.state.settings.notifications.urls == [self._SECRET_APPRISE, "discord://id/other-token"]


class TestSecretEchoOnErrorPages:
    """AUG-017: a submitted key never survives into an error re-render."""

    async def test_422_never_echoes_the_submitted_llm_key(self, client: httpx.AsyncClient) -> None:
        response = await client.post(
            "/settings",
            data=valid_form_data(llm_model="", llm_api_key="sk-typed-then-rejected"),
            follow_redirects=False,
        )
        assert response.status_code == 422
        assert "sk-typed-then-rejected" not in response.text

    async def test_validation_error_re_render_never_echoes_the_key(self, client: httpx.AsyncClient) -> None:
        """A Pydantic failure (not the explicit blank-model guard) blanks the key too."""
        response = await client.post(
            "/settings",
            data=valid_form_data(llm_api_key="sk-typed-then-rejected", max_articles_per_check="-5"),
            follow_redirects=False,
        )
        assert response.status_code == 422
        assert "sk-typed-then-rejected" not in response.text

    async def test_save_failure_re_render_never_echoes_the_key(self, client: httpx.AsyncClient) -> None:
        with patch("app.web.routers.settings.save_settings_to_yaml", side_effect=OSError("disk full")):
            response = await client.post(
                "/settings",
                data=valid_form_data(llm_api_key="sk-typed-then-rejected"),
                follow_redirects=False,
            )
        assert response.status_code == 422
        assert "sk-typed-then-rejected" not in response.text

    async def test_settings_page_is_not_stored(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/settings")
        assert response.headers["cache-control"] == "no-store"

    async def test_settings_error_page_is_not_stored(self, client: httpx.AsyncClient) -> None:
        response = await client.post("/settings", data=valid_form_data(llm_model=""), follow_redirects=False)
        assert response.headers["cache-control"] == "no-store"


class TestEnvSourcedSecretSafety:
    """OVH-003: an env-supplied API key must not be materialized into plaintext YAML."""

    async def test_env_key_not_written_when_blank_submitted(
        self, client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When the key is env-sourced and the field is blank, save preserves the on-disk key."""
        # On-disk YAML has an explicit (different) key; env supplies the live value.
        config_file = tmp_path / "config.yml"
        config_file.write_text('llm:\n  model: "openai/gpt-4o-mini"\n  api_key: "sk-on-disk-original"\n')
        monkeypatch.setenv("TOPIC_WATCH_LLM__API_KEY", "sk-env-secret-keep-out")
        # The running app's in-memory settings reflect the env value (as load_settings would).
        app.state.settings = _make_settings(
            llm=LLMSettings(model="openai/gpt-4o-mini", api_key="sk-env-secret-keep-out")
        )
        app.state.config_path = config_file

        def save_real(settings, config_path=None, **kwargs):
            from app.config import save_settings_to_yaml as _real_save

            _real_save(settings, config_path or config_file, **kwargs)

        with patch("app.web.routers.settings.save_settings_to_yaml", side_effect=save_real):
            await client.post(
                "/settings",
                data=valid_form_data(llm_api_key=""),
                follow_redirects=False,
            )

        data = yaml.safe_load(config_file.read_text())
        # The env secret must NOT have leaked into the plaintext file.
        assert data["llm"]["api_key"] != "sk-env-secret-keep-out"
        # The prior on-disk value is preserved.
        assert data["llm"]["api_key"] == "sk-on-disk-original"

    async def test_env_key_edit_is_guarded_noop(
        self, client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Editing the env-overridden key field does not overwrite the on-disk value."""
        config_file = tmp_path / "config.yml"
        config_file.write_text('llm:\n  model: "openai/gpt-4o-mini"\n  api_key: "sk-on-disk-original"\n')
        monkeypatch.setenv("TOPIC_WATCH_LLM__API_KEY", "sk-env-secret")
        app.state.settings = _make_settings(llm=LLMSettings(model="openai/gpt-4o-mini", api_key="sk-env-secret"))
        app.state.config_path = config_file

        def save_real(settings, config_path=None, **kwargs):
            from app.config import save_settings_to_yaml as _real_save

            _real_save(settings, config_path or config_file, **kwargs)

        with patch("app.web.routers.settings.save_settings_to_yaml", side_effect=save_real):
            # Operator types a new key in the UI; env override means this is a no-op on disk.
            await client.post(
                "/settings",
                data=valid_form_data(llm_api_key="sk-typed-in-ui"),
                follow_redirects=False,
            )

        data = yaml.safe_load(config_file.read_text())
        assert data["llm"]["api_key"] == "sk-on-disk-original"

    async def test_settings_page_marks_env_key_readonly(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When the key is env-sourced, the API-key field is rendered read-only with a note."""
        monkeypatch.setenv("TOPIC_WATCH_LLM__API_KEY", "sk-env-secret")
        response = await client.get("/settings")
        assert response.status_code == 200
        assert "set via environment" in response.text.lower()


class TestEnvOwnedControlsAreReadOnly:
    """C5-2: a control the environment owns says so instead of silently doing nothing.

    Every Docker install sets TOPIC_WATCH_SECURE_COOKIES, so the Secure Cookies toggle
    was editable, reported "saved", and changed nothing — forever.
    """

    async def test_secure_cookies_toggle_is_disabled(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TOPIC_WATCH_SECURE_COOKIES", "false")
        page = await client.get("/settings")
        assert '<input type="checkbox" name="secure_cookies" value="true" role="switch" disabled' in page.text
        assert page.text.lower().count("set via environment") >= 1

    async def test_secure_cookies_toggle_is_editable_without_the_variable(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TOPIC_WATCH_SECURE_COOKIES", raising=False)
        page = await client.get("/settings")
        assert '<input type="checkbox" name="secure_cookies" value="true" role="switch"' in page.text
        assert 'name="secure_cookies" value="true" role="switch" disabled' not in page.text

    async def test_env_owned_model_and_base_url_are_disabled(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The documented Ollama override file owns both of these."""
        monkeypatch.setenv("TOPIC_WATCH_LLM__MODEL", "ollama/llama3.3")
        monkeypatch.setenv("TOPIC_WATCH_LLM__BASE_URL", "http://localhost:11434")
        page = await client.get("/settings")
        assert 'id="llm_model" name="llm_model" required disabled' in page.text
        assert 'id="llm_base_url" name="llm_base_url" disabled' in page.text

    async def test_env_owned_scalar_is_disabled(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TOPIC_WATCH_WEB_PAGE_SIZE", "42")
        page = await client.get("/settings")
        assert 'id="web_page_size" name="web_page_size"' in page.text
        assert 'name="web_page_size"' in page.text
        marker = page.text.index('name="web_page_size"')
        assert "disabled" in page.text[marker : marker + 200]

    async def test_env_owned_notification_urls_textarea_is_disabled(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TOPIC_WATCH_NOTIFICATIONS__URLS", '["ntfy://from-env"]')
        page = await client.get("/settings")
        assert 'id="notification_urls" name="notification_urls" rows="4" disabled' in page.text

    async def test_untouched_controls_stay_editable(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only the owned control is locked; the rest of the form still works."""
        monkeypatch.setenv("TOPIC_WATCH_SECURE_COOKIES", "true")
        page = await client.get("/settings")
        assert 'id="check_interval" name="check_interval" required disabled' not in page.text
        assert 'id="web_page_size" name="web_page_size" disabled' not in page.text

    async def test_env_owned_model_does_not_block_a_save(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A disabled control submits nothing, which must not read as "field required"."""
        monkeypatch.setenv("TOPIC_WATCH_LLM__MODEL", "openai/gpt-4o-mini")
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            response = await client.post("/settings", data=valid_form_data(llm_model=""), follow_redirects=False)
        assert response.status_code == 303

    async def test_a_blank_model_is_still_refused_when_yaml_owns_it(self, client: httpx.AsyncClient) -> None:
        response = await client.post("/settings", data=valid_form_data(llm_model=""), follow_redirects=False)
        assert response.status_code == 422
        assert "llm_model" in response.text

    async def test_error_re_render_shows_the_env_value_not_a_blank_box(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A 422 caused by another field must not show the locked control as empty."""
        monkeypatch.setenv("TOPIC_WATCH_WEB_PAGE_SIZE", "42")
        app.state.settings = _make_settings(web_page_size=42)
        response = await client.post(
            "/settings",
            data=valid_form_data(check_interval="not-an-interval", web_page_size=""),
            follow_redirects=False,
        )
        assert response.status_code == 422
        assert 'id="web_page_size" name="web_page_size"' in response.text
        marker = response.text.index('id="web_page_size"')
        assert 'value="42"' in response.text[marker : marker + 220]

    async def test_a_locked_key_field_is_never_echoed(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The read-only treatment must not put the env-supplied secret in the page."""
        monkeypatch.setenv("TOPIC_WATCH_LLM__API_KEY", "sk-env-secret-keep-out")
        app.state.settings = _make_settings(llm=LLMSettings(model="openai/m", api_key="sk-env-secret-keep-out"))
        response = await client.post(
            "/settings", data=valid_form_data(check_interval="not-an-interval"), follow_redirects=False
        )
        assert response.status_code == 422
        assert "sk-env-secret-keep-out" not in response.text


class TestConfigGenerationCheck:
    """AUG-291: a save is applied to the generation the page rendered, or refused."""

    @pytest.fixture
    def config_file(self, tmp_path: Path) -> Path:
        from app.config import load_settings

        config = tmp_path / "config.yml"
        config.write_text('llm:\n  model: "openai/gpt-4o-mini"\n  api_key: "sk-on-disk"\ncheck_interval: "6h"\n')
        app.state.config_path = config
        app.state.settings = load_settings(config_path=config)
        return config

    @pytest.fixture
    async def disk_client(
        self, db_conn: sqlite3.Connection, config_file: Path
    ) -> AsyncGenerator[httpx.AsyncClient, None]:
        """A client whose /settings routes read the real file, not a patched stand-in."""

        def override_db():
            yield db_conn

        app.dependency_overrides[get_db_conn] = override_db
        app.dependency_overrides[get_settings] = lambda: app.state.settings
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            cookies={"csrf_token": CSRF_TEST_TOKEN},
            headers={"X-CSRF-Token": CSRF_TEST_TOKEN},
        ) as ac:
            yield ac
        app.dependency_overrides.clear()

    async def test_get_renders_the_current_revision(self, disk_client: httpx.AsyncClient, config_file: Path) -> None:
        from app.config import config_revision

        page = await disk_client.get("/settings")
        assert f'name="config_revision" value="{config_revision(config_file)}"' in page.text

    async def test_matching_revision_saves(self, disk_client: httpx.AsyncClient, config_file: Path) -> None:
        response = await disk_client.post(
            "/settings", data=valid_form_data(check_interval="8h"), follow_redirects=False
        )
        assert response.status_code == 303
        assert yaml.safe_load(config_file.read_text())["check_interval"] == "8h"

    async def test_stale_revision_is_refused(self, disk_client: httpx.AsyncClient, config_file: Path) -> None:
        """A tab opened before an external edit cannot overwrite that edit."""
        form = valid_form_data(check_interval="8h")  # revision of the file as it is now
        config_file.write_text(
            'llm:\n  model: "openai/gpt-4o-mini"\n  api_key: "sk-rotated"\ncheck_interval: "6h"\n'
        )  # someone edits the file underneath the open tab

        response = await disk_client.post("/settings", data=form, follow_redirects=False)

        assert response.status_code == 409
        assert "changed on disk" in response.text
        data = yaml.safe_load(config_file.read_text())
        assert data["llm"]["api_key"] == "sk-rotated"
        assert data["check_interval"] == "6h"

    async def test_submission_without_a_revision_is_refused(self, disk_client: httpx.AsyncClient) -> None:
        form = valid_form_data()
        form.pop("config_revision")
        response = await disk_client.post("/settings", data=form, follow_redirects=False)
        assert response.status_code == 409

    async def test_blank_key_keeps_the_key_the_file_has(
        self, disk_client: httpx.AsyncClient, config_file: Path
    ) -> None:
        """A key rotated on disk is not overwritten by the stale in-memory one."""
        config_file.write_text('llm:\n  model: "openai/gpt-4o-mini"\n  api_key: "sk-rotated"\n')
        app.state.settings = _make_settings(llm=LLMSettings(model="openai/gpt-4o-mini", api_key="sk-stale"))

        response = await disk_client.post("/settings", data=valid_form_data(), follow_redirects=False)

        assert response.status_code == 303
        assert yaml.safe_load(config_file.read_text())["llm"]["api_key"] == "sk-rotated"


class TestEnvOwnedValuesAreNeverPersisted:
    """AUG-241: provenance covers every field, not just the two API keys."""

    @staticmethod
    def _save_to(config_file: Path):
        def save_real(settings, config_path=None, **kwargs):
            from app.config import save_settings_to_yaml as _real_save

            _real_save(settings, config_path or config_file, **kwargs)

        return save_real

    async def test_env_scalar_is_not_written_and_still_wins_live(
        self, client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An env-supplied interval neither reaches the file nor loses to the form."""
        config_file = tmp_path / "config.yml"
        config_file.write_text('llm:\n  model: "openai/gpt-4o-mini"\n  api_key: "sk"\ncheck_interval: "3h"\n')
        monkeypatch.setenv("TOPIC_WATCH_CHECK_INTERVAL", "12h")
        app.state.config_path = config_file

        with patch("app.web.routers.settings.save_settings_to_yaml", side_effect=self._save_to(config_file)):
            await client.post("/settings", data=valid_form_data(check_interval="6h"), follow_redirects=False)

        # The file keeps its own value; the env value was never materialized.
        assert yaml.safe_load(config_file.read_text())["check_interval"] == "3h"
        # And the live object reflects the environment, not the ignored form value.
        assert app.state.settings.check_interval == "12h"

    async def test_env_notification_urls_are_not_written(
        self, client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Env-supplied delivery URLs carry tokens and must stay out of the file."""
        config_file = tmp_path / "config.yml"
        config_file.write_text('notifications:\n  urls:\n    - "ntfy://from-yaml"\n')
        monkeypatch.setenv("TOPIC_WATCH_NOTIFICATIONS__URLS", '["ntfy://user:env-token@example.com/x"]')
        app.state.config_path = config_file
        app.state.settings = _make_settings(
            notifications=NotificationSettings(urls=["ntfy://user:env-token@example.com/x"])
        )

        with patch("app.web.routers.settings.save_settings_to_yaml", side_effect=self._save_to(config_file)):
            await client.post(
                "/settings",
                data=valid_form_data(notification_urls="ntfy://**** [1]"),
                follow_redirects=False,
            )

        written = config_file.read_text()
        assert "env-token" not in written
        assert yaml.safe_load(written)["notifications"]["urls"] == ["ntfy://from-yaml"]

    async def test_env_base_url_is_not_written(
        self, client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A non-secret env value is env-owned too — the form cannot overwrite it."""
        config_file = tmp_path / "config.yml"
        config_file.write_text('llm:\n  model: "openai/gpt-4o-mini"\n  api_key: "sk"\n')
        monkeypatch.setenv("TOPIC_WATCH_LLM__BASE_URL", "http://gateway.internal:8080")
        app.state.config_path = config_file

        with patch("app.web.routers.settings.save_settings_to_yaml", side_effect=self._save_to(config_file)):
            await client.post(
                "/settings",
                data=valid_form_data(llm_base_url="http://typed-by-user"),
                follow_redirects=False,
            )

        assert "base_url" not in yaml.safe_load(config_file.read_text())["llm"]
        assert app.state.settings.llm.base_url == "http://gateway.internal:8080"

    async def test_empty_env_var_still_owns_the_field(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Presence, not truthiness: an empty env var still outranks YAML."""
        from app.config import env_owned_field_paths, is_api_key_env_sourced

        monkeypatch.setenv("TOPIC_WATCH_LLM__API_KEY", "")
        assert ("llm", "api_key") in env_owned_field_paths()
        assert is_api_key_env_sourced() is True

    async def test_unrelated_env_vars_are_not_field_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A prefixed variable that maps to no field never suppresses a real one."""
        from app.config import env_owned_field_paths

        monkeypatch.setenv("TOPIC_WATCH_CONFIG_PATH", str(tmp_path / "elsewhere.yml"))
        monkeypatch.setenv("TOPIC_WATCH_LLM__NOT_A_FIELD", "x")
        owned = env_owned_field_paths()
        assert ("config_path",) not in owned
        assert ("llm", "not_a_field") not in owned


class TestExaSettingsWeb:
    """POST /settings and GET /settings wiring for the Exa Search card."""

    async def test_enable_exa_and_key_persist_to_state(self, client: httpx.AsyncClient) -> None:
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=valid_form_data(enable_exa="true", exa_api_key="new-exa-key"),
                follow_redirects=False,
            )
        assert app.state.settings.exa.enabled is True
        assert app.state.settings.exa.api_key == "new-exa-key"

    async def test_unchecked_enable_exa_is_false(self, client: httpx.AsyncClient) -> None:
        app.state.settings = _make_settings(exa=ExaSettings(enabled=True, api_key="k"))
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post("/settings", data=valid_form_data(), follow_redirects=False)  # no enable_exa
        assert app.state.settings.exa.enabled is False

    async def test_blank_exa_key_retains_current(self, client: httpx.AsyncClient) -> None:
        app.state.settings = _make_settings(exa=ExaSettings(enabled=True, api_key="existing-exa"))
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            await client.post(
                "/settings",
                data=valid_form_data(enable_exa="true", exa_api_key=""),
                follow_redirects=False,
            )
        assert app.state.settings.exa.api_key == "existing-exa"

    async def test_422_never_echoes_the_submitted_exa_key(self, client: httpx.AsyncClient) -> None:
        """AUG-017: a validation error must not write the submitted key back into the page."""
        response = await client.post(
            "/settings",
            data=valid_form_data(llm_model="", enable_exa="true", exa_api_key="typed-exa-key"),
            follow_redirects=False,
        )
        assert response.status_code == 422
        assert "typed-exa-key" not in response.text

    async def test_env_exa_key_not_written_when_blank(
        self, client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """OVH-003 for Exa: an env-sourced Exa key is never materialized into plaintext YAML."""
        config_file = tmp_path / "config.yml"
        config_file.write_text(
            'llm:\n  model: "openai/gpt-4o-mini"\n  api_key: "sk"\n'
            'exa:\n  enabled: true\n  api_key: "exa-on-disk-original"\n'
        )
        monkeypatch.setenv("TOPIC_WATCH_EXA__API_KEY", "exa-env-secret-keep-out")
        app.state.settings = _make_settings(exa=ExaSettings(enabled=True, api_key="exa-env-secret-keep-out"))
        app.state.config_path = config_file

        def save_real(settings, config_path=None, **kwargs):
            from app.config import save_settings_to_yaml as _real_save

            _real_save(settings, config_path or config_file, **kwargs)

        with patch("app.web.routers.settings.save_settings_to_yaml", side_effect=save_real):
            await client.post(
                "/settings",
                data=valid_form_data(enable_exa="true", exa_api_key=""),
                follow_redirects=False,
            )

        data = yaml.safe_load(config_file.read_text())
        assert data["exa"]["api_key"] != "exa-env-secret-keep-out"
        assert data["exa"]["api_key"] == "exa-on-disk-original"

    async def test_settings_page_marks_exa_env_key_readonly(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TOPIC_WATCH_EXA__API_KEY", "exa-env-secret")
        response = await client.get("/settings")
        assert response.status_code == 200
        assert "TOPIC_WATCH_EXA__API_KEY" in response.text


class TestExaEnableRequiresKey:
    """AUG-099 at the form boundary: enabling Exa without a key is an error, not a no-op."""

    async def test_enable_without_key_is_rejected(self, client: httpx.AsyncClient) -> None:
        app.state.settings = _make_settings(exa=ExaSettings(enabled=False, api_key=""))
        response = await client.post(
            "/settings",
            data=valid_form_data(enable_exa="true", exa_api_key=""),
            follow_redirects=False,
        )
        assert response.status_code == 422
        assert "Exa API key" in response.text
        assert app.state.settings.exa.enabled is False

    async def test_enable_with_key_is_accepted(self, client: httpx.AsyncClient) -> None:
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            response = await client.post(
                "/settings",
                data=valid_form_data(enable_exa="true", exa_api_key="exa-key-123"),
                follow_redirects=False,
            )
        assert response.status_code == 303
        assert app.state.settings.exa.enabled is True

    async def test_enable_with_existing_key_is_accepted(self, client: httpx.AsyncClient) -> None:
        """A blank field means "keep the current key", which satisfies the requirement."""
        app.state.settings = _make_settings(exa=ExaSettings(enabled=True, api_key="already-set"))
        with patch("app.web.routers.settings.save_settings_to_yaml"):
            response = await client.post(
                "/settings",
                data=valid_form_data(enable_exa="true", exa_api_key=""),
                follow_redirects=False,
            )
        assert response.status_code == 303
        assert app.state.settings.exa.enabled is True


class TestTestLLMConfiguration:
    """POST /settings/test-llm (AUG-111): probes the currently EDITED, unsaved form
    values through the exact same live-analysis call path as production, by
    reusing ``verify_llm_credentials`` (AUG-335) rather than a second probe shape.
    """

    async def test_settings_page_has_the_test_button(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/settings")
        assert 'hx-post="/settings/test-llm"' in response.text

    async def test_probes_the_edited_unsaved_model_not_the_saved_one(self, client: httpx.AsyncClient) -> None:
        app.state.settings = _make_settings(llm=LLMSettings(model="openai/gpt-4o-mini", api_key="sk-saved"))
        with patch("app.web.routers.settings.verify_llm_credentials", return_value=None) as mock_check:
            response = await client.post(
                "/settings/test-llm",
                data={"llm_model": "anthropic/claude-haiku-4-5", "llm_api_key": "sk-typed", "llm_base_url": ""},
            )
        assert response.status_code == 200
        mock_check.assert_called_once_with(model="anthropic/claude-haiku-4-5", api_key="sk-typed", base_url=None)

    async def test_success_message(self, client: httpx.AsyncClient) -> None:
        with patch("app.web.routers.settings.verify_llm_credentials", return_value=None):
            response = await client.post(
                "/settings/test-llm",
                data={"llm_model": "openai/gpt-4o-mini", "llm_api_key": "sk-typed", "llm_base_url": ""},
            )
        assert response.status_code == 200
        assert "succeeded" in response.text.lower()

    async def test_failure_renders_the_key_free_message(self, client: httpx.AsyncClient) -> None:
        from app.web.routers.settings import LLMValidationError

        with patch(
            "app.web.routers.settings.verify_llm_credentials",
            side_effect=LLMValidationError("Authentication failed: the API key was rejected by the provider."),
        ):
            response = await client.post(
                "/settings/test-llm",
                data={"llm_model": "openai/gpt-4o-mini", "llm_api_key": "sk-typed-then-rejected", "llm_base_url": ""},
            )
        assert response.status_code == 200
        assert "Authentication failed" in response.text
        # The submitted key must never be echoed back into the page (AUG-017 class).
        assert "sk-typed-then-rejected" not in response.text

    async def test_blank_api_key_keeps_the_current_saved_key(self, client: httpx.AsyncClient) -> None:
        """A blank key field means "test with the currently saved key" (mirrors Save)."""
        app.state.settings = _make_settings(llm=LLMSettings(model="openai/gpt-4o-mini", api_key="sk-on-disk"))
        with patch("app.web.routers.settings.verify_llm_credentials", return_value=None) as mock_check:
            response = await client.post(
                "/settings/test-llm",
                data={"llm_model": "openai/gpt-4o-mini", "llm_api_key": "", "llm_base_url": ""},
            )
        assert response.status_code == 200
        mock_check.assert_called_once_with(model="openai/gpt-4o-mini", api_key="sk-on-disk", base_url=None)

    async def test_blank_model_is_refused_without_calling_the_probe(self, client: httpx.AsyncClient) -> None:
        with patch("app.web.routers.settings.verify_llm_credentials") as mock_check:
            response = await client.post(
                "/settings/test-llm",
                data={"llm_model": "", "llm_api_key": "sk-typed", "llm_base_url": ""},
            )
        assert response.status_code == 200
        assert "model" in response.text.lower()
        mock_check.assert_not_called()

    async def test_env_owned_model_uses_the_environment_value(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An env-owned control renders disabled and submits nothing — the probe
        must use the value that will actually run, not a blank string (C5-4)."""
        monkeypatch.setenv("TOPIC_WATCH_LLM__MODEL", "ollama/llama3.3")
        app.state.settings = _make_settings(llm=LLMSettings(model="ollama/llama3.3", api_key=""))
        with patch("app.web.routers.settings.verify_llm_credentials", return_value=None) as mock_check:
            response = await client.post(
                "/settings/test-llm",
                # A disabled control submits nothing — the browser sends "".
                data={"llm_model": "", "llm_api_key": "", "llm_base_url": ""},
            )
        assert response.status_code == 200
        mock_check.assert_called_once_with(model="ollama/llama3.3", api_key="", base_url=None)

    async def test_requires_csrf(self, db_conn: sqlite3.Connection) -> None:
        settings = _make_settings()
        app.state.settings = settings

        def override_db():
            yield db_conn

        def override_settings():
            return settings

        app.dependency_overrides[get_db_conn] = override_db
        app.dependency_overrides[get_settings] = override_settings
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
                response = await ac.post(
                    "/settings/test-llm",
                    data={"llm_model": "openai/gpt-4o-mini", "llm_api_key": "x", "llm_base_url": ""},
                )
            assert response.status_code == 403
        finally:
            app.dependency_overrides.clear()


class TestHeartbeatDisableResetsState:
    """AUG-260: turning the Silence Heartbeat off reconciles state at save time."""

    def _latched_topic(self, db_conn: sqlite3.Connection):
        from datetime import UTC, datetime

        from app.crud import claim_heartbeat_alert, create_notification_intents, create_topic, create_webhook_intents
        from app.models import NotificationKind, PendingNotification, PendingWebhook, Topic, TopicStatus

        topic = create_topic(db_conn, Topic(name="Outage", description="d", status=TopicStatus.READY))
        claim_heartbeat_alert(db_conn, topic.id, datetime.now(UTC))
        create_notification_intents(
            db_conn,
            [
                PendingNotification(
                    topic_id=topic.id,
                    title="Topic Watch: Outage (sources failing)",
                    body="body",
                    url="json://localhost",
                    kind=NotificationKind.HEARTBEAT_ALERT,
                    latch_value="2026-08-20T10:00:00+00:00",
                )
            ],
        )
        hook = PendingWebhook(topic_id=topic.id, url="https://h.example", kind=NotificationKind.HEARTBEAT_ALERT)
        create_webhook_intents(db_conn, [hook])
        db_conn.commit()
        return topic

    def _state(self, db_conn: sqlite3.Connection, topic_id: int) -> tuple[object, list[str]]:
        latch = db_conn.execute("SELECT heartbeat_alerted_at FROM topics WHERE id = ?", (topic_id,)).fetchone()[0]
        statuses = [
            row[0]
            for row in db_conn.execute(
                "SELECT status FROM pending_notifications WHERE topic_id = :id "
                "UNION ALL SELECT status FROM pending_webhooks WHERE topic_id = :id",
                {"id": topic_id},
            ).fetchall()
        ]
        return latch, statuses

    async def test_saving_zero_clears_latches_and_queued_messages(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection, tmp_path: Path
    ) -> None:
        app.state.settings = _make_settings(silence_heartbeat_checks=3)
        app.state.config_path = tmp_path / "config.yml"
        topic = self._latched_topic(db_conn)

        response = await client.post("/settings", data=valid_form_data(silence_heartbeat_checks="0"))
        assert response.status_code == 303

        latch, statuses = self._state(db_conn, topic.id)
        assert latch is None
        assert statuses == ["revoked", "revoked"]

    async def test_saving_a_positive_value_leaves_state_alone(
        self, client: httpx.AsyncClient, db_conn: sqlite3.Connection, tmp_path: Path
    ) -> None:
        app.state.settings = _make_settings(silence_heartbeat_checks=3)
        app.state.config_path = tmp_path / "config.yml"
        topic = self._latched_topic(db_conn)

        response = await client.post("/settings", data=valid_form_data(silence_heartbeat_checks="5"))
        assert response.status_code == 303

        latch, statuses = self._state(db_conn, topic.id)
        assert latch is not None
        assert statuses == ["pending", "pending"]
