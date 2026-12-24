"""Tests for the notification module: Apprise wrapper and formatting.

Also covers the persistent notification retry-drain single-flight/claim
behaviour (OVH-017), which lives in ``app.checker.retry_pending_notifications``.
"""

import asyncio
import collections
import email
import json
import logging
import threading
from unittest.mock import MagicMock, patch

import apprise
import pytest

from app.analysis.llm import NoveltyResult
from app.checker import retry_pending_notifications
from app.config import LLMSettings, NotificationSettings, Settings
from app.crud import create_pending_notification, create_topic, list_pending_notifications
from app.database import get_connection, init_db
from app.models import NotificationDelivery, PendingNotification, Topic, TopicStatus
from app.notifications import (
    NOTIFICATION_BODY_CHAR_LIMIT,
    NOTIFICATION_TITLE_CHAR_LIMIT,
    _deliver_one,
    _is_placeholder_url,
    format_notification,
    redact_url,
    route_targets,
    send_notification,
    send_notification_per_url,
    split_target,
)


def _make_settings(**overrides) -> Settings:
    defaults = {
        "llm": LLMSettings(model="openai/gpt-4o-mini", api_key="test-key"),
        "notifications": NotificationSettings(urls=["json://hooks.example.com"]),
    }
    defaults.update(overrides)
    return Settings(**defaults)


# --- example/placeholder URL guard (example-URL leak guard) ---


class TestPlaceholderGuard:
    """A copied-but-unedited example URL must be dropped, never delivered."""

    async def test_placeholder_url_skipped_real_url_delivered(self) -> None:
        settings = _make_settings(
            notifications=NotificationSettings(urls=["ntfy://your-topic-name", "json://hooks.example.com"])
        )
        with patch("app.notifications.apprise.Apprise") as mock_ap:
            inst = mock_ap.return_value
            inst.add.return_value = True
            inst.notify.return_value = True
            results = await send_notification_per_url("T", "B", settings)

        by_url = {r.url: r for r in results}
        assert by_url["ntfy://your-topic-name"].ok is False
        assert "placeholder" in (by_url["ntfy://your-topic-name"].error or "")
        assert by_url["json://hooks.example.com"].ok is True
        # The placeholder never reached Apprise; the real URL did.
        inst.add.assert_called_once_with("json://hooks.example.com")

    async def test_marker_as_substring_of_a_component_is_delivered(self) -> None:
        """AUG-245: a real topic merely containing a marker must not be refused."""
        real = "ntfy://api_token-alerts"
        settings = _make_settings(notifications=NotificationSettings(urls=[real]))
        with patch("app.notifications.apprise.Apprise") as mock_ap:
            inst = mock_ap.return_value
            inst.add.return_value = True
            inst.notify.return_value = True
            results = await send_notification_per_url("T", "B", settings)

        assert results[0].ok is True
        inst.add.assert_called_once_with(real)

    def test_shipped_example_urls_are_all_refused(self) -> None:
        for url in (
            "ntfy://your-topic-name",
            "discord://webhook_id/webhook_token",
            "tgram://bot_token/chat_id",
            "slack://token_a/token_b/token_c/channel",
        ):
            assert _is_placeholder_url(url) is True, url

    def test_credential_bearing_path_is_not_a_placeholder(self) -> None:
        assert _is_placeholder_url("https://hooks.example.com/api_tokens/abc") is False


class TestTargetDeduplication:
    """AUG-246: a repeated target must not double every alert."""

    def test_repeated_notification_url_is_collapsed(self) -> None:
        settings = NotificationSettings(urls=["json://a", "json://b", "json://a"])
        assert settings.urls == ["json://a", "json://b"]

    def test_repeated_webhook_url_is_collapsed(self) -> None:
        settings = NotificationSettings(webhook_urls=["https://a/h", "https://a/h"])
        assert settings.webhook_urls == ["https://a/h"]

    def test_distinct_spellings_are_preserved(self) -> None:
        settings = NotificationSettings(webhook_urls=["https://a/h", "https://a/h/"])
        assert settings.webhook_urls == ["https://a/h", "https://a/h/"]


# --- format_notification ---


class TestSplitTarget:
    """An optional ``tag=`` in front of a target line."""

    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            ("phone=ntfy://alerts", ("phone", "ntfy://alerts")),
            ("on-call_2 = tgram://bot/chat", ("on-call_2", "tgram://bot/chat")),
            ("phone=ntfys://u:p@host/t?priority=high", ("phone", "ntfys://u:p@host/t?priority=high")),
            # An Apprise URL has "://" before any "=" of its own, so it is never tagged.
            ("ntfy://alerts?priority=high", (None, "ntfy://alerts?priority=high")),
            ("mailto://me:a=b@example.com", (None, "mailto://me:a=b@example.com")),
            ("json://host/?+X-Token=abc", (None, "json://host/?+X-Token=abc")),
            # Outside the tag grammar, so the line stays whole and is reported as invalid.
            ("Phone=ntfy://alerts", (None, "Phone=ntfy://alerts")),
            ("a tag=ntfy://alerts", (None, "a tag=ntfy://alerts")),
            ("=ntfy://alerts", (None, "=ntfy://alerts")),
        ],
    )
    def test_split(self, line: str, expected: tuple[str | None, str]) -> None:
        assert split_target(line) == expected


class TestRouteTargets:
    LINES = ("ntfy://all", "phone=ntfy://phone", "mail=mailto://me")  # noqa: RUF012

    @pytest.mark.parametrize(
        ("rules", "importance", "expected"),
        [
            ({}, 1, ["ntfy://all", "ntfy://phone", "mailto://me"]),
            ({"phone": 4}, 3, ["ntfy://all", "mailto://me"]),
            ({"phone": 4}, 4, ["ntfy://all", "ntfy://phone", "mailto://me"]),
            ({"gone": 5}, 1, ["ntfy://all", "ntfy://phone", "mailto://me"]),
            # A message without a rating, such as an outage alert, goes everywhere.
            ({"phone": 4}, None, ["ntfy://all", "ntfy://phone", "mailto://me"]),
        ],
    )
    def test_rules(self, rules: dict[str, int], importance: int | None, expected: list[str]) -> None:
        assert route_targets(list(self.LINES), rules, importance) == expected

    def test_rules_that_would_silence_everything_fall_back_to_all(self) -> None:
        assert route_targets(["phone=ntfy://a", "mail=mailto://b"], {"phone": 4, "mail": 3}, 2) == [
            "ntfy://a",
            "mailto://b",
        ]

    def test_one_url_under_two_tags_is_sent_to_once(self) -> None:
        assert route_targets(["phone=ntfy://a", "night=ntfy://a"], {"phone": 4}, 5) == ["ntfy://a"]


class TestFormatNotification:
    """Tests for notification formatting."""

    def test_title_includes_topic_name(self) -> None:
        novelty = NoveltyResult(
            has_new_info=True,
            summary="New release date announced",
            confidence=0.9,
        )
        title, body = format_notification("Elden Ring DLC", novelty)
        assert title == "Elden Ring DLC: New release date announced"

    def test_body_includes_summary(self) -> None:
        novelty = NoveltyResult(
            has_new_info=True,
            summary="Price announced at $39.99",
            confidence=0.9,
        )
        _, body = format_notification("Test", novelty)
        assert "Price announced at $39.99" in body

    def test_body_includes_key_facts(self) -> None:
        novelty = NoveltyResult(
            has_new_info=True,
            summary="Update",
            key_facts=["Fact one", "Fact two"],
            confidence=0.9,
        )
        _, body = format_notification("Test", novelty)
        assert "Fact one" in body
        assert "Fact two" in body
        assert "Key facts:" in body

    def test_body_includes_source_urls(self) -> None:
        novelty = NoveltyResult(
            has_new_info=True,
            summary="Update",
            source_urls=["https://example.com/article"],
            confidence=0.9,
        )
        _, body = format_notification("Test", novelty)
        assert "https://example.com/article" in body
        assert "Sources:" in body

    def test_handles_no_summary(self) -> None:
        novelty = NoveltyResult(
            has_new_info=True,
            key_facts=["A fact"],
            confidence=0.9,
        )
        title, body = format_notification("Test", novelty)
        assert title == "Test"
        assert "A fact" in body

    def test_handles_empty_novelty(self) -> None:
        novelty = NoveltyResult(has_new_info=True, confidence=0.8)
        title, body = format_notification("Test", novelty)
        assert title == "Test"
        assert isinstance(body, str)

    def test_long_topic_name_is_capped_in_the_title(self) -> None:
        novelty = NoveltyResult(has_new_info=True, summary="x", confidence=0.9)
        title, _ = format_notification("N" * 5000, novelty)
        assert len(title) <= NOTIFICATION_TITLE_CHAR_LIMIT
        assert title.endswith("...")

    def test_title_and_body_together_fit_one_discord_message(self) -> None:
        """Apprise sends Discord the title, a CRLF and the body as one 2000-character message."""
        novelty = NoveltyResult(
            has_new_info=True,
            summary="S" * 3000,
            corrects="C" * 500,
            key_facts=["F" * 500 for _ in range(20)],
            confidence=0.9,
        )
        title, body = format_notification("Test", novelty, "https://watch.example.com/topics/1")
        assert len(title) == NOTIFICATION_TITLE_CHAR_LIMIT
        assert len(title) + len("\r\n") + len(body) <= 2000

    def test_oversized_body_is_capped_and_keeps_the_score_footer(self) -> None:
        novelty = NoveltyResult(
            has_new_info=True,
            summary="S" * 4000,
            key_facts=["F" * 500 for _ in range(20)],
            source_urls=[f"https://example.com/{'p' * 300}/{i}" for i in range(20)],
            confidence=0.9,
            relevance=0.8,
            importance=4,
        )
        _, body = format_notification("Test", novelty)
        assert len(body) <= NOTIFICATION_BODY_CHAR_LIMIT
        assert body.endswith("\n\nImportance 4/5 · confidence 90% · relevance 80%")
        assert "[trimmed to fit the notification channel]" in body

    def test_source_urls_are_dropped_whole_never_cut(self) -> None:
        long_url = "https://example.com/" + "p" * 4000
        novelty = NoveltyResult(
            has_new_info=True,
            summary="Short summary",
            source_urls=[long_url],
            confidence=0.9,
        )
        _, body = format_notification("Test", novelty)
        # Either the whole URL is present or none of it — never a broken prefix.
        assert long_url not in body
        assert "https://example.com/pppp" not in body
        assert "[trimmed to fit the notification channel]" in body

    def test_normal_payload_carries_no_omission_marker(self) -> None:
        novelty = NoveltyResult(
            has_new_info=True,
            summary="Short",
            key_facts=["One"],
            source_urls=["https://example.com/a"],
            confidence=0.9,
        )
        _, body = format_notification("Test", novelty)
        assert "[trimmed to fit the notification channel]" not in body
        assert "https://example.com/a" in body

    def test_scores_are_one_rounded_footer_line(self) -> None:
        novelty = NoveltyResult(has_new_info=True, summary="Update", confidence=0.916, relevance=0.736, importance=4)
        _, body = format_notification("Test", novelty)
        assert body == "Update\n\nImportance 4/5 · confidence 92% · relevance 74%"

    def test_title_headline_is_one_trimmed_line(self) -> None:
        novelty = NoveltyResult(has_new_info=True, summary="  First line\n\nsecond " + "x" * 400, confidence=0.9)
        title, _ = format_notification("Test", novelty)
        assert title.startswith("Test: First line second xxx")
        assert title.endswith("...")
        assert len(title) == NOTIFICATION_TITLE_CHAR_LIMIT

    def test_blank_summary_leaves_no_dangling_separator(self) -> None:
        novelty = NoveltyResult(has_new_info=True, summary=" \n ", confidence=0.9)
        title, _ = format_notification("Test", novelty)
        assert title == "Test"

    def test_correction_names_the_fact_it_replaces(self) -> None:
        novelty = NoveltyResult(
            has_new_info=True,
            summary="Launch moved to May 12.",
            key_facts=["Launch is May 12"],
            corrects="Launch is April 3",
            confidence=0.9,
        )
        title, body = format_notification("Test", novelty)
        assert title == "Test: Launch moved to May 12. (correction)"
        assert body.startswith("Launch moved to May 12.\nPreviously: Launch is April 3\n\nKey facts:")

    def test_ordinary_finding_is_not_called_a_correction(self) -> None:
        title, body = format_notification("Test", NoveltyResult(has_new_info=True, summary="Update", confidence=0.9))
        assert "correction" not in title
        assert "Previously" not in body

    def test_oversized_correction_keeps_both_limits_and_its_marks(self) -> None:
        novelty = NoveltyResult(
            has_new_info=True, summary="S" * 4000, corrects="C" * 4000, confidence=0.9, importance=4
        )
        title, body = format_notification("Test", novelty)
        assert len(title) == NOTIFICATION_TITLE_CHAR_LIMIT
        assert title.endswith("... (correction)")
        assert len(body) <= NOTIFICATION_BODY_CHAR_LIMIT
        assert "\nPreviously: CCC" in body
        assert "[trimmed to fit the notification channel]" in body
        assert body.endswith("Importance 4/5 · confidence 90% · relevance 0%")


# --- send_notification ---


class TestTopicLink:
    """``topic_url`` closes the message, inside the same length limit."""

    LINK = "https://watch.example.com/topics/7"

    def test_the_link_is_the_last_line(self) -> None:
        plain = format_notification("T", NoveltyResult(has_new_info=True, summary="News", confidence=0.9))[1]
        linked = format_notification("T", NoveltyResult(has_new_info=True, summary="News", confidence=0.9), self.LINK)[
            1
        ]
        assert linked == f"{plain}\n\n{self.LINK}"

    def test_the_link_survives_an_oversized_finding(self) -> None:
        novelty = NoveltyResult(has_new_info=True, summary="x" * 5000, key_facts=["f" * 300] * 9, confidence=0.9)
        body = format_notification("T", novelty, self.LINK)[1]
        assert len(body) <= NOTIFICATION_BODY_CHAR_LIMIT
        assert body.endswith(f"\n{self.LINK}")


class TestSendNotification:
    """Tests for the Apprise send wrapper (async)."""

    @patch("app.notifications.apprise.Apprise")
    async def test_sends_successfully(self, mock_apprise: MagicMock) -> None:
        mock_instance = MagicMock()
        mock_instance.notify.return_value = True
        mock_apprise.return_value = mock_instance
        settings = _make_settings()

        result = await send_notification("Title", "Body", settings)

        assert result is True
        mock_instance.add.assert_called_once_with("json://hooks.example.com")
        mock_instance.notify.assert_called_once_with(title="Title", body="Body", body_format=apprise.NotifyFormat.TEXT)

    @patch("app.notifications.apprise.Apprise")
    async def test_adds_multiple_urls(self, mock_apprise: MagicMock) -> None:
        mock_instance = MagicMock()
        mock_instance.notify.return_value = True
        mock_apprise.return_value = mock_instance
        settings = _make_settings(
            notifications=NotificationSettings(urls=["json://hooks.example.com", "slack://token/channel"])
        )

        await send_notification("T", "B", settings)

        assert mock_instance.add.call_count == 2

    async def test_returns_false_when_no_urls(self) -> None:
        settings = _make_settings(notifications=NotificationSettings(urls=[]))
        result = await send_notification("Title", "Body", settings)
        assert result is False

    @patch("app.notifications.apprise.Apprise")
    async def test_returns_false_on_delivery_failure(self, mock_apprise: MagicMock) -> None:
        mock_instance = MagicMock()
        mock_instance.notify.return_value = False
        mock_apprise.return_value = mock_instance
        settings = _make_settings()

        result = await send_notification("Title", "Body", settings)

        assert result is False

    @patch("app.notifications.apprise.Apprise")
    async def test_returns_false_on_timeout(self, mock_apprise: MagicMock) -> None:
        """A hung notify is abandoned after apprise_timeout_seconds, returning False."""
        mock_instance = MagicMock()

        _blocker = threading.Event()

        def slow_notify(**_kwargs):
            # Block for 2s — longer than the 1s timeout so wait_for fires,
            # but short enough that the abandoned thread exits quickly.
            _blocker.wait(2)
            return True

        mock_instance.notify.side_effect = slow_notify
        mock_apprise.return_value = mock_instance
        settings = _make_settings(apprise_timeout_seconds=1)

        result = await send_notification("Title", "Body", settings)

        assert result is False

    async def test_one_targets_timeout_preserves_sibling_successes(self) -> None:
        """AUG-071: a stalled channel must not fabricate failure for its siblings."""
        blocker = threading.Event()

        def fake_deliver(title: str, body: str, url: str) -> NotificationDelivery:
            if url == "json://slow":
                blocker.wait(2)
            return NotificationDelivery(url=url, ok=True)

        settings = _make_settings(
            notifications=NotificationSettings(urls=["json://fast", "json://slow"]),
            apprise_timeout_seconds=1,
        )
        with patch("app.notifications._deliver_one", side_effect=fake_deliver):
            results = await send_notification_per_url("Title", "Body", settings)
        blocker.set()

        by_url = {r.url: r for r in results}
        assert by_url["json://fast"].ok is True
        assert by_url["json://fast"].timed_out is False
        assert by_url["json://slow"].ok is False
        assert by_url["json://slow"].timed_out is True

    @patch("app.notifications.apprise.Apprise")
    async def test_returns_false_on_exception(self, mock_apprise: MagicMock) -> None:
        mock_instance = MagicMock()
        mock_instance.notify.side_effect = Exception("Connection refused")
        mock_apprise.return_value = mock_instance
        settings = _make_settings()

        result = await send_notification("Title", "Body", settings)

        assert result is False


# --- pending notification drain single-flight / claim (OVH-017) ---


def _enqueue_notifications(db_path, count: int) -> list[int]:  # noqa: ANN001
    """Insert ``count`` pending notifications, returning their ids."""
    conn = get_connection(db_path)
    try:
        topic = create_topic(conn, Topic(name="Notif", description="d", status=TopicStatus.READY))
        conn.commit()
        ids: list[int] = []
        for i in range(count):
            n = create_pending_notification(
                conn,
                PendingNotification(topic_id=topic.id, title=f"T{i}", body=f"B{i}", url=f"json://t{i}"),
            )
            ids.append(n.id)
        conn.commit()
        return ids
    finally:
        conn.close()


class TestNotificationDrainSingleFlight:
    """Overlapping drains deliver each pending notification exactly once."""

    async def test_two_concurrent_drains_deliver_each_item_once(self, tmp_path) -> None:  # noqa: ANN001
        """Two drains launched together send each pending notification once."""
        db_path = tmp_path / "test.db"
        init_db(db_path)
        _enqueue_notifications(db_path, 3)
        settings = _make_settings()

        sent_counts: collections.Counter[str] = collections.Counter()
        first_send_started = asyncio.Event()
        release = asyncio.Event()

        async def slow_send(title: str, body: str, url: str, timeout_s: float) -> NotificationDelivery:
            first_send_started.set()
            await release.wait()
            sent_counts[title] += 1
            return NotificationDelivery(url=url, ok=True)

        with patch("app.checker.send_single_notification", side_effect=slow_send):
            drain1 = asyncio.create_task(retry_pending_notifications(settings=settings, db_path=db_path))
            await first_send_started.wait()
            drain2 = asyncio.create_task(retry_pending_notifications(settings=settings, db_path=db_path))
            await asyncio.sleep(0)  # let drain2 observe the single-flight guard
            release.set()
            await asyncio.gather(drain1, drain2)

        assert dict(sent_counts) == {"T0": 1, "T1": 1, "T2": 1}

        verify = get_connection(db_path)
        try:
            assert list_pending_notifications(verify) == []
        finally:
            verify.close()

    async def test_claimed_row_skipped_by_second_drainer(self, tmp_path) -> None:  # noqa: ANN001
        """A row another process already claimed is skipped, not re-sent."""
        from app.crud import claim_notification_intent

        db_path = tmp_path / "test.db"
        init_db(db_path)
        ids = _enqueue_notifications(db_path, 1)

        claimer = get_connection(db_path)
        try:
            assert claim_notification_intent(claimer, ids[0], "other-owner", "2999-01-01T00:00:00+00:00") is True
            claimer.commit()
        finally:
            claimer.close()

        send_calls: list[str] = []

        async def record_send(title: str, body: str, url: str, timeout_s: float) -> NotificationDelivery:
            send_calls.append(title)
            return NotificationDelivery(url=url, ok=True)

        with patch("app.checker.send_single_notification", side_effect=record_send):
            await retry_pending_notifications(settings=_make_settings(), db_path=db_path)

        assert send_calls == []
        verify = get_connection(db_path)
        try:
            row = verify.execute("SELECT claimed_at FROM pending_notifications").fetchone()
            assert row is not None
            assert row["claimed_at"] == "2999-01-01T00:00:00+00:00"
        finally:
            verify.close()


# --- URL redaction (OVH-027) ---


class TestRedactUrl:
    """redact_url never leaks userinfo/token/query, keeps scheme+host.

    Fold-in: app.notifications.redact_url is now the canonical
    app.log_redaction.redact_url, which keeps a short non-secret leading path
    segment for context while still dropping userinfo/query/long secret segments.
    """

    def test_native_apprise_scheme_fingerprints_not_host(self) -> None:
        # slack:// is a native Apprise scheme whose authority commonly carries
        # a token (e.g. slack://TokenA/TokenB/TokenC/Channel); AUG-248 stopped
        # keeping any non-HTTP scheme's host verbatim.
        red = redact_url("slack://host.example.com/path")
        assert red.startswith("slack://")
        assert "host.example.com" not in red

    def test_generic_http_alias_still_keeps_host(self) -> None:
        # json/jsons/form/forms/xml/xmls resolve to a real, SSRF-gated http(s)
        # request (app.notifications._generic_http_target) — their host is a
        # genuine server address, not a token, so it stays visible.
        red = redact_url("json://host.example.com/path")
        assert red.startswith("json://host.example.com")

    def test_strips_userinfo_and_token(self) -> None:
        # tgram://<bot-token>@... — the token must not survive redaction.
        red = redact_url("tgram://123456:ABCDEF-secret-token@chat")
        assert "secret-token" not in red
        assert "ABCDEF" not in red

    def test_strips_query_string(self) -> None:
        red = redact_url("json://host/?password=hunter2")
        assert "hunter2" not in red
        assert red.startswith("json://host")

    def test_handles_garbage(self) -> None:
        # Never raises; returns a non-empty masked placeholder.
        assert redact_url("") != ""
        assert isinstance(redact_url("::not a url::"), str)


# --- per-URL delivery (OVH-027 / OVH-039) ---


class TestSendNotificationPerUrl:
    """Per-URL delivery so partial failures can be re-queued individually."""

    @patch("app.notifications.apprise.Apprise")
    async def test_returns_one_result_per_url(self, mock_apprise: MagicMock) -> None:
        # Targets are delivered concurrently, so the stub is keyed by URL rather
        # than by the order the instances happen to be constructed in.
        instances: dict[str, MagicMock] = {}

        def make_instance() -> MagicMock:
            inst = MagicMock()

            def _add(url: str) -> bool:
                instances[url] = inst
                inst.notify.return_value = url != "json://b"
                return True

            inst.add.side_effect = _add
            return inst

        mock_apprise.side_effect = make_instance
        settings = _make_settings(notifications=NotificationSettings(urls=["json://a", "json://b"]))

        results = await send_notification_per_url("T", "B", settings)

        assert [(r.url, r.ok) for r in results] == [("json://a", True), ("json://b", False)]

    @patch("app.notifications.apprise.Apprise")
    async def test_invalid_url_marked_failed_not_dropped(self, mock_apprise: MagicMock) -> None:
        """A URL apprise can't add() is reported as failed (OVH-027), not silently dropped."""
        instances: dict[str, MagicMock] = {}

        def make_instance() -> MagicMock:
            inst = MagicMock()

            def _add(url: str) -> bool:
                instances[url] = inst
                return url == "json://good"

            inst.add.side_effect = _add
            inst.notify.return_value = True
            return inst

        mock_apprise.side_effect = make_instance
        settings = _make_settings(notifications=NotificationSettings(urls=["json://good", "::invalid::"]))

        results = await send_notification_per_url("T", "B", settings)

        by_url = {r.url: r for r in results}
        assert by_url["json://good"].ok is True
        assert by_url["::invalid::"].ok is False
        # The valid URL still delivered.
        instances["json://good"].notify.assert_called_once()
        # The invalid URL was never notify()'d (add failed first).
        instances["::invalid::"].notify.assert_not_called()

    async def test_a_tagged_line_is_sent_to_its_bare_url(self) -> None:
        settings = _make_settings(notifications=NotificationSettings(urls=["phone=json://a", "json://b"]))
        with patch(
            "app.notifications._deliver_one", side_effect=lambda _t, _b, url: NotificationDelivery(url=url, ok=True)
        ):
            results = await send_notification_per_url("T", "B", settings)
        assert [r.url for r in results] == ["json://a", "json://b"]

    @patch("app.notifications.apprise.Apprise")
    async def test_only_named_url_sent_when_url_given(self, mock_apprise: MagicMock) -> None:
        """Passing url= sends to only that URL (the retry-drain per-row path)."""
        inst = MagicMock()
        inst.add.return_value = True
        inst.notify.return_value = True
        mock_apprise.return_value = inst
        settings = _make_settings(notifications=NotificationSettings(urls=["json://a", "json://b", "json://c"]))

        results = await send_notification_per_url("T", "B", settings, url="json://b")

        assert [r.url for r in results] == ["json://b"]
        inst.add.assert_called_once_with("json://b")

    @patch("app.notifications.apprise.Apprise")
    async def test_invalid_url_logged_redacted(self, mock_apprise: MagicMock, caplog) -> None:  # noqa: ANN001
        """The invalid URL warning is emitted with the token redacted."""
        import logging as _logging

        inst = MagicMock()
        inst.add.return_value = False
        mock_apprise.return_value = inst
        settings = _make_settings(notifications=NotificationSettings(urls=["tgram://123:SECRETTOKEN@chat"]))

        with caplog.at_level(_logging.WARNING, logger="app.notifications"):
            await send_notification_per_url("T", "B", settings, url="tgram://123:SECRETTOKEN@chat")

        joined = " ".join(r.getMessage() for r in caplog.records)
        assert "SECRETTOKEN" not in joined
        assert "invalid notification url" in joined.lower()


class TestSendNotificationStillNonRaising:
    """send_notification keeps its boolean contract and never raises (OVH-039)."""

    @patch("app.notifications.apprise.Apprise")
    async def test_returns_false_when_one_of_many_fails(self, mock_apprise: MagicMock) -> None:
        first, second = MagicMock(), MagicMock()
        first.add.return_value = True
        first.notify.return_value = True
        second.add.return_value = True
        second.notify.return_value = False
        mock_apprise.side_effect = [first, second]
        settings = _make_settings(notifications=NotificationSettings(urls=["json://a", "json://b"]))

        result = await send_notification("T", "B", settings)
        assert result is False

    @patch("app.notifications.apprise.Apprise")
    async def test_does_not_raise_on_per_url_exception(self, mock_apprise: MagicMock) -> None:
        inst = MagicMock()
        inst.add.return_value = True
        inst.notify.side_effect = Exception("boom")
        mock_apprise.return_value = inst
        settings = _make_settings()

        result = await send_notification("T", "B", settings)
        assert result is False

    @patch("app.notifications.apprise.Apprise")
    def test_an_add_that_raises_is_a_failed_delivery(self, mock_apprise: MagicMock) -> None:
        """add() parses the URL and can raise, so it belongs inside the guard.

        The delivery state machine leans on the "Never raises" contract: an
        escaping exception leaves the intent claimed with no outcome recorded.
        """
        inst = MagicMock()
        inst.add.side_effect = ValueError("Invalid IPv6 URL")
        mock_apprise.return_value = inst

        result = _deliver_one("T", "B", "ntfy://token@ntfy.example.com/alerts")

        assert result.ok is False
        assert result.error

    def test_a_bracket_in_a_password_is_a_failed_delivery(self) -> None:
        """The live trigger: apprise raises on ordinary credentials containing '['.

        No config validation stops such a URL, so one character in an SMTP
        password used to strand every notification intent it produced.
        """
        result = _deliver_one("T", "B", "mailtos://alice:secret[1]@smtp.example.com")

        assert result.ok is False
        assert result.error


# --- retry does not re-send already-succeeded URLs (OVH-039) ---


class TestRetryOnlyResendsFailedUrls:
    """A partial failure queues only the failed URL; retry never re-hits the rest."""

    async def test_partial_failure_leaves_only_the_failed_url_queued(self, tmp_path) -> None:  # noqa: ANN001
        """A 3-target send with one failure leaves exactly that target owing a delivery."""
        from app.checker import build_notification_intents, deliver_notification_intents
        from app.crud import create_notification_intents

        db_path = tmp_path / "test.db"
        init_db(db_path)
        settings = _make_settings(notifications=NotificationSettings(urls=["json://a", "json://b", "json://c"]))
        conn = get_connection(db_path)
        try:
            topic = create_topic(conn, Topic(name="Notif", description="d", status=TopicStatus.READY))
            conn.commit()
            intents = build_notification_intents("T", "B", settings, topic.id)
            create_notification_intents(conn, intents)
            conn.commit()
        finally:
            conn.close()

        async def one_fails(title: str, body: str, url: str, timeout_s: float) -> NotificationDelivery:
            ok = url != "json://b"
            return NotificationDelivery(url=url, ok=ok, error=None if ok else "HTTP 500")

        with patch("app.checker.send_single_notification", side_effect=one_fails):
            await deliver_notification_intents(intents, settings, db_path)

        conn = get_connection(db_path)
        try:
            pending = list_pending_notifications(conn)
        finally:
            conn.close()

        assert len(pending) == 1
        assert pending[0].url == "json://b"
        assert pending[0].last_error == "HTTP 500"

    async def test_retry_drain_sends_only_to_queued_url(self, tmp_path) -> None:  # noqa: ANN001
        """A pending row carrying url=json://b retries only json://b, not the whole batch."""
        db_path = tmp_path / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        try:
            topic = create_topic(conn, Topic(name="Notif", description="d", status=TopicStatus.READY))
            conn.commit()
            create_pending_notification(
                conn,
                PendingNotification(topic_id=topic.id, title="T", body="B", url="json://b"),
            )
            conn.commit()
        finally:
            conn.close()

        # The retry drain must send scoped to the queued URL only.
        sent_urls: list[str | None] = []

        async def record_send(title: str, body: str, url: str, timeout_s: float) -> NotificationDelivery:
            sent_urls.append(url)
            return NotificationDelivery(url=url, ok=True)

        with patch("app.checker.send_single_notification", side_effect=record_send):
            await retry_pending_notifications(settings=_make_settings(), db_path=db_path)

        assert sent_urls == ["json://b"]


class TestGenericHttpNotifierSsrfGate:
    """Generic HTTP Apprise notifiers go through the SSRF gate (AUG-004)."""

    @patch("app.notifications.apprise.Apprise")
    async def test_private_json_target_blocked_before_apprise(self, mock_apprise: MagicMock) -> None:
        from app.notifications import _deliver_one

        result = _deliver_one("t", "b", "json://127.0.0.1:9000/internal")

        assert result.ok is False
        assert "blocked" in (result.error or "")
        mock_apprise.assert_not_called()

    @patch("app.notifications.apprise.Apprise")
    async def test_private_form_target_blocked(self, mock_apprise: MagicMock) -> None:
        from app.notifications import _deliver_one

        assert _deliver_one("t", "b", "forms://192.168.1.5/hook").ok is False
        mock_apprise.assert_not_called()

    @patch("app.notifications.apprise.Apprise")
    async def test_public_json_target_still_delivers(self, mock_apprise: MagicMock) -> None:
        from app.notifications import _deliver_one

        instance = MagicMock()
        instance.add.return_value = True
        instance.notify.return_value = True
        mock_apprise.return_value = instance

        assert _deliver_one("t", "b", "json://hooks.example.com/x").ok is True

    @patch("app.notifications.apprise.Apprise")
    async def test_named_service_on_a_private_host_is_untouched(self, mock_apprise: MagicMock) -> None:
        """ntfy/gotify/discord keep working: only generic HTTP notifiers are gated."""
        from app.notifications import _deliver_one

        instance = MagicMock()
        instance.add.return_value = True
        instance.notify.return_value = True
        mock_apprise.return_value = instance

        assert _deliver_one("t", "b", "ntfy://192.168.1.5/alerts").ok is True


class TestGenericSchemesNeverFollowRedirects:
    """The SSRF gate sees only the first hop, so there must not be a second one."""

    @pytest.mark.parametrize("scheme", ["json", "jsons", "form", "forms", "xml", "xmls"])
    @pytest.mark.parametrize("query", ["", "?redirect=yes"])
    def test_generic_post_disables_redirects(self, scheme: str, query: str) -> None:
        with (
            patch("app.notifications.validate_outbound_url"),
            patch("requests.request") as request,
            patch("requests.post") as post,
        ):
            for stub in (request, post):
                stub.return_value = MagicMock(status_code=200, content=b"")
            assert _deliver_one("t", "b", f"{scheme}://hooks.example.com/x{query}").ok is True

        calls = request.call_args_list + post.call_args_list
        assert calls
        assert all(call.kwargs["allow_redirects"] is False for call in calls)


class TestBodyIsSentAsPlainText:
    """Feed- and LLM-derived text must not reach a channel as live markup."""

    BODY = 'A <a href="https://evil.example">click here</a> & more\n\nKey facts:\n  - one'

    def test_mail_is_plain_text_and_keeps_ordinary_spaces(self) -> None:
        with patch("smtplib.SMTP") as smtp:
            assert _deliver_one("T", self.BODY, "mailto://u:p@example.com/to@example.com").ok is True

        message = email.message_from_string(smtp.return_value.sendmail.call_args[0][2])
        parts = [part for part in message.walk() if not part.is_multipart()]
        assert [part.get_content_type() for part in parts] == ["text/plain"]
        payload = parts[0].get_payload(decode=True)
        assert isinstance(payload, bytes)
        assert payload.decode().strip() == self.BODY

    def test_telegram_escapes_markup(self) -> None:
        with patch("requests.post") as post:
            post.return_value = MagicMock(status_code=200, content=b'{"ok": true, "result": []}')
            assert _deliver_one("T <b>", self.BODY, "tgram://123456789:abcdefg_hijklmnop/12315544/").ok is True

        text = json.loads(post.call_args.kwargs["data"])["text"]
        assert "<a " not in text
        assert "&lt;a href=" in text
        assert "T &lt;b&gt;" in text
        assert "&nbsp;" not in text

    def test_slack_body_is_unchanged(self) -> None:
        with patch("requests.request") as request:
            request.return_value = MagicMock(status_code=200, content=b"ok", text="ok")
            url = "slack://T1JJ3T3L2/A1BRTD4JD/TIiajkdnlazkcOXrIdevi7FQ/#channel"
            assert _deliver_one("T", "Rates rise\n  - one fact", url).ok is True

        assert "Rates rise\\n  - one fact" in request.call_args.kwargs["data"]


class TestAppriseInternalLoggingSuppressed:
    """AUG-268: Apprise's own plugin constructors log rejected credentials at
    WARNING/ERROR through the "apprise" logger before app.notifications ever
    calls redact_url() — using the REAL Apprise library (no ap.add mock) so its
    own logging actually fires.
    """

    def test_malformed_target_secret_never_reaches_root_logger(self, caplog) -> None:  # noqa: ANN001
        import logging as _logging

        from app.notifications import _deliver_one

        sentinel = "SUPERSECRETBOTTOKENVALUE"
        # A syntactically-invalid Telegram bot token: Apprise's own plugin
        # factory rejects it and logs the raw URL (including the token) via
        # logging.getLogger("apprise") before returning failure to us.
        with caplog.at_level(_logging.DEBUG):
            result = _deliver_one("t", "b", f"tgram://{sentinel}/chat_id")

        assert result.ok is False
        joined = " ".join(r.getMessage() for r in caplog.records)
        assert sentinel not in joined

    def test_apprise_logger_has_no_propagating_handler(self) -> None:
        """Pin the mechanism directly: the "apprise" logger must never hand
        records to the root logger/handlers app.notifications does not control."""
        apprise_logger = logging.getLogger("apprise")
        assert apprise_logger.propagate is False
