"""Executable behavior tests for app/static/notifications.js (TW-AUD-035).

``tests/test_web.py::TestHtmxErrorSurfacing`` and ``::TestBrowserNotificationRobustness``
grep the shipped script's source for event names, try/catch blocks, and
string literals — a cheap syntax check that never actually runs the code. A
regression that keeps every one of those substrings in the file (e.g. an
inverted condition, or a retry that fires unconditionally) would stay green
there.

These tests run the real script for real against a hand-rolled DOM/window
stub (``tests/helpers/dom_stub.js``, Node's built-in ``vm`` module — no
jsdom, no browser, no npm install) and assert on the resulting behavior:
HTMX failure/retry dispatch and the notification permission/persistence
flow. This does not replace the lexical tests, which stay as a fast
sanity check independent of a Node toolchain being present.
"""

from __future__ import annotations

import pytest

from tests.helpers.run_js import node_available, run_scenario

pytestmark = pytest.mark.skipif(not node_available(), reason="node executable not found on PATH")


# --- HTMX failure/retry (OVH-011, AUG-218) ---


def test_safe_verb_error_retries_via_htmx_ajax_and_dismisses_the_toast() -> None:
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        const elt = harness.document.createElement("button");
        harness.document.dispatchEvent({
            type: "htmx:responseError",
            detail: {
                xhr: { status: 500 },
                requestConfig: { verb: "get" },
                elt: elt,
                pathInfo: { requestPath: "/topics/1/status" },
            },
        });

        const toastCountBeforeClick = harness.document.body.findByClass("tw-toast").length;
        const retryButtons = harness.document.body.findByClass("tw-toast-retry");
        retryButtons[0].dispatchEvent({ type: "click" });

        result = {
            toastCountBeforeClick: toastCountBeforeClick,
            ajaxCalls: harness.ajaxCalls.map((c) => ({ verb: c.verb, path: c.path })),
            reloadCalls: harness.reloadCalls,
            toastCountAfterClick: harness.document.body.findByClass("tw-toast").length,
        };
        """
    )

    assert result["toastCountBeforeClick"] == 1
    assert result["ajaxCalls"] == [{"verb": "get", "path": "/topics/1/status"}]
    assert result["reloadCalls"] == 0
    assert result["toastCountAfterClick"] == 0  # clicking Retry dismisses the toast


def test_unsafe_verb_error_never_replays_and_offers_reload_instead() -> None:
    """AUG-218: a failed POST must never be re-issued — its outcome is unknown."""
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        const elt = harness.document.createElement("button");
        harness.document.dispatchEvent({
            type: "htmx:responseError",
            detail: {
                xhr: { status: 500 },
                requestConfig: { verb: "post" },
                elt: elt,
                pathInfo: { requestPath: "/topics/1/toggle-active" },
            },
        });

        const toastMessage = harness.document.body.findByClass("tw-toast-message")[0].textContent;
        const retryButtons = harness.document.body.findByClass("tw-toast-retry");
        const buttonLabel = retryButtons[0].textContent;
        retryButtons[0].dispatchEvent({ type: "click" });

        result = {
            toastMessage: toastMessage,
            buttonLabel: buttonLabel,
            ajaxCalls: harness.ajaxCalls.length,
            reloadCalls: harness.reloadCalls,
        };
        """
    )

    assert "may or may not have been applied" in result["toastMessage"]
    assert result["buttonLabel"] == "Reload"
    assert result["ajaxCalls"] == 0  # the POST is never replayed
    assert result["reloadCalls"] == 1


def test_client_error_says_the_change_was_not_applied() -> None:
    """W-B5: a 4xx is a refusal, so its outcome is known."""
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        harness.document.dispatchEvent({
            type: "htmx:responseError",
            detail: { xhr: { status: 409 }, requestConfig: { verb: "post" } },
        });
        result = { message: harness.document.body.findByClass("tw-toast-message")[0].textContent };
        """
    )
    assert result["message"] == "Request failed (HTTP 409). The change was not applied."


def test_send_error_surfaces_a_network_message_and_retries_on_click() -> None:
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        const elt = harness.document.createElement("a");
        harness.document.dispatchEvent({
            type: "htmx:sendError",
            detail: {
                requestConfig: { verb: "get" },
                elt: elt,
                pathInfo: { requestPath: "/topics/1/check" },
            },
        });

        const toastMessage = harness.document.body.findByClass("tw-toast-message")[0].textContent;
        harness.document.body.findByClass("tw-toast-retry")[0].dispatchEvent({ type: "click" });

        result = {
            toastMessage: toastMessage,
            ajaxCalls: harness.ajaxCalls.map((c) => ({ verb: c.verb, path: c.path })),
        };
        """
    )

    assert "could not reach the server" in result["toastMessage"]
    assert result["ajaxCalls"] == [{"verb": "get", "path": "/topics/1/check"}]


def test_retry_that_throws_falls_back_to_reload() -> None:
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        const elt = harness.document.createElement("button");
        harness.document.dispatchEvent({
            type: "htmx:responseError",
            detail: {
                xhr: { status: 502 },
                requestConfig: { verb: "get" },
                elt: elt,
                pathInfo: { requestPath: "/topics/1/status" },
            },
        });
        harness.document.body.findByClass("tw-toast-retry")[0].dispatchEvent({ type: "click" });

        result = { ajaxAttempted: harness.ajaxCalls.length, reloadCalls: harness.reloadCalls };
        """,
        opts={"ajaxThrows": True},
    )

    assert result["ajaxAttempted"] == 1  # htmx.ajax was tried
    assert result["reloadCalls"] == 1  # ...and the throw fell through to reload


# --- Browser notification permission / persistence (OVH-117/118/119, AUG-128, AUG-219) ---


def test_show_constructs_and_auto_closes_when_granted_and_enabled() -> None:
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        const api = harness.window.TopicWatchNotifications;
        api.setEnabled(true);
        const ok = api.show("Title", "Body text", { url: "http://target", tag: "topic-1" });
        harness.flushTimers();
        const n = harness.constructedNotifications[0];

        result = {
            ok: ok,
            constructedCount: harness.constructedNotifications.length,
            tag: n.tag,
            body: n.body,
            closedAfterFlush: n.closed,
        };
        """,
        opts={"permission": "granted"},
    )

    assert result["ok"] is True
    assert result["constructedCount"] == 1
    assert result["tag"] == "topic-1"
    assert result["body"] == "Body text"
    assert result["closedAfterFlush"] is True  # the 10s auto-close timer fired


def test_show_onclick_navigates_and_closes() -> None:
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        const api = harness.window.TopicWatchNotifications;
        api.setEnabled(true);
        api.show("Title", "Body", { url: "http://target/topic/9" });
        const n = harness.constructedNotifications[0];
        n.onclick();

        result = { href: harness.locationHref, closed: n.closed };
        """,
        opts={"permission": "granted"},
    )

    assert result["href"] == "http://target/topic/9"
    assert result["closed"] is True


def test_show_returns_false_when_permission_denied() -> None:
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        const api = harness.window.TopicWatchNotifications;
        api.setEnabled(true);
        const ok = api.show("Title", "Body", {});
        result = { ok: ok, constructedCount: harness.constructedNotifications.length };
        """,
        opts={"permission": "denied"},
    )

    assert result["ok"] is False
    assert result["constructedCount"] == 0


def test_show_returns_false_when_disabled_even_if_permission_granted() -> None:
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        const api = harness.window.TopicWatchNotifications;
        // setEnabled(true) is deliberately never called.
        const ok = api.show("Title", "Body", {});
        result = { ok: ok, constructedCount: harness.constructedNotifications.length };
        """,
        opts={"permission": "granted"},
    )

    assert result["ok"] is False
    assert result["constructedCount"] == 0


def test_show_catches_illegal_constructor_and_returns_false() -> None:
    """AUG-128: some platforms (Android Chrome) report permission "granted" but
    ``new Notification()`` throws — the guard must swallow it, not propagate."""
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        const api = harness.window.TopicWatchNotifications;
        api.setEnabled(true);
        const ok = api.show("Title", "Body", {});
        result = { ok: ok, constructedCount: harness.constructedNotifications.length };
        """,
        opts={"permission": "granted", "constructorThrows": True},
    )

    assert result["ok"] is False
    assert result["constructedCount"] == 0


def test_notification_tags_are_distinct_not_a_shared_literal() -> None:
    """AUG-219: a fixed tag would collapse same-origin notifications from
    different topics into one visible alert."""
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        const api = harness.window.TopicWatchNotifications;
        api.setEnabled(true);
        api.show("T1", "B1", { tag: "topic-1" });
        api.show("T2", "B2", { tag: "topic-2" });
        api.show("T3", "B3", {});

        result = {
            tags: harness.constructedNotifications.map((n) => n.tag || null),
            count: harness.constructedNotifications.length,
        };
        """,
        opts={"permission": "granted"},
    )

    assert result["count"] == 3
    assert result["tags"] == ["topic-1", "topic-2", None]
    assert "topic-watch" not in result["tags"]


def test_enabled_state_round_trips_through_local_storage() -> None:
    result = run_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        const api = harness.window.TopicWatchNotifications;
        const before = api.isEnabled();
        api.setEnabled(true);
        const afterTrue = api.isEnabled();
        const stored = harness.localStorage.getItem("topic-watch-browser-notifications");
        api.setEnabled(false);
        const afterFalse = api.isEnabled();

        result = { before: before, afterTrue: afterTrue, stored: stored, afterFalse: afterFalse };
        """
    )

    assert result["before"] is False
    assert result["afterTrue"] is True
    assert result["stored"] == "true"
    assert result["afterFalse"] is False


# --- New findings poll (W-I1/W-B2) ---

_ENABLED = {"topic-watch-browser-notifications": "true"}

_FINDINGS = """
    const finding = (id, topicId) => ({ id, topic_id: topicId, topic_name: "Topic " + topicId, summary: "News " + id });
    const page = (last_id, ...findings) => ({ findings, last_id });
    const stored = () => harness.localStorage.getItem("topic-watch-last-finding-id");
    const shown = () => harness.constructedNotifications.map((n) => n.title + "|" + n.body + "|" + n.tag);
    const poll = () => harness.window.TopicWatchNotifications.pollFindings();
"""


def _poll_scenario(body: str, *, storage: dict | None = None, permission: str = "granted") -> dict:
    return run_scenario(
        _FINDINGS + body, opts={"permission": permission, "storage": _ENABLED if storage is None else storage}
    )


def test_every_page_polls_each_minute_once_enabled() -> None:
    result = _poll_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        result = { fetches: harness.fetchCalls, delays: harness.intervals.map((i) => i.delay) };
        """
    )
    assert result == {"fetches": ["/api/v1/findings?limit=1"], "delays": [60000]}


@pytest.mark.parametrize(("storage", "permission"), [({}, "granted"), (_ENABLED, "default"), (_ENABLED, "denied")])
def test_no_request_while_browser_notifications_are_off(storage: dict, permission: str) -> None:
    result = _poll_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        await harness.intervals[0].fn();
        result = { fetches: harness.fetchCalls };
        """,
        storage=storage,
        permission=permission,
    )
    assert result["fetches"] == []


def test_first_poll_sets_the_baseline_without_announcing_history() -> None:
    result = _poll_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        harness.respondWith(page(7, finding(7, 1)));
        await poll();
        const baseline = { stored: stored(), shown: shown() };
        harness.respondWith(page(8, finding(8, 2)));
        await poll();
        result = { baseline, lastFetch: harness.fetchCalls.at(-1), stored: stored(), shown: shown() };
        """
    )
    assert result["baseline"] == {"stored": "7", "shown": []}
    assert result["lastFetch"] == "/api/v1/findings?limit=100&after_id=7"
    assert result["stored"] == "8"
    assert result["shown"] == ["New Info: Topic 2|News 8|finding-8"]


def test_second_tab_refreshes_its_row_but_does_not_announce_again() -> None:
    """Both tabs asked after id 7; the other one already announced 8 and 9."""
    result = _poll_scenario(
        """
        const row = harness.document.createElement("tr");
        row.id = "topic-2";
        harness.document.body.appendChild(row);
        harness.loadScript(NOTIFICATIONS_JS);
        harness.localStorage.setItem("topic-watch-last-finding-id", "9");
        harness.respondWith(page(9, finding(8, 2), finding(9, 2)));
        await poll();
        result = {
            shown: shown(),
            stored: stored(),
            refreshed: harness.ajaxCalls.map((c) => c.path + " " + c.config.swap),
            // Without a source, htmx issues every refresh from <body>, where a third
            // one replaces the second while the first is in flight.
            fromRow: harness.ajaxCalls.every((c) => c.config.source === row && c.config.target === row),
        };
        """,
        storage={**_ENABLED, "topic-watch-last-finding-id": "7"},
    )
    assert result == {"shown": [], "stored": "9", "refreshed": ["/topics/2/row outerHTML"], "fromRow": True}


def test_a_digest_finding_refreshes_its_row_without_an_alert() -> None:
    """Digest findings asked not to interrupt; they do not count toward a burst either."""
    result = _poll_scenario(
        """
        const row = harness.document.createElement("tr");
        row.id = "topic-2";
        harness.document.body.appendChild(row);
        harness.loadScript(NOTIFICATIONS_JS);
        const digest = (id) => ({ ...finding(id, 2), digest: true });
        harness.respondWith(page(11, digest(8), digest(9), finding(10, 1), digest(11)));
        await poll();
        result = { shown: shown(), stored: stored(), refreshed: harness.ajaxCalls.map((c) => c.path) };
        """,
        storage={**_ENABLED, "topic-watch-last-finding-id": "7"},
    )
    assert result == {
        "shown": ["New Info: Topic 1|News 10|finding-10"],
        "stored": "11",
        "refreshed": ["/topics/2/row"],
    }


def test_a_backlog_becomes_one_notification() -> None:
    result = _poll_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        harness.respondWith(page(14, finding(11, 1), finding(12, 2), finding(13, 3), finding(14, 1)));
        await poll();
        result = { shown: shown() };
        """,
        storage={**_ENABLED, "topic-watch-last-finding-id": "10"},
    )
    assert result["shown"] == ["Topic Watch|4 new findings|findings-14"]


def test_a_cursor_from_a_deleted_topic_heals() -> None:
    result = _poll_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        harness.respondWith(page(5));
        await poll();
        const lowered = stored();
        harness.respondWith(page(6, finding(6, 1)));
        await poll();
        result = { lowered, shown: shown() };
        """,
        storage={**_ENABLED, "topic-watch-last-finding-id": "50"},
    )
    assert result == {"lowered": "5", "shown": ["New Info: Topic 1|News 6|finding-6"]}


def test_a_failed_poll_keeps_the_cursor_and_the_next_one_recovers() -> None:
    result = _poll_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        await poll();
        const kept = stored();
        harness.respondWith(page(8, finding(8, 1)));
        await poll();
        result = { kept, shown: shown().length };
        """,
        storage={**_ENABLED, "topic-watch-last-finding-id": "7"},
    )
    assert result == {"kept": "7", "shown": 1}


def test_switching_off_forgets_the_cursor() -> None:
    result = _poll_scenario(
        """
        harness.loadScript(NOTIFICATIONS_JS);
        harness.window.TopicWatchNotifications.setEnabled(false);
        const off = stored();
        harness.window.TopicWatchNotifications.setEnabled(true);
        result = { off, lastFetch: harness.fetchCalls.at(-1) };
        """,
        storage={**_ENABLED, "topic-watch-last-finding-id": "7"},
    )
    # Switching back on asks where "now" is instead of announcing the gap.
    assert result == {"off": None, "lastFetch": "/api/v1/findings?limit=1"}
