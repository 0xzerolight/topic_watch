"""Executable tests for the topic page's inline announcement script (W-B8).

Research and checks end with ``HX-Refresh``, so the page reloads before any swap
and an announcement made at that moment never reached a screen reader. The real
inline script runs here in the ``dom_stub.js`` harness, across a simulated reload.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.helpers.run_js import node_available, run_scenario

pytestmark = pytest.mark.skipif(not node_available(), reason="node executable not found on PATH")

_TEMPLATE = Path(__file__).resolve().parent.parent / "app" / "templates" / "topic_detail.html"
_SCRIPT = re.search(r"<script>\n(.*?)</script>", _TEMPLATE.read_text(), re.DOTALL).group(1)

_PAGE = f"""
    const vm = require("vm");
    const region = harness.document.createElement("div");
    region.id = "status-announce";
    harness.document.body.appendChild(region);
    // Runs the page's script, as every (re)load of the page does.
    const loadPage = () => {{
        region.textContent = "";
        harness.window._listeners.clear();
        vm.runInContext({json.dumps(_SCRIPT)}, harness.context);
        harness.window.dispatchEvent({{ type: "load" }});
        harness.flushTimers();
    }};
    const respond = (refresh, body) => harness.document.body.dispatchEvent({{
        type: "htmx:beforeOnLoad",
        detail: {{ xhr: {{ responseText: body, getResponseHeader: () => refresh }} }},
    }});
"""


@pytest.mark.parametrize(
    ("outcome", "message"),
    [
        ("ready", "Research complete. Knowledge state updated."),
        ("error", "Research failed."),
        ("check-quiet", "Check finished. Nothing new."),
    ],
)
def test_outcome_is_announced_once_after_the_reload(outcome: str, message: str) -> None:
    result = run_scenario(
        _PAGE
        + f"""
    loadPage();
    respond("true", '<p data-status-terminal="{outcome}"></p>');
    loadPage();
    const afterReload = region.textContent;
    loadPage();
    result = {{ afterReload, afterNextVisit: region.textContent }};
    """
    )
    assert result == {"afterReload": message, "afterNextVisit": ""}


def test_a_poll_that_does_not_reload_stashes_nothing() -> None:
    result = run_scenario(
        _PAGE
        + """
    loadPage();
    respond(null, '<article data-status-terminal="ready"></article>');
    loadPage();
    result = { text: region.textContent };
    """
    )
    assert result == {"text": ""}


def test_a_resend_result_is_announced() -> None:
    result = run_scenario(
        _PAGE
        + """
    loadPage();
    const cell = harness.document.createElement("span");
    cell.id = "notify-result-3";
    cell.textContent = " No delivery target configured ";
    harness.document.body.dispatchEvent({ type: "htmx:afterSwap", detail: { target: cell } });
    result = { text: region.textContent };
    """
    )
    assert result == {"text": "No delivery target configured"}
