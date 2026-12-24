"""Stored UTC times are shown in the reader's time zone (W-I6)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from app.web.routers.templates import templates
from tests.helpers.run_js import node_available, run_scenario

_SCRIPT = Path(__file__).resolve().parent.parent / "app" / "static" / "localtime.js"


def _render(source: str, **context: object) -> str:
    return templates.env.from_string(source).render(**context)


class TestLocaltimeFilter:
    def test_exact_time_is_labelled_utc_until_the_script_runs(self) -> None:
        html = _render("{{ dt | localtime }}", dt=datetime(2026, 1, 15, 12, 30, tzinfo=UTC))
        assert html == '<time datetime="2026-01-15T12:30:00+00:00" data-localtime>2026-01-15 12:30 UTC</time>'

    def test_relative_time_keeps_the_exact_one_as_tooltip(self) -> None:
        html = _render("{{ dt | localtime(relative=true) }}", dt=datetime.now(UTC) - timedelta(hours=3))
        assert ">3h ago</time>" in html
        assert ' UTC" data-localtime="title"' in html

    def test_note_is_escaped(self) -> None:
        html = _render("{{ dt | localtime(relative=true, note=n) }}", dt=datetime.now(UTC), n='"><script>')
        assert "<script>" not in html


@pytest.mark.skipif(not node_available(), reason="node executable not found on PATH")
def test_script_localizes_text_and_tooltips_of_loaded_content() -> None:
    result = run_scenario(
        f"""
        process.env.TZ = "Asia/Tokyo";
        const make = (mode, note) => {{
            const el = harness.document.createElement("time");
            el.setAttribute("datetime", "2026-01-15T20:30:00+00:00");
            el.setAttribute("data-localtime", mode);
            if (note) el.setAttribute("data-note", note);
            el.textContent = "server text";
            return el;
        }};
        const exact = make("");
        const relative = make("title", "Next check in 3h");
        harness.loadScript({json.dumps(str(_SCRIPT))});
        harness.document.dispatchEvent({{
            type: "htmx:load",
            detail: {{ elt: {{ matches: () => false, querySelectorAll: () => [exact, relative] }} }},
        }});
        result = {{ exact: exact.textContent, text: relative.textContent, title: relative.title }};
        """
    )
    # 20:30 UTC is already the next morning in Tokyo.
    assert "16" in result["exact"] and "5:30" in result["exact"]
    assert result["text"] == "server text"
    assert result["title"] == f"{result['exact']} · Next check in 3h"
