"""The per-topic Atom feed and the topic-page card that turns it on.

``GET /atom/{token}.xml`` is a capability URL: knowing it is the whole
authorization, so it is off until the user enables it, only ever reads, and the
token stays out of logs (``app.log_redaction.redact_feed_path``), exports, the
JSON API and error responses. The host allowlist applies to it like to any other
path; the setup redirect does not (see ``app.web.setup_middleware``).
"""

import re
import secrets
import sqlite3
import uuid
import xml.etree.ElementTree as ET
from email.utils import format_datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse, RedirectResponse, Response

from app.analysis.llm import NoveltyResult
from app.crud import get_topic, get_topic_by_feed_token, list_findings, set_topic_feed_token
from app.models import CheckResult, Topic
from app.web.csrf import verify_csrf
from app.web.dependencies import get_db_conn
from app.web.findings import stored_findings
from app.web.routers.templates import _safe_href

router = APIRouter()

_MAX_ENTRIES = 50
_TITLE_MAX_CHARS = 200

# Private, so no shared proxy keeps a copy; no-cache, so a reader revalidates every
# time and a rotated or disabled link stops answering at once.
_HEADERS = {"Cache-Control": "private, no-cache"}

# Characters XML 1.0 cannot carry even escaped. ElementTree writes them as they are,
# and one of them in one finding makes readers reject the whole feed.
_XML_ILLEGAL_RE = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def _urn(*parts: object) -> str:
    """A permanent id. Built on the topic's generation, because row ids are reused."""
    return uuid.uuid5(uuid.NAMESPACE_OID, ":".join(["topic-watch", *map(str, parts)])).urn


def _text(parent: ET.Element, tag: str, text: str, **attrs: str) -> ET.Element:
    element = ET.SubElement(parent, tag, attrs)
    element.text = text
    return element


def _entry_title(novelty: NoveltyResult) -> str:
    title = " ".join((novelty.summary or "").split()) or "New information"
    return title if len(title) <= _TITLE_MAX_CHARS else title[: _TITLE_MAX_CHARS - 1] + "…"


def _entry_html(novelty: NoveltyResult, links: list[str]) -> str:
    """The finding as an HTML fragment: summary, key facts, sources. Never ``reasoning``."""
    root = ET.Element("div")
    if novelty.summary:
        _text(root, "p", novelty.summary)
    if novelty.key_facts:
        facts = ET.SubElement(root, "ul")
        for fact in novelty.key_facts:
            _text(facts, "li", fact)
    if links:
        _text(root, "p", "Sources:")
        sources = ET.SubElement(root, "ul")
        for url in links:
            _text(ET.SubElement(sources, "li"), "a", url, href=url)
    return ET.tostring(root, encoding="unicode", method="html")


def build_atom_feed(topic: Topic, checks: list[CheckResult]) -> bytes:
    """Render a topic's findings, given newest first, as an Atom document."""
    feed = ET.Element("feed", xmlns="http://www.w3.org/2005/Atom")
    _text(feed, "id", _urn(topic.generation))
    _text(feed, "title", f"Topic Watch: {topic.name}")
    _text(feed, "updated", (checks[0].checked_at if checks else topic.created_at).isoformat())
    _text(ET.SubElement(feed, "author"), "name", "Topic Watch")
    for check in checks:
        novelty = stored_findings(check)
        if novelty is None:
            # Nothing readable is stored. An empty entry would overwrite the good
            # copy a reader may already hold.
            continue
        links = [url for url in novelty.source_urls if _safe_href(url) == url]
        entry = ET.SubElement(feed, "entry")
        _text(entry, "id", _urn(topic.generation, check.id))
        _text(entry, "title", _entry_title(novelty))
        _text(entry, "updated", check.checked_at.isoformat())
        if links:
            ET.SubElement(entry, "link", rel="alternate", href=links[0])
        _text(entry, "content", _entry_html(novelty, links), type="html")
    xml = ET.tostring(feed, encoding="utf-8", xml_declaration=True).decode()
    return _XML_ILLEGAL_RE.sub("", xml).encode()


def _not_found() -> PlainTextResponse:
    """Plain text, not the HTML error page: that one carries a CSRF token and the app
    version, and this answer can go to anyone."""
    return PlainTextResponse("Not found\n", status_code=404, headers=_HEADERS)


@router.get("/atom/{token}.xml")
async def atom_feed(
    request: Request,
    token: str,
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
) -> Response:
    """The newest findings of the topic this token names, as an Atom feed."""
    topic = get_topic_by_feed_token(conn, token)
    if topic is None:
        return _not_found()

    checks = [check for check, _ in reversed(list_findings(conn, topic_id=topic.id, limit=_MAX_ENTRIES))]
    last_modified = format_datetime(checks[0].checked_at if checks else topic.created_at, usegmt=True)
    headers = {**_HEADERS, "Last-Modified": last_modified}
    # Only our own value echoed back counts as current. ``checked_at`` is set when a
    # check starts, so "nothing newer than this date" would hide a finding from a
    # reader that sends its own fetch time while that check is still running.
    if request.headers.get("if-modified-since") == last_modified:
        return Response(status_code=304, headers=headers)
    return Response(build_atom_feed(topic, checks), media_type="application/atom+xml", headers=headers)


@router.get("/atom/{rest:path}", include_in_schema=False)
async def atom_not_found(rest: str) -> PlainTextResponse:
    """Any other path under ``/atom/``. Must stay registered after ``atom_feed``."""
    return _not_found()


@router.post("/topics/{topic_id}/feed/{action}", dependencies=[Depends(verify_csrf)])
async def change_topic_feed(
    topic_id: int,
    action: Literal["enable", "rotate", "disable"],
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
) -> RedirectResponse:
    """Turn a topic's feed on, give it a new link, or turn it off.

    Enable on a feed that is on, and Rotate on one that is off, change nothing: a
    replayed form or a stale tab must neither break a link nor revive a revoked one.
    """
    topic = get_topic(conn, topic_id)
    if topic is None:
        raise HTTPException(status_code=404, detail="Topic not found")
    if action == "disable":
        set_topic_feed_token(conn, topic_id, None)
    elif (topic.feed_token is None) == (action == "enable"):
        set_topic_feed_token(conn, topic_id, secrets.token_urlsafe(32))
    conn.commit()
    return RedirectResponse(url=f"/topics/{topic_id}#atom-feed", status_code=303)
