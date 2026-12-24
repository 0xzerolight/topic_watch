"""OPML import/export routes.

Per-topic JSON/CSV and the bulk topics-JSON export live in ``exports.py``
(OVH-155); this module keeps the OPML-specific import/export.
"""

import sqlite3
from typing import TYPE_CHECKING
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse, StreamingResponse

from app.config import Settings
from app.crud import list_topics
from app.models import FeedMode, Topic, TopicStatus
from app.web.csrf import verify_csrf
from app.web.dependencies import get_db_conn, get_settings

if TYPE_CHECKING:
    from app.opml import OPMLResult

router = APIRouter()

# The advertised OPML limit, plus room for multipart framing and the CSRF field
# around it. The route still applies the exact 1 MiB limit to the file itself.
MAX_OPML_FILE_BYTES = 1024 * 1024
_MAX_UPLOAD_BODY_BYTES = MAX_OPML_FILE_BYTES + 64 * 1024


async def _limit_upload_body(request: Request) -> None:
    """Bound the request body before anything parses it (AUG-014).

    ``request.form()`` consumes and spools the whole multipart body — file parts
    roll to temporary storage regardless of Starlette's ``max_part_size`` — and
    ``verify_csrf`` triggers that parse before the route's own size check ever
    ran. So the limit has to be enforced on the raw stream, and this dependency
    is declared BEFORE ``verify_csrf`` so it runs first.

    A declared over-limit ``Content-Length`` is refused without reading a byte;
    a chunked body is counted as it arrives and refused the moment it crosses.
    The bytes we did accept are stored in Starlette's own body cache, so the
    later ``form()`` parses from memory we have already bounded rather than
    re-reading the stream.
    """
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > _MAX_UPLOAD_BODY_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 1MB)")

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > _MAX_UPLOAD_BODY_BYTES:
            raise HTTPException(status_code=413, detail="File too large (max 1MB)")
        chunks.append(chunk)
    request._body = b"".join(chunks)


def _import_failure_message(result: "OPMLResult") -> str:
    """Describe a failed import from its counts alone.

    Validation warnings quote the rejected feed URL verbatim, and that URL can
    carry userinfo or a signed query token. Copying one into the Location header
    put it in browser history, in synced history and in any access log along the
    way (AUG-206), so the message is rebuilt from the structured counts instead.
    """
    reasons = []
    if result.skipped_invalid:
        reasons.append(f"{result.skipped_invalid} feed URL(s) rejected")
    if result.skipped_dupes:
        reasons.append(f"{result.skipped_dupes} duplicate feed(s)")
    if result.skipped_name_dupes:
        reasons.append(f"{result.skipped_name_dupes} name collision(s)")
    if not reasons:
        return "No topics imported: the file contained no usable feeds."
    return "No topics imported: " + ", ".join(reasons) + "."


@router.get("/export/opml")
async def export_opml_handler(
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
):
    """Export all topics as OPML XML.

    OPML can only carry a stored feed URL, so AUTO and Exa topics have nothing to
    write. They used to vanish from the file with no trace; the count now travels
    with the export so a download is never mistaken for a full backup
    (TW-AUD-026).
    """
    from app.opml import export_opml

    topics = list_topics(conn)
    exportable = [t for t in topics if t.feed_urls]
    topic_dicts = [
        {"name": t.name, "feed_urls": t.feed_urls, "tags": t.tags, "feed_mode": t.feed_mode} for t in exportable
    ]
    xml_content = export_opml(topic_dicts, omitted_count=len(topics) - len(exportable))

    return StreamingResponse(
        iter([xml_content]),
        media_type="application/xml",
        headers={"Content-Disposition": 'attachment; filename="topic_watch_export.opml"'},
    )


@router.post("/import/opml", dependencies=[Depends(_limit_upload_body), Depends(verify_csrf)])
async def import_opml_handler(
    request: Request,
    conn: sqlite3.Connection = Depends(get_db_conn, scope="function"),
    settings: Settings = Depends(get_settings),
):
    """Import topics from an OPML file."""
    import asyncio

    # Starlette's class, not fastapi.UploadFile: request.form() always yields the
    # former, and fastapi.UploadFile is a subclass — so an isinstance check against
    # the FastAPI one rejects every real upload as "no file selected".
    from starlette.datastructures import UploadFile

    from app.crud import create_topic, get_all_feed_urls, get_all_topic_names
    from app.opml import parse_opml

    form = await request.form()
    opml_file = form.get("opml_file")
    if not isinstance(opml_file, UploadFile) or opml_file.filename == "":
        return RedirectResponse(url="/?error=No+file+selected", status_code=303)

    # Read file with 1MB size cap
    content_bytes = await opml_file.read(MAX_OPML_FILE_BYTES + 1)
    if len(content_bytes) > MAX_OPML_FILE_BYTES:
        return RedirectResponse(url="/?error=File+too+large+(max+1MB)", status_code=303)

    try:
        content = content_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return RedirectResponse(url="/?error=Invalid+file+encoding+(must+be+UTF-8)", status_code=303)

    existing_urls = get_all_feed_urls(conn)
    existing_names = get_all_topic_names(conn)

    # Run OPML parsing (includes SSRF validation with DNS lookups) in a thread.
    # All dedup (URL + name collision) is resolved inside parse_opml.
    result = await asyncio.to_thread(parse_opml, content, existing_urls, existing_names)

    if result.warnings and not result.topics:
        return RedirectResponse(url=f"/?error={quote(_import_failure_message(result))}", status_code=303)

    # The names and URLs above were read BEFORE the DNS work, so they are a
    # minutes-old view by now. Re-read them under one short write transaction and
    # reconcile against live state: two overlapping imports of the same file used
    # to both pass admission, after which the loser hit the UNIQUE name constraint
    # as an unhandled 500 and rolled its whole batch back, while topics whose feed
    # URL had since been taken imported twice (AUG-287). No DNS work happens inside
    # this transaction.
    conn.execute("BEGIN IMMEDIATE")
    live_names = get_all_topic_names(conn)
    live_urls = get_all_feed_urls(conn)

    created = 0
    stale_dupes = 0
    for topic_data in result.topics:
        name = topic_data["name"]
        urls = topic_data["feed_urls"]
        if not topic_data.get("restored"):
            urls = [url for url in urls if url not in live_urls]
        if name in live_names or not urls:
            stale_dupes += 1
            continue
        feed_mode = topic_data.get("feed_mode", FeedMode.MANUAL)
        topic = Topic(
            name=name,
            description=f"News monitoring for {name}",
            feed_urls=urls,
            feed_mode=feed_mode,
            # Without a query of its own a news search is built from the name and
            # the description, and the description above is only a placeholder.
            search_query=name if feed_mode == FeedMode.HYBRID else None,
            status=TopicStatus.NEW,
            # NULL, not the current global value. OPML carries no interval, and
            # writing today's global number froze every imported topic on it: a
            # later change to the global cadence left them behind, looking as
            # though the user had chosen a custom one (TW-AUD-025).
            check_interval_minutes=None,
            tags=topic_data.get("tags", []),
        )
        try:
            create_topic(conn, topic)
        except sqlite3.IntegrityError:
            # Another connection committed this name between the re-read and here.
            stale_dupes += 1
            continue
        live_names.add(name)
        live_urls.update(urls)
        created += 1

    conn.commit()

    # Build summary message
    parts = [f"Imported {created} topic(s)"]
    total_skipped = result.skipped_dupes + result.skipped_name_dupes + stale_dupes
    if total_skipped:
        parts.append(f"skipped {total_skipped} duplicate(s)")
    if result.skipped_invalid:
        parts.append(f"skipped {result.skipped_invalid} invalid URL(s)")
    if created > 0:
        parts.append("topics will initialize gradually (~1/min)")
    msg = ", ".join(parts) + "."

    return RedirectResponse(url=f"/?msg={msg}", status_code=303)
