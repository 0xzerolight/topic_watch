"""Migration 032: conditional-GET validators per topic, not per feed URL.

``feed_health.etag`` / ``last_modified`` (m019) are shared by every topic that
polls a feed, while articles belong to one topic. Whichever topic fetched a new
version of the feed first left validators that got every other topic a 304 for
articles it had never been given.

A row here says that this topic took in everything the feed served under these
validators. It is written with the articles themselves, so a check that dies or
hits its article cap leaves nothing that would hide the rest behind a 304.

No row is copied from ``feed_health``: those values do not say which topic
received the document they describe. Each topic fetches each of its feeds in full
once, and dedup absorbs it. The two old columns stay, unused.
"""

import sqlite3


def up(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS topic_feed_validators (
            topic_id INTEGER NOT NULL,
            feed_url TEXT NOT NULL,
            etag TEXT,
            last_modified TEXT,
            PRIMARY KEY (topic_id, feed_url),
            FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE
        )"""
    )
