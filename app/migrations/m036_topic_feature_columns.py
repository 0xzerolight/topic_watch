"""Migration 036: per-topic columns for the sourcing, delivery and feed features.

One migration for every column the features add to ``topics``, so they land in
one place and in one order:

* ``mute_terms`` — JSON list of title keywords; a matching entry is dropped
  before analysis.
* ``search_query`` — replaces the query the news-search providers build from the
  topic name. NULL keeps the built query.
* ``notify_frequency`` — 'instant' | 'daily' | 'weekly'. Anything but 'instant'
  queues findings for a digest.
* ``notify_rules`` — JSON object, notification tag -> minimum importance.
* ``feed_token`` — secret path segment of the topic's Atom feed. NULL means the
  feed is off. The partial unique index makes a token name one topic while
  leaving every NULL row alone.

The defaults reproduce today's behaviour for every existing row.

Each ALTER is guarded by a PRAGMA table_info check so a re-run after a partial
failure is a no-op: SQLite has no ``ADD COLUMN IF NOT EXISTS``.
"""

import sqlite3

_COLUMNS = (
    ("mute_terms", "ALTER TABLE topics ADD COLUMN mute_terms TEXT NOT NULL DEFAULT '[]'"),
    ("search_query", "ALTER TABLE topics ADD COLUMN search_query TEXT"),
    ("notify_frequency", "ALTER TABLE topics ADD COLUMN notify_frequency TEXT NOT NULL DEFAULT 'instant'"),
    ("notify_rules", "ALTER TABLE topics ADD COLUMN notify_rules TEXT NOT NULL DEFAULT '{}'"),
    ("feed_token", "ALTER TABLE topics ADD COLUMN feed_token TEXT"),
)


def up(conn: sqlite3.Connection) -> None:
    existing = {row[1] for row in conn.execute("PRAGMA table_info(topics)").fetchall()}
    for name, statement in _COLUMNS:
        if name not in existing:
            conn.execute(statement)
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_topics_feed_token ON topics(feed_token) WHERE feed_token IS NOT NULL"
    )
