"""Migration 033: when an alert about an article was first owed.

A finding whose knowledge merge fails still alerts, and its articles stay
unprocessed so the next check merges them (OVH-009). That retry finds the same
news and used to alert again, up to ``MAX_ANALYSIS_ATTEMPTS`` times and without
limit through a provider outage. ``articles.alerted_at`` is stamped in the same
transaction that creates the delivery intents, so the retry can merge in silence.

NULL on every existing row: at most one repeat for a merge that was being retried
during the upgrade. The ALTER is guarded so a re-run after a partial failure is a
no-op.
"""

import sqlite3


def up(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(articles)").fetchall()}
    if "alerted_at" not in columns:
        conn.execute("ALTER TABLE articles ADD COLUMN alerted_at TEXT")
