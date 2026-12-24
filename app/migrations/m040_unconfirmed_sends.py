"""Migration 040: count the sends whose outcome was never learned.

``unconfirmed_sends`` is how many times a claimed delivery came back with no answer:
the send timed out and may still have arrived, or the process died during it. Each
one risks a duplicate, so they have a low cap of their own (``MAX_UNCONFIRMED_SENDS``)
and leave ``retry_count`` / ``max_retries`` to the sends that are known to have failed.

Each ALTER is guarded so a re-run after a partial failure is a no-op.
"""

import sqlite3

_COLUMN = "unconfirmed_sends"
_STATEMENTS = {
    "pending_notifications": "ALTER TABLE pending_notifications ADD COLUMN unconfirmed_sends INTEGER NOT NULL DEFAULT 0",
    "pending_webhooks": "ALTER TABLE pending_webhooks ADD COLUMN unconfirmed_sends INTEGER NOT NULL DEFAULT 0",
}


def up(conn: sqlite3.Connection) -> None:
    for table, statement in _STATEMENTS.items():
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if _COLUMN not in existing:
            conn.execute(statement)
