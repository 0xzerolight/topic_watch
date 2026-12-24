"""Migration 038: let the webhook queue carry Silence Heartbeat messages.

``pending_webhooks`` gains the two columns ``pending_notifications`` has had since
m026: ``kind`` tells a finding from an outage message, so a superseded outage alert
can be revoked, and ``latch_value`` names the outage, so the recovery reaches the
endpoints that got its alert. Every existing row is a finding, which is the default.

Each ALTER is guarded so a re-run after a partial failure is a no-op.
"""

import sqlite3

_COLUMNS = (
    ("kind", "ALTER TABLE pending_webhooks ADD COLUMN kind TEXT NOT NULL DEFAULT 'novelty'"),
    ("latch_value", "ALTER TABLE pending_webhooks ADD COLUMN latch_value TEXT"),
)


def up(conn: sqlite3.Connection) -> None:
    existing = {row[1] for row in conn.execute("PRAGMA table_info(pending_webhooks)").fetchall()}
    for name, statement in _COLUMNS:
        if name not in existing:
            conn.execute(statement)
