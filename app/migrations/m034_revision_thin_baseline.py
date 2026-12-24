"""Migration 034: remember a thin baseline, and which outage a heartbeat announced.

* ``knowledge_revisions.thin_baseline``: 1 on the init revision of a topic whose
  first articles did not hold enough to describe it (``sufficient_data=false``). The
  topic still goes READY on that baseline, and only a log line said so. NULL on every
  other row, including the ones written before this column.
* ``topics.heartbeat_kind``: what the outstanding Silence Heartbeat alert is about,
  'sources' or 'analysis', so that the recovery notice names the same thing. Set and
  cleared together with ``heartbeat_alerted_at``. NULL beside a set latch means
  'sources', the only kind there was before this migration.

Each ALTER is guarded so a re-run after a partial failure is a no-op.
"""

import sqlite3

_COLUMNS = (
    ("knowledge_revisions", "thin_baseline", "ALTER TABLE knowledge_revisions ADD COLUMN thin_baseline INTEGER"),
    ("topics", "heartbeat_kind", "ALTER TABLE topics ADD COLUMN heartbeat_kind TEXT"),
)


def up(conn: sqlite3.Connection) -> None:
    for table, column, statement in _COLUMNS:
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in existing:
            conn.execute(statement)
