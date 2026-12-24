"""Migration 031: index check_results by time.

The dashboard counts the checks and the new findings of the last 24 hours on every
load, and the daily cleanup looks for old quiet checks. The only existing index
leads with ``topic_id``, so each of those read the whole history table, which grows
by a row per check and is never pruned. ``has_new_info`` is included so the counts
are answered from the index alone.

Index only; ``IF NOT EXISTS`` makes a re-run after a partial failure a no-op.
"""

import sqlite3


def up(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE INDEX IF NOT EXISTS idx_check_results_checked_at ON check_results(checked_at, has_new_info)")
