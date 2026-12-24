"""Migration 037: which findings a digest covers.

A digest is one message per target about several checks, so it cannot carry a
single ``check_result_id``. ``digest_findings`` links each digest intent to every
check it reports, which is how the outcome of the send reaches their history rows.
Both keys cascade: a link means nothing without its message or its finding, and
pruning the delivery ledger takes the links along.

The partial index is the digest queue itself. It is read on every minute tick, and
without it each read would scan the whole check history.
"""

import sqlite3


def up(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS digest_findings (
               notification_id INTEGER NOT NULL REFERENCES pending_notifications(id) ON DELETE CASCADE,
               check_result_id INTEGER NOT NULL REFERENCES check_results(id) ON DELETE CASCADE,
               PRIMARY KEY (notification_id, check_result_id)
           ) WITHOUT ROWID"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_digest_findings_check ON digest_findings(check_result_id)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_check_results_digest_queue ON check_results(topic_id, checked_at) "
        "WHERE notify_disposition = 'digest_queued'"
    )
