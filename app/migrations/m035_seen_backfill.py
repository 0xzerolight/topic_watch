"""Migration 035: acknowledge history that predates the per-topic unseen count.

The dashboard "new info" badge used to read only the newest check, so a finding
vanished from it at the next quiet check, and the acknowledgement stamped only
that newest row. The badge now counts every unacknowledged finding, which would
light up months of old findings on the first page load after an upgrade.

Every unseen new-info row except each topic's newest check is therefore stamped
as seen. The newest check is left alone: its badge, if it had one, was genuinely
unacknowledged and still showing.

The partial index holds only unacknowledged findings, so the count costs a seek
per topic instead of a walk over its whole check history.
"""

import sqlite3
from datetime import UTC, datetime


def up(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        UPDATE check_results
           SET seen_at = ?
         WHERE has_new_info = 1
           AND seen_at IS NULL
           AND id != (SELECT latest.id FROM check_results latest
                       WHERE latest.topic_id = check_results.topic_id
                       ORDER BY latest.checked_at DESC, latest.id DESC LIMIT 1)
        """,
        (datetime.now(UTC).isoformat(),),
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_check_results_unseen
           ON check_results(topic_id, id) WHERE has_new_info = 1 AND seen_at IS NULL"""
    )
