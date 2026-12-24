"""Migration 039: what the LLM calls of each month cost, in tokens.

``llm_usage`` holds one row per UTC month (``YYYY-MM``). The monthly token limit
reads it instead of summing ``check_results``, because initializations and calls
whose check was never recorded cost tokens too, and leave no check row.
``cap_alerted_at`` is the latch behind "one alert per month".

Backfilled from the check history, so a limit set right after the upgrade already
counts this month's checks. ``strftime`` converts a stored offset to UTC, and
yields NULL for a timestamp it cannot read, which is left out. ``OR IGNORE`` makes
a re-run after a partial failure a no-op.
"""

import sqlite3


def up(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS llm_usage (
               month TEXT PRIMARY KEY,
               prompt_tokens INTEGER NOT NULL DEFAULT 0,
               completion_tokens INTEGER NOT NULL DEFAULT 0,
               cap_alerted_at TEXT
           )"""
    )
    conn.execute(
        """INSERT OR IGNORE INTO llm_usage (month, prompt_tokens, completion_tokens)
           SELECT strftime('%Y-%m', checked_at) AS month, SUM(prompt_tokens), SUM(completion_tokens)
           FROM check_results
           WHERE strftime('%Y-%m', checked_at) IS NOT NULL
             AND prompt_tokens + completion_tokens > 0
           GROUP BY month"""
    )
