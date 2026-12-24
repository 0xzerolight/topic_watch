"""Database migration registry.

Migrations are applied in version order. Each migration is a
(version, description, up_function) tuple.

Append-only: a schema change is a new ``mNNN_description.py`` exposing
``up(conn)``, registered at the end of ``MIGRATIONS``. Never edit, renumber or
remove a shipped migration. A database that already ran it never runs it again,
and ``run_migrations`` refuses a ledger that is not a prefix of this list.
"""

import sqlite3
from collections.abc import Callable

from app.migrations.m001_baseline import up as m001_up
from app.migrations.m002_pending_notifications import up as m002_up
from app.migrations.m003_feed_mode import up as m003_up
from app.migrations.m004_check_interval import up as m004_up
from app.migrations.m005_status_changed_at import up as m005_up
from app.migrations.m006_topic_tags import up as m006_up
from app.migrations.m007_feed_health import up as m007_up
from app.migrations.m008_interval_minutes import up as m008_up
from app.migrations.m009_article_provider import up as m009_up
from app.migrations.m010_pending_webhooks import up as m010_up
from app.migrations.m011_topic_thresholds import up as m011_up
from app.migrations.m012_check_result_tokens import up as m012_up
from app.migrations.m013_topic_init_attempts import up as m013_up
from app.migrations.m014_perf_indexes import up as m014_up
from app.migrations.m015_check_result_stage_error import up as m015_up
from app.migrations.m016_pending_claimed_at import up as m016_up
from app.migrations.m017_pending_last_error import up as m017_up
from app.migrations.m018_article_published_at import up as m018_up
from app.migrations.m019_feed_validators import up as m019_up
from app.migrations.m020_check_result_seen_at import up as m020_up
from app.migrations.m021_scrub_stub_notes import up as m021_up
from app.migrations.m022_topic_novelty_instruction import up as m022_up
from app.migrations.m023_topic_importance_threshold import up as m023_up
from app.migrations.m024_topic_heartbeat_alerted_at import up as m024_up
from app.migrations.m025_knowledge_revisions import up as m025_up
from app.migrations.m026_wave_a_durability import up as m026_up
from app.migrations.m027_normalize_topic_tags import up as m027_up
from app.migrations.m028_repair_knowledge_token_counts import up as m028_up
from app.migrations.m029_revision_provenance import up as m029_up
from app.migrations.m030_check_intents import up as m030_up
from app.migrations.m031_check_results_index import up as m031_up
from app.migrations.m032_topic_feed_validators import up as m032_up
from app.migrations.m033_article_alerted_at import up as m033_up
from app.migrations.m034_revision_thin_baseline import up as m034_up
from app.migrations.m035_seen_backfill import up as m035_up
from app.migrations.m036_topic_feature_columns import up as m036_up
from app.migrations.m037_digest_findings import up as m037_up
from app.migrations.m038_webhook_heartbeats import up as m038_up
from app.migrations.m039_llm_usage import up as m039_up
from app.migrations.m040_unconfirmed_sends import up as m040_up

MIGRATIONS: list[tuple[int, str, Callable[[sqlite3.Connection], None]]] = [
    (1, "baseline schema version", m001_up),
    (2, "add pending_notifications table", m002_up),
    (3, "add feed_mode column to topics", m003_up),
    (4, "add check_interval_hours column to topics", m004_up),
    (5, "add status_changed_at column to topics", m005_up),
    (6, "add tags column to topics", m006_up),
    (7, "add feed_health table", m007_up),
    (8, "add check_interval_minutes column to topics", m008_up),
    (9, "add source_provider column to articles", m009_up),
    (10, "add pending_webhooks table", m010_up),
    (11, "add confidence/relevance threshold columns to topics", m011_up),
    (12, "add prompt/completion token columns to check_results", m012_up),
    (13, "add init_attempts column to topics", m013_up),
    (14, "add performance indexes to articles", m014_up),
    (15, "add stage_error column to check_results", m015_up),
    (16, "add claimed_at column to retry queues", m016_up),
    (17, "add url/last_error columns to pending_notifications", m017_up),
    (18, "add published_at column to articles", m018_up),
    (19, "add etag/last_modified validators to feed_health", m019_up),
    (20, "add seen_at column to check_results", m020_up),
    (21, "scrub leaked [STUB] reliability notes from knowledge summaries", m021_up),
    (22, "add novelty_instruction column to topics", m022_up),
    (23, "add importance_threshold column to topics", m023_up),
    (24, "add heartbeat_alerted_at column to topics", m024_up),
    (25, "add knowledge_revisions table", m025_up),
    (26, "wave-A durability columns (CAS version, generation, delivery intents)", m026_up),
    (27, "canonicalize stored topic tags", m027_up),
    (28, "repair impossible knowledge_states token counts", m028_up),
    (29, "add model/basis_hash provenance to knowledge_revisions", m029_up),
    (30, "add check_intents: durable admission for accepted background checks", m030_up),
    (31, "index check_results by checked_at", m031_up),
    (32, "add topic_feed_validators: conditional-GET validators per topic", m032_up),
    (33, "add alerted_at column to articles", m033_up),
    (34, "add thin_baseline to knowledge_revisions and heartbeat_kind to topics", m034_up),
    (35, "acknowledge findings that predate the unseen count", m035_up),
    (36, "add topics mute_terms, search_query, notify_frequency, notify_rules, feed_token", m036_up),
    (37, "add digest_findings and the digest queue index", m037_up),
    (38, "add kind and latch_value columns to pending_webhooks", m038_up),
    (39, "add llm_usage: monthly LLM token totals", m039_up),
    (40, "add unconfirmed_sends to the delivery queues", m040_up),
]
