# Architecture

## System Overview

Topic Watch monitors user-defined topics by fetching articles — from RSS feeds (an auto-generated news search, manually configured URLs, or both) or, per-topic, the optional Exa AI search API — then uses an LLM to determine whether the articles contain genuinely new information compared to what is already known. Notifications are sent only when something novel clears the topic's confidence, relevance and importance gates. Silence is the default.

```
                    ┌──────────────────────────┐
                    │  RSS Feeds / Exa Search   │
                    └────────────┬─────────────┘
                                 │
                                 v
                    ┌─────────────────────────┐
                    │   Scraping Pipeline      │
                    │  (fetch, dedup, extract)  │
                    └────────────┬─────────────┘
                                 │
                                 v
              ┌──────────────────────────────────┐
              │  Knowledge State + New Articles   │
              └───────────────┬──────────────────┘
                              │
                              v
                ┌──────────────────────────┐
                │  LLM Novelty Detection    │
                │  (has_new_info? yes/no)   │
                └─────────┬─────────────────┘
                          │
                ┌─────────┴──────────────────────┐
                │                                │
              yes                               no
                │                                │
                v                                v
   ┌───────────────────────────────┐       ┌───────────┐
   │ Clears confidence/relevance?   │       │  Record   │
   └──────────┬───────────────┬────┘       │  (done)   │
            no│               │yes         └───────────┘
              v               v
       ┌───────────┐   ┌────────────────────────────┐
       │  Record   │   │  Update Knowledge State     │
       │  (done)   │   │  Clears importance?         │
       └───────────┘   │  no  -> record only         │
                        │  yes -> record, THEN notify │
                        └─────────────────────────────┘
```

Record always lands before any notification is attempted — the durable transaction (see Request Lifecycle below) commits knowledge, article state and the `CheckResult` first, and only then are notification/webhook deliveries attempted.

**Four entry points trigger checks, all funneling through `check_topic()` / `check_all_topics()`:**
1. **APScheduler** - a background job ticks every 1 minute, queries which topics are due based on their individual `check_interval_minutes`, and runs the pipeline for each.
2. **Web UI** - users can trigger manual checks via the dashboard/topic detail page, which runs the same pipeline as a FastAPI background task.
3. **JSON API** - `POST /api/v1/topics/{id}/check` runs a check synchronously and returns its outcome.
4. **CLI** - `python -m app.cli check` / `check-all` run the same pipeline from a separate process, and refuse to start while a server holds `scheduler.lock` for the same database unless given `--force` (POSIX only).

The scheduler, web UI and API share one process, so their in-flight guards (`app.web.state._checking_state`) coordinate with each other. The CLI is a separate process with its own empty guard state at every invocation — it does not coordinate with a running server, and running it against the same database as a live server can double-check a topic and double-notify (see the CLI module's own docstring).

## Module Map

All application code lives under `app/`.

### Core Pipeline

| Module | Responsibility |
|--------|---------------|
| `checker.py` | Orchestrates the full check pipeline in phases that never hold a database connection across a network or LLM call: snapshot (P0) → fetch (P1) → analyze (P2) → generate the knowledge update (P3) → one durable transaction committing knowledge + article state + `CheckResult` + delivery intents (C3) → notification/webhook sends (P4) → record the delivery outcome (C4) → Silence Heartbeat (P5). `check_topic()` is the primary entry point; callers go through `run_bounded_check()`, which applies the time limit and records a check that timed out or raised. `admit_checks()` durably accepts a check for each topic of a batch. `check_all_topics()` iterates due topics. `retry_pending_notifications()` drains queued delivery intents; `retry_pending_check_intents()` resumes accepted manual checks a dead process left behind. `initialize_new_topic()` builds initial knowledge for NEW topics through the same snapshot/offline-work/durable-commit shape. |
| `scheduler.py` | APScheduler 3.x `AsyncIOScheduler`, four jobs: every-minute tick (`_scheduled_check` — runs the check cycle, then initializes one NEW topic), stuck-topic recovery (every 5 min, 15-min timeout), weekly verified backup then VACUUM (Sun 3 AM; a failed backup skips the VACUUM), daily cleanup (4 AM: articles, delivery/check-intent ledgers, model answers of old quiet checks, health rows of feeds no topic uses). Only the minute tick has jitter; all jobs coalesce and are single-instance. One process at a time runs a scheduler: `start_scheduler()` takes an advisory lock on `scheduler.lock` beside the database and returns `None` without one, so extra web workers serve requests only. Per-job outcomes (last success/error, consecutive failures, missed runs) are recorded and reported by `/health`. The check cycle (`_run_check_cycle`) snapshots due topics, then queues due digests, drains pending notification/webhook retries and resumes accepted check intents *alongside* the per-topic checks in one `asyncio.gather()` rather than ahead of them, so a retry backlog cannot delay a tick's due-topic work. Over the monthly token limit a scheduled cycle runs only the drains, and no NEW topic from the queue (OPML imports) is initialized; a topic added by hand still is. The lease is `fcntl.flock`, so it is enforced on POSIX only; on a platform without `fcntl` the acquire is a no-op and the documented one-worker rule is all there is. Each due topic runs under `CHECK_TIMEOUT_SECONDS` (540 s, under the 600 s guard-eviction threshold); there is no whole-cycle deadline — the scheduler tick relies on that bound plus APScheduler `max_instances=1` / `coalesce=True`, the web UI and the CLI on the per-topic bound alone. |

### LLM Analysis

| Module | Responsibility |
|--------|---------------|
| `analysis/llm.py` | LiteLLM + Instructor wrappers. `NoveltyResponse` is the strict live provider contract (`relevance`/`importance` required, no defaults); `analyze_articles` decodes into it and converts to `NoveltyResult`, the permissive internal/stored shape every scoring field defaults on (so pre-existing `llm_response` blobs still re-parse). Also defines `KnowledgeStateUpdate` and `TokenUsage`. Token counting, rate limit backoff with exponential delay. Returns safe default (`has_new_info=False`, `confidence=0.0`) on analysis failure. `is_provider_failure()` tells a provider outage from a batch that cannot be analyzed. |
| `analysis/prompts.py` | System and user prompt builders for novelty detection and knowledge init/update/compress. Articles truncated to 1500 chars in prompts. |
| `analysis/knowledge.py` | Knowledge state initialization and updates with DB persistence. Token budget enforcement via summary compression. |
| `analysis/restatement.py` | Pure phrase-matching filter (`filter_restated_key_facts`, re-exported by `llm.py`). Drops a key fact only when the whole fact appears in the existing knowledge summary as one contiguous run (after normalization), so already-known facts aren't re-flagged as new while a fact that differs in a single value is kept. Conservative by design. |
| `analysis/citations.py` | `strip_index_citations()` removes ephemeral `(Article [N])`-style citations from LLM output before it's persisted — they reference one run's article list and cause coherence drift if stored. |
| `analysis/knowledge_diff.py` | Pure `difflib` diffing for the revision timeline. `split_segments()` breaks a knowledge summary into sentence/bullet segments; `diff_segments()` returns `DiffSegment` records (added / removed / unchanged). No DB access, no LLM call — diffs are computed on read and never stored. |

### Scraping

| Module | Responsibility |
|--------|---------------|
| `scraping/__init__.py` | `fetch_new_articles_for_topic()` - orchestrates feed fetch, mute terms, publication cutoff (`published_cutoff()`), dedup against DB, cross-topic content reuse, concurrent content extraction (semaphore-limited), and article storage. |
| `scraping/source.py` | Neutral source layer shared by every fetcher (RSS/Exa alike): `FeedEntry`/`FeedResponse` DTOs, `FetchStatus`, article/story identity and dedup helpers, a monotonic per-attempt `Deadline`, and the `register_source`/`fetch_feeds_for_topic` mode-to-fetcher registry. Sources register themselves at import; this module imports no source. |
| `scraping/rss.py` | RSS/Atom feed fetching via httpx + feedparser, and the auto, manual and hybrid fetchers. Hybrid runs the other two at once and keeps a story both carry from the topic's own feeds. Converts entries to `FeedEntry` models. Retry on timeouts and 5xx. Feed health callbacks. |
| `scraping/content.py` | Article HTML fetch + trafilatura content extraction. The feed's own text is used when extraction fails or when it is the longer of the two. Content truncated to 5000 chars at word boundary. |
| `scraping/providers.py` | News search provider definitions. `NewsProvider` Protocol plus `GoogleNewsProvider` / `BingNewsProvider` concrete classes that build keyword-search feed URLs from the topic's `search_query`, or its name + description when unset (auto and hybrid feed modes). |
| `scraping/routing.py` | Health-based provider cascade. Tracks per-provider health in-memory and selects the first healthy provider per cycle (Bing first, Google second). Separate from the per-URL `feed_health` table. |
| `scraping/discovery.py` | Finds the feed behind a web page: `known_feed_url()` rewrites addresses of well-known sites, `discover_feeds()` reads the page's `<link rel="alternate">` tags. Returns only URLs that were fetched and parsed as a feed. |
| `scraping/exa.py` | Exa AI search source for EXA-mode topics. `fetch_exa_entries()` queries the Exa `/search` API (with the topic's `search_query` when set) and maps results straight to `FeedEntry`, bypassing feedparser. Same hardening as `webhooks.send_webhook` (scheme allowlist, offloaded SSRF check, no redirects, redacted logging, never raises). Exa returns page text, carried through as prefetched `FeedEntry.content` so the pipeline skips a second fetch. |
| `scraping/google_news.py` | Resolves opaque Google News redirect URLs (`news.google.com/rss/articles/...`) to real article URLs via Google's `batchexecute` endpoint. |

### Data Layer

| Module | Responsibility |
|--------|---------------|
| `models.py` | Pydantic models: `Topic`, `Article`, `KnowledgeState`, `KnowledgeRevision`, `CheckResult`, `FeedHealth`, `DashboardStats`, `PendingNotification`, `PendingWebhook`, `CheckIntent`. Enums: `TopicStatus` (new/researching/ready/error), `FeedMode` (auto/manual/exa/hybrid), `KnowledgeRevisionSource` (init/update, plus unknown for an unrecognized stored value), `NotifyFrequency` (instant/daily/weekly), `NotifyDisposition`, `NotificationKind`, `HeartbeatKind`, `DeliveryStatus`, `CheckIntentStatus`. Each persisted model has `from_row()` and `to_insert_dict()` for SQLite interop; datetime cells are coerced defensively. |
| `crud.py` | All SQL (parameterized), grouped by model: CRUD, feed-health upserts, per-topic feed validators, notification + webhook retry queues, digest queue, check-intent admission/claim/apply/release, monthly LLM usage, dashboard aggregation, article retention cleanup, stuck-topic recovery. |
| `database.py` | SQLite connection factory (WAL mode, foreign keys, busy timeout). Schema init (`init_db`). `backup_database()` uses the sqlite3 backup API (not a file copy — safe under WAL) and runs `PRAGMA integrity_check`, discarding and raising `BackupVerificationError` on a bad backup. Backups land in `backups/` beside the database under a prefix per kind: `topic_watch.*` before migrations (newest 5 kept, pruned only after the run succeeds; a retry's identical backup replaces the previous one), `weekly.*` (newest 2 kept), `manual.*` from `topic-watch backup` (never pruned). Migration runner (`run_migrations`) backs up the DB first, validates `schema_version` is an exact contiguous prefix of the registry (else `SchemaLedgerError`), then applies each pending migration's `up()` plus its ledger row inside one `BEGIN IMMEDIATE` per version. |
| `migrations/` | 40 sequential migrations (`m001`–`m040`) registered in `__init__.py` as `(version, description, up_function)` tuples. Tracked in `schema_version`. Append-only. |
| `interval.py` | Human-readable interval parsing/formatting (`m`/`h`/`d`/`w`/`M`, combined syntax like `"1w 3d 2h"`). Enforces min/max interval bounds. |
| `opml.py` | OPML import/export. Parses feeds from RSS readers (FreshRSS, Miniflux, TT-RSS), validates feed URLs, and exports topics as OPML. |

### Web

The route handlers live in the `web/routers/` package. The HTMX/HTML routes are mounted via an aggregate router; the JSON API lives separately in `web/api.py`.

| Module | Responsibility |
|--------|---------------|
| `web/routers/__init__.py` | Aggregate router. Includes the per-domain routers in include-order so static topic paths (`/topics/search`, `/topics/new`) register before the dynamic `/topics/{topic_id}` route. |
| `web/routers/dashboard.py` | Dashboard page, `/health` check (liveness plus a `scheduler` block reporting background-monitoring freshness; the status code reflects liveness only), and topic search. Computes dashboard stats directly on each request via `get_dashboard_stats()` — no cache; a TTL cache here used to lag every stat card for up to 60s after a mutation. |
| `web/routers/topics.py` | Topic CRUD, detail/articles pages, manual check + init triggers, re-sending a past finding, and the knowledge revision timeline — `GET /topics/{topic_id}/knowledge-diff/{revision_id}` returns one revision's diff against its predecessor as an HTMX partial. `GET /topics/{topic_id}/check-progress` is what the detail page polls while a check is accepted or running. |
| `web/routers/_topic_create.py` | `create_topic_from_form()`: validates a submission, stores the topic and queues its research. Shared by the form and `POST /api/v1/topics`. |
| `web/routers/atom.py` | Per-topic Atom feed (`GET /atom/{token}.xml`) and the POST that enables, rotates or disables its link. Any other `/atom/` path is a plain-text 404. |
| `web/routers/exports.py` | Data export endpoints: all-topics JSON (`/export/topics/json`) and per-topic JSON/CSV (`/topics/{id}/export/json`, `/topics/{id}/export/csv`). |
| `web/routers/settings.py` | Setup wizard, settings editor, and the LLM-test and notification-test endpoints (they test the values in the form, saved or not). Reads/writes config via `load_settings()` / `save_settings_to_yaml()`. |
| `web/routers/feed_health.py` | Global feed-health dashboard, `POST /feeds/retry` (ends a feed's backoff), and the feed-URL validation endpoint (rate-limited), which suggests the feeds of a URL that is a web page. |
| `web/routers/opml.py` | OPML import/export. Bulk topics-JSON export lives in `exports.py`, not here. |
| `web/routers/background.py` | Background-task helpers (`_run_init`, admitted checks) that run after the request connection closes, each opening its own DB connection. Coordinates via the shared `_checking_state`. |
| `web/routers/templates.py` | Shared `Jinja2Templates` instance and template filters (`timeago`, `localtime`, `sanitize_error`, `mask_url`, `confidence_badge`). Filters are module-level for unit testing. |
| `web/routers/_validation.py` | Shared topic-form validation (`validate_topic_form` and the per-field `parse_*` helpers) used by topic creation and the edit handler. |
| `web/api.py` | JSON API v1 (`/api/v1`). Read endpoints (topics, checks, knowledge, findings) plus three mutations behind `verify_api_csrf`: create a topic, enable or disable one, trigger a check. Reuses CRUD and Pydantic models. |
| `web/findings.py` | `stored_findings()`: reads a check's recorded novelty findings back for the pages, the API and the Atom feed. |
| `web/state.py` | Process-global web state: `CheckingState` (in-progress check tracking with stale-lock detection), the claim tokens of sends in flight, and the in-memory feed-validation rate limiter. No cache — dashboard stats are queried at render time. |
| `web/csrf.py` | Signed double-submit cookie CSRF middleware + `verify_csrf` dependency. Sets an HMAC-signed token cookie on responses other than `/static/`, `/atom/` and script requests (`X-Topic-Watch: 1` with no cookie, `Origin` or `Sec-Fetch-Site`) (an unsigned legacy cookie is adopted and upgraded in place), validates POST/PUT/DELETE via `Sec-Fetch-Site` first, then the `X-CSRF-Token` header (HTMX) or `csrf_token` form field. `verify_api_csrf`, for the JSON API, also admits a script that sends `X-Topic-Watch: 1` and nothing only a browser would send. |
| `web/dependencies.py` | FastAPI dependency injection: `get_db_conn` (per-request connection with auto-commit/rollback), `get_settings` (from `app.state`). |
| `web/setup_middleware.py` | ASGI middleware that redirects all routes to `/setup` while `app.state.setup_required` is set (exempts `/setup`, `/health`, `/static`, `/atom`; API paths get a JSON 503). |
| `web/host_allowlist.py` | `HostAllowlistMiddleware`: rejects a `Host` header that is not a local name, an IP literal or listed in `TOPIC_WATCH_ALLOWED_HOSTS`. |

### Infrastructure

| Module | Responsibility |
|--------|---------------|
| `main.py` | FastAPI app + lifespan. Runs migrations, starts/stops the scheduler, mounts the web routers, JSON API, and static files. Middleware stack (outermost first): `RequestIdMiddleware` (per-HTTP-request correlation id, distinct from a check's own correlation id — see `check_context.py` below) → `HostAllowlistMiddleware` (rejects an untrusted `Host` header before routing) → `SetupRedirectMiddleware` → `CSRFMiddleware`. |
| `config.py` | Pydantic `BaseSettings` with YAML source. Priority: env > YAML > defaults. `load_settings()` / `save_settings_to_yaml()`; `CLOUD_PROVIDERS` / `LOCAL_PROVIDER_DEFAULTS` provider lists. |
| `logging_config.py` | Plain text or JSON structured logging. Controlled by `TOPIC_WATCH_LOG_FORMAT` and `TOPIC_WATCH_LOG_LEVEL` env vars. Access lines drop successful `/health` probes and mask Atom feed tokens. |
| `check_context.py` | Correlation IDs via `contextvars.ContextVar`. `check_id_var` (per topic-check/init run) and `cycle_id_var` (per scheduler tick) are distinct from `main.py`'s `request_id_var` (per HTTP request) — a request that triggers a synchronous check carries both ids. `CheckIdFilter` injects whichever is set into all log records. |
| `clock.py` | The process's monotonic clock as one seam: `monotonic_now()`. In-process liveness — how long a check guard has been held, how much of a provider cooldown is left, how old a rate-limit window entry is, how fresh a scheduler job's last run is — is measured on it, never by differencing wall-clock readings, so a host clock step cannot expire or extend it. Consumers: `web/state.py`, `scraping/routing.py`, `scheduler.py`; other monotonic timers (`scraping/google_news.py`'s rate-limit cooldown, `analysis/llm.py`'s retry budget and mode-hint TTL, `scraping/source.py`'s `Deadline`) still read `time.monotonic()` directly. Durable due-times (`feed_backoff.py`, delivery-claim leases) deliberately stay wall clock: a monotonic reading means nothing across processes. Tests patch `app.clock.monotonic_now` once. |
| `url_validation.py` | SSRF protection. Blocks private/reserved IPs (localhost, 10.x, 172.16-31.x, 192.168.x, link-local, CGNAT 100.64.0.0/10, IPv6 ULA). |
| `feed_backoff.py` | `feed_backoff_until()` — stateless exponential backoff for a topic's own persistently-failing feeds, computed from `feed_health` consecutive failures. Bounded by `feed_backoff_base_minutes` / `feed_backoff_cap_hours`. |
| `notifications.py` | Apprise wrapper. `split_target()` separates a target line's optional `tag=` prefix from its URL; `route_targets()` picks the targets a finding goes to under the topic's `notify_rules`. `format_notification()` and `format_digest()` build a title/body bounded to channel limits; `topic_link()` ends it with the topic's address when `public_url` is set. `send_single_notification()` delivers one per-target intent (sync Apprise call wrapped in `asyncio.to_thread()`). Re-exports `redact_url` from `log_redaction.py`. |
| `digest.py` | Digest Mode. `send_due_digests()` turns the queued findings of a daily or weekly topic into one message per target once the latest 08:00 (Monday's for weekly, in the server's time zone) has passed and no digest for the topic was created since; the notification drain sends it. |
| `log_redaction.py` | Log-hygiene helper. `redact_url` strips userinfo, query strings, fragments, and long (likely-secret) path segments from notification/webhook URLs, keeping scheme + host + a short path prefix for diagnostics; a non-HTTP scheme gets a fingerprint instead. `redact_feed_path` masks the token in an Atom feed path. |
| `webhooks.py` | JSON POST to configured webhook endpoints. `build_webhook_intents()` creates one durable per-target intent inside the check's C3 transaction, `build_heartbeat_webhook_intents()` does it for outage messages and `build_llm_budget_webhook_intents()` for the monthly-limit alert; `configured_targets()` lists the targets the settings name; `deliver_webhook_intents()` claims, sends and applies the outcome for each, concurrently. `retry_pending_webhooks()` drains due intents alongside each check cycle's due topics. |
| `heartbeat.py` | Silence Heartbeat decision logic. `evaluate_heartbeat()` counts a topic's leading run of checks with failing sources or failing analysis and returns a pure `HeartbeatDecision` (alert or recovery, with the formatted message) or `None`. No DB writes, no sends — the checker owns the latch and the delivery. |
| `cli.py` | Argparse CLI: `list`, `check`, `check-all`, `init`, `backup`, `doctor` (secret-safe diagnostic report for bug reports). |

### Frontend

- `templates/` - 25 Jinja2 templates. Pico CSS + HTMX base layout; partials for dynamic updates.
- `static/themes.css` - Color themes (Nord, Dracula, Solarized, High Contrast, Tokyo Night).
- `static/components.css` - Component styles (cards, badges, tables) layered on Pico.
- `static/theme.js` - Theme switcher with localStorage persistence.
- `static/notifications.js` - Browser notifications: polls `/api/v1/findings` from any open tab and skips alerts for digest findings. Also the htmx error toast.
- `static/localtime.js` - Shows server-rendered UTC times in the browser's time zone.
- `static/feed_source.js` - Feed Source fieldset of the topic forms: shows the feed URL box, applies a discovered feed.
- `static/vendor/` - Vendored Pico CSS + HTMX. No build tooling.

## Key Design Decisions

**SQLite, not Postgres.** Single-user self-hosted tool. SQLite eliminates deployment complexity. WAL mode provides adequate concurrency for web server + background scheduler.

**LiteLLM for provider abstraction.** Users switch between OpenAI, Anthropic, Ollama, Gemini, or any supported provider by changing one config string. No provider-specific code in the app, except that an Ollama request names its context window (`num_ctx`): the server otherwise serves its own default, 4096 tokens without a large GPU.

**Instructor for structured output.** Pydantic response models (`NoveltyResponse`, `KnowledgeStateUpdate`) with automatic validation retry against the live provider. `NoveltyResponse` — the strict wire contract — is converted field-by-field to `NoveltyResult`, the permissive shape actually stored. Eliminates JSON parsing fragility.

**Safe defaults on LLM failure.** `analyze_articles()` returns `has_new_info=False` on any error. Users miss an update rather than get a false alert. Knowledge operations raise because correctness is critical there.

**Knowledge state with token budget.** When a summary would exceed `knowledge_state_max_tokens`, the LLM is asked to compress it to three quarters of the budget while preserving every fact; deterministic sentence-level truncation is only the fallback when that call fails or still overflows. Prevents unbounded context growth. Compression failure is swallowed, not raised — only the primary init/update generation raises.

**Knowledge revisions with capped retention.** Every knowledge write also appends a row to `knowledge_revisions` inside the SAME transaction as the state write (see C3 in Request Lifecycle below), not after it — a revision-append failure takes the state write down with it rather than leaving knowledge with no recorded history. Rows are never rewritten, only pruned oldest-first to `knowledge_revision_limit`, both on each write and once at startup for topics that have gone quiet. The checker never reads the table. Diffs are computed on read with `difflib`; no diff is ever stored.

**Apprise for notifications.** Supports 100+ services via URL format. No need for individual service integrations.

**No built-in authentication.** Deliberate choice for a single-user tool. Remote deployments use a reverse proxy with auth (Authelia, Caddy basicauth, etc.).

**Signed double-submit CSRF cookie.** Stateless CSRF protection compatible with HTMX: the cookie's value is HMAC-signed with a per-process secret, and a `Sec-Fetch-Site` check refuses cross-site submissions outright — clients that omit the header fall back to plain double-submit. Cookie is not httponly (HTMX reads it via JS). SameSite=Lax.

**Host allowlist against DNS rebinding.** `HostAllowlistMiddleware` rejects any `Host` header that is not `localhost`, an IP literal, or listed in `TOPIC_WATCH_ALLOWED_HOSTS`, so a hostile site cannot re-point its own domain at this machine and drive the console same-origin.

**Content hash dedup.** `content_hash` (`article_identity()` in `scraping/source.py`) digests the canonical URL, casefolded title, and the source's revision marker — not URL+title alone, so a correction or update published at the same URL is a new row rather than silently skipped (AUG-320). Cross-topic content reuse avoids re-fetching the same article content for overlapping topics.

**Scheduler ticks every minute.** Rather than scheduling one APScheduler job per topic, a single job ticks every minute and queries which topics are due. This avoids complex job lifecycle management when topics are added/removed/edited.

**Monotonic for liveness, wall clock for durability.** Anything measured inside one process — how long a check guard has been held, how much of a provider cooldown is left, how old a rate-limit window entry is, how fresh a scheduler job's last run is — reads `clock.monotonic_now()`, so a host clock step cannot expire or extend it, while anything that has to outlive the process is a wall-clock instant. The delivery claim is the one place both appear: `claimed_at` is wall clock because a claim left behind by a dead process must still be recoverable and no monotonic reading survives it, so a process-local set of live claim tokens — not the clock — is what keeps a running sender's claim from being re-armed and sent twice underneath it (AUG-277).

## Data Model

### Tables

| Table | Purpose |
|-------|---------|
| `topics` | Core entity. Name, description, `feed_urls` (JSON array), `feed_mode` (auto/manual/exa/hybrid), `status`, `is_active`, `status_changed_at`, `check_interval_minutes`, `tags` (JSON array), per-topic `confidence_threshold` / `relevance_threshold` (m011, nullable overrides), `init_attempts` (m013), `novelty_instruction` (m022, nullable, ≤500 chars, injected into the novelty prompt), `importance_threshold` (m023, nullable 1-5; NULL = notify on any importance), `heartbeat_alerted_at` (m024, nullable Silence Heartbeat latch — stamped when an outage alert is recorded, cleared on recovery), `heartbeat_kind` (m034, what that alert is about: `sources` or `analysis`), `generation` (m026, opaque per-incarnation id; fences a stale in-flight writer from a delete+recreate that recycled the rowid). m036 adds `mute_terms` (JSON array of title keywords), `search_query` (nullable, replaces the built news-search query), `notify_frequency` (instant/daily/weekly), `notify_rules` (JSON object, notification tag → minimum importance) and `feed_token` (nullable secret of the Atom feed; NULL = off, never exported or returned by the API). |
| `articles` | Fetched articles linked to a topic. Deduped by `content_hash` (unique per topic) — a digest of canonical URL, title and the source's revision marker, not just URL+title, so a same-URL correction or update is treated as new instead of silently skipped (AUG-320). `source_provider` records the news provider (m009), `published_at` the feed entry's date (m018), `analysis_attempts` (m026, caps retries on a persistently-failing article at `MAX_ANALYSIS_ATTEMPTS`; a provider outage does not count), `alerted_at` (m033, when an alert about the article was first owed, so retrying a failed knowledge merge does not alert again). `processed` flag tracks analysis completion. |
| `knowledge_states` | One per topic. Rolling LLM-generated summary. `token_count` tracks budget usage. `version` (m026) is a CAS counter: a write is rejected if the row moved since it was read, so two overlapping checks can never interleave a lost update. |
| `knowledge_revisions` | History of knowledge-state writes (m025), one row per init/update: `summary_text` (full copy), `token_count`, `source` (init/update), `change_note`, `created_at`, `model` / `basis_hash` (m029, nullable provenance — the LLM that wrote the summary and a fingerprint of the topic scope it was derived from, so the diff timeline can tell a real edit from a token-count unit change or a since-edited scope), `thin_baseline` (m034, 1 on an init revision built from too little material). Append-only, pruned oldest-first per topic to `knowledge_revision_limit` on each write and once at startup for quiet topics. |
| `check_results` | Audit log of every check cycle. Stores articles found/new, `has_new_info`, full LLM response JSON, `prompt_tokens` / `completion_tokens` (m012), `stage_error` recording which pipeline stage failed (m015; two failures of one check are joined with `; `), `seen_at` (m020, NULL = an unopened finding), and `notify_disposition` (m026: `sent` / `pending` / `pending_knowledge_stale` / `suppressed_importance` / `below_confidence` / `below_relevance` / `no_new_info` / `analysis_failed` / `already_alerted` / `digest_queued` / `digested` — why this check did or did not notify, distinct from a delivery failure). `notification_sent` / `notification_error` are a copy of the check's delivery intents, rewritten whenever one changes. |
| `pending_notifications` | Durable per-target notification delivery intents (m026 lifecycle columns): `pending` → `sending` (claimed) → `sent` / `abandoned` / `revoked`. `kind` is `novelty`, `heartbeat_alert`, `heartbeat_recovery`, `digest` or `llm_budget`; `latch_value` names the outage a heartbeat message belongs to. Created in the transaction that records what it announces, before any send. Retried with backoff (`next_attempt_at`) up to `max_retries`, then `abandoned` and kept. `unconfirmed_sends` (m040) counts sends whose outcome was never known, at most 3, apart from `retry_count`. Sent/abandoned rows are the delivery ledger the dashboard reads, pruned by age on the daily maintenance tick. |
| `pending_webhooks` | The webhook half of the same thing (m010, plus m026's intent-lifecycle columns): `url`, `payload`, `retry_count`/`max_retries`, `kind` / `latch_value` (m038; `kind` also `llm_budget`), `unconfirmed_sends` (m040), the same claim/retry/abandon lifecycle. |
| `digest_findings` | Which checks a digest covers (m037): `notification_id`, `check_result_id`. A digest's intent has no `check_result_id`, so this is how its delivery outcome reaches them. |
| `check_intents` | Durable admission for an accepted manual check (m030): `request_id` (correlation only, not unique), `topic_id`, `baseline_check_id` (`MAX(check_results.id)` at admission — any newer row satisfies the intent), `status` (`pending` → `running` → `done` / `abandoned`), `attempts`/`max_attempts`, `next_attempt_at`, `claimed_at`/`claim_token`, `check_result_id`, `last_error`. One row per accepted topic is committed **before** the response, so a crash after it cannot lose the command. `attempts` counts claims, not completions, so a check that takes the process down is bounded too. A row a dead process left behind is re-armed and run by the scheduler's check cycle; terminal rows are pruned by age on the same daily tick as the delivery ledger. |
| `feed_health` | Per-feed-URL health. Consecutive failures, total fetches/failures, last success/error timestamps. `etag` / `last_modified` (m019) are unused since m032. |
| `topic_feed_validators` | `etag` / `last_modified` for HTTP conditional requests, per topic and feed URL (m032). Written in the transaction that stores the articles, and left empty when the article cap cut the feed short, so a 304 never hides an article the topic was not given. |
| `llm_usage` | LLM tokens per UTC month (m039): `month` (`YYYY-MM`), `prompt_tokens`, `completion_tokens`, `cap_alerted_at` (latch for the month's one limit alert). Counts initializations and failed runs too, which leave no check row. |
| `schema_version` | Migration tracking. Single `version` column. |

### Topic Lifecycle

```
  ┌──────────────┐               ┌──────────────┐    success    ┌─────────┐
  │     NEW      │──────────────>│ RESEARCHING  │──────────────>│  READY  │
  │ (OPML queue) │  one per tick │ (init phase) │               │ (active)│
  └──────────────┘               └──────┬───────┘               └─────────┘
                                        │ init failure
                                        v
                                 ┌──────────────┐
                                 │    ERROR     │
                                 │ (user retry) │
                                 └──────────────┘
```

Topics created through the UI or the API start in **RESEARCHING**: articles are fetched and an initial knowledge state is built via the LLM. OPML imports instead create topics in **NEW**; the every-minute scheduler tick promotes one NEW topic at a time through initialization (gradual processing to avoid hammering the LLM API). On success, the topic moves to **READY** and enters the normal check cycle. On failure — including an interrupted (Ctrl-C/cancelled) run — it moves to **ERROR** with a user-visible message. Users can retry from the dashboard.

**READY is a stable state.** A routine check's LLM or knowledge-update failure is recorded as that check's `stage_error` and does not move the topic out of READY — it keeps checking on schedule, and the next successful check clears the streak. Only two things move a topic to ERROR: initialization failure (above), and stuck-topic recovery for a RESEARCHING topic that outlives its timeout (see Error Handling below) — neither is a routine check outcome.

## Request Lifecycle

### Scheduled Check Cycle

1. APScheduler calls `_scheduled_check()` every 1 minute (with jitter), which runs `_run_check_cycle()` then initializes one NEW topic.
2. `_run_check_cycle()` snapshots the due topics on one short connection, then runs the retry drain (due digests, notifications, webhooks, check intents, in that order) and every due topic's check *concurrently* in one `asyncio.gather()` — the drain no longer runs ahead of due-topic work, so a retry backlog cannot delay a whole tick. `retry_pending_notifications()` / `retry_pending_webhooks()` / `retry_pending_check_intents()` each manage their own short-lived connections and commit per item. When `llm_monthly_token_limit` is reached, a scheduled cycle queues one alert for the month and runs only the drain; checks someone asked for still run.
3. `get_topics_due_for_check()` finds active READY topics whose last check exceeds their interval. It anchors each topic on its newest check that is not stamped in the future (more than `FUTURE_ANCHOR_SKEW_MINUTES` ahead of now); a future-stamped row is skipped and logged, so one impossible timestamp cannot park a topic until that time passes (AUG-278).
4. For each due topic, `check_topic()` runs with a unique correlation ID, in phases that never hold a database connection across a network or LLM call:
   - **P0 — snapshot.** Re-read the topic and its knowledge state on a short connection; a paused or deleted topic is caught here.
   - **P1 — fetch.** `fetch_new_articles_for_topic()`: fetch feeds/Exa results, drop entries whose title contains a mute term, drop entries last published or revised before the cutoff (48 hours before the topic was created, or the article retention window, whichever is later), dedup against the DB, apply the article cap, extract content. On a hybrid topic the topic's own feeds are guaranteed half the cap. No connection is held across a network call.
   - **P2 — analyze.** `analyze_articles()`: the LLM compares the batch (this cycle's fetch plus any article an earlier cycle stored but never finished analyzing) against the snapshotted knowledge state. Connection-free; never raises.
   - **P3 — knowledge plan.** If `has_new_info` and confidence/relevance clear their thresholds, generate the knowledge update. Still connection-free — nothing durable exists yet.
   - **C3 — the durable transaction.** One `BEGIN IMMEDIATE` commit applies the knowledge write, its revision, article disposition and the `CheckResult` together, fenced by the topic's generation and the knowledge version snapshotted at P0. Per-target notification and webhook delivery *intents* are created in this same commit, before any send is attempted — record always precedes notify, and a crash between "decided to notify" and "message sent" cannot lose the alert. The topic's `notify_rules` pick the targets. On a daily or weekly topic the finding is recorded as `digest_queued` and gets no notification intent; its webhooks still go out at once.
   - **P4 — send.** Only after C3 commits: each intent is claimed, sent, and its outcome applied. A finding below the topic's `importance_threshold` never reaches this step — the knowledge state already absorbed it in C3, so the same minor fact never re-flags as new.
   - **C4 — delivery outcome.** Every transaction that applies a send outcome, here or in a later retry, also rewrites the delivery columns of the checks it covers (`refresh_check_delivery()`, `refresh_notification_delivery()`).
   - **P5 — Silence Heartbeat.** Runs last, over the row C3 just committed (see below).
5. Each topic is independent. Errors in one do not affect others.

**Silence Heartbeat (P5).** Two kinds of outage are announced. *Sources*: the
check's `stage_error` starts with `sources_failed`, `scrape_failed` or
`sources_unavailable`, so no source produced usable results. *Analysis*: the
check's `notify_disposition` is `analysis_failed`. `app/heartbeat.py` counts the
leading run of each; checks that broke inside the pipeline (`pipeline_failed`)
are left out of the sources run, and checks that never called the LLM are left
out of the analysis run. Once a run reaches `silence_heartbeat_checks`, the
checker claims the `topics.heartbeat_alerted_at` latch with a conditional UPDATE
and sends one alert. The latch is what makes it one alert per outage rather than
one per check, and the conditional UPDATE keeps it exactly-once even when a CLI
`check-all` runs alongside the server. With no target configured the latch stays
unclaimed.

A topic has one latch, and `heartbeat_kind` says which outage holds it. A sources
outage takes it over from an analysis outage and sends its own alert; never the
reverse. The first check that sees a working source again, or for an analysis
outage the first that is analyzed successfully, clears the latch and sends a
recovery notice, only to the targets that actually received the outage alert.
Both messages go to every notification target, whatever the topic's
`notify_rules` say, and to webhooks, through the same per-target delivery-intent
path as a finding. Setting `silence_heartbeat_checks` to 0 clears any outstanding
latch and queued message, silently, when it is saved or at startup. The
dashboard/detail badge is derived from the newest check's `stage_error`, never
from the latch, so it always reflects the last check's real outcome.

### Manual Check (Web UI)

1. User clicks "Check Now" on the topic detail page.
2. POST to `/topics/{id}/check` with CSRF token.
3. One `check_intents` row per topic is committed before the response (AUG-286); a topic already being checked, or not READY, admits nothing.
4. The background task claims it and runs `check_topic()`; a row a dead process left behind is re-armed and run by the next scheduler check cycle (after the 10-minute claim lease when the process died mid-check) — the page's poll may have ended by then, so the result shows on the next load. Check Selected and Check All go through the same admission (`admit_checks()`): one row per topic, committed together. Check All covers every active READY topic, due or not, and starts a single drain; the drain is capped per run, so the minute ticks take what is left of a large batch.

### Topic Creation

1. User submits the topic form, or a script calls `POST /api/v1/topics`; both go through `create_topic_from_form()`.
2. Topic created in DB with `status=RESEARCHING` — an already-won claim, so `initialize_new_topic()` runs with `claimed=True`.
3. Background task: fetch articles (in full: no publication cutoff, no conditional requests) → `prepare_initial_knowledge()` builds the LLM baseline (connection-free) → one durable transaction commits the knowledge state, its revision, article disposition and `status=READY` together.
4. On LLM/knowledge failure, or an interrupted (Ctrl-C/cancelled) run: `status=ERROR` with an error message. User can retry.

## Configuration

Settings are managed by Pydantic `BaseSettings` in `app/config.py`.

**Sources (highest priority first):**
1. Environment variables - prefix `TOPIC_WATCH_`, nested keys use `__` (e.g., `TOPIC_WATCH_LLM__API_KEY`)
2. YAML file - `data/config.yml`
3. Field defaults in `Settings` class

On first run, `config.example.yml` is auto-copied to `data/config.yml`.

**State root.** `resolve_state_root()` decides where `config.yml` and the default database
live, and both resolve through it so they cannot diverge. Highest priority first:

1. `TOPIC_WATCH_CONFIG_PATH` - the pinned file's directory.
2. Whichever candidate already holds a `config.yml` or a `topic_watch.db`, `data/` beside the
   package before the user-level directory. This is what makes the root sticky: an install
   that has written state keeps reading it, and a `data/` directory that appears later
   (`docker compose` creating the bind-mount source, a documented `mkdir -p data`) cannot
   take over from a populated user-level directory.
3. An existing `data/` beside the package - repo checkout, worktree, the container's
   `/app/data`.
4. `data/` beside the package when that directory is writable and is not `site-packages` /
   `dist-packages`. A source checkout lands here on a fresh install, created by the first
   write.
5. A user-level state directory (`$XDG_STATE_HOME` or `~/.local/state`, `%LOCALAPPDATA%` on
   Windows) - an installed wheel, or a package root that cannot be written to.

`TOPIC_WATCH_DB_PATH` stays authoritative for the database on top of that.

**Runtime access:**
- Web routes: `request.app.state.settings`
- Scheduler ticks: also `app.state.settings`, resolved live at the start of each tick (`_resolve_settings()`), so a Settings-page save takes effect on the next tick with no restart. Falls back to the settings bound at `start_scheduler()` only when no app is wired (unit tests calling the scheduler directly). Trigger-shaped fields (`scheduler_jitter_seconds`, `scheduler_misfire_grace_time`) are copied into the jobs at add time, so the minute tick re-applies them (`reconfigure_scheduler()`) when they change — live, within one tick, like every other setting.
- CLI: `load_settings()` — each invocation is a fresh process that reads env/YAML from disk
- Settings page: `POST /settings` saves YAML via `save_settings_to_yaml()` and replaces `app.state.settings` with the resolved object in the same request. Editing `data/config.yml` or the environment directly, outside that route, needs a restart to take effect.

**Writing YAML.** `save_settings_to_yaml()` patches the model's own dump onto the existing
document rather than rebuilding a hand-maintained key list: keys this version does not know
are preserved (they warn on load), a cleared optional value deletes its key, and any field
the environment currently supplies is skipped entirely so an env-derived value is never
materialized into the file. The write goes to a same-directory temp file and one atomic
rename, owner-readable only. A symlinked `config.yml` is resolved first, so the link survives
the rename and the change reaches the file it points at.

**Environment-owned controls.** `env_owned_field_paths()` is the single source of provenance.
The Settings page renders every control whose field the environment owns as disabled with a
read-only note, and the setup wizard does the same for the model and API key - a control the
save path strips must not present itself as editable.

### Configuration Key Reference

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `llm.model` | string | - | LiteLLM model string (e.g. `openai/gpt-5.4-nano`) |
| `llm.api_key` | string | - | API key for your LLM provider |
| `llm.base_url` | string | - | Base URL for a self-hosted (Ollama) or OpenAI-compatible gateway endpoint. Honored for any provider. |
| `exa.enabled` | bool | `false` | Enable the [Exa](https://exa.ai) AI search source for EXA-mode topics |
| `exa.api_key` | string | `""` | Exa API key. Also settable via `TOPIC_WATCH_EXA__API_KEY`, in which case the Settings page shows it read-only and never writes it to YAML |
| `exa.base_url` | string | - | Exa endpoint override (advanced/proxy). Defaults to `https://api.exa.ai` |
| `notifications.urls` | list | `[]` | [Apprise](https://github.com/caronc/apprise/wiki) notification URLs. An optional `tag=` in front (`phone=ntfy://…`) names the target for a topic's notification rules |
| `notifications.webhook_urls` | list | `[]` | Webhook endpoints for JSON POST (see [HTTP API](#http-api)) |
| `public_url` | string | `""` | Address the app is opened at. When set, notifications and webhooks link to the topic's page |
| `check_interval` | string | `"6h"` | Default check interval. Units: m, h, d, w, M. Combine: `1w 3d`, `2h 30m`. Min 10m, max 6M. |
| `max_articles_per_check` | int | `10` | Articles to process per check per topic (1-100) |
| `knowledge_state_max_tokens` | int | `2000` | Token budget for knowledge state (500-10,000) |
| `knowledge_revision_limit` | int | `50` | Knowledge revisions retained per topic for the diff timeline (2-200). Config-only; no Settings-page field |
| `article_retention_days` | int | `90` | Days to keep articles before cleanup (1-3,650) |
| `db_path` | string | `data/topic_watch.db` | SQLite database path (relative or absolute) |
| `feed_fetch_timeout` | float | `15.0` | RSS feed fetch timeout (seconds) |
| `article_fetch_timeout` | float | `20.0` | Article content fetch timeout (seconds) |
| `llm_analysis_timeout` | int | `60` | LLM novelty analysis timeout (seconds) |
| `llm_knowledge_timeout` | int | `120` | LLM knowledge generation timeout (seconds) |
| `apprise_timeout_seconds` | int | `30` | Timeout for a single Apprise notification send (seconds) |
| `web_page_size` | int | `20` | Items per page in the web UI (5-200) |
| `feed_max_retries` | int | `2` | RSS feed fetch retries (1-10) |
| `feed_backoff_base_minutes` | int | `15` | Base backoff delay for a persistently-failing feed (minutes, 1-1,440). Env/YAML only. |
| `feed_backoff_cap_hours` | int | `24` | Max backoff delay for a failing feed (hours, 1-168). Env/YAML only. |
| `content_fetch_concurrency` | int | `3` | Concurrent article content fetches (1-20) |
| `topic_check_concurrency` | int | `3` | Concurrent per-topic checks within one scheduler tick (1-20) |
| `scheduler_misfire_grace_time` | int | `300` | APScheduler misfire grace time (seconds, 30-3,600) |
| `scheduler_jitter_seconds` | int | `30` | Random jitter per scheduler tick (seconds, 0-120) |
| `llm_max_retries` | int | `2` | LLM API call retries (0-10) |
| `llm_temperature` | float | `0.2` | LLM sampling temperature (0.0-2.0, lower = more factual) |
| `min_confidence_threshold` | float | `0.7` | Minimum LLM confidence to send notifications (0.0-1.0) |
| `min_relevance_threshold` | float | `0.5` | Minimum relevance to topic description to send notifications (0.0-1.0) |
| `silence_heartbeat_checks` | int | `3` | Consecutive checks with no usable source, or with a failed LLM analysis, before a Silence Heartbeat alert (0-50, 0 disables) |
| `llm_monthly_token_limit` | int | `0` | LLM tokens (prompt + completion) per UTC month after which scheduled checks, and research of imported topics, pause until the next month (0 = no limit) |
| `secure_cookies` | bool | `false` | Set the Secure flag on cookies (enable when TLS terminates at a reverse proxy) |

Environment-only settings (no YAML equivalent):

| Variable | Default | Description |
|----------|---------|-------------|
| `TOPIC_WATCH_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `TOPIC_WATCH_LOG_FORMAT` | `text` | `text` or `json` |
| `TOPIC_WATCH_ALLOWED_HOSTS` | - | Hostnames the web UI may be reached under, comma-separated, besides IP addresses and the built-in local names. `*.example.com` matches subdomains, `*` disables the check |
| `TOPIC_WATCH_CONFIG_PATH` | `config.yml` in the state directory | Path of the config file. Its directory also becomes the state root |
| `LITELLM_LOCAL_MODEL_COST_MAP` | `True` | LiteLLM's own variable: use its bundled model-price map instead of downloading one at startup |

## HTTP API

### JSON API v1

A JSON API lives under `/api/v1`. Interactive docs are at `/docs` (OpenAPI/Swagger). `POST` requests need the `X-CSRF-Token` header or, from a script, `X-Topic-Watch: 1` sent on every request (see [SECURITY.md](SECURITY.md#json-api)).

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/topics` | List topics, each with its `last_check` and `unseen_count`. Optional query params: `active` (bool), `tag` (string) |
| `POST` | `/api/v1/topics` | Create a topic and start its research. `name` and `description` are required; the rest are the Add Topic form's fields. Returns `201`, `422` with the list of problems, or `409` when the name is taken |
| `GET` | `/api/v1/topics/{id}` | One topic plus its knowledge state |
| `GET` | `/api/v1/topics/{id}/checks` | Check history, paginated (`page`, `per_page`; `per_page` capped at 100). Pass the returned `cutoff_id` back to keep pages stable while new checks land |
| `GET` | `/api/v1/topics/{id}/knowledge` | Current knowledge state |
| `GET` | `/api/v1/findings` | Findings across all topics, oldest first, without those a threshold muted. `digest` marks one that a daily or weekly digest reports; it is listed as soon as it is recorded. `after_id` returns only those after a check id (pass back `last_id`); `limit` is capped at 100 |
| `POST` | `/api/v1/topics/{id}/active` | Enable or disable a topic: `{"active": true}` |
| `POST` | `/api/v1/topics/{id}/check` | Trigger a check. Runs synchronously. Returns `409` unless the topic status is `ready` and no check of it is running, `504` when it exceeds the 540-second limit |

The check endpoint returns the recorded outcome: `status`, `check_result_id`, `has_new_info`, `articles_found`, `articles_new`, `stage_error`, `notification_sent`, `notification_error`, `notify_disposition` (AUG-203) — the pipeline is fail-safe, so an unreachable source or a failed delivery still returns `200` with `has_new_info=false`, and these fields are what let a caller tell that apart from a clean quiet run.

### Atom Feed

`GET /atom/{token}.xml` serves a topic's newest 50 findings as an Atom feed. It is off until enabled on the topic page, and `POST /topics/{id}/feed/{action}` (`enable`, `rotate`, `disable`) changes the link. The token is the only protection: see [SECURITY.md](SECURITY.md#atom-feeds).

### Data Export & OPML

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/export/topics/json` | All topics as JSON |
| `GET` | `/export/opml` | Topics with feed URLs of their own as OPML XML; a comment counts the ones left out |
| `GET` | `/topics/{id}/export/json` | Single topic with articles, checks, knowledge state |
| `GET` | `/topics/{id}/export/csv` | Check history as CSV |

Knowledge revisions are not exported. The per-topic JSON carries the current
knowledge state; the revision history is a UI affordance for reading what
changed, not part of the data contract.

Move feeds in and out of RSS readers (FreshRSS, Miniflux, Tiny Tiny RSS) via OPML:

- **Export:** `GET /export/opml` downloads an OPML file. A `topicWatchMode` attribute on each feed names the topic's mode, so a hybrid topic is still hybrid after a re-import; any other feed imports as manual.
- **Import:** `POST /import/opml` accepts an OPML upload (`opml_file` form field, 1 MB max, UTF-8). Imported topics start as `new` and initialize gradually (~1/min). Same-named topics are skipped, and so are feeds another topic already uses unless the file is Topic Watch's own export.

### Webhook Payload

POST a JSON payload to any endpoint when new info is found, or when a topic's sources or analysis stop or resume working:

```yaml
notifications:
  webhook_urls:
    - "https://your-server.com/webhook/topic-watch"
```

Payload:

```json
{
  "event": "novelty",
  "topic_id": 1,
  "check_result_id": 42,
  "topic_url": "https://watch.example.com/topics/1",
  "topic": "Topic Name",
  "reasoning": "Brief explanation of why this was flagged as new...",
  "summary": "...",
  "corrects": null,
  "key_facts": ["...", "..."],
  "source_urls": ["https://..."],
  "confidence": 0.92,
  "relevance": 0.88,
  "importance": 4,
  "timestamp": "2026-04-01T12:00:00+00:00"
}
```

`topic_url` is present only when `public_url` is set. `corrects` holds the previously reported fact when the finding replaces one, and is `null` otherwise.

`importance` is the model's 1-5 significance rating (1 = trivial, 5 = major). A
topic with an `importance_threshold` set only delivers findings that meet it;
below-threshold findings still update the knowledge state, they just do not send.

An outage or recovery message has `event` set to `heartbeat_alert` or
`heartbeat_recovery`, the same id and `topic_url` fields, and `topic`, `outage`
(`sources` or `analysis`), `summary` and `timestamp`. The monthly token limit
alert has `event: llm_budget` with `summary` and `timestamp`; its `topic`,
`topic_id` and `check_result_id` are null and it has no `topic_url`. The settings
page's test sends `event: "test"`.

10-second timeout per endpoint, concurrent delivery, failures retried without blocking the check.

## Error Handling

**Fail safe on notifications.** LLM analysis failure returns `has_new_info=False`. Users miss an update rather than receive a false alert.

**Fail loud on knowledge — but only during initialization.** `initialize_new_topic()` raises on LLM/knowledge failure and the topic transitions to ERROR with a user-visible message. A routine check's knowledge update also raises internally, but `check_topic()` catches it, keeps the topic READY, and records the failure as that check's `stage_error` — a knowledge-update failure alone never disables a working topic.

**Independent topic checks.** One topic's failure doesn't affect other topics in the same check cycle.

**No lost checks.** `run_bounded_check()` stops a check after `CHECK_TIMEOUT_SECONDS` and records one that timed out or raised as `pipeline_failed`, so the topic waits for its next interval instead of coming due every minute. One cut off during its LLM work is recorded as `analysis_failed` instead: its batch loses an attempt and it counts toward the analysis heartbeat. A check cut off after its C3 commit keeps its committed result.

**Durable notification/webhook delivery intents.** Every intended send becomes a durable per-target row in the transaction that decides it (C3, for a finding), before any network call — a crash between deciding to notify and the message leaving cannot lose it. The retry drain claims due rows (backed off via `next_attempt_at`) alongside each check cycle's due topics, up to `max_retries` (8) attempts, about two hours, after which a row is marked `abandoned` and kept as the delivery ledger rather than deleted. A failure that cannot change, such as an invalid URL or an HTTP 404, is abandoned at once. An Apprise send that times out may still have been delivered, so it stays claimed for 10 minutes before another try, and at most 3 such sends are made. The same cap covers a webhook whose claim a crash left without an outcome.

**Feed resilience.** Timeouts and 5xx errors get configurable retries. Feed health is tracked per-URL. Empty feeds are not errors.

**Stuck topic recovery.** Two distinct paths recover RESEARCHING topics to ERROR. At startup `recover_stuck_topics` clears *every* RESEARCHING topic immediately — after a restart the background task is dead, so any such topic is definitively stuck. During runtime the periodic scheduler job (every 5 min) calls `recover_stuck_researching`, which only recovers topics that have been RESEARCHING longer than the 15-minute timeout (via `status_changed_at`).

## Security Model

**No authentication.** Intentional for a single-user self-hosted tool. Remote deployments must use a reverse proxy with external auth (Authelia, Caddy, Nginx).

**CSRF.** Signed double-submit cookie on all POST/PUT/DELETE endpoints, plus a `Sec-Fetch-Site` check that refuses cross-site submissions outright. HTMX sends the token via `X-CSRF-Token` header. Regular forms use a hidden field. Timing-safe HMAC comparison. JSON API mutations also accept `X-Topic-Watch: 1` from a client that sends no `csrf_token` cookie, `Origin` or `Sec-Fetch-Site`.

**Atom feeds.** Capability URLs: off by default, per topic, read-only, revoked by rotating or disabling. The token is masked in the app's logs and left out of exports and the JSON API.

**Host allowlist.** `HostAllowlistMiddleware` rejects any request whose `Host` header is not `localhost`/`*.localhost`/`*.local`, an IP literal, or listed in `TOPIC_WATCH_ALLOWED_HOSTS` — closes the DNS-rebinding path where a hostile site re-points its own domain at this machine to drive the console same-origin.

**SSRF protection.** `url_validation.py` blocks requests to private/reserved IP ranges (127.x, 10.x, 172.16-31.x, 192.168.x, 169.254.x, CGNAT 100.64.0.0/10, localhost, IPv6 ULA/link-local).

**XSS.** Jinja2 auto-escaping enabled. Error messages sanitized via `sanitize_error` template filter. Notification URLs masked in UI.

**SQL injection.** All queries use parameterized statements throughout `crud.py`.

**Rate limiting.** In-memory rate limiter on feed validation endpoint (10 requests per 60 seconds per IP).

**Docker hardening.** Non-root user (`appuser`), health check, `STOPSIGNAL SIGTERM`, 512 MB memory limit, log rotation.

**Sensitive data.** API keys and notification URLs stored in `data/config.yml` (gitignored). Notification URLs masked in the settings UI display.
