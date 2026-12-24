"""Neutral source layer: the types every article source shares, and the registry.

A "source" is anything that can answer "what is new about this topic": the RSS
providers (AUTO), a topic's own feed URLs (MANUAL), both of those (HYBRID), or
the Exa search API (EXA).
They differ only in how they reach the network, so everything they exchange with
the pipeline lives here rather than in any one source's module (TW-AUD-022):

- ``FeedEntry`` / ``FeedResponse`` — the entries a source returns and the
  identity plus capabilities of whatever produced them. ``provider_name`` and
  ``needs_url_resolution`` are response-level because AUTO can cascade between
  providers mid-fetch, so only the response knows which one actually answered.
- ``article_identity`` / ``collapse_duplicate_entries`` — what makes two entries
  the same article. One definition for every source, so dedup does not depend on
  which provider happened to answer.
- ``FetchStatus`` / ``FeedHealthOutcome`` / ``FeedHealthCallback`` /
  ``FeedStateLoader`` — how a fetch went, and the health side-channel that
  carries it.
- ``SourceRequest`` — the per-attempt inputs a fetcher needs beyond the topic.
- ``register_source`` / ``fetch_feeds_for_topic`` — mode-to-fetcher dispatch.

Sources register themselves at import, so adding one means writing its module
and registering it, not editing a dispatcher branch in an unrelated source's
module. This module imports no source, which is what keeps that possible.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx
from pydantic import BaseModel

from app import __version__
from app.feed_backoff import BACKOFF_BASE_MINUTES, BACKOFF_CAP_HOURS
from app.models import FeedMode, Topic

if TYPE_CHECKING:
    from app.config import ExaSettings
    from app.models import FeedHealth
    from app.scraping.routing import ProviderRouter

logger = logging.getLogger(__name__)

T = TypeVar("T")

USER_AGENT = f"TopicWatch/{__version__}"
"""Sent with every feed and article request, so a publisher can tell who is asking."""


class FetchStatus(StrEnum):
    """How one feed fetch went — the single vocabulary every source reports in.

    Streak, cascade and coverage decisions used to be inferred from "did this
    return entries", which conflated four different outcomes: a feed that
    answered with news, one the server said had not changed, one that genuinely
    has nothing today, and one that failed. Each of those wants a different
    answer from provider health and from the fallback cascade (AUG-172/AUG-173),
    so each gets its own value and the callers ask the question they mean.
    """

    OK = "ok"
    """Fetched and parsed, with usable entries."""

    NOT_MODIFIED = "not_modified"
    """A conditional request the source answered 304: our copy is current."""

    EMPTY = "empty"
    """Fetched and parsed fine; the source simply has nothing to offer."""

    FAILED = "failed"
    """The source itself failed us: blocked, unreachable, HTTP error, unusable body."""

    ABORTED = "aborted"
    """We gave up, not the source: the topic's whole attempt budget ran out.

    Kept apart from ``FAILED`` because the usual cause is some *other* feed being
    slow. Charging it to this feed's failure streak would put a healthy feed into
    exponential backoff — or trip a provider cooldown — for something it did not
    do. It still counts against the check's own coverage, so a check that ran out
    of budget never passes for healthy silence.
    """

    @property
    def succeeded(self) -> bool:
        """True when the source answered us, whether or not it had news.

        This is what resets a failure streak: an empty 200 and a 304 are both
        proof the source is reachable and behaving (AUG-173).
        """
        return self in (FetchStatus.OK, FetchStatus.NOT_MODIFIED, FetchStatus.EMPTY)

    @property
    def is_source_failure(self) -> bool:
        """True when the streak should advance and backoff should engage."""
        return self is FetchStatus.FAILED

    @property
    def counts_as_failed_fetch(self) -> bool:
        """True when this fetch yielded nothing *and* that is not normal silence.

        Feeds the check's ``feeds_failed`` counter, which is what tells the
        pipeline the cycle was degraded rather than quiet.
        """
        return self in (FetchStatus.FAILED, FetchStatus.ABORTED)

    @property
    def should_cascade(self) -> bool:
        """True when AUTO should try the other provider.

        A 304 must not: the provider answered, and its answer was "you already
        have it", so cascading buys a second provider's articles for a topic that
        is not missing any (AUG-172).
        """
        return self in (FetchStatus.EMPTY, FetchStatus.FAILED)


@dataclass(frozen=True)
class FeedHealthOutcome:
    """One feed fetch's health verdict, captured in memory during source I/O.

    The fetch layer reports per-feed outcomes through a callback that fires while
    other feeds are still in flight. Writing them to SQLite from inside that
    callback opened a WAL write transaction that stayed open across every
    remaining feed await — in MANUAL mode a fast feed could own the single writer
    while ``gather`` waited on a slow one, and in AUTO mode the primary's outcome
    could own it across the fallback fetch. Past the 5-second busy timeout that
    fails concurrent UI and scheduler writes outright, and a cancellation
    discarded health outcomes that had already been observed (AUG-171).

    Collecting them as plain values and applying the batch afterwards, in one
    short no-await phase, removes both failure modes.
    """

    feed_url: str
    status: FetchStatus
    error_msg: str | None = None
    etag: str | None = None
    last_modified: str | None = None

    @property
    def success(self) -> bool:
        return self.status.succeeded


FeedHealthCallback = Callable[[FeedHealthOutcome], None]
"""Reports one fetch's verdict. One record rather than five positional values,
so a new distinction (304 vs empty vs aborted) reaches every consumer at once."""

FeedStateLoader = Callable[[str], "FeedHealth | None"]
"""Returns the stored health row for a feed URL, or None when untracked."""

ValidatorLoader = Callable[[str], tuple[str | None, str | None]]
"""Returns the calling topic's ``(etag, last_modified)`` for a feed URL.

Per topic because articles are: a validator another topic earned answers 304 for
a document this one has never received, and its news stays hidden until the feed
changes again (TW-AUD-020)."""


SOURCE_ATTEMPT_BUDGET_SECONDS = 300.0
"""Total wall-clock a single topic's source work may occupy (TW-AUD-018).

Per-request timeouts bound one transport wait each, and nothing bounded their
sum: retries, redirect hops, DNS checks, Google resolution and content
extraction each drew a fresh budget, so a source that is merely slow rather than
broken could hold a topic slot indefinitely and starve the next scheduler tick.
Five minutes is far above a healthy check (seconds) and far below an interval,
so it only ever truncates work that was already failing.
"""

DEADLINE_ERROR = "Source deadline exceeded"
"""Health-row text for the typed timeout outcome, so an expired budget is
distinguishable from an ordinary per-request timeout on the Feed Health page."""


class SourceDeadlineExceeded(Exception):
    """One logical source attempt ran out of its total budget."""


@dataclass(frozen=True)
class Deadline:
    """An absolute monotonic deadline shared by every stage of one attempt.

    Monotonic by construction: ``at`` is a ``time.monotonic()`` reference, never
    a wall-clock timestamp, so a clock adjustment mid-check cannot extend or
    collapse the budget (wave-A clock policy).

    Passing the same instance down through fetch, retry, resolution and
    extraction is what makes the budget one budget rather than one per stage.
    """

    at: float

    @classmethod
    def after(cls, budget: float = SOURCE_ATTEMPT_BUDGET_SECONDS) -> Deadline:
        """A deadline ``budget`` seconds from now."""
        return cls(at=time.monotonic() + budget)

    def remaining(self) -> float:
        """Seconds left, clamped at zero."""
        return max(0.0, self.at - time.monotonic())

    def expired(self) -> bool:
        return self.remaining() <= 0.0

    def slice(self, timeout: float) -> float:
        """The per-request timeout, shortened to what is left of the budget."""
        return min(timeout, self.remaining())

    def check(self, stage: str) -> None:
        """Raise :class:`SourceDeadlineExceeded` when nothing is left to spend."""
        if self.expired():
            raise SourceDeadlineExceeded(f"{DEADLINE_ERROR} before {stage}")


async def bounded(deadline: Deadline, stage: str, coro: Coroutine[Any, Any, T]) -> T:
    """Await ``coro`` under what is left of ``deadline``.

    Raises :class:`SourceDeadlineExceeded` instead of letting a stage run past
    the budget, and never starts one that has nothing left to spend.
    """
    if deadline.expired():
        coro.close()
        raise SourceDeadlineExceeded(f"{DEADLINE_ERROR} before {stage}")
    try:
        async with asyncio.timeout(deadline.remaining()):
            return await coro
    except TimeoutError as exc:
        raise SourceDeadlineExceeded(f"{DEADLINE_ERROR} during {stage}") from exc


def fetch_error_label(exc: BaseException) -> str:
    """Name a failed fetch for a log line: its HTTP status, or the exception type.

    Never the exception's own text. httpx writes the full request URL into it, and
    an article or feed URL may carry a token.
    """
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


def url_hostname(url: str) -> str:
    """The lowercased hostname of a URL, or ``""`` when it has none.

    ``urlparse`` already strips userinfo and port and lowercases the host, so a
    crafted ``https://news.google.com@evil.example/`` yields ``evil.example``.
    A trailing root dot is dropped so ``example.com.`` and ``example.com`` are
    the same host.
    """
    try:
        host = urlparse(url).hostname or ""
    except ValueError:  # malformed netloc (bad port, unbalanced IPv6 brackets)
        return ""
    return host.lower().rstrip(".")


def host_matches(host: str, domain: str) -> bool:
    """True when ``host`` is ``domain`` itself or a subdomain of it.

    Source identity is a host fact, so it is decided on the parsed hostname and
    never on a substring of the raw URL (TW-AUD-031): ``news.google.com`` in a
    path or query belongs to whoever owns the host, and ``news.google.com.evil``
    is a different host that happens to start with the same labels.
    """
    return host == domain or host.endswith(f".{domain}")


class FeedEntry(BaseModel):
    """A single entry parsed from an RSS/Atom feed."""

    title: str
    url: str
    published: datetime | None = None
    updated: datetime | None = None
    """When the source says this article was last revised, if it says so distinctly.

    Kept apart from ``published`` because it is the one signal a feed gives that the
    story at a stable URL is not the story it told last time (AUG-320): it feeds
    ``article_identity`` and picks the winner when two entries describe one URL."""
    summary: str = ""
    source_feed: str
    content: str | None = None
    """Pre-extracted full text, when the source already provides it (e.g. Exa search).
    ``None`` for RSS entries, whose text is fetched during content extraction. When set
    and non-empty, it short-circuits the network fetch in ``extract_article_content``."""
    rank_at: datetime | None = None
    """The timestamp the bounded article cap ranks this entry by (AUG-184).

    Assigned by the pipeline, never by a source: it is what the entry's place in
    the feed says about its recency, which is not the same as the date it claims.
    ``None`` until ``assign_ranking_dates`` has run."""
    provider: str | None = None
    """The search provider this entry came from, in a response that mixes sources.

    Set by HYBRID on its news-search half only: ``None`` there means one of the
    topic's own feeds. Other modes have one source, named on the ``FeedResponse``."""


# --- Article identity ---------------------------------------------------------

_TRACKING_PARAMS = frozenset(
    {"fbclid", "gclid", "gbraid", "wbraid", "msclkid", "dclid", "yclid", "igshid", "mc_cid", "mc_eid"}
)
"""Query parameters that identify the click, not the article. Plus any ``utm_*``."""

_DEFAULT_PORTS = {"http": 80, "https": 443}

_MAX_CLOCK_SKEW = timedelta(hours=1)
"""How far ahead of us a publisher's clock may plausibly be (AUG-184)."""

_UNDATED = datetime.min.replace(tzinfo=UTC)


def as_utc(value: datetime | None) -> datetime | None:
    """A feed datetime in UTC; a naive one is read as UTC rather than local time."""
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def normalize_published(value: datetime | None, *, now: datetime | None = None) -> datetime | None:
    """UTC-normalize a publication date, discarding impossible ones (AUG-184).

    A timestamp further ahead than a plausible clock difference is a publisher
    defect, not a scoop. Trusting it puts that entry permanently at the head of
    the recency ranking, where it displaces real stories from the article cap on
    every check; returning ``None`` files it with the undated entries instead,
    which are ranked by retrieval order.
    """
    stamp = as_utc(value)
    if stamp is None:
        return None
    if stamp > (now or datetime.now(UTC)) + _MAX_CLOCK_SKEW:
        logger.debug("Discarding impossible publication date %s", stamp.isoformat())
        return None
    return stamp


def assign_ranking_dates(entries: list[FeedEntry], *, now: datetime | None = None) -> None:
    """Normalize every entry's dates and settle where the article cap ranks it.

    Three cases, and the earlier attempt collapsed all of them onto retrieval
    time, which is what made AUG-184 wrong in both directions:

    - A usable date ranks the entry, as it always did.
    - A date the source named but we discarded as impossible ranks the entry
      BELOW every dated one. Falling back to retrieval time handed the bogus
      entry the top of the ranking a second time, so at a small cap it still
      displaced the real stories the finding was filed about.
    - An entry naming no date at all inherits the date of the nearest dated entry
      of the SAME feed — the one preceding it, since feeds list newest first, and
      otherwise the one following it. Taking its neighbour's date keeps it where
      the feed put it, instead of at year 1 where it starved.
    - A feed carrying no dates ANYWHERE has no neighbour to inherit from, so its
      entries rank at retrieval time. Filing them with the date-discarded junk at
      year 1 read as fair and was not: a busy dated feed sharing the cap kept
      every slot on every check, so a dateless archive feed the user configured
      delivered nothing, ever. Retrieval time costs the cap once — those entries
      are stored and deduplicated on the check that ingests them — where year 1
      cost it permanently.
    """
    moment = now or datetime.now(UTC)
    for entry in entries:
        declared = entry.published
        entry.published = normalize_published(declared, now=moment)
        entry.updated = normalize_published(entry.updated, now=moment)
        if entry.published is not None:
            entry.rank_at = entry.published
        else:
            entry.rank_at = _UNDATED if declared is not None else None

    # Forward: the newest dated entry seen so far in this feed. Backward: the
    # first one that follows, for entries listed above every dated entry. Between
    # them the two passes reach every undated entry of a feed that has any dated
    # entry at all, so the backward default is only ever taken by a feed with none.
    nearest: dict[str, datetime] = {}
    for entry in entries:
        if entry.published is not None:
            nearest[entry.source_feed] = entry.published
        elif entry.rank_at is None:
            entry.rank_at = nearest.get(entry.source_feed)
    nearest.clear()
    for entry in reversed(entries):
        if entry.published is not None:
            nearest[entry.source_feed] = entry.published
        elif entry.rank_at is None:
            entry.rank_at = nearest.get(entry.source_feed, moment)


def ranking_date(entry: FeedEntry) -> datetime:
    """The timestamp the article cap ranks one candidate by.

    Falls back to the entry's own date for callers that build entries directly
    without running them through the pipeline's normalization.
    """
    return entry.rank_at or as_utc(entry.published) or _UNDATED


def _is_tracking_param(name: str) -> bool:
    key = name.lower()
    return key.startswith("utm_") or key in _TRACKING_PARAMS


def canonical_url(url: str) -> str:
    """The comparable form of an article URL.

    Case is folded only where the URL grammar says it is insignificant — the
    scheme and the host — because a path or query IS case-sensitive on many
    publishers, and folding it made ``/A`` and ``/a`` the same article (AUG-183).
    Beyond that: userinfo and default ports are dropped, the fragment is dropped
    (it never reaches the server), and click-tracking parameters are removed so
    the same story shared through two campaigns is one story (AUG-180).

    A URL too malformed to parse is returned stripped, so it still compares
    equal to itself.
    """
    try:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        port = parsed.port
    except ValueError:  # malformed netloc (bad port, unbalanced IPv6 brackets)
        return url.strip()
    if not host:
        return url.strip()
    scheme = parsed.scheme.lower()
    netloc = host.rstrip(".")
    if port is not None and port != _DEFAULT_PORTS.get(scheme):
        netloc = f"{netloc}:{port}"
    query = urlencode([(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if not _is_tracking_param(k)])
    return urlunparse((scheme, netloc, parsed.path, parsed.params, query, ""))


def _identity_digest(*parts: str) -> str:
    """Hash a fixed field list so no two different field sets serialize alike.

    Each field is length-prefixed rather than joined by a delimiter: with a plain
    ``|`` join, a title containing a pipe could produce the same string as a
    different URL/title pair (AUG-183).
    """
    payload = "\n".join(f"{len(part)}:{part}" for part in parts)
    return hashlib.sha256(payload.encode()).hexdigest()


def body_digest(text: str | None) -> str:
    """The comparable form of an article body, or ``""`` when there is none.

    Whitespace-collapsed before hashing, so a reflowed copy of one body is that
    body. This is what decides whether a claimed revision is a real one: the
    source's word for it cannot be, because an ``updated`` stamp that moves on
    every poll says the same thing as one that moved because the story changed.
    """
    collapsed = " ".join((text or "").split())
    return hashlib.sha256(collapsed.encode()).hexdigest() if collapsed else ""


def revision_marker(entry: FeedEntry) -> str:
    """What distinguishes this representation of a story from an earlier one.

    Empty unless the source itself said the article changed: an ``updated`` stamp
    that differs from ``published``, or prefetched full text (Exa) whose digest
    moved. The entry summary is deliberately NOT in here — aggregator summaries
    carry related-coverage lists and blurbs that churn on their own, and every
    churn would cost a content fetch, a row and an LLM analysis for an article
    nobody revised.

    This marker decides only whether an entry is worth LOOKING at again. Whether
    it is worth STORING is settled after its body arrives, by comparing that body
    with the one the topic already holds — otherwise a source that moves the
    stamp on every poll mints a new identity every check and the article is
    stored, and analysed, forever.
    """
    parts: list[str] = []
    revised = as_utc(entry.updated)
    if revised is not None and revised != as_utc(entry.published):
        parts.append(revised.isoformat())
    text = body_digest(entry.content)
    if text:
        parts.append(text)
    return "\x1f".join(parts)


def article_identity(entry: FeedEntry) -> str:
    """The dedup key for one article representation — the single definition.

    Every source path keys off this: what is stored in ``articles.content_hash``,
    what same-topic dedup skips on, and what cross-topic content reuse matches.

    Identity is the story it is (``story_identity``) AND the revision the source is
    currently serving. Keying on the story alone meant a correction, retraction or
    expansion published at the same URL under the same headline was indistinguishable
    from the copy already stored, so it was skipped before anything could read it and
    the knowledge state kept the superseded facts (AUG-320). With the revision in the
    key, an unchanged article still deduplicates silently and only a changed one
    reaches novelty analysis.

    Stored rows keep the key they were written with, so changing this recipe
    breaks dedup: every article already held comes back as new.
    """
    return _identity_digest(canonical_url(entry.url), entry.title.casefold(), revision_marker(entry))


def story_identity(entry: FeedEntry) -> str:
    """Which article this is, regardless of which revision of it.

    The coarser half of the pair: two entries share a story when they name the
    same canonical URL under the same headline, whatever wrapper, tracking
    parameters or provider they arrived through.
    """
    return compute_article_hash(entry.url, entry.title)


def compute_article_hash(url: str, title: str) -> str:
    """``story_identity`` for callers holding only a URL and a title.

    Same serialization, no revision marker — one recipe, not a second one.
    """
    return _identity_digest(canonical_url(url), title.casefold(), "")


PUBLISHER_SUFFIX_SEPARATOR = " - "
"""How an aggregator joins the publisher's name onto a syndicated headline."""


def stored_story_keys(url: str, title: str) -> tuple[str, ...]:
    """Every story key a row already in the database should answer to.

    The strict key, plus a tolerant one with a trailing ``" - X"`` segment
    removed when the title carries one. Rows written before headline stripping
    arrived hold ``"Headline - BBC News"`` while the same feed item now parses as
    ``"Headline"``, and the story key includes the title — so without the tolerant
    key every AUTO topic's stored window stopped matching on upgrade and its whole
    current set of stories was re-fetched, re-analysed and stored a second time.

    Tolerance is one-directional and applies only to what is already stored, so
    an incoming entry is still keyed on exactly the title it arrived with. A
    headline that merely contains a dash gains a second key against its own URL,
    which costs nothing beyond a wider match on that one URL.
    """
    strict = compute_article_hash(url, title)
    head, separator, _ = title.rpartition(PUBLISHER_SUFFIX_SEPARATOR)
    stripped = head.strip() if separator else ""
    if not stripped:
        return (strict,)
    return (strict, compute_article_hash(url, stripped))


def _representation_rank(entry: FeedEntry) -> tuple[datetime, int]:
    """Sort key deciding which of two entries for one URL is the better copy."""
    stamps = [s for s in (as_utc(entry.updated), as_utc(entry.published)) if s is not None]
    return (max(stamps) if stamps else _UNDATED, 1 if (entry.content or entry.summary).strip() else 0)


def collapse_duplicate_entries(entries: list[FeedEntry]) -> list[FeedEntry]:
    """One entry per story, keeping the best copy, in first-seen order.

    Repeats reach the pipeline routinely — two configured feeds carrying one
    story, an aggregator listing it twice. Left in, they occupy the bounded
    article slots that unique stories needed and pay for the same content fetch
    twice (AUG-179).

    The merge key is ``story_identity``, the same key dedup uses, and not the URL
    alone. A publisher republishing a correction at the story's own URL under a
    new headline is two stories to everything downstream, so keying the merge on
    the URL discarded one of them here — before dedup, extraction or analysis
    could see it — and which one survived was decided by feed order (AUG-322).

    Among copies that really are one story, the survivor is decided by the
    entries themselves — newest revision first, then the one that actually
    carries text — never by which feed was configured first.
    """
    best: dict[str, FeedEntry] = {}
    for entry in entries:
        key = story_identity(entry)
        current = best.get(key)
        # dict keeps the first insertion's position when a value is replaced,
        # so the surviving copy stays where the story first appeared.
        if current is None or _representation_rank(entry) > _representation_rank(current):
            best[key] = entry
    return list(best.values())


@dataclass(frozen=True)
class FeedFetchResult:
    """What one feed URL gave us: its entries and how the fetch went.

    Returned instead of ``(entries, ok)`` so callers stop re-deriving the outcome
    from ``len(entries)`` — the inference that made an unchanged feed look like an
    empty one (AUG-172) and an empty one look like nothing at all (AUG-173).
    """

    entries: list[FeedEntry] = field(default_factory=list)
    status: FetchStatus = FetchStatus.EMPTY
    not_a_feed: bool = False
    """The source answered with a document that is not RSS or Atom, a web page
    typically. Tells a wrong address apart from a feed that is down or broken."""


@dataclass(frozen=True)
class SourceIdentity:
    """Which source answered, and what the pipeline must do with its entries.

    ``needs_url_resolution`` is the one capability the pipeline branches on: only
    Google News hands back opaque redirects that need an async resolution pass.
    """

    name: str
    needs_url_resolution: bool = False


@dataclass
class FeedResponse:
    """Result of fetching feeds for a topic.

    Wraps the parsed entries with metadata about which provider was
    used, so downstream code can make provider-specific decisions
    (e.g. Google News URL resolution) without importing provider classes.

    ``feeds_total`` / ``feeds_failed`` expose per-fetch health so the check
    pipeline can distinguish a healthy partial yield from a degraded check where
    some sources silently dropped out (OVH-130). For AUTO mode a single provider
    is fetched (with at most one cascade), so the counts reflect that attempt;
    for MANUAL mode they count the topic's explicit feed URLs; HYBRID sums both.
    """

    entries: list[FeedEntry] = field(default_factory=list)
    provider_name: str | None = None
    needs_url_resolution: bool = False
    feeds_total: int = 0
    feeds_failed: int = 0
    feeds_skipped: int = 0
    """MANUAL mode: feeds skipped this cycle because they are in a backoff window
    (persistently failing). For MANUAL mode ``feeds_total`` counts feeds ATTEMPTED
    (skipped feeds are excluded and surface here), so a backed-off feed is never
    miscounted as a partial failure."""

    @classmethod
    def from_source(
        cls,
        identity: SourceIdentity,
        *,
        entries: list[FeedEntry] | None = None,
        feeds_total: int = 0,
        feeds_failed: int = 0,
        feeds_skipped: int = 0,
        needs_url_resolution: bool | None = None,
    ) -> FeedResponse:
        """Build a response stamped with the identity and capabilities of its source.

        ``needs_url_resolution`` defaults to the source's own capability; a
        response with no entries overrides it to False, since there is nothing
        left to resolve.
        """
        return cls(
            entries=entries if entries is not None else [],
            provider_name=identity.name,
            needs_url_resolution=(
                identity.needs_url_resolution if needs_url_resolution is None else needs_url_resolution
            ),
            feeds_total=feeds_total,
            feeds_failed=feeds_failed,
            feeds_skipped=feeds_skipped,
        )


@dataclass(frozen=True)
class SourceRequest:
    """Everything a source fetcher needs for one attempt, besides the topic.

    One request object per logical fetch keeps every source's signature identical,
    which is what lets the registry dispatch without knowing who it is calling.
    Fields a given source does not use are simply ignored by it.
    """

    timeout: float
    deadline: Deadline = field(default_factory=Deadline.after)
    max_attempts: int = 2
    max_results: int = 10
    health_callback: FeedHealthCallback | None = None
    feed_state_loader: FeedStateLoader | None = None
    validator_loader: ValidatorLoader | None = None
    backoff_base_minutes: int = BACKOFF_BASE_MINUTES
    backoff_cap_hours: int = BACKOFF_CAP_HOURS
    exa_settings: ExaSettings | None = None
    router: ProviderRouter | None = None


SourceFetcher = Callable[[Topic, SourceRequest], Awaitable[FeedResponse]]

_SOURCES: dict[FeedMode, SourceFetcher] = {}


def register_source(mode: FeedMode, fetcher: SourceFetcher) -> None:
    """Bind a feed mode to the coroutine that fetches it (called at import)."""
    _SOURCES[mode] = fetcher


async def fetch_feeds_for_topic(
    topic: Topic,
    timeout: float = 15.0,
    max_attempts: int = 2,
    health_callback: FeedHealthCallback | None = None,
    router: ProviderRouter | None = None,
    feed_state_loader: FeedStateLoader | None = None,
    validator_loader: ValidatorLoader | None = None,
    backoff_base_minutes: int = BACKOFF_BASE_MINUTES,
    backoff_cap_hours: int = BACKOFF_CAP_HOURS,
    exa_settings: ExaSettings | None = None,
    max_results: int = 10,
    deadline: Deadline | None = None,
) -> FeedResponse:
    """Fetch all entries for a topic from whichever source its feed mode names.

    For AUTO mode: uses the router to select a provider, with within-cycle
    fallback (max 1 retry with the next provider). For MANUAL mode: fetches all
    explicit feed URLs concurrently, skipping any in a backoff window. HYBRID mode
    does both at once. For EXA
    mode: queries the Exa search API (``exa_settings`` required; ``max_results``
    bounds the paid result count).

    ``feed_state_loader`` supplies the stored ``FeedHealth`` per URL, used to skip
    backed-off feeds (the topic's own feeds only; AUTO provider backoff is owned by
    ``ProviderRouter``). ``validator_loader`` supplies this topic's conditional-GET
    validators per URL (both RSS modes); without one every request is unconditional.

    ``deadline`` bounds the whole attempt. Callers that own a larger unit of work
    (a topic check) pass theirs so the budget spans it; otherwise a fresh one is
    started here, because an unbounded source attempt is never wanted.
    """
    request = SourceRequest(
        timeout=timeout,
        deadline=deadline if deadline is not None else Deadline.after(),
        max_attempts=max_attempts,
        max_results=max_results,
        health_callback=health_callback,
        feed_state_loader=feed_state_loader,
        validator_loader=validator_loader,
        backoff_base_minutes=backoff_base_minutes,
        backoff_cap_hours=backoff_cap_hours,
        exa_settings=exa_settings,
        router=router,
    )
    return await _SOURCES[topic.feed_mode](topic, request)
