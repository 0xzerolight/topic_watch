"""LLM wrapper for novelty detection and knowledge state generation.

Uses Instructor + LiteLLM for structured output with automatic
validation retry. All LLM calls go through this module.
"""

import asyncio
import contextlib
import json
import logging
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, TypeVar, cast

import httpx
import instructor
import litellm
from instructor import Mode
from instructor.core import AsyncValidationError as InstructorAsyncValidationError
from instructor.core import InstructorRetryException
from instructor.core import ResponseParsingError as InstructorResponseParsingError
from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError
from pydantic.json_schema import SkipJsonSchema
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt

from app.analysis.citations import strip_index_citations, strip_reliability_notes
from app.analysis.prompts import (
    _PROMPT_ARTICLE_MAX_CHARS,
    _STUB_CONTENT_MIN_CHARS,
    build_knowledge_compress_messages,
    build_knowledge_init_messages,
    build_knowledge_update_messages,
    build_novelty_messages,
)
from app.analysis.restatement import (
    _has_shared_run as _has_shared_run,
)

# Back-compat re-exports: the restatement-filter algorithm moved to
# app/analysis/restatement.py (OVH-178); keep these importable from here.
from app.analysis.restatement import (
    _is_restatement as _is_restatement,
)
from app.analysis.restatement import (
    _normalize_for_match as _normalize_for_match,
)
from app.analysis.restatement import (
    filter_restated_key_facts,
)
from app.config import Settings
from app.models import Article, Topic
from app.url_validation import validate_outbound_url

logger = logging.getLogger(__name__)

# Credential-bearing LLM traffic must not follow redirects (AUG-334). LiteLLM and
# the OpenAI SDK both build clients with follow_redirects=True, and while httpx
# strips Authorization cross-origin it preserves Anthropic's x-api-key — a 307/308
# therefore carried the provider key, the method and the whole prompt body to
# another origin, bypassing every per-hop check the rest of the app applies.
# ``litellm.aclient_session`` is LiteLLM's supported hook for supplying the async
# client, so an unexpected redirect surfaces as an endpoint error instead.
# Coverage note: it is honoured by the OpenAI-compatible path (which is where a
# custom base_url is used); LiteLLM's provider-native handlers build their own
# client and expose no override in the pinned version.
_LLM_SESSION_TIMEOUT = 600.0
litellm.aclient_session = httpx.AsyncClient(
    follow_redirects=False,
    timeout=httpx.Timeout(_LLM_SESSION_TIMEOUT),
)


# --- Token usage ---


@dataclass(frozen=True)
class TokenUsage:
    """Per-call LLM token consumption, extracted from the raw completion.

    Both fields default to 0 when usage is unavailable (some providers omit it,
    or the call short-circuited to a safe default before any LLM round-trip).
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0


def _extract_usage(completion: Any) -> TokenUsage:
    """Pull prompt/completion token counts off a raw litellm completion.

    Returns ``TokenUsage(0, 0)`` if the completion has no usable usage block
    (missing attribute, None, or non-integer values) so callers never crash on
    provider-specific shapes.
    """
    return _token_usage(getattr(completion, "usage", None))


def _token_usage(usage: Any) -> TokenUsage:
    """Token counts off a usage block, whatever shape the provider gave it."""
    if usage is None:
        return TokenUsage()

    def _coerce(value: Any) -> int:
        try:
            return int(value) if value is not None else 0
        except (TypeError, ValueError):
            return 0

    # litellm.Usage supports both attribute and mapping access depending on provider.
    prompt = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    if prompt is None and isinstance(usage, dict):
        prompt = usage.get("prompt_tokens")
    if completion_tokens is None and isinstance(usage, dict):
        completion_tokens = usage.get("completion_tokens")
    return TokenUsage(prompt_tokens=_coerce(prompt), completion_tokens=_coerce(completion_tokens))


# --- Response models (structured output) ---


# Which of the input articles the request actually carried. Populated AFTER the
# call, like the token counts, never by the model: ``_fit_article_prompt`` drops
# trailing articles to fit the context window — on a small-context model that
# fires on every call — and a caller that assumes its whole input was read marks
# articles processed the model never saw. Nothing re-offers those, so they are
# lost (TW-AUD-016).
#
# ``SkipJsonSchema`` keeps it out of the structured-output schema the provider is
# shown, so the live contract and its ``required`` list are unchanged; ``exclude``
# keeps it out of the stored ``llm_response`` blob, so re-parsing an old or new
# blob behaves identically. ``None`` means "not reported" and callers read that as
# "the whole input was used" (``knowledge.reported_article_ids``) — the behaviour
# from before the signal existed.
AnalyzedArticleIds = SkipJsonSchema[list[int] | None]


class NoveltyResponse(BaseModel):
    """The LIVE provider contract for novelty detection — what the model must send.

    Separate from ``NoveltyResult`` (the internal/persisted shape) because the two
    have opposite needs. Here ``relevance`` and ``importance`` carry NO default, so
    they land in the JSON schema's ``required`` list and the provider is asked for
    them up front. ``NoveltyResult``'s defaults are load-bearing downstream —
    ``relevance=0.0`` is below every usable threshold and ``importance=3`` is below
    a threshold of 4 or 5 — so a provider that simply omitted them would silently
    mute a genuine update with nothing in the logs (AUG-159 / TW-AUD-009).

    Requiring them in the SCHEMA is what makes the contract enforceable: under
    ``Mode.JSON`` / strict structured outputs the model follows the schema, so a
    validation re-prompt can actually fix an omission instead of re-asking for
    something the schema said was optional. If the provider never complies,
    ``analyze_articles`` maps the failure through the settled safe-false path with
    ``error`` populated, so the checker records ``analysis_failed``.

    Only fields the MODEL fills live here: token counts and the internal ``error``
    channel belong to ``NoveltyResult`` and are never shown to the provider.
    """

    reasoning: str = Field(default="", description="Brief chain-of-thought: what you compared, why you decided.")
    has_new_info: bool
    # Consumed by the knowledge-update prompt's "New Findings to Incorporate"
    # block, so the model must populate it whenever there is new info (OVH-026).
    summary: str | None = Field(
        default=None,
        description=(
            "A one-to-two sentence neutral summary of the new development. "
            "Required when has_new_info is true; null only when has_new_info is false."
        ),
    )
    key_facts: list[str] = []
    corrects: str | None = Field(
        default=None,
        description=(
            "Null unless the verdict is CORRECTED. Then the OLD fact from the knowledge state that was wrong or "
            "got a different value. Never a line saying that something had not happened yet: that is outdated, "
            "not wrong."
        ),
    )
    # Numbers, not URLs: a small model mangles a long URL it has to copy, and the
    # link was then dropped as unknown. A number also cannot name a page that was
    # not in the batch (OVH-058).
    source_articles: list[int] = Field(
        default=[],
        description="Numbers of the articles that report the new development, as shown in [n] before each title.",
    )
    confidence: float = Field(ge=0.0, le=1.0)
    relevance: float = Field(
        ge=0.0,
        le=1.0,
        description="How relevant the new information is to the topic description (0=off-topic, 1=exactly what user asked)",
    )
    importance: int = Field(
        ge=1,
        le=5,
        description="How significant the new development is for someone monitoring this topic (1=trivial, 5=major)",
    )


class NoveltyResult(BaseModel):
    """Novelty detection as the app carries and STORES it.

    Every scoring field has a default, so an ``llm_response`` blob written before
    that field existed still re-parses — the force-notify handler calls
    ``model_validate_json`` on exactly those blobs. The strict live contract lives
    in ``NoveltyResponse``; ``analyze_articles`` decodes into that and converts.

    ``prompt_tokens`` / ``completion_tokens`` are populated from the raw
    completion's usage after the call (0 when the provider omits usage). On the
    safe-default error path they hold what the rejected attempts consumed.
    """

    reasoning: str = Field(default="", description="Brief chain-of-thought: what you compared, why you decided.")
    has_new_info: bool
    summary: str | None = None
    # The previously stated fact this finding corrects or reverses, None otherwise.
    corrects: str | None = None
    key_facts: list[str] = []
    source_urls: list[str] = []
    confidence: float = Field(ge=0.0, le=1.0)
    # Default (not required) is deliberate: stored blobs predate this field. 0.0
    # is the value the checker's relevance gate reads as "off-topic", which is why
    # the live schema demands the model's own number (AUG-159).
    relevance: float = Field(ge=0.0, le=1.0, default=0.0)
    # Default (not required) is deliberate: stored llm_response blobs predate this
    # field and are re-parsed via model_validate_json in the force-notify handler —
    # a required field would break the Notify re-send button for pre-existing
    # checks. 3 is the neutral midpoint so an old blob doesn't hard-suppress.
    importance: int = Field(ge=1, le=5, default=3)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # See ``AnalyzedArticleIds``. Left None on the fail-safe error path, where the
    # caller treats the whole batch as unfinished anyway.
    analyzed_article_ids: AnalyzedArticleIds = Field(default=None, exclude=True)
    # Set ONLY on the fail-safe error path (LLM call failed). Lets the caller
    # distinguish a genuine analysis failure from a clean "nothing new" result
    # without making analyze_articles raise (settled decision #3). None on
    # every successful call, including a legitimate has_new_info=False — the
    # success path builds the result from ``NoveltyResponse``, which has no such
    # field, so the model cannot populate it.
    error: str | None = None
    # True when ``error`` came from the provider being unreachable or refusing
    # the account (bad key, exhausted quota, rate limit, gateway down), not from
    # this batch. The checker must not count such a failure against the batch's
    # analysis attempts: an outage would otherwise discard unread articles.
    provider_failure: bool = Field(default=False, exclude=True)
    # The provider text behind ``error``, when there was one: a response that
    # failed the live contract is the only place the model's own (possibly
    # POSITIVE) finding still exists, so it is kept for inspection instead of
    # being discarded with the exception.
    raw_response: str | None = None


def _source_urls(numbers: list[int], articles: list[Article]) -> list[str]:
    """URLs of the articles the model cited by their 1-based prompt number.

    A number outside the batch names nothing and is dropped; a repeated article or
    URL is listed once.
    """
    return list(dict.fromkeys(articles[n - 1].url for n in numbers if 1 <= n <= len(articles)))


def _to_novelty_result(response: NoveltyResponse, articles: list[Article]) -> NoveltyResult:
    """Carry a live provider response over into the internal/stored shape.

    ``articles`` is the batch the answered prompt showed, in its order: that is
    what the model's article numbers count.

    Field-by-field rather than a dict splat: ``error`` and ``raw_response`` are
    ours alone, and copying only what the model actually answers is what
    guarantees a successful run can never arrive with ``error`` set (which the
    checker would stamp as ``analysis_failed``).
    """
    return NoveltyResult(
        reasoning=response.reasoning,
        has_new_info=response.has_new_info,
        summary=response.summary,
        corrects=response.corrects if response.has_new_info else None,
        key_facts=list(response.key_facts),
        source_urls=_source_urls(response.source_articles, articles),
        confidence=response.confidence,
        relevance=response.relevance,
        importance=response.importance,
    )


class KnowledgeStateUpdate(BaseModel):
    """LLM response for knowledge state init/update.

    ``prompt_tokens`` / ``completion_tokens`` are populated from the raw
    completion's usage after the call (not filled by the LLM); they default to
    0 when the provider omits usage.
    """

    sufficient_data: bool = Field(
        description=(
            "False ONLY when the articles are entirely off-topic (unrelated to the description) "
            "or establish no current state at all relevant to the description. "
            "A negative or not-yet-occurred current state (e.g. 'X has not returned', "
            "'the ban remains in place') IS sufficient — set this to true in that case."
        )
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="How confident you are in the accuracy of this summary based on source articles."
    )
    updated_summary: str = Field(
        description="The knowledge summary. If sufficient_data is false, explain what information was missing."
    )
    token_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # See ``AnalyzedArticleIds``. Only the init path carries articles, so only
    # ``generate_initial_knowledge`` populates it; the update path leaves it None.
    analyzed_article_ids: AnalyzedArticleIds = Field(default=None, exclude=True)


class CompressedKnowledge(BaseModel):
    """LLM response for knowledge-state compression.

    ``prompt_tokens`` / ``completion_tokens`` are populated from the raw
    completion's usage after the call (not filled by the LLM); they default to
    0 when the provider omits usage. They let the compression round-trip's cost
    flow into the per-check token totals instead of vanishing (OVH-129).
    """

    compressed_summary: str = Field(
        description="The condensed knowledge summary: same facts, less verbosity, within the token budget."
    )
    token_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


# --- Helpers ---

# Structured-output response model, so ``_create_structured`` stays generic while
# each call site keeps its concrete model type (mypy passes without new ignores).
T = TypeVar("T", bound=BaseModel)


def _summarize_exc(exc: BaseException, *, limit: int = 200) -> str:
    """One-line, length-bounded summary of an exception for stored error fields."""
    summary = f"{type(exc).__name__}: {exc}".replace("\n", " ").strip()
    return summary[:limit]


# Parse failures instructor is *supposed* to retry: the model returned something
# that does not fit the response schema, so re-prompting it with the validation
# error genuinely can fix the next attempt. Everything else that can come out of
# a call is a TRANSPORT outcome and belongs to ``_call_with_transport_retry``,
# which is the only layer that waits between attempts (AUG-325). These are the
# same types instructor's own retry loop classifies as re-askable.
_RETRYABLE_PARSE_ERRORS: tuple[type[BaseException], ...] = (
    PydanticValidationError,
    json.JSONDecodeError,
    InstructorAsyncValidationError,
    InstructorResponseParsingError,
)

# HTTP statuses no retry can fix: the identical request fails identically. A 400
# may still MODE-HOP first (see ``_fallback_mode``) — that changes the request,
# which is why it is not simply "permanent" — but it is never re-sent unchanged.
_PERMANENT_STATUS_CODES = frozenset({400, 401, 403, 404, 405, 413, 422})
# Statuses worth re-sending the same request for, after a wait.
_TRANSIENT_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def _instructor_retries(max_retries: int) -> AsyncRetrying:
    """Build instructor's per-call retry policy: validation re-prompts ONLY.

    Instructor's ``max_retries`` governs structured-output *validation* retries
    (re-prompting when the response fails Pydantic validation), and the classifier
    is POSITIVE — only ``_RETRYABLE_PARSE_ERRORS`` are retried here (AUG-325).
    A negative "retry everything except these types" list let transport failures
    into this loop, where they were re-fired ``max_retries`` times with ZERO delay
    and no ``Retry-After`` handling: a throttled provider got hammered (OVH-008), a
    transient 5xx got no backoff, and a permanent error was replayed and then
    buried inside an opaque ``RetryError[...]`` (issue #53). Every provider
    exception now leaves instructor after one attempt, with the real error on
    ``__cause__``, and ``_call_with_transport_retry`` decides its fate.
    """
    return AsyncRetrying(
        stop=stop_after_attempt(max_retries + 1),
        retry=retry_if_exception_type(_RETRYABLE_PARSE_ERRORS),
    )


def _iter_error_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield ``exc`` and every exception reachable from it, once each.

    Instructor's v2 retry stack re-wraps a provider error as
    ``InstructorRetryException``: it stringifies the error into ``args``, may
    record it in ``failed_attempts``, and chains the real one onto ``__cause__``.
    Callers therefore have to look past the wrapper to classify what happened —
    all three places are walked here (cycle-guarded) so each classifier below is
    a one-line filter over this iterator.
    """
    seen: set[int] = set()
    queue: list[BaseException] = [exc]
    while queue:
        cur = queue.pop(0)
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        yield cur
        if isinstance(cur, InstructorRetryException):
            queue.extend(arg for arg in cur.args if isinstance(arg, BaseException))
            for attempt in cur.failed_attempts or []:
                attempt_exc = getattr(attempt, "exception", None)
                if isinstance(attempt_exc, BaseException):
                    queue.append(attempt_exc)
        for nxt in (cur.__cause__, cur.__context__):
            if nxt is not None:
                queue.append(nxt)


# Cap on the salvaged provider text stored alongside ``error``. It goes into the
# check's ``llm_response`` blob, which the dashboard reads per row, so a runaway
# completion cannot bloat the row it is attached to.
_RAW_RESPONSE_MAX_CHARS = 4000


def _completion_text(completion: Any) -> str:
    """Best-effort message text of a raw completion: content, else tool arguments.

    Every access is defensive: this runs on an error path, over whatever shape a
    provider or gateway happened to return, and must not raise there.
    """
    for choice in getattr(completion, "choices", None) or []:
        message = getattr(choice, "message", None)
        if message is None:
            continue
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()
        for call in getattr(message, "tool_calls", None) or []:
            arguments = getattr(getattr(call, "function", None), "arguments", None)
            if isinstance(arguments, str) and arguments.strip():
                return arguments.strip()
    return ""


def _salvage_raw_response(exc: BaseException) -> str | None:
    """The provider text behind a failed structured-output call, if any.

    Instructor keeps the final unsuccessful completion on
    ``InstructorRetryException.last_completion``. When the live contract is what
    rejected it, that completion holds the model's own finding — possibly a
    POSITIVE one — and dropping it with the exception leaves no copy anywhere
    (the analysis returns the safe default). Returns None for transport failures,
    where there is no response to keep.
    """
    for candidate in _iter_error_chain(exc):
        text = _completion_text(getattr(candidate, "last_completion", None))
        if text:
            return text[:_RAW_RESPONSE_MAX_CHARS]
    return None


def _failed_call_usage(exc: BaseException) -> TokenUsage:
    """Tokens a failed structured-output call consumed, zero when none are known.

    A response the live contract rejects was still billed, once per re-prompt.
    Instructor sums those attempts on ``InstructorRetryException.total_usage``.
    """
    chain = list(_iter_error_chain(exc))
    for candidate in chain:
        if isinstance(candidate, InstructorRetryException):
            return _token_usage(candidate.total_usage)
    # A reply cut off at the output limit is raised without the retry wrapper, and
    # carries the billed completion itself.
    for candidate in chain:
        completion = getattr(candidate, "last_completion", None)
        if completion is not None:
            return _extract_usage(completion)
    return TokenUsage()


def _unwrap_rate_limit(exc: BaseException) -> litellm.RateLimitError | None:
    """Return the underlying ``RateLimitError`` if ``exc`` represents a 429."""
    return next((e for e in _iter_error_chain(exc) if isinstance(e, litellm.RateLimitError)), None)


def _status_code(exc: BaseException) -> int | None:
    """HTTP status carried by ``exc`` or anything in its chain, else None.

    Classification is by STATUS, not by exception type: a gateway or adapter that
    raises a generic ``litellm.APIError(status_code=400)`` instead of the specific
    ``BadRequestError`` subclass described the same permanent failure, and used to
    be treated as retryable purely because of its Python type (AUG-325).
    """
    for candidate in _iter_error_chain(exc):
        code = getattr(candidate, "status_code", None)
        if isinstance(code, int):
            return code
        if isinstance(code, str) and code.isdigit():
            return int(code)
    return None


def _unwrap_bad_request(exc: BaseException) -> BaseException | None:
    """Return the 400 in ``exc``'s chain, else None.

    A bare 400 is returned as-is; otherwise the wrapper chain is walked, because
    instructor re-wraps an unretried 400 as ``InstructorRetryException`` with the
    real error on ``__cause__`` — a bare 400 never propagates from
    ``create_with_completion``. Returns ``None`` for anything that is not a 400
    (e.g. a rate-limit wrapper), so those keep flowing untouched to their own
    handler.
    """
    return next(
        (e for e in _iter_error_chain(exc) if isinstance(e, litellm.BadRequestError) or _has_status(e, 400)),
        None,
    )


def _has_status(exc: BaseException, code: int) -> bool:
    status = getattr(exc, "status_code", None)
    return status == code or (isinstance(status, str) and status.isdigit() and int(status) == code)


def _is_transient(exc: BaseException) -> bool:
    """True when re-sending the SAME request after a wait could plausibly work.

    Transient: 429/408/5xx and network-level failures (no response at all).
    Permanent: every other classified status, and anything unclassifiable — an
    unknown failure is not replayed, so a bug in this module cannot turn one
    check into a retry storm.
    """
    if any(isinstance(e, litellm.APIConnectionError | litellm.Timeout) for e in _iter_error_chain(exc)):
        return True
    status = _status_code(exc)
    if status is None:
        return False
    return status in _TRANSIENT_STATUS_CODES or (status >= 500 and status not in _PERMANENT_STATUS_CODES)


# Statuses that say the provider was down or refused the account, whatever the
# prompt held. 500 and 403 are left out: both are also how a provider answers one
# particular prompt (a crash on its content, a policy refusal), and an uncounted
# failure is retried, and billed, on every check until it clears.
_PROVIDER_FAILURE_STATUS_CODES = frozenset({401, 402, 404, 429, 502, 503})

# Anthropic answers an exhausted spend limit or credit balance with a plain 400,
# the status of a bad request, so only the wording tells the two apart.
_SPEND_LIMIT_PHRASES = ("usage limits", "credit balance is too low")
# Anthropic's "Overloaded" is a 529, which LiteLLM passes on as a 500. Its error
# type is the only thing that tells it from a crash on one particular prompt.
_OVERLOADED_PHRASE = "overloaded_error"


def is_provider_failure(exc: BaseException) -> bool:
    """True when ``exc`` is an outage or an account problem, not this request's fault.

    The checker does not count such a failure against the batch's analysis
    attempts. A timeout is excluded even though it is a connection error by type:
    a batch the model is always too slow to answer times out on every check, and
    never counting it would bill for that batch forever.
    """
    chain = list(_iter_error_chain(exc))
    # The transport's own timeout too: LiteLLM reports some of them as a plain
    # connection error with the httpx one as its cause.
    if any(isinstance(e, litellm.Timeout | httpx.TimeoutException) for e in chain):
        return False
    # By the transport's own error, not LiteLLM's type. A refused connection is an
    # ``InternalServerError`` for Anthropic and OpenAI and a plain ``APIError`` for
    # OpenRouter, while ``APIConnectionError`` is also what LiteLLM calls its own
    # crash on a reply it could not read, which one batch can cause every time.
    if any(isinstance(e, httpx.TransportError) for e in chain):
        return True
    if any(_has_status(e, 400) and any(p in str(e).lower() for p in _SPEND_LIMIT_PHRASES) for e in chain):
        return True
    status = _status_code(exc)
    if status is not None and status >= 500 and any(_OVERLOADED_PHRASE in str(e).lower() for e in chain):
        return True
    return status in _PROVIDER_FAILURE_STATUS_CODES


# Ordered structured-output fallback chain. TOOLS sends a forced named
# ``tool_choice`` (rejected by e.g. DeepSeek thinking mode); JSON sends
# ``response_format={"type":"json_object"}``; MD_JSON uses plain prompting +
# markdown-JSON parsing and needs no special provider support — the guaranteed
# terminal (absent from the map, so ``_fallback_mode`` returns None there).
_MODE_FALLBACK: dict[instructor.Mode, instructor.Mode] = {Mode.TOOLS: Mode.JSON, Mode.JSON: Mode.MD_JSON}


def _fallback_mode(mode: instructor.Mode, exc: BaseException) -> instructor.Mode | None:
    """Next structured-output mode to try after ``exc``, or ``None`` to give up.

    The criterion is STRUCTURAL: fall back only on a 400 a mode switch could
    plausibly fix (e.g. a forced ``tool_choice`` rejection), never on a
    mode-INVARIANT error — one caused by a request property that
    ``_create_structured`` sends identically in every mode, so switching cannot
    change the outcome. Two invariants are excluded:

    - ``ContextWindowExceededError``: prompt size is the same in every mode.
    - a ``max_tokens`` 400: ``_bounded_max_tokens`` passes the same ceiling in all
      three modes, so this guard is about that mode-invariance, NOT about trusting
      provider phrasing in general — every other 400 falls back by design, so
      MD_JSON stays the terminal no matter how an unknown gateway words its
      rejection.

    Anything that is not an unwrapped 400 (e.g. a 429 wrapper) returns ``None`` so
    it propagates to its own handler untouched. A 400 is recognized by STATUS as
    well as by type, so a gateway raising a generic ``APIError(status_code=400)``
    for a rejected structured-output mode still mode-hops instead of being
    replayed in the same mode (AUG-325).
    """
    bad_request = _unwrap_bad_request(exc)
    if bad_request is None or isinstance(bad_request, litellm.ContextWindowExceededError):
        return None
    if "max_tokens" in str(bad_request).lower():
        return None
    return _MODE_FALLBACK.get(mode)


def _rejects_temperature(exc: BaseException) -> bool:
    """True for a 400 that names ``temperature`` (LiteLLM's own check included).

    Reasoning models accept only their default. The parameter is sent in every
    mode, so this has to be settled before ``_fallback_mode`` spends the chain on
    it and the error reads as "structured output not supported".
    """
    bad_request = _unwrap_bad_request(exc)
    return bad_request is not None and "temperature" in str(bad_request).lower()


# One instructor client per structured-output mode. The mode is baked into the
# client at ``from_litellm`` time (it decides tool_choice vs response_format vs
# markdown prompting), so the TOOLS -> JSON -> MD_JSON fallback needs a distinct
# client per mode. Each wraps the stateless ``litellm.acompletion`` (model, key,
# base_url passed per call), so one cached client per mode is reused across calls.
_clients: dict[instructor.Mode, instructor.AsyncInstructor] = {}


def _get_client(settings: Settings, mode: instructor.Mode = instructor.Mode.TOOLS) -> instructor.AsyncInstructor:
    """Return a cached async instructor-patched litellm client for ``mode``.

    Built lazily per mode and memoized in ``_clients``. ``settings`` is accepted
    for call-site symmetry and to keep ``_get_client`` the patch seam used by
    single-mode tests. Default ``Mode.TOOLS`` matches instructor's own default.
    """
    if mode not in _clients:
        _clients[mode] = cast(instructor.AsyncInstructor, instructor.from_litellm(litellm.acompletion, mode=mode))
    return _clients[mode]


def _effective_base_url(settings: Settings) -> str | None:
    """Return the configured LLM base_url, or None when unset.

    An explicitly-set base_url is honored for every provider (OVH-104 reversal):
    it points litellm at an OpenAI-compatible gateway (e.g. OpenCode Go), a
    LiteLLM proxy, or a self-hosted server (Ollama). Kept as a thin seam so the
    four call sites and their tests have one place to patch.
    """
    return settings.llm.base_url or None


# Base URLs already checked in this process. The endpoint is operator-chosen
# configuration, not per-request input, so re-resolving it on every LLM call
# would buy a blocking DNS lookup per analysis for no added protection; the
# check re-runs when the value changes (a Settings save) or the process restarts.
_validated_base_urls: set[str] = set()


async def _validate_llm_endpoint(settings: Settings) -> None:
    """Refuse to send the API key and prompt to an unvetted endpoint (AUG-333).

    ``LLMSettings.base_url`` accepts any string and is honoured for every provider
    (OVH-104 reversal), so before this gate a cloud model could be pointed at
    cleartext HTTP or an unrelated authority and it would receive the key and the
    full prompt. HTTPS is required for public endpoints; local/LAN endpoints stay
    reachable over plain HTTP because that is the documented Ollama and
    OpenAI-compatible-gateway setup.

    Raises ``ValueError``. ``analyze_articles`` maps that to its settled safe
    result; the knowledge paths propagate it, matching their contracts.
    """
    base_url = _effective_base_url(settings)
    if base_url is None or base_url in _validated_base_urls:
        return
    await asyncio.to_thread(
        validate_outbound_url,
        base_url,
        purpose="The LLM base URL",
        allow_private=True,
        require_https=True,
    )
    _validated_base_urls.add(base_url)


# Internal output-token ceiling. When a call omits ``max_tokens``, litellm's
# Anthropic path injects the model's FULL max output (64000 for claude-haiku-4-5),
# which Anthropic rejects for non-streaming requests — the underlying issue #53
# 400. Capping output well below that avoids it and bounds cost/latency. Not a user
# setting: it's a safety bound, and the structured outputs here are small. 8192 is
# comfortably above the default knowledge-summary budget (2000) yet safely below
# any provider's non-streaming ceiling.
_OUTPUT_TOKEN_CAP = 8192


def _bounded_max_tokens(settings: Settings, window: int | None = None) -> int:
    """Explicit ``max_tokens`` for LLM calls: a hard, per-model output ceiling.

    Returns ``_OUTPUT_TOKEN_CAP``, clamped down to the model's own max output so a
    model whose ceiling is below the cap (e.g. 4096-output models) is not
    over-asked — a flat 8192 would 400 there. This is a HARD ceiling: it never
    rises above ``_OUTPUT_TOKEN_CAP`` even for a large ``knowledge_state_max_tokens``.
    Letting it exceed the cap would re-expose issue #53 (an oversized non-streaming
    ``max_tokens`` rejected with a 400) for the exact 64k-output Anthropic models
    where the bug originated. A summary budget above the cap is therefore bounded
    to the cap; ``knowledge_state_max_tokens`` remains the *prompt* budget the model
    is told to stay under, which is the effective control for summary length.

    ``litellm.get_max_tokens`` returns max *output* tokens (not the context
    window) and RAISES for unmapped/gateway model strings; the ``or`` handles its
    ``None`` return and the ``except`` handles the raise — either way we fall back
    to the cap rather than crashing every call for gateway users.

    When the context ``window`` is known the ceiling is also held to a third of it.
    Prompt and output share the window, so the flat cap on an 8k model reserved all
    of it and left the prompt no budget to be fitted to.
    """
    try:
        model_max = litellm.get_max_tokens(settings.llm.model) or _OUTPUT_TOKEN_CAP
    except Exception:
        model_max = _OUTPUT_TOKEN_CAP
    ceiling = min(_OUTPUT_TOKEN_CAP, model_max)
    return ceiling if window is None else min(ceiling, max(window // 3, 1))


# Models whose tokenizer has already failed once. The char/4 fallback diverges
# from a real model tokenizer (OVH-136), so budget decisions made on it run on a
# wrong unit; surface that as a WARNING. Cached per model so a broken tokenizer
# does not flood the log with one line per count_tokens call — the operator sees
# the divergence once per model and can correct the model id / tokenizer asset.
_token_fallback_warned: set[str] = set()


def count_tokens(text: str, model: str) -> int:
    """Count tokens using litellm's model-aware tokenizer.

    Falls back to ``len(text) // 4`` if the tokenizer fails. Because that
    char-based estimate systematically diverges from the model tokenizer
    (non-English/structured text especially), the first fallback for a given
    model is logged at WARNING so budget enforcement running on the wrong unit is
    observable (OVH-136); subsequent fallbacks for the same model stay quiet.
    """
    try:
        return litellm.token_counter(model=model, text=text)  # type: ignore[no-any-return]
    except Exception:
        if model not in _token_fallback_warned:
            _token_fallback_warned.add(model)
            logger.warning(
                "Token counting failed for model %s; using char/4 fallback — token-budget "
                "decisions for this model are approximate until the tokenizer is available",
                model,
                exc_info=True,
            )
        else:
            logger.debug("Token counting failed for model %s, using fallback", model)
        return len(text) // 4


# Bounds on the transport backoff (AUG-160). Uncapped ``base_delay *
# multiplier**attempt`` reached 98,415s on the tenth sleep at the supported
# maximum ``llm_max_retries=10`` — one throttled check held the scheduler's
# single job instance for ~41 hours, skipping every later minute tick. Both are
# module constants, not settings: they are liveness bounds on a shared runtime,
# not a per-deployment preference.
#
# The total budget is the load-bearing one — it is what makes the worst case
# finite regardless of ``llm_max_retries`` — and 120s sits well under
# ``interval.MIN_INTERVAL_MINUTES`` (10 minutes), so even the shortest check
# interval cannot be overrun by backoff alone.
_RETRY_MAX_DELAY_SECONDS = 60.0
_RETRY_TOTAL_BUDGET_SECONDS = 120.0
# Jitter spreads the retries of concurrently-checked topics that hit the same
# provider limit in the same tick, so they do not re-fire in lockstep.
_RETRY_JITTER_FRACTION = 0.25


def _backoff_delay(attempt: int, base_delay: float, backoff_multiplier: float) -> float:
    """Capped exponential delay with bounded upward jitter."""
    delay = min(base_delay * (backoff_multiplier**attempt), _RETRY_MAX_DELAY_SECONDS)
    # Not a security decision — retry spacing only (hence the S311 exemption).
    return delay + random.uniform(0, delay * _RETRY_JITTER_FRACTION)  # noqa: S311


# --- Aggregate input budget (TW-AUD-016) ---
#
# Article bodies are capped per item and the knowledge state has its own token
# budget, but nothing bounded the SUM: knowledge + N articles + schema overhead +
# requested output all land in one request. With supported settings that request
# can exceed the model's context window, and the failure is not a retryable one —
# every check safe-fails and every knowledge operation raises, permanently, until
# a human changes the configuration. So the budget is enforced where the request is
# actually assembled, on real tokenizer counts, and the prompt builders stay pure.

# Headroom for what we do not tokenize ourselves: the JSON schema / tool block
# instructor injects into the request, plus per-message envelope overhead and
# tokenizer divergence on the fallback path.
_SCHEMA_TOKEN_RESERVE = 1024
# Per-message envelope tokens (role, delimiters) in the chat format.
_MESSAGE_OVERHEAD_TOKENS = 4
# Article-body caps tried in order when the assembled request is over budget.
_ARTICLE_CHAR_LADDER = (_PROMPT_ARTICLE_MAX_CHARS, 750, 375, _STUB_CONTENT_MIN_CHARS)


def _count_messages(messages: list[dict[str, Any]], model: str) -> int:
    """Token count of an assembled chat request."""
    return sum(count_tokens(str(m.get("content", "")), model) + _MESSAGE_OVERHEAD_TOKENS for m in messages)


# Ollama serves a model with the context its SERVER is set to, not the model's
# trained window: 4096 tokens on a machine without a large GPU unless
# OLLAMA_CONTEXT_LENGTH says otherwise, and it silently drops the start of a longer
# prompt. The budget was computed against the trained window (32k-128k), so a 5-6k
# token initialization prompt lost its instructions and came back without a tool
# call. A request can name its window (``num_ctx``), so an Ollama request names the
# one its prompt was fitted to. It is a fixed size rather than each request's own
# need because Ollama reloads the model whenever ``num_ctx`` changes, and not the
# trained window because the KV cache is allocated for the whole window: gigabytes
# at 128k on the small machines local models run on. 16k leaves almost 10k prompt
# tokens after the reserved output (a third of the window, 5461) and schema, enough
# for a check at the default settings; a model trained on less gets its own window, the size Ollama would clamp to.
_OLLAMA_CONTEXT_TOKENS = 16384
_OLLAMA_PROVIDERS = frozenset({"ollama", "ollama_chat"})


def _is_ollama(settings: Settings) -> bool:
    model = settings.llm.model
    return "/" in model and model.split("/", 1)[0].strip().lower() in _OLLAMA_PROVIDERS


def _context_window(settings: Settings) -> int | None:
    """The context window a request is sized against, or None when it is unknown.

    The model's window as litellm reports it; for Ollama, the window the request
    names (see ``_OLLAMA_CONTEXT_TOKENS``), so the prompt budget and the server agree.
    """
    info: dict[str, object] = {}
    with contextlib.suppress(Exception):
        info = dict(litellm.get_model_info(settings.llm.model) or {})
    window = info.get("max_input_tokens") or info.get("max_tokens")
    if not isinstance(window, int) or window <= 0:
        window = None
    if _is_ollama(settings):
        return min(window or _OLLAMA_CONTEXT_TOKENS, _OLLAMA_CONTEXT_TOKENS)
    return window


@dataclass(frozen=True)
class _RequestSize:
    """How one request divides the model's context window."""

    window: int | None
    max_tokens: int
    input_budget: int | None
    """Tokens available for the PROMPT: the window minus the output about to be
    requested minus the schema reserve. None for models litellm has no entry for
    (gateway strings especially), where guessing a window would be worse than not
    bounding the prompt: the request goes out as before."""


def _request_size(settings: Settings) -> _RequestSize:
    """Size a request. BLOCKING: litellm asks the server how big an Ollama model is,
    and does not cache a failed lookup, so async callers do this once, in a thread."""
    window = _context_window(settings)
    max_tokens = _bounded_max_tokens(settings, window)
    if window is None:
        return _RequestSize(None, max_tokens, None)
    budget = window - max_tokens - _SCHEMA_TOKEN_RESERVE
    return _RequestSize(window, max_tokens, budget if budget > 0 else None)


def _fit_article_prompt(
    build: Callable[[list[Article], int, str, Sequence[str]], list[dict[str, Any]]],
    articles: list[Article],
    knowledge_summary: str,
    settings: Settings,
    topic_name: str,
    budget: int | None,
    recent_alerts: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], list[Article]]:
    """Assemble an article-bearing request that fits the model's context window.

    Degrades in the order that costs the least information: leave out the
    already-reported alerts (the knowledge state normally holds the same facts),
    shrink article bodies, then drop trailing (oldest-scored) articles, then trim the knowledge state that
    is only being READ for comparison. Each step is logged, because a silently
    smaller prompt is a silently worse analysis.

    Returns the messages AND the articles they actually carry. The drop is a fact
    the caller needs, not a log line: an article the model never read must not be
    marked processed, because the scraper deduplicates against stored hashes and
    no feed will ever offer it again (TW-AUD-016).
    """
    messages = build(articles, _PROMPT_ARTICLE_MAX_CHARS, knowledge_summary, recent_alerts)
    if budget is None or _count_messages(messages, settings.llm.model) <= budget:
        return messages, list(articles)

    if recent_alerts:
        messages = build(articles, _PROMPT_ARTICLE_MAX_CHARS, knowledge_summary, ())
        if _count_messages(messages, settings.llm.model) <= budget:
            logger.warning(
                "Prompt for topic '%s' exceeded the model's input budget; already-reported alerts left out",
                topic_name,
            )
            return messages, list(articles)

    for cap in _ARTICLE_CHAR_LADDER[1:]:
        messages = build(articles, cap, knowledge_summary, ())
        if _count_messages(messages, settings.llm.model) <= budget:
            logger.warning(
                "Prompt for topic '%s' exceeded the model's input budget; article bodies capped at %d chars",
                topic_name,
                cap,
            )
            return messages, list(articles)

    floor = _ARTICLE_CHAR_LADDER[-1]
    kept = list(articles)
    while len(kept) > 1:
        kept = kept[: len(kept) // 2]
        messages = build(kept, floor, knowledge_summary, ())
        if _count_messages(messages, settings.llm.model) <= budget:
            logger.warning(
                "Prompt for topic '%s' still over the input budget; analyzing %d of %d articles this cycle",
                topic_name,
                len(kept),
                len(articles),
            )
            return messages, kept

    if knowledge_summary:
        # Last lever, and only available where the summary is an INPUT being
        # compared against (novelty). It is not rewritten or persisted from here,
        # so trimming it degrades this one comparison rather than the baseline.
        trimmed = knowledge_summary
        while trimmed and _count_messages(messages, settings.llm.model) > budget:
            trimmed = trimmed[: len(trimmed) // 2]
            messages = build(kept, floor, trimmed, ())
        if trimmed:
            logger.warning(
                "Prompt for topic '%s' still over the input budget; knowledge state trimmed to %d of %d chars",
                topic_name,
                len(trimmed),
                len(knowledge_summary),
            )
            return messages, kept
        # The instructions alone fill the window. A prompt that says there is no
        # knowledge yet would make every article look new, and it might just fit:
        # send the full one, whose rejection is a failed check, not a false alert.
        messages = build(kept, floor, knowledge_summary, ())

    logger.warning(
        "Prompt for topic '%s' exceeds the model's input budget and cannot be trimmed further; sending anyway",
        topic_name,
    )
    return messages, kept


async def _call_with_transport_retry(
    call_func: Any,
    max_retries: int = 3,
    base_delay: float = 5.0,
    backoff_multiplier: float = 3.0,
) -> Any:
    """Wrap an async LLM call with the ONE delayed retry policy for transport failures.

    Retries only what re-sending the same request can fix — 429, 408, 5xx and
    network failures (``_is_transient``) — waiting ``_backoff_delay`` between
    attempts. Permanent failures and structured-output rejections are re-raised
    immediately for their own handlers (``_fallback_mode``, the callers' safe-false
    / raise split).

    Two bounds hold the worst case (AUG-160): each delay is capped, and the whole
    sequence stops at ``_RETRY_TOTAL_BUDGET_SECONDS`` measured on the event loop's
    MONOTONIC clock, whichever comes first. ``max_retries`` is therefore an upper
    bound on attempts, not a promise of them.
    """
    deadline = time.monotonic() + _RETRY_TOTAL_BUDGET_SECONDS
    last_exc: BaseException | None = None
    for attempt in range(max_retries + 1):
        try:
            return await call_func()
        except Exception as exc:
            if not _is_transient(exc):
                raise
            last_exc = exc
            if attempt >= max_retries:
                break
            delay = _backoff_delay(attempt, base_delay, backoff_multiplier)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning("Retry budget of %.0fs exhausted; giving up", _RETRY_TOTAL_BUDGET_SECONDS)
                break
            delay = min(delay, remaining)
            if _unwrap_rate_limit(exc) is not None:
                logger.warning("Rate limit hit (attempt %d/%d), retrying in %.0fs", attempt + 1, max_retries, delay)
            else:
                logger.warning(
                    "Transient LLM error (attempt %d/%d), retrying in %.0fs: %s",
                    attempt + 1,
                    max_retries,
                    delay,
                    _summarize_exc(exc),
                )
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc


@dataclass(frozen=True)
class _ModeHint:
    """A request shape a provider accepted, good until ``expires_at`` (monotonic)."""

    mode: instructor.Mode
    send_temperature: bool
    expires_at: float


# Last request shape known to work, per (model, base URL, response-model name). A provider that permanently supports only
# JSON or MD_JSON (DeepSeek thinking mode) otherwise eats one or two predictably
# rejected requests before EVERY analysis, initialization, compression and update
# (AUG-032). The TTL is what keeps the hint a hint: after it lapses the preferred
# mode is probed again, so a provider that gains TOOLS support is picked up
# without a restart, and a wrong entry costs one extra call at most.
_MODE_HINT_TTL_SECONDS = 900.0
_mode_hints: dict[tuple[str, str, str], _ModeHint] = {}


def _mode_hint_key(settings: Settings, response_model: type[BaseModel]) -> tuple[str, str, str]:
    """Hint identity: the three things that decide whether a mode is accepted."""
    return (settings.llm.model, _effective_base_url(settings) or "", response_model.__name__)


def _remember_mode(key: tuple[str, str, str], mode: instructor.Mode, send_temperature: bool) -> None:
    _mode_hints[key] = _ModeHint(mode, send_temperature, time.monotonic() + _MODE_HINT_TTL_SECONDS)


def _starting_mode(key: tuple[str, str, str]) -> tuple[instructor.Mode, bool]:
    """Hinted mode and whether to send ``temperature``; TOOLS with it when unhinted."""
    hint = _mode_hints.get(key)
    if hint is None:
        return instructor.Mode.TOOLS, True
    if time.monotonic() >= hint.expires_at:
        del _mode_hints[key]
        return instructor.Mode.TOOLS, True
    return hint.mode, hint.send_temperature


async def _create_structured(
    settings: Settings,
    *,
    response_model: type[T],
    build_messages: Callable[[], list[dict[str, Any]]],
    timeout: int,
    size: _RequestSize | None = None,
) -> tuple[T, Any]:
    """Run one structured-output call, falling back TOOLS -> JSON -> MD_JSON.

    On a structured-output-fixable 400 (see ``_fallback_mode``) the call is retried
    in the next mode; a mode-invariant error re-raises immediately, and MD_JSON is
    the terminal. ``build_messages`` is a factory invoked FRESH per attempt: this
    preserves the rebuild-per-attempt invariant and avoids instructor's in-place
    message mutation leaking a doubled schema block across mode hops.

    The starting mode comes from the TTL hint above rather than always being TOOLS,
    so a fallback-only provider pays the rejection once per TTL instead of on every
    call. The fallback order itself is unchanged.

    A 400 that names ``temperature`` is retried once in the SAME mode without it,
    and the hint remembers that as well.

    ``size`` is the caller's ``_request_size`` when it fitted its prompt to one, so
    the prompt and the request agree on the window; it is computed here otherwise.

    NOTHING is passed as instructor's ``context``. That kwarg doubles as the
    Jinja2 templating context: a non-empty one makes instructor render EVERY
    message through a sandboxed Jinja environment, so a ``{{`` in an article title
    or body raises TemplateSyntaxError before any LLM call, ``{{ 'A' * N }}``
    expands on the event loop, and ``{{ undefined }}`` / ``{# ... #}`` silently
    rewrite the prompt. Response-model contracts are therefore expressed in the
    model itself (see ``NoveltyResponse``), never through a validation context.
    """
    await _validate_llm_endpoint(settings)
    if size is None:
        size = await asyncio.to_thread(_request_size, settings)
    provider_options: dict[str, Any] = {"num_ctx": size.window} if _is_ollama(settings) else {}
    hint_key = _mode_hint_key(settings, response_model)
    mode, send_temperature = _starting_mode(hint_key)
    while True:
        client = _get_client(settings, mode)
        sampling: dict[str, Any] = {"temperature": settings.llm_temperature} if send_temperature else {}
        try:
            result = await client.chat.completions.create_with_completion(
                model=settings.llm.model,
                response_model=response_model,
                messages=build_messages(),  # type: ignore[arg-type]
                max_retries=_instructor_retries(settings.llm_max_retries),
                api_key=settings.llm.api_key,
                api_base=_effective_base_url(settings),
                timeout=timeout,
                max_tokens=size.max_tokens,
                **sampling,
                **provider_options,
            )
        except Exception as exc:
            if send_temperature and _rejects_temperature(exc):
                logger.warning(
                    "Model %s does not accept temperature=%s; using its default",
                    settings.llm.model,
                    settings.llm_temperature,
                )
                send_temperature = False
                continue
            next_mode = _fallback_mode(mode, exc)
            if next_mode is None:
                raise
            logger.warning(
                "Provider rejected %s structured-output mode for model %s; retrying with %s",
                mode.value,
                settings.llm.model,
                next_mode.value,
            )
            # The hop lives in this local only. Remembering it here would cache a
            # mode nothing has accepted yet: if the next attempt then failed for
            # an unrelated reason (rate limit, timeout), that unconfirmed mode
            # would be applied for the whole TTL to every later call sharing the
            # hint key — across topics. A transport retry re-enters this helper
            # and re-probes from the hinted mode instead, one extra request.
            mode = next_mode
        else:
            _remember_mode(hint_key, mode, send_temperature)
            return cast(tuple[T, Any], result)


# --- key_facts restatement filtering ---
#
# The phrase-matching algorithm lives in app/analysis/restatement.py (OVH-178);
# these aliases keep the historical ``app.analysis.llm`` import path working for
# call sites and tests. ``analyze_articles`` calls ``_filter_restated_key_facts``.
_filter_restated_key_facts = filter_restated_key_facts


# --- Post-transform domain invariants (TW-AUD-015) ---
#
# Provider parsing verifies TYPES; the citation/reliability scrubs below then
# rewrite the validated text. A response that was valid on the wire can therefore
# become an empty alert payload or an empty knowledge state on the way out, so the
# invariant is re-checked AFTER the mutation — mapped to the settled safe result
# for novelty, and raised for knowledge, matching each path's contract.


def _sanitize(text: str) -> str:
    """Strip ephemeral article-index citations, then leaked reliability notes.

    Order matters: index-citations first, so their parentheticals are gone before
    the reliability pass classifies sentences.
    """
    return strip_reliability_notes(strip_index_citations(text)).strip()


class EmptyAfterCleanupError(ValueError):
    """A validated LLM string was left empty by citation/reliability cleanup."""


def _sanitized_or_raise(text: str, field: str) -> str:
    cleaned = _sanitize(text)
    if not cleaned:
        raise EmptyAfterCleanupError(
            f"{field} contained only citation/reliability artifacts and was empty after cleanup"
        )
    return cleaned


# --- Public API ---


async def analyze_articles(
    articles: list[Article],
    knowledge_summary: str,
    topic: Topic,
    settings: Settings,
    *,
    today: date | None = None,
    recent_alerts: Sequence[str] = (),
) -> NoveltyResult:
    """Analyze articles for novelty against the current knowledge state.

    Returns a safe default (has_new_info=False) on any LLM error to prevent
    spurious notifications, with ``error`` set and the provider's own text kept on
    ``raw_response`` when there was one. On success, ``prompt_tokens`` /
    ``completion_tokens`` are populated from the raw completion's usage,
    ``analyzed_article_ids`` reports the articles the request actually carried,
    and ``key_facts`` that merely restate the knowledge summary are dropped.

    ``today`` and ``recent_alerts`` (summaries already sent, newest first) go into
    the prompt as given; each is left out of it when absent.

    Keep it non-raising on LLM failure, unlike ``generate_initial_knowledge`` and
    ``generate_knowledge_update``: a missed update beats a false alert.
    """
    # Rebound by every prompt build; after a successful call it holds the subset
    # the winning attempt sent. ``build_messages`` is invoked fresh per attempt and
    # per mode hop, so reading it afterwards is what makes the answer match the
    # request that was actually answered.
    fitted: list[Article] = list(articles)
    size = await asyncio.to_thread(_request_size, settings)

    def _build_novelty_prompt() -> list[dict[str, Any]]:
        nonlocal fitted
        messages, fitted = _fit_article_prompt(
            lambda arts, chars, summary, alerts: build_novelty_messages(
                arts, summary, topic, chars, today=today, recent_alerts=alerts
            ),
            articles,
            knowledge_summary,
            settings,
            topic.name,
            size.input_budget,
            recent_alerts,
        )
        return messages

    try:
        response, completion = await _call_with_transport_retry(
            lambda: _create_structured(
                settings,
                response_model=NoveltyResponse,
                build_messages=_build_novelty_prompt,
                timeout=settings.llm_analysis_timeout,
                size=size,
            ),
            max_retries=settings.llm_max_retries,
        )
    except Exception as exc:
        logger.warning("LLM analysis failed for topic '%s'", topic.name, exc_info=True)
        # Keep the provider's own text when there is one: a response rejected by
        # the live contract may well have been a POSITIVE finding, and this is the
        # only copy of it left once the exception is swallowed.
        usage = _failed_call_usage(exc)
        return NoveltyResult(
            has_new_info=False,
            confidence=0.0,
            error=_summarize_exc(exc),
            raw_response=_salvage_raw_response(exc),
            provider_failure=is_provider_failure(exc),
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )

    novelty = _to_novelty_result(response, fitted)
    usage = _extract_usage(completion)
    novelty.prompt_tokens = usage.prompt_tokens
    novelty.completion_tokens = usage.completion_tokens
    novelty.analyzed_article_ids = [a.id for a in fitted if a.id is not None]
    # Sanitize BEFORE filtering restatements (AUG-168). A fact identical to known
    # knowledge except for its "(Article [1])" tail used to miss the overlap
    # threshold, survive the filter, and only then become an exact restatement —
    # so the filter has to run on the exact text that will be emitted and stored.
    # Not reasoning — its cites are subject-position prose that would mangle if
    # stripped.
    if novelty.summary:
        novelty.summary = _sanitize(novelty.summary)
    if novelty.corrects:
        novelty.corrects = _sanitize(novelty.corrects) or None
    sanitized_facts = [_sanitize(fact) for fact in novelty.key_facts]
    novelty.key_facts = _filter_restated_key_facts([fact for fact in sanitized_facts if fact], knowledge_summary)
    # Re-check the domain invariant after those mutations (TW-AUD-015): a positive
    # result whose summary was entirely citation/reliability artifacts would
    # otherwise notify the user with an empty body and feed an empty lead-in to the
    # knowledge merge. Mapped to the settled safe result, not raised.
    if novelty.has_new_info and not novelty.summary:
        logger.warning(
            "Novelty summary for topic '%s' was empty after citation/reliability cleanup; failing safe",
            topic.name,
        )
        return NoveltyResult(
            has_new_info=False,
            confidence=0.0,
            error="novelty summary was empty after citation/reliability cleanup",
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )
    return novelty


async def generate_initial_knowledge(
    articles: list[Article],
    topic: Topic,
    settings: Settings,
    *,
    today: date | None = None,
) -> KnowledgeStateUpdate:
    """Generate an initial knowledge state from articles.

    Raises on failure — knowledge initialization is critical. On success,
    ``analyzed_article_ids`` reports the articles the baseline was actually built
    from, so the caller leaves an over-budget remainder for a later cycle.
    """
    # See ``analyze_articles``: rebound per attempt, read after the winning call.
    fitted: list[Article] = list(articles)
    size = await asyncio.to_thread(_request_size, settings)

    def _build_init_prompt() -> list[dict[str, Any]]:
        nonlocal fitted
        messages, fitted = _fit_article_prompt(
            lambda arts, chars, _summary, _alerts: build_knowledge_init_messages(
                arts, topic, settings.knowledge_state_max_tokens, chars, today=today
            ),
            articles,
            "",
            settings,
            topic.name,
            size.input_budget,
        )
        return messages

    raw_result, completion = await _call_with_transport_retry(
        lambda: _create_structured(
            settings,
            response_model=KnowledgeStateUpdate,
            build_messages=_build_init_prompt,
            timeout=settings.llm_knowledge_timeout,
            size=size,
        ),
        max_retries=settings.llm_max_retries,
    )
    result: KnowledgeStateUpdate = raw_result
    # Strip article-index citations then leaked reliability notes before counting
    # tokens so the freed budget is real. The caller persists this summary even
    # when sufficient_data is false (it explains what was missing), so an empty
    # result is rejected either way — knowledge transitions fail loud (TW-AUD-015).
    result.updated_summary = _sanitized_or_raise(result.updated_summary, "initial knowledge summary")
    result.token_count = count_tokens(result.updated_summary, settings.llm.model)
    usage = _extract_usage(completion)
    result.prompt_tokens = usage.prompt_tokens
    result.completion_tokens = usage.completion_tokens
    result.analyzed_article_ids = [a.id for a in fitted if a.id is not None]
    return result


async def compress_knowledge_summary(
    current_summary: str,
    topic: Topic,
    settings: Settings,
) -> CompressedKnowledge:
    """Compress an over-budget knowledge summary while preserving its facts.

    Raises on failure — the caller decides how to degrade (e.g. fall back to
    lossy truncation). The returned ``token_count`` is recomputed authoritatively,
    and ``prompt_tokens`` / ``completion_tokens`` are populated from the raw
    completion's usage so this round-trip's cost is not lost (OVH-129).
    """

    raw_result, completion = await _call_with_transport_retry(
        lambda: _create_structured(
            settings,
            response_model=CompressedKnowledge,
            build_messages=lambda: build_knowledge_compress_messages(
                current_summary=current_summary,
                topic=topic,
                max_tokens=settings.knowledge_state_max_tokens,
            ),
            timeout=settings.llm_knowledge_timeout,
        ),
        max_retries=settings.llm_max_retries,
    )
    result: CompressedKnowledge = raw_result
    # Strip article-index citations then leaked reliability notes before counting
    # tokens so the freed budget is real. An empty result raises (TW-AUD-015): the
    # caller degrades to lossy truncation of the ORIGINAL summary, which is a far
    # better outcome than persisting nothing.
    result.compressed_summary = _sanitized_or_raise(result.compressed_summary, "compressed knowledge summary")
    result.token_count = count_tokens(result.compressed_summary, settings.llm.model)
    usage = _extract_usage(completion)
    result.prompt_tokens = usage.prompt_tokens
    result.completion_tokens = usage.completion_tokens
    return result


async def generate_knowledge_update(
    current_summary: str,
    novelty_result: NoveltyResult,
    topic: Topic,
    settings: Settings,
    *,
    today: date | None = None,
) -> KnowledgeStateUpdate:
    """Update the knowledge state with new findings.

    Raises on failure — knowledge updates are critical.
    """

    raw_result, completion = await _call_with_transport_retry(
        lambda: _create_structured(
            settings,
            response_model=KnowledgeStateUpdate,
            build_messages=lambda: build_knowledge_update_messages(
                current_summary=current_summary,
                novelty_summary=novelty_result.summary or "",
                key_facts=novelty_result.key_facts,
                topic=topic,
                max_tokens=settings.knowledge_state_max_tokens,
                today=today,
            ),
            timeout=settings.llm_knowledge_timeout,
        ),
        max_retries=settings.llm_max_retries,
    )
    result: KnowledgeStateUpdate = raw_result
    # Strip article-index citations (the update LLM grafts them onto clean input by
    # mimicking the existing cited style) then leaked reliability notes before
    # counting tokens so the budget is real. When the merge is going to be
    # persisted, an empty result raises rather than wiping the baseline
    # (TW-AUD-015); on sufficient_data=false the caller keeps the existing state
    # and never reads this text, so an empty explanation is harmless there.
    if result.sufficient_data:
        result.updated_summary = _sanitized_or_raise(result.updated_summary, "updated knowledge summary")
    else:
        result.updated_summary = _sanitize(result.updated_summary)
    result.token_count = count_tokens(result.updated_summary, settings.llm.model)
    usage = _extract_usage(completion)
    result.prompt_tokens = usage.prompt_tokens
    result.completion_tokens = usage.completion_tokens
    return result
