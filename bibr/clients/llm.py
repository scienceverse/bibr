import asyncio
import contextlib
import copy
import functools
import hashlib
import importlib.util
import inspect
import itertools
import json
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Concatenate, Literal, ParamSpec, TypeVar, cast

from bibr.clients.pointer_outputs import UNUSED_ANCHORS, expand_authors, resolve_title_keywords
from bibr.clients.prompts import PROMPTS, fence_boundary
from bibr.config import GlobalSettings, snapshot_settings
from bibr.exceptions import (
    ConfigurationError,
    LlmCallError,
    LlmInvalidOutputError,
    LlmRejectedError,
    LlmServiceError,
    LlmTimeoutError,
    LlmTruncatedError,
    LlmUnreachableError,
    ProcessingError,
    SafeLlmDiagnostics,
    UpstreamServiceError,
)
from bibr.schemas import (
    AbstractResponse,
    AuthorLLM,
    AuthorsLLM,
    AuthorsPointerLLM,
    CoreMetadataLLM,
    PaperClassificationLLM,
    PaperReferenceLLM,
    PaperTypeLabel,
    ResearchIntegrityLLM,
    TitleKeywordsLLM,
    TitleKeywordsPointerLLM,
)
from bibr.utils.transient import is_transient_network_error

if TYPE_CHECKING:
    from typing import Protocol, TypeGuard

    import instructor
    from openai.types.chat import ChatCompletionMessageParam
    from pydantic import BaseModel

    from bibr.clients.llm_cache import LlmResponseCache
    from bibr.clients.providers.base import LlmProvider
    from bibr.clients.structured import StructuredBackend
    from bibr.front_tagger.assemble import TaggedFrontMatter
    from bibr.utils.rate_limiter import AsyncLocalRateLimiter, AsyncRedisRateLimiter

    class _OpenAIAdapter(LlmProvider, Protocol):
        def build_client(
            self, *, mode_override: instructor.Mode | None = None
        ) -> instructor.AsyncInstructor: ...


logger = logging.getLogger(__name__)

# Seconds allowed for the one-shot Redis reachability probe that decides
# between the shared and the local rate limiter. A limiter is a fallback, not a
# dependency: if Redis cannot answer this fast the local one is correct enough
# and vastly better than making every request wait on it.
_REDIS_PROBE_TIMEOUT = 1.0

# Cloud default: number of times Instructor attempts a response when its output
# fails schema validation (1 initial + 2 re-asks). Deterministic local servers
# default to one attempt; see :func:`_validation_attempts`.
_LLM_VALIDATION_ATTEMPTS = 3

# Cap on segmentation windows per call — bounds cost/fan-out for pathologically
# long (or abusive) reference blocks. With the smaller ref_seg_window_chars budget
# (~16K/window) a 40-window cap covers ~2000 references — any realistic
# bibliography; beyond it the tail is dropped with a warning.
_SEG_MAX_WINDOWS = 40


def _window_ref_text(text: str, budget: int) -> list[str]:
    """Split a references block into windows of at most ``budget`` chars.

    Splits on line boundaries so a reference's opening line is never cut across
    windows (each opening anchor stays locatable). A single line longer than the
    budget (e.g. a whole reference list extracted as one blob) is hard-split into
    budget-sized chunks. Returns ``[text]`` unchanged when it already fits — so
    normal papers keep the single-call behaviour. Windowing replaces a single
    truncating call, which silently dropped every reference past the cap on
    small-context local models (e.g. the 24K-context Gemma).
    """
    if len(text) <= budget:
        return [text]
    lines: list[str] = []
    for ln in text.splitlines(keepends=True):
        if len(ln) <= budget:
            lines.append(ln)
        else:
            lines.extend(ln[i : i + budget] for i in range(0, len(ln), budget))
    windows: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for ln in lines:
        if cur and cur_len + len(ln) > budget:
            windows.append("".join(cur))
            cur, cur_len = [], 0
        cur.append(ln)
        cur_len += len(ln)
    if cur:
        windows.append("".join(cur))
    return windows


_REF_INDEX_MARKER_RE = re.compile(r"^(\d+)\.\s", re.MULTILINE)


def _expected_ref_indices(
    numbered_text: str, start_index: int, expected_count: int | None = None
) -> set[int]:
    """Indices of the numbered entries in a batched reference-parse prompt.

    The caller numbers entries contiguously from ``start_index``; the longest
    contiguous run of line-start ``N.`` markers recovers that set while
    ignoring spurious numbers inside reference bodies. ``expected_count`` (the
    known batch length) caps the run so an interior line that happens to begin
    with the next sequential ``N.`` inside a wrapped reference body cannot
    inflate the set with a phantom index.
    """
    markers = {int(m.group(1)) for m in _REF_INDEX_MARKER_RE.finditer(numbered_text)}
    expected: set[int] = set()
    idx = start_index
    limit = start_index + expected_count if expected_count is not None else None
    while idx in markers and (limit is None or idx < limit):
        expected.add(idx)
        idx += 1
    return expected


def _validation_attempts(settings: "GlobalSettings") -> int:
    """Resolve schema-validation attempts for the active endpoint.

    Local OpenAI-compatible servers run extraction at temperature zero. A
    validation re-ask is therefore expensive and commonly reproduces the same
    small-model failure. Cloud providers keep Instructor's self-correction
    loop, and ``LLM_VALIDATION_ATTEMPTS`` can explicitly override either path.
    """
    configured = settings.llm.validation_attempts
    if configured is not None:
        return configured
    is_custom_openai = settings.llm.provider.lower() == "openai" and bool(settings.llm.base_url)
    return 1 if is_custom_openai else _LLM_VALIDATION_ATTEMPTS


# Room the prompt around the paper text takes: instructions, chat template and
# boundary markers. The longest prompt (core_metadata) is about 5.4k characters.
_PROMPT_OVERHEAD_TOKENS = 2_048
_CONTEXT_WINDOW_RE = re.compile(
    r"maximum context length is (\d+) tokens"
    r"|exceeds the available context size \((\d+) tokens\)",
    re.IGNORECASE,
)
# A self-hosted server whose context window could not be read (down, model not
# loaded yet) is asked again after this long, then after twice as long each
# time it still does not say, up to the maximum; see
# LLMClient.ensure_server_context.
_SERVER_CONTEXT_RETRY_SECONDS = 30.0
_SERVER_CONTEXT_RETRY_MAX_SECONDS = 600.0
# A call whose input budget (see _context_budget) is below this many tokens
# while its text would have to be cut is not sent: the prompt would carry
# little or none of the paper. See LLMClient._cap_inputs.
_MIN_INPUT_BUDGET_TOKENS = 256


def _server_context_clock() -> float:
    return time.monotonic()


def _char_tokens(ch: str) -> float:
    """Tokens one character costs, over-counted for Qwen-style vocabularies.

    English runs about 4 characters a token, other alphabets 2 to 3, digits
    one each, and CJK, kana and hangul about one a character.
    """
    o = ord(ch)
    if o < 0x80:
        if ch.isdigit():
            return 1.0
        return 0.25 if ch.isalpha() else 0.5
    if (
        0x1100 <= o <= 0x11FF
        or 0x2E80 <= o <= 0x9FFF
        or 0xAC00 <= o <= 0xD7FF
        or 0xF900 <= o <= 0xFAFF
        or 0xFF00 <= o <= 0xFFEF
        or o >= 0x20000
    ):
        return 1.0
    return 0.5


def _token_fit(text: str, budget: int) -> int:
    """Length of the longest prefix of *text* estimated to fit *budget* tokens."""
    if len(text) <= budget:
        return len(text)
    cost = 0.0
    for i, ch in enumerate(text):
        cost += _char_tokens(ch)
        if cost > budget:
            return i
    return len(text)


_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]+")
_ASCII_DIGIT_RE = re.compile(r"[0-9]+")


def _token_cost(text: str) -> int:
    """Tokens *text* is estimated to cost, counted as :func:`_token_fit` counts."""
    if not text:
        return 0
    if text.isascii():
        # Exact match for _char_tokens on ASCII: alpha=0.25, digit=1.0, other=0.5.
        n = len(text)
        n_alpha = sum(len(m.group(0)) for m in _ASCII_ALPHA_RE.finditer(text))
        n_digit = sum(len(m.group(0)) for m in _ASCII_DIGIT_RE.finditer(text))
        n_other = n - n_alpha - n_digit
        return math.ceil(0.25 * n_alpha + n_digit + 0.5 * n_other)
    return math.ceil(sum(_char_tokens(ch) for ch in text))


def _share_by_need(needs: list[int], budget: int) -> list[int]:
    """Split *budget* between inputs that need *needs*, by need.

    No input gets more than it needs; what the small ones leave is shared
    equally by the ones that need more.
    """
    shares = [0] * len(needs)
    remaining = max(budget, 0)
    order = sorted(range(len(needs)), key=needs.__getitem__)
    for done, i in enumerate(order):
        shares[i] = min(needs[i], remaining // (len(needs) - done))
        remaining -= shares[i]
    return shares


def _context_budget(context: int, max_tokens: int | None) -> int:
    """Tokens of input text that fit *context* beside the prompt and the completion.

    The completion takes *max_tokens*, or a quarter of the window when the
    call sends no cap. A cap at or past the window would leave no room for
    text; such a call cannot fit anyway, so keep half the window.
    """
    reserve = min(max_tokens or context // 4, context // 2)
    return max(context - reserve - _PROMPT_OVERHEAD_TOKENS, 0)


class _NoRoomForInputError(LlmRejectedError):
    """The context window leaves no room for the paper text, so the prompt was
    not sent.

    Raised before the call where a server would answer a context-length 400
    after it, and recorded the same way: the call fails with ``llm_failed``
    and core metadata keeps the record with that call's fields marked failed.
    Without it, a 4,096-token completion cap in a 4,096-token window sent
    title and author prompts that carried no paper text, and the server
    accepted them.
    """


def _context_window_from_error(exc: BaseException) -> int | None:
    """The context window a server named when it rejected a prompt as too long.

    vLLM, SGLang and OpenAI answer HTTP 400 with "This model's maximum context
    length is N tokens"; llama.cpp, and Ollama's models that use their GGUF
    chat template, with "request (M tokens) exceeds the available context size
    (N tokens)". Instructor and bibr wrap that error, so the whole cause chain
    is searched.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        match = _CONTEXT_WINDOW_RE.search(str(cur))
        if match:
            return int(match.group(1) or match.group(2))
        nxt = getattr(cur, "original_error", None)
        cur = nxt if isinstance(nxt, BaseException) else (cur.__cause__ or cur.__context__)
    return None


def _task_max_tokens(settings: GlobalSettings, task_limit: int | None) -> int | None:
    """Return a positive task cap bounded by LLM_MAX_TOKENS; 0/None disables it."""
    if task_limit is None or task_limit <= 0:
        return None
    return min(int(task_limit), int(settings.llm.max_tokens))


def _validation_retry(
    settings: "GlobalSettings",
    *,
    attempts: int | None = None,
) -> "Any":
    """Instructor retry policy: re-ask the model on schema/validation failures.

    A pydantic ``ValidationError`` means the model returned structurally wrong
    output; feeding the error back and re-asking (Instructor's headline feature)
    usually fixes it. Provider/transport errors (429, 5xx, timeouts) are
    deliberately NOT retried here — they propagate to ``_invoke_structured``'s
    own breaker-aware retry loop, so rate limits aren't double-counted.
    """
    from pydantic import ValidationError
    from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt

    return AsyncRetrying(
        stop=stop_after_attempt(
            _validation_attempts(settings) if attempts is None else max(1, int(attempts))
        ),
        retry=retry_if_exception_type(ValidationError),
        reraise=True,
    )


def _get_provider(
    settings: "GlobalSettings | None" = None,
) -> "tuple[LlmProvider, str]":
    """Return the provider instance for the currently configured LLM, plus its name."""
    from bibr.clients import providers

    effective = settings if settings is not None else snapshot_settings()
    name = effective.llm.provider.lower()
    return providers.get(name, settings=effective), name


def _is_blank_completion_error(exc: BaseException) -> bool:
    """True when a failure is the model returning an empty/blank completion.

    Small local models (vllm-mlx, where ``json_schema`` is advisory) sometimes
    emit an immediate EOS, so Instructor receives ``''`` and — after exhausting
    its validation re-asks — raises a pydantic ``json_invalid`` ``ValidationError``
    with a blank ``input``. That is model flakiness, not a genuine schema/transport
    fault, so best-effort callers log it softly instead of as an error. A
    non-blank-but-malformed completion (real fidelity fault) is deliberately
    excluded. Walks the ``__cause__``/``__context__`` chain in case Instructor
    wraps the parse failure.
    """
    from pydantic import ValidationError

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ValidationError):
            for err in cur.errors():
                if err.get("type") == "json_invalid":
                    val = err.get("input")
                    if isinstance(val, str) and not val.strip():
                        return True
        cur = cur.__cause__ or cur.__context__
    return False


def _usage_tokens(usage: object, *fields: str) -> int:
    """Ignore invalid provider counters before doing arithmetic on them."""
    for field in fields:
        value = getattr(usage, field, None)
        if type(value) is int and value > 0:
            return value
    return 0


def _extract_cached_tokens(usage: object) -> int:
    """Cached-input-token count from a provider usage object, 0 if unreported.

    Shapes: google-genai ``cached_content_token_count``, Anthropic
    ``cache_read_input_tokens``, OpenAI ``prompt_tokens_details.cached_tokens``.
    """
    cached = _usage_tokens(usage, "cached_content_token_count", "cache_read_input_tokens")
    if cached:
        return cached
    details = getattr(usage, "prompt_tokens_details", None)
    return _usage_tokens(details, "cached_tokens")


def _is_anthropic_usage(usage) -> bool:
    """True for Anthropic's usage shape, whose ``input_tokens`` leaves out the
    prompt-cache reads and writes it reports beside it.

    Proxies that translate Anthropic usage into the OpenAI shape keep the cache
    fields beside a ``prompt_tokens`` that already includes them; that shape
    is read as OpenAI's.
    """
    return (
        hasattr(usage, "input_tokens")
        and (
            hasattr(usage, "cache_read_input_tokens")
            or hasattr(usage, "cache_creation_input_tokens")
        )
        and not hasattr(usage, "prompt_tokens")
    )


def _is_openai_adapter(provider: "LlmProvider") -> "TypeGuard[_OpenAIAdapter]":
    """The registered name identifies the mode-aware adapter, including wrappers."""
    return getattr(provider, "name", None) == "openai"


def _create_client(
    mode_override: "instructor.Mode | None" = None, settings: GlobalSettings | None = None
) -> "instructor.AsyncInstructor":
    """Construct an async Instructor client for the configured provider.

    Dispatch is delegated to ``bibr.clients.providers`` — each provider
    adapter knows how to read its own credentials and build the instructor
    client. Supported providers: google, openai, anthropic, groq, ollama.

    ``mode_override`` (an ``instructor.Mode``) forces a specific instructor
    mode for the openai provider only — used to build the free-JSON re-roll
    client in :meth:`LLMClient._get_json_mode_client`. Other providers don't
    expose a mode knob, so the override is ignored for them.
    """
    provider, _ = _get_provider(settings)
    if mode_override is not None and _is_openai_adapter(provider):
        return provider.build_client(mode_override=mode_override)
    return provider.build_client()


async def _aclose_sdk_client(raw: Any) -> None:
    """Close the HTTP pool of an SDK client (best-effort, never raises).

    google-genai closes its async pool through ``aio.aclose()``; the OpenAI,
    Anthropic and Groq clients through ``close()``.
    """
    if raw is None:
        return
    try:
        aio = getattr(raw, "aio", None)
        close = getattr(aio, "aclose", None) if aio is not None else getattr(raw, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                await result
    except Exception:  # noqa: BLE001 — shutdown must not fail on a pool already gone
        logger.debug("Failed to close an LLM SDK client", exc_info=True)


def preflight_credentials(settings: "GlobalSettings | None" = None) -> None:
    """Fail fast when the configured provider can't build a client.

    Raises the provider's ``ValueError`` (e.g. missing API key) without any
    network call, so the CLI can abort before OCR work starts.
    """
    _create_client(settings=settings)


def ping_llm(settings: "GlobalSettings | None" = None) -> str:
    """Send one short structured request to the configured provider; return the reply.

    ``bibr doctor`` and the ``bibr setup`` connection test use this, so the
    check goes through the provider adapter extraction uses: its client (API
    key, base URL, Instructor mode) and its call kwargs (``max_completion_tokens``
    for OpenAI reasoning models, Gemini's thinking budget), capped like the
    title call, the first one every paper makes. A hand-built client that
    differs from the adapter can fail a configuration that extracts fine, or
    pass one that does not. Raises whatever the provider raises, and
    ``TimeoutError`` when no reply arrives within the limit chew puts on one
    call (twice ``LLM_TIMEOUT_SECONDS``, which also bounds each SDK request),
    so a server that accepts the connection and never answers cannot hang
    the caller. It runs its own event loop, so call it from synchronous code
    only.
    """
    from pydantic import BaseModel, Field

    class ConnectionCheck(BaseModel):
        reply: str = Field(description="Your reply")

    effective = settings if settings is not None else snapshot_settings()
    provider, name = _get_provider(effective)
    client = provider.build_client()
    call_kwargs = provider.call_kwargs(
        None, _task_max_tokens(effective, effective.llm.title_max_tokens)
    )
    per_request = effective.llm.timeout_seconds
    limit = 2 * per_request  # LLMClient._invoke_structured's hard timeout

    async def _call() -> Any:
        return await asyncio.wait_for(
            client.create(
                response_model=ConnectionCheck,
                messages=[
                    {"role": "system", "content": "You answer connection checks."},
                    {"role": "user", "content": "Reply with the single word: OK"},
                ],
                max_retries=_validation_retry(effective),
                **call_kwargs,
            ),
            timeout=limit,
        )

    try:
        return str(asyncio.run(_call()).reply)
    except Exception as exc:
        # The SDK's own read timeout is the same limit, so it may fire first.
        if not isinstance(exc, TimeoutError) and _classify_llm_failure(exc) is not LlmTimeoutError:
            raise
        message = (
            f"No reply within {limit} s, the limit bibr chew sets for one LLM call "
            f"(twice LLM_TIMEOUT_SECONDS={per_request})."
        )
        if name == "ollama":
            message += (
                " Ollama loads the model on its first request, which can take longer;"
                " try again once it has loaded."
            )
        raise TimeoutError(message) from None


def _extract_http_status(exc: BaseException) -> int | None:
    """Best-effort extraction of HTTP status from various provider exception shapes.

    Handles httpx/OpenAI (``.response.status_code`` / ``.status_code``) and the
    google-genai SDK. On genai's async path the client uses **aiohttp**, so
    ``ServerError.response`` is an ``aiohttp.ClientResponse`` whose code lives in
    ``.status`` (not ``.status_code``), and the int status is also on the
    exception as ``.code`` (``.status`` there is the string label, e.g.
    "UNAVAILABLE"). Without these fallbacks a Gemini 503 reads as ``None`` and is
    misclassified as non-transient, so it never retries.
    """
    resp = getattr(exc, "response", None)
    if resp is not None:
        s = getattr(resp, "status_code", None)
        if not isinstance(s, int):
            s = getattr(resp, "status", None)  # aiohttp.ClientResponse
        if isinstance(s, int):
            return s
    s = getattr(exc, "status_code", None)
    if isinstance(s, int):
        return s
    # genai APIError stores the int status in ``.code``; guard the range so a
    # non-HTTP ``.code`` on some other exception can't masquerade as a status.
    code = getattr(exc, "code", None)
    if isinstance(code, int) and 100 <= code <= 599:
        return code
    return None


def _find_last_completion(exc: BaseException) -> Any:
    """Walk an exception chain for a truncation error's raw completion.

    Instructor's ``IncompleteOutputException`` (raised when the model hits its
    output-token cap mid-object) carries the partial provider completion on
    ``last_completion``; :meth:`LLMClient.extract_references` wraps it in an
    ``UpstreamServiceError`` (``original_error``), so unwrap the same
    ``original_error``/``__cause__`` layers ``_is_degenerate_ref_failure``
    does. Returns the completion object, or ``None`` when none is present.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        lc = getattr(cur, "last_completion", None)
        if lc is not None:
            return lc
        nxt = getattr(cur, "original_error", None)
        cur = nxt if isinstance(nxt, BaseException) else cur.__cause__
    return None


# How far down ``original_error`` / ``__cause__`` / ``__context__`` the failure
# classifier looks. Instructor and the SDKs wrap an error two or three deep.
_FAILURE_CHAIN_DEPTH = 8

_TIMEOUT_EXC_NAMES = frozenset(
    {"TimeoutError", "TimeoutException", "APITimeoutError", "DeadlineExceeded"}
)
# A connection refused, dropped or never accepted, or the breaker open: the
# service is down, whatever the input. The same names as the batch resume's
# service-outage rule, so that rule can count ``LlmUnreachableError`` too.
_UNREACHABLE_EXC_NAMES = frozenset(
    {
        "ConnectionError",
        "NetworkError",
        "RemoteProtocolError",
        "ProxyError",
        "APIConnectionError",
        "ClientConnectionError",
        "CircuitOpenError",
    }
)
_INVALID_OUTPUT_EXC_NAMES = frozenset(
    {"ValidationError", "JSONDecodeError", "ResponseParsingError", "AsyncValidationError"}
)
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens", "max_output_tokens"})


def _failure_chain(exc: BaseException) -> list[BaseException]:
    """*exc* and the errors it wraps, outermost first, without repeats."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending and len(chain) < _FAILURE_CHAIN_DEPTH:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        pending.extend(
            nested
            for nested in (
                getattr(current, "original_error", None),
                current.__cause__,
                None if current.__suppress_context__ else current.__context__,
            )
            if isinstance(nested, BaseException)
        )
    return chain


def http_status_in_chain(exc: BaseException) -> int | None:
    """The first HTTP status carried by *exc* or an error it wraps.

    Instructor wraps a provider SDK's error in its own exception, which has
    no status; the status is on the error it wraps.
    """
    return next(
        (status for error in _failure_chain(exc) if (status := _extract_http_status(error))),
        None,
    )


def _exc_names(exc: BaseException) -> set[str]:
    return {klass.__name__ for klass in type(exc).__mro__}


def _finish_reason(completion: Any) -> str | None:
    """The provider's stop reason for *completion*, lowercased, if it has one."""
    choices = getattr(completion, "choices", None)
    reason = getattr(choices[0], "finish_reason", None) if choices else None
    if reason is None:
        reason = getattr(completion, "stop_reason", None)  # Anthropic
    if reason is None:
        candidates = getattr(completion, "candidates", None)  # google-genai
        reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    if reason is None:
        return None
    return str(getattr(reason, "name", reason)).lower()


def _stop_reasons(chain: list[BaseException]) -> set[str | None]:
    return {
        _finish_reason(completion)
        for error in chain
        if (completion := getattr(error, "last_completion", None)) is not None
    }


def _unanswered(chain: list[BaseException]) -> str | None:
    """Why the completion was no answer at all (aborted or blank), or ``None``."""
    if "abort" in _stop_reasons(chain):
        return "the completion was aborted"
    if any(_is_blank_completion_error(error) for error in chain):
        return "the completion was blank"
    return None


def _classify_llm_failure(exc: BaseException) -> type[LlmCallError]:
    """Pick the :class:`~bibr.exceptions.LlmCallError` class for a failed call.

    The order encodes precedence: a status anywhere in the chain beats the
    wrapper's missing one, a service signal beats a stop reason, and only a
    failure with no service signal counts as invalid output.
    """
    if isinstance(exc, LlmCallError):
        return type(exc)
    chain = _failure_chain(exc)
    if any("IncompleteOutputException" in _exc_names(error) for error in chain):
        return LlmTruncatedError
    # The host never accepted the connection: down, not slow.
    if any("ConnectTimeout" in _exc_names(error) for error in chain):
        return LlmUnreachableError
    if any(_exc_names(error) & _TIMEOUT_EXC_NAMES for error in chain):
        return LlmTimeoutError
    status = http_status_in_chain(exc)
    if status == 408:
        return LlmTimeoutError
    if status is not None and (status == 429 or status >= 500):
        return LlmServiceError
    if status is not None and 400 <= status < 500:
        return LlmRejectedError
    if any(_exc_names(error) & _UNREACHABLE_EXC_NAMES for error in chain):
        return LlmUnreachableError
    if any(is_transient_network_error(error) for error in chain):
        return LlmServiceError
    # Instructor keeps the last completion that failed to parse even when a
    # re-ask then failed on the service, so its stop reason counts only here.
    if _stop_reasons(chain) & _TRUNCATED_FINISH_REASONS:
        return LlmTruncatedError
    # A blank or aborted completion is the server failing to answer, not an
    # answer that fails validation: a retry can succeed, so it stays a
    # service failure the paper is not completed without.
    if _unanswered(chain):
        return LlmServiceError
    if any(_exc_names(error) & _INVALID_OUTPUT_EXC_NAMES for error in chain):
        return LlmInvalidOutputError
    return LlmCallError


def _bounded(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _failure_cause(error_class: type[LlmCallError], exc: BaseException) -> str:
    """A bounded description of why the call failed, without model output
    or the provider's error text.

    Validation errors quote the rejected values, so for invalid output only
    the error locations and types are kept.
    """
    if isinstance(exc, LlmCallError) and exc.cause:
        return exc.cause
    chain = _failure_chain(exc)
    if error_class is LlmTruncatedError:
        return "the response stopped at the output-token limit"
    if error_class is LlmInvalidOutputError:
        from pydantic import ValidationError

        for error in chain:
            if isinstance(error, ValidationError):
                locations = ", ".join(
                    f"{'.'.join(str(part) for part in item['loc']) or '<root>'} [{item['type']}]"
                    for item in error.errors()[:3]
                )
                return _bounded(f"{error.error_count()} validation error(s): {locations}")
            if isinstance(error, json.JSONDecodeError):
                return _bounded(f"JSONDecodeError: {error.msg} at position {error.pos}")
        return f"invalid structured output ({type(chain[-1]).__name__})"
    root = chain[-1]
    for error in chain:
        if _extract_http_status(error) is not None:
            root = error
            break
    # Not the provider's error text: it can carry account details (an
    # organization id, a masked key) into serve responses and exported
    # warnings. The error class and status say what failed.
    status = _extract_http_status(root)
    if status is not None:
        return f"{type(root).__name__}: HTTP {status}"
    return _unanswered(chain) or type(root).__name__


def llm_call_error(message: str, exc: BaseException) -> LlmCallError:
    """Wrap a failed LLM task call in the :class:`LlmCallError` that fits it.

    ``message`` names the task ("Failed to extract authors"); the cause is
    appended from the exception chain, and ``exc`` stays ``original_error``.
    """
    error_class = _classify_llm_failure(exc)
    return error_class(message, exc, cause=_failure_cause(error_class, exc))


async def _ready(value):
    """An awaitable that yields ``value``, to stand in a gather for a skipped call."""
    return value


def _raise_fanout_errors(results: Sequence[object]) -> None:
    """Propagate cancellation and protocol errors before handling ordinary failures."""
    for result in results:
        if isinstance(result, BaseException) and not isinstance(result, Exception):
            raise result
    for result in results:
        if isinstance(result, ProcessingError):
            raise result


_Response = TypeVar("_Response", bound=AbstractResponse)


def _recover_finished_response(
    exc: BaseException, response_model: type[_Response], *, task: str
) -> _Response | None:
    """Recover a finished response that Instructor rejected, or return ``None``.

    Only an invalid-output failure qualifies, never a truncation, a decoder
    abort or a service failure: the completion must be whole. The recovered
    value goes through ``response_model``'s validation like any response.
    """
    if _classify_llm_failure(exc) is not LlmInvalidOutputError:
        return None
    completion = _find_last_completion(exc)
    if completion is None or _finish_reason(completion) in {"abort", *_TRUNCATED_FINISH_REASONS}:
        return None
    from bibr.clients.structured_json import StructuredResponseError, recover_structured_object

    try:
        recovered = recover_structured_object(_completion_text(completion), response_model)
    except StructuredResponseError as invalid:
        logger.debug("Local %s recovery declined: %s", response_model.__name__, invalid.category)
        return None
    except Exception:  # noqa: BLE001 - a validator bug must not replace the typed error
        logger.debug("Local %s recovery failed", response_model.__name__, exc_info=True)
        return None
    if not isinstance(recovered.value, response_model):
        return None
    logger.warning(
        "Recovered the %s response locally after it failed validation "
        "(%d invalid backslash escape(s) repaired)",
        response_model.__name__,
        recovered.repaired_backslashes,
    )
    repaired = recovered.repaired_backslashes
    detail = (
        f"{repaired} invalid backslash escape(s) fixed"
        if repaired
        else "prose around its JSON removed"
    )
    recovered.value._repair_note = (
        f"the {task} response failed validation and was repaired locally ({detail})"
    )
    return recovered.value


def llm_failure_code(exc: BaseException) -> str:
    """The stable error code for a failed LLM call, however it was raised.

    Callers that degrade on any exception use it to label their warning: a
    typed error keeps its code, a typed processing failure its own, and a raw
    exception (``invoke_structured`` does not wrap) is classified here.
    """
    if isinstance(exc, LlmCallError):
        return exc.error_code
    if isinstance(exc, ProcessingError) and exc.error_code:
        return exc.error_code
    return _classify_llm_failure(exc).error_code


def _completion_text(completion: Any) -> str:
    """Best-effort raw text from a provider completion across shapes.

    Handles OpenAI-style ``choices[0].message`` (content, or a tool call's
    ``function.arguments`` when the JSON rode a function call), google-genai
    (``.text``), and Anthropic ``Message`` content blocks (text or a
    ``tool_use`` input). Returns ``""`` when nothing is extractable so callers
    degrade to their existing failure path rather than raising.
    """
    choices = getattr(completion, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None) or choices[0]
        content = getattr(message, "content", None)
        if isinstance(content, str) and content:
            return content
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            args = getattr(getattr(tool_calls[0], "function", None), "arguments", None)
            if isinstance(args, str) and args:
                return args
    text = getattr(completion, "text", None)
    if isinstance(text, str) and text:
        return text
    content = getattr(completion, "content", None)
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            btype = getattr(block, "type", None)
            if btype == "text":
                parts.append(getattr(block, "text", "") or "")
            elif btype == "tool_use":
                inp = getattr(block, "input", None)
                if inp is not None:
                    import json

                    parts.append(json.dumps(inp))
        joined = "".join(parts)
        if joined:
            return joined
    if isinstance(completion, str):
        return completion
    return ""


def incomplete_output_text(exc: BaseException) -> str:
    """Raw completion text carried by a truncation error, ``""`` if unavailable.

    Bridges an ``IncompleteOutputException`` (possibly wrapped) to the salvage
    utility (:func:`bibr.utils.json_salvage.salvage_array_objects`): the batched
    reference parser recovers the complete leading objects from a completion cut
    off mid-array instead of losing the whole batch.
    """
    completion = _find_last_completion(exc)
    if completion is not None:
        return _completion_text(completion)
    # The NuExtract native backend raises its own diagnostic rather than an
    # Instructor exception, so there is no ``last_completion`` to read. It
    # carries the truncated text on ``salvage_raw`` for exactly this purpose.
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        raw = getattr(cur, "salvage_raw", None)
        if isinstance(raw, str) and raw:
            return raw
        nxt = getattr(cur, "original_error", None)
        cur = nxt if isinstance(nxt, BaseException) else cur.__cause__
    return ""


# Degeneration guard for author salvage. NuExtract3-FP8 can fall into a
# repetition loop that emits the same handful of affiliation fragments as author
# objects until the token cap, so the salvage recovers hundreds of near-identical
# "authors". A real truncated byline is a modest run of DISTINCT names, so reject
# a salvage that is either too long or dominated by duplicates and let the
# empty-author re-roll take over.
_MAX_SALVAGED_AUTHORS = 64
_MIN_SALVAGED_DISTINCT_RATIO = 0.5


def _salvage_truncated_authors(exc: BaseException) -> list[AuthorLLM]:
    """Recover the complete leading authors from a truncated author completion.

    A tight-context server (e.g. NuExtract3 at ``max_model_len`` 8192) can cut
    the ``"authors": [...]`` array mid-object, raising instructor's
    ``IncompleteOutputException``. The leading objects are usually complete and
    valid, so validate them against :class:`AuthorLLM` and keep the maximal
    leading run, stopping at the first object that fails validation. Returns
    ``[]`` (no salvage) when the completion is unavailable or nothing parses —
    e.g. a non-truncation error — so the caller falls back to raising unchanged.

    Also returns ``[]`` when the salvage looks like a model degeneration (a
    repetition loop): more than ``_MAX_SALVAGED_AUTHORS`` objects, or a distinct
    ``(given, family)`` ratio below ``_MIN_SALVAGED_DISTINCT_RATIO``. A genuine
    long byline is distinct names and survives.
    """
    from pydantic import ValidationError

    from bibr.utils.json_salvage import salvage_array_objects

    raw = incomplete_output_text(exc)
    if not raw:
        return []
    salvaged: list[AuthorLLM] = []
    for obj in salvage_array_objects(raw, "authors"):
        if not isinstance(obj, dict):
            break
        try:
            salvaged.append(AuthorLLM.model_validate(obj))
        except ValidationError:
            break

    if salvaged:
        distinct = len({((a.given or "").strip(), (a.family or "").strip()) for a in salvaged})
        ratio = distinct / len(salvaged)
        if len(salvaged) > _MAX_SALVAGED_AUTHORS or ratio < _MIN_SALVAGED_DISTINCT_RATIO:
            logger.warning(
                "Author salvage looks degenerate (%d objects, %d distinct); "
                "discarding and deferring to the empty-author re-roll",
                len(salvaged),
                distinct,
            )
            return []
    return salvaged


def _is_provider_429(exc: BaseException) -> bool:
    """Detect rate-limit (429) errors across httpx, OpenAI, and Google shapes."""
    if _extract_http_status(exc) == 429:
        return True
    type_name = type(exc).__name__
    if type_name in ("ResourceExhausted", "RateLimitError"):
        return True
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if cause is not None and cause is not exc:
        return _is_provider_429(cause)
    return False


def _extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Best-effort parse of ``Retry-After`` / ``retry_delay`` from a provider error.

    Looks at:
    * httpx response headers (``retry-after``)
    * google.api_core ``ResourceExhausted`` (``retry_delay`` proto in details)
    * Wrapped ``__cause__`` / ``__context__`` chains
    """
    resp = getattr(exc, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", None)
        ra = headers.get("retry-after") if headers is not None and hasattr(headers, "get") else None
        if ra is not None:
            try:
                seconds = float(ra)
            except (TypeError, ValueError):
                pass
            else:
                # "inf", "nan" and negative values parse as floats too.
                if math.isfinite(seconds) and seconds >= 0:
                    return seconds
    details_attr = getattr(exc, "details", None)
    details = details_attr() if callable(details_attr) else details_attr
    if details:
        try:
            for d in details:
                ra = getattr(d, "retry_delay", None)
                if ra is not None:
                    seconds = getattr(ra, "seconds", 0) or 0
                    nanos = getattr(ra, "nanos", 0) or 0
                    if seconds or nanos:
                        return float(seconds) + nanos / 1e9
        except TypeError:
            pass
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if cause is not None and cause is not exc:
        return _extract_retry_after_seconds(cause)
    return None


# Credential-shaped tokens for the providers this codebase actually talks to:
# OpenAI (sk-...), Google (AIza...), the bibr-resolver (sv_...), Groq (gsk_...).
# Deliberately not a general secret-scanner — it does not attempt to catch every
# credential shape in existence (e.g. AWS AKIA... keys), only the ones that can
# plausibly appear in a bibr prompt/completion via LLM_API_KEY or similar.
_SECRET_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{8,}|sv_[A-Za-z0-9_-]{8,}|"
    r"gsk_[A-Za-z0-9_-]{8,})\b"
)


def scrub_trace_text(text: str) -> str:
    """Redact credential-shaped tokens before a prompt/completion is persisted.

    A stored trace is precisely the artifact where a stray credential would
    survive; a 2026-07-23 security audit of this repo found ~35 sites where a
    credential can surface via a repr. Called on every message and completion
    before a ``LlmTraceExport`` row is assembled — never on raw text that
    might reach a log or export unscrubbed.
    """
    return _SECRET_RE.sub("[REDACTED]", text)


def _sanitize_trace_value(value: Any) -> Any:
    """Recursively coerce *value* to JSON-safe, scrubbed primitives for a trace row.

    ``LlmTraceExport.params`` is an untyped ``dict`` (pydantic doesn't validate
    its values), so it accepts anything at construction time. Every current
    provider adapter's ``call_kwargs`` is already scalars or nested dicts of
    scalars (Google nests ``temperature`` under ``generation_config``;
    Anthropic nests ``thinking``) — this is a safety net, not a workaround for
    something happening today. Without it, a future adapter threading an Enum
    or an SDK sentinel (e.g. instructor's ``NotGiven``) into ``call_kwargs``
    would construct a valid row and only fail later at
    ``model_dump(mode="json")`` — failing the *entire file's* export, far from
    where the bad value was introduced.

    Strings are scrubbed here too: ``params`` gets no exemption from the same
    credential-shaped-token check applied to ``messages``/``raw_completion``,
    even though no current adapter puts a credential into ``call_kwargs``
    (those live only in ``build_client()``).
    """
    if isinstance(value, str):
        return scrub_trace_text(value)
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize_trace_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_trace_value(v) for v in value]
    # Unknown/non-primitive type (Enum, SDK sentinel, ...): coerce via repr
    # rather than let it ride unsanitized into a "JSON-safe" row.
    return scrub_trace_text(repr(value))


def _trace_message_text(content: Any) -> str:
    """Render a message's ``content`` as plain text for a trace row.

    Handles the post-``transform_messages`` shape used by providers with a
    transform hook (currently only Anthropic): a list of content blocks
    (``{"type": "text", "text": ..., "cache_control": {...}}``) left behind by
    cache-marker parts (:func:`bibr.clients.prompts.part`) that
    ``_flatten_content_parts`` does not join, because the ``"cache"`` key it
    looks for has already been replaced with ``"cache_control"`` by the
    transform. Without this, an Anthropic trace row's message captured Python
    repr noise (``"[{'type': 'text', 'text': ..., 'cache_control': ...}]"``)
    instead of the actual prompt text — not a security issue (scrubbing still
    ran on the repr), but it defeats the point: these rows exist to be
    training data, not a debug dump of internal message shapes.
    """
    if isinstance(content, list):
        parts = [str(p["text"]) for p in content if isinstance(p, dict) and "text" in p]
        if parts:
            return "".join(parts)
    return str(content or "")


def _build_call_kwargs(
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    settings: "GlobalSettings | None" = None,
) -> dict:
    """Build provider-specific kwargs for a ``client.create()`` call."""
    provider, provider_name = _get_provider(settings)
    kwargs = provider.call_kwargs(reasoning_effort, max_tokens)

    if reasoning_effort is not None and provider_name != "openai":
        # reasoning_effort is an OpenAI-only parameter; log when it's supplied
        # for another provider so misconfigurations don't go unnoticed.
        logger.debug("reasoning_effort=%s ignored for provider=%s", reasoning_effort, provider_name)

    return kwargs


# Attribution key for per-file usage. asyncio tasks copy the context at
# creation, so a value set inside one file's post-parse task tree is visible to
# all its nested coroutines/tasks and invisible to sibling files — making
# per-file attribution race-free on a shared LLMClient. Callers should use a
# UNIQUE key per invocation (not the bare content hash) and pop the bucket via
# ``usage_pop_file`` when done, so reprocessing the same file never
# accumulates across runs and concurrent duplicate files don't share a bucket.
_usage_file_hash: ContextVar[str | None] = ContextVar("_usage_file_hash", default=None)

# Call-site attribution for per-file usage. Set by ``track_llm_usage`` (to
# ``func.__name__``) and by ``invoke_structured(label=...)`` for callers
# outside this class. ContextVars are asyncio-task-local, so the concurrent
# ``asyncio.gather`` fan-out in ``extract_core_metadata`` stays correctly
# attributed even though all call sites share one ``LLMClient``.
_usage_label: ContextVar[str | None] = ContextVar("_usage_label", default=None)

# Usage of the labeled calls in progress in this context, innermost last.
# Each call logs its own tokens: a delta of the client-wide totals also
# counted every concurrent call that finished meanwhile.
_call_usage: ContextVar[tuple[dict[str, dict[str, int]], ...]] = ContextVar(
    "_call_usage", default=()
)

_usage_context_counter = itertools.count(1)


def new_usage_context_key(file_hash: str | None) -> str | None:
    """Unique per-invocation attribution key (``None`` when no file hash)."""
    if not file_hash:
        return None
    return f"{file_hash}#{next(_usage_context_counter)}"


@contextmanager
def usage_file_context(key: str | None):
    """Attribute LLM token usage recorded inside this context to *key*."""
    token = _usage_file_hash.set(key)
    try:
        yield
    finally:
        _usage_file_hash.reset(token)


_Client = TypeVar("_Client", bound="LLMClient")
_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")


def track_llm_usage(
    func: Callable[Concatenate[_Client, _Params], Awaitable[_Result]],
) -> Callable[Concatenate[_Client, _Params], Coroutine[Any, Any, _Result]]:
    """Decorator that logs the token usage of each call, labeled with the method name."""

    @functools.wraps(func)
    async def wrapper(self: _Client, /, *args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
        async def call() -> _Result:
            # The input is cut while the prompt is built, so the server's
            # window must be known first.
            await self.ensure_server_context()
            window = self._settings.llm.context_tokens
            try:
                return await func(self, *args, **kwargs)
            except Exception as exc:
                if not (
                    self._learn_context_window(exc, window)
                    or await self._learn_window_from_truncation(exc, window)
                ):
                    raise
            # The server rejected the prompt as longer than its context window
            # and named the window, or the answer stopped at a window bibr did
            # not know: ask again with the input cut to fit it.
            return await func(self, *args, **kwargs)

        return await self._run_labeled_call(func.__name__, call)

    return wrapper


def _flatten_content_parts(messages: list[dict]) -> list[dict]:
    """Join builder content parts (see :func:`bibr.clients.prompts.part`)
    into one string for providers whose transform did not consume them.
    Provider-native block lists (no ``"cache"`` key) pass through untouched.
    """
    out: list[dict] = []
    for msg in messages:
        content = msg.get("content")
        if (
            isinstance(content, list)
            and content
            and all(isinstance(p, dict) and "cache" in p for p in content)
        ):
            msg = {**msg, "content": "".join(p["text"] for p in content)}
        out.append(msg)
    return out


def _sha256_text(s: str) -> str:
    """Lowercase hex sha256 of the utf-8 bytes of *s*."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=64)
def _schema_json_for_type(model_cls: "type[BaseModel]") -> str:
    return json.dumps(model_cls.model_json_schema(), sort_keys=True)


@functools.lru_cache(maxsize=64)
def _schema_sha256_for_type(model_cls: "type[BaseModel]") -> str:
    return _sha256_text(
        json.dumps(model_cls.model_json_schema(), sort_keys=True, ensure_ascii=False)
    )


def _cached_schema_json(response_model: Any) -> str:
    """Canonical sorted JSON schema string, cached per Pydantic model class."""
    if isinstance(response_model, type) and hasattr(response_model, "model_json_schema"):
        return _schema_json_for_type(response_model)
    if hasattr(response_model, "model_json_schema"):
        return json.dumps(response_model.model_json_schema(), sort_keys=True)
    return ""


def _cached_schema_sha256(response_model: Any) -> str:
    """SHA-256 of the canonical JSON schema string, cached per Pydantic model class."""
    if isinstance(response_model, type) and hasattr(response_model, "model_json_schema"):
        return _schema_sha256_for_type(response_model)
    return _sha256_text(
        json.dumps(response_model.model_json_schema(), sort_keys=True, ensure_ascii=False)
    )


class InstructorBackend:
    """Default :class:`~bibr.clients.structured.StructuredBackend`: one
    structured call through the configured Instructor chat client.

    Holds the owning ``LLMClient`` (late-bound) for client construction; all
    provider dispatch (message transform, call kwargs, validation re-ask) is
    module-level machinery in this file.
    """

    _supports_dispatch_callback = True

    def __init__(
        self,
        owner: "LLMClient",
        *,
        suppress_reasoning: bool = False,
        validation_attempts: int | None = None,
    ):
        self._owner = owner
        self._suppress_reasoning = suppress_reasoning
        self._validation_attempts = validation_attempts

    async def create(
        self,
        *,
        response_model: type,
        system: str,
        messages: list[dict],
        want_completion: bool,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        client_override: Any = None,
        on_dispatch: Callable[[], None] | None = None,
        on_protocol_hashes: Callable[[dict[str, str]], None] | None = None,
    ) -> tuple[Any, Any | None]:
        client = client_override if client_override is not None else self._owner._get_client()
        provider, _ = _get_provider(self._owner._settings)
        full_messages = [{"role": "system", "content": system}] + messages
        if hasattr(provider, "transform_messages"):
            full_messages = provider.transform_messages(full_messages)
        full_messages = _flatten_content_parts(full_messages)
        if on_protocol_hashes is not None:
            # Provenance capture is a best-effort side-channel: never let a hash
            # computation failure break the actual structured-output call.
            try:
                request_document = "".join(
                    str(m["content"]) for m in full_messages if m.get("role") != "system"
                )
                on_protocol_hashes(
                    {
                        "request_document_sha256": _sha256_text(request_document),
                        "instruction_sha256": _sha256_text(str(full_messages[0]["content"])),
                        "converted_template_sha256": _cached_schema_sha256(response_model),
                    }
                )
            except Exception:  # noqa: BLE001 — provenance must not affect extraction
                logger.debug("Failed to capture instructor protocol hashes", exc_info=True)
        call_kwargs = _build_call_kwargs(
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            settings=self._owner._settings,
        )
        if self._suppress_reasoning:
            # ``reasoning_effort=None`` normally inherits the configured
            # OpenAI effort. Native recovery must explicitly omit the field:
            # otherwise the fallback is not a protocol-only change.
            call_kwargs.pop("reasoning_effort", None)
        # Instructor re-asks the model on schema-validation failures
        # (validation_retry); transient 429/5xx are excluded here — they
        # propagate to LLMClient's breaker-aware retry loop.
        validation_retry = _validation_retry(
            self._owner._settings,
            attempts=self._validation_attempts,
        )
        # Instructor annotates all providers with the OpenAI message type.
        # Keep provider-specific content blocks intact at that boundary.
        sdk_messages = cast("list[ChatCompletionMessageParam]", full_messages)
        if want_completion:
            if on_dispatch is not None:
                on_dispatch()
            result, completion = await client.create_with_completion(
                response_model=response_model,
                messages=sdk_messages,
                max_retries=validation_retry,
                **call_kwargs,
            )
            # Known limitation (see LlmTraceExport docstring): max_retries
            # above makes instructor re-ask internally on schema-validation
            # failure, so a rejected completion never reaches this line —
            # only the eventually-accepted call is ever captured here, hence
            # parsed_ok is unconditionally True and attempt is always 1.
            self._owner._record_trace(
                messages=full_messages,
                completion=completion,
                params=call_kwargs,
                parsed_ok=True,
            )
            return result, completion
        if on_dispatch is not None:
            on_dispatch()
        result = await client.create(
            response_model=response_model,
            messages=sdk_messages,
            max_retries=validation_retry,
            **call_kwargs,
        )
        return result, None


def _structured_backend_kind(settings) -> str:
    raw = getattr(settings.llm, "structured_backend", "auto").strip().lower()
    if raw in {"instructor", "nuextract-native"}:
        return raw
    if raw and raw != "auto":
        logger.warning("Unknown LLM_STRUCTURED_BACKEND=%r; falling back to Instructor", raw)
    return "instructor"


class LLMClient:
    # Endpoint whose context window was last asked for, whether its answer was
    # complete, and when an incomplete one may be asked again; see
    # ensure_server_context. The lock is loop-bound like the limiter's. Class
    # defaults, so a client built without __init__ has them too.
    _server_context_sig: tuple | None = None
    _server_context_settled: bool = False
    _server_context_retry_at: float = 0.0
    # Incomplete answers in a row, which lengthen the wait before asking again.
    _server_context_misses: int = 0
    # The kind of server the last answer named ("ollama", "llama.cpp", ...),
    # so a window learned from a rejection can move the caps for it.
    _server_kind: str | None = None
    _server_context_lock: asyncio.Lock | None = None
    _server_context_loop: asyncio.AbstractEventLoop | None = None

    def __init__(
        self,
        settings: "GlobalSettings | None" = None,
        backend: "StructuredBackend | None" = None,
    ):
        self._settings = settings if settings is not None else snapshot_settings()
        self._backend_explicit = backend is not None
        self._backend_kind: str | None = None
        self._backend: StructuredBackend = backend if backend is not None else self._make_backend()
        self._client: instructor.AsyncInstructor | None = None
        self._client_sig: tuple | None = None
        # Second, free-JSON-mode client for the empty-author / null-classification
        # re-roll (see _get_json_mode_client). Lazy-init, rebuilt on settings change.
        self._json_client: instructor.AsyncInstructor | None = None
        self._json_client_sig: tuple | None = None
        self._markdown_json_client: instructor.AsyncInstructor | None = None
        self._markdown_json_client_sig: tuple | None = None
        self._limiter: AsyncRedisRateLimiter | AsyncLocalRateLimiter | None = None
        # Guards lazy-init across concurrent first callers; otherwise both
        # coroutines pass the ``self._limiter is None`` check, both probe
        # Redis, and one of the two limiters is orphaned. Bound to the loop it
        # was created in so a client reused across loops rebuilds it.
        self._limiter_init_lock: asyncio.Lock | None = None
        self._limiter_init_loop: asyncio.AbstractEventLoop | None = None
        self._concurrency_sem: asyncio.Semaphore | None = None
        self._llm_cache: LlmResponseCache | None = None
        self._track_usage = self._settings.llm.track_usage
        self._usage: dict[str, dict[str, int]] = {}
        self._usage_by_file: dict[str, dict[str, dict[str, int]]] = {}
        # Keyed by (label, provider, model): a label used under two engines
        # within the same file must not blend one engine's stamp with the
        # other's token counts (see _label_bucket).
        self._labels_by_file: dict[str, dict[tuple[str, str, str], dict[str, int]]] = {}
        self._protocol_hashes_by_file: dict[str, dict[str, dict[str, str]]] = {}
        # Opt-in trace rows (LLM_CAPTURE_TRACE), keyed like the usage buckets
        # above. Always empty when capture is off — see _record_trace.
        self._traces_by_file: dict[str, list[dict]] = {}

        from bibr.utils.circuit_breaker import AsyncCircuitBreaker

        self._breaker = AsyncCircuitBreaker(
            failure_threshold=self._settings.cb.failure_threshold,
            reset_timeout=self._settings.cb.reset_timeout_seconds,
            name="llm",
        )

    def _make_backend(self) -> "StructuredBackend":
        kind = _structured_backend_kind(self._settings)
        self._backend_kind = kind
        if kind == "nuextract-native":
            if importlib.util.find_spec("numind") is None:
                raise ConfigurationError(
                    "LLM_STRUCTURED_BACKEND=nuextract-native needs the numind package, "
                    "which bibr no longer installs by default. Install it with "
                    "`pip install 'bibr[nuextract]'`, or unset LLM_STRUCTURED_BACKEND.",
                    problems=["LLM_STRUCTURED_BACKEND=nuextract-native needs bibr[nuextract]"],
                )
            from bibr.clients.nuextract import NuExtractNativeBackend

            logger.info(
                "LLM structured backend: NuExtract native template (model=%s)",
                self._settings.llm.model,
            )
            if self._settings.llm.capture_trace:
                # Loud, not silent: NuExtractNativeBackend has no _owner and
                # never calls _record_trace (see LlmTraceExport docstring).
                # Without this, an operator on the primary local/self-hosted
                # path believes they're collecting LoRA training data and
                # gets an empty extraction.trace — indistinguishable from
                # "off" or "nothing to capture" anywhere else in the export.
                logger.warning(
                    "LLM_CAPTURE_TRACE is on but the resolved structured backend is "
                    "nuextract-native (model=%s), which is not yet instrumented for "
                    "trace capture — extraction.trace will stay empty for calls routed "
                    "through this backend.",
                    self._settings.llm.model,
                )
            return NuExtractNativeBackend(settings=self._settings)
        return InstructorBackend(self)

    def _make_recovery_instructor_backend(self) -> "StructuredBackend":
        """Build the one-attempt, no-reasoning Instructor recovery transport."""
        return InstructorBackend(
            self,
            suppress_reasoning=True,
            validation_attempts=1,
        )

    def _supports_instructor_json_fallback(self) -> bool:
        """Pure preflight for the qualified native-to-JSON recovery route."""
        provider = self._settings.llm.provider
        base_url = self._settings.llm.base_url
        return provider.strip().lower() == "openai" and bool((base_url or "").strip())

    def _backend_protocol(
        self,
        backend: "StructuredBackend",
    ) -> Literal["nuextract-native", "instructor"]:
        """Return the protocol captured with *backend* for this logical call."""
        if self._backend_kind == "nuextract-native":
            return "nuextract-native"
        # Preserve correct behavior for callers that inject the concrete
        # native backend directly instead of selecting it through settings.
        if type(backend).__name__ == "NuExtractNativeBackend":
            return "nuextract-native"
        return "instructor"

    def _ensure_backend_current(self) -> None:
        if self._backend_explicit:
            return
        kind = _structured_backend_kind(self._settings)
        if kind != self._backend_kind:
            self._backend = self._make_backend()

    @staticmethod
    def _cap_input(
        text: str,
        settings: "GlobalSettings | None" = None,
        *,
        max_tokens: int | None = None,
    ) -> str:
        """Truncate input text to LLM_MAX_INPUT_CHARS to prevent token-cost abuse.

        When the server's context window is known (``llm.context_tokens``), also
        cut the text so it fits beside the prompt and *max_tokens* of completion
        (a quarter of the window when the call sends no cap), counting tokens
        conservatively. Without that, a long front matter in a CJK paper
        overruns a 32k-token local server and the whole call is rejected.
        """
        return LLMClient._cap_inputs([text], settings, max_tokens=max_tokens)[0]

    @staticmethod
    def _cap_inputs(
        texts: list[str],
        settings: "GlobalSettings | None" = None,
        *,
        max_tokens: int | None = None,
    ) -> list[str]:
        """:meth:`_cap_input` for the several inputs of one prompt, by need.

        Together they get LLM_MAX_INPUT_CHARS and the context budget, shared
        by need (:func:`_share_by_need`): an input shorter than an equal share
        is kept whole, and what it leaves goes to the longer ones.

        Raises :class:`_NoRoomForInputError` instead of cutting the inputs to
        fewer than ``_MIN_INPUT_BUDGET_TOKENS`` tokens, for any provider.
        """
        effective = settings if settings is not None else snapshot_settings()
        limits = _share_by_need([len(t) for t in texts], effective.llm.max_input_chars)
        cut = [t[:limit] for t, limit in zip(texts, limits, strict=True)]
        if sum(map(len, cut)) < sum(map(len, texts)):
            logger.warning(
                "LLM input truncated from %d to %d chars",
                sum(map(len, texts)),
                sum(map(len, cut)),
            )
        context = effective.llm.context_tokens
        budget = _context_budget(context, max_tokens) if context else None
        if budget is not None and sum(map(len, cut)) > budget:
            shares = _share_by_need([_token_cost(t) for t in cut], budget)
            fitted = [t[: _token_fit(t, share)] for t, share in zip(cut, shares, strict=True)]
            if sum(map(len, fitted)) < sum(map(len, cut)):
                if budget < _MIN_INPUT_BUDGET_TOKENS:
                    raise _NoRoomForInputError(
                        "Prompt not sent",
                        cause=(
                            f"the {context}-token context window leaves {budget} tokens for "
                            f"the input beside a {max_tokens or 'default'}-token completion"
                        ),
                    )
                logger.warning(
                    "LLM input truncated from %d to %d chars to fit the %d-token context",
                    sum(map(len, cut)),
                    sum(map(len, fitted)),
                    context,
                )
            cut = fitted
        return cut

    def cap_input(self, text: str, *, max_tokens: int | None = None) -> str:
        """:meth:`_cap_input` under this client's settings, which carry what
        the server allows (its context window, caps applied for it)."""
        return self._cap_input(text, self._settings, max_tokens=max_tokens)

    def input_limit(self, text: str, *, max_tokens: int | None = None) -> int:
        """How many leading characters of *text* :meth:`cap_input` keeps.

        For callers that split a long input into several prompts instead of
        cutting it.
        """
        limit = min(len(text), self._settings.llm.max_input_chars)
        context = self._settings.llm.context_tokens
        if context:
            limit = _token_fit(text[:limit], _context_budget(context, max_tokens))
        return limit

    def _server_context_signature(self) -> tuple:
        llm = self._settings.llm
        return (llm.provider, llm.base_url, llm.ollama_base_url, llm.api_key, llm.model)

    def _server_context_pending(self, sig: tuple) -> bool:
        """Whether :meth:`ensure_server_context` should ask the server now."""
        if self._server_context_sig != sig:
            return True
        if self._server_context_settled:
            return False
        return _server_context_clock() >= self._server_context_retry_at

    async def ensure_server_context(self) -> None:
        """Size inputs to a self-hosted server's context window before a prompt.

        For an ``LLM_BASE_URL`` server or the ollama provider (see
        :mod:`bibr.clients.server_context`). An endpoint is asked once, and
        concurrent first calls wait for that one answer. When the answer is
        not complete (the server is down, or Ollama's model is not loaded and
        the 16,384-token caps stand in), a later call asks again after
        ``_SERVER_CONTEXT_RETRY_SECONDS``, then after twice as long each time
        the answer is still incomplete, up to
        ``_SERVER_CONTEXT_RETRY_MAX_SECONDS``; calls that arrive while it
        asks keep the caps in place instead of waiting. Never raises.
        """
        sig = self._server_context_signature()
        if not self._server_context_pending(sig):
            return
        loop = asyncio.get_running_loop()
        if self._server_context_lock is None or self._server_context_loop is not loop:
            self._server_context_lock = asyncio.Lock()
            self._server_context_loop = loop
        lock = self._server_context_lock
        if self._server_context_sig == sig and lock.locked():
            return
        async with lock:
            if not self._server_context_pending(sig):
                return
            first = self._server_context_sig != sig
            if first:
                self._server_context_misses = 0
                self._server_kind = None
            try:
                settled = await self._fit_server_context(first=first)
            except Exception as exc:  # noqa: BLE001 - sizing must never fail a call
                logger.debug("Sizing inputs to the LLM server's context failed: %s", exc)
                settled = False
            self._server_context_sig = sig
            self._server_context_settled = settled
            # An endpoint that never says (a proxy answering 5xx on the routes
            # it does not serve) is asked less and less often, not every 30 s.
            self._server_context_misses = 0 if settled else self._server_context_misses + 1
            # The doubling stops long after the maximum is reached, so a
            # week-long outage cannot overflow the float.
            doublings = min(max(self._server_context_misses - 1, 0), 16)
            wait = min(
                _SERVER_CONTEXT_RETRY_SECONDS * 2**doublings,
                _SERVER_CONTEXT_RETRY_MAX_SECONDS,
            )
            self._server_context_retry_at = _server_context_clock() + wait

    async def _fit_server_context(self, *, first: bool) -> bool:
        """Ask the server and apply its answer; True when nothing is left to learn."""
        from bibr.clients import server_context as sc

        llm = self._settings.llm
        if sc.self_hosted_endpoint(self._settings) is None:
            return True
        user_window = "context_tokens" in llm.user_set_fields
        if first and llm.context_tokens is not None and not user_window:
            # A server bibr started set its window and caps itself.
            return True
        ollama = llm.provider.strip().lower() == "ollama"
        if ollama and user_window:
            # The user's window wins over the server's: nothing to ask.
            found: sc.ServerContext | None = sc.ServerContext("ollama", None)
        else:
            found = await sc.probe_server_context(self._settings)
            if found is None and ollama:
                found = sc.ServerContext("ollama", None)
        if found is None:
            return False
        self._server_kind = found.server
        sc.apply_server_context(llm, found)
        return found.server not in sc.FIXED_CONTEXT_SERVERS or llm.context_tokens is not None

    def _learn_context_window(self, exc: BaseException, window_before: int | None) -> bool:
        """Remember the context window a server named when it rejected a prompt.

        True when it is smaller than *window_before*, the window the failed
        call's input was cut to, so asking again with :meth:`_cap_input`
        cutting to it can succeed. Comparing with the window the call started
        under, not the current one, lets each of several concurrent calls that
        overflowed ask again, not only the first to fail.

        For an Ollama or llama.cpp server the caps move to the window too
        (:func:`~bibr.clients.server_context.apply_learned_window`), so the
        retry and later calls keep room for input beside the completion.
        """
        from bibr.clients import server_context as sc

        window = _context_window_from_error(exc)
        if window is None:
            return False
        llm = self._settings.llm
        current = llm.context_tokens
        if current is None or window < current:
            logger.warning(
                "The LLM server's context window is %d tokens; cutting long inputs to fit it",
                window,
            )
            llm.context_tokens = window
            sc.apply_learned_window(llm, self._server_kind, window)
        return window_before is None or window < window_before

    async def _learn_window_from_truncation(
        self, exc: BaseException, window_before: int | None
    ) -> bool:
        """Remember the context window an answer stopped at, read from the server.

        vLLM 0.31 rejected a prompt whose completion cap ran past the window
        with HTTP 400, naming the window (:meth:`_learn_context_window`).
        vLLM 0.32 lowers the cap to what is left instead, so the answer stops
        there and the call fails as truncated. For a call that ran without a
        known window (*window_before* ``None``: an ``LLM_BASE_URL`` server, or
        a managed one started without ``--max-model-len``), the window the
        server lists (:func:`bibr.clients.server_window.listed_window`) is
        read. True when prompt plus completion reached it, so asking again
        with :meth:`_cap_input` cutting to it can succeed. An answer that
        stopped short of the window, at the call's own cap or at a limit the
        server sets, is not explained by the window: False.
        """
        if window_before is not None or _classify_llm_failure(exc) is not LlmTruncatedError:
            return False
        usage = getattr(_find_last_completion(exc), "usage", None)
        prompt = getattr(usage, "prompt_tokens", None)
        completion = getattr(usage, "completion_tokens", None)
        if not isinstance(prompt, int) or not isinstance(completion, int):
            return False
        from bibr.clients.server_window import listed_window

        window = await listed_window(self._settings)
        if window is None or prompt + completion < window:
            return False
        current = self._settings.llm.context_tokens
        if current is None or window < current:
            logger.warning(
                "The LLM server's context window is %d tokens (from its model list), and an "
                "answer stopped at it; cutting long inputs to fit it",
                window,
            )
            self._settings.llm.context_tokens = window
        return True

    def _settings_signature(self) -> tuple:
        return (
            self._settings.llm.provider,
            self._settings.llm.base_url,
            self._settings.llm.api_key,
            self._settings.llm.model,
        )

    def _get_client(self) -> "instructor.AsyncInstructor":
        """Return the (cached) instructor async client. Rebuilds when relevant
        settings change (e.g. when a local LLM server reconfigures the
        provider mid-process)."""
        sig = self._settings_signature()
        if self._client is None:
            self._client = _create_client(settings=self._settings)
            self._client_sig = sig
        elif self._client_sig is None:
            # Client was set externally (e.g. in tests); adopt current sig as baseline.
            self._client_sig = sig
        elif self._client_sig != sig:
            self._client = _create_client(settings=self._settings)
            self._client_sig = sig
        return self._client

    def json_mode_reroll_is_distinct(self) -> bool:
        """Would a ``json_mode=True`` re-roll actually differ from the first call?

        ``_create_client`` honours ``mode_override`` for the openai provider
        only; every other adapter ignores it and hands back a client built
        exactly like the primary one. Since extraction runs at temperature 0,
        the "recovery" re-roll then re-sends a byte-identical request and gets
        the same answer — a wasted paid call on every affected paper, on the
        default (google) provider among others. Callers check this before
        spending it.
        """
        provider, _ = _get_provider(self._settings)
        return _is_openai_adapter(provider)

    def _pointer_outputs_enabled(self) -> bool:
        """``LLM_POINTER_OUTPUTS`` is on and the backend answers in free JSON.

        NuExtract's native templates copy each field out and cannot point.
        """
        if not getattr(self._settings.llm, "pointer_outputs", False):
            return False
        self._ensure_backend_current()
        return self._backend_protocol(self._backend) != "nuextract-native"

    def _get_json_mode_client(self) -> "instructor.AsyncInstructor":
        """Return a (cached) instructor client forced to free-JSON mode.

        Used for the empty-author / null-classification re-roll: a paper whose
        byline IS in the input occasionally comes back with ``authors=[]`` (and
        a null classification) under strict guided decoding, where ``[]`` is the
        grammar's minimal valid production. Re-rolling through this client drops
        that escape. For providers without a mode knob it is just an independent
        client (still a fresh re-roll). Rebuilt when relevant settings change."""
        import instructor

        sig = self._settings_signature()
        if self._json_client is None or self._json_client_sig != sig:
            self._json_client = _create_client(
                mode_override=instructor.Mode.JSON,
                settings=self._settings,
            )
            self._json_client_sig = sig
        return self._json_client

    def _get_markdown_json_client(self) -> "instructor.AsyncInstructor":
        """Validate JSON in Python without requesting a server-side grammar."""
        import instructor

        sig = self._settings_signature()
        if self._markdown_json_client is None or self._markdown_json_client_sig != sig:
            self._markdown_json_client = _create_client(
                mode_override=instructor.Mode.MD_JSON, settings=self._settings
            )
            self._markdown_json_client_sig = sig
        return self._markdown_json_client

    def _can_recover_decoder_abort(self, error: Exception, client_override: Any) -> bool:
        """Only recover explicit aborts from a custom endpoint's JSON grammar."""
        import instructor

        if not self._supports_instructor_json_fallback():
            return False
        completion = _find_last_completion(error)
        choices = getattr(completion, "choices", None)
        if not choices or getattr(choices[0], "finish_reason", None) != "abort":
            return False
        client = client_override if client_override is not None else self._get_client()
        return getattr(client, "mode", None) in {instructor.Mode.JSON_SCHEMA, instructor.Mode.JSON}

    # Number of slots in the limiter's sliding window. Sized to the
    # ``extract_core_metadata`` fan-out (title/keywords + authors +
    # classification) so the three concurrent calls don't queue serially
    # against a single-slot limiter. Average rate is preserved by scaling
    # the window proportionally.
    _BURST = 3

    @property
    def limiter(self):
        """The rate limiter, or ``None`` before the first request builds it.

        Built by :meth:`_ensure_limiter`, not here: the Redis probe must run on
        the event loop rather than block it. Mirrors ``CrossrefClient.limiter``.
        """
        return self._limiter

    async def _ensure_limiter(self) -> None:
        """Create the rate limiter on first request (Redis probe runs off-loop).

        The probe used to be a *synchronous* ``redis.Redis.ping()`` inside the
        ``limiter`` property, reached from a coroutine. ``bibr serve`` runs one
        inference worker, so a single event loop
        serves every concurrent request: a Redis that accepts the connection
        but never answers froze the whole worker, not just the caller — every
        in-flight paper stalled together (measured at 5.1 s of total freeze
        against a wedged-but-reachable Redis). ``socket_connect_timeout``
        bounds only the connect, not the command round-trip, so the read is
        bounded explicitly here as well.
        """
        if self._limiter is not None:
            return
        loop = asyncio.get_running_loop()
        if self._limiter_init_lock is None or self._limiter_init_loop is not loop:
            self._limiter_init_lock = asyncio.Lock()
            self._limiter_init_loop = loop
        async with self._limiter_init_lock:
            if self._limiter is not None:
                return
            interval = 60.0 / self._settings.llm.rate_limit_rpm
            window = interval * self._BURST
            # Providers meter quota per model, so a fleet sharing one Redis
            # only shares a budget with replicas calling the same model.
            resource_id = f"llm:{self._settings.llm.provider}:{self._settings.llm.model}"
            try:
                if not self._settings.redis.url:
                    raise RuntimeError("Redis URL not configured")
                from redis.asyncio import Redis as AsyncRedis

                from bibr.utils.rate_limiter import AsyncRedisRateLimiter

                r = AsyncRedis.from_url(
                    self._settings.redis.url,
                    socket_connect_timeout=_REDIS_PROBE_TIMEOUT,
                    socket_timeout=_REDIS_PROBE_TIMEOUT,
                )
                try:
                    await asyncio.wait_for(r.ping(), timeout=_REDIS_PROBE_TIMEOUT)
                finally:
                    await r.aclose()

                self._limiter = AsyncRedisRateLimiter(
                    redis_url=self._settings.redis.url,
                    resource_id=resource_id,
                    max_requests=self._BURST,
                    window_seconds=window,
                )
            except Exception as exc:
                from bibr.utils.rate_limiter import AsyncLocalRateLimiter

                logger.info("Redis unavailable, using local rate limiter: %s", exc)
                self._limiter = AsyncLocalRateLimiter(
                    resource_id=resource_id,
                    max_requests=self._BURST,
                    window_seconds=window,
                )

    def _concurrency_gate(self) -> "asyncio.Semaphore | contextlib.nullcontext":
        """Semaphore bounding in-flight LLM requests (``LLM_MAX_CONCURRENCY``).

        Local single-device servers (vllm-mlx simple engine) crash under
        concurrent requests and thrash unified memory with parallel KV
        caches — ``LLM_MAX_CONCURRENCY=1`` serializes them. 0 (default)
        means unlimited, preserving cloud-provider behavior.
        """
        limit = getattr(self._settings.llm, "max_concurrency", 0) or 0
        if limit <= 0:
            return contextlib.nullcontext()
        if self._concurrency_sem is None:
            self._concurrency_sem = asyncio.Semaphore(limit)
        return self._concurrency_sem

    @contextlib.asynccontextmanager
    async def _measured_concurrency_gate(self):
        """Enter the concurrency gate and record its wait even if entry fails."""
        started = time.perf_counter()
        entered = False
        try:
            async with self._concurrency_gate():
                self._record_label_metric(
                    "concurrency_wait_ms",
                    round((time.perf_counter() - started) * 1000),
                )
                entered = True
                yield
        finally:
            if not entered:
                self._record_label_metric(
                    "concurrency_wait_ms",
                    round((time.perf_counter() - started) * 1000),
                )

    @property
    def usage(self) -> dict:
        """Returns aggregate token usage metadata across all calls, keyed by model name."""
        return self._usage

    def usage_for_file(self, file_hash: str) -> dict[str, dict[str, int]]:
        """Token usage by model for calls made inside ``usage_file_context(file_hash)``."""
        return copy.deepcopy(self._usage_by_file.get(file_hash, {}))

    def usage_pop_file(self, key: str) -> dict[str, dict[str, int]]:
        """Like :meth:`usage_for_file`, but removes the bucket — callers that
        own the attribution key evict it so the per-file map stays bounded on
        long-lived (serve) clients."""
        return self._usage_by_file.pop(key, {})

    def usage_labels_pop_file(self, key: str) -> dict[tuple[str, str, str], dict[str, int]]:
        """Usage for calls attributed to *key*, keyed by ``(label, provider, model)``;
        removes the bucket."""
        return self._labels_by_file.pop(key, {})

    def protocol_hashes_pop_file(self, key: str) -> dict[str, dict[str, str]]:
        """Per-label protocol hashes for calls attributed to *key*; removes the bucket."""
        return self._protocol_hashes_by_file.pop(key, {})

    def traces_pop_file(self, key: str) -> list[dict]:
        """Opt-in trace rows for calls attributed to *key*; removes the bucket.

        Always ``[]`` when ``LLM_CAPTURE_TRACE`` is off — mirrors
        ``usage_labels_pop_file``'s pop-and-evict contract so a shared
        (serve/local) client's per-file map stays bounded."""
        return self._traces_by_file.pop(key, [])

    @property
    def resolved_structured_backend(self) -> str:
        """The structured backend actually in effect (``instructor`` | ``nuextract-native``)."""
        return self._backend_kind or _structured_backend_kind(self._settings)

    def _label_bucket(
        self, *, label: str | None = None, provider: str | None = None, model: str | None = None
    ) -> dict[str, int] | None:
        if not self._track_usage:
            return None
        file_key = _usage_file_hash.get()
        if not file_key:
            return None
        label = label or _usage_label.get() or "unlabeled"
        # Keyed by the full (label, provider, model) triple — not just label —
        # so a label used under two engines within one file gets two buckets
        # instead of one bucket whose provider/model stamp goes stale mid-file.
        key = (label, provider or self._settings.llm.provider, model or self._settings.llm.model)
        return self._labels_by_file.setdefault(file_key, {}).setdefault(
            key,
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cached_input_tokens": 0,
                "calls": 0,
            },
        )

    def _record_label_metric(self, name: str, value: int) -> None:
        bucket = self._label_bucket()
        if bucket is not None:
            bucket[name] = bucket.get(name, 0) + max(0, int(value))

    def _record_protocol_hashes(self, hashes: dict[str, str]) -> None:
        """Capture one task's request-byte hashes, first-writer-wins per label.

        First-writer-wins so a native task's fallback to Instructor does not
        overwrite the hashes of the native request that was actually sent.
        """
        if not self._track_usage:
            return
        file_key = _usage_file_hash.get()
        if not file_key:
            return
        label = _usage_label.get() or "unlabeled"
        self._protocol_hashes_by_file.setdefault(file_key, {}).setdefault(label, hashes)

    def _record_trace(
        self,
        *,
        messages: list[dict],
        completion: Any,
        params: dict,
        parsed_ok: bool,
        attempt: int = 1,
        error: str | None = None,
    ) -> None:
        """Append one opt-in trace row (``LLM_CAPTURE_TRACE``) for this call.

        Mirrors ``_record_protocol_hashes``'s file/label attribution via the
        same contextvars. Best-effort: a capture bug must never break the
        actual structured-output call, so failures here are swallowed after a
        debug log — never let trace capture take extraction down with it.
        """
        if not self._settings.llm.capture_trace:
            return
        file_key = _usage_file_hash.get()
        if not file_key:
            return
        try:
            raw: str | None = None
            finish_reason: str | None = None
            choices = getattr(completion, "choices", None) or []
            if choices:
                message = getattr(choices[0], "message", None)
                content = getattr(message, "content", None)
                raw = str(content) if content else None
                finish_reason = getattr(choices[0], "finish_reason", None)
            self._traces_by_file.setdefault(file_key, []).append(
                {
                    "label": _usage_label.get() or "unlabeled",
                    "provider": self._settings.llm.provider,
                    "model": self._settings.llm.model,
                    "messages": [
                        {**m, "content": scrub_trace_text(_trace_message_text(m.get("content")))}
                        for m in messages
                    ],
                    "raw_completion": scrub_trace_text(raw) if raw else None,
                    "parsed_ok": parsed_ok,
                    "finish_reason": finish_reason,
                    # Resolved sampling params as _build_call_kwargs produced
                    # them for this call — shape is provider-dependent (e.g.
                    # Google nests temperature under generation_config), but
                    # always the actually-resolved values, never filtered down
                    # to a "safe" subset that could drop them silently.
                    # _sanitize_trace_value makes the (untyped) dict JSON-safe
                    # and scrubs any embedded credential-shaped strings.
                    "params": _sanitize_trace_value(dict(params)),
                    "attempt": attempt,
                    "error": error,
                }
            )
        except Exception:  # noqa: BLE001 — trace capture must not affect extraction
            logger.debug("Failed to capture LLM trace row", exc_info=True)

    async def _run_labeled_call(
        self, label: str, call: Callable[[], Awaitable[_Result]]
    ) -> _Result:
        if not self._track_usage:
            return await call()
        call_usage: dict[str, dict[str, int]] = {}
        usage_token = _call_usage.set((*_call_usage.get(), call_usage))
        label_token = _usage_label.set(label)
        started = time.perf_counter()
        self._record_label_metric("logical_calls", 1)
        for metric in (
            "attempts",
            "retries",
            "failed_calls",
            "total_ms",
            "rate_limit_wait_ms",
            "concurrency_wait_ms",
            "provider_ms",
            "native_attempts",
            "instructor_attempts",
            "protocol_fallbacks",
            "protocol_fallbacks_recovered",
            "native_invalid_outputs",
            "native_invalid_empty",
            "native_invalid_non_json",
            "native_invalid_truncated",
            "native_invalid_trailing_content",
            "native_invalid_non_object",
            "native_invalid_schema_invalid",
        ):
            self._record_label_metric(metric, 0)
        try:
            return await call()
        except BaseException:
            self._record_label_metric("failed_calls", 1)
            raise
        finally:
            elapsed_ms = round((time.perf_counter() - started) * 1000)
            self._record_label_metric("total_ms", elapsed_ms)
            _usage_label.reset(label_token)
            _call_usage.reset(usage_token)
            self._log_call_usage(label, call_usage)

    async def _acquire_rate_limit(self) -> None:
        started = time.perf_counter()
        try:
            await self._ensure_limiter()
            assert self._limiter is not None  # noqa: S101 — _ensure_limiter sets it
            await self._limiter.acquire()
        finally:
            self._record_label_metric(
                "rate_limit_wait_ms",
                round((time.perf_counter() - started) * 1000),
            )

    def record_reference_usage(self, usage: dict) -> None:
        """Attribute dedicated reference-server usage to its own model and label."""
        if not self._track_usage or not self._settings.REF_LLM_MODEL:
            return
        inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if type(inp) is not int or type(out) is not int or min(inp, out) < 0:
            return
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
        self._record_usage_counts(
            input_tokens=inp,
            output_tokens=out,
            total_tokens=inp + out,
            cached_input_tokens=cached if type(cached) is int else 0,
            model_name=self._settings.REF_LLM_MODEL,
            provider="openai",
            label="parse_reference_finetuned",
        )

    def _record_usage_counts(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        cached_input_tokens: int,
        model_name: str | None = None,
        provider: str | None = None,
        label: str | None = None,
    ) -> None:
        """Record already-normalized numeric usage for one completion."""
        model_name = model_name or self._settings.llm.model
        input_tokens = max(0, int(input_tokens))
        output_tokens = max(0, int(output_tokens))
        total_tokens = max(0, int(total_tokens))
        cached_tokens = max(0, int(cached_input_tokens))

        buckets = [self._usage, *_call_usage.get()]
        file_hash = _usage_file_hash.get()
        if file_hash:
            buckets.append(self._usage_by_file.setdefault(file_hash, {}))

        for bucket in buckets:
            counts = bucket.setdefault(
                model_name,
                {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "cached_input_tokens": 0,
                },
            )
            counts["input_tokens"] += input_tokens
            counts["output_tokens"] += output_tokens
            counts["total_tokens"] += total_tokens
            counts["cached_input_tokens"] += cached_tokens

        if file_hash:
            lbucket = self._label_bucket(label=label, provider=provider, model=model_name)
            assert lbucket is not None  # noqa: S101 — file hash + tracking guarantee a bucket
            lbucket["input_tokens"] += input_tokens
            lbucket["output_tokens"] += output_tokens
            lbucket["total_tokens"] += total_tokens
            lbucket["cached_input_tokens"] += cached_tokens
            lbucket["calls"] += 1

    def _record_usage(self, completion: object) -> None:
        """Record token usage from an Instructor completion object.

        Understands three raw provider shapes:
        - OpenAI-style ``completion.usage`` (prompt_tokens/completion_tokens,
          prefix-cache hits in ``prompt_tokens_details.cached_tokens``)
        - Anthropic-style ``completion.usage`` (input_tokens/output_tokens,
          prompt-cache hits in ``cache_read_input_tokens``, cache writes in
          ``cache_creation_input_tokens``; ``input_tokens`` excludes both)
        - google-genai ``completion.usage_metadata`` (prompt_token_count/
          candidates_token_count, implicit-cache hits in
          ``cached_content_token_count``)
        """
        usage = getattr(completion, "usage", None) or getattr(completion, "usage_metadata", None)
        if usage is None:
            return

        input_tokens = _usage_tokens(usage, "input_tokens", "prompt_tokens", "prompt_token_count")
        output_tokens = _usage_tokens(
            usage, "output_tokens", "completion_tokens", "candidates_token_count"
        )
        total_tokens = _usage_tokens(usage, "total_tokens", "total_token_count")
        if _is_anthropic_usage(usage):
            # Recorded input includes cached tokens, as for the other shapes.
            input_tokens += _usage_tokens(usage, "cache_read_input_tokens")
            input_tokens += _usage_tokens(usage, "cache_creation_input_tokens")
            total_tokens = input_tokens + output_tokens
        self._record_usage_counts(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens or input_tokens + output_tokens,
            cached_input_tokens=_extract_cached_tokens(usage),
        )

    def _record_native_invalid(self, error: "BaseException") -> None:
        """Account safe usage carried by one rejected native completion."""
        category = str(getattr(error, "category", ""))
        self._record_label_metric("native_invalid_outputs", 1)
        if category in {
            "empty",
            "non_json",
            "truncated",
            "trailing_content",
            "non_object",
            "schema_invalid",
        }:
            self._record_label_metric(f"native_invalid_{category}", 1)
        if not self._track_usage:
            return
        self._record_usage_counts(
            input_tokens=getattr(error, "input_tokens", 0),
            output_tokens=getattr(error, "completion_tokens", 0),
            total_tokens=getattr(error, "total_tokens", 0),
            cached_input_tokens=getattr(error, "cached_input_tokens", 0),
        )

    def _log_call_usage(self, label: str, usage: dict[str, dict[str, int]]) -> None:
        """Log the per-model token usage of one labeled call (nested calls included)."""
        for model_name, counts in usage.items():
            if counts["total_tokens"] > 0:
                logger.info(
                    f"Token usage [{label}] model={model_name}: "
                    f"input={counts['input_tokens']}, output={counts['output_tokens']}, "
                    f"total={counts['total_tokens']}"
                )

    _RETRY_MAX_ATTEMPTS = 3
    _RETRY_BASE_DELAY = 1.0  # seconds
    # Ceiling on a provider's Retry-After hint, as for Crossref: a proxy that
    # asks for an hour would otherwise park the call until the outer timeout.
    _RETRY_AFTER_MAX = 60.0  # seconds
    # Request timeout and conflict: retried by the SDKs before bibr turned
    # their own retries off, so retried here with 429 and 5xx.
    _RETRYABLE_4XX = frozenset({408, 409})

    async def _invoke_protocol_with_retries(
        self,
        backend: "StructuredBackend",
        *,
        protocol: Literal["nuextract-native", "instructor"],
        response_model: Any,
        messages: list[dict],
        system_prompt: str,
        reasoning_effort: str | None = None,
        client_override: Any = None,
        max_tokens: int | None = None,
    ) -> Any:
        """Invoke one captured protocol/backend with transient retries only.

        Args:
            response_model: Pydantic model class for structured output.
            messages: User messages (system prompt is prepended automatically).
            system_prompt: System prompt string.
            reasoning_effort: Per-call reasoning effort override (OpenAI only).
            client_override: Use this instructor client instead of the default.
            max_tokens: Per-call output-token cap override (``None`` keeps the
                configured ``LLM_MAX_TOKENS``).

        Returns:
            A validated Pydantic model instance.
        """
        import random

        per_request = self._settings.llm.timeout_seconds
        # Multiplier sized so 3 attempts + backoff fit within the pipeline
        # timeout (Settings.pipeline.timeout, default 300 s).
        hard_timeout = per_request * 2

        last_exc: BaseException | None = None
        physical_attempts = 0
        for attempt in range(self._RETRY_MAX_ATTEMPTS):
            is_last = attempt == self._RETRY_MAX_ATTEMPTS - 1
            if attempt > 0:
                # The caller acquired one slot for this logical call; every
                # retry is a further physical request and must take its own.
                # Without this a retry storm spends budget it never acquired —
                # exactly when the provider is already rate-limiting us, and
                # exactly when a shared limiter is meant to hold the fleet back.
                await self._acquire_rate_limit()

            async def invoke_backend():
                nonlocal physical_attempts
                provider_started: float | None = None
                dispatched = False

                def record_dispatch() -> None:
                    nonlocal dispatched, physical_attempts, provider_started
                    if dispatched:
                        return
                    if physical_attempts > 0:
                        self._record_label_metric("retries", 1)
                    self._record_label_metric("attempts", 1)
                    self._record_label_metric(
                        (
                            "native_attempts"
                            if protocol == "nuextract-native"
                            else "instructor_attempts"
                        ),
                        1,
                    )
                    physical_attempts += 1
                    dispatched = True
                    provider_started = time.perf_counter()

                create_kwargs = {
                    "response_model": response_model,
                    "system": system_prompt,
                    "messages": messages,
                    "want_completion": self._track_usage,
                    "reasoning_effort": (
                        None if protocol == "nuextract-native" else reasoning_effort
                    ),
                    "max_tokens": max_tokens,
                    "client_override": client_override,
                }
                if getattr(backend, "_supports_dispatch_callback", False) is True:
                    create_kwargs["on_dispatch"] = record_dispatch
                    create_kwargs["on_protocol_hashes"] = self._record_protocol_hashes
                else:
                    # Injected/testing backends retain their existing contract:
                    # entering ``create`` is the physical call boundary.
                    record_dispatch()
                try:
                    return await backend.create(**create_kwargs)
                finally:
                    if provider_started is not None:
                        self._record_label_metric(
                            "provider_ms",
                            round((time.perf_counter() - provider_started) * 1000),
                        )

            try:
                async with self._measured_concurrency_gate():
                    async with self._breaker:
                        result, completion = await asyncio.wait_for(
                            invoke_backend(),
                            timeout=hard_timeout,
                        )
                    if completion is not None:
                        self._record_usage(completion)
                    return result
            except TimeoutError:
                last_exc = TimeoutError(
                    f"LLM call timed out after {hard_timeout}s "
                    f"(per-request timeout: {per_request}s)"
                )
                if is_last:
                    raise last_exc from None
            except (LlmRejectedError, LlmInvalidOutputError, LlmTruncatedError):
                raise
            except UpstreamServiceError as exc:
                last_exc = exc
                if is_last:
                    raise
            except Exception as exc:
                # Detect 429 across httpx (status_code=429), OpenAI
                # (RateLimitError), and Google (ResourceExhausted) shapes —
                # the SDK exception classes don't all expose .response.
                is_429 = _is_provider_429(exc)
                # Instructor wraps the SDK error, so the status is on the cause.
                status = http_status_in_chain(exc)
                # Connection resets, read timeouts and APIConnectionError carry
                # no HTTP status at all, so a status-only test re-raised them on
                # the first attempt — worst under the default google provider,
                # whose SDK sets stop_after_attempt(1), leaving exactly one
                # physical attempt for a blip.
                transient = (
                    is_429
                    or (status is not None and (status >= 500 or status in self._RETRYABLE_4XX))
                    or is_transient_network_error(exc)
                )
                if not transient:
                    # A truncation error (IncompleteOutputException) still burned
                    # tokens — its partial completion carries the usage. Record it
                    # before re-raising so llm_usage isn't understated on the
                    # degenerate call. Best-effort: never let it mask the error.
                    if self._track_usage:
                        try:
                            partial = _find_last_completion(exc)
                            if partial is not None:
                                self._record_usage(partial)
                        except Exception:  # noqa: BLE001 — usage is best-effort
                            logger.debug("Failed to record usage from partial completion")
                    raise
                last_exc = exc
                if is_last:
                    raise

            backoff = self._RETRY_BASE_DELAY * (2**attempt) + random.uniform(0, 0.5)  # noqa: S311
            retry_after = _extract_retry_after_seconds(last_exc) if last_exc else None
            if retry_after is not None:
                # Honor the provider's hint, but keep small jitter to avoid
                # synchronized stampede when many callers hit the same 429.
                delay = max(
                    backoff,
                    min(retry_after, self._RETRY_AFTER_MAX) + random.uniform(0, 0.5),  # noqa: S311
                )
            else:
                delay = backoff
            logger.warning(
                "LLM call failed (attempt %d/%d): %s — retrying in %.1fs",
                attempt + 1,
                self._RETRY_MAX_ATTEMPTS,
                last_exc,
                delay,
            )
            await asyncio.sleep(delay)

        assert last_exc is not None  # noqa: S101 — loop sets it on every retry path
        raise last_exc

    async def _invoke_with_protocol_fallback(
        self,
        *,
        backend: "StructuredBackend",
        protocol: Literal["nuextract-native", "instructor"],
        response_model: type,
        messages: list[dict],
        system_prompt: str,
        reasoning_effort: str | None,
        client_override: Any = None,
        max_tokens: int | None = None,
    ) -> Any:
        """Run a captured route, allowing at most native -> Instructor once."""
        from bibr.clients.nuextract import NuExtractInvalidOutput

        try:
            return await self._invoke_protocol_with_retries(
                backend,
                protocol=protocol,
                response_model=response_model,
                messages=messages,
                system_prompt=system_prompt,
                reasoning_effort=(None if protocol == "nuextract-native" else reasoning_effort),
                client_override=client_override,
                max_tokens=max_tokens,
            )
        except NuExtractInvalidOutput as native_error:
            if protocol != "nuextract-native":
                raise
            self._record_native_invalid(native_error)
            if not self._supports_instructor_json_fallback():
                raise
            self._record_label_metric("protocol_fallbacks", 1)
            try:
                recovery_backend = self._make_recovery_instructor_backend()
                recovery_client = self._get_json_mode_client()
                # A further physical request: it takes its own limiter slot,
                # as the decoder-abort recovery below does.
                await self._acquire_rate_limit()
                recovered = await self._invoke_protocol_with_retries(
                    recovery_backend,
                    protocol="instructor",
                    response_model=response_model,
                    messages=messages,
                    system_prompt=system_prompt,
                    reasoning_effort=None,
                    client_override=recovery_client,
                    max_tokens=max_tokens,
                )
                self._record_label_metric("protocol_fallbacks_recovered", 1)
                return recovered
            except Exception:
                # Leave the nested handler before raising so Python does not
                # retain the potentially raw-bearing fallback error as
                # ``__context__`` on the safe native diagnostic.
                logger.warning(
                    "NuExtract native recovery failed; preserving the original safe diagnostic"
                )
            native_error.__traceback__ = None
            native_error.__cause__ = None
            native_error.__context__ = None
            native_error.__suppress_context__ = True
            raise native_error from None
        except Exception as error:
            if protocol != "instructor" or not self._can_recover_decoder_abort(
                error, client_override
            ):
                raise
            # JSON mode also uses a grammar on SGLang. MD_JSON supplies the
            # schema in the prompt and still validates the complete response,
            # avoiding the same broken decoder on the recovery request.
            logger.warning("Local JSON decoder aborted; retrying with validated unconstrained JSON")
            self._record_label_metric("decoder_abort_fallbacks", 1)
            await self._acquire_rate_limit()
            try:
                recovered = await self._invoke_protocol_with_retries(
                    self._make_recovery_instructor_backend(),
                    protocol="instructor",
                    response_model=response_model,
                    messages=messages,
                    system_prompt=system_prompt,
                    reasoning_effort=None,
                    client_override=self._get_markdown_json_client(),
                    max_tokens=max_tokens,
                )
            except Exception as recovery_error:
                # The abort is the failure, not the recovery's output: a retry
                # of the call can succeed, so it stays a service failure.
                if _classify_llm_failure(recovery_error) in {
                    LlmTruncatedError,
                    LlmInvalidOutputError,
                }:
                    raise LlmServiceError(
                        "Local JSON decoder abort recovery failed",
                        recovery_error,
                        cause="the JSON decoder aborted and the unconstrained retry failed",
                    ) from recovery_error
                raise
            self._record_label_metric("decoder_abort_fallbacks_recovered", 1)
            return recovered

    @property
    def _response_cache(self) -> "LlmResponseCache | None":
        """The opt-in structured-response cache, or ``None`` when disabled."""
        if not self._settings.cache.llm:
            return None
        if self._llm_cache is None:
            from bibr.clients.llm_cache import LlmResponseCache

            self._llm_cache = LlmResponseCache(settings=self._settings)
        return self._llm_cache

    def _cache_lookup_key(
        self,
        response_model: Any,
        messages: list[dict],
        system_prompt: str,
        *,
        protocol: str,
        reasoning_effort: str | None,
        client_override: Any,
        max_tokens: int | None,
    ) -> "tuple[LlmResponseCache | None, str | None]":
        """Resolve ``(cache, key)`` for one request, or ``(None, None)``."""
        cache = self._response_cache
        if cache is None:
            return None, None
        from bibr.clients.llm_cache import provider_identity, request_key

        try:
            # Resolve inherited token limits and reasoning effort as for dispatch.
            params = _build_call_kwargs(
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                settings=self._settings,
            )
            key = request_key(
                model=self._settings.llm.model,
                schema_name=getattr(response_model, "__name__", str(response_model)),
                system=system_prompt,
                messages=messages,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                # The JSON-mode re-roll expects a different answer to identical text.
                mode=f"{protocol}:{'override' if client_override is not None else 'default'}",
                schema_json=_cached_schema_json(response_model),
                call_json=provider_identity(self._settings.llm, params),
            )
        except Exception:  # noqa: BLE001 — caching is best-effort, never fatal
            logger.debug("LLM cache key construction failed; proceeding uncached", exc_info=True)
            return None, None
        return cache, key

    def _cached_result(self, cache, key: str, response_model: Any) -> Any:
        """Return a validated cached response, or ``None`` to call live."""
        body = cache.get(key)
        if body is None:
            return None
        try:
            result = response_model.model_validate(body)
        except Exception:  # noqa: BLE001 — a stale entry is a miss, not an error
            logger.debug("Discarding unusable LLM cache entry %s", key)
            return None
        self._record_label_metric("cache_hits", 1)
        return result

    def _cache_store(self, cache, key: str, result: Any, response_model: Any) -> None:
        try:
            body = result.model_dump(mode="json")
            # Blank/omitted model output is sanitized to None, but is not an
            # explicit refusal. Preserve that distinction when validating a hit.
            if getattr(result, "_abstract_explicitly_absent", None) is False:
                for name in getattr(result, "_abstract_fields", ()):
                    if body.get(name) is None:
                        body.pop(name, None)
            cache.put(
                key,
                body,
                model=self._settings.llm.model,
                schema_name=getattr(response_model, "__name__", str(response_model)),
                label=_usage_label.get(),
            )
        except Exception:  # noqa: BLE001 — never let caching break an answer
            logger.debug("LLM cache store failed for %s", key, exc_info=True)

    async def _invoke_structured(
        self,
        response_model: Any,
        messages: list[dict],
        system_prompt: str,
        reasoning_effort: str | None = None,
        client_override: Any = None,
        max_tokens: int | None = None,
    ) -> Any:
        """Snapshot one structured route, then run bounded protocol recovery."""
        self._ensure_backend_current()
        backend = self._backend
        protocol = self._backend_protocol(backend)

        # A caller-provided Instructor client (the explicit json_mode re-roll)
        # deliberately bypasses native rather than being ignored by it.
        if protocol == "nuextract-native" and client_override is not None:
            backend = self._make_recovery_instructor_backend()
            protocol = "instructor"
            reasoning_effort = None

        from bibr.clients.nuextract import NuExtractInvalidOutput
        from bibr.models import ErrorCode

        cache, cache_key = self._cache_lookup_key(
            response_model,
            messages,
            system_prompt,
            protocol=protocol,
            reasoning_effort=reasoning_effort,
            client_override=client_override,
            max_tokens=max_tokens,
        )
        if cache is not None and cache_key is not None:
            hit = await asyncio.to_thread(self._cached_result, cache, cache_key, response_model)
            if hit is not None:
                return hit

        # Below the cache check on purpose: a hit spends no provider quota, so
        # it must not wait on a budget that exists to protect that quota — an
        # otherwise fully-cached corpus re-run would still be paced at
        # LLM_RATE_LIMIT_RPM. Callers used to acquire before building their
        # prompt; acquiring here instead keeps it one slot per dispatched
        # request while making that request the thing the slot is spent on.
        await self._acquire_rate_limit()

        try:
            result = await self._invoke_with_protocol_fallback(
                backend=backend,
                protocol=protocol,
                response_model=response_model,
                messages=messages,
                system_prompt=system_prompt,
                reasoning_effort=reasoning_effort,
                client_override=client_override,
                max_tokens=max_tokens,
            )
            if cache is not None and cache_key is not None:
                await asyncio.to_thread(self._cache_store, cache, cache_key, result, response_model)
            return result
        except NuExtractInvalidOutput as native_error:
            diagnostics = SafeLlmDiagnostics.from_native_error(native_error)
            # Parser/provider frames can retain the raw completion in locals.
            # The safe diagnostic remains as the explicit cause, but its
            # traceback and any prior chain must not cross the public boundary.
            native_error.__traceback__ = None
            native_error.__cause__ = None
            native_error.__context__ = None
            native_error.__suppress_context__ = True
            raise ProcessingError(
                "LLM returned invalid structured output",
                error_code=ErrorCode.LLM_INVALID_OUTPUT.value,
                safe_diagnostics=diagnostics,
            ) from native_error

    async def invoke_structured(
        self,
        response_model: Any,
        messages: list[dict],
        system_prompt: str,
        *,
        label: str,
        reasoning_effort: str | None = None,
        client_override: Any = None,
        max_tokens: int | None = None,
    ) -> Any:
        """Public, usage-attributed variant of _invoke_structured for callers
        outside this class (section classifier, implicit sections).

        Callers build the prompt, so they cut or split its input after
        :meth:`ensure_server_context`, with :meth:`cap_input` or
        :meth:`input_limit`.
        """

        async def invoke():
            window = self._settings.llm.context_tokens
            try:
                return await self._invoke_structured(
                    response_model,
                    messages,
                    system_prompt,
                    reasoning_effort=reasoning_effort,
                    client_override=client_override,
                    max_tokens=max_tokens,
                )
            except Exception as exc:
                # The prompt is the caller's, so it is not asked again here;
                # later prompts are cut to the window the server named.
                self._learn_context_window(exc, window)
                raise

        return await self._run_labeled_call(label, invoke)

    @track_llm_usage
    async def extract_title_keywords(
        self, text: str, file_hash: str = "unknown", *, boundary: str | None = None
    ) -> TitleKeywordsLLM:
        logger.debug(
            f"Starting LLM title/keywords extraction (hash={file_hash}, input length: {len(text)})"
        )
        if self._pointer_outputs_enabled():
            copied = await self._title_keywords_from_pointers(text, file_hash, boundary)
            if copied is not None:
                return copied
        try:
            spec = PROMPTS["title_keywords"]
            max_tokens = _task_max_tokens(self._settings, self._settings.llm.title_max_tokens)
            capped_text = self._cap_input(text, self._settings, max_tokens=max_tokens)
            boundary = boundary or fence_boundary("title_keywords", capped_text)
            result = await self._invoke_structured(
                spec.response_model,
                [{"role": "user", "content": spec.build_user(boundary=boundary, text=capped_text)}],
                spec.system,
                max_tokens=max_tokens,
            )

            logger.info(f"Successfully extracted title/keywords (hash={file_hash})")
            return cast("TitleKeywordsLLM", result)
        except ProcessingError:
            raise
        except Exception as e:
            # The anchor call alone gets local recovery: a finished response
            # with, say, LaTeX backslashes in the abstract otherwise loses the
            # whole record's title/keywords fields.
            recovered = _recover_finished_response(e, TitleKeywordsLLM, task="title/keywords")
            if recovered is not None:
                return recovered
            logger.error(
                f"LLM title/keywords extraction failed (hash={file_hash}): {e}",
                exc_info=True,
            )
            raise llm_call_error("Failed to extract title/keywords", e) from e

    async def _title_keywords_from_pointers(
        self, text: str, file_hash: str, boundary: str | None
    ) -> TitleKeywordsLLM | None:
        """The title/keywords answer with its abstract copied out of *text*
        (``LLM_POINTER_OUTPUTS``).

        ``None`` hands the paper to the verbatim call: the abstract's first and
        last words were not found in the text or mark a wrong span
        (:data:`~bibr.clients.pointer_outputs.UNUSED_ANCHORS`), or the answer
        was cut off or did not parse. A failure a re-ask cannot fix (the service
        did not answer) raises as the verbatim call would.
        """
        spec = PROMPTS["title_keywords_pointers"]
        max_tokens = _task_max_tokens(self._settings, self._settings.llm.title_max_tokens)
        capped_text = self._cap_input(text, self._settings, max_tokens=max_tokens)
        try:
            answer = await self._invoke_structured(
                spec.response_model,
                [
                    {
                        "role": "user",
                        "content": spec.build_user(
                            boundary=boundary
                            or fence_boundary("title_keywords_pointers", capped_text),
                            text=capped_text,
                        ),
                    }
                ],
                spec.system,
                max_tokens=max_tokens,
            )
        except ProcessingError:
            raise
        except Exception as e:
            answer = _recover_finished_response(e, TitleKeywordsPointerLLM, task="title/keywords")
            if answer is None:
                error = llm_call_error("Failed to extract title/keywords", e)
                if not isinstance(error, (LlmTruncatedError, LlmInvalidOutputError)):
                    logger.error(
                        f"LLM title/keywords extraction failed (hash={file_hash}): {e}",
                        exc_info=True,
                    )
                    raise error from e
                logger.warning(
                    "The pointer title/keywords answer failed (%s); asking for the "
                    "verbatim answer (hash=%s)",
                    error.error_code,
                    file_hash,
                )
                return None
        answer = cast("TitleKeywordsPointerLLM", answer)
        resolved = resolve_title_keywords(answer, capped_text)
        if resolved.response is None:
            logger.warning(
                "%s; asking for the verbatim answer (hash=%s)",
                UNUSED_ANCHORS[resolved.status],
                file_hash,
            )
            return None
        resolved.response._repair_note = answer._repair_note
        logger.info(
            "Successfully extracted title/keywords, abstract %s (hash=%s)",
            resolved.status,
            file_hash,
        )
        return resolved.response

    @track_llm_usage
    async def extract_authors(
        self,
        text: str,
        file_hash: str = "unknown",
        *,
        json_mode: bool = False,
        boundary: str | None = None,
    ) -> AuthorsLLM:
        logger.debug(
            f"Starting LLM author extraction (hash={file_hash}, input length: {len(text)}, "
            f"json_mode={json_mode})"
        )
        # The json_mode re-roll is a recovery path and stays verbatim.
        if not json_mode and self._pointer_outputs_enabled():
            expanded = await self._authors_from_pointers(text, file_hash, boundary)
            if expanded is not None:
                return expanded
        try:
            spec = PROMPTS["authors"]
            max_tokens = _task_max_tokens(self._settings, self._settings.llm.authors_max_tokens)
            capped_text = self._cap_input(text, self._settings, max_tokens=max_tokens)
            boundary = boundary or fence_boundary("authors", capped_text)
            result = await self._invoke_structured(
                spec.response_model,
                [{"role": "user", "content": spec.build_user(boundary=boundary, text=capped_text)}],
                spec.system,
                reasoning_effort=self._settings.llm.reasoning_effort_authors,
                client_override=self._get_json_mode_client() if json_mode else None,
                max_tokens=max_tokens,
            )

            logger.info(f"Successfully extracted authors (hash={file_hash})")
            return cast("AuthorsLLM", result)
        except ProcessingError:
            raise
        except Exception as e:
            # A truncated author list (IncompleteOutputException from a
            # tight-context server) usually carries complete leading authors in
            # its raw completion — recover them instead of losing the byline.
            salvaged = _salvage_truncated_authors(e)
            if salvaged:
                code = llm_failure_code(e)
                logger.warning(
                    "Author extraction failed (%s); salvaged %d leading author(s) "
                    "from the partial completion (hash=%s)",
                    code,
                    len(salvaged),
                    file_hash,
                )
                result = AuthorsLLM(authors=salvaged)
                result._salvaged_after = code
                return result
            logger.error(
                f"LLM author extraction failed (hash={file_hash}): {e}",
                exc_info=True,
            )
            raise llm_call_error("Failed to extract authors", e) from e

    async def _authors_from_pointers(
        self, text: str, file_hash: str, boundary: str | None
    ) -> AuthorsLLM | None:
        """The authors answer with each affiliation written once and numbered
        (``LLM_POINTER_OUTPUTS``), expanded back to one affiliation string per
        author.

        ``None`` hands the paper to the verbatim call, which can also salvage a
        cut-off byline: the answer was cut off, did not parse, or numbered
        affiliations without listing any. A failure a re-ask cannot fix (the
        service did not answer) raises as the verbatim call would.
        """
        spec = PROMPTS["authors_pointers"]
        max_tokens = _task_max_tokens(self._settings, self._settings.llm.authors_max_tokens)
        capped_text = self._cap_input(text, self._settings, max_tokens=max_tokens)
        try:
            answer = await self._invoke_structured(
                spec.response_model,
                [
                    {
                        "role": "user",
                        "content": spec.build_user(
                            boundary=boundary or fence_boundary("authors_pointers", capped_text),
                            text=capped_text,
                        ),
                    }
                ],
                spec.system,
                reasoning_effort=self._settings.llm.reasoning_effort_authors,
                max_tokens=max_tokens,
            )
        except ProcessingError:
            raise
        except Exception as e:
            error = llm_call_error("Failed to extract authors", e)
            if not isinstance(error, (LlmTruncatedError, LlmInvalidOutputError)):
                logger.error(f"LLM author extraction failed (hash={file_hash}): {e}", exc_info=True)
                raise error from e
            logger.warning(
                "The pointer author answer failed (%s); asking for the verbatim answer (hash=%s)",
                error.error_code,
                file_hash,
            )
            return None
        expanded = expand_authors(cast("AuthorsPointerLLM", answer))
        if expanded is None:
            logger.warning(
                "The pointer author answer numbered affiliations it did not list; "
                "asking for the verbatim answer (hash=%s)",
                file_hash,
            )
            return None
        logger.info(f"Successfully extracted authors (hash={file_hash})")
        return expanded

    @track_llm_usage
    async def extract_paper_classification(
        self,
        text: str,
        file_hash: str = "unknown",
        *,
        json_mode: bool = False,
        boundary: str | None = None,
    ) -> PaperClassificationLLM:
        logger.debug(
            f"Starting LLM paper classification (hash={file_hash}, input length: {len(text)})"
        )
        try:
            spec = PROMPTS["classification"]
            max_tokens = _task_max_tokens(
                self._settings, self._settings.llm.paper_classification_max_tokens
            )
            compact = self._cap_input(
                text[: self._settings.llm.classification_max_chars],
                self._settings,
                max_tokens=max_tokens,
            )
            boundary = boundary or fence_boundary("classification", compact)
            result = await self._invoke_structured(
                spec.response_model,
                [{"role": "user", "content": spec.build_user(boundary=boundary, text=compact)}],
                spec.system,
                client_override=self._get_json_mode_client() if json_mode else None,
                max_tokens=max_tokens,
            )

            logger.info(f"Successfully classified paper (hash={file_hash})")
            return cast("PaperClassificationLLM", result)
        except ProcessingError:
            raise
        except Exception as e:
            logger.error(
                f"LLM paper classification failed (hash={file_hash}): {e}",
                exc_info=True,
            )
            raise llm_call_error("Failed to classify paper", e) from e

    @track_llm_usage
    async def label_paper_type(
        self, title: str, abstract: str, file_hash: str = "unknown"
    ) -> PaperTypeLabel:
        """Classify a paper's paper_type from its title + abstract only.

        The paper_type-only fallback tier for the trained multitask classifier:
        when the local classifier's paper_type confidence falls below
        ``ML_PAPER_CLASSIFIER_MIN_CONFIDENCE``, core-metadata extraction
        escalates to this method. Reuses ``PROMPTS["paper_type_label"]`` +
        ``PaperTypeLabel`` (shared with evaluation/label_paper_type_llm.py) so
        the prompt never drifts.
        """
        logger.debug(f"Starting LLM paper_type labeling (hash={file_hash})")
        try:
            spec = PROMPTS["paper_type_label"]
            max_tokens = _task_max_tokens(self._settings, self._settings.llm.paper_type_max_tokens)
            # str(): the prompt has always formatted whatever it was given.
            title, abstract = self._cap_inputs(
                [str(title), str(abstract)], self._settings, max_tokens=max_tokens
            )
            result = await self._invoke_structured(
                spec.response_model,
                [{"role": "user", "content": spec.build_user(title=title, abstract=abstract)}],
                spec.system,
                max_tokens=max_tokens,
            )

            logger.info(f"Successfully labeled paper_type (hash={file_hash})")
            return cast("PaperTypeLabel", result)
        except ProcessingError:
            raise
        except Exception as e:
            logger.error(
                f"LLM paper_type labeling failed (hash={file_hash}): {e}",
                exc_info=True,
            )
            raise llm_call_error("Failed to label paper_type", e) from e

    @track_llm_usage
    async def extract_core_metadata_merged(
        self, text: str, file_hash: str = "unknown"
    ) -> CoreMetadataLLM:
        """Single-call variant of :meth:`extract_core_metadata`.

        Experimental (``LLM_MERGED_CORE_METADATA``): merges the three focused
        prompts into one call so the front-matter text is sent once instead
        of three times. Uses the authors reasoning effort — the strictest of
        the three — since author parsing is the most error-prone part.
        """
        logger.debug(
            f"Starting merged LLM core metadata extraction "
            f"(hash={file_hash}, input length: {len(text)})"
        )
        try:
            spec = PROMPTS["core_metadata"]
            capped_text = self._cap_input(text, self._settings)
            boundary = fence_boundary("core_metadata", capped_text)
            result = await self._invoke_structured(
                spec.response_model,
                [{"role": "user", "content": spec.build_user(boundary=boundary, text=capped_text)}],
                spec.system,
                reasoning_effort=self._settings.llm.reasoning_effort_authors,
            )

            logger.info(f"Successfully extracted merged core metadata (hash={file_hash})")
            return cast("CoreMetadataLLM", result)
        except ProcessingError:
            raise
        except Exception as e:
            recovered = _recover_finished_response(e, CoreMetadataLLM, task="core metadata")
            if recovered is not None:
                return recovered
            logger.error(
                f"Merged LLM core metadata extraction failed (hash={file_hash}): {e}",
                exc_info=True,
            )
            raise llm_call_error("Failed to extract core metadata", e) from e

    async def extract_core_metadata(
        self,
        text: str,
        file_hash: str = "unknown",
        *,
        authors_text: str | None = None,
        classification_text: str | None = None,
        include_classification: bool = True,
        tagged: "TaggedFrontMatter | None" = None,
    ) -> CoreMetadataLLM:
        """Run title/keywords, authors, and optional classification concurrently.

        Returns a combined CoreMetadataLLM for backward compatibility. With
        ``LLM_MERGED_CORE_METADATA`` set, its single-call schema is retained.
        Otherwise the fan-out uses two calls when ``include_classification`` is
        false, or three calls when it is true.

        ``authors_text`` / ``classification_text`` optionally carry task-specific
        context slices for the authors and classification calls (see
        ``LLM_PER_TASK_CONTEXT``); ``None`` falls back to the full ``text``.
        Title/keywords always receives the full ``text``.

        ``tagged`` is an accepted front-matter tagger answer
        (``ML_FRONT_TAGGER_MODE=primary``): each part it carries stands in for
        its call (title/keywords, authors); a part left ``None`` is asked of
        the LLM as usual. A ``sure_title`` replaces the title of the LLM's answer.
        """
        if getattr(self._settings.llm, "merged_core_metadata", False):
            try:
                return await self.extract_core_metadata_merged(text, file_hash=file_hash)
            except (LlmTruncatedError, LlmInvalidOutputError) as exc:
                # The one call carries every field. Its response fails the same
                # way on a retry, so return an empty record with every field
                # marked failed; the extractor keeps references and the rest.
                logger.warning(
                    "Merged core metadata extraction failed (hash=%s); every core field "
                    "is marked failed: %s",
                    file_hash,
                    exc,
                )
                empty = CoreMetadataLLM(authors=[])
                empty._field_failures = dict.fromkeys(CoreMetadataLLM.model_fields, exc.error_code)
                return empty

        authors_text = authors_text or text
        classification_text = classification_text or text

        logger.debug(
            f"Starting LLM core metadata extraction (hash={file_hash}, input length: {len(text)})"
        )

        # One boundary for the whole fan-out: the three calls fence the SAME
        # front-matter text, and a shared boundary keeps the fenced-document
        # prefix byte-identical so provider prompt caches can reuse it. It is
        # derived from every text the calls fence (each call embeds a prefix of
        # its text), so it occurs in none of them.
        boundary = fence_boundary("core_metadata_fanout", text, authors_text, classification_text)

        # Start all three independent extraction calls together. They share the same fenced
        # front-matter prefix for provider cache reuse.
        tagged_title = tagged.title_keywords if tagged is not None else None
        tagged_byline = tagged.byline if tagged is not None else None
        tasks = [
            _ready(tagged_title)
            if tagged_title is not None
            else self.extract_title_keywords(text, file_hash=file_hash, boundary=boundary),
            _ready(tagged_byline)
            if tagged_byline is not None
            else self.extract_authors(authors_text, file_hash=file_hash, boundary=boundary),
        ]
        if include_classification:
            tasks.append(
                self.extract_paper_classification(
                    classification_text, file_hash=file_hash, boundary=boundary
                )
            )
        results = await asyncio.gather(*tasks, return_exceptions=True)

        title_kw, authors = results[:2]
        classification = results[2] if include_classification else PaperClassificationLLM()

        # Invalid structured output is a typed protocol failure, never an
        # optional title/author/classification miss. Inspect the entire fan-out
        # before applying the ordinary upstream degradation policy.
        _raise_fanout_errors(results)

        # Response fields of a failed call, with the failure's error code.
        field_failures: dict[str, str] = {}
        # Title/keywords is the anchor of the record. When the service did not
        # answer, propagate: the paper fails, and a retry can complete it. A
        # truncated or invalid response fails the same way on every retry, so
        # keep what the other calls extracted and mark its fields failed.
        if isinstance(title_kw, BaseException):
            typed = {
                id(outcome): (
                    outcome
                    if isinstance(outcome, LlmCallError)
                    else llm_call_error(f"Failed to extract {task}", outcome)
                )
                for outcome, task in (
                    (title_kw, "title/keywords"),
                    (authors, "authors"),
                    (classification, "paper classification"),
                )
                if isinstance(outcome, BaseException)
            }
            # A partial record is kept only when no call failed for a reason a
            # retry could fix; otherwise the paper fails as it always did. A
            # prompt past the server's context window is not one: the call
            # already asked again with its input cut to the window the server
            # named, if it named a smaller one. Nor is a window with no room
            # for the input, where the prompt was not sent.
            for outcome in (title_kw, authors, classification):
                error = typed.get(id(outcome))
                if error is None or isinstance(
                    error, (LlmTruncatedError, LlmInvalidOutputError, _NoRoomForInputError)
                ):
                    continue
                if _context_window_from_error(error) is not None:
                    continue
                if error is outcome:
                    raise error
                raise error from cast(BaseException, outcome)
            title_error = typed[id(title_kw)]
            logger.warning(
                "Title/keywords extraction failed (hash=%s); keeping the other core "
                "metadata calls: %s",
                file_hash,
                title_error,
            )
            field_failures.update(
                dict.fromkeys(TitleKeywordsLLM.model_fields, title_error.error_code)
            )
            title_kw = TitleKeywordsLLM()
        # Authors failing outright (e.g. a persistent truncation the salvage
        # couldn't recover) must NOT sink the whole record. Degrade to an
        # empty list; the empty-author re-roll below gets one more recovery
        # shot before we accept it.
        if isinstance(authors, BaseException):
            logger.warning(
                "Author extraction failed (hash=%s); keeping title/keywords and "
                "attempting empty-author recovery: %s",
                file_hash,
                authors,
            )
            field_failures["authors"] = llm_failure_code(authors)
            authors = AuthorsLLM(authors=[])

        # Classification is optional — degrade gracefully
        classification_failure: str | None = None
        if isinstance(classification, BaseException):
            logger.warning(f"Paper classification failed, continuing without: {classification}")
            classification_failure = llm_failure_code(classification)
            classification = PaperClassificationLLM()

        # A schema-valid empty author list is a domain result. CoreMetadataExtractor owns the
        # single grounded recovery attempt, while this client preserves the blank response.
        authors_were_empty = not authors.authors
        if authors_were_empty:
            logger.warning(
                "Author extraction returned 0 authors (hash=%s); extractor-owned "
                "recovery may follow",
                file_hash,
            )

        classification_blank = (
            classification.paper_type is None
            and classification.oecd_domain is None
            and classification.oecd_subdomain is None
        )
        if (
            include_classification
            and authors_were_empty
            and classification_blank
            and self.json_mode_reroll_is_distinct()
        ):
            try:
                reclass = await self.extract_paper_classification(
                    classification_text, file_hash=file_hash, json_mode=True, boundary=boundary
                )
            except UpstreamServiceError as exc:
                logger.warning("Classification re-roll failed (hash=%s): %s", file_hash, exc)
                reclass = classification
            if reclass.paper_type is not None or reclass.oecd_domain is not None:
                classification = reclass
                classification_failure = None
        if classification_failure is not None:
            field_failures.update(
                dict.fromkeys(
                    ("paper_type", "oecd_domain", "oecd_subdomain"), classification_failure
                )
            )

        sure_title = tagged.sure_title if tagged is not None else None
        combined = CoreMetadataLLM.from_calls(
            title_kw,
            authors,
            classification,
            sure_title=sure_title,
            field_failures=field_failures,
            front_tagger_parts=frozenset(
                part
                for part, answer in (
                    ("title_keywords", tagged_title),
                    ("title", sure_title),
                    ("authors", tagged_byline),
                )
                if answer is not None
            ),
        )

        logger.info(f"Successfully extracted core metadata (hash={file_hash})")
        return combined

    @track_llm_usage
    async def extract_references(
        self,
        text: str,
        file_hash: str = "unknown",
        start_index: int = 1,
        expected_count: int | None = None,
    ) -> list[PaperReferenceLLM]:
        logger.debug(
            f"Starting LLM reference extraction (hash={file_hash}, input length: {len(text)})"
        )
        try:
            spec = PROMPTS["references_parse"]
            max_tokens = self._settings.REF_PARSE_MAX_TOKENS
            capped_text = self._cap_input(text, self._settings, max_tokens=max_tokens)
            boundary = fence_boundary("references_parse", capped_text)
            content = spec.build_user(boundary=boundary, text=capped_text, start_index=start_index)

            result = await self._invoke_structured(
                spec.response_model,
                [{"role": "user", "content": content}],
                spec.system,
                max_tokens=max_tokens,
            )

            extracted_refs = result.references
            expected = _expected_ref_indices(capped_text, start_index, expected_count)
            reported = [ref.index for ref in extracted_refs]
            trusted = (
                bool(expected)
                and len(set(reported)) == len(reported)
                and all(idx in expected for idx in reported)
            )
            if trusted:
                extracted_refs.sort(key=lambda r: r.index)
                if len(extracted_refs) != len(expected):
                    logger.warning(
                        f"LLM returned {len(extracted_refs)}/{len(expected)} refs in batch "
                        f"(hash={file_hash}, start_index={start_index}); "
                        "keeping LLM-reported indices"
                    )
            else:
                if extracted_refs:
                    logger.warning(
                        f"LLM-reported ref indices invalid ({reported}) — re-indexing "
                        f"positionally (hash={file_hash}, start_index={start_index})"
                    )
                # Positional repair is reliable for a complete batch numbered
                # from a different start (e.g. 1..n). A gap, reversal or repeat
                # breaks that correspondence even when the count agrees. Keep
                # guessed positions out of native links and segment backfills.
                consecutive = all(b == a + 1 for a, b in itertools.pairwise(reported))
                slipped = bool(expected) and (not consecutive or len(reported) != len(expected))
                for offset, ref in enumerate(extracted_refs):
                    ref.index = start_index + offset
                    if slipped:
                        ref.mark_index_untrusted()
            logger.info(
                f"Successfully extracted {len(extracted_refs)} references "
                f"(hash={file_hash}, start_index={start_index})"
            )
            return cast("list[PaperReferenceLLM]", extracted_refs)
        except ProcessingError:
            raise
        except Exception as e:
            logger.error(
                f"LLM reference extraction failed (hash={file_hash}): {e}",
                exc_info=True,
            )
            raise llm_call_error("Failed to extract references", e) from e

    @track_llm_usage
    async def extract_references_chunk(
        self,
        text: str,
        file_hash: str = "unknown",
    ) -> list[PaperReferenceLLM]:
        """Chunk-tolerant reference parse: *text* is a region-aligned slice of
        the reference list, not a pre-segmented numbered list. The model finds
        its own boundaries, so — unlike :meth:`extract_references` — there is
        no trusted numbered contract to validate against; every call
        re-indexes the returned refs positionally by their order in the
        response.
        """
        logger.debug(
            f"Starting LLM chunked reference extraction (hash={file_hash}, "
            f"input length: {len(text)})"
        )
        try:
            spec = PROMPTS["references_parse_chunk"]
            max_tokens = self._settings.REF_PARSE_MAX_TOKENS
            capped_text = self._cap_input(text, self._settings, max_tokens=max_tokens)
            boundary = fence_boundary("references_parse_chunk", capped_text)
            content = spec.build_user(boundary=boundary, text=capped_text)

            result = await self._invoke_structured(
                spec.response_model,
                [{"role": "user", "content": content}],
                spec.system,
                max_tokens=max_tokens,
            )

            extracted_refs = result.references
            for offset, ref in enumerate(extracted_refs):
                ref.index = offset + 1
            logger.info(
                f"Successfully extracted {len(extracted_refs)} references from chunk "
                f"(hash={file_hash})"
            )
            return cast("list[PaperReferenceLLM]", extracted_refs)
        except ProcessingError:
            raise
        except Exception as e:
            logger.error(
                f"LLM chunked reference extraction failed (hash={file_hash}): {e}",
                exc_info=True,
            )
            raise llm_call_error("Failed to extract references (chunk)", e) from e

    @track_llm_usage
    async def segment_references(self, text: str, file_hash: str = "unknown") -> list[str]:
        """Segment a references block into per-reference verbatim opening anchors.

        Cheap O(N)-output-token segmentation: the model emits one short anchor
        per reference (caller snaps them onto the text via
        :mod:`bibr.extract.anchor_snap`). Each window is rate-limited as one
        provider request, then routed through ``_invoke_structured`` so it
        shares usage tracking, breaker, concurrency gating, and retries.
        """
        logger.debug(
            f"Starting LLM reference segmentation (hash={file_hash}, input length: {len(text)})"
        )
        try:
            # Bound seg OUTPUT, not just input: window on the smaller of the input
            # budget and ref_seg_window_chars so a long bibliography is split into
            # several bounded-output calls instead of one that overruns the timeout.
            budget = min(
                self._settings.llm.max_input_chars,
                self._settings.llm.ref_seg_window_chars,
            )
            windows = _window_ref_text(text, budget)
            context = self._settings.llm.context_tokens
            if context and (fit_tokens := _context_budget(context, None)):
                # Each window is a prompt of its own: split again one that the
                # server's window cannot hold, so that asking again after the
                # server named a smaller window sends smaller windows.
                windows = [
                    piece
                    for window in windows
                    for piece in _window_ref_text(window, max(_token_fit(window, fit_tokens), 1))
                ]
            if len(windows) > _SEG_MAX_WINDOWS:
                logger.warning(
                    "Reference section spans %d windows (%d chars each); segmenting "
                    "the first %d and dropping the rest (hash=%s)",
                    len(windows),
                    budget,
                    _SEG_MAX_WINDOWS,
                    file_hash,
                )
                windows = windows[:_SEG_MAX_WINDOWS]

            # Segment each window independently, then concatenate the anchors in
            # window order. Windows partition the text on line
            # boundaries with no overlap, so no reference recurs across them; any
            # incidental repeat — including two sibling references (e.g. 2013a/2013b)
            # with byte-identical openings — is kept deliberately, because anchor_snap
            # claims a distinct text position per anchor. De-duplicating here would
            # merge such siblings into one, silently dropping a reference.
            per_window = await asyncio.gather(
                *(self._segment_window(w) for w in windows),
                return_exceptions=True,
            )
            _raise_fanout_errors(per_window)
            anchors: list[str] = []
            for result in per_window:
                if isinstance(result, BaseException):
                    raise result
                anchors.extend(result)
            logger.info(
                f"Segmented references into {len(anchors)} anchors "
                f"across {len(windows)} window(s) (hash={file_hash})"
            )
            return anchors
        except ProcessingError:
            raise
        except Exception as e:
            logger.error(
                f"LLM reference segmentation failed (hash={file_hash}): {e}",
                exc_info=True,
            )
            raise llm_call_error("Failed to segment references", e) from e

    async def _segment_window(self, window_text: str) -> list[str]:
        """LLM-segment one references window into verbatim opening anchors."""
        spec = PROMPTS["references_segment"]
        boundary = fence_boundary("references_segment", window_text)
        result = await self._invoke_structured(
            spec.response_model,
            [{"role": "user", "content": spec.build_user(boundary=boundary, text=window_text)}],
            spec.system,
        )
        return list(result.anchors)

    @track_llm_usage
    async def extract_research_integrity(
        self,
        funding_text: str,
        contributions_text: str,
        author_names: list[tuple[str, str]],
        *,
        affiliation_list: list[str],
        file_hash: str = "unknown",
    ) -> ResearchIntegrityLLM:
        """Parse structured funding + author contributions + affiliations from
        the funding statement, author-contributions statement, and affiliation
        list.

        ``author_names`` is the paper's ``(given, family)`` byline, supplied to
        help the model read abbreviated names/initials in the contributions
        statement. ``affiliation_list`` is the deduped verbatim affiliation
        strings, presented as a numbered list. Callers must skip this call when
        all three inputs are empty.
        """
        logger.debug(
            f"Starting LLM research-integrity extraction (hash={file_hash}, "
            f"funding={len(funding_text)} chars, contributions={len(contributions_text)} chars, "
            f"affiliations={len(affiliation_list)})"
        )
        try:
            spec = PROMPTS["research_integrity"]
            authors_block = (
                "\n".join(f"- {g} {f}".strip() for g, f in author_names) or "(none provided)"
            )
            affiliations_block = (
                "\n".join(f"[{i}] {t}" for i, t in enumerate(affiliation_list, start=1))
                or "(none provided)"
            )
            max_tokens = _task_max_tokens(self._settings, self._settings.llm.integrity_max_tokens)
            # The four texts share one prompt, so they share its input budget.
            funding_text, contributions_text, affiliations_block, authors_block = self._cap_inputs(
                [funding_text, contributions_text, affiliations_block, authors_block],
                self._settings,
                max_tokens=max_tokens,
            )
            blocks = {
                "funding_text": funding_text,
                "contributions_text": contributions_text,
                "affiliations_block": affiliations_block,
                "authors_block": authors_block,
            }
            # One boundary fences all four blocks, so none of them may contain it.
            boundary = fence_boundary("research_integrity", *blocks.values())
            content = spec.build_user(boundary=boundary, **blocks)
            result = await self._invoke_structured(
                spec.response_model,
                [{"role": "user", "content": content}],
                spec.system,
                max_tokens=max_tokens,
            )
            logger.info(
                f"Extracted {len(result.funding)} funder(s), "
                f"{len(result.contributions)} contribution(s), "
                f"{len(result.affiliations)} affiliation(s) (hash={file_hash})"
            )
            return cast("ResearchIntegrityLLM", result)
        except ProcessingError:
            raise
        except Exception as e:
            logger.error(
                f"LLM research-integrity extraction failed (hash={file_hash}): {e}",
                exc_info=True,
            )
            raise llm_call_error("Failed to extract research integrity", e) from e

    @track_llm_usage
    async def resolve_citations(
        self,
        ambiguous_citations: list[tuple[int, str]],
        reference_summary: list[dict],
        file_hash: str = "unknown",
        *,
        boundary: str | None = None,
    ) -> list:
        """Resolve ambiguous inline citations against the reference list using LLM.

        Args:
            ambiguous_citations: list of (text_id, citation_text) tuples
            reference_summary: list of dicts with bib_id, author, year, title
            file_hash: file hash for logging

        Returns:
            list of CitationMatch objects. A failed call raises an
            :class:`~bibr.exceptions.LlmCallError`; the caller degrades.
        """
        logger.debug(
            f"Starting LLM citation resolution (hash={file_hash}, "
            f"{len(ambiguous_citations)} candidates, {len(reference_summary)} refs)"
        )
        try:
            # Build compact reference table
            ref_lines = []
            for r in reference_summary:
                ref_lines.append(
                    f'  bib_id={r["bib_id"]}: {r["author"]} ({r["year"]}) "{r["title"]}"'
                )
            ref_block = "\n".join(ref_lines)

            # Build citation list
            cite_lines = []
            for text_id, cite_text in ambiguous_citations:
                cite_lines.append(f"  text_id={text_id}: {cite_text}")
            cite_block = "\n".join(cite_lines)

            spec = PROMPTS["citation_resolution"]
            max_tokens = _task_max_tokens(self._settings, self._settings.llm.citation_max_tokens)
            # One prompt carries both lists, so they share its input budget.
            ref_block, cite_block = self._cap_inputs(
                [ref_block, cite_block], self._settings, max_tokens=max_tokens
            )
            # One boundary fences both blocks, so neither may contain it.
            # When the caller fans out multiple Tier-3 batches for one paper,
            # passing a shared boundary keeps the cached references prefix
            # byte-identical across batches so prompt caching hits.
            if boundary is None or boundary in ref_block or boundary in cite_block:
                boundary = fence_boundary("citation_resolution", ref_block, cite_block)
            prompt = spec.build_user(boundary=boundary, ref_block=ref_block, cite_block=cite_block)

            result = await self._invoke_structured(
                spec.response_model,
                [{"role": "user", "content": prompt}],
                spec.system,
                reasoning_effort=self._settings.llm.reasoning_effort_citations,
                max_tokens=max_tokens,
            )

            matches = result.matches
            logger.info(
                f"LLM resolved {sum(1 for m in matches if m.bib_id is not None)}/{len(matches)} "
                f"citations (hash={file_hash})"
            )
            return cast("list", matches)

        except ProcessingError:
            raise
        except Exception as e:
            raise llm_call_error("Failed to resolve citations", e) from e

    @track_llm_usage
    async def extract_equations(
        self,
        sentences: list[tuple[int, str]],
        file_hash: str = "unknown",
    ) -> list:
        """Extract statistical equations from sentences using LLM.

        Args:
            sentences: list of (text_id, sentence_text) tuples
            file_hash: file hash for logging

        Returns:
            list of PaperEquation objects. A failed call raises an
            :class:`~bibr.exceptions.LlmCallError`; the caller degrades.
        """
        from bibr.paper_contents import PaperEquation

        logger.debug(
            f"Starting LLM equation extraction (hash={file_hash}, {len(sentences)} sentences)"
        )
        try:
            sent_lines = []
            text_id_map = {}
            for i, (source_id, text) in enumerate(sentences):
                sent_lines.append(f"  [{i}] (text_id={source_id}): {text}")
                text_id_map[i] = source_id
            sent_block = "\n".join(sent_lines)

            spec = PROMPTS["equations"]
            eq_max_tokens = _task_max_tokens(self._settings, self._settings.llm.equation_max_tokens)
            sent_block = self._cap_input(sent_block, self._settings, max_tokens=eq_max_tokens)
            boundary = fence_boundary("equations", sent_block)
            prompt = spec.build_user(boundary=boundary, sent_block=sent_block)

            result = await self._invoke_structured(
                spec.response_model,
                [{"role": "user", "content": prompt}],
                spec.system,
                max_tokens=eq_max_tokens,
            )

            llm_eqs = result.equations
            paper_eqs = []
            for eq in llm_eqs:
                if not (eq.lhs or "").strip() or not (eq.rhs or "").strip():
                    continue
                index = eq.sentence_index if eq.sentence_index is not None else 0
                text_id = text_id_map.get(index)
                if text_id is None:
                    continue
                paper_eqs.append(
                    PaperEquation(
                        text_id=text_id,
                        grp_id=0,  # assigned by caller
                        lhs=eq.lhs,
                        df=eq.df or "",
                        comp=eq.comp,
                        rhs=eq.rhs,
                    )
                )

            logger.info(f"LLM extracted {len(paper_eqs)} equation components (hash={file_hash})")
            return paper_eqs

        except ProcessingError:
            raise
        except Exception as e:
            raise llm_call_error("Failed to extract equations", e) from e

    async def close(self) -> None:
        """Close the rate limiter and the SDK clients, and clean up resources."""
        # A partial client may have only some of these buckets installed.
        for attr in (
            "_usage",
            "_usage_by_file",
            "_labels_by_file",
            "_protocol_hashes_by_file",
            "_traces_by_file",
        ):
            bucket = getattr(self, attr, None)
            if bucket is not None:
                bucket.clear()
        # Detach owned clients before the first await. Close every pool even
        # if the limiter fails or one of the close calls is cancelled.
        async with contextlib.AsyncExitStack() as stack:
            for attr in ("_client", "_json_client", "_markdown_json_client"):
                client = getattr(self, attr, None)
                setattr(self, attr, None)
                stack.push_async_callback(_aclose_sdk_client, getattr(client, "client", None))
            if (
                not getattr(self, "_backend_explicit", True)
                and getattr(self, "_backend_kind", None) == "nuextract-native"
            ):
                from bibr.clients.nuextract import NuExtractNativeBackend

                backend = getattr(self, "_backend", None)
                if isinstance(backend, NuExtractNativeBackend):
                    stack.push_async_callback(_aclose_sdk_client, backend._client)
                    backend._client = None
            limiter = getattr(self, "_limiter", None)
            self._limiter = None
            if limiter is not None:
                await limiter.close()
