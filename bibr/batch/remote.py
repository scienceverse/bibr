"""Remote executor: drive papers through a ``bibr serve`` async job API.

Protocol (``bibr/serve/jobs.py``): ``POST /papers/jobs`` (multipart ``file``
plus optional form options) → 202 ``{job_id, status_url}``; poll
``GET /papers/jobs/{id}`` until ``status`` is ``succeeded`` / ``failed``;
``GET /papers/jobs/{id}/result`` returns the export (or the failure with its
HTTP status). ``GET /ready`` gates the run and, when authenticated, reveals
the deployment's ``build_sha``.

Backpressure and failure policy (mirrors the bibr-training campaign script):

* **429** on submit is the serve's queue cap (``JOBS_MAX_ACTIVE``) — normal
  under load. In-flight drops to ``--min-concurrency`` and the submit waits
  up to 60 seconds plus jitter. After an hour of backpressure, the attempt
  counts as a transient failure.
* **5xx / 408 (the upload stalled on its way) / connection errors / an upstream
  OCR-LLM outage** reported by a failed job are *transient*: in-flight shrinks
  by one, the paper is retried with backoff up to ``--retries`` times, and the
  last transient code is recorded if it never recovers (resume runs it again by
  default).
* A job the serve failed with **504** ran out of its ``PIPELINE_TIMEOUT``: the
  serve is up, the paper was too slow. It is retried once (contention can
  starve a paper) without shrinking in-flight, then recorded as
  ``pipeline_timeout``.
* A finished result that fails to download (a reset connection, a 5xx, or a
  409 "not finished") is re-fetched from the same job with backoff, up to
  ``MAX_FETCH_ERRORS`` times, before the paper is re-submitted from scratch.
  A 404 means the result expired or was evicted first: like a job that
  vanishes while polled, the paper is re-submitted (``job_lost``).
* **4xx** is a property of the request (rejected upload, bad option): failed
  at once, no retry. 401/403 stops the whole run — every paper would fail —
  and resume runs the papers it failed again by default.
* An export of this bibr's schema major that the lenient reader rejects is
  recorded as ``invalid_remote_export`` and never written: in ``<out>`` it
  would fail every later tables rebuild.
* Every success grows in-flight by one, back toward ``--max-concurrency``.
* Ctrl-C stops submitting, waits ``grace`` seconds for in-flight jobs, then
  records the rest as ``failed`` / ``interrupted`` (re-run by default).
* A job the executor walks away from (re-submitted, past ``poll_timeout``,
  interrupted) gets a best-effort ``DELETE``, so a still-queued job neither
  runs for nothing nor holds a ``JOBS_MAX_ACTIVE`` slot. The serve cannot
  stop a running job yet; it answers 409 and the job finishes unread.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import random
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from bibr.batch.ledger import (
    INTERRUPTED,
    MODEL_OVERRIDE_FAILED,
    UPSTREAM_UNAVAILABLE,
    Outcome,
    bounded_text,
    utc_now_iso,
)
from bibr.batch.manifest import BatchItem
from bibr.input.supported_files import file_extension_of

logger = logging.getLogger(__name__)

TRANSIENT_HTTP = frozenset({502, 503, 504})
_OVERRIDE_FATAL = "Model override problem on the serve: "
AUTH_HTTP = frozenset({401, 403})
TERMINAL = frozenset({"succeeded", "failed"})
# Text of a failed job that describes the serve's dependencies, not the paper.
TRANSIENT_MARKERS = (
    "circuit breaker",
    "error in ocr",
    "ocr server",
    "ocr service",
    "llm server",
    "unreachable",
    "upstream",
    "connection",
    "temporarily unavailable",
)
# The serve's ``PIPELINE_TIMEOUT`` fails a job with 504: the paper was too slow.
PIPELINE_TIMEOUT = "pipeline_timeout"
MAX_POLL_ERRORS = 5
# A finished result that fails to download is fetched again from the same
# job before the paper is re-submitted from scratch.
MAX_FETCH_ERRORS = 3
MAX_POLL_INTERVAL = 15.0
# Cancelling an abandoned job is best effort: it must never hold up a
# re-submit or the Ctrl-C shutdown for long.
CANCEL_TIMEOUT = 5.0
JOB_LOST = "job_lost"
INVALID_REMOTE_EXPORT = "invalid_remote_export"
MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xml": "application/xml",
    ".nxml": "application/xml",
    ".jats": "application/xml",
    ".tar.gz": "application/gzip",
    ".tgz": "application/gzip",
    ".zip": "application/zip",
    ".html": "text/html",
    ".htm": "text/html",
    ".epub": "application/epub+zip",
}
TOKEN_ENV_VARS = ("AUTH_API_KEY", "BIBR_SERVE_TOKEN")


class TransientError(Exception):
    """A failure that says nothing about the paper — retry after a pause."""

    def __init__(
        self,
        code: str,
        detail: str,
        *,
        shrink: bool = True,
        job_id: str | None = None,
        retry_at: float | None = None,
    ):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.shrink = shrink
        self.job_id = job_id
        self.retry_at = retry_at


class PermanentError(Exception):
    """A failure that retrying would only repeat."""

    def __init__(
        self,
        code: str,
        detail: str,
        *,
        http_status: int | None = None,
        failed_stage: str | None = None,
        job_id: str | None = None,
    ):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.http_status = http_status
        self.failed_stage = failed_stage
        self.job_id = job_id


class RemoteAuthError(Exception):
    """The serve rejected the bearer token — nothing else can succeed."""


class _SubmissionDeadline(TimeoutError):
    """No new job may start. Leave the paper for resume without a verdict."""


class _StoppedError(Exception):
    """A stop signal (e.g. first Ctrl-C) arrived while waiting for readiness."""


def configured_value(env_name: str) -> str | None:
    """A setting's raw effective value: process env, then bibr's ``.env`` chain.

    The same precedence ``bibr config show`` reports (env > ``./.env`` >
    ``~/.bibr/.env``), honouring ``BIBR_DISABLE_DOTENV``, without touching the
    process-global ``Settings`` — the batch package is a library, not a
    process boundary.
    """
    from bibr.config import dotenv_disabled
    from bibr.config_cli import resolve_provenance
    from bibr.config_introspect import iter_setting_docs

    if dotenv_disabled():
        return os.environ.get(env_name, "").strip() or None
    for doc in iter_setting_docs():
        if doc.env_name == env_name:
            value = resolve_provenance(doc).value
            return (value.strip() or None) if value else None
    return None


def resolve_token(explicit: str | None = None) -> str | None:
    """``--token``, else ``AUTH_API_KEY`` / ``BIBR_SERVE_TOKEN``, else the ``.env`` setting."""
    if explicit:
        return explicit
    for name in TOKEN_ENV_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    try:
        return configured_value("AUTH_API_KEY")
    except Exception:  # noqa: BLE001 — a broken .env is reported elsewhere; no token here
        return None


def looks_transient(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in TRANSIENT_MARKERS)


@dataclass
class RemoteOptions:
    serve_url: str
    token: str | None = None
    concurrency: int = 2
    min_concurrency: int = 1
    max_concurrency: int = 4
    poll_timeout: float = 2400.0
    poll_interval: float = 4.0
    retries: int = 3
    ready_timeout: float = 900.0
    ready_interval: float = 15.0
    submit_wait_budget: float = 3600.0
    grace: float = 30.0
    form: dict[str, str] = field(default_factory=dict)
    allow_insecure_http: bool = False

    def __post_init__(self) -> None:
        self.serve_url = self.serve_url.rstrip("/")
        if self.token and not self.allow_insecure_http:
            from bibr.utils.hosts import refuse_public_plaintext

            # Every submit and poll carries the bearer token.
            refuse_public_plaintext(
                self.serve_url,
                credential="serve bearer token",
                opt_out="pass --allow-insecure-http",
            )
        self.min_concurrency = max(1, self.min_concurrency)
        self.max_concurrency = max(self.min_concurrency, self.max_concurrency)
        self.concurrency = min(max(self.concurrency, self.min_concurrency), self.max_concurrency)
        self.retries = max(0, self.retries)


class AdaptiveGate:
    """In-flight budget that shrinks on backpressure and grows on success."""

    def __init__(self, initial: int, lo: int, hi: int):
        self.lo = max(1, lo)
        self.hi = max(self.lo, hi)
        self._size = min(max(initial, self.lo), self.hi)

    @property
    def size(self) -> int:
        return self._size

    def shrink(self) -> None:
        self._size = max(self.lo, self._size - 1)

    def shrink_to_min(self) -> None:
        self._size = self.lo

    def grow(self) -> None:
        self._size = min(self.hi, self._size + 1)


OutcomeCallback = Callable[[BatchItem, Outcome], None]
SleepFn = Callable[[float], Awaitable[None]]


class RemoteExecutor:
    """Submit/poll/fetch papers against one serve with adaptive concurrency.

    ``transport``, ``sleep``, ``clock`` and ``wall`` are injectable so tests
    run against an ``httpx.MockTransport`` with a virtual clock.
    """

    def __init__(
        self,
        options: RemoteOptions,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: SleepFn | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        rng: random.Random | None = None,
    ):
        self.options = options
        self.gate = AdaptiveGate(
            options.concurrency, options.min_concurrency, options.max_concurrency
        )
        self._transport = transport
        self._sleep: SleepFn = sleep or asyncio.sleep
        self._clock = clock
        self._wall = wall
        self._rng = rng or random.Random()  # noqa: S311 — jitter only, not security
        self.ready: dict[str, Any] | None = None
        self.stats: dict[str, int] = {"submit_429": 0, "transient_retries": 0}
        self.fatal: str | None = None

    # -- HTTP plumbing ---------------------------------------------------

    def client(self) -> httpx.AsyncClient:
        headers = {"Accept-Encoding": "zstd, gzip"}
        if self.options.token:
            headers["Authorization"] = f"Bearer {self.options.token}"
        return httpx.AsyncClient(
            base_url=self.options.serve_url,
            headers=headers,
            transport=self._transport,
            http2=True,
            timeout=httpx.Timeout(60.0, read=600.0),
            follow_redirects=True,
        )

    @staticmethod
    def _decode_json(response: httpx.Response) -> Any:
        """Decode JSON response, transparently decompressing ``Content-Encoding: zstd``."""
        from bibr.utils.compression import is_zstd, zstd_decompress
        from bibr.utils.json_fast import loads_bytes

        raw = response.content
        enc = response.headers.get("content-encoding", "").lower()
        if ("zstd" in enc or is_zstd(raw)) and is_zstd(raw):
            raw = zstd_decompress(raw)
        if not raw:
            raise ValueError("empty response body")
        return loads_bytes(raw)

    def _submission_budget(self, deadline: float | None) -> float:
        """Seconds left to start a new job under the run's epoch deadline."""
        if deadline is None:
            return float("inf")
        remaining = deadline - self._wall()
        if remaining <= 0:
            raise _SubmissionDeadline("batch submission deadline reached")
        return remaining

    async def _await_or_stop(self, coro: Any, stop: asyncio.Event | None) -> Any:
        if stop is None:
            return await coro
        if stop.is_set():
            coro.close()
            raise _StoppedError("stopped before readiness")
        task = asyncio.ensure_future(coro)
        stop_task = asyncio.ensure_future(stop.wait())
        try:
            done, _ = await asyncio.wait({task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
            if stop_task in done and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                raise _StoppedError("stopped while waiting for readiness")
            return await task
        finally:
            to_await = []
            for pending in (task, stop_task):
                if not pending.done():
                    pending.cancel()
                    to_await.append(pending)
            if to_await:
                await asyncio.gather(*to_await, return_exceptions=True)

    async def wait_ready(
        self,
        client: httpx.AsyncClient,
        *,
        deadline: float | None = None,
        stop: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Wait for readiness within both the elapsed timeout and submission deadline."""
        self.ready = None
        end = self._clock() + self.options.ready_timeout
        body: dict[str, Any] = {}

        def remaining() -> float:
            budget = min(end - self._clock(), self._submission_budget(deadline))
            if budget <= 0:
                raise TimeoutError(f"serve never became ready: {body}")
            return budget

        first = True
        while True:
            if stop is not None and stop.is_set():
                raise _StoppedError("stopped while waiting for readiness")
            body = await self._await_or_stop(
                self._probe_ready(client, timeout=min(30.0, remaining())), stop
            )
            if stop is not None and stop.is_set():
                raise _StoppedError("stopped while waiting for readiness")
            budget = remaining()
            if body.get("status") == "ready":
                if not first:
                    # The serve's OCR breaker also counts failed readiness
                    # probes; give it a moment before the first submit.
                    await self._await_or_stop(self._sleep(min(2.0, budget)), stop)
                    self._submission_budget(deadline)
                self.ready = body
                return body
            if body.get("http_status") in AUTH_HTTP:
                raise RemoteAuthError(f"serve rejected the token on /ready ({body})")
            logger.warning("serve not ready (%s); waiting", json.dumps(body, default=str))
            first = False
            await self._await_or_stop(
                self._sleep(min(self.options.ready_interval, remaining())), stop
            )

    async def _probe_ready(self, client: httpx.AsyncClient, *, timeout: float) -> dict[str, Any]:
        try:
            # HTTPX timeouts apply to individual operations within the request.
            async with asyncio.timeout(timeout):
                response = await client.get("/ready", timeout=timeout)
        except (httpx.HTTPError, TimeoutError) as exc:
            return {"status": "unreachable", "error": f"{type(exc).__name__}: {exc}"[:200]}
        try:
            body = response.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        body.setdefault("status", "unknown")
        body["http_status"] = response.status_code
        return body

    # -- one paper -------------------------------------------------------

    _READ_OFFLOAD_MIN_BYTES = 1024 * 1024

    @staticmethod
    def _read_and_hash(path: Path) -> tuple[bytes, str]:
        """Read input bytes once and compute their SHA-256 digest."""
        data = path.read_bytes()
        return data, hashlib.sha256(data).hexdigest()

    async def process(
        self, client: httpx.AsyncClient, item: BatchItem, *, deadline: float | None = None
    ) -> Outcome:
        """Return the paper's :class:`Outcome`, or raise ``TimeoutError`` on a run cutoff."""
        self._submission_budget(deadline)
        started_at = utc_now_iso()
        t0 = self._clock()
        retries_used = 0
        last_transient: TransientError | None = None
        timeout_retried = False
        try:
            # One read: the hash comes from the bytes already in hand. Offload large
            # inputs (>= 1 MiB) so disk I/O + SHA-256 never stalls the event loop.
            if item.path.stat().st_size >= self._READ_OFFLOAD_MIN_BYTES:
                data, sha256 = await asyncio.to_thread(self._read_and_hash, item.path)
            else:
                data, sha256 = self._read_and_hash(item.path)
        except OSError as exc:
            return self._finish(
                Outcome("failed", error_code="unreadable_input", error=str(exc)),
                started_at,
                t0,
                sha256=None,
                size=None,
                retries=0,
            )
        size = len(data)

        for attempt in range(self.options.retries + 1):
            try:
                outcome = await self._attempt(client, item, data, deadline=deadline)
            except TransientError as exc:
                last_transient = exc
                self.stats["transient_retries"] += 1
                if exc.shrink:
                    self.gate.shrink()
                if attempt >= self.options.retries:
                    break
                retries_used += 1
                logger.warning(
                    "%s: %s (%s); retry %d/%d",
                    item.paper_id,
                    exc.code,
                    exc.detail[:120],
                    retries_used,
                    self.options.retries,
                )
                delay = self._backoff(attempt)
                if exc.retry_at is not None:
                    # Exhausting the queue budget must not shorten Retry-After.
                    delay = max(delay, exc.retry_at - self._clock())
                await self._wait_to_resubmit(delay, deadline)
                continue
            except PermanentError as exc:
                if (
                    exc.code == PIPELINE_TIMEOUT
                    and not timeout_retried
                    and attempt < self.options.retries
                ):
                    # Once more: a paper can time out only because the serve's
                    # OCR/LLM were shared with other jobs. Not backpressure,
                    # so in-flight stays; a second timeout is the paper's.
                    timeout_retried = True
                    retries_used += 1
                    logger.warning("%s: %s; retrying once", item.paper_id, exc.detail[:120])
                    await self._wait_to_resubmit(self._backoff(attempt), deadline)
                    continue
                outcome = Outcome(
                    "failed",
                    error_code=exc.code,
                    failed_stage=exc.failed_stage,
                    error=exc.detail,
                    extra={"http_status": exc.http_status, "job_id": exc.job_id},
                )
                return self._finish(
                    outcome, started_at, t0, sha256=sha256, size=size, retries=retries_used
                )
            except (asyncio.CancelledError, _SubmissionDeadline):
                raise
            except Exception as exc:  # noqa: BLE001 — one paper must never take the run down
                logger.exception("%s: unexpected client error", item.paper_id)
                outcome = Outcome(
                    "failed", error_code="client_error", error=f"{type(exc).__name__}: {exc}"
                )
                return self._finish(
                    outcome, started_at, t0, sha256=sha256, size=size, retries=retries_used
                )
            else:
                if outcome.ok:
                    self.gate.grow()
                return self._finish(
                    outcome, started_at, t0, sha256=sha256, size=size, retries=retries_used
                )

        assert last_transient is not None  # noqa: S101 — loop only exits via a transient
        outcome = Outcome(
            "failed",
            error_code=last_transient.code,
            error=last_transient.detail,
            extra={"job_id": last_transient.job_id, "transient_exhausted": True},
        )
        return self._finish(outcome, started_at, t0, sha256=sha256, size=size, retries=retries_used)

    def _finish(
        self,
        outcome: Outcome,
        started_at: str,
        t0: float,
        *,
        sha256: str | None,
        size: int | None,
        retries: int,
    ) -> Outcome:
        outcome.started_at = started_at
        outcome.finished_at = utc_now_iso()
        outcome.duration_s = max(self._clock() - t0, 0.0)
        outcome.sha256 = sha256
        outcome.size = size
        outcome.extra.setdefault("retries", retries)
        return outcome

    def _backoff(self, attempt: int) -> float:
        base: float = min(60.0, 5.0 * (2**attempt))
        return base + self._rng.uniform(0.0, 2.0)

    async def _wait_to_resubmit(self, delay: float, deadline: float | None) -> None:
        remaining = self._submission_budget(deadline)
        if delay > 0:
            await self._sleep(min(delay, remaining))

    async def _attempt(
        self, client: httpx.AsyncClient, item: BatchItem, data: bytes, *, deadline: float | None
    ) -> Outcome:
        job_id = await self._submit(client, item, data, deadline=deadline)
        try:
            body = await self._poll(client, job_id)
            succeeded = body.get("status") == "succeeded"
            export = await self._fetch_result(client, job_id) if succeeded else None
        except (Exception, asyncio.CancelledError) as exc:
            # Walking away (re-submit, poll timeout, Ctrl-C): a still-queued job
            # would run for nothing and hold a JOBS_MAX_ACTIVE slot. A lost job
            # has nothing left to cancel.
            if not (isinstance(exc, TransientError) and exc.code == JOB_LOST):
                await self._cancel(client, job_id)
            raise
        if export is not None:
            problem = _export_problem(export, item.paper_id)
            if problem:
                raise PermanentError(INVALID_REMOTE_EXPORT, problem, job_id=job_id)
            return Outcome("ok", export=export, extra={"job_id": job_id})

        error = body.get("error")
        error = error if isinstance(error, Mapping) else {"detail": str(error or "job failed")}
        message = str(error.get("message") or error.get("detail") or json.dumps(error))
        code = error.get("error_code")
        http_status: int | None = None
        text = ""
        try:
            result = await client.get(f"/papers/jobs/{job_id}/result")
            http_status = result.status_code
            text = result.text
        except httpx.HTTPError:
            pass
        if http_status == 504:
            raise PermanentError(
                PIPELINE_TIMEOUT,
                message,
                http_status=http_status,
                failed_stage=error.get("failed_stage"),
                job_id=job_id,
            )
        # ``outage``: the serve says a service or model it needs was down. An
        # older serve only says so in the message text.
        if (
            error.get("outage") is True
            or http_status in TRANSIENT_HTTP
            or looks_transient(f"{message} {text}")
        ):
            raise TransientError(UPSTREAM_UNAVAILABLE, message, job_id=job_id)
        raise PermanentError(
            str(code) if code else f"job_failed_{http_status or 'unknown'}",
            message,
            http_status=http_status,
            failed_stage=error.get("failed_stage"),
            job_id=job_id,
        )

    async def _post_job(
        self, client: httpx.AsyncClient, item: BatchItem, data: bytes, *, deadline: float | None
    ) -> httpx.Response:
        mime = MIME_TYPES.get(file_extension_of(item.path), "application/octet-stream")
        response = await client.post(
            "/papers/jobs",
            files={"file": (item.path.name, data, mime)},
            data=self.options.form,
            timeout=httpx.Timeout(180.0),
            follow_redirects=client.follow_redirects and deadline is None,
        )
        # HTTPX prepares the correct method, headers and body on each hop.
        # Check the cutoff before replaying an upload after a 307 or 308.
        redirects = 0
        while client.follow_redirects and (request := response.next_request) is not None:
            if redirects >= client.max_redirects:
                raise httpx.TooManyRedirects("Exceeded maximum allowed redirects.", request=request)
            if request.method == "POST":
                self._submission_budget(deadline)
            response = await client.send(request, follow_redirects=False, auth=None)
            redirects += 1
        return response

    async def _submit(
        self, client: httpx.AsyncClient, item: BatchItem, data: bytes, *, deadline: float | None
    ) -> str:
        budget_end = self._clock() + self.options.submit_wait_budget
        waits = 0
        retry_at = None
        while True:
            # File reads, previous requests and retry sleeps can all cross the
            # cutoff. Once sent, keep a 202 even if the response arrives late.
            self._submission_budget(deadline)
            if waits and self._clock() >= budget_end:
                raise TransientError(
                    "submit_wait_exhausted",
                    f"queue full (429) for {self.options.submit_wait_budget:.0f}s",
                    shrink=False,
                    retry_at=retry_at,
                )
            try:
                response = await self._post_job(client, item, data, deadline=deadline)
            except httpx.TransportError as exc:
                raise TransientError("connection_error", f"{type(exc).__name__}: {exc}") from exc
            status = response.status_code
            if status == 202:
                try:
                    job_id = response.json().get("job_id")
                except ValueError:
                    job_id = None
                if not job_id:
                    raise PermanentError(
                        "bad_submit_response",
                        bounded_text(response.text, 300) or "",
                        http_status=202,
                    )
                return str(job_id)
            if status == 429:
                self.stats["submit_429"] += 1
                self.gate.shrink_to_min()
                wait = _retry_after(response) or min(60.0, 5.0 * (2 ** min(waits, 4)))
                waits += 1
                now = self._clock()
                delay = wait + self._rng.uniform(0.0, 2.0)
                retry_at = now + delay
                await self._wait_to_resubmit(min(delay, budget_end - now), deadline)
                continue
            if status >= 500 or status == 408:  # 408: the upload stopped on its way
                raise TransientError(f"http_{status}", bounded_text(response.text, 300) or "")
            raise PermanentError(
                f"http_{status}", bounded_text(response.text, 500) or "", http_status=status
            )

    async def _poll(self, client: httpx.AsyncClient, job_id: str) -> dict[str, Any]:
        deadline = self._clock() + self.options.poll_timeout
        poll_target = self.options.poll_interval
        max_interval = max(poll_target, MAX_POLL_INTERVAL)
        # Progressive initial ramp: notice fast jobs promptly instead of waiting a
        # full initial poll_interval (default 4s), then settle onto the configured
        # backoff cadence. A failed or unreadable poll ends the ramp at once
        # (interval floored at poll_target): MAX_POLL_ERRORS has to cover a
        # window of serve unavailability, not six polls a quarter second apart.
        interval = min(poll_target, 0.25)
        errors = 0
        while (remaining := deadline - self._clock()) > 0:
            await self._sleep(min(interval, remaining))
            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            try:
                async with asyncio.timeout(remaining):
                    response = await client.get(
                        f"/papers/jobs/{job_id}", timeout=min(60.0, remaining)
                    )
            except TimeoutError:
                break
            except httpx.TransportError as exc:
                if self._clock() >= deadline:
                    break
                errors += 1
                if errors > MAX_POLL_ERRORS:
                    raise TransientError(
                        "connection_error", f"{type(exc).__name__}: {exc}", job_id=job_id
                    ) from exc
                interval = max(interval, poll_target)
                continue
            if self._clock() >= deadline:
                break
            status = response.status_code
            if status == 404:
                raise TransientError(JOB_LOST, "job vanished from the serve", shrink=False)
            if status >= 500:
                errors += 1
                if errors > MAX_POLL_ERRORS:
                    raise TransientError(
                        f"http_{status}", bounded_text(response.text, 300) or "", job_id=job_id
                    )
                interval = max(interval, poll_target)
                continue
            if status >= 400:
                raise PermanentError(
                    f"http_{status}",
                    bounded_text(response.text, 500) or "",
                    http_status=status,
                    job_id=job_id,
                )
            errors = 0
            try:
                body = response.json()
            except ValueError:
                interval = max(interval, poll_target)
                continue
            if isinstance(body, dict) and body.get("status") in TERMINAL:
                return body
            if interval < poll_target:
                interval = min(interval * 2.0, poll_target)
            else:
                interval = min(interval * 1.5, max_interval)
        raise PermanentError(
            "poll_timeout",
            f"job not finished after {self.options.poll_timeout:.0f}s",
            job_id=job_id,
        )

    async def _fetch_result(self, client: httpx.AsyncClient, job_id: str) -> dict[str, Any]:
        # Transient download failures retry against the same job: the result
        # is already computed, so only a persistently failing fetch falls
        # back to a full re-submit via TransientError.
        errors = 0
        while True:
            try:
                response = await client.get(f"/papers/jobs/{job_id}/result", timeout=600.0)
            except httpx.TransportError as exc:
                errors += 1
                if errors > MAX_FETCH_ERRORS:
                    raise TransientError(
                        "connection_error", f"{type(exc).__name__}: {exc}", job_id=job_id
                    ) from exc
                await self._sleep(self._backoff(errors - 1))
                continue
            status = response.status_code
            if status >= 500 or status == 409:
                errors += 1
                if errors > MAX_FETCH_ERRORS:
                    raise TransientError(
                        f"http_{status}", bounded_text(response.text, 300) or "", job_id=job_id
                    )
                await self._sleep(self._backoff(errors - 1))
                continue
            if status == 404:
                # The result expired or was evicted (a shared store keeps it
                # under its own key; a memory store drops the oldest first).
                raise TransientError(
                    JOB_LOST, "result vanished from the serve", shrink=False, job_id=job_id
                )
            if status != 200:
                raise PermanentError(
                    f"http_{status}",
                    bounded_text(response.text, 500) or "",
                    http_status=status,
                    job_id=job_id,
                )
            try:
                export = self._decode_json(response)
            except (ValueError, OSError):
                raise PermanentError(
                    "bad_result_json", "result is not JSON", job_id=job_id
                ) from None
            if not isinstance(export, dict):
                raise PermanentError(
                    "bad_result_json", "result is not a JSON object", job_id=job_id
                )
            return export

    async def poll_many(
        self, client: httpx.AsyncClient, job_ids: Sequence[str]
    ) -> tuple[dict[str, dict[str, Any]], list[str]]:
        """Query status of many jobs in one ``POST /papers/jobs/status`` call.

        Falls back to individual ``GET /papers/jobs/{id}`` calls if the server
        predates the bulk endpoint (HTTP 404/405).
        """
        ids = list(dict.fromkeys(job_ids))
        if not ids:
            return {}, []
        response = await client.post(
            "/papers/jobs/status",
            json={"job_ids": ids},
            timeout=60.0,
        )
        if response.status_code == 200:
            body = self._decode_json(response)
            if isinstance(body, dict) and isinstance(body.get("jobs"), dict):
                return body["jobs"], list(body.get("missing") or [])
        if response.status_code in (404, 405):
            jobs: dict[str, dict[str, Any]] = {}
            missing: list[str] = []
            for jid in ids:
                r = await client.get(f"/papers/jobs/{jid}", timeout=60.0)
                if r.status_code == 200:
                    jobs[jid] = self._decode_json(r)
                elif r.status_code == 404:
                    missing.append(jid)
            return jobs, missing
        response.raise_for_status()
        return {}, []

    async def _cancel(self, client: httpx.AsyncClient, job_id: str) -> None:
        """Best-effort ``DELETE`` of an abandoned job; logs, never raises.

        Only a queued job can be cancelled: a running or finished one answers
        409, an expired one 404.
        """
        try:
            response = await client.delete(f"/papers/jobs/{job_id}", timeout=CANCEL_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 — must not replace the error being raised
            logger.warning("could not cancel job %s: %s: %s", job_id, type(exc).__name__, exc)
            return
        if response.status_code in (200, 404, 409):
            logger.debug("cancel job %s: HTTP %d", job_id, response.status_code)
        else:
            logger.warning("could not cancel job %s: HTTP %d", job_id, response.status_code)

    # -- the run ---------------------------------------------------------

    async def run(
        self,
        items: Sequence[BatchItem],
        *,
        on_outcome: OutcomeCallback,
        stop: asyncio.Event | None = None,
        deadline: float | None = None,
        on_ready: Callable[[dict[str, Any]], None] | None = None,
    ) -> str:
        """Process *items*; returns ``completed`` | ``deadline`` | ``stopped``, or
        ``model_override_failed`` when the serve said a model setting of its own
        names a model that cannot be used (with :attr:`fatal` set).

        ``stop`` halts submission (Ctrl-C); in-flight jobs get ``grace``
        seconds, then are recorded as interrupted. ``deadline`` (epoch
        seconds) stops new submissions including retries. In-flight requests
        and their accepted jobs finish normally. A paper awaiting submission
        has no verdict and stays eligible for the next run.
        """
        stop = stop or asyncio.Event()
        async with self.client() as client:
            try:
                ready = await self.wait_ready(client, deadline=deadline, stop=stop)
            except _SubmissionDeadline:
                return "deadline"
            except _StoppedError:
                return "stopped"
            if on_ready is not None:
                on_ready(ready)
            pending = list(items)
            tasks: dict[asyncio.Task[Outcome], BatchItem] = {}
            stop_waiter = asyncio.ensure_future(stop.wait())
            reason = "completed"
            try:
                while pending or tasks:
                    if pending and deadline is not None and self._wall() >= deadline:
                        reason = "deadline"
                        pending.clear()
                    while pending and not stop.is_set() and len(tasks) < self.gate.size:
                        item = pending.pop(0)
                        task = asyncio.create_task(
                            self.process(client, item, deadline=deadline),
                            name=f"bibr-batch-{item.paper_id}",
                        )
                        tasks[task] = item
                    if not tasks:
                        if stop.is_set() and pending:
                            reason = "stopped"
                        break
                    done, _ = await asyncio.wait(
                        {*tasks, stop_waiter}, return_when=asyncio.FIRST_COMPLETED
                    )
                    for finished in done:
                        if finished is stop_waiter:
                            continue
                        item = tasks.pop(finished)  # type: ignore[arg-type]
                        outcome = self._record_outcome(finished, item, on_outcome)  # type: ignore[arg-type]
                        if outcome is None:
                            reason = "deadline"
                            pending.clear()
                            continue
                        if outcome.extra.get("http_status") in AUTH_HTTP:
                            self.fatal = f"serve rejected the token ({outcome.error_code})"
                            stop.set()
                        elif outcome.error_code == MODEL_OVERRIDE_FAILED:
                            # A model setting of the serve names a model that does not
                            # load: every paper would fail the same way.
                            self.fatal = f"{_OVERRIDE_FATAL}{outcome.error}"
                            stop.set()
                    if stop.is_set() and tasks:
                        await self._drain(tasks, on_outcome)
                    if stop.is_set():
                        override = (self.fatal or "").startswith(_OVERRIDE_FATAL)
                        reason = MODEL_OVERRIDE_FAILED if override else "stopped"
                        break
            except asyncio.CancelledError:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                # A job that finished while the drain waited keeps its outcome;
                # only the ones cancelled here are interrupted.
                for task, item in tasks.items():
                    self._record_outcome(task, item, on_outcome)
                raise
            finally:
                stop_waiter.cancel()
            return reason

    async def _drain(
        self, tasks: dict[asyncio.Task[Outcome], BatchItem], on_outcome: OutcomeCallback
    ) -> None:
        """Give in-flight jobs ``grace`` seconds, then cancel and record the rest."""
        done, still = await asyncio.wait(set(tasks), timeout=self.options.grace)
        for finished in done:
            self._record_outcome(finished, tasks.pop(finished), on_outcome)
        for task in still:
            task.cancel()
        if still:
            await asyncio.gather(*still, return_exceptions=True)
        for task in still:
            self._record_outcome(task, tasks.pop(task), on_outcome)

    @staticmethod
    def _record_outcome(
        task: asyncio.Task[Outcome], item: BatchItem, on_outcome: OutcomeCallback
    ) -> Outcome | None:
        """Publish a finished task unless the deadline deferred its submission."""
        if task.cancelled():
            outcome = _interrupted()
        elif isinstance(exc := task.exception(), _SubmissionDeadline):
            return None
        elif exc is not None:
            outcome = Outcome(
                "failed",
                error_code="client_error",
                error=f"{type(exc).__name__}: {exc}",
                finished_at=utc_now_iso(),
            )
        else:
            outcome = task.result()
        on_outcome(item, outcome)
        return outcome


def _interrupted() -> Outcome:
    return Outcome(
        "failed",
        error_code=INTERRUPTED,
        error="interrupted before the job finished",
        finished_at=utc_now_iso(),
    )


def _export_problem(export: dict[str, Any], paper_id: str) -> str | None:
    """Why the tables rebuild would reject *export* as the runner writes it, else ``None``.

    Mirrors ``write_batch_tables``: an export without a root
    ``schema_version`` (pre-11) or of another major is left out of the
    tables, so it is kept as before; any other is validated with the lenient
    reader, which a malformed one would fail on every later rebuild.
    """
    from pydantic import ValidationError

    from bibr.export.models import PaperExportReader
    from bibr.export.schema_artifact import SCHEMA_MAJOR

    if "schema_version" not in export:
        return None
    version = export["schema_version"]
    if isinstance(version, str) and version.split(".")[0] != SCHEMA_MAJOR:
        return None
    try:
        PaperExportReader.model_validate({**export, "paper_id": paper_id})
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "<root>"
        return (
            f"export fails the {SCHEMA_MAJOR}.x schema ({exc.error_count()} error(s)); "
            f"{where}: {first['msg']}"
        )
    return None


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        return min(60.0, max(1.0, float(raw)))
    except ValueError:
        return None
