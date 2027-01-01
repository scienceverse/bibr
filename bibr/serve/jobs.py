"""Async job API for the bibr serve layer (D1).

Submitting a large PDF and holding an HTTP connection open for the full
extraction (tens of seconds) is fragile behind proxies/load balancers. These
routes offer a fire-and-poll alternative:

  - ``POST /papers/jobs``            → 202 ``{job_id, status, status_url}``
  - ``GET  /papers/jobs/{id}``       → job status (no result body)
  - ``GET  /papers/jobs/{id}/result`` → the paper_json once succeeded
  - ``GET  /papers/jobs/{id}/references?format=`` → its reference list as
    CSL-JSON, BibTeX or RIS
  - ``DELETE /papers/jobs/{id}``     → cancel a job that is still queued

**Cancelling.** A queued job is failed at once with ``error_code``
``job_cancelled``: it stops counting against ``JOBS_MAX_ACTIVE``, its upload is
deleted (on the replica that holds it; another replica's worker skips it when it
dequeues it), and its result answers ``410``. A cancelled job reports
``status: failed``, so a client that polls for ``succeeded``/``failed`` stops
like it does for any failure. A running job cannot be stopped between pipeline
stages yet, so ``DELETE`` answers ``409`` for it.

**Duplicate uploads.** With ``JOBS_DEDUPE_INFLIGHT=true`` a ``POST`` whose file
(sha256), filename and options match a job this replica still has queued or
running returns that job instead of queueing the paper again. The active-job cap
is checked first, so at ``JOBS_MAX_ACTIVE`` a duplicate is refused with 429 too.
bibr serve has one principal (the shared API key), so this suits a single-tenant deployment; a
multi-user front end must deduplicate per user itself.

**Architecture.** Jobs persist their uploads through the same disk-backed
ingress as ``/papers/extract`` and queue only its opaque descriptor. The job
runner submits that descriptor through the inference dispatch tracker, which
owns worker dispatch and upload cleanup without rebuilding a multipart request
or forwarding caller credentials.

**Job state** lives behind the :class:`JobStore` protocol. The default
:class:`MemoryJobStore` is a process-local dict: every custom route runs in the
*one* API-server process ``bibr serve`` runs, so it is consistent without
Redis — but only for a single ``bibr serve`` instance.
``JOBS_STORE=redis`` swaps in :class:`bibr.serve.jobs_redis.RedisJobStore`,
which shares job status, results, and the active-job cap between replicas
behind a load balancer: any replica answers status/result polls for a job that
another replica accepted. Upload bytes and execution still belong to the
replica that received the upload (its ``UploadStore`` and ``JobDispatcher``
are process-local), and the job record carries that replica's id. Handing
queued work to a different replica (a shared queue) is a separate design.

The store protocol reports backend outages as :class:`JobStoreUnavailableError`;
the routes translate it into ``503 {"detail": "job store unavailable"}`` and
the runner logs (never raises) when it cannot record a state transition.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import os
import re
import socket
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, Protocol

from fastapi import HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response

from bibr.config import Settings
from bibr.serve.admission import release_spool_slot
from bibr.serve.ingress import (
    MULTIPART_OPENAPI_EXTRA,
    EmptyUploadError,
    InferenceDispatchTracker,
    InvalidMultipartError,
    InvalidUploadOptionError,
    StoredUpload,
    UploadStorageError,
    UploadStore,
    UploadTooLargeError,
    bounded_upload_filename,
    parse_multipart_request,
    persist_upload_pair,
)

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger("bibr.serve.jobs")

# Job statuses that count against the active cap (not yet terminal).
_ACTIVE_STATUSES = frozenset({"queued", "running"})

_STORE_UNAVAILABLE_DETAIL = "job store unavailable"
# Recorded on jobs the owning replica abandons at shutdown (queued ones lose their
# upload; running ones lose their inference task). 503 tells the client to resubmit.
_SHUTDOWN_ERROR = {"detail": "replica shut down before the job finished"}
# Recorded on a job cancelled while it waited in the queue. It is an ordinary failure,
# so every client that polls for succeeded/failed stops; its result answers 410 Gone.
CANCELLED_ERROR = {"detail": "job cancelled before it started", "error_code": "job_cancelled"}
CANCELLED_HTTP_STATUS = 410
# Results from this size up are gzipped by the result route itself (see job_result).
# Matches GZIP_MIN_BYTES (1000) so RedisJobStore serves stored gzip directly for
# [1 KiB, 64 KiB) instead of decompressing and re-compressing on the event loop.
_RESULT_GZIP_MIN_BYTES = 1000
# Maximum job_ids accepted per bulk status/results request.
BULK_JOBS_MAX_IDS = 500
_BAD_JOB_IDS_DETAIL = "job_ids must be non-empty strings of valid Unicode text"
# A job id fit for a download's file name (ids are uuid hex).
_SAFE_FILE_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class JobCapacityError(Exception):
    """Raised by :meth:`JobStore.create` when the active-job cap is reached."""


class JobStoreUnavailableError(Exception):
    """The backing job store could not be reached (or answer) within its timeout.

    Only shared stores raise it; the memory store never does. Routes map it to
    ``503``; the runner logs it, and the record's owner lease lets another replica
    fail what it left behind.
    """


def default_replica_id() -> str:
    """``<hostname>:<pid>`` — distinct per ``bibr serve`` process by construction."""
    return f"{socket.gethostname()}:{os.getpid()}"


def _iso(wall: float | None) -> str | None:
    """UTC ISO-8601 for a wall-clock epoch seconds value (None passes through)."""
    if wall is None:
        return None
    return datetime.fromtimestamp(wall, tz=UTC).isoformat()


@dataclass
class Job:
    """A single async extraction job.

    The memory store records monotonic timestamps next to the wall ones and
    derives durations and TTL from them (immune to wall-clock jumps). A shared
    store can only exchange wall timestamps between replicas, so when the
    monotonic fields are ``None`` durations fall back to the wall clock. The
    ISO fields surfaced to clients always come from the wall timestamps.
    """

    job_id: str
    filename: str
    status: str = "queued"  # queued | running | succeeded | failed
    created_mono: float | None = None
    created_wall: float = 0.0
    started_mono: float | None = None
    started_wall: float | None = None
    finished_mono: float | None = None
    finished_wall: float | None = None
    http_status: int | None = None
    error: dict | None = None  # {kind?, detail}
    # The replica (``JOBS_REPLICA_ID``) whose dispatcher executes the job.
    replica: str | None = None
    # The paper_json, rendered once at completion exactly as ``JSONResponse`` would
    # render it. Keeping the encoded body (not the dict) makes the result's memory
    # cost a plain byte count, which is what the retention budget is charged in.
    result_json: bytes | None = field(default=None, repr=False)
    # Encoded-result byte count for a status-only read that left the body behind
    # (shared stores); the memory store derives it from ``result_json``.
    result_size_hint: int | None = field(default=None, repr=False)
    # Optional pre-wrapped RFC-1952 gzip bytes produced without recompression by
    # shared stores when serving gzip-capable ``/result`` requests.
    result_gzip: bytes | None = field(default=None, repr=False)
    # Optional Zstandard-compressed JSON bytes stored directly by memory/Redis
    # stores for zero-recompress ``Accept-Encoding: zstd`` responses and ~8-10×
    # lower in-memory/Redis retention footprint.
    result_zstd: bytes | None = field(default=None, repr=False)
    task: object | None = field(default=None, repr=False)  # asyncio.Task ref

    def raw_json_bytes(self) -> bytes | None:
        """Return uncompressed UTF-8 JSON bytes, decompressing ``result_zstd`` if needed."""
        if self.result_json is not None:
            return self.result_json
        if self.result_zstd is not None:
            from bibr.utils.compression import zstd_decompress

            return zstd_decompress(self.result_zstd)
        return None

    @property
    def result(self) -> dict | None:
        """The paper JSON, decoded on demand (tests and introspection only)."""
        raw = self.raw_json_bytes()
        if raw is None:
            return None
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("Stored job result must be a JSON object")
        return payload

    @property
    def result_size(self) -> int:
        """Bytes this job's result holds in the store (0 for failed/unfinished jobs)."""
        if self.result_json is not None:
            return len(self.result_json)
        if self.result_size_hint is not None:
            return self.result_size_hint
        if self.result_zstd is not None:
            return len(self.result_zstd)
        return 0

    @property
    def duration_ms(self) -> int | None:
        if self.finished_mono is not None and self.created_mono is not None:
            start = self.started_mono if self.started_mono is not None else self.created_mono
            return int((self.finished_mono - start) * 1000)
        if self.finished_wall is not None:
            start = self.started_wall if self.started_wall is not None else self.created_wall
            return max(0, int((self.finished_wall - start) * 1000))
        return None

    def status_dict(self) -> dict:
        """Status view — everything except the (potentially large) result body."""
        out: dict = {
            "job_id": self.job_id,
            "status": self.status,
            "filename": self.filename,
            "replica": self.replica,
            "created_at": _iso(self.created_wall),
            "started_at": _iso(self.started_wall),
            "finished_at": _iso(self.finished_wall),
        }
        duration_ms = self.duration_ms
        if duration_ms is not None:
            out["duration_ms"] = duration_ms
        if self.status == "failed" and self.error is not None:
            out["error"] = self.error
        if self.status == "succeeded":
            out["result_url"] = f"/papers/jobs/{self.job_id}/result"
        return out


def is_cancelled(job: Job) -> bool:
    """Whether ``job`` is a queued job that ``DELETE /papers/jobs/{id}`` cancelled."""
    return (
        job.status == "failed"
        and isinstance(job.error, dict)
        and job.error.get("error_code") == CANCELLED_ERROR["error_code"]
    )


def encode_result(result: object) -> bytes:
    """Render a job result the way ``JSONResponse`` does, once, at completion.

    Accepts ``PreEncodedJson`` directly (zero copy/encode when the inference
    worker already serialized the response) and uses ``pydantic_core`` (with
    strict ``allow_nan=False`` and stdlib fallback) otherwise.
    """
    from bibr.serve.worker import PreEncodedJson
    from bibr.utils.json_fast import dumps_bytes

    if isinstance(result, PreEncodedJson):
        return result.data
    return dumps_bytes(result, allow_nan=False)


class JobStore(Protocol):
    """Job state shared by the submit/status/result routes and the job runner.

    Implementations: :class:`MemoryJobStore` (one process) and
    :class:`bibr.serve.jobs_redis.RedisJobStore` (shared between replicas).
    Only queued or running jobs can finish. A second completion leaves the
    first verdict, result and retention window intact.
    Every method reads the retention knobs from ``Settings.jobs`` at call time.
    ``create`` raises :class:`JobCapacityError` past ``max_active``; shared
    stores raise :class:`JobStoreUnavailableError` from ``create``/``get`` when
    the backend is unreachable and only log it from the ``set_*``/``discard``
    transitions (after retrying the terminal ones for a bounded time), so a
    backend outage never escapes the runner.
    """

    async def create(self, *, filename: str) -> Job: ...

    async def get(self, job_id: str, *, include_result: bool = True) -> Job | None:
        """Return the job, or ``None`` if unknown/expired.

        ``include_result=False`` lets a store leave the result body behind for a
        status poll; ``Job.result_size`` still reports its size.
        """
        ...

    async def discard(self, job_id: str) -> None:
        """Remove a job that failed before it could be admitted to dispatch."""
        ...

    async def set_running(self, job_id: str) -> bool:
        """Claim a dequeued job for execution.

        ``False`` means the runner must skip the job: it is no longer queued (it was
        cancelled while it waited) or its record is gone (a finished record, such as
        a cancelled one, that retention already evicted). A store that cannot be
        reached returns ``True``, so an outage does not stop the work.
        """
        ...

    async def cancel(self, job_id: str) -> Job | None:
        """Fail a *queued* job as cancelled and return the job as it now stands.

        The cancelled job stops counting against the active cap at once. A running or
        finished job is returned unchanged; ``None`` if unknown/expired. Shared stores
        raise :class:`JobStoreUnavailableError` when the backend cannot be reached.
        """
        ...

    async def set_succeeded(self, job_id: str, result: dict) -> None: ...

    async def set_failed(
        self, job_id: str, *, http_status: int | None, error: dict, required: str = ""
    ) -> None:
        """Record a failure; with ``required`` set, only a job in that status changes."""
        ...

    async def close(self) -> None: ...


class _BulkJobReader(Protocol):
    """Optional bound ``get_many`` method for polling in one lock or Redis round trip."""

    async def __call__(
        self, job_ids: Sequence[str], /, *, include_result: bool
    ) -> dict[str, Job]: ...


class MemoryJobStore:
    """In-process job store: a dict guarded by an ``asyncio.Lock``.

    Finished jobs are purged lazily (on every access) once older than
    ``Settings.jobs.ttl_seconds``, and oldest-first beyond ``Settings.jobs.max_retained``
    results or ``Settings.jobs.max_retained_bytes`` of encoded result bodies (the newest
    result always survives the byte budget, so even an export larger than the budget can
    be fetched once). The active-job cap (``Settings.jobs.max_active``) bounds
    queued+running jobs so an upload flood can't grow the store without limit.
    ``clock`` / ``wall_clock`` are injectable for deterministic tests.
    """

    def __init__(
        self,
        *,
        clock=time.monotonic,
        wall_clock=time.time,
        replica_id: str | None = None,
    ) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = asyncio.Lock()
        self._clock = clock
        self._wall_clock = wall_clock
        self._replica_id = replica_id or default_replica_id()
        self._last_limits: tuple[int, int] | None = None
        # finished_mono of the oldest finished job still held: what a read
        # compares with the TTL to know a sweep is due.
        self._oldest_finished: float | None = None

    @property
    def replica_id(self) -> str:
        return self._replica_id

    def _purge_locked(self) -> None:
        ttl = Settings.jobs.ttl_seconds
        now = self._clock()
        expired = [
            jid
            for jid, job in self._jobs.items()
            if job.finished_mono is not None and (now - job.finished_mono) > ttl
        ]
        for jid in expired:
            del self._jobs[jid]

        max_retained = Settings.jobs.max_retained
        max_bytes = Settings.jobs.max_retained_bytes
        self._last_limits = (max_retained, max_bytes)
        finished = sorted(
            (job for job in self._jobs.values() if job.finished_mono is not None),
            key=lambda job: job.finished_mono or 0.0,
        )
        retained_bytes = sum(job.result_size for job in finished)
        evict = 0
        while evict < len(finished):
            remaining = len(finished) - evict
            over_count = remaining > max_retained
            # Results are evicted oldest-first until the rest fit the byte budget,
            # but the most recent result is never evicted for size alone.
            over_bytes = max_bytes > 0 and retained_bytes > max_bytes and remaining > 1
            if not (over_count or over_bytes):
                break
            retained_bytes -= finished[evict].result_size
            evict += 1
        for job in finished[:evict]:
            del self._jobs[job.job_id]
        self._oldest_finished = finished[evict].finished_mono if evict < len(finished) else None

    async def create(self, *, filename: str) -> Job:
        async with self._lock:
            self._purge_locked()
            active = sum(1 for j in self._jobs.values() if j.status in _ACTIVE_STATUSES)
            if active >= Settings.jobs.max_active:
                raise JobCapacityError(
                    f"active job cap reached ({active}/{Settings.jobs.max_active})"
                )
            job = Job(
                job_id=uuid.uuid4().hex,
                filename=filename,
                created_mono=self._clock(),
                created_wall=self._wall_clock(),
                replica=self._replica_id,
            )
            self._jobs[job.job_id] = job
            return job

    async def get(self, job_id: str, *, include_result: bool = True) -> Job | None:
        async with self._lock:
            limits = (Settings.jobs.max_retained, Settings.jobs.max_retained_bytes)
            oldest = self._oldest_finished
            if (self._last_limits is not None and self._last_limits != limits) or (
                oldest is not None and (self._clock() - oldest) > Settings.jobs.ttl_seconds
            ):
                self._purge_locked()
            job = self._jobs.get(job_id)
        if job is None or not include_result:
            return job
        if job.result_json is None and job.result_zstd is not None:
            from bibr.utils.compression import zstd_decompress

            raw = await asyncio.to_thread(zstd_decompress, job.result_zstd)
            return replace(job, result_json=raw)
        return job

    async def get_with_zstd(self, job_id: str, *, min_bytes: int = 0) -> Job | None:  # noqa: ARG002
        """Return the stored job without decompressing ``result_zstd``."""
        async with self._lock:
            limits = (Settings.jobs.max_retained, Settings.jobs.max_retained_bytes)
            oldest = self._oldest_finished
            if (self._last_limits is not None and self._last_limits != limits) or (
                oldest is not None and (self._clock() - oldest) > Settings.jobs.ttl_seconds
            ):
                self._purge_locked()
            return self._jobs.get(job_id)

    async def get_many(
        self, job_ids: Sequence[str], *, include_result: bool = False
    ) -> dict[str, Job]:
        """Fetch many jobs in one lock acquisition."""
        async with self._lock:
            limits = (Settings.jobs.max_retained, Settings.jobs.max_retained_bytes)
            oldest = self._oldest_finished
            if (self._last_limits is not None and self._last_limits != limits) or (
                oldest is not None and (self._clock() - oldest) > Settings.jobs.ttl_seconds
            ):
                self._purge_locked()
            found = {jid: self._jobs[jid] for jid in job_ids if jid in self._jobs}
        if not include_result:
            return found
        from bibr.utils.compression import zstd_decompress

        def _inflate(items: dict[str, Job]) -> dict[str, Job]:
            out: dict[str, Job] = {}
            for jid, job in items.items():
                if job.result_json is None and job.result_zstd is not None:
                    out[jid] = replace(job, result_json=zstd_decompress(job.result_zstd))
                else:
                    out[jid] = job
            return out

        if any(j.result_json is None and j.result_zstd is not None for j in found.values()):
            return await asyncio.to_thread(_inflate, found)
        return found

    async def discard(self, job_id: str) -> None:
        """Remove a job that failed before it could be admitted to dispatch."""
        async with self._lock:
            self._jobs.pop(job_id, None)

    async def set_running(self, job_id: str) -> bool:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "queued":
                return False
            job.status = "running"
            job.started_mono = self._clock()
            job.started_wall = self._wall_clock()
            return True

    async def cancel(self, job_id: str) -> Job | None:
        async with self._lock:
            self._purge_locked()
            job = self._jobs.get(job_id)
            if job is None or job.status != "queued":
                return job
            job.status = "failed"
            job.http_status = CANCELLED_HTTP_STATUS
            job.error = dict(CANCELLED_ERROR)
            job.finished_mono = self._clock()
            job.finished_wall = self._wall_clock()
            self._purge_locked()
            return job

    async def set_succeeded(self, job_id: str, result: object) -> None:
        from bibr.serve.worker import PreEncodedJson
        from bibr.utils.compression import zstd_compress

        result_json: bytes | None = None
        result_zstd: bytes | None = None
        raw_size: int = 0

        if isinstance(result, PreEncodedJson):
            if result.zstd is not None and (
                result.raw_size is None or result.raw_size >= _RESULT_GZIP_MIN_BYTES
            ):
                result_zstd = result.zstd
                raw_size = result.raw_size if result.raw_size is not None else len(result.zstd)
            else:
                raw = result.data
                raw_size = len(raw)
                if raw_size >= _RESULT_GZIP_MIN_BYTES:
                    result_zstd = await asyncio.to_thread(zstd_compress, raw, level=3)
                else:
                    result_json = raw
        else:
            # Encode (+ compress when >= 1 KiB) once off the event loop.
            def _encode_store() -> tuple[bytes | None, bytes | None, int]:
                encoded = encode_result(result)
                size = len(encoded)
                if size >= _RESULT_GZIP_MIN_BYTES:
                    return None, zstd_compress(encoded, level=3), size
                return encoded, None, size

            result_json, result_zstd, raw_size = await asyncio.to_thread(_encode_store)

        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status not in _ACTIVE_STATUSES:
                return
            job.status = "succeeded"
            job.result_json = result_json
            job.result_zstd = result_zstd
            job.result_size_hint = raw_size
            job.finished_mono = self._clock()
            job.finished_wall = self._wall_clock()
            self._purge_locked()

    async def set_failed(
        self, job_id: str, *, http_status: int | None, error: dict, required: str = ""
    ) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if (
                job is None
                or job.status not in _ACTIVE_STATUSES
                or (required and job.status != required)
            ):
                return
            job.status = "failed"
            job.http_status = http_status
            job.error = error
            job.finished_mono = self._clock()
            job.finished_wall = self._wall_clock()
            self._purge_locked()

    async def close(self) -> None:
        """Nothing to release; the dict dies with the process."""


def build_job_store(settings) -> JobStore:
    """Construct the store ``JOBS_STORE`` selects, failing fast on a bad setup.

    ``JOBS_STORE=redis`` needs a URL (``JOBS_REDIS_URL``, else ``REDIS_URL``) and
    the optional ``redis`` dependency; both are checked here, before any model
    loads, and reported as :class:`bibr.exceptions.ConfigurationError`. So is
    ``JOBS_TTL_SECONDS``: only the server uses it, and as a check of the settings it
    would stop every other bibr command too.
    """
    from bibr.exceptions import ConfigurationError

    jobs = settings.jobs
    if jobs.ttl_seconds < 1:
        raise ConfigurationError(
            f"JOBS_TTL_SECONDS is {jobs.ttl_seconds}, so a finished job would be gone before its "
            "client could fetch the result. Set it to at least 1, or remove it for the default "
            "of one hour."
        )
    replica_id = jobs.replica_id or default_replica_id()
    if jobs.store == "memory":
        return MemoryJobStore(replica_id=replica_id)

    url = jobs.redis_url or settings.redis.url
    if not url:
        raise ConfigurationError(
            "JOBS_STORE=redis requires a Redis URL: set JOBS_REDIS_URL (or REDIS_URL / "
            "REDIS_PASSWORD for the compose default).",
            problems=["JOBS_REDIS_URL: unset, and REDIS_URL is unset too"],
        )
    try:
        from bibr.serve.jobs_redis import RedisJobStore
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] == "redis":
            from bibr.utils.extras import install_hint

            raise ConfigurationError(
                "JOBS_STORE=redis requires the optional 'redis' dependency. "
                f"Install it with: {install_hint('cache')}"
            ) from e
        raise
    return RedisJobStore(
        url,
        key_prefix=jobs.key_prefix,
        replica_id=replica_id,
        connect_timeout=settings.redis.connect_timeout_seconds,
        socket_timeout=settings.redis.socket_timeout_seconds,
    )


_REQUEST_ID_STRIP = re.compile(r"[^-a-zA-Z0-9_]")


def _sanitize_request_id(raw: str | None) -> str | None:
    """Keep only ``[-a-zA-Z0-9_]``, cap at 64 chars. Empty → None."""
    if not raw:
        return None
    cleaned = _REQUEST_ID_STRIP.sub("", raw)[:64]
    return cleaned or None


_BOOLEAN_OPTIONS = frozenset(
    {
        "include_figures",
        "include_regions",
        "include_region_meta",
        "include_diagnostics",
        "crossref",
    }
)
_INTEGER_OPTIONS = frozenset({"start_page", "end_page"})


def _canonical_option(name: str, value: object) -> str:
    text = str(value).strip()
    if name in _BOOLEAN_OPTIONS:
        return "true" if text.lower() in ("true", "1", "yes") else "false"
    if name in _INTEGER_OPTIONS:
        try:
            return str(int(text))
        except ValueError:
            return text
    return text.lower()


def upload_fingerprint(
    sha256_hex: str,
    filename: str,
    options: Mapping[str, object],
    *,
    companion_sha256_hex: str | None = None,
) -> str:
    """What makes two uploads the same request: the file's sha256, name, options,
    and optional companion PDF sha256."""
    canonical = {name: _canonical_option(name, value) for name, value in options.items()}
    material: dict[str, object] = {"filename": filename, "options": canonical}
    if companion_sha256_hex is not None:
        material["companion_sha256"] = companion_sha256_hex
    return sha256_hex + ":" + json.dumps(material, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class JobPayload:
    """Small queue descriptor for one disk-backed job upload."""

    descriptor: dict[str, object]


#: Bounds how long shutdown spends recording the jobs it abandons; a store that has not
#: answered by then leaves them to its own cleanup (the Redis store's owner leases).
_SHUTDOWN_RECORD_SECONDS = 5.0

#: How often the queue looks whether the worker that replaces a dead one is ready.
_RESTART_POLL_SECONDS = 0.25


class JobDispatcher:
    """Process-local FIFO dispatcher with bounded descriptor dispatch concurrency.

    It also knows which of its jobs still wait in the queue (so a cancelled one's
    upload can be deleted at once) and, for ``JOBS_DEDUPE_INFLIGHT``, the upload
    fingerprint of every job it has queued or running.
    """

    def __init__(
        self,
        *,
        store: JobStore,
        tracker: InferenceDispatchTracker,
        max_running: int,
    ) -> None:
        self._store = store
        self._tracker = tracker
        self._max_running = max(1, max_running)
        self._workers: list[asyncio.Task] = []
        self._closed = False
        # The queue: jobs no worker has taken yet, oldest first. A dict rather than an
        # asyncio.Queue so a cancelled job leaves it at once instead of when a worker
        # reaches it; a submit-and-cancel loop must not grow it.
        self._waiting: dict[str, JobPayload] = {}
        self._job_added = asyncio.Event()
        # Jobs a worker has taken and not finished with.
        self._running: set[str] = set()
        self._idle = asyncio.Event()
        self._idle.set()
        self._recordings: set[asyncio.Task] = set()
        # Upload fingerprint -> job id (and back) for jobs queued or running here.
        self._by_fingerprint: dict[str, str] = {}
        self._fingerprint_of: dict[str, str] = {}

    async def start(self) -> None:
        if self._closed:
            raise RuntimeError("job dispatcher is closed")
        if not self._workers:
            self._workers = [
                asyncio.create_task(self._worker(), name=f"bibr-job-worker-{index}")
                for index in range(self._max_running)
            ]

    async def submit(
        self, job_id: str, payload: JobPayload, *, fingerprint: str | None = None
    ) -> None:
        if len(self._waiting) >= Settings.jobs.max_active:
            await self._release_stale()
        # After the awaits above: close() may have run meanwhile, and a closed
        # dispatcher must refuse the job rather than strand it in the queue.
        await self.start()
        self._waiting[job_id] = payload
        if fingerprint is not None:
            self._by_fingerprint[fingerprint] = job_id
            self._fingerprint_of[job_id] = fingerprint
        self._idle.clear()
        self._job_added.set()

    def job_for_fingerprint(self, fingerprint: str) -> str | None:
        """The job this dispatcher holds (queued or running) for an upload fingerprint."""
        return self._by_fingerprint.get(fingerprint)

    async def release_cancelled(self, job_id: str) -> None:
        """Drop a job cancelled while it waited here and delete its upload at once;
        no worker ever sees it."""
        self._forget_fingerprint(job_id)
        payload = self._waiting.pop(job_id, None)
        if payload is not None:
            self._note_progress()
            await self._tracker.discard(payload.descriptor)

    async def _release_stale(self) -> None:
        """Release waiting jobs whose record is no longer queued.

        A job cancelled through another replica stays here until a worker would skip
        it. Every job still queued holds an active-cap slot, so a queue at the cap holds
        such entries; releasing them keeps the queue, and the uploads it keeps on disk,
        bounded by ``JOBS_MAX_ACTIVE``.
        """
        for job_id in list(self._waiting):
            try:
                job = await self._store.get(job_id, include_result=False)
            except JobStoreUnavailableError:
                return
            # A worker may have taken it meanwhile; then it is not ours to release.
            if job_id in self._waiting and (job is None or job.status != "queued"):
                await self.release_cancelled(job_id)

    def _forget_fingerprint(self, job_id: str) -> None:
        fingerprint = self._fingerprint_of.pop(job_id, None)
        if fingerprint is not None and self._by_fingerprint.get(fingerprint) == job_id:
            del self._by_fingerprint[fingerprint]

    def _note_progress(self) -> None:
        if not self._waiting and not self._running:
            self._idle.set()

    async def join(self) -> None:
        """Wait until every submitted job has finished or been released."""
        await self._idle.wait()

    async def _next_job(self) -> tuple[str, JobPayload]:
        while True:
            while not self._waiting:
                self._job_added.clear()
                await self._job_added.wait()
            if not getattr(self._tracker, "restarting", False):
                break
            # Without a worker every job would fail at once. Until the new one is
            # ready the jobs stay queued, where they can still be cancelled.
            await asyncio.sleep(_RESTART_POLL_SECONDS)
        job_id = next(iter(self._waiting))
        return job_id, self._waiting.pop(job_id)

    async def _worker(self) -> None:
        # A dependency may consume cancellation while finishing a request.
        # Closing must still stop this worker before it waits for another job.
        while not self._closed:
            job_id, payload = await self._next_job()
            self._running.add(job_id)
            try:
                await _run_job(
                    store=self._store,
                    job_id=job_id,
                    descriptor=payload.descriptor,
                    tracker=self._tracker,
                )
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is None or current.cancelling():
                    # This worker is cancelled (shutdown), possibly in the middle of a
                    # store transition: the job stays in _running for close() to record.
                    raise
                # A task the job awaited was cancelled under it (the tracker closing
                # its inference tasks at shutdown, say): record the loss and keep
                # serving the queue.
                logger.error("job %s: a task it awaited was cancelled under it", job_id)
                await self._record_abandoned([job_id], [])
            except Exception:
                # _run_job records every expected failure itself; this fence keeps
                # an unexpected one (a store bug, say) from killing the worker loop
                # and silently stranding every job queued behind it. The job is failed
                # too, so its record does not hold a cap slot nobody will free.
                logger.exception("job %s: runner failed outside the job's own handling", job_id)
                await self._record_abandoned(
                    [job_id], [], http_status=500, error={"detail": "internal job error"}
                )
            self._running.discard(job_id)
            self._forget_fingerprint(job_id)
            self._note_progress()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for worker in self._workers:
            worker.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

        # Neither the jobs the cancelled workers held nor the waiting ones will run.
        held = sorted(self._running)
        waiting = list(self._waiting.items())
        self._running.clear()
        self._waiting.clear()
        for job_id in (*held, *(job_id for job_id, _ in waiting)):
            self._forget_fingerprint(job_id)
        self._idle.set()
        await self._record_abandoned(held, [job_id for job_id, _ in waiting])
        # A held job's upload belongs to the tracker; a waiting one's is still ours.
        for _job_id, payload in waiting:
            await self._tracker.discard(payload.descriptor)

    async def _record_abandoned(
        self,
        held: list[str],
        waiting: list[str],
        *,
        http_status: int = 503,
        error: dict = _SHUTDOWN_ERROR,
    ) -> None:
        """Fail jobs this dispatcher will not finish instead of leaving queued/running
        records (in a shared store, cap slots) behind, so their clients know to resubmit.

        Best effort: shielded from a second cancellation and bounded, so an
        unreachable store cannot stall shutdown (or a worker).
        """

        # A heartbeat can confirm a held job's claim during shutdown. Fail it
        # from either active state in one transition, preserving any verdict
        # that already landed. Waiting jobs may only be failed from queued.
        calls = [
            self._store.set_failed(job_id, http_status=http_status, error=error) for job_id in held
        ]
        calls.extend(
            self._store.set_failed(job_id, http_status=http_status, error=error, required="queued")
            for job_id in waiting
        )
        if not calls:
            return

        async def record() -> None:
            try:
                async with asyncio.timeout(_SHUTDOWN_RECORD_SECONDS):
                    outcomes = await asyncio.gather(*calls, return_exceptions=True)
            except TimeoutError:
                logger.error(
                    "could not record %d abandoned job(s) within %.0fs",
                    len(calls),
                    _SHUTDOWN_RECORD_SECONDS,
                )
                return
            for outcome in outcomes:
                if isinstance(outcome, Exception):
                    logger.error("could not record an abandoned job: %r", outcome)

        task = asyncio.ensure_future(record())
        # Keep a reference: the task outlives a cancelled caller.
        self._recordings.add(task)
        task.add_done_callback(self._recordings.discard)
        await asyncio.shield(task)


async def _run_job(
    *,
    store: JobStore,
    job_id: str,
    descriptor: dict[str, object],
    tracker: InferenceDispatchTracker,
) -> None:
    """Execute one job through the inference worker's descriptor dispatch.

    A worker cancelled at shutdown lets the cancellation through; the dispatcher's
    ``close`` records the job it held.
    """

    if await store.set_running(job_id) is False:
        # Cancelled while it waited (its record is final, or already evicted as a
        # finished one): only the upload is left, and that is already gone when the
        # cancel reached the replica that holds it.
        logger.info("job %s: cancelled or expired before it started; skipped", job_id)
        await tracker.discard(descriptor)
        return
    try:
        if hasattr(tracker, "submit_raw"):
            result = await tracker.submit_raw(descriptor)
        else:
            result = await tracker.submit(descriptor)
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"detail": str(exc.detail)}
        await store.set_failed(
            job_id,
            http_status=exc.status_code,
            error=detail,
        )
    except Exception:
        logger.exception("job %s crashed during inference dispatch", job_id)
        await store.set_failed(
            job_id,
            http_status=500,
            error={"detail": "internal job error"},
        )
    else:
        try:
            await store.set_succeeded(job_id, result)
        except (TypeError, ValueError, RecursionError):
            logger.exception("job %s produced a result that cannot be rendered as JSON", job_id)
            await store.set_failed(
                job_id,
                http_status=500,
                error={"detail": "internal job error"},
            )


def _is_id_text(value: object) -> bool:
    """A non-empty string with a UTF-8 form.

    JSON can spell half a surrogate pair; neither an answer nor Redis can carry it.
    """
    if not isinstance(value, str) or not value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def register_job_routes(
    app: FastAPI,
    *,
    store: JobStore,
    upload_store: UploadStore,
    tracker: InferenceDispatchTracker,
) -> None:
    """Mount the async-job routes on ``app``.

    Routes are NOT added to ``PUBLIC_PATHS`` — the app-wide ``_auth_gate``
    middleware covers them like any other route. Jobs share the public
    extraction route's disk-backed upload store and inference dispatch tracker.
    The caller owns ``store`` (and closes it); this only closes the dispatcher.
    """

    async def _close_job_resources() -> None:
        dispatcher = getattr(app.state, "job_dispatcher", None)
        if isinstance(dispatcher, JobDispatcher):
            await dispatcher.close()

    app.router.add_event_handler("shutdown", _close_job_resources)

    def _job_dispatcher() -> JobDispatcher:
        dispatcher = getattr(app.state, "job_dispatcher", None)
        if not isinstance(dispatcher, JobDispatcher) or dispatcher._closed:
            dispatcher = JobDispatcher(
                store=store,
                tracker=tracker,
                max_running=Settings.jobs.max_running,
            )
            app.state.job_dispatcher = dispatcher
        return dispatcher

    async def _active_duplicate(dispatcher: JobDispatcher, fingerprint: str) -> Job | None:
        existing_id = dispatcher.job_for_fingerprint(fingerprint)
        if existing_id is None:
            return None
        existing = await store.get(existing_id, include_result=False)
        if existing is None or existing.status not in _ACTIVE_STATUSES:
            return None  # finished or cancelled since: run this upload afresh
        return existing

    def _store_unavailable(job_id: str | None, exc: JobStoreUnavailableError) -> JSONResponse:
        logger.error("job store unavailable (job %s): %s", job_id or "-", exc)
        return JSONResponse({"detail": _STORE_UNAVAILABLE_DETAIL}, status_code=503)

    @app.post("/papers/jobs", status_code=202, openapi_extra=MULTIPART_OPENAPI_EXTRA)
    async def submit_job(  # pyright: ignore[reportUnusedFunction]
        request: Request,
    ):
        descriptor: dict[str, object] | None = None
        job: Job | None = None
        stored: StoredUpload | None = None
        duplicate_of: Job | None = None

        async def _discard_submission() -> None:
            if descriptor is not None:
                await tracker.discard(descriptor)
            elif stored is not None:
                await upload_store.remove(stored.upload_id)
                if stored.companion_upload_id is not None:
                    await upload_store.remove(stored.companion_upload_id)
            if job is not None:
                await store.discard(job.job_id)

        try:
            async with parse_multipart_request(request, allow_companion_pdf=True) as (
                upload,
                companion_pdf,
                form_values,
            ):
                # Preserve the previous capacity ordering: Starlette has parsed
                # the admitted body, but do not make a second private copy when
                # the process-local job queue is already full.
                job = await store.create(filename=bounded_upload_filename(upload.filename))
                stored = await persist_upload_pair(upload_store, upload, companion_pdf)
            # Upload is on disk; free the admission slot before queueing.
            release_spool_slot(request)
            descriptor = stored.to_descriptor(form_values)
            request_id = getattr(request.state, "request_id", None)
            if request_id is not None:
                # Link the worker-side extract record back to this request's
                # per-request metering record (serve-8).
                descriptor["request_id"] = request_id
            # The job id links the worker-side extract record to the job the
            # client polls; the handoff ignores unknown keys.
            descriptor["job_id"] = job.job_id
            dispatcher = _job_dispatcher()
            fingerprint: str | None = None
            if Settings.jobs.dedupe_inflight:
                fingerprint = upload_fingerprint(
                    stored.sha256_hex,
                    job.filename,
                    form_values,
                    companion_sha256_hex=stored.companion_sha256_hex,
                )
                duplicate_of = await _active_duplicate(dispatcher, fingerprint)
            if duplicate_of is not None:
                # The same file with the same options is already queued or running
                # here: hand back that job and drop this copy.
                logger.info("job %s: duplicate upload, answered with that job", duplicate_of.job_id)
                await _discard_submission()
            else:
                await dispatcher.submit(
                    job.job_id,
                    JobPayload(descriptor=descriptor),
                    fingerprint=fingerprint,
                )
        except EmptyUploadError:
            await _discard_submission()
            return JSONResponse({"detail": "Empty or missing file"}, status_code=400)
        except InvalidMultipartError as exc:
            await _discard_submission()
            return JSONResponse({"detail": str(exc)}, status_code=400)
        except InvalidUploadOptionError as exc:
            await _discard_submission()
            return JSONResponse({"detail": str(exc)}, status_code=400)
        except JobCapacityError as exc:
            await _discard_submission()
            return JSONResponse({"detail": str(exc)}, status_code=429)
        except JobStoreUnavailableError as exc:
            # The multipart spool is released by the context manager and nothing
            # was persisted (create runs before persist), so the upload is gone.
            await _discard_submission()
            return _store_unavailable(None, exc)
        except UploadTooLargeError:
            await _discard_submission()
            max_mib = upload_store.max_size / 1024 / 1024
            return JSONResponse({"detail": f"File too large (>{max_mib:.0f}MB)"}, status_code=413)
        except UploadStorageError:
            await _discard_submission()
            return JSONResponse({"detail": "Insufficient temporary storage"}, status_code=507)
        except BaseException:
            await _discard_submission()
            raise

        assert job is not None and descriptor is not None
        if duplicate_of is not None:
            return JSONResponse(
                {
                    "job_id": duplicate_of.job_id,
                    "status": duplicate_of.status,
                    "status_url": f"/papers/jobs/{duplicate_of.job_id}",
                    "duplicate": True,
                },
                status_code=202,
            )
        return JSONResponse(
            {
                "job_id": job.job_id,
                "status": "queued",
                "status_url": f"/papers/jobs/{job.job_id}",
            },
            status_code=202,
        )

    async def _fetch_many(job_ids: list[str], *, include_result: bool) -> dict[str, Job]:
        # Proxies may delegate get_many via __getattr__ or disable it with a flag.
        reader = getattr(store, "get_many", None)
        if callable(reader):
            get_many: _BulkJobReader = reader
            return await get_many(job_ids, include_result=include_result)
        found: dict[str, Job] = {}
        for jid in job_ids:
            job = await store.get(jid, include_result=include_result)
            if job is not None:
                found[jid] = job
        return found

    @app.post("/papers/jobs/status")
    async def bulk_job_status(request: Request):  # pyright: ignore[reportUnusedFunction]
        """Fetch status for up to 500 jobs in a single request (one Redis pipeline)."""
        try:
            body = await request.json()
        except (ValueError, RecursionError):  # RecursionError: nested too deeply
            return JSONResponse({"detail": "Invalid JSON body"}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("job_ids"), list):
            return JSONResponse({"detail": "Body must be {'job_ids': [...]}"}, status_code=400)
        raw_ids = body["job_ids"]
        if len(raw_ids) > BULK_JOBS_MAX_IDS:
            return JSONResponse(
                {"detail": f"At most {BULK_JOBS_MAX_IDS} job_ids per request"},
                status_code=400,
            )
        if not all(_is_id_text(jid) for jid in raw_ids):
            return JSONResponse({"detail": _BAD_JOB_IDS_DETAIL}, status_code=400)
        unique_ids = list(dict.fromkeys(raw_ids))
        if not unique_ids:
            return JSONResponse({"jobs": {}, "missing": []})
        try:
            found = await _fetch_many(unique_ids, include_result=False)
        except JobStoreUnavailableError as exc:
            return _store_unavailable(None, exc)
        jobs_out = {jid: found[jid].status_dict() for jid in unique_ids if jid in found}
        missing = [jid for jid in unique_ids if jid not in found]
        return JSONResponse({"jobs": jobs_out, "missing": missing})

    @app.post("/papers/jobs/results")
    async def bulk_job_results(request: Request):  # pyright: ignore[reportUnusedFunction]
        """Fetch completed results for up to 500 jobs as Zstd NDJSON, Parquet, or ``.bibr``."""
        import io

        from bibr.serve.ingress import (
            ARCHIVE_MEDIA_TYPE,
            PARQUET_MEDIA_TYPE,
            SERVE_ARCHIVE_COMPRESSION_LEVEL,
            parse_tables_param,
            project_tables,
        )
        from bibr.utils.compression import zstd_compress
        from bibr.utils.json_fast import dumps_bytes, loads_bytes

        try:
            body = await request.json()
        except (ValueError, RecursionError):  # RecursionError: nested too deeply
            return JSONResponse({"detail": "Invalid JSON body"}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("job_ids"), list):
            return JSONResponse({"detail": "Body must be {'job_ids': [...]}"}, status_code=400)
        raw_ids = body["job_ids"]
        if len(raw_ids) > BULK_JOBS_MAX_IDS:
            return JSONResponse(
                {"detail": f"At most {BULK_JOBS_MAX_IDS} job_ids per request"},
                status_code=400,
            )
        if not all(_is_id_text(jid) for jid in raw_ids):
            return JSONResponse({"detail": _BAD_JOB_IDS_DETAIL}, status_code=400)
        fmt = str(body.get("format") or "jsonl-zst").strip().lower()
        if fmt not in ("jsonl-zst", "jsonl", "parquet", "bibr"):
            return JSONResponse(
                {"detail": "format must be 'jsonl-zst', 'jsonl', 'parquet', or 'bibr'"},
                status_code=400,
            )
        profile_raw = body.get("profile")
        profile: Literal["full", "core"] = "full"
        if profile_raw is not None:
            if fmt != "bibr":
                return JSONResponse(
                    {"detail": "profile is only supported with format='bibr'"},
                    status_code=400,
                )
            norm_profile = str(profile_raw).strip().lower()
            if norm_profile == "full":
                profile = "full"
            elif norm_profile == "core":
                profile = "core"
            else:
                return JSONResponse(
                    {"detail": "profile must be 'full' or 'core'"},
                    status_code=400,
                )
        tables_raw = body.get("tables")
        tables: list[str] | None = None
        if tables_raw is not None:
            if isinstance(tables_raw, list) and all(isinstance(t, str) for t in tables_raw):
                tables_str = ",".join(tables_raw)
            elif isinstance(tables_raw, str):
                tables_str = tables_raw
            else:
                return JSONResponse(
                    {"detail": "tables must be a list of strings or comma-separated string"},
                    status_code=400,
                )
            try:
                tables = parse_tables_param(tables_str)
            except InvalidUploadOptionError as exc:
                return JSONResponse({"detail": str(exc)}, status_code=400)
        if fmt == "bibr" and tables:
            return JSONResponse(
                {"detail": "tables projection cannot be combined with format='bibr'"},
                status_code=400,
            )

        unique_ids = list(dict.fromkeys(raw_ids))
        try:
            found = await _fetch_many(unique_ids, include_result=True)
        except JobStoreUnavailableError as exc:
            return _store_unavailable(None, exc)

        succeeded_raw: list[bytes] = []
        for jid in unique_ids:
            job = found.get(jid)
            if job is not None and job.status == "succeeded":
                raw_bytes = job.raw_json_bytes()
                if raw_bytes is not None:
                    succeeded_raw.append(raw_bytes)
        missing_count = len(unique_ids) - len(succeeded_raw)
        common_headers = {
            "X-Bibr-Succeeded-Count": str(len(succeeded_raw)),
            "X-Bibr-Missing-Count": str(missing_count),
        }

        if fmt == "bibr":
            from bibr.export.archive import write_archive_bytes

            total_raw_bytes = sum(len(b) for b in succeeded_raw)
            max_bulk_raw_bytes = 128 * 1024 * 1024
            if total_raw_bytes > max_bulk_raw_bytes:
                return JSONResponse(
                    {
                        "detail": (
                            f"Bulk .bibr export exceeds {max_bulk_raw_bytes // (1024 * 1024)} MiB "
                            "raw JSON limit; split into smaller job_ids batches"
                        )
                    },
                    status_code=413,
                )

            class _DuplicatePaperIdError(Exception):
                pass

            def _build_archive() -> bytes:
                def _iter_docs():
                    seen_ids: set[str] = set()
                    while succeeded_raw:
                        raw_b = succeeded_raw.pop(0)
                        doc = loads_bytes(raw_b)
                        if isinstance(doc, Mapping):
                            pid = doc.get("paper_id")
                            if isinstance(pid, str) and pid:
                                if pid in seen_ids:
                                    raise _DuplicatePaperIdError(pid)
                                seen_ids.add(pid)
                        yield doc

                return write_archive_bytes(
                    _iter_docs(),
                    profile=profile,
                    compression_level=SERVE_ARCHIVE_COMPRESSION_LEVEL,
                    allow_duplicate_ids=False,
                )

            archive_sem = getattr(app.state, "_bulk_archive_sem", None)
            if archive_sem is None:
                archive_sem = asyncio.Semaphore(2)
                app.state._bulk_archive_sem = archive_sem

            try:
                async with archive_sem:
                    arch_bytes = await asyncio.to_thread(_build_archive)
            except _DuplicatePaperIdError as exc:
                return JSONResponse(
                    {
                        "detail": (
                            f"Duplicate paper_id {str(exc)!r} across job_ids; .bibr archives "
                            "require unique paper_id values (use format='jsonl-zst' or 'parquet', "
                            "or fetch duplicate jobs separately)"
                        )
                    },
                    status_code=409,
                )
            return Response(
                content=arch_bytes,
                media_type=ARCHIVE_MEDIA_TYPE,
                headers={
                    **common_headers,
                    "Content-Disposition": 'attachment; filename="papers.bibr"',
                },
            )

        if fmt == "parquet":
            from bibr.export.corpus import write_nested_parquet

            def _build_parquet() -> bytes:
                docs = [loads_bytes(b) for b in succeeded_raw]
                buf = io.BytesIO()
                write_nested_parquet(docs, buf)
                return buf.getvalue()

            pq_bytes = await asyncio.to_thread(_build_parquet)
            return Response(
                content=pq_bytes,
                media_type=PARQUET_MEDIA_TYPE,
                headers=common_headers,
            )

        def _build_ndjson() -> bytes:
            lines: list[bytes] = []
            for raw_b in succeeded_raw:
                if tables:
                    doc = loads_bytes(raw_b)
                    if isinstance(doc, Mapping):
                        lines.append(dumps_bytes(project_tables(doc, tables)) + b"\n")
                        continue
                lines.append(raw_b + b"\n")
            joined = b"".join(lines)
            return zstd_compress(joined, level=3) if fmt == "jsonl-zst" else joined

        payload_bytes = await asyncio.to_thread(_build_ndjson)
        if fmt == "jsonl-zst":
            return Response(
                content=payload_bytes,
                media_type="application/x-ndjson",
                headers={**common_headers, "Content-Encoding": "zstd"},
            )
        return Response(
            content=payload_bytes,
            media_type="application/x-ndjson",
            headers=common_headers,
        )

    @app.get("/papers/jobs/{job_id}")
    async def job_status(job_id: str):  # pyright: ignore[reportUnusedFunction]
        try:
            job = await store.get(job_id, include_result=False)
        except JobStoreUnavailableError as exc:
            return _store_unavailable(job_id, exc)
        if job is None:
            return JSONResponse({"detail": "job not found"}, status_code=404)
        return JSONResponse(job.status_dict())

    def _non_succeeded_response(job: Job | None) -> JSONResponse | None:
        if job is None:
            return JSONResponse({"detail": "job not found"}, status_code=404)
        if job.status in _ACTIVE_STATUSES:
            return JSONResponse(
                {"detail": "job not finished", "status": job.status},
                status_code=409,
            )
        if job.status == "failed":
            status = job.http_status or 500
            return JSONResponse(job.error or {"detail": "job failed"}, status_code=status)
        return None

    async def _succeeded_job(job_id: str) -> tuple[Job, bytes] | JSONResponse:
        """The job and its result body, or the response that says why there is none."""
        # No per-job ownership check (L2): bibr authenticates with a single shared
        # API key, so every authenticated caller is the same principal — there is no
        # "other user" to isolate against. The 128-bit random job_id is the boundary
        # that keeps results unguessable by unauthenticated callers.
        try:
            job = await store.get(job_id)
        except JobStoreUnavailableError as exc:
            return _store_unavailable(job_id, exc)
        err = _non_succeeded_response(job)
        if err is not None:
            return err
        assert job is not None
        raw = job.raw_json_bytes()
        if raw is None:
            # A shared store keeps the body under its own key: it can expire (or be
            # pruned) a moment before the status record does.
            return JSONResponse({"detail": "job result no longer available"}, status_code=404)
        return job, raw

    @app.get("/papers/jobs/{job_id}/result")
    async def job_result(job_id: str, request: Request):  # pyright: ignore[reportUnusedFunction]
        from bibr.serve.ingress import (
            GZIP_COMPRESSLEVEL,
            NotAcceptableFormatError,
            parse_tables_param,
            render_json_response,
            resolve_response_format,
            validate_format_tables,
        )
        from bibr.serve.worker import PreEncodedJson
        from bibr.utils.compression import negotiate_encoding, zstd_compress

        try:
            tables = parse_tables_param(request.query_params.get("tables"))
            fmt = resolve_response_format(
                request.query_params.get("format"),
                request.headers.get("accept", ""),
            )
            validate_format_tables(fmt, tables)
        except InvalidUploadOptionError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        except NotAcceptableFormatError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=406)

        accept_encoding = request.headers.get("accept-encoding", "")
        encoding = negotiate_encoding(accept_encoding)

        # Fast zero-recompress Zstd path when serving whole JSON to a zstd client.
        if fmt == "json" and not tables and encoding == "zstd" and hasattr(store, "get_with_zstd"):
            try:
                job = await store.get_with_zstd(job_id, min_bytes=_RESULT_GZIP_MIN_BYTES)
            except JobStoreUnavailableError as exc:
                return _store_unavailable(job_id, exc)
            err = _non_succeeded_response(job)
            if err is not None:
                return err
            assert job is not None
            if job.result_zstd is not None:
                return Response(
                    content=job.result_zstd,
                    media_type="application/json",
                    headers={"Content-Encoding": "zstd", "Vary": "Accept, Accept-Encoding"},
                )
            if job.result_json is None:
                return JSONResponse({"detail": "job result no longer available"}, status_code=404)
            body = job.result_json
            if len(body) >= _RESULT_GZIP_MIN_BYTES:
                zbody = await asyncio.to_thread(zstd_compress, body, level=3)
                return Response(
                    content=zbody,
                    media_type="application/json",
                    headers={"Content-Encoding": "zstd", "Vary": "Accept, Accept-Encoding"},
                )
            return Response(content=body, media_type="application/json", headers={"Vary": "Accept"})

        # Fast zero-recompress gzip path for legacy zlib records in Redis.
        if fmt == "json" and not tables and encoding == "gzip" and hasattr(store, "get_with_gzip"):
            try:
                job = await store.get_with_gzip(job_id, min_bytes=_RESULT_GZIP_MIN_BYTES)
            except JobStoreUnavailableError as exc:
                return _store_unavailable(job_id, exc)
            err = _non_succeeded_response(job)
            if err is not None:
                return err
            assert job is not None
            if job.result_gzip is not None:
                return Response(
                    content=job.result_gzip,
                    media_type="application/json",
                    headers={"Content-Encoding": "gzip", "Vary": "Accept, Accept-Encoding"},
                )
            if job.result_json is None:
                return JSONResponse({"detail": "job result no longer available"}, status_code=404)
            body = job.result_json
        else:
            found = await _succeeded_job(job_id)
            if isinstance(found, JSONResponse):
                return found
            _, body = found

        if fmt != "json" or tables:
            return await asyncio.to_thread(
                render_json_response,
                PreEncodedJson(body),
                accept_encoding,
                tables=tables,
                fmt=fmt,
            )

        if encoding == "zstd" and len(body) >= _RESULT_GZIP_MIN_BYTES:
            zbody = await asyncio.to_thread(zstd_compress, body, level=3)
            return Response(
                content=zbody,
                media_type="application/json",
                headers={"Content-Encoding": "zstd", "Vary": "Accept, Accept-Encoding"},
            )
        if encoding == "gzip" and len(body) >= _RESULT_GZIP_MIN_BYTES:
            gbody = await asyncio.to_thread(gzip.compress, body, GZIP_COMPRESSLEVEL)
            return Response(
                content=gbody,
                media_type="application/json",
                headers={"Content-Encoding": "gzip", "Vary": "Accept, Accept-Encoding"},
            )
        return Response(content=body, media_type="application/json", headers={"Vary": "Accept"})

    @app.get("/papers/jobs/{job_id}/references")
    async def job_references(  # pyright: ignore[reportUnusedFunction]
        job_id: str,
        fmt: Literal["csl-json", "bibtex", "ris"] = Query("csl-json", alias="format"),
        prefer: Literal["printed", "record"] = "printed",
        check_note: bool = True,
    ):
        """The job's reference list as CSL-JSON, BibTeX or RIS (see
        :mod:`bibr.export.citations`); answers like ``/result`` while there is none."""
        found = await _succeeded_job(job_id)
        if isinstance(found, JSONResponse):
            return found
        job, body = found

        def render() -> str:
            from bibr.export.citations import render_references

            text, _ = render_references(
                [json.loads(body)], fmt, prefer=prefer, check_note=check_note
            )
            return text

        from bibr.export.citations import CONTENT_TYPES, EXTENSIONS

        text = await asyncio.to_thread(render)
        name = job.job_id if _SAFE_FILE_NAME.fullmatch(job.job_id) else "references"
        return Response(
            content=text.encode("utf-8"),
            media_type=f"{CONTENT_TYPES[fmt]}; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{name}{EXTENSIONS[fmt]}"'},
        )

    @app.delete("/papers/jobs/{job_id}")
    async def cancel_job(job_id: str):  # pyright: ignore[reportUnusedFunction]
        """Cancel a queued job: 200 with its (failed, ``job_cancelled``) status, also
        when it was already cancelled; 409 for a running or finished job."""
        try:
            job = await store.cancel(job_id)
        except JobStoreUnavailableError as exc:
            return _store_unavailable(job_id, exc)
        if job is None:
            return JSONResponse({"detail": "job not found"}, status_code=404)
        if is_cancelled(job):
            dispatcher = getattr(app.state, "job_dispatcher", None)
            if isinstance(dispatcher, JobDispatcher):
                await dispatcher.release_cancelled(job.job_id)
            return JSONResponse(job.status_dict())
        if job.status == "running":
            detail = "job is already running; only a queued job can be cancelled"
        else:
            detail = "job already finished"
        return JSONResponse({"detail": detail, "status": job.status}, status_code=409)
