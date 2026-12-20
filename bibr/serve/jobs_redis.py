"""Redis-backed :class:`~bibr.serve.jobs.JobStore` for multi-replica ``bibr serve``.

Several ``bibr serve`` replicas behind one load balancer point at the same
Redis (``JOBS_STORE=redis``); each keeps executing the jobs it accepted, but
status, results, and the active-job cap become global, so a poll that lands on
a different replica than the upload still answers.

**Keys** (under ``JOBS_KEY_PREFIX``, default ``bibr:jobs``):

- ``{prefix}:job:{id}`` — a hash: ``status``, ``filename``, ``created_at`` /
  ``started_at`` / ``finished_at`` (wall-clock epoch seconds), ``http_status``,
  ``error`` (JSON), ``replica``, ``owner`` (store token), ``result_size`` (encoded JSON bytes).
- ``{prefix}:result:{id}`` — the paper JSON, rendered once at completion and
  compressed. Kept apart from the hash so a status poll never drags the
  body across the wire.
- ``{prefix}:lease:{id}`` — the owner token with a short TTL that the owning
  replica renews while it holds the job.
- ``{prefix}:active`` — SET of queued/running ids, the global cap.
- ``{prefix}:finished`` — ZSET of finished ids scored by ``finished_at``, the
  global ``JOBS_MAX_RETAINED`` / ``JOBS_MAX_RETAINED_BYTES`` eviction order.

**Atomicity.** ``create`` is one Lua script: it reconciles the active set
against the job hashes (dropping ids whose record is gone, failing ids whose
owner lease lapsed), counts, refuses past ``JOBS_MAX_ACTIVE`` or admits and
writes the record and its lease — no window between the check and the
insert, whichever replica runs it. Lua was chosen over
WATCH/MULTI because the reconcile-then-count step is a read-modify-write
over a whole set, which WATCH cannot express without retries. The finish
transition (status, TTLs, result, cap release, retention pruning) is a second
script, so pruning runs under the same global order every replica sees. Only
the current lease holder may record an outcome for an active job. Any replica
may cancel a queued job. Both paths preserve existing terminal verdicts.

**TTLs and leases.** Finished job + result keys expire after
``JOBS_TTL_SECONDS``, the same window the memory store uses, and ``get`` treats
a record past that window as gone even before Redis reaps it. A queued/running
record carries an owner lease (``LEASE_TTL_SECONDS``, 60 s by default) that the
owning replica renews from a background heartbeat while it holds the job. When
the lease lapses — the replica died, or gave up recording the job's outcome —
the next poll or ``create`` on any replica fails the record (``503``, ``error_code``
``job_lost``) and its cap slot returns. Lease keys live in Redis, so no replica
compares its clock with another's. Records also keep a generous safety TTL
(24 h): records written by a replica without leases (an older release during a
rolling upgrade) still rely on it. A job owned by another replica is reported
as-is; no replica ever executes another's job.

**Failure semantics.** Every Redis touch runs under ``asyncio.timeout`` with
the connect+socket budget from ``REDIS_CONNECT_TIMEOUT_SECONDS`` /
``REDIS_SOCKET_TIMEOUT_SECONDS`` (the client carries the same socket timeouts
as a first fence). ``create``/``get``/``cancel`` raise
:class:`~bibr.serve.jobs.JobStoreUnavailableError`, which the routes turn into
``503``. The runner's transitions never raise: ``set_succeeded``/``set_failed``
retry with backoff for up to ``TRANSITION_RETRY_SECONDS`` (a blip as a job
finishes must not lose its result), then log and drop the job, whose lease
lapses so a later ``create`` fails it. A worker runs through a failed claim
request and reconciles the start time on its next heartbeat or completion
if another replica has not already cancelled or reaped the job.

**Clocks.** The memory store measures durations and TTL on the monotonic
clock. Replicas cannot share a monotonic clock, so this store records wall
timestamps (``time.time`` by default, injectable) and derives ``duration_ms``
from them; a wall-clock jump on the executing replica shows up in that one
job's duration, nothing else.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import struct
import time
import uuid
import zlib
from collections.abc import Callable, Sequence
from typing import Any, Literal

import redis.asyncio as aioredis

from bibr.config import Settings
from bibr.serve.jobs import (
    CANCELLED_ERROR,
    CANCELLED_HTTP_STATUS,
    Job,
    JobCapacityError,
    JobStoreUnavailableError,
    default_replica_id,
    encode_result,
)

logger = logging.getLogger("bibr.serve.jobs.redis")

DEFAULT_KEY_PREFIX = "bibr:jobs"
#: Safety TTL on queued/running records. Leased records are failed long before it;
#: it still bounds records from replicas that write no lease.
ACTIVE_SAFETY_TTL_SECONDS = 24 * 3600
#: Owner lease on queued/running records, renewed every quarter of it: bounds how
#: long a dead replica's jobs hold cap slots (and report a stale status).
LEASE_TTL_SECONDS = 60
#: How long ``set_succeeded``/``set_failed`` keep retrying before giving the job up.
TRANSITION_RETRY_SECONDS = 60.0
_RETRY_FIRST_DELAY = 0.1
_RETRY_MAX_DELAY = 5.0
#: Heartbeat delay after a failed renew: once Redis answers again, a create on another
#: replica fails every leased job whose lease lapsed meanwhile, so renew promptly.
_RENEW_RETRY_SECONDS = 1.0
#: Recorded on a leased job whose lease lapsed: 503 tells the client to resubmit.
LOST_HTTP_STATUS = 503
LOST_ERROR = {"detail": "replica lost the job before it finished", "error_code": "job_lost"}

#: Timeouts matching ``bibr.cache.ResponseCache`` when the settings pass none.
DEFAULT_CONNECT_TIMEOUT = 2.0
DEFAULT_SOCKET_TIMEOUT = 5.0

# Every script that can finish jobs shares these keys, arguments and eviction
# rules. A create that reaps several lost jobs prunes only once, after the scan.
# KEYS = active set, job hash, lease, finished zset.
# ARGV[1..6] = prefix, wall clock, finished TTL (s), max retained, byte budget, job ID.
_RETENTION = """
local active_set, job_key, lease_key, finished = KEYS[1], KEYS[2], KEYS[3], KEYS[4]
local prefix, now, ttl, job_id = ARGV[1], ARGV[2], ARGV[3], ARGV[6]

local function prune_finished()
  local function drop(id)
    redis.call('DEL', prefix .. ':job:' .. id, prefix .. ':result:' .. id)
    redis.call('ZREM', finished, id)
  end

  -- Past the TTL window (the keys carry EXPIRE too; this keeps the index honest).
  local cutoff = tonumber(now) - tonumber(ttl)
  for _, id in ipairs(redis.call('ZRANGEBYSCORE', finished, '-inf', cutoff)) do
    drop(id)
  end

  -- Oldest-first beyond the count or byte budget; the newest result always stays.
  local live, sizes, total = {}, {}, 0
  for _, id in ipairs(redis.call('ZRANGE', finished, 0, -1)) do
    local size = redis.call('HGET', prefix .. ':job:' .. id, 'result_size')
    if size == false then
      drop(id)
    else
      live[#live + 1] = id
      sizes[#live] = tonumber(size) or 0
      total = total + sizes[#live]
    end
  end
  local max_retained, max_bytes = tonumber(ARGV[4]), tonumber(ARGV[5])
  local count, evict = #live, 0
  while evict < count do
    local remaining = count - evict
    local over_count = remaining > max_retained
    local over_bytes = max_bytes > 0 and total > max_bytes and remaining > 1
    if not (over_count or over_bytes) then
      break
    end
    total = total - sizes[evict + 1]
    evict = evict + 1
  end
  for i = 1, evict do
    drop(live[i])
  end
end
"""

# ARGV[7..8] = lost-job HTTP status and error JSON.
_REAP = (
    _RETENTION
    + """
local function reap_if_lost(id)
  local key = prefix .. ':job:' .. id
  local status = redis.call('HGET', key, 'status')
  if status ~= 'queued' and status ~= 'running' then
    -- Drop stale active entries without changing a terminal verdict.
    redis.call('SREM', active_set, id)
    return false
  end
  -- Records from replicas that predate leases wait for the safety TTL.
  if redis.call('HEXISTS', key, 'leased') == 0
      or redis.call('EXISTS', prefix .. ':lease:' .. id) == 1 then
    return false
  end
  redis.call('SREM', active_set, id)
  redis.call('HSET', key, 'status', 'failed', 'finished_at', now,
    'http_status', ARGV[7], 'error', ARGV[8], 'result_size', 0)
  redis.call('EXPIRE', key, ttl)
  redis.call('ZADD', finished, now, id)
  return true
end
"""
)

# ARGV[9..11] = max active, active safety TTL (s), lease TTL (s).
# ARGV[12..] = hash field/value pairs.
# Returns {admitted (0/1), active count after the call}.
_CREATE_SCRIPT = (
    _REAP
    + """
local reaped = false
for _, id in ipairs(redis.call('SMEMBERS', active_set)) do
  if reap_if_lost(id) then
    reaped = true
  end
end
if reaped then
  prune_finished()
end
local active = redis.call('SCARD', active_set)
if active >= tonumber(ARGV[9]) then
  return {0, active}
end
redis.call('SADD', active_set, job_id)
for i = 12, #ARGV, 2 do
  redis.call('HSET', job_key, ARGV[i], ARGV[i + 1])
end
redis.call('EXPIRE', job_key, ARGV[10])
redis.call('SET', lease_key, redis.call('HGET', job_key, 'owner'), 'EX', ARGV[11])
return {1, active + 1}
"""
)

# Returns 1 if this poll failed the job as lost, else 0.
_REAP_LEASE_SCRIPT = (
    _REAP
    + """
if not reap_if_lost(job_id) then
  return 0
end
prune_finished()
return 1
"""
)

# ARGV[1] = key prefix, ARGV[2] = lease TTL (s), ARGV[3] = owner token,
# ARGV[4..] = pairs of held job ID and unconfirmed start time ('' if none).
# Restore a missing lease only while its original owner still holds the job.
_RENEW_SCRIPT = """
local prefix, ttl, owner = ARGV[1], ARGV[2], ARGV[3]
local gone = {}
for i = 4, #ARGV, 2 do
  local id, started = ARGV[i], ARGV[i + 1]
  local job_key, lease_key = prefix .. ':job:' .. id, prefix .. ':lease:' .. id
  local lease = redis.call('GET', lease_key)
  local status = redis.call('HGET', job_key, 'status')
  if (status == 'queued' or status == 'running')
      and redis.call('SISMEMBER', prefix .. ':active', id) == 1
      and redis.call('HGET', job_key, 'owner') == owner
      and (not lease or lease == owner) then
    redis.call('SET', lease_key, owner, 'EX', ttl)
    if started ~= '' and status == 'queued' then
      redis.call('HSET', job_key, 'status', 'running', 'started_at', started)
    end
  else
    gone[#gone + 1] = id
  end
end
return gone
"""

# KEYS = job hash, lease, active set. ARGV = started_at, owner token, job ID.
# Returns 1 = claimed, 0 = no longer ours, -1 = already running on this owner.
_RUNNING_SCRIPT = """
if redis.call('SISMEMBER', KEYS[3], ARGV[3]) == 0
    or redis.call('HGET', KEYS[1], 'owner') ~= ARGV[2]
    or redis.call('GET', KEYS[2]) ~= ARGV[2] then
  return 0
end
local status = redis.call('HGET', KEYS[1], 'status')
if status == 'running' then
  return -1
end
if status ~= 'queued' then
  return 0
end
redis.call('HSET', KEYS[1], 'status', 'running', 'started_at', ARGV[1])
return 1
"""

# KEYS[5] = result key.
# ARGV[7..11] = status, HTTP status, error JSON, result size, compressed body.
# ARGV[12] = optional required active status (a cancel passes 'queued'),
# ARGV[13] = optional CRC-32 of uncompressed result_json ('' when unavailable),
# ARGV[14] = owner token ('' for a public cancellation),
# ARGV[15] = unconfirmed start time ('' if none).
# Returns 1 = applied, 0 = gone or no longer ours, -1 = required status mismatch.
_FINISH_SCRIPT = (
    _RETENTION
    + """
local status = ARGV[7]
local required, crc32, owner, started = ARGV[12], ARGV[13], ARGV[14], ARGV[15]
local current = redis.call('HGET', job_key, 'status')
if (current ~= 'queued' and current ~= 'running')
    or redis.call('SISMEMBER', active_set, job_id) == 0 then
  return 0
end
if owner ~= '' and (redis.call('HGET', job_key, 'owner') ~= owner
    or redis.call('GET', lease_key) ~= owner) then
  return 0
end
if required ~= '' and current ~= required then
  return -1
end

redis.call('SREM', active_set, job_id)
redis.call('DEL', lease_key)
redis.call('HSET', job_key,
  'status', status, 'finished_at', now,
  'http_status', ARGV[8], 'error', ARGV[9], 'result_size', ARGV[10])
if started ~= '' and current == 'queued' then
  redis.call('HSET', job_key, 'started_at', started)
end
if crc32 ~= '' then
  redis.call('HSET', job_key, 'result_crc32', crc32)
end
redis.call('EXPIRE', job_key, ttl)
if status == 'succeeded' then
  redis.call('SET', KEYS[5], ARGV[11], 'EX', ttl)
end
redis.call('ZADD', finished, now, job_id)
prune_finished()
return 1
"""
)


_GZIP_HEADER = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"


def _zlib_to_gzip(raw: bytes, crc32: int, size: int) -> bytes | None:
    """Wrap a standard RFC-1950 zlib DEFLATE stream as an RFC-1952 gzip stream.

    Both formats carry the identical raw DEFLATE payload; replacing the 2-byte
    zlib header and 4-byte Adler-32 trailer with the 10-byte gzip header and
    8-byte CRC32/ISIZE trailer avoids decompressing and recompressing large
    results on gzip-encoded HTTP responses.
    """
    if len(raw) < 6:
        return None
    cmf, flg = raw[0], raw[1]
    if (cmf & 0x0F) != 8 or (flg & 0x20) != 0 or ((cmf << 8) + flg) % 31 != 0:
        return None
    trailer = struct.pack("<II", crc32 & 0xFFFFFFFF, size & 0xFFFFFFFF)
    return b"".join((_GZIP_HEADER, memoryview(raw)[2:-4], trailer))


def _text(value: bytes | str | None) -> str | None:
    if value is None:
        return None
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _float_or_none(value: bytes | str | None) -> float | None:
    text = _text(value)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


class RedisJobStore:
    """Shared job store on ``redis.asyncio`` — see the module docstring for the design.

    ``client_factory`` (``url -> redis.asyncio.Redis``) lets tests inject a fake
    server; ``wall_clock`` is injectable the same way as the memory store's.
    """

    def __init__(
        self,
        url: str,
        *,
        key_prefix: str = DEFAULT_KEY_PREFIX,
        replica_id: str | None = None,
        connect_timeout: float | None = None,
        socket_timeout: float | None = None,
        wall_clock: Callable[[], float] = time.time,
        active_ttl_seconds: int = ACTIVE_SAFETY_TTL_SECONDS,
        lease_ttl_seconds: int = LEASE_TTL_SECONDS,
        transition_retry_seconds: float = TRANSITION_RETRY_SECONDS,
        client_factory: Callable[[str], Any] | None = None,
        compress_level: int = 3,
        compression: Literal["zstd", "zlib"] = "zstd",
    ) -> None:
        self._prefix = key_prefix.rstrip(":") or DEFAULT_KEY_PREFIX
        self._replica_id = replica_id or default_replica_id()
        # A configured replica name can be reused across process restarts.
        self._owner_token = uuid.uuid4().hex
        self._wall_clock = wall_clock
        self._active_ttl = max(1, int(active_ttl_seconds))
        self._lease_ttl = max(1, int(lease_ttl_seconds))
        self._retry_seconds = max(0.0, float(transition_retry_seconds))
        self._compress_level = compress_level
        self._compression = compression
        self._connect_timeout = (
            DEFAULT_CONNECT_TIMEOUT if connect_timeout is None else float(connect_timeout)
        )
        self._socket_timeout = (
            DEFAULT_SOCKET_TIMEOUT if socket_timeout is None else float(socket_timeout)
        )
        # A command may have to (re)connect before it can wait for its reply.
        self._op_timeout = self._connect_timeout + self._socket_timeout
        factory = client_factory or self._default_client
        self._redis = factory(url)
        self._create_script = self._redis.register_script(_CREATE_SCRIPT)
        self._running_script = self._redis.register_script(_RUNNING_SCRIPT)
        self._finish_script = self._redis.register_script(_FINISH_SCRIPT)
        self._renew_script = self._redis.register_script(_RENEW_SCRIPT)
        self._reap_lease_script = self._redis.register_script(_REAP_LEASE_SCRIPT)
        # Jobs this replica created and has not let go of: the heartbeat renews
        # their leases.
        self._owned: set[str] = set()
        self._unconfirmed_starts: dict[str, str] = {}
        self._heartbeat: asyncio.Task | None = None
        self._renew_failing = False
        self._closed = False

    def _default_client(self, url: str):
        return aioredis.Redis.from_url(
            url,
            decode_responses=False,  # result bodies are binary
            socket_connect_timeout=self._connect_timeout,
            socket_timeout=self._socket_timeout,
            socket_keepalive=True,
            health_check_interval=30,
        )

    # -- keys ----------------------------------------------------------------

    @property
    def replica_id(self) -> str:
        return self._replica_id

    @property
    def key_prefix(self) -> str:
        return self._prefix

    @property
    def operation_timeout(self) -> float:
        return self._op_timeout

    @property
    def active_key(self) -> str:
        return f"{self._prefix}:active"

    @property
    def finished_key(self) -> str:
        return f"{self._prefix}:finished"

    def job_key(self, job_id: str) -> str:
        return f"{self._prefix}:job:{job_id}"

    def result_key(self, job_id: str) -> str:
        return f"{self._prefix}:result:{job_id}"

    def lease_key(self, job_id: str) -> str:
        return f"{self._prefix}:lease:{job_id}"

    # -- plumbing ------------------------------------------------------------

    async def _bounded(self, what: str, awaitable):
        """Run one Redis call under the operation budget; any failure → unavailable."""
        try:
            # Keep external cancellation even if Redis finishes in the same loop
            # turn. Python 3.11's wait_for can swallow it and strand shutdown.
            async with asyncio.timeout(self._op_timeout):
                return await awaitable
        except Exception as exc:  # RedisError, TimeoutError, OSError, ...
            raise JobStoreUnavailableError(
                f"redis job store {what} failed: {type(exc).__name__}: {exc}"
            ) from exc

    async def _retrying(self, what: str, call: Callable[[], Any]):
        """``_bounded`` with backoff until Redis answers or the retry budget runs out.

        ``call`` makes a fresh awaitable per attempt. Only for idempotent scripts: an
        attempt whose reply was lost may have run.
        """
        deadline = time.monotonic() + self._retry_seconds
        delay = _RETRY_FIRST_DELAY
        while True:
            try:
                return await self._bounded(what, call())
            except JobStoreUnavailableError as exc:
                remaining = deadline - time.monotonic()
                task = asyncio.current_task()
                # A task cancelled while a dependency consumed the CancelledError must
                # not sit out the budget: shutdown waits for it, the lease covers the job.
                if remaining <= 0 or (task is not None and task.cancelling()):
                    raise
                if delay == _RETRY_FIRST_DELAY:
                    logger.warning("%s; retrying for up to %.1fs", exc, remaining)
                await asyncio.sleep(min(delay, remaining))
                delay = min(delay * 2, _RETRY_MAX_DELAY)

    def _start_heartbeat(self) -> None:
        if self._closed:
            return
        loop = asyncio.get_running_loop()
        task = self._heartbeat
        # A task left on another (finished) loop no longer runs.
        if task is None or task.done() or task.get_loop() is not loop:
            self._heartbeat = loop.create_task(self._heartbeat_loop(), name="bibr-job-leases")

    async def _heartbeat_loop(self) -> None:
        interval = self._lease_ttl / 4
        delay = interval
        while True:
            await asyncio.sleep(delay)
            try:
                renewed = await self._renew_leases()
            except Exception:
                # A dead heartbeat would let every lease lapse under live jobs.
                logger.exception("job lease heartbeat failed")
                renewed = False
            delay = interval if renewed else min(interval, _RENEW_RETRY_SECONDS)

    def _release(self, job_id: str) -> None:
        self._owned.discard(job_id)
        self._unconfirmed_starts.pop(job_id, None)

    async def _renew_leases(self) -> bool:
        """Renew the lease of every job this replica holds; forget the ones that ended.

        Returns False when Redis did not answer.
        """
        if not self._owned:
            return True
        held = sorted(self._owned)
        args: list[Any] = [self._prefix, self._lease_ttl, self._owner_token]
        for job_id in held:
            args.extend((job_id, self._unconfirmed_starts.get(job_id, "")))
        try:
            gone = await self._bounded("renew leases", self._renew_script(args=args))
        except JobStoreUnavailableError as exc:
            # Retried every second during an outage: warn once per outage.
            log = logger.debug if self._renew_failing else logger.warning
            log("could not renew %d job lease(s) (%s)", len(held), exc)
            self._renew_failing = True
            return False
        self._renew_failing = False
        for raw in gone:
            if gone_id := _text(raw):
                self._release(gone_id)
        return True

    def _job_from_fields(self, job_id: str, fields: dict) -> Job:
        decoded = {_text(key): value for key, value in fields.items()}
        error_raw = _text(decoded.get("error"))
        error: dict | None = None
        if error_raw:
            try:
                parsed = json.loads(error_raw)
                error = parsed if isinstance(parsed, dict) else {"detail": str(parsed)}
            except ValueError:
                error = {"detail": "job failed"}
        http_status_raw = _text(decoded.get("http_status"))
        size_raw = _text(decoded.get("result_size"))
        return Job(
            job_id=job_id,
            filename=_text(decoded.get("filename")) or "",
            status=_text(decoded.get("status")) or "queued",
            created_wall=_float_or_none(decoded.get("created_at")) or 0.0,
            started_wall=_float_or_none(decoded.get("started_at")),
            finished_wall=_float_or_none(decoded.get("finished_at")),
            http_status=int(http_status_raw) if http_status_raw else None,
            error=error,
            replica=_text(decoded.get("replica")),
            result_size_hint=int(size_raw) if size_raw and size_raw.isdigit() else None,
        )

    def _expired(self, job: Job) -> bool:
        if job.finished_wall is None:
            return False
        return (self._wall_clock() - job.finished_wall) > int(Settings.jobs.ttl_seconds)

    def _transition_call(self, job_id: str, now: float) -> tuple[list[str], list[Any]]:
        """Shared KEYS and ARGV for the Lua retention rules."""
        keys = [self.active_key, self.job_key(job_id), self.lease_key(job_id), self.finished_key]
        args: list[Any] = [
            self._prefix,
            repr(now),
            max(1, int(Settings.jobs.ttl_seconds)),
            Settings.jobs.max_retained,
            Settings.jobs.max_retained_bytes,
            job_id,
        ]
        return keys, args

    def _reap_call(self, job_id: str, now: float) -> tuple[list[str], list[Any]]:
        keys, args = self._transition_call(job_id, now)
        args.extend((LOST_HTTP_STATUS, json.dumps(LOST_ERROR)))
        return keys, args

    # -- JobStore protocol ---------------------------------------------------

    async def create(self, *, filename: str) -> Job:
        job_id = uuid.uuid4().hex
        now = self._wall_clock()
        fields = {
            "status": "queued",
            "filename": filename,
            "created_at": repr(now),
            "replica": self._replica_id,
            "owner": self._owner_token,
            # Marks a record whose lease create may enforce (see _CREATE_SCRIPT).
            "leased": "1",
        }
        max_active = Settings.jobs.max_active
        keys, args = self._reap_call(job_id, now)
        args.extend((max_active, self._active_ttl, self._lease_ttl))
        for key, value in fields.items():
            args.extend((key, value))
        admitted, active = await self._bounded("create", self._create_script(keys=keys, args=args))
        if not int(admitted):
            raise JobCapacityError(f"active job cap reached ({int(active)}/{max_active})")
        self._owned.add(job_id)
        self._start_heartbeat()
        return Job(
            job_id=job_id,
            filename=filename,
            created_wall=now,
            replica=self._replica_id,
        )

    async def _reap_if_lease_lost(
        self, job_id: str, job: Job, fields: dict, lease_exists: int
    ) -> Job:
        """Fail a leased active job whose owner lease has lapsed so pollers don't hang."""
        if (
            job.status in ("queued", "running")
            and not lease_exists
            and (b"leased" in fields or "leased" in fields)
        ):
            now = self._wall_clock()
            keys, args = self._reap_call(job_id, now)
            reaped = await self._bounded(
                "reap expired lease", self._reap_lease_script(keys=keys, args=args)
            )
            if int(reaped):
                job.status = "failed"
                job.finished_wall = now
                job.http_status = LOST_HTTP_STATUS
                job.error = dict(LOST_ERROR)
                job.result_size_hint = 0
        return job

    @staticmethod
    def _decompress_result(raw: bytes) -> bytes:
        from bibr.utils.compression import is_zstd, zstd_decompress

        if is_zstd(raw):
            return zstd_decompress(raw)
        return zlib.decompress(raw)

    async def get(self, job_id: str, *, include_result: bool = True) -> Job | None:
        raw: bytes | None = None
        pipe = self._redis.pipeline(transaction=False)
        pipe.hgetall(self.job_key(job_id))
        pipe.exists(self.lease_key(job_id))
        if include_result:
            pipe.get(self.result_key(job_id))
            fields, lease_exists, raw = await self._bounded("get", pipe.execute())
        else:
            fields, lease_exists = await self._bounded("get", pipe.execute())
        if not fields:
            return None
        job = self._job_from_fields(job_id, fields)
        job = await self._reap_if_lease_lost(job_id, job, fields, int(lease_exists))
        if self._expired(job):
            return None
        if raw is not None:
            try:
                job.result_json = await asyncio.to_thread(self._decompress_result, raw)
            except (zlib.error, OSError, ValueError):
                logger.error(
                    "job %s: stored result is not valid compressed data; dropping it", job_id
                )
        return job

    async def get_many(
        self, job_ids: Sequence[str], *, include_result: bool = False
    ) -> dict[str, Job]:
        """Fetch many jobs in one Redis pipeline round-trip."""
        if not job_ids:
            return {}
        pipe = self._redis.pipeline(transaction=False)
        for job_id in job_ids:
            pipe.hgetall(self.job_key(job_id))
            pipe.exists(self.lease_key(job_id))
            if include_result:
                pipe.get(self.result_key(job_id))
        replies = await self._bounded("get_many", pipe.execute())
        stride = 3 if include_result else 2
        found: dict[str, Job] = {}
        raw_blobs: dict[str, bytes] = {}
        for idx, job_id in enumerate(job_ids):
            base = idx * stride
            fields = replies[base]
            if not fields:
                continue
            lease_exists = int(replies[base + 1])
            job = self._job_from_fields(job_id, fields)
            job = await self._reap_if_lease_lost(job_id, job, fields, lease_exists)
            if self._expired(job):
                continue
            found[job_id] = job
            if include_result and replies[base + 2] is not None:
                raw_blobs[job_id] = replies[base + 2]
        if raw_blobs:

            def _decode_all() -> dict[str, bytes | None]:
                out: dict[str, bytes | None] = {}
                for jid, blob in raw_blobs.items():
                    try:
                        out[jid] = self._decompress_result(blob)
                    except (zlib.error, OSError, ValueError):
                        out[jid] = None
                return out

            decoded = await asyncio.to_thread(_decode_all)
            for jid, body in decoded.items():
                if body is not None:
                    found[jid].result_json = body
        return found

    async def get_with_zstd(self, job_id: str, *, min_bytes: int = 0) -> Job | None:
        """Fetch job status + result, serving stored Zstd bytes with zero decompression."""
        from bibr.utils.compression import is_zstd

        pipe = self._redis.pipeline(transaction=False)
        pipe.hgetall(self.job_key(job_id))
        pipe.exists(self.lease_key(job_id))
        pipe.get(self.result_key(job_id))
        fields, lease_exists, raw = await self._bounded("get", pipe.execute())
        if not fields:
            return None
        job = self._job_from_fields(job_id, fields)
        job = await self._reap_if_lease_lost(job_id, job, fields, int(lease_exists))
        if self._expired(job):
            return None
        if raw is not None:
            if is_zstd(raw) and (job.result_size_hint is None or job.result_size_hint >= min_bytes):
                job.result_zstd = raw
                return job
            try:
                job.result_json = await asyncio.to_thread(self._decompress_result, raw)
            except (zlib.error, OSError, ValueError):
                logger.error(
                    "job %s: stored result is not valid compressed data; dropping it", job_id
                )
        return job

    async def get_with_gzip(self, job_id: str, *, min_bytes: int = 0) -> Job | None:
        """Fetch job status + result, serving a zero-recompress gzip stream when stored as zlib.

        When the stored result is legacy RFC-1950 zlib with ``result_crc32`` and at least
        *min_bytes* uncompressed, ``job.result_gzip`` is populated directly without
        recompression. Zstd-stored records (or legacy records without ``result_crc32``)
        populate ``job.result_json`` for off-loop gzip compression by the route.
        """
        from bibr.utils.compression import is_zstd

        pipe = self._redis.pipeline(transaction=False)
        pipe.hgetall(self.job_key(job_id))
        pipe.exists(self.lease_key(job_id))
        pipe.get(self.result_key(job_id))
        fields, lease_exists, raw = await self._bounded("get", pipe.execute())
        if not fields:
            return None
        job = self._job_from_fields(job_id, fields)
        job = await self._reap_if_lease_lost(job_id, job, fields, int(lease_exists))
        if self._expired(job):
            return None
        if raw is not None:
            if not is_zstd(raw):
                crc_raw = _text(fields.get(b"result_crc32") or fields.get("result_crc32"))
                if (
                    crc_raw
                    and crc_raw.isdigit()
                    and job.result_size_hint is not None
                    and job.result_size_hint >= min_bytes
                ):
                    gz = _zlib_to_gzip(raw, int(crc_raw), job.result_size_hint)
                    if gz is not None:
                        job.result_gzip = gz
                        return job
            try:
                job.result_json = await asyncio.to_thread(self._decompress_result, raw)
            except (zlib.error, OSError, ValueError):
                logger.error(
                    "job %s: stored result is not valid compressed data; dropping it", job_id
                )
        return job

    async def get_result_gzip(self, job_id: str) -> bytes | None:
        """Return gzip-encoded result bytes for *job_id* without recompression when possible."""
        job = await self.get_with_gzip(job_id, min_bytes=0)
        if job is None:
            return None
        if job.result_gzip is not None:
            return job.result_gzip
        if job.result_json is not None:
            return await asyncio.to_thread(gzip.compress, job.result_json, self._compress_level)
        return None

    async def discard(self, job_id: str) -> None:
        # Let go first: a record left behind is failed once its lease lapses.
        self._release(job_id)
        pipe = self._redis.pipeline(transaction=True)
        pipe.srem(self.active_key, job_id)
        pipe.delete(self.job_key(job_id), self.result_key(job_id), self.lease_key(job_id))
        try:
            await self._bounded("discard", pipe.execute())
        except JobStoreUnavailableError as exc:
            logger.error("job %s: could not discard the job record (%s)", job_id, exc)

    async def set_running(self, job_id: str) -> bool:
        started = repr(self._wall_clock())
        try:
            claimed = await self._bounded(
                "set_running",
                self._running_script(
                    keys=[self.job_key(job_id), self.lease_key(job_id), self.active_key],
                    args=[started, self._owner_token, job_id],
                ),
            )
        except JobStoreUnavailableError as exc:
            # Run our job through an outage. Confirm the claim atomically with
            # the next renew or finish, unless a cancellation won the race.
            logger.error("job %s: could not record the running state (%s)", job_id, exc)
            if job_id not in self._owned:
                return False
            self._unconfirmed_starts[job_id] = started
            return True
        if int(claimed) == 0:
            self._release(job_id)
        return int(claimed) == 1

    async def cancel(self, job_id: str) -> Job | None:
        keys, args = self._finish_call(
            job_id,
            status="failed",
            http_status=CANCELLED_HTTP_STATUS,
            error=CANCELLED_ERROR,
            result=b"",
            result_size=0,
            required="queued",
            cancel=True,
        )
        if int(await self._bounded("cancel", self._finish_script(keys=keys, args=args))) == 1:
            self._release(job_id)
        return await self.get(job_id, include_result=False)

    def _render(self, result: object) -> tuple[int, bytes, int | None]:
        from bibr.serve.worker import PreEncodedJson
        from bibr.utils.compression import zstd_compress

        if self._compression == "zstd":
            if isinstance(result, PreEncodedJson) and result.zstd is not None:
                raw_size = result.raw_size if result.raw_size is not None else len(result.data)
                return raw_size, result.zstd, None
            encoded = encode_result(result)
            return len(encoded), zstd_compress(encoded, level=self._compress_level), None
        encoded = encode_result(result)
        return (
            len(encoded),
            zlib.compress(encoded, self._compress_level),
            zlib.crc32(encoded) & 0xFFFFFFFF,
        )

    async def set_succeeded(self, job_id: str, result: object) -> None:
        # Encode/compress off the loop: a large export takes real CPU time.
        raw_size, compressed, crc32 = await asyncio.to_thread(self._render, result)
        await self._finish(
            job_id,
            status="succeeded",
            http_status=None,
            error=None,
            result=compressed,
            result_size=raw_size,
            result_crc32=crc32,
        )

    async def set_failed(
        self, job_id: str, *, http_status: int | None, error: dict, required: str = ""
    ) -> None:
        await self._finish(
            job_id,
            status="failed",
            http_status=http_status,
            error=error,
            result=b"",
            result_size=0,
            required=required,
        )

    async def _finish(
        self,
        job_id: str,
        *,
        status: str,
        http_status: int | None,
        error: dict | None,
        result: bytes,
        result_size: int,
        required: str = "",
        result_crc32: int | None = None,
    ) -> None:
        keys, args = self._finish_call(
            job_id,
            status=status,
            http_status=http_status,
            error=error,
            result=result,
            result_size=result_size,
            required=required,
            result_crc32=result_crc32,
        )
        outcome = 0
        try:
            # A retry after a lost reply finds the terminal verdict and changes nothing.
            outcome = await self._retrying(
                f"set_{status} (job {job_id})",
                lambda: self._finish_script(keys=keys, args=args),
            )
        except JobStoreUnavailableError as exc:
            logger.error(
                "job %s: could not record %s (%s); its lease lapses and a later create fails it",
                job_id,
                status,
                exc,
            )
        finally:
            # A conditional shutdown write can miss a still-running job. Keep
            # its lease until the owning worker finishes or gives up.
            if outcome != -1:
                self._release(job_id)

    def _finish_call(
        self,
        job_id: str,
        *,
        status: str,
        http_status: int | None,
        error: dict | None,
        result: bytes,
        result_size: int,
        required: str = "",
        result_crc32: int | None = None,
        cancel: bool = False,
    ) -> tuple[list[str], list[Any]]:
        """KEYS and ARGV for ``_FINISH_SCRIPT``."""
        keys, args = self._transition_call(job_id, self._wall_clock())
        keys.append(self.result_key(job_id))
        args.extend(
            (
                status,
                "" if http_status is None else str(http_status),
                "" if error is None else json.dumps(error),
                result_size,
                result,
                required,
                "" if result_crc32 is None else str(result_crc32),
                "" if cancel else self._owner_token,
                "" if cancel else self._unconfirmed_starts.get(job_id, ""),
            )
        )
        return keys, args

    async def ping(self) -> None:
        """Bounded liveness probe for ``/ready``; raises when Redis does not answer."""
        await self._bounded("ping", self._redis.ping())

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        heartbeat, self._heartbeat = self._heartbeat, None
        if heartbeat is not None and not heartbeat.done():
            try:
                heartbeat.cancel()
            except RuntimeError:  # its loop is already closed
                pass
            else:
                if heartbeat.get_loop() is asyncio.get_running_loop():
                    await asyncio.gather(heartbeat, return_exceptions=True)
        try:
            await self._redis.aclose()
        except Exception as exc:
            logger.debug("redis job store close failed: %s", exc)
