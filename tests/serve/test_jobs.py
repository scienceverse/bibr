"""Tests for the async job API (D1) — job store lifecycle (both backends) + HTTP routes."""

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, call

import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from bibr.config import Settings
from bibr.serve import jobs as jobs_mod
from bibr.serve.ingress import UploadStore
from bibr.serve.jobs import JobCapacityError, JobStore, MemoryJobStore, register_job_routes


def test_job_result_rejects_non_object_in_storage():
    job = jobs_mod.Job(job_id="1", filename="a.pdf", result_json=b"[]")
    with pytest.raises(ValueError, match="JSON object"):
        _ = job.result


class _Clock:
    """Controllable monotonic clock."""

    def __init__(self, start: float = 1000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class _FakeTracker:
    """Descriptor dispatch double; the real tracker is covered in ingress tests."""

    def __init__(self, *, result=None, error=None):
        self.result = result
        self.error = error
        self.descriptors = []
        self.discarded = []

    async def submit(self, descriptor, request_state=None):
        self.descriptors.append(descriptor)
        if self.error is not None:
            raise self.error
        return self.result

    async def discard(self, descriptor):
        self.discarded.append(descriptor)


# --------------------------------------------------------------------------- #
# JobStore unit tests (parametrized over the memory and Redis backends)
# --------------------------------------------------------------------------- #


class _MemoryHarness:
    """Builds ``MemoryJobStore`` instances; ``clock`` drives its monotonic clock."""

    backend = "memory"

    def __init__(self):
        self.stores = []

    def make(self, clock=None, *, replica_id="replica-a"):
        store = MemoryJobStore(clock=clock or time.monotonic, replica_id=replica_id)
        self.stores.append(store)
        return store

    async def count(self, store) -> int:
        return len(store._jobs)

    async def close(self):
        for store in self.stores:
            await store.close()


class _RedisHarness:
    """Builds ``RedisJobStore`` instances on one shared fake server.

    ``clock`` drives the store's wall clock (the Redis store has no monotonic
    clock — replicas cannot share one), so the same ``_Clock`` exercises TTL and
    duration logic on both backends.
    """

    backend = "redis"
    prefix = "test:jobs"

    def __init__(self):
        self.fakeredis = pytest.importorskip("fakeredis")
        pytest.importorskip("lupa")  # Lua scripting in fakeredis
        self.server = self.fakeredis.FakeServer()
        self.stores = []

    def client(self, _url=None):
        return self.fakeredis.aioredis.FakeRedis(server=self.server)

    def make(self, clock=None, *, replica_id="replica-a", **kwargs):
        from bibr.serve.jobs_redis import RedisJobStore

        store = RedisJobStore(
            "redis://fake",
            key_prefix=self.prefix,
            replica_id=replica_id,
            wall_clock=clock or time.time,
            client_factory=self.client,
            **kwargs,
        )
        self.stores.append(store)
        return store

    async def count(self, store) -> int:
        return len(await store._redis.keys(f"{self.prefix}:job:*"))

    async def close(self):
        for store in self.stores:
            await store.close()


@pytest.fixture(params=["memory", "redis"])
async def harness(request):
    harness = _MemoryHarness() if request.param == "memory" else _RedisHarness()
    try:
        yield harness
    finally:
        await harness.close()


class TestJobStore:
    """Behaviour every ``JobStore`` backend must share (parametrized over both)."""

    async def test_create_and_get(self, harness):
        store = harness.make()
        job = await store.create(filename="a.pdf")
        assert job.status == "queued"
        assert job.filename == "a.pdf"
        assert job.replica == "replica-a"
        got = await store.get(job.job_id)
        assert got is not None
        assert got.job_id == job.job_id
        assert got.status == "queued"
        assert got.filename == "a.pdf"
        assert got.status_dict()["replica"] == "replica-a"

    async def test_lifecycle_transitions(self, harness):
        clock = _Clock()
        store = harness.make(clock)
        job = await store.create(filename="a.pdf")
        clock.advance(1)
        await store.set_running(job.job_id)
        assert (await store.get(job.job_id)).status == "running"
        clock.advance(2.5)
        await store.set_succeeded(job.job_id, {"paper_id": "x"})
        done = await store.get(job.job_id)
        assert done.status == "succeeded"
        assert done.result == {"paper_id": "x"}
        assert done.duration_ms == 2500
        status = done.status_dict()
        assert status["duration_ms"] == 2500
        assert status["result_url"] == f"/papers/jobs/{job.job_id}/result"
        # A status poll may leave the body behind but still knows its size.
        summary = await store.get(job.job_id, include_result=False)
        assert summary.status == "succeeded"
        assert summary.result_size == len(jobs_mod.encode_result({"paper_id": "x"}))

    async def test_failed_records_status_and_error(self, harness):
        store = harness.make()
        job = await store.create(filename="a.pdf")
        await store.set_failed(job.job_id, http_status=422, error={"detail": "bad parse"})
        got = await store.get(job.job_id)
        assert got.status == "failed"
        assert got.http_status == 422
        assert got.status_dict()["error"] == {"detail": "bad parse"}
        assert got.result_size == 0

    @pytest.mark.parametrize("first", ["succeeded", "failed", "cancelled"])
    async def test_first_terminal_transition_keeps_its_verdict_and_expiry(
        self, harness, monkeypatch, first
    ):
        monkeypatch.setattr(Settings.jobs, "ttl_seconds", 100)
        clock = _Clock()
        store = harness.make(clock)
        jid = (await store.create(filename="a.pdf")).job_id
        if first == "cancelled":
            await store.cancel(jid)
        else:
            assert await store.set_running(jid)
            if first == "succeeded":
                await store.set_succeeded(jid, {"paper_id": "original"})
            else:
                await store.set_failed(jid, http_status=422, error={"detail": "bad parse"})
        original = await store.get(jid)
        status = original.status_dict()
        body = original.raw_json_bytes()
        size = original.result_size

        clock.advance(50)
        assert not await store.set_running(jid)
        await store.set_succeeded(jid, {"paper_id": "late"})
        await store.set_failed(jid, http_status=503, error={"detail": "late"})
        await store.set_failed(jid, http_status=500, error={}, required=original.status)
        await store.cancel(jid)
        done = await store.get(jid)
        assert done.status_dict() == status
        assert done.raw_json_bytes() == body
        assert done.result_size == size
        clock.advance(51)
        assert await store.get(jid) is None

    async def test_ttl_purge_on_access(self, harness, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "ttl_seconds", 100)
        clock = _Clock()
        store = harness.make(clock)
        job = await store.create(filename="a.pdf")
        await store.set_succeeded(job.job_id, {"ok": True})
        # Still within TTL.
        clock.advance(50)
        assert await store.get(job.job_id) is not None
        # Past TTL → purged lazily on access.
        clock.advance(60)
        assert await store.get(job.job_id) is None

    async def test_unfinished_jobs_never_purged(self, harness, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "ttl_seconds", 10)
        clock = _Clock()
        store = harness.make(clock)
        job = await store.create(filename="a.pdf")
        clock.advance(10_000)
        # Queued job has no finished timestamp → never expires on the job TTL.
        assert await store.get(job.job_id) is not None

    async def test_max_active_cap_raises(self, harness, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "max_active", 2)
        store = harness.make()
        await store.create(filename="1.pdf")
        await store.create(filename="2.pdf")
        with pytest.raises(JobCapacityError):
            await store.create(filename="3.pdf")

    async def test_finished_jobs_free_capacity(self, harness, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "max_active", 1)
        store = harness.make()
        j1 = await store.create(filename="1.pdf")
        with pytest.raises(JobCapacityError):
            await store.create(filename="2.pdf")
        await store.set_succeeded(j1.job_id, {"ok": True})
        # j1 no longer active → slot freed.
        j2 = await store.create(filename="2.pdf")
        assert j2.status == "queued"

    async def test_discard_frees_capacity(self, harness, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "max_active", 1)
        store = harness.make()
        job = await store.create(filename="1.pdf")
        await store.discard(job.job_id)
        assert await store.get(job.job_id) is None
        assert (await store.create(filename="2.pdf")).status == "queued"

    async def test_transitions_on_a_discarded_job_are_noops(self, harness):
        store = harness.make()
        job = await store.create(filename="1.pdf")
        await store.discard(job.job_id)
        await store.set_running(job.job_id)
        await store.set_succeeded(job.job_id, {"ok": True})
        await store.set_failed(job.job_id, http_status=500, error={"detail": "x"})
        assert await store.get(job.job_id) is None
        assert await harness.count(store) == 0

    async def test_completed_result_retention_is_bounded(self, harness, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "max_retained", 2)
        clock = _Clock()
        store = harness.make(clock)
        jobs = []
        for i in range(3):
            job = await store.create(filename=f"{i}.pdf")
            await store.set_succeeded(job.job_id, {"index": i})
            jobs.append(job)
            clock.advance(1)

        assert await harness.count(store) == 2
        assert await store.get(jobs[0].job_id) is None
        assert await store.get(jobs[1].job_id) is not None
        assert await store.get(jobs[2].job_id) is not None

    async def test_result_retention_is_bounded_by_bytes(self, harness, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "max_retained", 128)
        payload = {"text": "x" * 100}
        one = len(jobs_mod.encode_result(payload))
        monkeypatch.setattr(Settings.jobs, "max_retained_bytes", 2 * one)
        clock = _Clock()
        store = harness.make(clock)
        jobs = []
        for i in range(3):
            job = await store.create(filename=f"{i}.pdf")
            await store.set_succeeded(job.job_id, payload)
            jobs.append(job)
            clock.advance(1)

        # Three results overflow a two-result budget: the oldest goes, count untouched.
        assert await store.get(jobs[0].job_id) is None
        assert await store.get(jobs[1].job_id) is not None
        assert await store.get(jobs[2].job_id) is not None
        # A failed job holds no result body, so it costs nothing against the budget.
        failed = await store.create(filename="f.pdf")
        await store.set_failed(failed.job_id, http_status=422, error={"detail": "bad"})
        assert (await store.get(failed.job_id)).result_size == 0
        assert await harness.count(store) == 3

    async def test_newest_result_survives_the_byte_budget(self, harness, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "max_retained_bytes", 16)
        clock = _Clock()
        store = harness.make(clock)
        first = await store.create(filename="1.pdf")
        await store.set_succeeded(first.job_id, {"text": "x" * 100})
        clock.advance(1)
        # Larger than the whole budget, yet still fetchable while it is the newest.
        assert (await store.get(first.job_id)).result_size > 16
        second = await store.create(filename="2.pdf")
        await store.set_succeeded(second.job_id, {"text": "y" * 100})
        assert await store.get(first.job_id) is None
        assert (await store.get(second.job_id)).result == {"text": "y" * 100}

    async def test_zero_byte_budget_keeps_count_only_retention(self, harness, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "max_retained_bytes", 0)
        monkeypatch.setattr(Settings.jobs, "max_retained", 128)
        store = harness.make()
        for i in range(3):
            job = await store.create(filename=f"{i}.pdf")
            await store.set_succeeded(job.job_id, {"text": "x" * 1000})
        assert await harness.count(store) == 3


class TestJobCancel:
    """``cancel`` and the queued-only claim, shared by both backends."""

    async def test_cancel_fails_a_queued_job_and_frees_its_slot(self, harness, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "max_active", 1)
        store = harness.make()
        job = await store.create(filename="a.pdf")
        cancelled = await store.cancel(job.job_id)
        assert cancelled.status == "failed"
        assert cancelled.http_status == 410
        assert cancelled.error == jobs_mod.CANCELLED_ERROR
        assert jobs_mod.is_cancelled(cancelled)
        got = await store.get(job.job_id)
        assert jobs_mod.is_cancelled(got)
        assert got.finished_wall is not None
        assert got.status_dict()["error"]["error_code"] == "job_cancelled"
        assert (await store.create(filename="b.pdf")).status == "queued"  # the slot is free

    async def test_cancel_again_returns_the_cancelled_job(self, harness):
        store = harness.make()
        job = await store.create(filename="a.pdf")
        await store.cancel(job.job_id)
        assert jobs_mod.is_cancelled(await store.cancel(job.job_id))

    async def test_cancel_leaves_running_and_finished_jobs_alone(self, harness):
        store = harness.make()
        running = await store.create(filename="r.pdf")
        assert await store.set_running(running.job_id) is True
        done = await store.create(filename="d.pdf")
        await store.set_running(done.job_id)
        await store.set_succeeded(done.job_id, {"paper_id": "d"})
        failed = await store.create(filename="f.pdf")
        await store.set_failed(failed.job_id, http_status=422, error={"detail": "bad parse"})
        for job, status in ((running, "running"), (done, "succeeded"), (failed, "failed")):
            got = await store.cancel(job.job_id)
            assert got.status == status
            assert not jobs_mod.is_cancelled(got)
        assert (await store.get(done.job_id)).result == {"paper_id": "d"}
        assert (await store.get(failed.job_id)).error == {"detail": "bad parse"}

    async def test_cancel_of_an_unknown_job_is_none(self, harness):
        assert await harness.make().cancel("0" * 32) is None

    async def test_a_cancelled_job_cannot_be_claimed(self, harness):
        store = harness.make()
        job = await store.create(filename="a.pdf")
        await store.cancel(job.job_id)
        assert await store.set_running(job.job_id) is False
        got = await store.get(job.job_id)
        assert jobs_mod.is_cancelled(got)
        assert got.started_wall is None

    async def test_claiming_a_missing_record_skips_the_job(self, harness):
        # Nothing can record the outcome of a job whose record is gone.
        assert await harness.make().set_running("0" * 32) is False

    async def test_a_cancelled_job_evicted_before_dequeue_never_runs(self, harness, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "max_retained", 1)
        clock = _Clock()
        store = harness.make(clock)
        cancelled = await store.create(filename="cancelled.pdf")
        await store.cancel(cancelled.job_id)
        clock.advance(1)
        later = await store.create(filename="later.pdf")
        await store.set_succeeded(later.job_id, {"ok": True})
        assert await store.get(cancelled.job_id) is None  # evicted as the oldest finished

        tracker = _FakeTracker(result={"paper_id": "x"})
        descriptor = {"upload_id": "cancelled.pdf"}
        await jobs_mod._run_job(
            store=store, job_id=cancelled.job_id, descriptor=descriptor, tracker=tracker
        )
        assert tracker.descriptors == []
        assert tracker.discarded == [descriptor]


class TestJobDispatcher:
    async def test_close_stops_worker_if_job_suppresses_cancellation(self, monkeypatch):
        entered = asyncio.Event()
        started = []

        async def run_job(*, job_id, **kwargs):
            started.append(job_id)
            if job_id == "running":
                entered.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    # A dependency can consume cancellation when its response
                    # completes in the same event-loop turn (Python 3.11).
                    return

        monkeypatch.setattr(jobs_mod, "_run_job", run_job)
        tracker = _FakeTracker()
        dispatcher = jobs_mod.JobDispatcher(store=MemoryJobStore(), tracker=tracker, max_running=1)
        for job_id in ("running", "queued"):
            await dispatcher.submit(job_id, jobs_mod.JobPayload(descriptor={"upload_id": job_id}))
        await entered.wait()
        closing = asyncio.create_task(dispatcher.close())
        try:
            done, _pending = await asyncio.wait({closing}, timeout=1)
            assert closing in done, (
                "shutdown waited for another job after cancellation was consumed"
            )
            await closing
        finally:
            # Bound the pre-fix failure too: the worker has returned to queue.get.
            for worker in dispatcher._workers:
                worker.cancel()
            await closing

        assert started == ["running"]
        assert tracker.discarded == [{"upload_id": "queued"}]
        await dispatcher.join()

    async def test_queues_fifo_and_bounds_running(self, monkeypatch):
        dispatcher_cls = getattr(jobs_mod, "JobDispatcher", None)
        payload_cls = getattr(jobs_mod, "JobPayload", None)
        assert dispatcher_cls is not None, "JobDispatcher is missing"
        assert payload_cls is not None, "JobPayload is missing"

        running = 0
        peak = 0
        started = []
        release = asyncio.Event()

        async def fake_run_job(*, job_id, **kwargs):
            nonlocal running, peak
            started.append(job_id)
            running += 1
            peak = max(peak, running)
            await release.wait()
            running -= 1

        monkeypatch.setattr(jobs_mod, "_run_job", fake_run_job)
        tracker = _FakeTracker()
        dispatcher = dispatcher_cls(store=MemoryJobStore(), tracker=tracker, max_running=2)
        payloads = []
        for index in range(4):
            payload = payload_cls(descriptor={"upload_id": str(index)})
            payloads.append(payload)
            await dispatcher.submit(str(index), payload)

        for _ in range(100):
            if len(started) == 2:
                break
            await asyncio.sleep(0)
        assert started == ["0", "1"]
        assert peak == 2

        release.set()
        await dispatcher.join()
        await dispatcher.close()
        assert started == ["0", "1", "2", "3"]

    async def test_close_discards_queued_descriptors(self, monkeypatch):
        entered = asyncio.Event()

        async def blocked_run_job(**kwargs):
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(jobs_mod, "_run_job", blocked_run_job)
        tracker = _FakeTracker()
        dispatcher = jobs_mod.JobDispatcher(store=MemoryJobStore(), tracker=tracker, max_running=1)
        queued_descriptor = {"upload_id": "queued"}
        for index in range(2):
            descriptor = {"upload_id": "running"} if index == 0 else queued_descriptor
            payload = jobs_mod.JobPayload(descriptor=descriptor)
            await dispatcher.submit(str(index), payload)

        await entered.wait()
        await dispatcher.close()

        assert tracker.discarded == [queued_descriptor]

    async def test_close_fails_the_jobs_it_abandons(self, harness, monkeypatch):
        """A shut-down replica must not leave queued/running records (and cap slots) behind."""
        monkeypatch.setattr(Settings.jobs, "max_active", 2)
        store = harness.make()
        entered = asyncio.Event()

        class _BlockingTracker(_FakeTracker):
            async def submit(self, descriptor, request_state=None):
                self.descriptors.append(descriptor)
                entered.set()
                await asyncio.Event().wait()

        tracker = _BlockingTracker()
        dispatcher = jobs_mod.JobDispatcher(store=store, tracker=tracker, max_running=1)
        running = await store.create(filename="running.pdf")
        queued = await store.create(filename="queued.pdf")
        for job in (running, queued):
            await dispatcher.submit(
                job.job_id, jobs_mod.JobPayload(descriptor={"upload_id": job.filename})
            )
        await entered.wait()
        assert (await store.get(running.job_id)).status == "running"
        with pytest.raises(JobCapacityError):
            await store.create(filename="third.pdf")

        await dispatcher.close()

        for job in (running, queued):
            got = await store.get(job.job_id)
            assert got.status == "failed"
            assert got.http_status == 503
            assert got.error == {"detail": "replica shut down before the job finished"}
        assert tracker.discarded == [{"upload_id": "queued.pdf"}]
        # Both cap slots are free again.
        await store.create(filename="third.pdf")
        await store.create(filename="fourth.pdf")

    async def test_a_job_cancelled_in_the_queue_never_runs(self, harness):
        """Two jobs, one worker: the second is cancelled while the first runs."""
        store = harness.make()
        entered = asyncio.Event()
        release = asyncio.Event()

        class _BlockingTracker(_FakeTracker):
            async def submit(self, descriptor, request_state=None):
                self.descriptors.append(descriptor)
                entered.set()
                await release.wait()
                return {"paper_id": descriptor["upload_id"]}

        tracker = _BlockingTracker()
        dispatcher = jobs_mod.JobDispatcher(store=store, tracker=tracker, max_running=1)
        first = await store.create(filename="first.pdf")
        second = await store.create(filename="second.pdf")
        for job in (first, second):
            payload = jobs_mod.JobPayload(descriptor={"upload_id": job.filename})
            await dispatcher.submit(job.job_id, payload)
        await entered.wait()
        # Cancelled in the store only, as by another replica: the worker skips it.
        assert jobs_mod.is_cancelled(await store.cancel(second.job_id))
        release.set()
        await dispatcher.join()
        await dispatcher.close()

        assert tracker.descriptors == [{"upload_id": "first.pdf"}]
        assert tracker.discarded == [{"upload_id": "second.pdf"}]
        assert (await store.get(first.job_id)).status == "succeeded"
        assert jobs_mod.is_cancelled(await store.get(second.job_id))

    async def test_release_cancelled_deletes_the_upload_before_dequeue(self, monkeypatch):
        entered = asyncio.Event()

        async def blocked_run_job(*, store, job_id, descriptor, tracker):
            if await store.set_running(job_id) is False:
                await tracker.discard(descriptor)
                return
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(jobs_mod, "_run_job", blocked_run_job)
        store = MemoryJobStore()
        tracker = _FakeTracker()
        dispatcher = jobs_mod.JobDispatcher(store=store, tracker=tracker, max_running=1)
        running = await store.create(filename="running.pdf")
        queued = await store.create(filename="queued.pdf")
        for job in (running, queued):
            payload = jobs_mod.JobPayload(descriptor={"upload_id": job.filename})
            await dispatcher.submit(job.job_id, payload)
        await entered.wait()

        await store.cancel(queued.job_id)
        await dispatcher.release_cancelled(queued.job_id)
        assert tracker.discarded == [{"upload_id": "queued.pdf"}]  # now, not at dequeue
        await dispatcher.close()
        # Shutdown neither runs it nor rewrites its record as a shutdown loss.
        assert jobs_mod.is_cancelled(await store.get(queued.job_id))

    async def test_shutdown_keeps_a_cancel_made_through_another_replica(self, harness, monkeypatch):
        entered = asyncio.Event()

        async def blocked_run_job(*, store, job_id, descriptor, tracker):
            await store.set_running(job_id)
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(jobs_mod, "_run_job", blocked_run_job)
        store = harness.make()
        other_replica = harness.make(replica_id="replica-b")
        dispatcher = jobs_mod.JobDispatcher(store=store, tracker=_FakeTracker(), max_running=1)
        running = await store.create(filename="running.pdf")
        queued = await store.create(filename="queued.pdf")
        for job in (running, queued):
            payload = jobs_mod.JobPayload(descriptor={"upload_id": job.filename})
            await dispatcher.submit(job.job_id, payload)
        await entered.wait()

        # The memory store is per process; there the "other replica" is the same store.
        canceller = other_replica if harness.backend == "redis" else store
        assert jobs_mod.is_cancelled(await canceller.cancel(queued.job_id))
        await dispatcher.close()  # this replica still holds the job in its queue
        got = await store.get(queued.job_id)
        assert jobs_mod.is_cancelled(got)
        assert got.http_status == jobs_mod.CANCELLED_HTTP_STATUS

    async def test_a_queued_only_failure_leaves_other_states_alone(self, harness):
        store = harness.make()
        queued = await store.create(filename="queued.pdf")
        running = await store.create(filename="running.pdf")
        await store.set_running(running.job_id)
        error = {"detail": "replica shut down before the job finished"}
        for job in (queued, running):
            await store.set_failed(job.job_id, http_status=503, error=error, required="queued")
        assert (await store.get(queued.job_id)).http_status == 503
        assert (await store.get(running.job_id)).status == "running"

    async def test_fingerprints_are_kept_only_while_the_job_is_held(self, monkeypatch):
        release = asyncio.Event()

        async def run_job(**kwargs):
            await release.wait()

        monkeypatch.setattr(jobs_mod, "_run_job", run_job)
        dispatcher = jobs_mod.JobDispatcher(
            store=MemoryJobStore(), tracker=_FakeTracker(), max_running=1
        )
        for job_id in ("a", "b"):
            payload = jobs_mod.JobPayload(descriptor={"upload_id": job_id})
            await dispatcher.submit(job_id, payload, fingerprint=f"fp-{job_id}")
        assert dispatcher.job_for_fingerprint("fp-a") == "a"
        assert dispatcher.job_for_fingerprint("fp-b") == "b"
        await dispatcher.release_cancelled("b")
        assert dispatcher.job_for_fingerprint("fp-b") is None
        release.set()
        await dispatcher.join()
        assert dispatcher.job_for_fingerprint("fp-a") is None
        await dispatcher.close()

    async def test_stale_sweep_preserves_upload_while_job_is_queued(self):
        """Catches a later upload deleting an old descriptor before queue dispatch."""
        import io
        import os
        import time

        from starlette.datastructures import UploadFile

        from bibr.serve.ingress import InferenceDispatchTracker

        entered = asyncio.Event()
        release = asyncio.Event()

        async def dispatch(_descriptor):
            entered.set()
            await release.wait()
            return {"ok": True}

        upload_store = UploadStore.create(
            max_size=100,
            spool_memory_bytes=4,
            stale_after_seconds=10,
        )
        tracker = InferenceDispatchTracker(dispatch=dispatch, store=upload_store)
        job_store = MemoryJobStore()
        dispatcher = jobs_mod.JobDispatcher(store=job_store, tracker=tracker, max_running=1)
        try:
            first = await upload_store.persist(
                UploadFile(file=io.BytesIO(b"first"), filename="first.pdf")
            )
            second = await upload_store.persist(
                UploadFile(file=io.BytesIO(b"second"), filename="second.pdf")
            )
            first_job = await job_store.create(filename=first.filename)
            second_job = await job_store.create(filename=second.filename)
            await dispatcher.submit(
                first_job.job_id,
                jobs_mod.JobPayload(descriptor=first.to_descriptor({})),
            )
            await dispatcher.submit(
                second_job.job_id,
                jobs_mod.JobPayload(descriptor=second.to_descriptor({})),
            )
            await entered.wait()

            queued_path = upload_store.root / second.upload_id
            old = time.time() - 11
            os.utime(queued_path, (old, old))
            trigger = await upload_store.persist(
                UploadFile(file=io.BytesIO(b"trigger"), filename="trigger.pdf")
            )

            assert queued_path.read_bytes() == b"second"
            await upload_store.remove(trigger.upload_id)
        finally:
            release.set()
            await dispatcher.join()
            await dispatcher.close()
            await tracker.close()
            await upload_store.close()


# --------------------------------------------------------------------------- #
# Route tests (minimal app + monkeypatched _run_job)
# --------------------------------------------------------------------------- #


def _client(store: JobStore, *, tracker: _FakeTracker | None = None) -> TestClient:
    app = FastAPI()
    upload_store = UploadStore.create(
        max_size=Settings.pipeline.max_file_size,
        spool_memory_bytes=1,
        stale_after_seconds=120,
    )
    app.state.upload_store = upload_store
    app.state.inference_tracker = tracker or _FakeTracker(result={"paper_id": "default"})
    register_job_routes(
        app,
        store=store,
        upload_store=upload_store,
        tracker=app.state.inference_tracker,
    )
    return TestClient(app)


def _poll_until(client: TestClient, job_id: str, target: str, tries: int = 100) -> dict:
    for _ in range(tries):
        resp = client.get(f"/papers/jobs/{job_id}")
        body = resp.json()
        if body.get("status") == target:
            return body
    raise AssertionError(f"job never reached {target}: last={body}")


class TestJobRoutes:
    @pytest.mark.parametrize("disable_bulk", [False, True])
    def test_bulk_routes_resolve_optional_get_many_on_store_proxy(self, monkeypatch, disable_bulk):
        store = MemoryJobStore()
        job = asyncio.run(store.create(filename="a.pdf"))
        asyncio.run(store.set_succeeded(job.job_id, {"paper_id": "paper-a"}))
        read_many = AsyncMock(wraps=store.get_many)
        monkeypatch.setattr(store, "get_many", read_many)

        class StoreProxy:
            def __getattr__(self, name):
                return getattr(store, name)

        proxy = StoreProxy()
        if disable_bulk:
            proxy.get_many = False

        ids = [job.job_id, "missing"]
        client = _client(proxy)
        try:
            with client:
                status = client.post("/papers/jobs/status", json={"job_ids": ids})
                results = client.post(
                    "/papers/jobs/results", json={"job_ids": ids, "format": "jsonl"}
                )
        finally:
            asyncio.run(client.app.state.upload_store.close())

        assert status.json()["jobs"][job.job_id]["status"] == "succeeded"
        assert status.json()["missing"] == ["missing"]
        assert results.json() == {"paper_id": "paper-a"}
        if disable_bulk:
            read_many.assert_not_awaited()
        else:
            assert read_many.await_args_list == [
                call(ids, include_result=False),
                call(ids, include_result=True),
            ]

    def test_submission_openapi_documents_202_multipart_contract(self):
        """Catches explicit parsing losing the async route's documented status/body."""
        store = MemoryJobStore()
        client = _client(store)
        try:
            operation = client.app.openapi()["paths"]["/papers/jobs"]["post"]
            assert "202" in operation["responses"]
            assert "200" not in operation["responses"]
            schema = operation["requestBody"]["content"]["multipart/form-data"]["schema"]
            assert schema["additionalProperties"] is False
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_submission_persists_shared_upload_and_queues_descriptor(self):
        store = MemoryJobStore()
        tracker = _FakeTracker(result={"paper_id": "abc"})
        client = _client(store, tracker=tracker)
        try:
            with client:
                response = client.post(
                    "/papers/jobs",
                    files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")},
                    data={"refs": "off", "start_page": "2"},
                    headers={"Authorization": "Bearer sk_test"},
                )
                assert response.status_code == 202
                job_id = response.json()["job_id"]
                assert response.json()["status_url"] == f"/papers/jobs/{job_id}"
                status = _poll_until(client, job_id, "succeeded")
                assert status["result_url"] == f"/papers/jobs/{job_id}/result"
                result = client.get(f"/papers/jobs/{job_id}/result")
                assert result.headers["content-type"] == "application/json"
                assert result.json() == {"paper_id": "abc"}

            descriptor = tracker.descriptors[0]
            assert descriptor["filename"] == "a.pdf"
            assert descriptor["start_page"] == "2"
            assert descriptor["refs"] == "off"
            assert "upload_id" in descriptor
            assert not {"path", "content", "authorization", "base_url"} & descriptor.keys()
            persisted = client.app.state.upload_store.root / descriptor["upload_id"]
            assert persisted.read_bytes() == b"%PDF-1.4"
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_submission_links_request_and_job_ids_into_descriptor(self):
        """The worker-side extract record must join back to the request and job."""
        store = MemoryJobStore()
        tracker = _FakeTracker(result={"paper_id": "abc"})
        client = _client(store, tracker=tracker)

        @client.app.middleware("http")
        async def _fake_metering(request, call_next):
            # Stand-in for serve.app's metering middleware, which owns
            # request.state.request_id in production.
            request.state.request_id = request.headers.get("x-request-id", "generated")
            return await call_next(request)

        try:
            with client:
                response = client.post(
                    "/papers/jobs",
                    files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")},
                    headers={"x-request-id": "jreq-1"},
                )
                assert response.status_code == 202
                job_id = response.json()["job_id"]
                _poll_until(client, job_id, "succeeded")

            descriptor = tracker.descriptors[0]
            assert descriptor["request_id"] == "jreq-1"
            assert descriptor["job_id"] == job_id
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_submission_caps_filename_in_descriptor_and_job_status(self):
        """Catches the job store retaining attacker-sized raw filename metadata."""
        store = MemoryJobStore()
        tracker = _FakeTracker(result={"paper_id": "abc"})
        client = _client(store, tracker=tracker)
        try:
            # The worker must outlive the POST: the result is rendered in a thread.
            with client:
                response = client.post(
                    "/papers/jobs",
                    files={"file": ("a" * 3_000, b"%PDF-1.4", "application/pdf")},
                )

                assert response.status_code == 202
                job_id = response.json()["job_id"]
                status = _poll_until(client, job_id, "succeeded")
            assert status["filename"] == "a" * 255
            assert tracker.descriptors[0]["filename"] == "a" * 255
        finally:
            asyncio.run(client.app.state.upload_store.close())

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            pytest.param("start_page", "9" * 100_000, id="oversized-start-page"),
            ("refs", "bogus"),
        ],
    )
    def test_submission_rejects_invalid_options_before_job_or_descriptor(self, field, value):
        """Catches raw form metadata amplifying the queue or bypassing validation."""
        store = MemoryJobStore()
        tracker = _FakeTracker(result={"paper_id": "abc"})
        client = _client(store, tracker=tracker)
        try:
            response = client.post(
                "/papers/jobs",
                files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")},
                data={field: value},
            )

            assert response.status_code == 400
            assert store._jobs == {}
            assert tracker.descriptors == []
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_empty_file_rejected(self):
        store = MemoryJobStore()
        client = _client(store)
        resp = client.post("/papers/jobs", files={"file": ("a.pdf", b"", "application/pdf")})
        assert resp.status_code == 400

    def test_oversized_file_rejected_413(self, monkeypatch):
        store = MemoryJobStore()
        monkeypatch.setattr(Settings.pipeline, "max_file_size", 10)
        client = _client(store)
        resp = client.post("/papers/jobs", files={"file": ("a.pdf", b"x" * 11, "application/pdf")})
        assert resp.status_code == 413
        assert "too large" in resp.json()["detail"].lower()
        # No job was created for the rejected upload.
        assert not store._jobs

    def test_file_at_exact_limit_is_accepted(self, monkeypatch):
        store = MemoryJobStore()
        monkeypatch.setattr(Settings.pipeline, "max_file_size", 10)
        client = _client(store)

        response = client.post(
            "/papers/jobs",
            files={"file": ("at-limit.pdf", b"x" * 10, "application/pdf")},
        )

        assert response.status_code == 202

    def test_failed_job_result_uses_recorded_status(self):
        store = MemoryJobStore()
        client = _client(store, tracker=_FakeTracker(error=HTTPException(422, "bad parse")))

        job_id = client.post(
            "/papers/jobs", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
        ).json()["job_id"]
        status = _poll_until(client, job_id, "failed")
        assert status["error"] == {"detail": "bad parse"}

        result = client.get(f"/papers/jobs/{job_id}/result")
        assert result.status_code == 422
        assert result.json()["detail"] == "bad parse"

    def test_result_409_while_running(self, monkeypatch):
        store = MemoryJobStore()

        # Never advances past running.
        async def fake_run_job(*, store, job_id, **kw):
            await store.set_running(job_id)

        monkeypatch.setattr(jobs_mod, "_run_job", fake_run_job)
        client = _client(store)

        job_id = client.post(
            "/papers/jobs", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
        ).json()["job_id"]
        _poll_until(client, job_id, "running")
        resp = client.get(f"/papers/jobs/{job_id}/result")
        assert resp.status_code == 409
        assert resp.json()["status"] == "running"

    def test_unknown_job_404(self):
        store = MemoryJobStore()
        client = _client(store)
        assert client.get("/papers/jobs/nope").status_code == 404
        assert client.get("/papers/jobs/nope/result").status_code == 404

    def test_max_active_returns_429(self, monkeypatch):
        from bibr.config import Settings

        monkeypatch.setattr(Settings.jobs, "max_active", 1)
        store = MemoryJobStore()

        # Keep jobs in "running" so they stay active and consume capacity.
        async def fake_run_job(*, store, job_id, **kw):
            await store.set_running(job_id)

        monkeypatch.setattr(jobs_mod, "_run_job", fake_run_job)
        client = _client(store)

        first = client.post(
            "/papers/jobs", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
        )
        assert first.status_code == 202
        second = client.post(
            "/papers/jobs", files={"file": ("b.pdf", b"%PDF-1.4", "application/pdf")}
        )
        assert second.status_code == 429

    def test_max_active_rejects_before_private_upload_persistence(self, monkeypatch):
        """Catches copying a full admitted body after the process-local queue is full."""
        monkeypatch.setattr(Settings.jobs, "max_active", 1)
        store = MemoryJobStore()
        asyncio.run(store.create(filename="active.pdf"))
        client = _client(store)
        upload_store = client.app.state.upload_store
        real_persist = upload_store.persist
        persist_calls = 0

        async def spy_persist(upload):
            nonlocal persist_calls
            persist_calls += 1
            return await real_persist(upload)

        monkeypatch.setattr(upload_store, "persist", spy_persist)
        try:
            response = client.post(
                "/papers/jobs",
                files={"file": ("rejected.pdf", b"%PDF-1.4", "application/pdf")},
            )

            assert response.status_code == 429
            assert persist_calls == 0
        finally:
            asyncio.run(upload_store.close())

    def test_parser_disk_exhaustion_returns_sanitized_507(self, monkeypatch):
        """Catches job multipart spool ENOSPC escaping as an internal error."""
        import errno

        from starlette.datastructures import UploadFile

        async def fail_write(_self, _data):
            raise OSError(errno.ENOSPC, "private job spool path")

        monkeypatch.setattr(UploadFile, "write", fail_write)
        store = MemoryJobStore()
        base_client = _client(store)
        client = TestClient(base_client.app, raise_server_exceptions=False)
        try:
            response = client.post(
                "/papers/jobs",
                files={"file": ("paper.pdf", b"%PDF-1.4", "application/pdf")},
            )

            assert response.status_code == 507
            assert response.json() == {"detail": "Insufficient temporary storage"}
            assert "private job spool path" not in response.text
            assert store._jobs == {}
        finally:
            asyncio.run(base_client.app.state.upload_store.close())

    def test_repeated_file_part_is_rejected_before_job_creation(self):
        """Catches job ingress admitting multiple independent file spools."""
        store = MemoryJobStore()
        client = _client(store)
        try:
            response = client.post(
                "/papers/jobs",
                files=[
                    ("file", ("first.pdf", b"first", "application/pdf")),
                    ("file", ("second.pdf", b"second", "application/pdf")),
                ],
            )

            assert response.status_code == 400
            assert store._jobs == {}
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_enqueue_failure_discards_descriptor_and_reservation(self, monkeypatch):
        store = MemoryJobStore()
        tracker = _FakeTracker()

        async def fail_submit(*args, **kwargs):
            raise RuntimeError("dispatcher stopped")

        monkeypatch.setattr(jobs_mod.JobDispatcher, "submit", fail_submit)
        client = _client(store, tracker=tracker)
        try:
            with client:
                with pytest.raises(RuntimeError, match="dispatcher stopped"):
                    client.post("/papers/jobs", files={"file": ("a.pdf", b"%PDF")})

            assert len(tracker.discarded) == 1
            assert store._jobs == {}
        finally:
            asyncio.run(client.app.state.upload_store.close())


class TestJobReferences:
    """GET /papers/jobs/{id}/references: the result's reference list as a file."""

    ENRICHED = (
        Path(__file__).resolve().parent.parent
        / "fixtures"
        / "references"
        / "enriched_check_12_3.json"
    )

    @pytest.fixture
    def finished(self):
        """A client (kept open, so the worker outlives the POST) and its succeeded job."""
        result = json.loads(self.ENRICHED.read_text())
        client = _client(MemoryJobStore(), tracker=_FakeTracker(result=result))
        try:
            with client:
                job_id = client.post(
                    "/papers/jobs", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
                ).json()["job_id"]
                # The result is encoded in a worker thread: wait for it, not a poll count.
                deadline = time.monotonic() + 30
                while (status := client.get(f"/papers/jobs/{job_id}").json())[
                    "status"
                ] != "succeeded":
                    assert time.monotonic() < deadline, f"job never succeeded: {status}"
                    time.sleep(0.01)
                yield client, job_id
        finally:
            asyncio.run(client.app.state.upload_store.close())

    @pytest.mark.parametrize(
        ("fmt", "content_type", "extension", "start"),
        [
            ("csl-json", "application/vnd.citationstyles.csl+json", ".json", b"["),
            ("bibtex", "application/x-bibtex", ".bib", b"@article{Smith2020,"),
            ("ris", "application/x-research-info-systems", ".ris", b"TY  - JOUR\r\n"),
        ],
    )
    def test_each_format(self, finished, fmt, content_type, extension, start):
        client, job_id = finished
        resp = client.get(f"/papers/jobs/{job_id}/references", params={"format": fmt})
        assert resp.status_code == 200
        assert resp.headers["content-type"].split(";")[0] == content_type
        disposition = resp.headers["content-disposition"]
        assert disposition == f'attachment; filename="{job_id}{extension}"'
        assert resp.content.startswith(start)

    def test_defaults_to_csl_json_and_takes_options(self, finished):
        client, job_id = finished
        items = client.get(f"/papers/jobs/{job_id}/references").json()
        assert [item["id"] for item in items] == ["Smith2020", "Roe2019", "Cohen1988", "Poe2001"]
        assert items[0]["volume"] == "7"
        assert "note" in items[0]
        record = client.get(
            f"/papers/jobs/{job_id}/references",
            params={"prefer": "record", "check_note": "false"},
        ).json()
        assert record[0]["volume"] == "8"
        assert all("note" not in item for item in record)

    def test_bad_format_is_422(self, finished):
        client, job_id = finished
        resp = client.get(f"/papers/jobs/{job_id}/references", params={"format": "endnote"})
        assert resp.status_code == 422

    def test_answers_like_result_while_there_is_none(self, monkeypatch):
        client = _client(MemoryJobStore())

        async def fake_run_job(*, store, job_id, **kw):
            await store.set_running(job_id)

        monkeypatch.setattr(jobs_mod, "_run_job", fake_run_job)
        try:
            with client:
                assert client.get("/papers/jobs/nope/references").status_code == 404
                job_id = client.post(
                    "/papers/jobs", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
                ).json()["job_id"]
                _poll_until(client, job_id, "running")
                resp = client.get(f"/papers/jobs/{job_id}/references")
                assert resp.status_code == 409
                assert resp.json()["status"] == "running"
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_failed_job_answers_its_error(self):
        client = _client(
            MemoryJobStore(), tracker=_FakeTracker(error=HTTPException(422, "bad parse"))
        )
        try:
            with client:
                job_id = client.post(
                    "/papers/jobs", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
                ).json()["job_id"]
                _poll_until(client, job_id, "failed")
                resp = client.get(f"/papers/jobs/{job_id}/references")
                assert resp.status_code == 422
                assert resp.json()["detail"] == "bad parse"
        finally:
            asyncio.run(client.app.state.upload_store.close())


# --------------------------------------------------------------------------- #
# _run_job descriptor dispatch mapping
# --------------------------------------------------------------------------- #


def _hold_first_job(monkeypatch) -> list[str]:
    """One worker; the first job claimed stays running, so later jobs wait in the queue.

    Returns the ids of the jobs that started. Use the client as a context manager so
    the worker survives between requests.
    """
    monkeypatch.setattr(Settings.jobs, "max_running", 1)
    started: list[str] = []

    async def run_job(*, store, job_id, descriptor, tracker):
        if await store.set_running(job_id) is False:
            await tracker.discard(descriptor)
            return
        started.append(job_id)
        await asyncio.sleep(3600)

    monkeypatch.setattr(jobs_mod, "_run_job", run_job)
    return started


def _post(client: TestClient, content: bytes = b"%PDF-1.4", *, filename="a.pdf", **data):
    return client.post(
        "/papers/jobs",
        files={"file": (filename, content, "application/pdf")},
        data=data or None,
    )


class TestCancelRoute:
    def test_delete_cancels_a_queued_job(self, monkeypatch):
        started = _hold_first_job(monkeypatch)
        tracker = _FakeTracker()
        client = _client(MemoryJobStore(), tracker=tracker)
        try:
            with client:
                first = _post(client, b"%PDF-1 first").json()["job_id"]
                second = _post(client, b"%PDF-1 second").json()["job_id"]
                _poll_until(client, first, "running")

                resp = client.delete(f"/papers/jobs/{second}")
                assert resp.status_code == 200
                body = resp.json()
                assert body["job_id"] == second
                assert body["status"] == "failed"
                assert body["error"] == jobs_mod.CANCELLED_ERROR
                # Its upload is let go at once, not when a worker reaches it.
                assert [d["job_id"] for d in tracker.discarded] == [second]

                assert client.get(f"/papers/jobs/{second}").json()["status"] == "failed"
                result = client.get(f"/papers/jobs/{second}/result")
                assert result.status_code == 410
                assert result.json()["error_code"] == "job_cancelled"
                # Cancelling again answers the same.
                again = client.delete(f"/papers/jobs/{second}")
                assert again.status_code == 200
                assert again.json()["error"] == jobs_mod.CANCELLED_ERROR
            assert started == [first]
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_delete_of_a_running_job_is_409(self, monkeypatch):
        _hold_first_job(monkeypatch)
        client = _client(MemoryJobStore())
        try:
            with client:
                job_id = _post(client).json()["job_id"]
                _poll_until(client, job_id, "running")
                resp = client.delete(f"/papers/jobs/{job_id}")
                assert resp.status_code == 409
                assert resp.json() == {
                    "detail": "job is already running; only a queued job can be cancelled",
                    "status": "running",
                }
                assert client.get(f"/papers/jobs/{job_id}").json()["status"] == "running"
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_delete_of_a_finished_job_is_409_and_keeps_its_result(self):
        client = _client(MemoryJobStore(), tracker=_FakeTracker(result={"paper_id": "done"}))
        try:
            with client:
                job_id = _post(client).json()["job_id"]
                _poll_until(client, job_id, "succeeded")
                resp = client.delete(f"/papers/jobs/{job_id}")
                assert resp.status_code == 409
                assert resp.json() == {"detail": "job already finished", "status": "succeeded"}
                assert client.get(f"/papers/jobs/{job_id}/result").json() == {"paper_id": "done"}
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_delete_of_an_unknown_job_is_404(self):
        client = _client(MemoryJobStore())
        resp = client.delete("/papers/jobs/" + "0" * 32)
        assert resp.status_code == 404
        assert resp.json() == {"detail": "job not found"}


class TestInflightDedupe:
    def test_companion_pdf_distinguishes_xml_jobs(self, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "dedupe_inflight", True)
        _hold_first_job(monkeypatch)
        tracker = _FakeTracker()
        client = _client(MemoryJobStore(), tracker=tracker)

        def submit(pdf):
            files = {"file": ("paper.nxml", b"<article><body/></article>")}
            if pdf is not None:
                files["companion_pdf"] = ("paper.pdf", pdf)
            response = client.post("/papers/jobs", files=files)
            assert response.status_code == 202
            return response.json()["job_id"]

        try:
            with client:
                first = submit(b"%PDF-1.6 original")
                _poll_until(client, first, "running")
                assert submit(b"%PDF-1.6 original") == first
                assert len(tracker.discarded) == 1
                discarded = tracker.discarded[0]
                assert discarded["companion_upload_id"] != discarded["upload_id"]
                revised = submit(b"%PDF-1.6 revision")
                assert len({first, revised, submit(None)}) == 3
                assert client.delete(f"/papers/jobs/{revised}").status_code == 200
                assert tracker.discarded[-1]["job_id"] == revised
                assert "companion_upload_id" in tracker.discarded[-1]
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_identical_uploads_run_twice_by_default(self, monkeypatch):
        _hold_first_job(monkeypatch)
        store = MemoryJobStore()
        client = _client(store)
        try:
            with client:
                first = _post(client, start_page="2").json()
                second = _post(client, start_page="2").json()
                assert first["job_id"] != second["job_id"]
                assert "duplicate" not in second
                assert len(store._jobs) == 2
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_a_duplicate_of_an_active_job_returns_that_job(self, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "dedupe_inflight", True)
        _hold_first_job(monkeypatch)
        store = MemoryJobStore()
        tracker = _FakeTracker()
        client = _client(store, tracker=tracker)
        try:
            with client:
                first = _post(client, start_page="2", include_figures="true").json()["job_id"]
                _poll_until(client, first, "running")
                # Same bytes, the same options spelled differently.
                resp = _post(client, start_page="02", include_figures="1")
                assert resp.status_code == 202
                assert resp.json() == {
                    "job_id": first,
                    "status": "running",
                    "status_url": f"/papers/jobs/{first}",
                    "duplicate": True,
                }
                assert len(store._jobs) == 1  # the copy left no record
                assert len(tracker.discarded) == 1  # and its upload was dropped
                # Other options or another file are another job.
                assert _post(client, start_page="3").json()["job_id"] != first
                assert _post(client, b"%PDF-1 other", start_page="2").json()["job_id"] != first
                # So is a renamed copy: its export names the file it was sent as.
                renamed = _post(client, start_page="2", include_figures="true", filename="b.pdf")
                assert renamed.json()["job_id"] != first
                assert "duplicate" not in renamed.json()
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_at_the_active_cap_a_duplicate_is_refused_like_any_upload(self, monkeypatch):
        # The documented order: the cap is checked before the duplicate lookup.
        monkeypatch.setattr(Settings.jobs, "dedupe_inflight", True)
        monkeypatch.setattr(Settings.jobs, "max_active", 1)
        _hold_first_job(monkeypatch)
        client = _client(MemoryJobStore())
        try:
            with client:
                first = _post(client).json()["job_id"]
                _poll_until(client, first, "running")
                resp = _post(client)
                assert resp.status_code == 429
                assert "duplicate" not in resp.json()
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_a_duplicate_of_a_queued_job_returns_it_until_it_is_cancelled(self, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "dedupe_inflight", True)
        _hold_first_job(monkeypatch)
        client = _client(MemoryJobStore())
        try:
            with client:
                running = _post(client, b"%PDF-1 a").json()["job_id"]
                _poll_until(client, running, "running")
                queued = _post(client, b"%PDF-1 b").json()["job_id"]
                again = _post(client, b"%PDF-1 b").json()
                assert again["job_id"] == queued and again["status"] == "queued"
                assert client.delete(f"/papers/jobs/{queued}").status_code == 200
                assert _post(client, b"%PDF-1 b").json()["job_id"] != queued
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_a_duplicate_of_a_finished_job_runs_again(self, monkeypatch):
        monkeypatch.setattr(Settings.jobs, "dedupe_inflight", True)
        client = _client(MemoryJobStore(), tracker=_FakeTracker(result={"paper_id": "x"}))
        try:
            with client:
                first = _post(client).json()["job_id"]
                _poll_until(client, first, "succeeded")
                second = _post(client).json()
                assert second["job_id"] != first
                assert "duplicate" not in second
        finally:
            asyncio.run(client.app.state.upload_store.close())

    def test_the_fingerprint_compares_options_by_meaning(self):
        def fp(sha, options, filename="a.pdf"):
            return jobs_mod.upload_fingerprint(sha, filename, options)

        assert fp("ab", {"start_page": "02", "crossref": "yes"}) == fp(
            "ab", {"crossref": "true", "start_page": "2"}
        )
        assert fp("ab", {"refs": "LLM"}) == fp("ab", {"refs": "llm"})
        assert fp("ab", {"include_region_meta": "1"}) == fp("ab", {"include_region_meta": "true"})
        assert fp("ab", {"include_region_meta": "yes"}) != fp("ab", {"include_region_meta": "no"})
        assert fp("ab", {"start_page": "2"}) != fp("ab", {"start_page": "3"})
        assert fp("ab", {}) != fp("ab", {"include_figures": "false"})
        assert fp("ab", {}) != fp("cd", {})
        assert fp("ab", {}) != fp("ab", {}, filename="b.pdf")


class TestRunJobDispatch:
    async def test_success_records_result(self):
        store = MemoryJobStore()
        job = await store.create(filename="a.pdf")
        tracker = _FakeTracker(result={"paper_id": "xyz"})
        descriptor = {"upload_id": "opaque"}
        await jobs_mod._run_job(
            store=store,
            job_id=job.job_id,
            descriptor=descriptor,
            tracker=tracker,
        )
        got = await store.get(job.job_id)
        assert got.status == "succeeded"
        assert got.result == {"paper_id": "xyz"}
        assert tracker.descriptors == [descriptor]

    async def test_unrenderable_result_fails_the_job(self):
        store = MemoryJobStore()
        job = await store.create(filename="a.pdf")
        tracker = _FakeTracker(result={"when": object()})
        await jobs_mod._run_job(
            store=store,
            job_id=job.job_id,
            descriptor={"upload_id": "opaque"},
            tracker=tracker,
        )
        got = await store.get(job.job_id)
        assert got.status == "failed"
        assert got.http_status == 500
        assert got.error == {"detail": "internal job error"}

    async def test_http_exception_records_compatible_failure(self):
        store = MemoryJobStore()
        job = await store.create(filename="a.pdf")
        tracker = _FakeTracker(error=HTTPException(status_code=422, detail="bad parse"))
        await jobs_mod._run_job(
            store=store,
            job_id=job.job_id,
            descriptor={"upload_id": "opaque"},
            tracker=tracker,
        )
        got = await store.get(job.job_id)
        assert got.status == "failed"
        assert got.http_status == 422
        assert got.error == {"detail": "bad parse"}

    async def test_structured_http_detail_is_preserved(self):
        store = MemoryJobStore()
        job = await store.create(filename="a.pdf")
        detail = {
            "message": "LLM returned invalid structured output",
            "error_code": "llm_invalid_output",
        }
        await jobs_mod._run_job(
            store=store,
            job_id=job.job_id,
            descriptor={"upload_id": "opaque"},
            tracker=_FakeTracker(error=HTTPException(status_code=422, detail=detail)),
        )

        got = await store.get(job.job_id)
        assert got.http_status == 422
        assert got.error == detail

    async def test_unexpected_exception_is_sanitized(self):
        store = MemoryJobStore()
        job = await store.create(filename="a.pdf")
        await jobs_mod._run_job(
            store=store,
            job_id=job.job_id,
            descriptor={"upload_id": "opaque"},
            tracker=_FakeTracker(error=RuntimeError("secret upstream failure")),
        )
        got = await store.get(job.job_id)
        assert got.status == "failed"
        assert got.http_status == 500
        assert got.error == {"detail": "internal job error"}


# --------------------------------------------------------------------------- #
# Auth gate applies to job routes (full server)
# --------------------------------------------------------------------------- #


class TestJobRoutesAuth:
    @pytest.fixture(autouse=True)
    def _restore_api_key(self):
        from bibr.config import Settings

        original = Settings.auth.api_key
        yield
        Settings.auth.api_key = original

    def test_jobs_route_requires_auth_when_configured(self, monkeypatch):
        pytest.importorskip("fastapi")
        from bibr.config import Settings

        monkeypatch.setattr(Settings.auth, "api_key", "sk_int")
        from bibr.serve.app import build_server

        client = TestClient(build_server().app, raise_server_exceptions=False)
        resp = client.post(
            "/papers/jobs", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
        )
        assert resp.status_code == 401


async def test_memory_store_poll_sweeps_every_job_past_the_ttl(monkeypatch):
    """A replica that only gets polls drops every expired job, not just the one polled."""
    monkeypatch.setattr(Settings.jobs, "ttl_seconds", 100)
    clock = _Clock()
    store = MemoryJobStore(clock=clock, replica_id="replica-a")
    old = await store.create(filename="old.pdf")
    await store.set_succeeded(old.job_id, {"ok": True})
    clock.advance(60)
    new = await store.create(filename="new.pdf")
    await store.set_succeeded(new.job_id, {"ok": True})

    clock.advance(60)  # old finished 120s ago, new 60s ago
    assert await store.get(new.job_id) is not None
    assert set(store._jobs) == {new.job_id}

    clock.advance(60)  # a poll for a job the store never had still sweeps
    assert await store.get("no-such-job") is None
    assert store._jobs == {}


class TestWaitingForAWorker:
    """While a dead inference worker is being replaced, the queue waits for the new one."""

    @staticmethod
    def _dispatcher(monkeypatch, *, max_running=1):
        started = []

        async def run_job(*, job_id, **_kwargs):
            started.append(job_id)

        monkeypatch.setattr(jobs_mod, "_run_job", run_job)
        monkeypatch.setattr(jobs_mod, "_RESTART_POLL_SECONDS", 0.01, raising=False)
        tracker = _FakeTracker()
        tracker.restarting = True
        dispatcher = jobs_mod.JobDispatcher(
            store=MemoryJobStore(), tracker=tracker, max_running=max_running
        )
        return dispatcher, tracker, started

    async def test_jobs_stay_in_the_queue_until_the_worker_is_back(self, monkeypatch):
        dispatcher, tracker, started = self._dispatcher(monkeypatch, max_running=2)
        for job_id in ("a", "b", "c", "d"):
            await dispatcher.submit(job_id, jobs_mod.JobPayload(descriptor={"upload_id": job_id}))
        await asyncio.sleep(0.1)
        assert started == []

        # A job that waits can still be cancelled, also the one that is next.
        await dispatcher.release_cancelled("a")
        assert tracker.discarded == [{"upload_id": "a"}]

        tracker.restarting = False
        await asyncio.wait_for(dispatcher.join(), timeout=5)
        await dispatcher.close()
        assert started == ["b", "c", "d"]

    async def test_a_queue_emptied_during_the_wait_takes_the_next_job(self, monkeypatch):
        dispatcher, tracker, started = self._dispatcher(monkeypatch)
        await dispatcher.submit("a", jobs_mod.JobPayload(descriptor={"upload_id": "a"}))
        await asyncio.sleep(0.05)
        await dispatcher.release_cancelled("a")
        tracker.restarting = False
        await asyncio.sleep(0.05)
        await dispatcher.submit("b", jobs_mod.JobPayload(descriptor={"upload_id": "b"}))
        await asyncio.wait_for(dispatcher.join(), timeout=5)
        await dispatcher.close()
        assert started == ["b"]

    async def test_close_does_not_wait_for_the_worker(self, monkeypatch):
        dispatcher, tracker, started = self._dispatcher(monkeypatch)
        await dispatcher.submit("a", jobs_mod.JobPayload(descriptor={"upload_id": "a"}))
        await asyncio.sleep(0.05)
        await asyncio.wait_for(dispatcher.close(), timeout=5)
        assert started == []
        assert tracker.discarded == [{"upload_id": "a"}]


class TestMalformedBulkRequests:
    """A request nobody can answer is the client's mistake: 400, never 500 or 503."""

    @pytest.fixture
    async def client(self, harness):
        client = _client(harness.make())
        # An unhandled error is a 500 for a real client, not an exception.
        client = TestClient(client.app, raise_server_exceptions=False)
        with client:
            yield client
        await client.app.state.upload_store.close()

    @pytest.mark.parametrize("route", ["status", "results"])
    @pytest.mark.parametrize(
        "body",
        [
            pytest.param(b"[" * 200_000, id="nested-too-deep"),
            pytest.param(b'{"job_ids": ["\\ud800"]}', id="half-an-emoji-as-an-id"),
            pytest.param(b'{"job_ids": ["a", "\\udc00b"]}', id="half-an-emoji-in-an-id"),
        ],
    )
    def test_bulk_routes_answer_400(self, client, route, body):
        response = client.post(
            f"/papers/jobs/{route}", content=body, headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 400
        assert response.json()["detail"]

    @pytest.mark.parametrize("tables", ['"\\ud800"', '["bib", "\\ud800"]'])
    def test_an_unknown_table_name_with_half_an_emoji_is_a_400(self, client, tables):
        response = client.post(
            "/papers/jobs/results",
            content=f'{{"job_ids": ["a"], "tables": {tables}}}'.encode(),
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 400
        assert "unknown table(s)" in response.json()["detail"]


def test_a_job_whose_file_name_holds_half_an_emoji_can_be_read_back():
    """Its status answered 500, and so did every bulk status request that named it."""
    store = MemoryJobStore()
    client = _client(store, tracker=_FakeTracker(result={"paper_id": "abc"}))
    body = (
        b'--B\r\nContent-Disposition: form-data; name="file"; filename="+2D0-.pdf"\r\n\r\n'
        b"%PDF-1.4\r\n--B--\r\n"
    )
    try:
        with client:
            response = client.post(
                "/papers/jobs",
                content=body,
                headers={"Content-Type": "multipart/form-data; boundary=B; charset=utf-7"},
            )
            assert response.status_code == 202
            job_id = response.json()["job_id"]
            assert _poll_until(client, job_id, "succeeded")["filename"] == "\ufffd.pdf"
            bulk = client.post("/papers/jobs/status", json={"job_ids": [job_id]})
            assert bulk.json()["jobs"][job_id]["filename"] == "\ufffd.pdf"
    finally:
        asyncio.run(client.app.state.upload_store.close())
