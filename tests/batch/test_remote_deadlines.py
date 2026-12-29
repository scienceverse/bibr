"""Remote readiness and submission deadlines on a virtual clock."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from bibr.batch.remote import RemoteExecutor, RemoteOptions
from tests.batch.test_remote import FakeServe, _executor, _items, _run


@pytest.mark.parametrize(("timeout", "sleeps"), [(1.0, [1.0]), (16.0, [15.0, 1.0])])
async def test_ready_wait_stops_before_another_probe(timeout, sleeps):
    serve = FakeServe(ready_script=[(503, {"status": "starting"})] * len(sleeps))
    executor, sleeper = _executor(serve, ready_timeout=timeout)
    async with executor.client() as client:
        with pytest.raises(TimeoutError, match="starting"):
            await executor.wait_ready(client)

    assert serve.ready_calls == len(sleeps)
    assert sleeper.calls == sleeps
    assert executor.ready is None


async def test_ready_timeout_includes_probe_time_and_rejects_late_success():
    timeouts = []

    class SlowReady(FakeServe):
        def handler(self, request: httpx.Request) -> httpx.Response:
            timeouts.append(request.extensions["timeout"]["read"])
            sleeper.clock.now += 3.0
            return super().handler(request)

    serve = SlowReady(ready_script=[(503, {"status": "starting"})])
    executor, sleeper = _executor(serve, ready_timeout=8.0, ready_interval=2.0)
    async with executor.client() as client:
        with pytest.raises(TimeoutError, match="never became ready"):
            await executor.wait_ready(client)

    assert timeouts == [8.0, 3.0]
    assert sleeper.calls == [2.0]
    assert executor.ready is None


async def test_ready_before_cutoff_shortens_breaker_cooldown():
    serve = FakeServe(ready_script=[(503, {"status": "starting"})])
    executor, sleeper = _executor(serve, ready_timeout=16.0)
    async with executor.client() as client:
        assert (await executor.wait_ready(client))["status"] == "ready"
    assert sleeper.calls == [15.0, 1.0]


async def test_ready_timeout_interrupts_a_stalled_transport():
    async def stalled(_request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    executor = RemoteExecutor(
        RemoteOptions(serve_url="http://serve", ready_timeout=0.01),
        transport=httpx.MockTransport(stalled),
    )
    async with executor.client() as client:
        with pytest.raises(TimeoutError, match="never became ready"):
            await asyncio.wait_for(executor.wait_ready(client), timeout=2.0)


async def test_submission_deadline_can_end_the_readiness_wait(tmp_path):
    serve = FakeServe(ready_script=[(503, {"status": "starting"})])
    executor, sleeper = _executor(serve, ready_timeout=30.0)
    executor._wall = sleeper.clock
    ready = []

    reason, seen = await _run(
        executor, _items(tmp_path, "one"), deadline=1.0, on_ready=ready.append
    )

    assert (reason, seen) == ("deadline", [])
    assert serve.ready_calls == 1
    assert sleeper.calls == [1.0]
    assert not ready and not serve.submits


@pytest.mark.parametrize(
    ("script", "deadline", "sleeps"),
    [([429], 1.0, [1.0]), ([429, 429], 8.0, [7.0, 1.0]), ([503], 1.0, [1.0])],
)
async def test_submit_retry_cut_off_leaves_no_verdict_and_resumes(
    tmp_path, script, deadline, sleeps
):
    serve = FakeServe(submit_script=script)
    executor, sleeper = _executor(serve)
    executor._wall = sleeper.clock
    items = _items(tmp_path, "one")

    reason, seen = await _run(executor, items, deadline=deadline)

    assert (reason, seen) == ("deadline", [])
    assert sleeper.calls == sleeps
    assert len(serve.submits) == len(script)
    assert not serve.jobs

    reason, [(_, outcome)] = await _run(executor, items)
    assert reason == "completed" and outcome.ok


async def test_queue_budget_bounds_retry_after_without_batch_deadline(tmp_path):
    serve = FakeServe(submit_script=[429])
    executor, sleeper = _executor(serve, submit_wait_budget=3.0, retries=0)
    reason, [(_, outcome)] = await _run(executor, _items(tmp_path, "one"))

    assert reason == "completed"
    assert outcome.error_code == "submit_wait_exhausted"
    assert sleeper.calls == [3.0]
    assert len(serve.submits) == 1


@pytest.mark.parametrize("status", [202, 429, 503])
async def test_deadline_passes_during_submit(tmp_path, status):
    class SlowSubmit(FakeServe):
        def handler(self, request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                sleeper.clock.now += 2.0
            return super().handler(request)

    serve = SlowSubmit(submit_script=[] if status == 202 else [status])
    executor, sleeper = _executor(serve)
    executor._wall = sleeper.clock

    reason, seen = await _run(executor, _items(tmp_path, "one"), deadline=1.0)

    assert len(serve.submits) == 1
    if status == 202:
        assert reason == "completed"
        [(_, outcome)] = seen
        assert outcome.ok and outcome.extra["job_id"] == "job1"
        assert serve.requests[-1] == ("GET", "/papers/jobs/job1/result")
    else:
        assert (reason, seen) == ("deadline", [])
        assert sleeper.calls == []


@pytest.mark.parametrize("status", [503, 504])
async def test_deadline_blocks_new_job_after_retryable_failure(tmp_path, status):
    serve = FakeServe(fail_once={"one": ({"detail": "please retry"}, status)})
    executor, sleeper = _executor(serve)
    executor._wall = sleeper.clock
    reason, seen = await _run(executor, _items(tmp_path, "one"), deadline=1.0)

    assert (reason, seen) == ("deadline", [])
    assert sleeper.clock() == 1.0
    assert len(serve.submits) == 1
    assert serve.requests[-1] == ("GET", "/papers/jobs/job1/result")


async def test_accepted_job_can_finish_while_another_hits_the_cutoff(tmp_path):
    serve = FakeServe()
    executor, sleeper = _executor(serve, concurrency=2)
    executor._wall = sleeper.clock
    reason, seen = await _run(executor, _items(tmp_path, "one", "two"), deadline=0.25)

    assert reason == "deadline"
    [(item, outcome)] = seen
    assert item.paper_id == "one" and outcome.ok
    assert len(serve.submits) == 1
    assert serve.requests[-1] == ("GET", "/papers/jobs/job1/result")


@pytest.mark.parametrize("status", [307, 308])
@pytest.mark.parametrize("elapsed", [0.5, 2.0])
async def test_redirected_post_observes_submission_deadline(tmp_path, status, elapsed):
    uploads = []

    class Redirect(FakeServe):
        def handler(self, request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                uploads.append(request.content)
                if not request.url.query:
                    sleeper.clock.now += elapsed
                    return httpx.Response(status, headers={"Location": "/papers/jobs?follow=true"})
            return super().handler(request)

    serve = Redirect(auth_token="tok")  # noqa: S106
    executor, sleeper = _executor(serve)
    executor._wall = sleeper.clock
    reason, seen = await _run(executor, _items(tmp_path, "one"), deadline=1.0)
    if elapsed < 1:
        assert reason == "completed"
        [(_, outcome)] = seen
        assert outcome.ok and outcome.extra["job_id"] == "job1"
        assert len(uploads) == 2 and uploads[1] == uploads[0]
    else:
        assert (reason, seen) == ("deadline", [])
        assert len(uploads) == 1
        assert executor.stats["transient_retries"] == 0


@pytest.mark.parametrize("deadline", [20.0, None])
async def test_queue_budget_exhaustion_preserves_retry_after_on_outer_retry(tmp_path, deadline):
    posted_at = []

    class Busy(FakeServe):
        def handler(self, request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                posted_at.append(sleeper.clock())
                if len(posted_at) == 1:
                    return httpx.Response(429, headers={"Retry-After": "60"})
            return super().handler(request)

    executor, sleeper = _executor(Busy(), submit_wait_budget=3.0)
    executor._wall = sleeper.clock
    reason, seen = await _run(executor, _items(tmp_path, "one"), deadline=deadline)
    if deadline is None:
        assert reason == "completed"
        [(_, outcome)] = seen
        assert outcome.ok
        assert posted_at == [0.0, 60.0]
    else:
        assert (reason, seen) == ("deadline", [])
        assert posted_at == [0.0] and sleeper.clock() == deadline


async def test_poll_timeout_shorter_than_first_interval_cancels_without_polling(tmp_path):
    serve = FakeServe(polls_to_finish=1)
    executor, sleeper = _executor(serve, poll_timeout=0.1)
    _, [(_, outcome)] = await _run(executor, _items(tmp_path, "one"))

    assert outcome.error_code == "poll_timeout"
    assert sleeper.calls == [0.1]
    assert ("GET", "/papers/jobs/job1") not in serve.requests
    assert serve.requests[-1] == ("DELETE", "/papers/jobs/job1")


async def test_poll_timeout_rejects_late_success_and_preserves_cancel(tmp_path):
    timeouts = []

    class SlowPoll(FakeServe):
        def handler(self, request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and request.url.path == "/papers/jobs/job1":
                timeouts.append(request.extensions["timeout"]["read"])
                sleeper.clock.now += 0.75
            return super().handler(request)

    serve = SlowPoll(polls_to_finish=1)
    executor, sleeper = _executor(serve, poll_timeout=1.0)
    _, [(_, outcome)] = await _run(executor, _items(tmp_path, "one"))

    assert outcome.error_code == "poll_timeout"
    assert timeouts == [0.75]
    assert ("GET", "/papers/jobs/job1/result") not in serve.requests
    assert serve.requests[-1] == ("DELETE", "/papers/jobs/job1")


async def test_poll_timeout_interrupts_a_stalled_transport(tmp_path):
    serve = FakeServe()

    async def stalled(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/papers/jobs/job1":
            await asyncio.Event().wait()
        return serve.handler(request)

    executor = RemoteExecutor(
        RemoteOptions(serve_url="http://serve", poll_interval=0.001, poll_timeout=0.05),
        transport=httpx.MockTransport(stalled),
    )
    _, [(_, outcome)] = await asyncio.wait_for(_run(executor, _items(tmp_path, "one")), timeout=2.0)
    assert outcome.error_code == "poll_timeout"
    assert serve.requests[-1] == ("DELETE", "/papers/jobs/job1")


async def test_first_ctrl_c_stops_wait_ready_immediately(tmp_path):
    probe_started = asyncio.Event()

    async def never_ready(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ready":
            probe_started.set()
            return httpx.Response(503, json={"status": "warming"})
        return httpx.Response(500)

    stop = asyncio.Event()
    executor = RemoteExecutor(
        RemoteOptions(serve_url="http://serve", ready_timeout=900.0, ready_interval=60.0),
        transport=httpx.MockTransport(never_ready),
    )

    async def trigger_stop() -> None:
        await probe_started.wait()
        await asyncio.sleep(0.01)
        stop.set()

    stopper = asyncio.create_task(trigger_stop())
    try:
        reason = await asyncio.wait_for(
            executor.run(_items(tmp_path, "one"), on_outcome=lambda *_: None, stop=stop),
            timeout=2.0,
        )
    finally:
        await stopper
    assert reason == "stopped"
