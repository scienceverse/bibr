"""The serve worker caps malloc arenas when it starts and trims once idle."""

from __future__ import annotations

import asyncio
import multiprocessing
import time
from types import SimpleNamespace

import pytest

from bibr.serve import worker


def test_the_worker_caps_the_malloc_arenas_before_it_sets_up(monkeypatch):
    events: list = []
    settings = SimpleNamespace()

    class _Api:
        _settings = settings

        def setup(self, device):
            events.append("setup")
            raise RuntimeError("stop here")

    class _Replies:
        def send(self, message):
            pass

        def close(self):
            pass

    monkeypatch.setattr(worker.signal, "signal", lambda *args: None)
    monkeypatch.setattr(worker, "limit_arenas_for_batch", events.append)

    with pytest.raises(SystemExit):
        worker._worker_main(_Api(), "cpu", None, _Replies(), 60.0)

    assert events == [settings, "setup"]


@pytest.mark.asyncio
async def test_the_worker_trims_only_when_no_request_is_left(monkeypatch):
    finished: list[str] = []
    releases: list[list[str]] = []
    second_may_finish = asyncio.Event()

    async def release(settings):
        releases.append(list(finished))

    class _Api:
        def decode_request(self, request):
            return request

        async def predict(self, request):
            if request["name"] == "second":
                await second_may_finish.wait()
            finished.append(request["name"])
            return request

        def encode_response(self, result):
            return result

    monkeypatch.setattr(worker, "release_after_work", release)
    req_r, req_w = multiprocessing.Pipe(duplex=False)
    rep_r, rep_w = multiprocessing.Pipe(duplex=False)
    task = asyncio.create_task(worker._serve(_Api(), req_r, rep_w, 60.0))

    async def answered():
        return (await asyncio.to_thread(rep_r.recv))[0]

    try:
        for uid in ("first", "second"):
            req_w.send(("request", uid, time.monotonic(), {"name": uid}))
        assert await answered() == "first"
        await asyncio.sleep(0.05)
        assert releases == []  # the second paper is still running

        second_may_finish.set()
        assert await answered() == "second"
        await asyncio.sleep(0.05)
        req_w.send(("request", "third", time.monotonic(), {"name": "third"}))
        assert await answered() == "third"
        await asyncio.sleep(0.05)
        assert releases == [["first", "second"], ["first", "second", "third"]]
    finally:
        req_w.send(("stop",))
        await asyncio.wait_for(task, timeout=5.0)
        req_r.close()
        req_w.close()
        rep_r.close()
        rep_w.close()
