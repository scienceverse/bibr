"""The serve worker caps the malloc arenas when it starts and trims once it is idle."""

from __future__ import annotations

import asyncio
import contextlib
import multiprocessing
import time
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")

from bibr.config import GlobalSettings  # noqa: E402
from bibr.serve import worker  # noqa: E402
from bibr.serve.deployments.pipeline import BibrPipelineAPI  # noqa: E402
from bibr.utils import heap  # noqa: E402


class _Api(BibrPipelineAPI):
    """The API the worker really gets, so its settings are found where the worker looks.

    Each request waits for its own event and is answered with its name.
    """

    def __init__(self, tmp_path, *names, **pipeline_settings):
        settings = GlobalSettings()
        for name, value in pipeline_settings.items():
            setattr(settings.pipeline, name, value)
        super().__init__(upload_root=tmp_path, settings=settings)
        self.may_finish = {name: asyncio.Event() for name in names}
        self.started: list[str] = []
        self.finished: list[str] = []

    async def decode_request(self, request):
        return request

    async def predict(self, request):
        self.started.append(request["name"])
        await self.may_finish[request["name"]].wait()
        self.finished.append(request["name"])
        return request

    async def encode_response(self, output):
        return output


def test_the_worker_caps_the_malloc_arenas_before_it_loads_models(monkeypatch, tmp_path):
    steps: list[object] = []

    def setup(device):
        steps.append("setup")
        raise RuntimeError("stop here")

    api = _Api(tmp_path, malloc_arenas=3)
    api.setup = setup
    monkeypatch.setattr(worker.signal, "signal", lambda *args: None)
    monkeypatch.setattr(heap, "_arena_limit_applied", False)
    monkeypatch.setattr(heap, "limit_malloc_arenas", steps.append)

    with pytest.raises(SystemExit):
        worker._worker_main(api, "cpu", None, MagicMock(), 60.0)

    assert steps == [3, "setup"]


@contextlib.asynccontextmanager
async def _serving(api, monkeypatch):
    """Run the worker's loop on *api*; yields what was finished at each trim, and a sender."""
    trims: list[list[str]] = []

    def trim(pad):
        trims.append(list(api.finished))
        heap._last_trim = float("-inf")  # as if the next one came much later

    monkeypatch.setattr(heap, "_malloc_trim", trim)
    monkeypatch.setattr(heap, "_last_trim", float("-inf"))
    req_r, req_w = multiprocessing.Pipe(duplex=False)
    rep_r, rep_w = multiprocessing.Pipe(duplex=False)
    task = asyncio.create_task(worker._serve(api, req_r, rep_w, 60.0))

    def send(name):
        req_w.send(("request", name, time.monotonic(), {"name": name}))

    async def answered():
        return (await asyncio.wait_for(asyncio.to_thread(rep_r.recv), timeout=5))[0]

    try:
        yield trims, send, answered
    finally:
        req_w.send(("stop",))
        await asyncio.wait_for(task, timeout=5)
        for connection in (req_r, req_w, rep_r, rep_w):
            connection.close()


async def _until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_the_worker_trims_only_when_no_request_is_left_running(monkeypatch, tmp_path):
    api = _Api(tmp_path, "first", "second", "third")
    async with _serving(api, monkeypatch) as (trims, send, answered):
        send("first")
        send("second")
        await _until(lambda: api.started == ["first", "second"])
        api.may_finish["first"].set()
        assert await answered() == "first"
        await asyncio.sleep(0.1)
        assert trims == []  # the second one is still running

        api.may_finish["second"].set()
        assert await answered() == "second"
        await _until(lambda: trims == [["first", "second"]])

        send("third")
        api.may_finish["third"].set()
        assert await answered() == "third"
        await _until(lambda: trims == [["first", "second"], ["first", "second", "third"]])


@pytest.mark.asyncio
async def test_heap_trim_off_reaches_the_worker(monkeypatch, tmp_path):
    api = _Api(tmp_path, "only", heap_trim="off")
    async with _serving(api, monkeypatch) as (trims, send, answered):
        send("only")
        api.may_finish["only"].set()
        assert await answered() == "only"
        await asyncio.sleep(0.1)
        assert trims == []


@pytest.mark.asyncio
async def test_the_worker_trims_periodically_under_sustained_load(monkeypatch, tmp_path):
    names = ["hold", *[f"req{i}" for i in range(32)]]
    api = _Api(tmp_path, *names)
    async with _serving(api, monkeypatch) as (trims, send, answered):
        send("hold")
        await _until(lambda: "hold" in api.started)
        for i in range(32):
            name = f"req{i}"
            send(name)
            api.may_finish[name].set()
            assert await answered() == name
        # Even while "hold" is still in flight, periodic sustained-load trim fired.
        await _until(lambda: len(trims) >= 1)
        api.may_finish["hold"].set()
        assert await answered() == "hold"
