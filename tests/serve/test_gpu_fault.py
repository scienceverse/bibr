"""A server whose CUDA context is lost ends its worker instead of failing every paper.

On 2026-12-24 the Platform's reader met ``CUDA failure 700``. CUDA then answers
the same error to every later call of the process, so each paper was refused
with a 422 (``layout_failed``) for eight days, while the worker was alive and
``/ready`` said 200.
"""

from __future__ import annotations

import asyncio
import json
import queue
import sys
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("fastapi")  # the serve extra

from fastapi import HTTPException  # noqa: E402

from bibr.exceptions import (  # noqa: E402
    InputValidationError,
    ProcessingError,
    UpstreamServiceError,
)
from bibr.pipeline.context import RunConfig  # noqa: E402
from bibr.serve import worker  # noqa: E402
from bibr.serve.deployments.pipeline import BibrPipelineAPI  # noqa: E402
from bibr.serve.worker import GPU_LOST_EXIT_CODE, WORKER_STOPPED_DETAIL  # noqa: E402
from bibr.utils import gpu_fault, onnx_providers  # noqa: E402
from bibr.utils.gpu_fault import GpuContextLostError, is_terminal_gpu_fault  # noqa: E402
from tests.serve.test_cache_singleflight import _MemoryCache  # noqa: E402
from tests.serve.test_worker_contract import _bibr_harness, _post  # noqa: E402
from tests.test_gpu_oom_retries import (  # noqa: E402
    ARENA_OOM,
    BARE_CUDA_ERROR,
    CUDNN_EXECUTION_FAILED,
    ILLEGAL_ADDRESS,
)

#: What the Platform's reader logged for every paper after the fault.
BIND_INPUT = "Error when bind input: CUDA failure 700: an illegal memory access was encountered"


@pytest.fixture(autouse=True)
def _no_fault_yet(monkeypatch):
    monkeypatch.setattr(gpu_fault, "_fault", None)


@pytest.mark.parametrize(
    "message",
    [
        BIND_INPUT,
        ILLEGAL_ADDRESS,
        "CUDA failure 719: unspecified launch failure",
        "CUDA error: an illegal memory access was encountered\nCUDA kernel errors might be ...",
    ],
)
def test_terminal_faults_are_recognised(message):
    assert is_terminal_gpu_fault(RuntimeError(message))


@pytest.mark.parametrize(
    "message",
    [
        ARENA_OOM,
        BARE_CUDA_ERROR,
        CUDNN_EXECUTION_FAILED,
        "CUDA failure 2: out of memory",
        "CUDA error 209: no kernel image is available for execution on the device",
        "Layout analysis failed: page 700 has no text",
    ],
)
def test_failures_a_process_survives_are_not_terminal(message):
    assert not is_terminal_gpu_fault(RuntimeError(message))


def test_a_fault_is_found_beneath_the_error_a_stage_raised():
    try:
        try:
            raise RuntimeError(BIND_INPUT)
        except RuntimeError as exc:
            raise ProcessingError("layout (layout_failed)") from exc
    except ProcessingError as exc:
        assert is_terminal_gpu_fault(exc)


def test_a_chain_that_loops_ends():
    first, second = RuntimeError("one"), RuntimeError("two")
    first.__cause__, second.__cause__ = second, first
    assert not is_terminal_gpu_fault(first)


def test_a_session_notes_a_fault_that_its_caller_may_hide():
    class Broken:
        def get_providers(self):
            return ["CUDAExecutionProvider"]

        def get_provider_options(self):
            return {}

        def run(self, *args):  # noqa: ARG002
            raise RuntimeError(BIND_INPUT)

        run_with_iobinding = run_with_ort_values = run

    session = onnx_providers.shrink_arena_after_runs(Broken())
    for call in (
        lambda: session.run(None, {}),
        lambda: session.run_with_ort_values(None, {}),
        lambda: session.run_with_iobinding(None),
    ):
        gpu_fault._fault = None
        with pytest.raises(RuntimeError, match="CUDA failure 700"):
            call()
        assert gpu_fault.gpu_fault()


class _Pipeline:
    def __init__(self, outcome):
        self._config = RunConfig()
        self.outcome = outcome

    async def process_file(self, filename, paper_id, content, config):  # noqa: ARG002
        return self.outcome()


def _api(tmp_path, outcome) -> BibrPipelineAPI:
    api = BibrPipelineAPI(upload_root=tmp_path)
    api._cache = None
    api._cache_inited = True
    api._inflight_sem = None
    api._pipeline = _Pipeline(outcome)
    return api


INPUTS = {
    "filename": "paper.pdf",
    "content": b"%PDF-1.7",
    "start_page": None,
    "end_page": None,
    "include_figures": False,
    "include_regions": False,
    "consolidate": None,
}


@asynccontextmanager
async def _running_worker(api, monkeypatch):
    """Run the worker loop with in-memory pipes and capture any exit request."""
    requests = queue.Queue()
    replies = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def send(message):
        loop.call_soon_threadsafe(replies.put_nowait, message)

    api.decode_request = lambda inputs: inputs
    monkeypatch.setattr(worker, "os", SimpleNamespace(_exit=lambda code: send(("exit", code))))
    monkeypatch.setattr(worker, "trim_after_chunk", AsyncMock())
    serving = asyncio.create_task(
        worker._serve(
            api, SimpleNamespace(recv=requests.get), SimpleNamespace(send=send, close=Mock()), 30
        )
    )
    try:
        async with asyncio.timeout(5):
            yield requests, replies
    finally:
        requests.put(("stop",))
        await asyncio.wait_for(serving, timeout=3)


async def test_the_pipeline_reports_a_lost_card_instead_of_a_bad_paper(tmp_path, monkeypatch):
    monkeypatch.setenv("BIBR_CUDA_ARENA_SHRINK_INTERVAL", "off")
    raw = Mock()
    raw.get_providers.return_value = ["CUDAExecutionProvider"]
    raw.run.side_effect = RuntimeError(BIND_INPUT)
    session = onnx_providers.shrink_arena_after_runs(raw)

    def outcome():
        try:
            session.run(None, {})
        except RuntimeError as exc:
            raise ProcessingError("Layout analysis failed", error_code="layout_failed") from exc

    with pytest.raises(GpuContextLostError):
        await _api(tmp_path, outcome).predict(dict(INPUTS))


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (InputValidationError(BIND_INPUT), 400),
        (ProcessingError(BIND_INPUT), 422),
        (UpstreamServiceError("OCR", BIND_INPUT), 502),
        (RuntimeError(BIND_INPUT), 500),
    ],
)
async def test_request_errors_do_not_change_worker_health(tmp_path, monkeypatch, error, status):
    def outcome():
        raise error from RuntimeError(ILLEGAL_ADDRESS)

    api = _api(tmp_path, outcome)
    async with _running_worker(api, monkeypatch) as (requests, replies):
        requests.put(("request", "one", time.monotonic(), dict(INPUTS)))
        uid, answer = await replies.get()
        assert uid == "one"
        assert answer[:2] == ("http_error", status)
        assert not gpu_fault.gpu_fault()
        api._pipeline.outcome = lambda: {"paper_id": "ok"}
        requests.put(("request", "two", time.monotonic(), dict(INPUTS)))
        uid, (kind, data) = await replies.get()
        assert (uid, kind, json.loads(data)) == ("two", "ok_json", {"paper_id": "ok"})


async def test_a_result_made_without_a_model_the_fault_broke_is_not_given_out(tmp_path):
    def outcome():
        gpu_fault.note_gpu_fault(RuntimeError(BIND_INPUT))
        return {"paper_id": "x"}

    api = _api(tmp_path, outcome)
    api._cache = _MemoryCache()
    with pytest.raises(GpuContextLostError):
        await api.predict(dict(INPUTS))
    assert api._cache.set_calls == 0


async def test_context_loss_while_encoding_blocks_cache_write(tmp_path, monkeypatch):
    from bibr.utils import compression

    def compress(raw, *, level):
        gpu_fault.note_gpu_fault(RuntimeError(BIND_INPUT))
        return b"unused"

    monkeypatch.setattr(compression, "zstd_compress", compress)
    api = _api(tmp_path, lambda: {"paper_id": "ok"})
    api._cache = _MemoryCache()
    with pytest.raises(GpuContextLostError):
        await api.predict(dict(INPUTS))
    assert api._cache.set_calls == 0


@pytest.mark.parametrize("when", ["before", "during"])
async def test_cache_hit_cannot_hide_a_lost_context(tmp_path, when):
    api = _api(tmp_path, lambda: {"paper_id": "ok"})
    api._cache = _MemoryCache()
    await api.predict(dict(INPUTS))
    get = api._cache.get

    async def get_after_fault(key):
        gpu_fault.note_gpu_fault(RuntimeError(BIND_INPUT))
        return await get(key)

    if when == "before":
        gpu_fault.note_gpu_fault(RuntimeError(BIND_INPUT))
    else:
        api._cache.get = get_after_fault
    with pytest.raises(GpuContextLostError):
        await api.predict(dict(INPUTS))


@pytest.mark.parametrize("lost", [True, False])
async def test_timeout_preserves_the_local_fault_if_any(tmp_path, lost):
    def outcome():
        if lost:
            gpu_fault.note_gpu_fault(RuntimeError(BIND_INPUT))
        raise TimeoutError

    api = _api(tmp_path, outcome)
    with pytest.raises(GpuContextLostError if lost else HTTPException) as caught:
        await api.predict(dict(INPUTS))
    if not lost:
        assert caught.value.status_code == 504


@pytest.mark.parametrize("swallowed", [False, True])
def test_worker_does_not_announce_ready_after_a_warmup_fault(monkeypatch, swallowed):
    def setup(device):
        error = RuntimeError(BIND_INPUT)
        gpu_fault.note_gpu_fault(error)
        if not swallowed:
            raise error

    async def serve(*args):
        pytest.fail("worker accepted requests after a warmup fault")

    monkeypatch.setattr(worker, "_serve", serve)
    monkeypatch.setattr(worker, "limit_arenas_for_batch", Mock())
    monkeypatch.setattr(worker, "signal", Mock())
    monkeypatch.setattr(worker, "os", SimpleNamespace(getpid=lambda: 1, _exit=sys.exit))
    replies = Mock()
    api = SimpleNamespace(setup=setup)
    with pytest.raises(SystemExit) as caught:
        worker._worker_main(api, "cuda", None, replies, 30)
    assert caught.value.code == GPU_LOST_EXIT_CODE
    replies.send.assert_called_once_with(("setup_failed", "GpuContextLostError"))


@pytest.mark.parametrize("restart", [False, True])
async def test_worker_exit_clears_readiness_and_follows_restart_policy(restart):
    parent = worker.InferenceWorker(object(), timeout=30, restart=restart)
    parent._ready = True
    parent.start = Mock()
    parent.on_fatal = Mock()
    loop = asyncio.get_running_loop()
    reply = loop.create_future()
    parent._pending["one"] = (loop, reply, parent._generation)
    process = SimpleNamespace(pid=1, exitcode=GPU_LOST_EXIT_CODE, join=Mock())
    try:
        parent._worker_exited(process, parent._generation)
        assert await asyncio.wait_for(reply, timeout=1) == ("worker_stopped",)
        assert not parent.ready
        assert parent.died is (not restart)
        assert parent.start.call_count == int(restart)
        assert parent.on_fatal.call_count == int(not restart)
    finally:
        parent.stop()


async def test_a_late_fault_after_timeout_reaches_an_idle_worker(tmp_path, monkeypatch):
    api = _api(tmp_path, Mock(side_effect=TimeoutError))
    async with _running_worker(api, monkeypatch) as (requests, replies):
        requests.put(("request", "one", time.monotonic(), dict(INPUTS)))
        uid, answer = await replies.get()
        assert uid == "one"
        assert answer[:2] == ("http_error", 504)
        await asyncio.to_thread(gpu_fault.note_gpu_fault, RuntimeError(BIND_INPUT))
        assert await replies.get() == ("exit", GPU_LOST_EXIT_CODE)


async def test_an_ordinary_layout_failure_is_still_the_papers_own(tmp_path):
    def outcome():
        raise ProcessingError("Could not render any pages", error_code="layout_failed")

    result = await _api(tmp_path, outcome).predict(dict(INPUTS))
    assert (result["success"], result["error_code"]) == (False, "layout_failed")


def test_the_worker_ends_and_the_paper_gets_the_503_that_clients_retry():
    fatal = []
    with _bibr_harness(timeout=30) as h:
        process = h.worker._process
        h.worker.on_fatal = lambda: fatal.append(True)
        response = _post(h.client, "gpu_lost.pdf")
        assert response.status_code == 503
        assert response.json() == {"detail": WORKER_STOPPED_DETAIL}
        deadline = time.monotonic() + 10
        while not fatal and time.monotonic() < deadline:
            time.sleep(0.05)
        assert fatal == [True]
        assert process.exitcode == GPU_LOST_EXIT_CODE
        assert not h.worker.ready


def test_with_restart_the_next_paper_is_read_by_a_new_worker():
    with _bibr_harness(timeout=30, restart=True) as h:
        first = h.worker.pid
        assert _post(h.client, "gpu_lost.pdf").status_code == 503
        deadline = time.monotonic() + 30
        while not (h.worker.ready and h.worker.pid != first):
            assert time.monotonic() < deadline, "no replacement worker"
            time.sleep(0.05)
        response = _post(h.client, "ok.pdf")
        assert response.status_code == 200
        assert response.json()["pid"] == h.worker.pid != first
