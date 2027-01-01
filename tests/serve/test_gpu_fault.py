"""A server whose CUDA context is lost ends its worker instead of failing every paper.

On 2026-12-24 the Platform's reader met ``CUDA failure 700``. CUDA then answers
the same error to every later call of the process, so each paper was refused
with a 422 (``layout_failed``) for eight days, while the worker was alive and
``/ready`` said 200.
"""

from __future__ import annotations

import time

import pytest

pytest.importorskip("fastapi")  # the serve extra

from bibr.exceptions import ProcessingError  # noqa: E402
from bibr.pipeline.context import RunConfig  # noqa: E402
from bibr.serve.deployments.pipeline import BibrPipelineAPI  # noqa: E402
from bibr.serve.worker import GPU_LOST_EXIT_CODE, WORKER_STOPPED_DETAIL  # noqa: E402
from bibr.utils import gpu_fault  # noqa: E402
from bibr.utils.gpu_fault import GpuContextLostError, is_terminal_gpu_fault  # noqa: E402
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
    first.__context__, second.__context__ = second, first
    assert not is_terminal_gpu_fault(first)


def test_a_session_notes_a_fault_that_its_caller_may_hide():
    from bibr.utils.onnx_providers import _ArenaShrinkingSession

    class Broken:
        def run(self, *args):  # noqa: ARG002
            raise RuntimeError(BIND_INPUT)

        run_with_iobinding = run_with_ort_values = run

    session = _ArenaShrinkingSession(Broken(), None)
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


async def test_the_pipeline_reports_a_lost_card_instead_of_a_bad_paper(tmp_path):
    def outcome():
        raise ProcessingError(f"Layout analysis failed: {BIND_INPUT}", error_code="layout_failed")

    with pytest.raises(GpuContextLostError):
        await _api(tmp_path, outcome).predict(dict(INPUTS))


async def test_a_result_made_without_a_model_the_fault_broke_is_not_given_out(tmp_path):
    def outcome():
        gpu_fault.note_gpu_fault(RuntimeError(BIND_INPUT))
        return {"paper_id": "x"}

    with pytest.raises(GpuContextLostError):
        await _api(tmp_path, outcome).predict(dict(INPUTS))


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
