"""OcrStage — runs per-region OCR on layout results."""

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bibr.pipeline.context import PipelineContext, RunConfig, StageSignals
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.stages.ocr import (
    CONCURRENT_MANAGED_OCR_BACKENDS,
    REMOTE_OCR_BACKENDS,
    OcrStage,
    _is_remote_ocr,
    _local_region_limit,
)
from bibr.pipeline.state import FileState
from bibr.processing_warnings import ProcessingWarning, WarningCode


def _ctx(file_states, *, resources=None, config=None, signals=None):
    return PipelineContext(
        file_states=file_states,
        progress=NullProgress(),
        resources=resources or MagicMock(),
        config=config or RunConfig(),
        signals=signals or StageSignals(any_needs_ocr=True, preloading_ocr=False),
    )


def test_paddle_http_backend_uses_remote_ocr_scheduling():
    assert _is_remote_ocr(RunConfig(ocr_backend="paddle-http"))


@pytest.mark.asyncio
async def test_skips_when_no_file_needs_ocr():
    fs = FileState(path=Path("x.docx"))
    fs.contents = MagicMock()
    rm = MagicMock()
    ctx = _ctx([fs], resources=rm, signals=StageSignals(any_needs_ocr=False, preloading_ocr=False))

    await OcrStage().run(ctx)

    rm.await_ocr.assert_not_called()


@pytest.mark.asyncio
async def test_local_sequential_per_file_ocr_sets_regions():
    fs = FileState(path=Path("x.pdf"))
    fs.page_images = [MagicMock()]
    fs.page_indices = [0]
    fs.layout_results = [[]]
    rm = MagicMock()
    rm.ocr = MagicMock(
        recognize=AsyncMock(return_value="text"),
        loaded=True,
    )
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    # no wait_for_server attr; skip branch
    del rm.ocr.wait_for_server
    cfg = RunConfig(ocr_backend="glm-llama")

    with (
        patch(
            "bibr.pipeline.stages.ocr.ocr_page_regions",
            AsyncMock(return_value=[{"content": "hello"}]),
        ),
        patch(
            "bibr.pipeline.stages.ocr._postprocess_ocr_regions",
            side_effect=lambda x, *_args, **_kwargs: x,
        ),
    ):
        await OcrStage().run(_ctx([fs], resources=rm, config=cfg))

    assert fs.ocr_regions is not None
    assert fs.error is None
    # Typed Region IR seam: the stage hands PDFParser (and the QA gate)
    # OcrRegionResult objects, not wire-format dicts.
    from bibr.ocr.types import OcrRegionResult

    assert all(isinstance(r, OcrRegionResult) for page in fs.ocr_regions for r in page)
    assert fs.ocr_regions[0][0].content == "hello"


@pytest.mark.asyncio
async def test_upstream_ocr_error_fails_file_even_if_other_pages_succeed():
    """A systemic OCR outage (UpstreamServiceError — e.g. circuit breaker open)
    on ANY page must fail the whole file. Otherwise the request returns a
    partial result with silently blank pages (the H1 silent-200 defect)."""
    from bibr.exceptions import UpstreamServiceError

    fs = FileState(path=Path("x.pdf"))
    fs.page_images = [MagicMock(), MagicMock()]
    fs.page_indices = [0, 1]
    fs.layout_results = [[], []]
    rm = MagicMock()
    rm.ocr = MagicMock(recognize=AsyncMock(return_value="t"), loaded=True)
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    del rm.ocr.wait_for_server
    cfg = RunConfig(ocr_backend="glm-http", ocr_url="http://x")

    def _page(page_img, regions, orig_idx, *a, **k):
        if orig_idx == 1:
            raise UpstreamServiceError("ocr", "circuit breaker open")
        return [{"content": "ok"}]

    with (
        patch("bibr.pipeline.stages.ocr.ocr_page_regions", AsyncMock(side_effect=_page)),
        patch(
            "bibr.pipeline.stages.ocr._postprocess_ocr_regions",
            side_effect=lambda x, *_args, **_kwargs: x,
        ),
    ):
        await OcrStage().run(_ctx([fs], resources=rm, config=cfg))

    assert fs.error is not None
    assert isinstance(fs.original_error, UpstreamServiceError)
    assert fs.error_outage is True


@pytest.mark.asyncio
async def test_http_path_fires_requests_across_all_files():
    fs1 = FileState(path=Path("a.pdf"))
    fs1.page_images = [MagicMock()]
    fs1.page_indices = [0]
    fs1.layout_results = [[]]
    fs2 = FileState(path=Path("b.pdf"))
    fs2.page_images = [MagicMock()]
    fs2.page_indices = [0]
    fs2.layout_results = [[]]
    rm = MagicMock()
    rm.ocr = MagicMock(recognize=AsyncMock(return_value="t"), loaded=True)
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    del rm.ocr.wait_for_server
    cfg = RunConfig(ocr_backend="glm-http", ocr_url="http://x")

    with (
        patch(
            "bibr.pipeline.stages.ocr.ocr_page_regions",
            AsyncMock(return_value=[{"content": "x"}]),
        ) as mk,
        patch(
            "bibr.pipeline.stages.ocr._postprocess_ocr_regions",
            side_effect=lambda x, *_args, **_kwargs: x,
        ),
    ):
        await OcrStage().run(_ctx([fs1, fs2], resources=rm, config=cfg))

    # Two files x one page each = 2 calls scheduled concurrently
    assert mk.await_count == 2
    assert fs1.ocr_regions is not None
    assert fs2.ocr_regions is not None


@pytest.mark.asyncio
async def test_run_always_uses_async_loader_no_preload():
    """OcrStage._run must use await_ocr even when no preload was scheduled."""
    fs = FileState(path=Path("x.pdf"))
    fs.page_images = [MagicMock()]
    fs.page_indices = [0]
    fs.layout_results = [[{"label": "text", "task_type": "text"}]]
    rm = MagicMock()
    rm.ocr = MagicMock(recognize=AsyncMock(return_value="text"), loaded=True)
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    del rm.ocr.wait_for_server  # skip wait_for_server branch
    cfg = RunConfig(ocr_backend="glm-llama")

    with (
        patch(
            "bibr.pipeline.stages.ocr.ocr_page_regions",
            AsyncMock(return_value=[{"content": "hello"}]),
        ),
        patch(
            "bibr.pipeline.stages.ocr._postprocess_ocr_regions",
            side_effect=lambda x, *_args, **_kwargs: x,
        ),
    ):
        await OcrStage().run(
            _ctx(
                [fs],
                resources=rm,
                config=cfg,
                signals=StageSignals(any_needs_ocr=True, preloading_ocr=False),
            )
        )

    rm.await_ocr.assert_awaited_once()
    from bibr.pipeline.resources import ResourceManager

    assert not hasattr(ResourceManager, "ensure_ocr")


def _native_only_file() -> FileState:
    fs = FileState(path=Path("x.pdf"))
    fs.page_images = [MagicMock()]
    fs.page_indices = [0]
    fs.layout_results = [
        [
            {"label": "text", "task_type": "text", "_native_text_used": True, "content": "native"},
            {"label": "figure", "task_type": "skip"},
            {"label": "header", "task_type": "abandon"},
        ]
    ]
    return fs


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["glm-llama", "paddle"])
async def test_engine_not_started_when_native_text_covers_every_region(backend):
    """A window whose regions were all filled natively never pays for OCR startup."""
    fs = _native_only_file()
    rm = MagicMock()
    rm.ocr = None
    rm.ocr_runtime_identity = None
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(side_effect=AssertionError("the OCR engine must not start"))
    cfg = RunConfig(ocr_backend=backend)

    with (
        patch(
            "bibr.pipeline.stages.ocr.ocr_page_regions",
            AsyncMock(return_value=[{"content": "native", "_native_text_used": True}]),
        ),
        patch(
            "bibr.pipeline.stages.ocr._postprocess_ocr_regions",
            side_effect=lambda x, *_args, **_kwargs: x,
        ),
    ):
        await OcrStage().run(
            _ctx(
                [fs],
                resources=rm,
                config=cfg,
                signals=StageSignals(any_needs_ocr=True, preloading_ocr=False),
            )
        )

    rm.await_ocr.assert_not_awaited()
    assert fs.error is None
    assert fs.ocr_regions is not None


@pytest.mark.asyncio
async def test_engine_starts_when_one_region_still_needs_ocr():
    fs = _native_only_file()
    fs.layout_results[0].append({"label": "table_title", "task_type": "text"})
    rm = MagicMock()
    rm.ocr = MagicMock(recognize=AsyncMock(return_value="text"), loaded=True)
    del rm.ocr.wait_for_server
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    cfg = RunConfig(ocr_backend="glm-llama")

    with (
        patch(
            "bibr.pipeline.stages.ocr.ocr_page_regions",
            AsyncMock(return_value=[{"content": "x"}]),
        ),
        patch(
            "bibr.pipeline.stages.ocr._postprocess_ocr_regions",
            side_effect=lambda x, *_args, **_kwargs: x,
        ),
    ):
        await OcrStage().run(
            _ctx(
                [fs],
                resources=rm,
                config=cfg,
                signals=StageSignals(any_needs_ocr=True, preloading_ocr=False),
            )
        )

    rm.await_ocr.assert_awaited_once()


@pytest.mark.asyncio
async def test_serve_http_backend_uses_remote_batching(monkeypatch):
    """``ocr_backend == 'serve-http'`` routes through the remote batching path."""
    from bibr.pipeline.stages.ocr import OcrStage

    stage = OcrStage()
    called = {"remote": False, "local": False}

    async def fake_remote(self, ctx, ocr_fn):  # noqa: ARG001
        called["remote"] = True

    async def fake_local(self, ctx, ocr_fn, sem):  # noqa: ARG001
        called["local"] = True

    monkeypatch.setattr(OcrStage, "_run_remote", fake_remote)
    monkeypatch.setattr(OcrStage, "_run_local", fake_local)

    # Minimal ctx — exercise the backend-selection branch only.
    from bibr.pipeline.context import PipelineContext, RunConfig, StageSignals

    rm = MagicMock()
    rm.ocr.recognize = AsyncMock(return_value="")
    rm.ocr.wait_for_server = AsyncMock()
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    ctx = PipelineContext(
        file_states=[],
        progress=NullProgress(),
        resources=rm,
        config=RunConfig(ocr_backend="serve-http"),
        signals=StageSignals(any_needs_ocr=True),
    )
    await stage._run(ctx)
    assert called["remote"] is True
    assert called["local"] is False


@pytest.mark.asyncio
async def test_keep_all_skips_per_chunk_shutdown(monkeypatch):
    """``memory_mode='keep_all'`` must avoid the per-chunk OCR shutdown so
    local backends don't pay full re-startup between chunks."""
    from bibr.pipeline.context import PipelineContext, RunConfig, StageSignals
    from bibr.pipeline.stages.ocr import OcrStage

    async def fake_remote(self, ctx, ocr_fn):  # noqa: ARG001
        return None

    monkeypatch.setattr(OcrStage, "_run_remote", fake_remote)

    rm = MagicMock()
    rm.ocr.recognize = AsyncMock(return_value="")
    rm.ocr.wait_for_server = AsyncMock()
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    ctx = PipelineContext(
        file_states=[],
        progress=NullProgress(),
        resources=rm,
        config=RunConfig(ocr_backend="serve-http", memory_mode="keep_all"),
        signals=StageSignals(any_needs_ocr=True),
    )
    await OcrStage()._run(ctx)
    rm.shutdown_ocr.assert_not_called()


@pytest.mark.asyncio
async def test_balanced_local_llm_calls_per_chunk_shutdown(monkeypatch):
    """In balanced mode a *local* LLM server shares the GPU, so OCR is still
    torn down per chunk to make room for the extract stage."""
    from bibr.pipeline.context import PipelineContext, RunConfig, StageSignals
    from bibr.pipeline.stages.ocr import OcrStage

    async def fake_remote(self, ctx, ocr_fn):  # noqa: ARG001
        return None

    monkeypatch.setattr(OcrStage, "_run_remote", fake_remote)

    rm = MagicMock()
    rm.ocr.recognize = AsyncMock(return_value="")
    rm.ocr.wait_for_server = AsyncMock()
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    ctx = PipelineContext(
        file_states=[],
        progress=NullProgress(),
        resources=rm,
        config=RunConfig(ocr_backend="serve-http", memory_mode="balanced", llm_backend="local"),
        signals=StageSignals(any_needs_ocr=True),
    )
    await OcrStage()._run(ctx)
    rm.shutdown_ocr.assert_awaited_once()


@pytest.mark.asyncio
async def test_progress_ocr_end_runs_even_on_error(monkeypatch):
    """``ocr_end`` (which stops the Rich Live progress) must run even when
    the run path raises — otherwise the terminal stays in alt-screen mode."""
    from bibr.pipeline.context import PipelineContext, RunConfig, StageSignals
    from bibr.pipeline.stages.ocr import OcrStage

    async def fake_remote(self, ctx, ocr_fn):  # noqa: ARG001
        raise RuntimeError("boom")

    monkeypatch.setattr(OcrStage, "_run_remote", fake_remote)

    progress = NullProgress()
    progress.ocr_start = MagicMock()
    progress.ocr_end = MagicMock()
    progress.ocr_region_done = MagicMock()

    rm = MagicMock()
    rm.memory_mode = "balanced"
    rm.ocr.recognize = AsyncMock(return_value="")
    rm.ocr.wait_for_server = AsyncMock()
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    ctx = PipelineContext(
        file_states=[],
        progress=progress,
        resources=rm,
        config=RunConfig(ocr_backend="serve-http"),
        signals=StageSignals(any_needs_ocr=True),
    )
    with pytest.raises(RuntimeError):
        await OcrStage()._run(ctx)
    progress.ocr_end.assert_called_once()


def _pdf_needing_ocr(name: str) -> FileState:
    """A PDF window with one region that must go to the backend."""
    fs = FileState(path=Path(name))
    fs.layout_results = [[{"label": "text", "task_type": "text"}]]
    return fs


@pytest.mark.asyncio
async def test_ocr_init_failure_marks_all_files_errored_without_raising():
    """OCR backend init failure (missing model, unreachable URL) must fail
    per-file via set_error, not crash the whole chunk."""
    fs1 = _pdf_needing_ocr("a.pdf")
    fs2 = _pdf_needing_ocr("b.pdf")
    rm = MagicMock()
    rm.await_ocr = AsyncMock(side_effect=RuntimeError("model not found"))
    rm.shutdown_ocr = AsyncMock(return_value=None)

    await OcrStage().run(_ctx([fs1, fs2], resources=rm))

    for fs in (fs1, fs2):
        assert fs.error is not None
        assert fs.error_code == "ocr_failed"
        assert fs.failed_stage == "ocr"
        assert isinstance(fs.original_error, RuntimeError)
        assert fs.error_outage is True  # the engine's failure, not the paper's


@pytest.mark.asyncio
async def test_wait_for_server_failure_errors_files_without_unpaired_ocr_end():
    """wait_for_server failure happens before ocr_start; ocr_end must not be
    called without a matching ocr_start."""
    fs = _pdf_needing_ocr("a.pdf")
    rm = MagicMock()
    rm.await_ocr = AsyncMock(return_value=None)
    rm.ocr.wait_for_server = AsyncMock(side_effect=RuntimeError("server unreachable"))
    rm.shutdown_ocr = AsyncMock(return_value=None)

    progress = NullProgress()
    progress.ocr_start = MagicMock()
    progress.ocr_end = MagicMock()

    ctx = PipelineContext(
        file_states=[fs],
        progress=progress,
        resources=rm,
        config=RunConfig(),
        signals=StageSignals(any_needs_ocr=True, preloading_ocr=False),
    )
    await OcrStage().run(ctx)

    assert fs.error is not None
    assert fs.error_code == "ocr_failed"
    assert fs.error_outage is True
    progress.ocr_start.assert_not_called()
    progress.ocr_end.assert_not_called()


@pytest.mark.asyncio
async def test_process_chunk_continues_after_ocr_init_failure():
    """process_chunk must not raise when shared OCR init fails — the per-file
    error model carries the failure to the caller."""
    from bibr.config import GlobalSettings
    from bibr.pipeline.pipeline import Pipeline

    class _StandaloneOcrStage:
        name = "ocr"

        async def run(self, ctx):
            await OcrStage().run(ctx)

    class _P(Pipeline):
        def __init__(self, resources, config):
            super().__init__(
                stages=[_StandaloneOcrStage()],
                resources=resources,
                config=config,
                settings=GlobalSettings(),
            )

    rm = MagicMock()
    rm.await_ocr = AsyncMock(side_effect=RuntimeError("backend down"))
    rm.shutdown_ocr = AsyncMock(return_value=None)
    fs = FileState(path=Path("a.pdf"))

    await _P(rm, RunConfig()).process_chunk([fs])

    assert fs.error is not None
    assert fs.error_code == "ocr_failed"


@pytest.mark.asyncio
async def test_ocr_init_failure_not_retried_within_chunk():
    """A hard OCR-init failure records a chunk-scoped marker so later windows
    fast-fail without re-running the (slow, doomed) engine constructor once per
    file. The interleaved stage replaces file_states but shares one signals
    object."""
    fs1 = _pdf_needing_ocr("a.pdf")
    fs2 = _pdf_needing_ocr("b.pdf")
    rm = MagicMock()
    rm.await_ocr = AsyncMock(side_effect=RuntimeError("model not found"))
    rm.shutdown_ocr = AsyncMock(return_value=None)

    # One StageSignals shared across both windows (dataclasses.replace keeps it
    # by reference — the whole point of using a mutable object here instead of
    # plain dataclass fields).
    signals = StageSignals(any_needs_ocr=True, preloading_ocr=False)

    await OcrStage().run(_ctx([fs1], resources=rm, signals=signals))
    await OcrStage().run(_ctx([fs2], resources=rm, signals=signals))

    # Constructor attempted exactly once, not once per file/window.
    assert rm.await_ocr.await_count == 1
    assert signals.ocr_init_error is not None
    for fs in (fs1, fs2):
        assert fs.error_code == "ocr_failed"
        assert isinstance(fs.original_error, RuntimeError)
        assert fs.error_outage is True


@pytest.mark.asyncio
async def test_signals_shared_by_reference_across_dataclasses_replace():
    """CRITICAL invariant: a signal written on a ``dataclasses.replace``d
    sub-context must be visible on the original context. This is what makes
    ``StageSignals`` correct for ``InterleavedRenderOcrStage``'s per-window
    sub-contexts — plain dataclass fields on ``PipelineContext`` would NOT
    propagate, since each ``replace`` copy gets independent field slots."""
    from dataclasses import replace

    ctx = _ctx([])
    sub = replace(ctx, file_states=[FileState(path=Path("x.pdf"))])

    assert sub.signals is ctx.signals  # same object, not a copy

    sub.signals.ocr_init_error = RuntimeError("boom")
    sub.signals.defer_ocr_teardown = True

    assert ctx.signals.ocr_init_error is not None
    assert str(ctx.signals.ocr_init_error) == "boom"
    assert ctx.signals.defer_ocr_teardown is True


@pytest.mark.asyncio
async def test_remote_ocr_records_stage_time():
    """_run_remote must set fs.stage_times['ocr'] so remote/cloud-vision OCR is
    counted in the exported total_seconds — _run_local set it, _run_remote did
    not, silently undercounting the whole OCR cost for those backends."""
    fs = FileState(path=Path("a.pdf"))
    fs.page_images = [MagicMock()]
    fs.page_indices = [0]
    fs.layout_results = [[]]
    rm = MagicMock()
    rm.ocr = MagicMock(recognize=AsyncMock(return_value="t"), loaded=True)
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    del rm.ocr.wait_for_server
    cfg = RunConfig(ocr_backend="glm-http", ocr_url="http://x")

    with (
        patch(
            "bibr.pipeline.stages.ocr.ocr_page_regions",
            AsyncMock(return_value=[{"content": "x"}]),
        ),
        patch(
            "bibr.pipeline.stages.ocr._postprocess_ocr_regions",
            side_effect=lambda x, *_args, **_kwargs: x,
        ),
    ):
        await OcrStage().run(_ctx([fs], resources=rm, config=cfg))

    assert fs.ocr_regions is not None
    assert fs.error is None
    assert "ocr" in fs.stage_times
    assert fs.stage_times["ocr"] >= 0.0


@pytest.mark.asyncio
async def test_zero_file_concurrency_still_finishes():
    """_run_remote with injected zeros must finish (file semaphore clamped).

    Settings load rejects 0, but the semaphore is built from the settings
    object — a raw ``asyncio.Semaphore(0)`` here would hang every file, so
    this runs under a timeout and fails if the clamp regresses.
    """
    fs = FileState(path=Path("a.pdf"))
    ctx = _ctx([fs])
    ctx.settings.ocr.max_concurrent_files = 0
    ctx.settings.ocr.concurrent_regions_per_file = 0
    ctx.settings.ocr.max_concurrent_regions = 0

    with patch.object(OcrStage, "_ocr_one_file", AsyncMock(return_value=None)):
        await asyncio.wait_for(OcrStage()._run_remote(ctx, MagicMock()), timeout=10)

    assert fs.error is None


# ---------------------------------------------------------------------------
# OCR-mostly-failed detection (catches silent-engine-crash regressions)
# ---------------------------------------------------------------------------


def _fs_with_regions(name: str, regions: list[list[dict]]) -> FileState:
    from bibr.pipeline.stages.ocr import _to_typed_regions

    fs = FileState(path=Path(name))
    fs.ocr_regions = _to_typed_regions(regions)
    return fs


def test_check_ocr_success_fails_file_when_all_text_regions_empty():
    """Engine-crash scenario: text regions present, but OCR returned no content."""
    fs = _fs_with_regions(
        "broken.pdf",
        [[{"native_label": "text", "content": ""} for _ in range(10)]],
    )
    ctx = _ctx([fs])
    OcrStage._check_ocr_success(ctx)
    assert fs.error is not None
    assert fs.error_code == "ocr_mostly_failed"
    assert "0/10" in fs.error


@pytest.mark.parametrize("backend", ["glm", "text-layer"])
def test_a_page_without_text_is_not_reported_a_second_time(caplog, backend):
    """The run ends in "✗ scan.pdf: <error>", so a warning with the same words is noise."""
    fs = _fs_with_regions("scan.pdf", [[{"native_label": "text", "content": ""}]])
    OcrStage._check_ocr_success(_ctx([fs], config=RunConfig(ocr_backend=backend)))
    assert fs.error
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_check_ocr_success_passes_when_all_regions_have_content():
    fs = _fs_with_regions(
        "ok.pdf",
        [[{"native_label": "text", "content": f"line {i}"} for i in range(5)]],
    )
    ctx = _ctx([fs])
    OcrStage._check_ocr_success(ctx)
    assert fs.error is None


def test_check_ocr_success_ignores_figure_and_skip_regions():
    """Figures legitimately have empty content; they shouldn't pull the rate down."""
    fs = _fs_with_regions(
        "figs.pdf",
        [
            [
                {"native_label": "text", "content": "hello"},
                {"native_label": "figure", "content": ""},
                {"native_label": "skip", "content": ""},
                {"native_label": "abandon", "content": ""},
            ]
        ],
    )
    ctx = _ctx([fs])
    OcrStage._check_ocr_success(ctx)
    assert fs.error is None


def test_check_ocr_success_ignores_production_skip_and_abandon_labels():
    """Real skip/abandon regions carry PP-DocLayoutV3 native labels
    (image/chart/number/...), not the task-type names. A figure-heavy page
    must not be spuriously flagged ocr_mostly_failed."""
    fs = _fs_with_regions(
        "figheavy.pdf",
        [
            [
                {"native_label": "text", "content": "hello"},
                {"native_label": "text", "content": "world"},
                # skip-task regions (never OCR'd, legitimately empty)
                {"native_label": "image", "content": ""},
                {"native_label": "chart", "content": ""},
                # abandon-task regions
                {"native_label": "number", "content": ""},
                {"native_label": "aside_text", "content": ""},
                {"native_label": "footer_image", "content": ""},
                {"native_label": "header_image", "content": ""},
            ]
        ],
    )
    ctx = _ctx([fs])
    OcrStage._check_ocr_success(ctx)
    assert fs.error is None


def test_check_ocr_success_excludes_native_text_bypass_regions():
    """Native-text-bypassed regions never went through OCR, so they must not
    pad the success denominator/numerator. A mostly-native doc whose only truly
    OCR'd region came back empty (engine crash) must still be flagged."""
    regions = [
        [
            {"native_label": "text", "content": "real text", "_native_text_used": True}
            for _ in range(9)
        ]
        + [{"native_label": "text", "content": ""}]  # the lone OCR'd region: empty
    ]
    fs = _fs_with_regions("mostly_native.pdf", regions)
    ctx = _ctx([fs])
    OcrStage._check_ocr_success(ctx)
    assert fs.error_code == "ocr_mostly_failed"
    assert "0/1" in fs.error


def test_check_ocr_success_fully_native_doc_passes():
    """A fully native-text doc invokes OCR on nothing; with every region
    excluded, ocr_needed == 0 and the gate must not fire."""
    regions = [
        [{"native_label": "text", "content": "", "_native_text_used": True} for _ in range(5)]
    ]
    fs = _fs_with_regions("fully_native.pdf", regions)
    ctx = _ctx([fs])
    OcrStage._check_ocr_success(ctx)
    assert fs.error is None


def test_check_ocr_success_threshold_zero_disables_check():
    fs = _fs_with_regions("zero.pdf", [[{"native_label": "text", "content": ""}]])
    ctx = _ctx([fs])
    ctx.settings.ocr.min_success_rate = 0.0
    OcrStage._check_ocr_success(ctx)
    assert fs.error is None


def test_a_file_of_tables_with_a_few_empty_boxes_is_no_scan():
    table = {"native_label": "table", "content": "<table><tr><td>1</td></tr></table>"}
    drawn, empty = {**table, "content": ""}, {"native_label": "text", "content": ""}
    for tables, code in ([table, table], None), ([drawn, drawn], "scan_needs_ocr"):
        fs = _fs_with_regions("tables.pdf", [[one, empty] for one in tables])
        OcrStage._check_text_layer_success(fs, 0.5)
        assert fs.error_code == code


# ---------------------------------------------------------------------------
# _deduplicate_reference_regions — content-based duplicate suppression
# ---------------------------------------------------------------------------

# Mirrors data/prereg.pdf pages 22-23: PP-DocLayoutV3 emits a full-column
# ``reference`` region AND per-entry ``text`` regions over the same content.
# Both get filled, so the same references enter the parser twice. The
# per-entry provenance bboxes are too coarse for a geometric union test
# (several rows share one bbox), so duplication must be detected by content.

_REF_ENTRIES = [
    "Burke, C. J. (1953). A brief note on one-tailed tests. "
    "Psychological Bulletin, 50(5), 384-387.",
    "Chambers, C. D., Feredoes, E., Muthukumaraswamy, S. D., & Etchells, P. "
    '(2014). Instead of" playing the game" it is time to change the rules. '
    "AIMS Neuroscience, 1(1), 4-17.",
    "Jennison, C., & Turnbull, B. W. (2000). Group sequential methods with "
    "applications to clinical trials. Boca Raton: Chapman & Hall/CRC.",
]

# The page-level region's copy of the same text, with the punctuation/spacing
# mangling observed in the wild ("trialsBoca RatonChapman & Hall/CRC").
_GIANT_REF_CONTENT = (
    _REF_ENTRIES[0]
    + " "
    + _REF_ENTRIES[1]
    + " Jennison, C., & Turnbull, B. W. (2000). Group sequential methods with "
    "applications to clinical trialsBoca RatonChapman & Hall/CRC"
)


def _ref_dup_page(giant_content=_GIANT_REF_CONTENT, entries=_REF_ENTRIES):
    return [
        {
            "native_label": "reference",
            "label": "text",
            "content": giant_content,
            "bbox_2d": [112, 160, 888, 878],
        },
        *(
            {
                "native_label": "text",
                "label": "text",
                "content": e,
                # Coarse shared bbox, as produced by the native-text path.
                "bbox_2d": [113, 437, 886, 549],
            }
            for e in entries
        ),
    ]


def test_dedup_blanks_reference_region_duplicated_by_text_regions():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions

    pages = [_ref_dup_page()]
    result = _deduplicate_reference_regions(pages)

    # Region survives (it keys the References section and the layout hint)
    # but its duplicate content is blanked.
    ref_regions = [r for r in result[0] if r["native_label"] == "reference"]
    assert len(ref_regions) == 1
    assert ref_regions[0]["content"] == ""
    # The per-entry text regions are untouched.
    text_contents = [r["content"] for r in result[0] if r["native_label"] == "text"]
    assert text_contents == _REF_ENTRIES


def test_dedup_keeps_reference_region_with_unique_content():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions

    unique = (
        "Vazire, S. (2016). Editorial. Social Psychological and Personality "
        "Science, 7(1), 3-7. Nosek, B. A., & Lakens, D. (2014). Registered "
        "reports: A method to increase the credibility of published results."
    )
    pages = [_ref_dup_page(giant_content=unique)]
    result = _deduplicate_reference_regions(pages)

    ref_regions = [r for r in result[0] if r["native_label"] == "reference"]
    assert ref_regions[0]["content"] == unique


def test_dedup_keeps_reference_region_longer_than_text_blob():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions

    # Reference region holds MORE than the text regions cover — blanking
    # would lose the extra entries, so it must be kept.
    extra = _GIANT_REF_CONTENT + (
        " Vazire, S. (2016). Editorial. Social Psychological and Personality "
        "Science, 7(1), 3-7. Rice, W. R., & Gaines, S. D. (1994). Heads I "
        "win, tails you lose: testing directional alternative hypotheses in "
        "ecological and evolutionary research. Trends in Ecology and "
        "Evolution, 9(6), 235-237."
    )
    pages = [_ref_dup_page(giant_content=extra)]
    result = _deduplicate_reference_regions(pages)

    ref_regions = [r for r in result[0] if r["native_label"] == "reference"]
    assert ref_regions[0]["content"] == extra


def test_dedup_blanks_reference_region_with_ocr_noise():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions

    # A handful of character-level OCR differences must not defeat the match.
    noisy = _GIANT_REF_CONTENT.replace("Burke", "Burke,").replace("(1953)", "(l953)")
    pages = [_ref_dup_page(giant_content=noisy)]
    result = _deduplicate_reference_regions(pages)

    ref_regions = [r for r in result[0] if r["native_label"] == "reference"]
    assert ref_regions[0]["content"] == ""


def test_dedup_blanks_reference_region_that_begins_in_the_paragraph_above():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions

    above = "Both authors wrote the article and approved the\nsubmitted version."
    below = "The data can be requested\nfrom the first author on request."
    giant = "\n".join(["submitted version.", *_REF_ENTRIES, "The data can be requested"])
    page = _ref_dup_page(giant_content=giant)
    # The entries are read before the paragraph: no long run of the box's text stands in the others.
    page += [
        {"native_label": "text", "label": "text", "content": t, "bbox_2d": [112, 90, 888, 165]}
        for t in (below, above)
    ]
    result = _deduplicate_reference_regions([page])

    assert [r["content"] for r in result[0] if r["native_label"] == "reference"] == [""]


def test_dedup_keeps_reference_region_with_an_entry_between_known_lines():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions

    unboxed = "Vale, S. (2016). Editorial note. Social Science, 7(1), 3-7."
    giant = "\n".join([_REF_ENTRIES[0], unboxed, *_REF_ENTRIES[1:]])
    result = _deduplicate_reference_regions([_ref_dup_page(giant_content=giant)])

    assert [r["content"] for r in result[0] if r["native_label"] == "reference"] == [giant]


def test_dedup_still_removes_reference_overlapping_reference_content():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions

    # Pre-existing geometric pass: reference region overlapping a
    # reference_content region is removed outright.
    pages = [
        [
            {
                "native_label": "reference",
                "label": "text",
                "content": "dup",
                "bbox_2d": [100, 100, 500, 500],
            },
            {
                "native_label": "reference_content",
                "label": "text",
                "content": "dup",
                "bbox_2d": [100, 100, 500, 500],
            },
        ]
    ]
    result = _deduplicate_reference_regions(pages)
    labels = [r["native_label"] for r in result[0]]
    assert labels == ["reference_content"]


def test_dedup_keeps_reference_region_holding_entries_its_children_miss():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions

    entries = [
        "Adams, A. (2001). One. J, 1.",
        "Baker, B. (2002). Two. J, 2.",
        "Clark, C. (2003). Three. J, 3.",
        "Dunn, D. (2004). Four. J, 4.",
    ]
    envelope = {
        "native_label": "reference",
        "label": "text",
        "content": "\n".join(entries),
        "bbox_2d": [100, 150, 900, 500],
    }
    children = [
        {
            "native_label": "reference_content",
            "label": "text",
            "content": entries[i],
            "bbox_2d": [100, 150 + 45 * i, 900, 190 + 45 * i],
        }
        for i in range(2)
    ]

    result = _deduplicate_reference_regions([[envelope, *children]])

    assert [(r["native_label"], r["content"]) for r in result[0]] == [
        ("reference", "\n".join(entries)),
        ("reference_content", entries[0]),
        ("reference_content", entries[1]),
    ]


_ENVELOPE_ENTRIES = [
    "Kahneman, D., & Tversky, A. (1979). Prospect theory. Econometrica, 47, 263-291.",
    "Barnard, C. (1938). The functions of the executive. Harvard University Press.",
    "Modern, R. (2001). Governance in modern corporations. Journal of Finance, 12, 1-20.",
]


def _envelope_page(envelope_text: str, child_texts: list[str], elsewhere: int = 0) -> list[dict]:
    """A ``reference`` box in the left column over entry boxes for *child_texts*;
    the last *elsewhere* entry boxes sit in the right column instead."""
    envelope = {
        "native_label": "reference",
        "label": "text",
        "content": envelope_text,
        "bbox_2d": [100, 150, 480, 500],
    }
    first_elsewhere = len(child_texts) - elsewhere
    children = [
        {
            "native_label": "reference_content",
            "label": "text",
            "content": text,
            "bbox_2d": [x, 150 + 45 * i, x + 380, 190 + 45 * i],
        }
        for i, text in enumerate(child_texts)
        for x in [520 if i >= first_elsewhere else 100]
    ]
    return [envelope, *children]


@pytest.mark.parametrize(
    ("envelope_text", "child_texts"),
    [
        # "rn" read for "m" makes the aggregate read a few chars longer
        ("\n".join(e.replace("m", "rn") for e in _ENVELOPE_ENTRIES), _ENVELOPE_ENTRIES),
        ("\n".join(_ENVELOPE_ENTRIES), [e.replace("m", "rn") for e in _ENVELOPE_ENTRIES]),
    ],
    ids=["envelope-read-longer", "entry-reads-longer"],
)
def test_dedup_removes_reference_region_whose_entries_read_slightly_differently(
    envelope_text, child_texts
):
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions

    result = _deduplicate_reference_regions([_envelope_page(envelope_text, child_texts)])

    assert [(r["native_label"], r["content"]) for r in result[0]] == [
        ("reference_content", text) for text in child_texts
    ]


def test_dedup_blanks_but_keeps_reference_region_covered_only_with_boxes_elsewhere():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions

    # One entry box lies over the region; the boxes for the other two entries
    # sit in the other column. Pass 1 only removes a region its overlapping
    # entry boxes cover; pass 2 blanks the duplicate text and keeps the region,
    # which still keys the References section.
    page = _envelope_page("\n".join(_ENVELOPE_ENTRIES), _ENVELOPE_ENTRIES, elsewhere=2)

    result = _deduplicate_reference_regions([page])

    assert [(r["native_label"], r["content"]) for r in result[0]] == [
        ("reference", ""),
        *(("reference_content", text) for text in _ENVELOPE_ENTRIES),
    ]


def test_dedup_decides_a_long_near_equal_reference_region_quickly():
    import time

    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions

    # An OCR repetition loop can fill one region with tens of thousands of
    # characters. Its entry boxes' read, of equal length and one character
    # off, once took minutes to compare (partial_ratio on equal lengths).
    loop = " ".join(
        f"Smith, J. ({1900 + i % 120}). Title {i}. Journal, {i}, 1-2." for i in range(1500)
    )
    page = _envelope_page(loop, [loop[:-2] + "x."])

    started = time.perf_counter()
    result = _deduplicate_reference_regions([page])
    elapsed = time.perf_counter() - started

    assert [r["native_label"] for r in result[0]] == ["reference_content"]
    assert elapsed < 5


def test_dedup_keeps_a_long_reference_region_whose_entry_boxes_miss_one_entry():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions
    from tests.reference_fixtures import REFERENCE_LIST

    # One entry of twelve has no box of its own. It is under 5% of the region's
    # text, so a fuzzy score over the whole text takes the region as covered.
    envelope = {
        "native_label": "reference",
        "label": "text",
        "content": "\n".join(REFERENCE_LIST),
        "bbox_2d": [100, 100, 900, 100 + 45 * len(REFERENCE_LIST)],
    }
    children = [
        {
            "native_label": "reference_content",
            "label": "text",
            "content": entry,
            "bbox_2d": [100, 100 + 45 * i, 900, 140 + 45 * i],
        }
        for i, entry in enumerate(REFERENCE_LIST)
        if i != 2
    ]

    result = _deduplicate_reference_regions([[envelope, *children]])

    assert [(r["native_label"], r["content"]) for r in result[0]] == [
        ("reference", "\n".join(REFERENCE_LIST)),
        *(("reference_content", child["content"]) for child in children),
    ]


def test_dedup_removes_reference_region_holding_its_entries_labels_as_one_column():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions
    from tests.reference_fixtures import REFERENCE_LIST

    # The PDF text layer of the aggregate box lists every label, then every
    # entry (W4386875853); each entry box starts with its own label. The labels
    # are no text the entry boxes lack, so the aggregate box goes. Kept, its
    # label column was glued into the previous page's entry title.
    labels = [f"[{i}]" for i in range(2, len(REFERENCE_LIST) + 2)]
    envelope = {
        "native_label": "reference",
        "label": "text",
        "content": " \r\n".join(labels + REFERENCE_LIST),
        "bbox_2d": [100, 100, 900, 100 + 45 * len(REFERENCE_LIST)],
    }
    children = [
        {
            "native_label": "reference_content",
            "label": "text",
            "content": f"{label} \r\n{entry}",
            "bbox_2d": [100, 100 + 45 * i, 900, 140 + 45 * i],
        }
        for i, (label, entry) in enumerate(zip(labels, REFERENCE_LIST, strict=True))
    ]

    result = _deduplicate_reference_regions([[envelope, *children]])

    assert [r["native_label"] for r in result[0]] == ["reference_content"] * len(children)


def test_dedup_keeps_reference_region_text_that_no_text_region_has():
    from bibr.pipeline.stages.ocr import _deduplicate_reference_regions
    from tests.reference_fixtures import BODY_TEXT, REFERENCE_LIST

    # The region opens with the end of a reference continued from the previous
    # page, which the page's text regions lack. The page also holds body text,
    # so the region is shorter than the text regions together.
    region_text = "\n".join(["Psychological Review, 94(2), 115-147.", *REFERENCE_LIST])
    page = [
        {
            "native_label": "text",
            "label": "text",
            "content": BODY_TEXT,
            "bbox_2d": [100, 100, 900, 200],
        },
        {
            "native_label": "reference",
            "label": "text",
            "content": region_text,
            "bbox_2d": [100, 220, 900, 900],
        },
        *(
            {
                "native_label": "text",
                "label": "text",
                "content": entry,
                "bbox_2d": [100, 260 + 50 * i, 900, 300 + 50 * i],
            }
            for i, entry in enumerate(REFERENCE_LIST)
        ),
    ]

    result = _deduplicate_reference_regions([page])

    assert [r["content"] for r in result[0] if r["native_label"] == "reference"] == [region_text]


# --- per-chunk OCR teardown heuristic (balanced keeps OCR across chunks) -----
# balanced mode reloaded OCR weights every chunk; with a cloud/remote LLM there
# is no GPU consumer for the freed VRAM, so OCR now stays resident across chunks
# (torn down once at aclose). Local-LLM and aggressive still tear down per chunk.


def _ocr_rm_for_teardown():
    rm = MagicMock()
    rm.ocr = MagicMock(recognize=AsyncMock(return_value="text"), loaded=True)
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    del rm.ocr.wait_for_server
    return rm


async def _run_one_chunk(rm, cfg):
    fs = FileState(path=Path("x.pdf"))
    fs.page_images = [MagicMock()]
    fs.page_indices = [0]
    fs.layout_results = [[]]
    with (
        patch(
            "bibr.pipeline.stages.ocr.ocr_page_regions",
            AsyncMock(return_value=[{"content": "hello"}]),
        ),
        patch(
            "bibr.pipeline.stages.ocr._postprocess_ocr_regions",
            side_effect=lambda x, *_args, **_kwargs: x,
        ),
    ):
        await OcrStage().run(_ctx([fs], resources=rm, config=cfg))


@pytest.mark.asyncio
async def test_balanced_cloud_keeps_ocr_loaded_across_chunk():
    rm = _ocr_rm_for_teardown()
    await _run_one_chunk(
        rm, RunConfig(ocr_backend="glm-llama", memory_mode="balanced", llm_backend="cloud")
    )
    rm.shutdown_ocr.assert_not_called()


@pytest.mark.asyncio
async def test_balanced_local_llm_unloads_ocr():
    rm = _ocr_rm_for_teardown()
    await _run_one_chunk(
        rm, RunConfig(ocr_backend="glm-llama", memory_mode="balanced", llm_backend="local")
    )
    rm.shutdown_ocr.assert_awaited_once()


@pytest.mark.asyncio
async def test_aggressive_unloads_ocr():
    rm = _ocr_rm_for_teardown()
    await _run_one_chunk(
        rm, RunConfig(ocr_backend="glm-llama", memory_mode="aggressive", llm_backend="cloud")
    )
    rm.shutdown_ocr.assert_awaited_once()


@pytest.mark.asyncio
async def test_keep_all_keeps_ocr_loaded():
    rm = _ocr_rm_for_teardown()
    await _run_one_chunk(
        rm, RunConfig(ocr_backend="glm-llama", memory_mode="keep_all", llm_backend="local")
    )
    rm.shutdown_ocr.assert_not_called()


def _automatic_fallback_client(prompt_log):
    client = MagicMock(loaded=True)

    async def recognize(_image, prompt):
        prompt_log.append(prompt)
        return "<fcel>A<nl>" if prompt == "Table Recognition:" else "plain text"

    client.recognize = AsyncMock(side_effect=recognize)
    client.wait_for_server = AsyncMock()
    client.shutdown = AsyncMock()
    return client


def _automatic_chunk_file(name):
    from PIL import Image

    fs = FileState(path=Path(name), file_hash=name)
    fs.page_images = [Image.new("RGB", (100, 100), "white")]
    fs.page_indices = [0]
    fs.layout_results = [
        [
            {
                "label": "text",
                "native_label": "text",
                "bbox_2d": [0, 0, 500, 500],
                "task_type": "text",
            },
            {
                "label": "table",
                "native_label": "table",
                "bbox_2d": [500, 0, 1000, 500],
                "task_type": "table",
            },
        ]
    ]
    return fs


class _AutomaticIdentityCaptureStage:
    name = "ocr"

    def __init__(self):
        self.captures = []

    async def run(self, ctx):
        from bibr.pipeline.stages.export import _build_engines

        await OcrStage().run(ctx)
        self.captures.append(
            {
                "identity": ctx.scratch["ocr_runtime_identity"],
                "profile": ctx.scratch["ocr_profile"],
                "provenance": _build_engines(ctx)[0],
                "regions": ctx.file_states[0].ocr_regions,
            }
        )


def _automatic_pipeline(resources, config, stage):
    from bibr.config import snapshot_settings
    from bibr.pipeline.pipeline import Pipeline

    return Pipeline(
        stages=[stage],
        resources=resources,
        config=config,
        settings=snapshot_settings(),
    )


def _assert_glm_chunk_captures(captures, cache_store):
    assert [capture["identity"].backend for capture in captures] == [
        "glm-llama",
        "glm-llama",
    ]
    assert [capture["profile"].name for capture in captures] == ["glm", "glm"]
    assert [capture["regions"][0][1].content for capture in captures] == [
        "<fcel>A<nl>",
        "<fcel>A<nl>",
    ]
    assert [capture["regions"][0][1].raw_content for capture in captures] == [
        "<fcel>A<nl>",
        "<fcel>A<nl>",
    ]
    assert [
        (
            capture["provenance"]["backend"],
            capture["provenance"]["model"],
            capture["provenance"]["profile"],
        )
        for capture in captures
    ] == [
        ("glm-llama", "THUDM/GLM-OCR", "glm"),
        ("glm-llama", "THUDM/GLM-OCR", "glm"),
    ]
    assert [call.args[2].profile for call in cache_store.call_args_list] == ["glm", "glm"]


@pytest.mark.asyncio
async def test_automatic_glm_fallback_identity_survives_two_retained_process_chunks(
    monkeypatch,
):
    from bibr.ocr.registry import OcrBackendCandidate
    from bibr.pipeline import ocr_cache
    from bibr.pipeline.resources import ResourceManager

    candidates = (
        OcrBackendCandidate("paddle-vllm", "paddle-ocr-vl-1.6", "paddle"),
        OcrBackendCandidate("glm-llama", "THUDM/GLM-OCR", "glm"),
    )
    prompts = []
    glm_client = _automatic_fallback_client(prompts)
    rm = ResourceManager(ocr_backend="paddle")
    stage = _AutomaticIdentityCaptureStage()
    pipeline = _automatic_pipeline(
        rm,
        RunConfig(ocr_backend="paddle", memory_mode="balanced", llm_backend="cloud"),
        stage,
    )
    requested_names = []

    def resolve(name, settings, **_):  # noqa: ARG001
        requested_names.append(name)
        return candidates

    monkeypatch.setattr("bibr.ocr.registry.resolve_backend_candidates", resolve)

    with (
        patch.object(
            rm,
            "_create_ocr_client_for",
            side_effect=[RuntimeError("Paddle unavailable"), glm_client],
        ) as create,
        patch.object(ocr_cache, "is_enabled", return_value=True),
        patch.object(ocr_cache, "load", return_value=None),
        patch.object(ocr_cache, "store") as cache_store,
    ):
        await pipeline.process_chunk([_automatic_chunk_file("first.pdf")])
        await pipeline.process_chunk([_automatic_chunk_file("second.pdf")])

    assert [call.args[0].backend for call in create.call_args_list] == [
        "paddle-vllm",
        "glm-llama",
    ]
    assert requested_names == ["paddle"]
    assert prompts == [
        "Text Recognition:",
        "Table Recognition:",
        "Text Recognition:",
        "Table Recognition:",
    ]
    _assert_glm_chunk_captures(stage.captures, cache_store)


@pytest.mark.asyncio
async def test_automatic_glm_fallback_restarts_chain_after_unloaded_process_chunk(
    monkeypatch,
):
    from bibr.ocr.registry import OcrBackendCandidate
    from bibr.pipeline import ocr_cache
    from bibr.pipeline.resources import ResourceManager

    candidates = (
        OcrBackendCandidate("paddle-vllm", "paddle-ocr-vl-1.6", "paddle"),
        OcrBackendCandidate("glm-llama", "THUDM/GLM-OCR", "glm"),
    )
    prompts = []
    first_glm = _automatic_fallback_client(prompts)
    second_glm = _automatic_fallback_client(prompts)
    rm = ResourceManager(ocr_backend="paddle")
    stage = _AutomaticIdentityCaptureStage()
    pipeline = _automatic_pipeline(
        rm,
        RunConfig(ocr_backend="paddle", memory_mode="aggressive", llm_backend="cloud"),
        stage,
    )
    requested_names = []

    def resolve(name, settings, **_):  # noqa: ARG001
        requested_names.append(name)
        if name == "paddle":
            return candidates
        return (OcrBackendCandidate("glm-llama", "THUDM/GLM-OCR", "glm"),)

    monkeypatch.setattr("bibr.ocr.registry.resolve_backend_candidates", resolve)

    with (
        patch.object(
            rm,
            "_create_ocr_client_for",
            side_effect=[
                RuntimeError("Paddle unavailable"),
                first_glm,
                RuntimeError("Paddle still unavailable"),
                second_glm,
            ],
        ) as create,
        patch.object(ocr_cache, "is_enabled", return_value=True),
        patch.object(ocr_cache, "load", return_value=None),
        patch.object(ocr_cache, "store") as cache_store,
    ):
        await pipeline.process_chunk([_automatic_chunk_file("first.pdf")])
        assert rm.ocr is None
        assert rm.ocr_runtime_identity is None
        await pipeline.process_chunk([_automatic_chunk_file("second.pdf")])

    assert [call.args[0].backend for call in create.call_args_list] == [
        "paddle-vllm",
        "glm-llama",
        "paddle-vllm",
        "glm-llama",
    ]
    assert requested_names == ["paddle", "paddle"]
    assert prompts == [
        "Text Recognition:",
        "Table Recognition:",
        "Text Recognition:",
        "Table Recognition:",
    ]
    first_glm.shutdown.assert_awaited_once()
    second_glm.shutdown.assert_awaited_once()
    _assert_glm_chunk_captures(stage.captures, cache_store)


@pytest.mark.asyncio
async def test_automatic_selector_refreshes_identity_when_retained_client_dies_between_chunks(
    monkeypatch,
):
    from bibr.ocr.registry import OcrBackendCandidate
    from bibr.pipeline import ocr_cache
    from bibr.pipeline.resources import ResourceManager

    candidates = (
        OcrBackendCandidate("paddle-vllm", "paddle-ocr-vl-1.6", "paddle"),
        OcrBackendCandidate("glm-llama", "THUDM/GLM-OCR", "glm"),
    )
    prompts = []
    first_glm = _automatic_fallback_client(prompts)
    replacement_paddle = _automatic_fallback_client(prompts)
    rm = ResourceManager(ocr_backend="paddle")
    stage = _AutomaticIdentityCaptureStage()
    pipeline = _automatic_pipeline(
        rm,
        RunConfig(ocr_backend="paddle", memory_mode="balanced", llm_backend="cloud"),
        stage,
    )
    requested_names = []

    def resolve(name, settings, **_):  # noqa: ARG001
        requested_names.append(name)
        return candidates

    monkeypatch.setattr("bibr.ocr.registry.resolve_backend_candidates", resolve)

    with (
        patch.object(
            rm,
            "_create_ocr_client_for",
            side_effect=[
                RuntimeError("Paddle unavailable"),
                first_glm,
                replacement_paddle,
            ],
        ) as create,
        patch.object(ocr_cache, "is_enabled", return_value=True),
        patch.object(ocr_cache, "load", return_value=None),
        patch.object(ocr_cache, "store") as cache_store,
    ):
        await pipeline.process_chunk([_automatic_chunk_file("first.pdf")])
        first_glm.loaded = False
        await pipeline.process_chunk([_automatic_chunk_file("second.pdf")])

    assert [call.args[0].backend for call in create.call_args_list] == [
        "paddle-vllm",
        "glm-llama",
        "paddle-vllm",
    ]
    assert requested_names == ["paddle", "paddle"]
    assert prompts == [
        "Text Recognition:",
        "Table Recognition:",
        # Chunk 2 runs on managed paddle-vllm, which schedules tables before
        # text (LPT ordering) while preserving reading order in the output.
        "Table Recognition:",
        "OCR:",
    ]
    assert [capture["identity"].backend for capture in stage.captures] == [
        "glm-llama",
        "paddle-vllm",
    ]
    assert [capture["profile"].name for capture in stage.captures] == ["glm", "paddle"]
    assert [capture["regions"][0][1].content for capture in stage.captures] == [
        "<fcel>A<nl>",
        "<table><tr><td>A</td></tr></table>",
    ]
    assert [capture["regions"][0][1].raw_content for capture in stage.captures] == [
        "<fcel>A<nl>",
        "<fcel>A<nl>",
    ]
    assert [
        (
            capture["provenance"]["backend"],
            capture["provenance"]["model"],
            capture["provenance"]["profile"],
        )
        for capture in stage.captures
    ] == [
        ("glm-llama", "THUDM/GLM-OCR", "glm"),
        ("paddle-vllm", "paddle-ocr-vl-1.6", "paddle"),
    ]
    assert [call.args[2].backend for call in cache_store.call_args_list] == [
        "glm-llama",
        "paddle-vllm",
    ]


# ---------------------------------------------------------------------------
# Corrupted-OCR retry: a region whose OCR text is riddled with control chars
# (the vllm-mlx --mllm NUL failure mode) is re-OCR'd once; the cleaner of the
# two results wins. STX soft-hyphen marks are deliberate GLM-OCR output and
# must not trigger a retry.
# ---------------------------------------------------------------------------


def _corruption_page():
    from PIL import Image

    img = Image.new("RGB", (100, 100), "white")
    regions = [{"label": "text", "bbox_2d": [0, 0, 500, 500], "task_type": "text"}]
    return img, regions


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("profile_name", "expected_prompt"),
    [("paddle", "OCR:"), ("glm", "Text Recognition:")],
)
async def test_ocr_page_regions_uses_resolved_profile_prompt(profile_name, expected_prompt):
    from bibr.ocr.profiles import GLM_PROFILE, PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    img, regions = _corruption_page()
    prompts: list[str] = []

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        prompts.append(prompt)
        return "result"

    profile = {"paddle": PADDLE_PROFILE, "glm": GLM_PROFILE}[profile_name]
    await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None, profile=profile)

    assert prompts == [expected_prompt]


@pytest.mark.asyncio
async def test_paddle_output_is_normalized_before_region_postprocessing():
    from PIL import Image

    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    img = Image.new("RGB", (100, 100), "white")
    regions = [
        {"label": "display_formula", "bbox_2d": [0, 0, 500, 500], "task_type": "formula"},
        {"label": "table", "bbox_2d": [500, 0, 1000, 500], "task_type": "table"},
    ]
    outputs = iter(["$$\nx^2\n$$", "<fcel>A<ecel>B<nl>"])

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return next(outputs)

    out = await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None, profile=PADDLE_PROFILE)

    assert out[0]["content"] == "x^2"
    assert out[0]["_raw_ocr_content"] == "$$\nx^2\n$$"
    assert out[1]["content"] == "<table><tr><td>A</td><td>B</td></tr></table>"
    assert out[1]["_raw_ocr_content"] == "<fcel>A<ecel>B<nl>"


@pytest.mark.asyncio
async def test_glm_output_keeps_complete_raw_ocr_content():
    from PIL import Image

    from bibr.ocr.profiles import GLM_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    img = Image.new("RGB", (100, 100), "white")
    regions = [
        {"label": "display_formula", "bbox_2d": [0, 0, 500, 500], "task_type": "formula"},
        {"label": "table", "bbox_2d": [500, 0, 1000, 500], "task_type": "table"},
    ]
    outputs = iter(["$$\nx^2\n$$", "<table><tr><td>A</td><td>B</td></tr></table>"])

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return next(outputs)

    out = await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None, profile=GLM_PROFILE)

    assert out[0]["content"] == out[0]["_raw_ocr_content"] == "$$\nx^2\n$$"
    assert out[1]["content"] == out[1]["_raw_ocr_content"]
    assert out[1]["_raw_ocr_content"] == "<table><tr><td>A</td><td>B</td></tr></table>"


@pytest.mark.asyncio
async def test_malformed_paddle_otsl_warns_but_keeps_canonical_content():
    from PIL import Image

    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    warnings: list[ProcessingWarning] = []
    img = Image.new("RGB", (100, 100), "white")
    regions = [{"label": "table", "bbox_2d": [0, 0, 500, 500], "task_type": "table"}]

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return "<lcel>orphan<nl>"

    out = await ocr_page_regions(
        img,
        regions,
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
        warning_sink=warnings.append,
    )

    assert out[0]["content"] == "<table><tr><td>orphan</td></tr></table>"
    assert warnings == [
        ProcessingWarning(
            WarningCode.OCR_TABLE_INCOMPLETE,
            "OCR table output incomplete (page 1, region 0, finish_reason=unknown, "
            "reasons: malformed_structure)",
        ),
        ProcessingWarning(
            WarningCode.OCR_TABLE_MALFORMED,
            "Malformed Paddle OTSL: left continuation has no left anchor (page 1, region 0)",
        ),
    ]


@pytest.mark.asyncio
async def test_length_finish_reason_is_retained_and_warned_with_region_context():
    from PIL import Image

    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    warnings: list[ProcessingWarning] = []
    img = Image.new("RGB", (100, 100), "white")
    regions = [{"label": "table", "bbox_2d": [0, 0, 500, 500], "task_type": "table"}]

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return OcrText("<fcel>partial<nl>", finish_reason="length")

    out = await ocr_page_regions(
        img,
        regions,
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
        warning_sink=warnings.append,
    )

    assert out[0]["_ocr_finish_reason"] == "length"
    assert warnings == [
        ProcessingWarning(
            WarningCode.OCR_TABLE_INCOMPLETE,
            "OCR table output incomplete (page 1, region 0, finish_reason=length, "
            "reasons: finish_reason_length)",
        )
    ]


@pytest.mark.asyncio
async def test_text_that_looped_to_the_limit_is_cut_at_the_loop():
    from PIL import Image

    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    warnings: list[ProcessingWarning] = []
    img = Image.new("RGB", (100, 100), "white")
    regions = [
        {"label": "reference_content", "bbox_2d": [0, 0, 500, 500], "task_type": "text"},
        {"label": "text", "bbox_2d": [0, 500, 500, 900], "task_type": "text"},
    ]
    read = "Smith, J. (2020). A study of things. Nature, 4(2), 123-130."
    looped = read + " https://doi.org/10.1038/s00001" + "0" * 900
    cut_short = "A long paragraph that the limit cut in the middle of a sent"

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        answer = looped if cropped.size[1] > 45 else cut_short
        return OcrText(answer, finish_reason="length")

    out = await ocr_page_regions(
        img,
        regions,
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
        warning_sink=warnings.append,
    )

    assert out[0]["content"] == read
    assert out[0]["_raw_ocr_content"] == looped
    assert out[0]["_ocr_finish_reason"] == "length"
    assert out[1]["content"] == cut_short
    assert warnings == [
        ProcessingWarning(
            WarningCode.OCR_OUTPUT_TRUNCATED,
            "OCR output repeated itself up to the generation limit; "
            f"{len(looped) - len(read)} repeated characters were removed "
            "(page 1, region 0, task text)",
        ),
        ProcessingWarning(
            WarningCode.OCR_OUTPUT_TRUNCATED,
            "OCR output truncated at the generation limit (page 1, region 1, task text)",
        ),
    ]


def _two_paragraph_page():
    """A white page with two dark text blocks and a white gap between them."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((20, 20, 380, 170), fill="black")
    draw.rectangle((20, 230, 380, 380), fill="black")
    return img


@pytest.mark.asyncio
async def test_a_looping_text_region_is_read_again_in_two_halves():
    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    warnings: list[ProcessingWarning] = []
    regions = [{"label": "reference_content", "bbox_2d": [0, 0, 1000, 1000], "task_type": "text"}]
    sizes: list[tuple[int, int]] = []

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        sizes.append(cropped.size)
        if len(sizes) == 1:
            return OcrText("1. Doe A. Title" + ". A" * 400, finish_reason="length")
        if len(sizes) == 2:
            return OcrText("1. Doe A, Roe B. Title. Journal. 2020.", finish_reason="stop")
        return OcrText("2. Poe C. Another title. Journal. 2021.", finish_reason="stop")

    out = await ocr_page_regions(
        _two_paragraph_page(),
        regions,
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
        warning_sink=warnings.append,
    )

    assert out[0]["content"] == (
        "1. Doe A, Roe B. Title. Journal. 2020.\n2. Poe C. Another title. Journal. 2021."
    )
    # The cut falls in the white gap between the two blocks.
    assert [height for _, height in sizes[1:]] == [sizes[1][1], 400 - sizes[1][1]]
    assert 170 < sizes[1][1] < 230
    # Nothing is missing, so there is nothing to warn about.
    assert warnings == []


@pytest.mark.asyncio
async def test_halves_that_loop_again_leave_the_first_answer_cut_at_its_loop():
    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    regions = [{"label": "reference_content", "bbox_2d": [0, 0, 1000, 1000], "task_type": "text"}]
    calls = 0

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        nonlocal calls
        calls += 1
        return OcrText("1. Doe A. Title" + ". A" * 400, finish_reason="length")

    out = await ocr_page_regions(
        _two_paragraph_page(), regions, 0, "f.pdf", ocr_fn, None, profile=PADDLE_PROFILE
    )

    assert calls == 2  # the first answer and the top half, which looped too
    assert out[0]["content"] == "1. Doe A. Title."


@pytest.mark.asyncio
async def test_empty_or_worse_half_rereads_do_not_replace_good_first_text():
    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    good = "The first paragraph of the paper has a good reading of its text. " * 3
    looped = good + "the risk of" + " the risk of" * 80
    regions = [{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "task_type": "text"}]

    for second_halves in (
        [("", "stop"), ("", "stop")],
        [("", "stop"), ("last line only.", "stop")],
    ):
        warnings: list[ProcessingWarning] = []
        answers = iter([(looped, "length"), *second_halves])

        async def ocr_fn(cropped, prompt, _answers=answers):  # noqa: ARG001
            text, finish = next(_answers)
            return OcrText(text, finish_reason=finish)

        out = await ocr_page_regions(
            _two_paragraph_page(),
            regions,
            0,
            "f.pdf",
            ocr_fn,
            None,
            profile=PADDLE_PROFILE,
            warning_sink=warnings.append,
        )

        assert out[0]["content"] == good.rstrip()
        assert any(w.code == WarningCode.OCR_OUTPUT_TRUNCATED for w in warnings)


@pytest.mark.asyncio
async def test_blank_corruption_retry_does_not_wipe_good_text():
    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    good_with_controls = "This paragraph has plenty of readable text\x00\x00and two NUL bytes."
    regions = [{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "task_type": "text"}]
    answers = iter(
        [OcrText(good_with_controls, finish_reason="stop"), OcrText("", finish_reason="stop")]
    )

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return next(answers)

    out = await ocr_page_regions(
        _two_paragraph_page(), regions, 0, "f.pdf", ocr_fn, None, profile=PADDLE_PROFILE
    )

    assert "plenty of readable text" in out[0]["content"]


@pytest.mark.asyncio
async def test_blank_second_half_reread_preserves_second_sentence():
    """A long matching first half plus a blank second half must not drop the conclusion."""
    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    first_sentence = (
        "The first paragraph contains a long passage explaining how a large cohort of "
        "children were followed for a full decade, comparing levels of income and quality "
        "of life across geographic regions and social strata."
    )
    second_sentence = "The risk of death was significantly reduced by treatment."
    looped = f"{first_sentence} {second_sentence}" + " the risk of" * 80
    regions = [{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "task_type": "text"}]
    warnings: list[ProcessingWarning] = []
    answers = iter(
        [
            OcrText(looped, finish_reason="length"),
            OcrText(first_sentence, finish_reason="stop"),
            OcrText("", finish_reason="stop"),
        ]
    )

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return next(answers)

    out = await ocr_page_regions(
        _two_paragraph_page(),
        regions,
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
        warning_sink=warnings.append,
    )

    assert second_sentence in out[0]["content"]
    assert any(w.code == WarningCode.OCR_OUTPUT_TRUNCATED for w in warnings)


@pytest.mark.asyncio
@pytest.mark.parametrize("blank_half", ["\x00", ".", "  \x00 .  "])
async def test_effectively_blank_second_half_preserves_second_sentence(blank_half):
    """A half with only control chars or punctuation must not drop the second sentence."""
    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    first_sentence = (
        "The first paragraph contains a long passage explaining how a large cohort of "
        "children were followed for a full decade, comparing levels of income and quality "
        "of life across geographic regions and social strata."
    )
    second_sentence = "The risk of death was significantly reduced by treatment."
    looped = f"{first_sentence} {second_sentence}" + " the risk of" * 80
    regions = [{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "task_type": "text"}]
    warnings: list[ProcessingWarning] = []
    answers = iter(
        [
            OcrText(looped, finish_reason="length"),
            OcrText(first_sentence, finish_reason="stop"),
            OcrText(blank_half, finish_reason="stop"),
        ]
    )

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return next(answers)

    out = await ocr_page_regions(
        _two_paragraph_page(),
        regions,
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
        warning_sink=warnings.append,
    )

    assert second_sentence in out[0]["content"]
    assert any(w.code == WarningCode.OCR_OUTPUT_TRUNCATED for w in warnings)


@pytest.mark.asyncio
async def test_early_loop_on_half_blank_crop_recovers_full_paragraph():
    """When the first pass looped early and the bottom half is blank paper, keep the full top half."""
    from PIL import Image, ImageDraw

    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    page = Image.new("RGB", (400, 400), "white")
    ImageDraw.Draw(page).rectangle((20, 20, 380, 170), fill="black")
    whole = (
        "The first paragraph explains how a large cohort of children was followed for a full "
        "decade, comparing levels of income and quality of life across regions."
    )
    answers = iter(
        [
            OcrText("The first paragraph explains" + " how a" * 200, finish_reason="length"),
            OcrText(whole, finish_reason="stop"),
            OcrText("", finish_reason="stop"),
        ]
    )

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return next(answers)

    out = await ocr_page_regions(
        page,
        [{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "task_type": "text"}],
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
    )

    assert out[0]["content"] == whole


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_finish", ["length", "stop"])
async def test_looping_corruption_retry_with_matching_prefix_preserves_first_pass(retry_finish):
    """Even when a looping retry shares >60% prefix with a non-looping first pass, reject it."""
    from PIL import Image

    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    first_sentence = (
        "The first paragraph contains a long passage explaining how a large cohort of "
        "children were followed for a full decade, comparing levels of income and quality "
        "of life across geographic regions and social strata."
    )
    second_sentence = "The risk of death was significantly reduced by treatment."
    corrupted = f"{first_sentence} {second_sentence}\x00\x00"
    looping_retry = first_sentence + " the risk of" * 80
    warnings: list[ProcessingWarning] = []
    answers = iter(
        [
            OcrText(corrupted, finish_reason="stop"),
            OcrText(looping_retry, finish_reason=retry_finish),
        ]
    )

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return next(answers)

    out = await ocr_page_regions(
        Image.new("RGB", (400, 400), "white"),
        [{"label": "text", "bbox_2d": [0, 0, 1000, 100], "task_type": "text"}],
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
        warning_sink=warnings.append,
    )

    assert second_sentence in out[0]["content"]
    assert "the risk of the risk of" not in out[0]["content"]
    assert not any(w.code == WarningCode.OCR_OUTPUT_TRUNCATED for w in warnings)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "readable", ["The", "The sample was drawn from three cities."], ids=["word", "sentence"]
)
async def test_complete_looping_retry_beats_mostly_corrupted_first_pass(readable):
    """When the first pass lost almost everything to control chars, a complete retry wins."""
    from PIL import Image, ImageDraw

    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    page = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(page)
    for y in range(20, 390, 24):
        draw.rectangle((20, y, 380, y + 12), fill="black")
    top = "The sample was drawn from three cities. We asked 1,200 people and 1,034 answered."
    bottom = "Those who did not answer were older on average. We weighted all analyses by age."
    answers = iter(
        [
            OcrText(readable + "\x00" * 40, finish_reason="stop"),
            OcrText(f"{top} {bottom}" + " the risk of" * 120, finish_reason="length"),
            OcrText(top, finish_reason="stop"),
            OcrText(bottom, finish_reason="stop"),
        ]
    )

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return next(answers)

    out = await ocr_page_regions(
        page,
        [{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "task_type": "text"}],
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
    )

    assert out[0]["content"].split() == f"{top} {bottom}".split()


@pytest.mark.asyncio
async def test_looping_corruption_retry_on_short_crop_preserves_first_pass():
    """A length-limited looping corruption retry must not replace readable first-pass text."""
    from PIL import Image

    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    good = (
        "The first paragraph contains a long passage explaining how a large cohort of "
        "children were followed for a full decade across regions."
    )
    corrupted = good + "\x00\x00"
    regions = [{"label": "text", "bbox_2d": [0, 0, 1000, 100], "task_type": "text"}]
    warnings: list[ProcessingWarning] = []
    answers = iter(
        [
            OcrText(corrupted, finish_reason="stop"),
            OcrText("0" * 300, finish_reason="length"),
        ]
    )

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return next(answers)

    out = await ocr_page_regions(
        Image.new("RGB", (400, 400), "white"),
        regions,
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
        warning_sink=warnings.append,
    )

    assert good in out[0]["content"]
    assert not any(w.code == WarningCode.OCR_OUTPUT_TRUNCATED for w in warnings)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task", "broken", "right", "needle"),
    [
        (
            "text",
            "The risk of bias\x00 was assessed\x00 by" + " the authors by" * 300,
            "The risk of bias was assessed by two authors, and a third settled disagreements.",
            "two authors",
        ),
        (
            "table",
            "<table><tr><td>Group\x00</td><td>N\x00</td></tr>"
            + "<tr><td>a</td><td>1</td></tr>" * 90,
            "<table><tr><td>Group</td><td>N</td></tr><tr><td>a</td><td>12</td></tr></table>",
            "12",
        ),
        (
            "formula",
            "x\x00 = a\x00 + b" + " + b" * 500,
            "x = a + b",
            "x = a + b",
        ),
    ],
)
async def test_clean_corruption_retry_beats_corrupted_loop(task, broken, right, needle):
    """When a corrupted first pass also loops, a clean shorter retry must win."""
    from PIL import Image

    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    answers = iter([OcrText(broken, finish_reason="length"), OcrText(right, finish_reason="stop")])

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return next(answers)

    out = await ocr_page_regions(
        Image.new("RGB", (400, 400), "white"),
        [{"label": task, "bbox_2d": [0, 0, 1000, 60], "task_type": task}],
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
    )

    assert "\x00" not in out[0]["content"]
    assert needle in out[0]["content"]


def test_oversized_decimal_strings_do_not_crash_otsl_or_ref_llm():
    import json

    from bibr.clients.ref_llm import FIELDS, validate_record
    from bibr.ocr.otsl import decode_otsl

    huge = "9" * 4400
    decoded = decode_otsl(f'<table><tr><td rowspan="{huge}" colspan="٢">x</td></tr></table>')
    assert "rowspan=" not in decoded.html
    assert 'colspan="2"' in decoded.html

    rec = dict.fromkeys(FIELDS)
    rec.update({"title": "Test", "first_page": "1", "last_page": huge})
    assert validate_record(json.dumps(rec), f"Test 1-{huge}") is not None
    rec_unicode = dict.fromkeys(FIELDS)
    rec_unicode.update({"title": "Test", "first_page": "٢٠", "last_page": "١٠"})
    assert validate_record(json.dumps(rec_unicode), "Test ٢٠-١٠") is None


@pytest.mark.asyncio
async def test_superscript_digits_in_looping_region_do_not_blank_region():
    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    text = "Authors: Smith J¹, Jones K², " + " ".join(str(i).translate(sup) for i in range(1, 60))
    regions = [{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "task_type": "text"}]
    warnings: list[ProcessingWarning] = []

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return OcrText(text, finish_reason="length")

    out = await ocr_page_regions(
        _two_paragraph_page(),
        regions,
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
        warning_sink=warnings.append,
    )

    assert out[0]["content"].startswith("Authors: Smith J")
    assert not any(w.code == WarningCode.OCR_REGION_FAILED for w in warnings)


@pytest.mark.asyncio
async def test_text_that_looped_but_stopped_by_itself_is_not_cut_here():
    from PIL import Image

    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    img = Image.new("RGB", (100, 100), "white")
    regions = [{"label": "text", "bbox_2d": [0, 0, 500, 500], "task_type": "text"}]
    answer = "Scores were 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return OcrText(answer, finish_reason="stop")

    out = await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None, profile=PADDLE_PROFILE)

    assert out[0]["content"] == answer


@pytest.mark.asyncio
async def test_stopped_incomplete_paddle_table_warns_before_tolerant_normalization():
    from PIL import Image

    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    warnings: list[ProcessingWarning] = []
    img = Image.new("RGB", (100, 100), "white")
    regions = [{"label": "table", "bbox_2d": [0, 0, 500, 500], "task_type": "table"}]

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return OcrText("<fcel>A<fcel>B", finish_reason="stop")

    out = await ocr_page_regions(
        img,
        regions,
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
        warning_sink=warnings.append,
    )

    assert out[0]["content"] == "<table><tr><td>A</td><td>B</td></tr></table>"
    assert out[0]["_raw_ocr_content"] == "<fcel>A<fcel>B"
    assert out[0]["_ocr_finish_reason"] == "stop"
    assert warnings == [
        ProcessingWarning(
            WarningCode.OCR_TABLE_INCOMPLETE,
            "OCR table output incomplete (page 1, region 0, finish_reason=stop, "
            "reasons: missing_terminal_nl)",
        )
    ]


@pytest.mark.asyncio
async def test_stopped_complete_paddle_table_retains_finish_reason_without_warning():
    from PIL import Image

    from bibr.ocr.backend import OcrText
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    warnings: list[ProcessingWarning] = []
    img = Image.new("RGB", (100, 100), "white")
    regions = [{"label": "table", "bbox_2d": [0, 0, 500, 500], "task_type": "table"}]

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return OcrText("<fcel>A<nl>", finish_reason="stop")

    out = await ocr_page_regions(
        img,
        regions,
        0,
        "f.pdf",
        ocr_fn,
        None,
        profile=PADDLE_PROFILE,
        warning_sink=warnings.append,
    )

    assert out[0]["_ocr_finish_reason"] == "stop"
    assert warnings == []


@pytest.mark.asyncio
async def test_stage_propagates_normalization_warnings_to_file_state():
    from PIL import Image

    fs = FileState(path=Path("table.pdf"))
    fs.page_images = [Image.new("RGB", (100, 100), "white")]
    fs.page_indices = [0]
    fs.layout_results = [[{"label": "table", "bbox_2d": [0, 0, 500, 500], "task_type": "table"}]]
    rm = MagicMock()
    rm.ocr = MagicMock(recognize=AsyncMock(return_value="<lcel>orphan<nl>"), loaded=True)
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    del rm.ocr.wait_for_server

    await OcrStage().run(_ctx([fs], resources=rm, config=RunConfig(ocr_profile="paddle")))

    assert fs.ocr_regions is not None
    assert fs.warnings == [
        ProcessingWarning(
            WarningCode.OCR_TABLE_INCOMPLETE,
            "OCR table output incomplete (page 1, region 0, finish_reason=unknown, "
            "reasons: malformed_structure)",
        ),
        ProcessingWarning(
            WarningCode.OCR_TABLE_MALFORMED,
            "Malformed Paddle OTSL: left continuation has no left anchor (page 1, region 0)",
        ),
    ]


@pytest.mark.asyncio
async def test_stage_uses_settings_backend_when_local_run_config_backend_is_none():
    """Library/default construction may defer the backend to owned settings."""
    rm = MagicMock()
    rm.ocr = MagicMock(recognize=AsyncMock(return_value=""), loaded=True)
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    del rm.ocr.wait_for_server
    ctx = _ctx([], resources=rm, config=RunConfig(ocr_backend=None))

    await OcrStage()._run(ctx)

    assert ctx.scratch["ocr_profile"].name == "paddle"


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["gemini", "openai", "anthropic"])
async def test_stage_uses_glm_compatibility_profile_for_cloud_ocr(backend):
    rm = MagicMock()
    rm.ocr = MagicMock(recognize=AsyncMock(return_value=""), loaded=True)
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    del rm.ocr.wait_for_server
    ctx = _ctx([], resources=rm, config=RunConfig(ocr_backend=backend))

    await OcrStage()._run(ctx)

    assert ctx.scratch["ocr_profile"].name == "glm"


@pytest.mark.asyncio
async def test_native_text_region_has_no_raw_ocr_diagnostic():
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    img, regions = _corruption_page()
    regions[0].update(content="native text", _native_text_used=True)

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        raise AssertionError("native text must bypass OCR")

    out = await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None, profile=PADDLE_PROFILE)

    assert out[0]["content"] == "native text"
    assert "_raw_ocr_content" not in out[0]


@pytest.mark.asyncio
async def test_pua_fallback_calls_ocr_once_and_preserves_all_variants():
    from PIL import Image

    from bibr.ocr.profiles import GLM_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    fixture = Path(__file__).parent.parent / "fixtures" / "native_text_pua.json"
    source = json.loads(fixture.read_text())
    clean, corrupt = source["regions"]
    regions = [
        {
            "label": clean["label"],
            "bbox_2d": clean["bbox_2d"],
            "content": clean["native_text"],
            "_native_text_used": True,
        },
        {
            "label": corrupt["label"],
            "bbox_2d": corrupt["bbox_2d"],
            "_native_text_candidate": corrupt["native_text"],
            "_native_text_rejection_reason": "private_use",
        },
    ]
    calls = 0

    async def ocr_fn(_cropped, _prompt):
        nonlocal calls
        calls += 1
        return corrupt["ocr_response"]

    out = await ocr_page_regions(
        Image.new("RGB", (1000, 1000)), regions, 2, "synthetic-pua.pdf", ocr_fn, profile=GLM_PROFILE
    )

    assert calls == 1
    assert out[0]["content"] == clean["native_text"]
    assert out[0]["_native_text_used"] is True
    assert "_raw_ocr_content" not in out[0]
    assert out[1]["content"] == corrupt["ocr_response"]
    assert out[1]["_raw_ocr_content"] == corrupt["ocr_response"]
    assert out[1]["_native_text_candidate"] == corrupt["native_text"]
    assert out[1]["_native_text_rejection_reason"] == "private_use"


def test_postprocess_does_not_merge_away_pua_fallback_provenance():
    from bibr.pipeline.stages.ocr import _postprocess_ocr_regions

    fallback = {
        "index": 1,
        "native_label": "text",
        "label": "text",
        "content": "dology recovered by OCR",
        "bbox_2d": [0, 10, 100, 20],
        "_raw_ocr_content": "dology recovered by OCR",
        "_native_text_candidate": "dology recovered by native ",
        "_native_text_rejection_reason": "private_use",
    }
    pages = [
        [
            {
                "index": 0,
                "native_label": "text",
                "label": "text",
                "content": "metho-",
                "bbox_2d": [0, 0, 100, 10],
            },
            fallback,
        ]
    ]

    out = _postprocess_ocr_regions(pages)

    assert len(out[0]) == 2
    assert out[0][1]["content"] == fallback["content"]
    assert out[0][1]["_native_text_candidate"] == fallback["_native_text_candidate"]
    assert out[0][1]["_native_text_rejection_reason"] == "private_use"


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        ("- b.moss@example.org", "* b.moss@example.org"),
        ("* b.moss@example.org (BM)", "* b.moss@example.org (BM)"),
        ("* The panel met twice.", "- The panel met twice."),
        ("\u2022 b.moss@example.org", "- b.moss@example.org"),
    ],
)
def test_the_star_of_a_contact_line_is_no_list_mark(read, expected):
    from bibr.pipeline.stages.ocr import _postprocess_ocr_regions

    box = {"index": 0, "native_label": "text", "label": "text", "bbox_2d": [0, 0, 100, 10]}
    assert _postprocess_ocr_regions([[{**box, "content": read}]])[0][0]["content"] == expected


def test_postprocess_does_not_blank_pua_reference_fallback_as_duplicate():
    from bibr.pipeline.stages.ocr import _postprocess_ocr_regions

    canonical = "Lau, Ernst (1927). A recovered reference with sufficient identifying detail."
    pages = [
        [
            {
                "index": 0,
                "native_label": "text",
                "label": "text",
                "content": canonical,
                "bbox_2d": [0, 0, 100, 10],
            },
            {
                "index": 1,
                "native_label": "reference",
                "label": "reference",
                "content": canonical,
                "bbox_2d": [0, 10, 100, 20],
                "_raw_ocr_content": canonical,
                "_native_text_candidate": canonical.replace("1927", ""),
                "_native_text_rejection_reason": "private_use",
            },
            {
                "index": 2,
                "native_label": "reference_content",
                "label": "reference_content",
                "content": "Another reference anchor.",
                "bbox_2d": [200, 10, 300, 20],
            },
        ]
    ]

    out = _postprocess_ocr_regions(pages)

    recovered = next(region for region in out[0] if region.get("_native_text_candidate"))
    assert recovered["content"] == canonical
    assert recovered["_raw_ocr_content"] == canonical


@pytest.mark.asyncio
async def test_inference_exception_does_not_attempt_a_second_backend_call():
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions

    img, regions = _corruption_page()
    calls = 0

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        nonlocal calls
        calls += 1
        raise RuntimeError("backend unavailable")

    out = await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None, profile=PADDLE_PROFILE)

    assert calls == 1
    assert out[0]["content"] == ""


@pytest.mark.asyncio
async def test_raised_numbers_reach_the_region_as_formatting():
    from bibr.ocr.profiles import PADDLE_PROFILE
    from bibr.pipeline.stages.ocr import _postprocess_ocr_regions, ocr_page_regions

    img, regions = _corruption_page()

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        return r"Ada Smith\(^{1,2}\) and Bo Vega\(^{2}\)"

    out = await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None, profile=PADDLE_PROFILE)
    region = _postprocess_ocr_regions([out])[0][0]

    assert region["content"] == "Ada Smith1,2 and Bo Vega2"
    assert region["_styled"] == "Ada Smith<sup>1,2</sup> and Bo Vega<sup>2</sup>"


@pytest.mark.asyncio
async def test_corrupt_ocr_region_retried_once():
    from bibr.pipeline.stages.ocr import ocr_page_regions

    img, regions = _corruption_page()
    calls: list[int] = []

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        calls.append(1)
        return "\x00Res\x00ults\x00" if len(calls) == 1 else "Results"

    out = await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None)
    assert len(calls) == 2
    assert out[0]["content"] == "Results"


@pytest.mark.asyncio
async def test_clean_ocr_region_not_retried():
    from bibr.pipeline.stages.ocr import ocr_page_regions

    img, regions = _corruption_page()
    calls: list[int] = []

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        calls.append(1)
        return "Results"

    out = await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None)
    assert len(calls) == 1
    assert out[0]["content"] == "Results"


@pytest.mark.asyncio
async def test_cancelled_ocr_region_propagates():
    from bibr.pipeline.stages.ocr import ocr_page_regions

    img, regions = _corruption_page()

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None)


@pytest.mark.asyncio
async def test_stx_soft_hyphen_marks_do_not_trigger_retry():
    from bibr.pipeline.stages.ocr import ocr_page_regions

    img, regions = _corruption_page()
    calls: list[int] = []

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        calls.append(1)
        return "off\x02line and cross\x02national text"

    await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_retry_keeps_original_when_retry_is_worse():
    from bibr.pipeline.stages.ocr import ocr_page_regions

    img, regions = _corruption_page()
    calls: list[int] = []

    async def ocr_fn(cropped, prompt):  # noqa: ARG001
        calls.append(1)
        if len(calls) == 1:
            return "\x00Res\x00ults\x00"
        return "\x00\x00\x00\x00\x00garbage\x00"

    out = await ocr_page_regions(img, regions, 0, "f.pdf", ocr_fn, None)
    assert len(calls) == 2
    assert out[0]["content"] == "\x00Res\x00ults\x00"


def _limit_settings(*, server_wide: int, per_file: int, user_set: tuple[str, ...] = ()):
    return SimpleNamespace(
        ocr=SimpleNamespace(
            max_concurrent_regions=server_wide,
            concurrent_regions_per_file=per_file,
            user_set_concurrency=frozenset(user_set),
        )
    )


def test_managed_batching_server_uses_the_server_wide_region_cap():
    """paddle-vllm is a continuous-batching server bibr owns: holding the
    client at the per-file anti-starvation cap leaves it under-subscribed
    (its vLLM admits --max-num-seqs 12 against a client cap of 6)."""
    settings = _limit_settings(server_wide=16, per_file=6)
    assert _local_region_limit(settings, "paddle-vllm") == 16


def test_serialized_engines_keep_the_per_file_region_cap():
    """MLX prefill serializes on the device, so it must not inherit the batching cap."""
    settings = _limit_settings(server_wide=16, per_file=6)
    assert _local_region_limit(settings, "paddle-rapid-mlx") == 6


def test_llama_cpp_gets_one_region_at_a_time():
    """bibr starts llama.cpp with one slot. Regions sent beside the one being
    read only wait in its queue, against the read timeout: on a CPU 16 at once
    lost 7 of the 72 regions of a six-page scan."""
    settings = _limit_settings(server_wide=64, per_file=16)
    assert _local_region_limit(settings, "glm-llama") == 1


@pytest.mark.parametrize(
    ("server_wide", "per_file", "user_set", "expected"),
    [
        (64, 4, ("concurrent_regions_per_file",), 4),
        (3, 16, ("max_concurrent_regions",), 3),
        (2, 6, ("max_concurrent_regions", "concurrent_regions_per_file"), 2),
    ],
)
def test_llama_cpp_keeps_a_region_limit_the_user_set(server_wide, per_file, user_set, expected):
    """With more slots (``--parallel`` in OCR_LLAMA_CPP_EXTRA_ARGS) the user's number holds."""
    settings = _limit_settings(server_wide=server_wide, per_file=per_file, user_set=user_set)
    assert _local_region_limit(settings, "glm-llama") == expected


def test_the_default_settings_give_llama_cpp_one_region_at_a_time(monkeypatch):
    """The limit is read from the run's settings: the client's own clamp works on a copy."""
    from bibr.config import GlobalSettings

    monkeypatch.delenv("OCR_MAX_CONCURRENT_REGIONS", raising=False)
    monkeypatch.delenv("OCR_CONCURRENT_REGIONS_PER_FILE", raising=False)
    assert _local_region_limit(GlobalSettings(), "glm-llama") == 1


def test_server_wide_cap_binds_the_per_file_cap():
    """OCR_MAX_CONCURRENT_REGIONS is documented as the server-wide ceiling;
    the sequential-file path used to ignore it entirely."""
    settings = _limit_settings(server_wide=2, per_file=6)
    assert _local_region_limit(settings, "paddle-rapid-mlx") == 2


def test_region_limit_never_drops_below_one():
    settings = _limit_settings(server_wide=0, per_file=0)
    assert _local_region_limit(settings, "paddle-vllm") == 1
    assert _local_region_limit(settings, "glm-llama") == 1


def test_apple_silicon_autotune_still_serializes_regions():
    """compute_ocr_concurrency pins both knobs to 1 on Apple Silicon; the
    batching branch must not resurrect concurrency there."""
    settings = _limit_settings(server_wide=1, per_file=1)
    assert _local_region_limit(settings, "paddle-rapid-mlx") == 1
    assert _local_region_limit(settings, "paddle-vllm") == 1


def test_managed_batching_backend_is_not_classified_remote():
    """It stays on the sequential-file path — only its region cap changes —
    so page-image RAM is still bounded to one file."""
    assert "paddle-vllm" in CONCURRENT_MANAGED_OCR_BACKENDS
    assert "paddle-vllm" not in REMOTE_OCR_BACKENDS
    assert not _is_remote_ocr(RunConfig(ocr_backend="paddle-vllm"))


@pytest.mark.asyncio
async def test_region_cap_follows_resolved_runtime_not_requested_backend():
    """OCR_BACKEND=paddle is a selector, not a runtime. The cap must be sized
    against the candidate that actually started."""
    from bibr.ocr.profiles import OcrRuntimeIdentity

    fs = FileState(path=Path("x.pdf"))
    fs.page_images = [MagicMock()]
    fs.page_indices = [0]
    fs.layout_results = [[]]
    rm = MagicMock()
    rm.ocr = MagicMock(recognize=AsyncMock(return_value="text"), loaded=True)
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    del rm.ocr.wait_for_server

    ctx = _ctx([fs], resources=rm, config=RunConfig(ocr_backend="paddle"))
    ctx.scratch["ocr_runtime_identity"] = OcrRuntimeIdentity(
        backend="paddle-vllm",
        model="paddle-ocr-vl-1.6",
        profile="paddle",
        normalizer_version="paddle-canonical-v1",
    )

    with (
        patch(
            "bibr.pipeline.stages.ocr.ocr_page_regions",
            AsyncMock(return_value=[{"content": "hello"}]),
        ),
        patch(
            "bibr.pipeline.stages.ocr._postprocess_ocr_regions",
            side_effect=lambda x, *_args, **_kwargs: x,
        ),
        patch(
            "bibr.pipeline.stages.ocr._local_region_limit",
            side_effect=_local_region_limit,
        ) as limit,
    ):
        await OcrStage().run(ctx)

    assert fs.error is None
    assert limit.call_args.args[1] == "paddle-vllm"


@pytest.mark.asyncio
async def test_priority_semaphore_lpt_order_and_cancellation():
    """Waiting tasks acquire permits largest-table-first and never leak on cancel."""
    from bibr.pipeline.stages.ocr import _ocr_task_priority, _PrioritySemaphore

    sem = _PrioritySemaphore(1)
    order: list[str] = []

    async with sem:

        async def _worker(name: str, task_type: str, bbox: list[float]):
            async with sem.prioritize(_ocr_task_priority(task_type, bbox)):
                order.append(name)

        t_formula = asyncio.create_task(_worker("formula", "formula", [0, 0, 500, 100]))
        t_small_tbl = asyncio.create_task(_worker("small_tbl", "table", [0, 0, 200, 200]))
        t_big_tbl = asyncio.create_task(_worker("big_tbl", "table", [0, 0, 800, 800]))
        t_cancel = asyncio.create_task(_worker("cancelled_tbl", "table", [0, 0, 900, 900]))
        await asyncio.sleep(0)
        t_cancel.cancel()
        await asyncio.sleep(0)

    await asyncio.gather(t_formula, t_small_tbl, t_big_tbl)
    assert order == ["big_tbl", "small_tbl", "formula"]
    # Direct handoff must return permit count cleanly to 1.
    async with sem:
        assert sem._value == 0
    assert sem._value == 1


@pytest.mark.asyncio
async def test_managed_paddle_vllm_pools_regions_across_files_in_window():
    """In a multi-file managed paddle-vllm window, files overlap their OCR calls."""
    from PIL import Image

    from bibr.ocr.profiles import OcrRuntimeIdentity

    def _mk_fs(name: str) -> FileState:
        fs = FileState(path=Path(name))
        fs.page_images = [Image.new("RGB", (64, 64), color=(255, 255, 255))]
        fs.page_indices = [0]
        fs.layout_results = [
            [{"task_type": "table", "label": "table", "bbox_2d": [10, 10, 900, 900]}]
        ]
        return fs

    files = [_mk_fs("a.pdf"), _mk_fs("b.pdf"), _mk_fs("c.pdf")]
    in_flight = 0
    peak_in_flight = 0
    barrier = asyncio.Event()

    async def slow_recognize(_img, _prompt):
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        if in_flight >= 3:
            barrier.set()
        await asyncio.wait_for(barrier.wait(), timeout=2.0)
        in_flight -= 1
        return "<table><tr><td>ok</td></tr></table>"

    rm = MagicMock()
    rm.ocr = MagicMock(recognize=slow_recognize, loaded=True)
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    del rm.ocr.wait_for_server

    ctx = _ctx(files, resources=rm, config=RunConfig(ocr_backend="paddle-vllm"))
    # Apple Silicon auto-tunes max_concurrent_regions to 1; pin >3 to test multi-file pooling.
    ctx.settings.ocr.max_concurrent_regions = 6
    ctx.scratch["ocr_runtime_identity"] = OcrRuntimeIdentity(
        backend="paddle-vllm",
        model="paddle-ocr-vl-1.8",
        profile="paddle",
        normalizer_version="paddle-canonical-v1",
    )

    await OcrStage().run(ctx)

    assert peak_in_flight == 3
    assert all(fs.error is None and fs.ocr_regions is not None for fs in files)


@pytest.mark.asyncio
async def test_lazy_crop_render_feeds_high_dpi_crops_into_ocr_stage():
    """When LayoutStage ran at 100 DPI, OcrStage renders high-DPI crops from pdf_bytes."""
    from PIL import Image

    from bibr.ocr.profiles import OcrRuntimeIdentity

    pdf_bytes = Path("tests/fixtures/native_text_sample.pdf").read_bytes()
    fs = FileState(path=Path("sample.pdf"), pdf_bytes=pdf_bytes)
    fs.layout_render_dpi = 100
    fs.page_images = [Image.new("RGB", (827, 1170), color=(255, 255, 255))]
    fs.page_indices = [0]
    fs.layout_results = [
        [{"task_type": "table", "label": "table", "bbox_2d": [100, 100, 600, 400]}]
    ]

    seen_sizes: list[tuple[int, int]] = []

    async def capture_recognize(img, _prompt):
        seen_sizes.append(img.size)
        return "ok"

    rm = MagicMock()
    rm.ocr = MagicMock(recognize=capture_recognize, loaded=True)
    rm.shutdown_ocr = AsyncMock(return_value=None)
    rm.await_ocr = AsyncMock(return_value=None)
    del rm.ocr.wait_for_server

    ctx = _ctx([fs], resources=rm, config=RunConfig(ocr_backend="paddle-vllm"))
    ctx.scratch["ocr_runtime_identity"] = OcrRuntimeIdentity(
        backend="paddle-vllm",
        model="paddle-ocr-vl-1.8",
        profile="paddle",
        normalizer_version="paddle-canonical-v1",
    )

    await OcrStage().run(ctx)

    assert fs.error is None
    assert len(seen_sizes) == 1
    # At 100 DPI, 50% width of 827px would be ~413px; at 200 DPI it must be ~820px+.
    assert seen_sizes[0][0] > 700
