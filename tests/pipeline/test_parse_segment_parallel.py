"""ParseSegmentStage concurrency tests."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.stages.parse_segment import ParseSegmentStage
from bibr.pipeline.state import FileState


def _make_fs() -> FileState:
    fs = FileState(path=Path("/tmp/test.pdf"))
    fs.ocr_regions = [[{"label": "text", "content": "hello", "bbox_2d": [0, 0, 1, 1]}]]
    return fs


def _make_ctx(file_states):
    rm = MagicMock()
    rm.ensure_front_role.return_value = None
    rm.ensure_front_tagger.return_value = None
    rm.ensure_segmenter = MagicMock()
    rm.unload_segmenter = MagicMock()
    rm.segmenter.segment_batch = AsyncMock(return_value=[])
    from bibr.pipeline.progress import NullProgress

    progress = NullProgress()
    return PipelineContext(
        file_states=file_states,
        progress=progress,
        resources=rm,
        config=RunConfig(memory_mode="balanced"),
    )


@pytest.mark.asyncio
async def test_parse_runs_concurrently_across_files(monkeypatch):
    """Each worker must enter the parser before any of them can finish."""
    files = [_make_fs() for _ in range(5)]
    ctx = _make_ctx(files)
    # A serial implementation breaks the barrier. A slow runner or unrelated
    # work elsewhere in the stage does not change the overlap being measured.
    overlap = threading.Barrier(len(files), timeout=10)

    def parse_fn(ocr_regions, *, settings, first_page_index=0):  # noqa: ARG001
        overlap.wait()
        return MagicMock(assembler=[]), MagicMock()

    monkeypatch.setattr("bibr.pipeline.stages.parse_segment._parse_pdf", parse_fn)
    await ParseSegmentStage().run(ctx)

    assert not overlap.broken
    assert all(fs.error is None and fs.contents is not None for fs in files)


@pytest.mark.asyncio
async def test_parse_isolates_per_file_errors(monkeypatch):
    """One file's parse failure must not abort other files."""
    good = _make_fs()
    bad = _make_fs()
    ctx = _make_ctx([good, bad])

    def parse_fn(ocr_regions, *, settings, first_page_index=0):  # noqa: ARG001
        if ocr_regions is bad.ocr_regions:
            raise RuntimeError("simulated parse failure")
        parser = MagicMock()
        parser._deferred_texts = []
        parser.create_content_sections = MagicMock()
        return parser, MagicMock()

    monkeypatch.setattr("bibr.pipeline.stages.parse_segment._parse_pdf", parse_fn)

    await ParseSegmentStage().run(ctx)

    assert good.error is None
    assert bad.error is not None
    assert bad.error_code == "parse_failed"


@pytest.mark.asyncio
async def test_a_failed_parse_cancels_the_work_started_beside_it(monkeypatch):
    """The front-role pass running beside a parse that raises is cancelled, not orphaned."""
    fs = _make_fs()
    ctx = _make_ctx([fs])
    roles_started = threading.Event()
    outcome: list[str] = []

    def parse_fn(ocr_regions, *, settings, first_page_index=0):  # noqa: ARG001
        assert roles_started.wait(5)
        raise RuntimeError("simulated parse failure")

    async def roles(*_args, **_kwargs):
        roles_started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            outcome.append("cancelled")
            raise
        outcome.append("finished")

    monkeypatch.setattr("bibr.pipeline.stages.parse_segment._parse_pdf", parse_fn)
    monkeypatch.setattr("bibr.pipeline.stages.parse_segment._predict_front_roles", roles)
    monkeypatch.setattr(
        "bibr.pipeline.stages.parse_segment._tag_front_matter", AsyncMock(return_value=None)
    )

    await ParseSegmentStage().run(ctx)

    assert fs.error_code == "parse_failed"
    assert outcome == ["cancelled"]


@pytest.mark.asyncio
async def test_immediate_parse_failure_does_not_create_unowned_coroutines(monkeypatch):
    """The parse can fail before the side task gets its first event-loop turn."""
    fs = _make_fs()
    roles = AsyncMock()
    tagger = AsyncMock()

    async def fail_immediately(*args, **kwargs):
        raise RuntimeError("parse failed before scheduling the side task")

    monkeypatch.setattr(asyncio, "to_thread", fail_immediately)
    monkeypatch.setattr("bibr.pipeline.stages.parse_segment._predict_front_roles", roles)
    monkeypatch.setattr("bibr.pipeline.stages.parse_segment._tag_front_matter", tagger)

    await ParseSegmentStage().run(_make_ctx([fs]))

    assert fs.error_code == "parse_failed"
    roles.assert_not_called()
    tagger.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("rules", [True, False])
async def test_the_tagger_reads_a_line_where_only_a_gap_parts_two_names(monkeypatch, rules):
    """The tagger's input alone gets the "|", and only in a run with the local rules."""
    from bibr.config import GlobalSettings

    fs = _make_fs()
    fs.ocr_regions[0][0]["content"] = "Ada Berg Carl Dahl"
    fs.native_metadata = {"_gap_rows": [("Ada Berg", "Carl Dahl")]}
    ctx = _make_ctx([fs])
    ctx.settings = GlobalSettings(FRONT_TAGGER_RULES=rules)
    tagger, roles = AsyncMock(return_value=None), AsyncMock(return_value=None)
    monkeypatch.setattr("bibr.pipeline.stages.parse_segment._tag_front_matter", tagger)
    monkeypatch.setattr("bibr.pipeline.stages.parse_segment._predict_front_roles", roles)

    await ParseSegmentStage().run(ctx)

    read = [region.text for region in tagger.call_args.kwargs["front_regions"]]
    assert read == ["Ada Berg | Carl Dahl" if rules else "Ada Berg Carl Dahl"]
    assert [region.text for region in roles.call_args.kwargs["front_regions"]] == [
        "Ada Berg Carl Dahl"
    ]
    assert fs.ocr_regions[0][0]["content"] == "Ada Berg Carl Dahl"
