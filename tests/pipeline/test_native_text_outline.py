"""NativeTextStage — PDF-outline (bookmarks) harvest wiring.

The outline harvest is dark by default: only when
``Settings.pipeline.outline_headings`` is on does the stage request the PDF
outline from ``inspect_pdf`` and stash it on ``FileState.pdf_outline`` for
the parser.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from bibr.config import Settings
from bibr.input.pdf_outline import OutlineItem
from bibr.ocr.pdf_inspection import PdfInspection
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.stages.native_text import NativeTextStage
from bibr.pipeline.state import FileState


def _ctx(file_states):
    return PipelineContext(
        file_states=file_states,
        progress=NullProgress(),
        resources=MagicMock(),
        config=RunConfig(),
    )


def _fs():
    fs = FileState(path=Path("a.pdf"))
    fs.pdf_bytes = b"%PDF-1.4"
    fs.layout_results = [[{"label": "text", "task_type": "text", "content": ""}]]
    return fs


@pytest.mark.asyncio
async def test_outline_not_harvested_when_flag_off(monkeypatch):
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)
    monkeypatch.setattr(Settings.pipeline, "outline_headings", False)
    seen: dict = {}

    def fake_inspect(_pdf_bytes, layout_results, **kwargs):
        seen.update(kwargs)
        assert kwargs["include_outline"] is False
        return PdfInspection((), layout_results, {}, [], [])

    monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)

    fs = _fs()
    await NativeTextStage().run(_ctx([fs]))

    assert seen["include_outline"] is False
    assert fs.pdf_outline is None
    assert fs.error is None


@pytest.mark.asyncio
async def test_outline_harvested_when_flag_on(monkeypatch):
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)
    monkeypatch.setattr(Settings.pipeline, "outline_headings", True)
    items = [OutlineItem(title="Introduction", level=0, page_no=1)]
    seen: dict = {}

    def fake_inspect(_pdf_bytes, layout_results, **kwargs):
        seen.update(kwargs)
        return PdfInspection((), layout_results, {}, items, [])

    monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)

    fs = _fs()
    await NativeTextStage().run(_ctx([fs]))

    assert seen["include_outline"] is True
    assert fs.pdf_outline == items
    assert fs.error is None


@pytest.mark.asyncio
async def test_empty_outline_stored_as_none(monkeypatch):
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)
    monkeypatch.setattr(Settings.pipeline, "outline_headings", True)

    monkeypatch.setattr(
        stage_mod,
        "inspect_pdf",
        lambda _pdf_bytes, layout_results, **_kwargs: PdfInspection((), layout_results, {}, [], []),
    )

    fs = _fs()
    await NativeTextStage().run(_ctx([fs]))

    # An outline-less PDF yields [] -> normalized to None (feature stays inert).
    assert fs.pdf_outline is None
