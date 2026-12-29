"""With an OCR model, a PDF's captions still come from its text layer.

The model sees only what is inside a layout box, and the box of a caption often
leaves its label out. Every PDF here is hand-built and the layouts are synthetic.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from bibr.config import Settings
from bibr.ocr import pdfium_pool, text_layer
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.stages.native_text import NativeTextStage
from bibr.pipeline.stages.ocr import _backend_region_count
from bibr.pipeline.state import FileState
from tests.document._pdfs import PAGE_H, PAGE_W, PageSpec, build_pdf, text

_PROSE = [
    "We measured the reading speed of the participants in the two groups and",
    "found that the effect of the training was larger than in the earlier work.",
    "The results show that the method is robust to the choice of the stimuli,",
]


def _region(label: str, x0: float, y0: float, x1: float, y1: float, task: str = "text") -> dict:
    """A layout region from PDF points (y up), in the 0..1000 layout space (y down)."""
    box = [x0 / PAGE_W, (PAGE_H - y1) / PAGE_H, x1 / PAGE_W, (PAGE_H - y0) / PAGE_H]
    return {"label": label, "task_type": task, "bbox_2d": [c * 1000 for c in box], "content": ""}


def _page(caption: bytes, prose: list[str] = _PROSE) -> bytes:
    lines = b"".join(text(line, 72, 700 - 14 * k) for k, line in enumerate(prose))
    return build_pdf([PageSpec(lines + caption)])


def _prose_region() -> dict:
    return _region("text", 60, 666, 560, 714)


def _state(regions: list[dict], pdf: bytes = b"") -> FileState:
    fs = FileState(path=Path("paper.pdf"), pdf_bytes=pdf)
    fs.layout_results = [deepcopy(regions)]
    return fs


async def _regions(pdf: bytes, layout: list[dict]) -> list[dict]:
    """The regions of a one-page PDF that go on to the OCR model."""
    fs = _state(layout, pdf)
    ctx = PipelineContext(
        file_states=[fs], progress=NullProgress(), resources=MagicMock(), config=RunConfig()
    )
    await NativeTextStage().run(ctx)
    return fs.layout_results[0]


@pytest.fixture(params=["this process", "worker"], autouse=True)
def _reader(request, monkeypatch):
    """Read the PDF in this process, or as a worker of the PDFium pool does."""

    async def inspect_in_pool(pdf_bytes, layout, *, inspect_kwargs, text_layer_cfg):
        return pdfium_pool._worker_inspect_pdf(pdf_bytes, layout, inspect_kwargs, text_layer_cfg)

    monkeypatch.setattr(pdfium_pool, "pdfium_pool_active", lambda: request.param == "worker")
    monkeypatch.setattr(pdfium_pool, "inspect_pdf_in_pool", inspect_in_pool)
    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)
    monkeypatch.setattr(Settings.pipeline, "document_layer", False)


_FIGURE = text("FIGURE 1", 72, 440) + text("Reading speed in the two groups.", 72, 426)


async def test_a_caption_keeps_the_label_over_its_box():
    figure = _region("image", 60, 460, 400, 640, "skip")
    caption = _region("figure_title", 60, 420, 400, 437)

    regions = await _regions(_page(_FIGURE), [_prose_region(), figure, caption])

    assert regions[2]["content"] == "FIGURE 1\r\nReading speed in the two groups."
    assert regions[2]["_native_text_used"] is True


async def test_a_label_in_a_box_of_its_own_is_read():
    label = _region("vision_footnote", 60, 436, 400, 450)
    caption = _region("figure_title", 60, 420, 400, 435)

    regions = await _regions(_page(_FIGURE), [_prose_region(), label, caption])

    assert [r["content"] for r in regions[1:]] == ["FIGURE 1", "Reading speed in the two groups."]


async def test_a_caption_without_a_box_is_read():
    figure = _region("image", 60, 460, 400, 640, "skip")

    regions = await _regions(_page(_FIGURE), [_prose_region(), figure])

    assert [r["label"] for r in regions] == ["text", "image", "figure_title"]
    assert regions[2]["content"] == "FIGURE 1\r\nReading speed in the two groups."


async def test_tables_and_formulas_are_left_to_the_model():
    page = text("Table 1. Groups.", 72, 500) + text("Group", 72, 480) + text("12", 200, 480)
    layout = [
        _prose_region(),
        _region("table_title", 60, 496, 400, 512),
        _region("table", 60, 470, 400, 492, "table"),
        _region("display_formula", 60, 400, 400, 420, "formula"),
    ]

    regions = await _regions(_page(page + text("x = 2y + 1", 72, 406)), layout)

    assert [r["content"] for r in regions[1:]] == ["Table 1. Groups.", "", ""]
    assert [r.get("_native_text_used") for r in regions] == [True, True, None, None]


@pytest.mark.parametrize(
    ("caption", "cells", "left_to_the_model"),
    [
        (_FIGURE, b"", False),
        (text("Table 1", 72, 440) + text("Reading speed in the two groups.", 72, 426), b"", True),
        (_FIGURE, text("Group A 21.4 (3.2)", 72, 600) + text("Group B 24.9", 72, 580), True),
    ],
    ids=["an image over a figure caption", "an image over a table caption", "a table with text"],
)
async def test_the_picture_of_a_figure_is_no_table(caption, cells, left_to_the_model):
    layout = [
        _prose_region(),
        _region("table", 60, 460, 400, 640, "table"),
        _region("figure_title", 60, 420, 400, 450),
    ]

    regions = await _regions(_page(caption + cells), layout)

    assert regions[1]["content"] == ""
    assert (_backend_region_count([_state(regions)]) == 1) is left_to_the_model


async def test_a_label_in_pieces_is_left_to_the_model():
    label = _region("figure_title", 60, 436, 400, 450)
    caption = _region("figure_title", 60, 420, 400, 435)
    page = text("T", 72, 440) + text("able 1", 200, 440) + text(_PROSE[0], 72, 426)

    regions = await _regions(_page(page), [_prose_region(), label, caption])

    assert [r["content"] for r in regions[1:]] == ["", _PROSE[0]]


async def test_a_list_of_abbreviations_is_no_table():
    page = (
        text("Abbreviations", 72, 500) + text("CT", 72, 480) + text("Computed tomography", 160, 480)
    )
    table = _region("table", 60, 474, 400, 494, "table")

    regions = await _regions(_page(page), [_prose_region(), table])

    assert [(r["label"], r["content"]) for r in regions[1:]] == [
        ("paragraph_title", "Abbreviations"),
        ("text", "CT Computed tomography"),
    ]


@pytest.mark.parametrize("glyph", ["\x03", "\ue0a1"], ids=["no character", "private use"])
async def test_a_caption_with_a_glyph_of_unknown_meaning_is_left_to_the_model(monkeypatch, glyph):
    caption = _region("figure_title", 60, 420, 400, 450)
    printed = f"FIGURE 1. The e{glyph}ect of the training in the two groups."
    monkeypatch.setattr(text_layer, "_read_text", lambda page, box: printed)

    regions = await _regions(_page(_FIGURE), [_prose_region(), caption])

    assert regions[1]["content"] == ""
    assert not regions[1].get("_native_text_used")


async def test_a_page_with_a_broken_font_is_left_to_the_model():
    broken = [line.translate({c: c + 3 for c in range(97, 120)}) for line in _PROSE * 2]
    caption = _region("figure_title", 60, 420, 400, 437)
    prose = _region("text", 60, 620, 560, 714)

    regions = await _regions(_page(_FIGURE, broken), [prose, caption])

    assert regions[1]["content"] == ""
    assert regions[1]["bbox_2d"] == caption["bbox_2d"]


async def test_captions_are_left_to_the_model_with_the_text_layer_off(monkeypatch):
    monkeypatch.setattr(Settings.ocr, "native_text_enabled", False)
    caption = _region("figure_title", 60, 420, 400, 437)

    regions = await _regions(_page(_FIGURE), [_prose_region(), caption])

    assert [r["content"] for r in regions] == ["", ""]
