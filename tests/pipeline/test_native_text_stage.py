"""NativeTextStage — consolidated PDF inspection & native-text pre-fill.

Tests patch ``inspect_pdf`` (or run the real PDFium path against synthetic/
fixture PDFs) to verify:

* feature-flag gating for native-text fill, metadata, outline, and ref geometry
* skipping files without ``layout_results`` / ``pdf_bytes`` or already errored
* propagating ``inspect_pdf`` outputs onto ``FileState``
* clearing partial fills on helper failure without setting ``fs.error``
* running synchronous PDFium inspection off the event loop
"""

import asyncio
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from bibr.config import Settings
from bibr.ocr.pdf_inspection import PdfInspection, PdfPageInspection
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.stages.native_text import NativeTextStage
from bibr.pipeline.state import FileState


def _ctx(file_states, config=None):
    return PipelineContext(
        file_states=file_states,
        progress=NullProgress(),
        resources=MagicMock(),
        config=config or RunConfig(),
    )


def test_stage_name():
    assert NativeTextStage().name == "native_text"


@pytest.mark.asyncio
async def test_stage_uses_one_inspection_for_all_pdf_components(monkeypatch):
    import bibr.pipeline.stages.native_text as stage_mod
    from bibr.input.pdf_outline import OutlineItem

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)
    monkeypatch.setattr(Settings.pipeline, "outline_headings", True)
    calls = []
    inspection = PdfInspection(
        pages=(PdfPageInspection(0, 600.0, 800.0, (0.0, 0.0, 600.0, 800.0), 10),),
        layout_results=[[{"label": "text", "content": "native", "_native_text_used": True}]],
        metadata={"title": "Embedded"},
        outline=[OutlineItem("Methods", 0, 1, 0.2)],
        reference_lines=[{"text": "Ref", "page": 0}],
    )

    def fake_inspect(pdf_bytes, layout_results, **kwargs):
        calls.append((pdf_bytes, layout_results, kwargs))
        return inspection

    monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)
    fs = FileState(path=Path("paper.pdf"), pdf_bytes=b"%PDF")
    fs.layout_results = [[{"label": "text", "content": ""}]]

    await NativeTextStage().run(_ctx([fs], config=RunConfig(ref_seg_strategy="geom")))

    assert len(calls) == 1
    assert calls[0][2]["fill_native_text"] is True
    assert calls[0][2]["include_outline"] is True
    assert calls[0][2]["include_ref_geometry"] is True
    assert fs.pdf_inspection is inspection
    assert fs.layout_results == inspection.layout_results
    assert fs.native_metadata == inspection.metadata
    assert fs.pdf_outline == inspection.outline
    assert fs.ref_line_geometry == inspection.reference_lines


@pytest.mark.parametrize("worker_available", [True, False])
async def test_text_layer_inspection_keeps_stream_local_to_worker_or_fallback(
    monkeypatch, worker_available
):
    import bibr.pipeline.stages.native_text as stage_mod
    from bibr.ocr import pdfium_pool, text_layer
    from tests import test_pipeline_smoke as smoke

    monkeypatch.setattr(stage_mod, "inspect_pdf", stage_mod._DEFAULT_INSPECT_PDF)
    monkeypatch.setattr(text_layer, "is_text_layer_mode", lambda ctx: True)
    monkeypatch.setattr(Settings.pipeline, "document_layer", False)
    monkeypatch.setattr(pdfium_pool, "pdfium_pool_active", lambda: True)
    calls = []

    async def inspect_in_pool(pdf_bytes, layout, *, inspect_kwargs, text_layer_cfg):
        calls.append((inspect_kwargs, text_layer_cfg))
        if worker_available:
            return pdfium_pool._worker_inspect_pdf(
                pdf_bytes, layout, inspect_kwargs, text_layer_cfg
            )
        return None

    monkeypatch.setattr(pdfium_pool, "inspect_pdf_in_pool", inspect_in_pool)
    fs = FileState(path=Path("paper.pdf"), pdf_bytes=smoke._build_pdf(smoke._LINES))
    fs.page_indices = [0]
    fs.layout_results = [deepcopy(smoke._REGIONS)]
    await NativeTextStage().run(_ctx([fs]))

    [(options, stream_config)] = calls
    assert "text_layer" not in options
    assert options["page_indices"] == stream_config[0] == [0]
    assert fs.pdf_inspection is not None
    assert fs.text_layer_read
    assert fs.layout_results[0][0]["content"] == smoke._TITLE


@pytest.mark.asyncio
async def test_stage_passes_physical_page_indices_to_inspection(monkeypatch):
    import bibr.pipeline.stages.native_text as stage_mod

    captured = {}

    def fake_inspect(pdf_bytes, layout_results, **kwargs):
        captured.update(kwargs)
        return PdfInspection((), deepcopy(layout_results), {}, [], [])

    monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)
    fs = FileState(path=Path("paper.pdf"), pdf_bytes=b"%PDF")
    fs.page_indices = [1]
    fs.layout_results = [[{"label": "text", "content": ""}]]

    await NativeTextStage().run(_ctx([fs]))

    assert captured["page_indices"] == fs.page_indices


@pytest.mark.asyncio
async def test_stage_header_footer_setting_reaches_inspection(monkeypatch):
    """Both header/footer settings: off keeps header/footer out of the
    eligible labels (default output unchanged); on adds them."""
    import bibr.pipeline.stages.native_text as stage_mod

    async def eligible_for(flag):
        monkeypatch.setattr(Settings.ocr, "native_text_header_footer", flag)
        captured = {}

        def fake_inspect(pdf_bytes, layout_results, **kwargs):
            captured.update(kwargs)
            return PdfInspection((), deepcopy(layout_results), {}, [], [])

        monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)
        fs = FileState(path=Path("paper.pdf"), pdf_bytes=b"%PDF")
        fs.layout_results = [[{"label": "text", "content": ""}]]
        await NativeTextStage().run(_ctx([fs]))
        return captured["eligible_labels"]

    off = await eligible_for(False)
    assert "header" not in off and "footer" not in off
    on = await eligible_for(True)
    assert {"header", "footer"} <= set(on)


@pytest.mark.asyncio
async def test_stage_formula_number_setting_reaches_inspection(monkeypatch):
    """Off keeps formula_number out of the eligible labels; on adds it."""
    import bibr.pipeline.stages.native_text as stage_mod

    async def eligible_for(flag):
        monkeypatch.setattr(Settings.ocr, "native_text_formula_number", flag)
        captured = {}

        def fake_inspect(pdf_bytes, layout_results, **kwargs):
            captured.update(kwargs)
            return PdfInspection((), deepcopy(layout_results), {}, [], [])

        monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)
        fs = FileState(path=Path("paper.pdf"), pdf_bytes=b"%PDF")
        fs.layout_results = [[{"label": "text", "content": ""}]]
        await NativeTextStage().run(_ctx([fs]))
        return captured["eligible_labels"]

    assert "formula_number" not in await eligible_for(False)
    assert "formula_number" in await eligible_for(True)


@pytest.mark.asyncio
async def test_stage_invisible_layer_setting_reaches_inspection(monkeypatch, caplog):
    """The setting decides whether hidden OCR layers on scans are rejected, and
    the stage reports how many pages it sent to OCR for that reason."""
    import bibr.pipeline.stages.native_text as stage_mod

    async def run_with(flag):
        monkeypatch.setattr(Settings.ocr, "native_text_reject_invisible_layer", flag)
        captured = {}

        def fake_inspect(pdf_bytes, layout_results, **kwargs):
            captured.update(kwargs)
            pages = (PdfPageInspection(0, 612.0, 792.0, (0.0, 0.0, 612.0, 792.0), 40, flag),)
            return PdfInspection(pages, deepcopy(layout_results), {}, [], [])

        monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)
        fs = FileState(path=Path("scan.pdf"), pdf_bytes=b"%PDF")
        fs.layout_results = [[{"label": "text", "content": ""}]]
        caplog.clear()
        with caplog.at_level("INFO", logger=stage_mod.__name__):
            await NativeTextStage().run(_ctx([fs]))
        return captured["reject_invisible_text_layer"], caplog.text

    assert Settings.ocr.native_text_reject_invisible_layer is True
    on, on_log = await run_with(True)
    assert on is True
    assert "invisible OCR text layer: 1" in on_log
    off, off_log = await run_with(False)
    assert off is False
    assert "invisible OCR text layer" not in off_log


@pytest.mark.asyncio
async def test_fill_skipped_when_flag_disabled(monkeypatch):
    """With native_text_enabled=False, inspect_pdf receives fill_native_text=False
    and regions stay unfilled."""
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", False)
    seen: dict = {}

    def fake_inspect(_pdf_bytes, layout_results, **kwargs):
        seen.update(kwargs)
        return PdfInspection((), deepcopy(layout_results), {}, [], [])

    monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)

    fs = FileState(path=Path("a.pdf"))
    fs.pdf_bytes = b"%PDF-1.4"
    fs.layout_results = [[{"label": "text", "task_type": "text", "content": ""}]]

    await NativeTextStage().run(_ctx([fs]))

    assert seen["fill_native_text"] is False
    assert fs.error is None
    assert "_native_text_used" not in fs.layout_results[0][0]


@pytest.mark.asyncio
async def test_metadata_and_geom_harvest_run_when_fill_disabled(monkeypatch):
    """Disabling the native-text fill must NOT strand the independent doc-info
    metadata and geom reference-geometry harvests."""
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", False)
    monkeypatch.setattr(Settings, "REF_SEG_STRATEGY", "geom", raising=False)
    captured: list[tuple[bytes, dict]] = []

    def fake_inspect(pdf_bytes, layout_results, **kwargs):
        captured.append((pdf_bytes, kwargs))
        return PdfInspection(
            (),
            deepcopy(layout_results),
            {"title": "T"},
            [],
            [{"y0": 0.5, "text": "[1] ref"}],
        )

    monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)

    fs = FileState(path=Path("a.pdf"))
    fs.pdf_bytes = b"%PDF-1.4"
    fs.layout_results = [[{"label": "text", "task_type": "text", "content": ""}]]
    await NativeTextStage().run(_ctx([fs], config=RunConfig()))

    assert len(captured) == 1
    pdf_bytes, kwargs = captured[0]
    assert pdf_bytes == b"%PDF-1.4"
    assert kwargs["fill_native_text"] is False
    assert kwargs["include_ref_geometry"] is True
    assert fs.native_metadata == {"title": "T"}
    assert fs.ref_line_geometry == [{"y0": 0.5, "text": "[1] ref"}]
    assert "_native_text_used" not in fs.layout_results[0][0]
    assert fs.error is None


@pytest.mark.asyncio
async def test_skips_file_without_layout_results(monkeypatch):
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)
    calls: list[bytes] = []
    monkeypatch.setattr(
        stage_mod,
        "inspect_pdf",
        lambda pdf_bytes, layout, **_k: (
            calls.append(pdf_bytes) or PdfInspection((), layout, {}, [], [])
        ),
    )

    fs = FileState(path=Path("a.pdf"))
    fs.pdf_bytes = b"%PDF-1.4"
    fs.layout_results = None  # e.g. DOCX-native path

    await NativeTextStage().run(_ctx([fs]))

    assert calls == []
    assert fs.error is None


@pytest.mark.asyncio
async def test_skips_file_without_pdf_bytes(monkeypatch):
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)
    calls: list[bytes] = []
    monkeypatch.setattr(
        stage_mod,
        "inspect_pdf",
        lambda pdf_bytes, layout, **_k: (
            calls.append(pdf_bytes) or PdfInspection((), layout, {}, [], [])
        ),
    )

    fs = FileState(path=Path("a.pdf"))
    fs.pdf_bytes = None
    fs.layout_results = [[{"label": "text", "task_type": "text", "content": ""}]]

    await NativeTextStage().run(_ctx([fs]))

    assert calls == []
    assert fs.error is None


@pytest.mark.asyncio
async def test_helper_marks_regions_filled(monkeypatch):
    """Stage applies the filled layout from inspect_pdf and leaves non-text regions untouched."""
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)

    def fake_inspect(_pdf_bytes, layout, **_kwargs):
        out = deepcopy(layout)
        out[0][0]["content"] = "hello world"
        out[0][0]["_native_text_used"] = True
        return PdfInspection((), out, {}, [], [])

    monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)

    fs = FileState(path=Path("a.pdf"))
    fs.pdf_bytes = b"%PDF-1.4"
    fs.layout_results = [
        [
            {"label": "text", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
            {"label": "figure", "task_type": "figure", "content": ""},
        ]
    ]

    await NativeTextStage().run(_ctx([fs]))

    assert fs.layout_results[0][0]["_native_text_used"] is True
    assert fs.layout_results[0][0]["content"] == "hello world"
    assert "_native_text_used" not in fs.layout_results[0][1]
    assert fs.error is None


@pytest.mark.asyncio
async def test_helper_failure_clears_partial_fills(monkeypatch):
    """If inspect_pdf raises after a partial fill, the stage wipes the marks
    so OcrStage runs over all regions without setting fs.error."""
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)

    def _boom(*_a, **_k):
        raise RuntimeError("native text blew up mid-fill")

    monkeypatch.setattr(stage_mod, "inspect_pdf", _boom)

    fs = FileState(path=Path("a.pdf"))
    fs.pdf_bytes = b"%PDF-1.4"
    fs.layout_results = [
        [
            {
                "label": "text",
                "task_type": "text",
                "content": "partial",
                "_native_text_used": True,
            },
            {"label": "text", "task_type": "text", "content": ""},
        ]
    ]

    await NativeTextStage().run(_ctx([fs]))

    assert fs.error is None
    region = fs.layout_results[0][0]
    assert "_native_text_used" not in region
    assert region["content"] == ""


@pytest.mark.asyncio
async def test_errored_files_are_skipped(monkeypatch):
    """Files with ``error`` set prior to the stage must not be touched."""
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)
    seen: list[str] = []

    def fake_inspect(_pdf_bytes, layout, **_kwargs):
        seen.append("called")
        out = deepcopy(layout)
        out[0][0]["_native_text_used"] = True
        out[0][0]["content"] = "ok"
        return PdfInspection((), out, {}, [], [])

    monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)

    fs_err = FileState(path=Path("bad.pdf"))
    fs_err.pdf_bytes = b"%PDF-1.4"
    fs_err.layout_results = [[{"label": "text", "task_type": "text", "content": ""}]]
    fs_err.set_error("earlier failure", code="layout_failed", stage="layout")

    fs_ok = FileState(path=Path("ok.pdf"))
    fs_ok.pdf_bytes = b"%PDF-1.4"
    fs_ok.layout_results = [[{"label": "text", "task_type": "text", "content": ""}]]

    await NativeTextStage().run(_ctx([fs_err, fs_ok]))

    assert len(seen) == 1
    assert fs_ok.layout_results[0][0]["_native_text_used"] is True
    assert "_native_text_used" not in fs_err.layout_results[0][0]


@pytest.mark.asyncio
async def test_sync_helpers_run_off_the_event_loop(monkeypatch):
    """A slow pdfium inspection must not stall the event loop."""
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)

    def _slow_inspect(_pdf_bytes, layout, **_kwargs):
        time.sleep(0.25)
        return PdfInspection((), deepcopy(layout), {}, [], [])

    monkeypatch.setattr(stage_mod, "inspect_pdf", _slow_inspect)

    fs = FileState(path=Path("a.pdf"))
    fs.pdf_bytes = b"%PDF-1.4"
    fs.layout_results = [[{"label": "text", "task_type": "text", "content": ""}]]

    ticks = 0

    async def _heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    hb = asyncio.create_task(_heartbeat())
    await asyncio.sleep(0)
    await NativeTextStage().run(_ctx([fs]))
    hb.cancel()

    assert ticks >= 5
    assert fs.error is None


@pytest.mark.asyncio
async def test_single_pdf_open_for_full_inspection(monkeypatch):
    """Consolidated inspect_pdf opens the PDF exactly once for text fill,
    fonts, metadata, outline, and reference-line geometry."""
    import pypdfium2

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)
    monkeypatch.setattr(Settings.pipeline, "outline_headings", True)
    monkeypatch.setattr(Settings, "REF_SEG_STRATEGY", "geom", raising=False)

    real_ctor = pypdfium2.PdfDocument
    opens = 0

    def _counting_ctor(*a, **k):
        nonlocal opens
        opens += 1
        return real_ctor(*a, **k)

    monkeypatch.setattr(pypdfium2, "PdfDocument", _counting_ctor)

    fixture = Path(__file__).parent.parent / "fixtures" / "native_text_sample.pdf"
    fs = FileState(path=Path("a.pdf"))
    fs.pdf_bytes = fixture.read_bytes()
    fs.layout_results = [
        [{"label": "text", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]
    ]

    await NativeTextStage().run(_ctx([fs]))

    assert opens == 1, f"expected a single PDF open for consolidated inspection, got {opens}"
    region = fs.layout_results[0][0]
    assert region["_native_text_used"] is True
    assert "_page_w" in region and "_page_h" in region


@pytest.mark.parametrize(
    ("global_strategy", "override", "expected"),
    [
        ("region", "geom", True),
        ("geom", "region", False),
        ("geom", None, True),
    ],
)
@pytest.mark.asyncio
async def test_geometry_capture_follows_effective_ref_seg_strategy(
    monkeypatch, global_strategy, override, expected
):
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)
    monkeypatch.setattr(Settings, "REF_SEG_STRATEGY", global_strategy, raising=False)
    seen: dict = {}

    def fake_inspect(_pdf_bytes, layout, **kwargs):
        seen.update(kwargs)
        return PdfInspection((), deepcopy(layout), {}, [], [])

    monkeypatch.setattr(stage_mod, "inspect_pdf", fake_inspect)

    fs = FileState(path=Path("a.pdf"))
    fs.pdf_bytes = b"%PDF-1.4"
    fs.layout_results = [[{"label": "text", "task_type": "text", "content": ""}]]
    await NativeTextStage().run(_ctx([fs], config=RunConfig(ref_seg_strategy=override)))

    assert seen["include_ref_geometry"] is expected


@pytest.mark.asyncio
async def test_docinfo_harvest_empty_result_stays_none(monkeypatch):
    import bibr.pipeline.stages.native_text as stage_mod

    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)
    monkeypatch.setattr(
        stage_mod,
        "inspect_pdf",
        lambda _b, layout, **_k: PdfInspection((), deepcopy(layout), {}, [], []),
    )

    fs = FileState(path=Path("a.pdf"))
    fs.pdf_bytes = b"%PDF-1.4"
    fs.layout_results = [[{"label": "text", "task_type": "text", "content": ""}]]
    await NativeTextStage().run(_ctx([fs]))

    assert fs.native_metadata is None
