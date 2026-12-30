"""Tests for opt-in hybrid text-layer reading + selective doubtful-table OCR."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

from bibr.config import GlobalSettings
from bibr.ocr.pdf_inspection import PdfInspection, PdfPageInspection
from bibr.ocr.profiles import OcrRuntimeIdentity
from bibr.ocr.text_layer import TextLayerPage, TextLayerRead, apply_hybrid_text_layer_read
from bibr.pipeline import ocr_cache
from bibr.pipeline.context import RunConfig
from bibr.pipeline.stages.ocr import OcrStage, _backend_region_count


def test_hybrid_text_layer_defaults_off_and_partitions_cache_keys(monkeypatch) -> None:
    from bibr.ocr import table_tsr

    base = GlobalSettings()
    assert base.ocr.hybrid_text_layer is False

    hybrid = GlobalSettings()
    hybrid.ocr.hybrid_text_layer = True

    fs = SimpleNamespace(content_sha256="a" * 64, file_hash="abc123", page_indices=[0])
    cfg = RunConfig(ocr_backend="paddle-vllm")
    identity = OcrRuntimeIdentity(
        backend="paddle-vllm",
        model="paddle-ocr-vl-1.8",
        profile="paddle",
        normalizer_version="paddle-canonical-v1",
    )

    key_off = ocr_cache._key(fs, cfg, identity, base)
    key_on = ocr_cache._key(fs, cfg, identity, hybrid)
    assert key_on != key_off

    with monkeypatch.context() as m:
        m.setattr(table_tsr, "TSR_NORMALIZER_VERSION", "ae3-tl-next")
        key_on_vnext = ocr_cache._key(fs, cfg, identity, hybrid)
    assert key_on_vnext != key_on


def test_apply_hybrid_text_layer_read_routes_born_digital_and_scan_regions() -> None:
    born_digital_regions = [
        {"label": "text", "task_type": "text", "content": "Body text.", "_native_text_used": True},
        {
            "label": "figure_title",
            "task_type": "text",
            "content": "Table 1. Means.",
            "_native_text_used": True,
        },
        {
            "label": "table",
            "task_type": "table",
            "content": "<table><tr><td>1</td></tr></table>",
            "_native_text_used": True,
            "_text_layer_kind": "table_rebuilt",
            "_text_layer_table_tsr_meta": {"crop_bbox": [0.0, 0.0, 100.0, 100.0]},
        },
        {
            "label": "display_formula",
            "task_type": "formula",
            "content": "E = mc2",
            "_native_text_used": True,
            "_formula_source": "text_layer",
            "_styled": "E = mc<sup>2</sup>",
        },
        {
            "label": "table",
            "task_type": "table",
            "content": "",
            "_text_layer_unread": True,
        },
        {"label": "image", "task_type": "skip", "content": ""},
    ]
    scan_regions = [
        {
            "label": "text",
            "task_type": "text",
            "content": "OCR layer text",
            "_native_text_used": True,
        },
        {"label": "table", "task_type": "table", "content": "", "_text_layer_unread": True},
    ]
    read = TextLayerRead(
        layout_results=[born_digital_regions, scan_regions],
        pages=[
            TextLayerPage(index=0, ok=True, reason=None),
            TextLayerPage(index=1, ok=False, reason="invisible_ocr_layer"),
        ],
        warnings=[],
        filled=Counter(text=3),
        unread=Counter(table=2),
    )
    inspection = PdfInspection(
        pages=(
            PdfPageInspection(
                index=0,
                width=612.0,
                height=792.0,
                crop_box=(0.0, 0.0, 612.0, 792.0),
                char_count=500,
            ),
            PdfPageInspection(
                index=1, width=612.0, height=792.0, crop_box=(0.0, 0.0, 612.0, 792.0), char_count=0
            ),
        ),
        metadata={},
        outline=[],
        reference_lines=[],
        layout_results=[],
    )
    fs = SimpleNamespace(
        layout_results=[],
        pdf_inspection=inspection,
        page_kinds={0: "born_digital"},
    )

    apply_hybrid_text_layer_read(fs, read)

    p0, p1 = fs.layout_results
    # Born-digital prose, caption, and rebuilt table stay pre-filled for text layer / AE3-TL.
    assert p0[0]["_native_text_used"] is True
    assert p0[1]["_native_text_used"] is True
    assert p0[2]["_native_text_used"] is True
    assert "_text_layer_table_tsr_meta" in p0[2]
    # Formula and unreadable image-table on born-digital page are cleared for VLM OCR,
    # including stale _formula_source/_styled markers so VLM LaTeX is not treated as plain text.
    assert not p0[3].get("_native_text_used") and not p0[3].get("_text_layer_unread")
    assert "_formula_source" not in p0[3] and "_styled" not in p0[3]
    assert p0[3]["content"] == ""
    assert not p0[4].get("_native_text_used") and not p0[4].get("_text_layer_unread")

    # End-to-end check: once VLM OCR fills p0[3] with LaTeX, PDFParser strips $$ delimiters.
    from bibr.ocr.types import OcrRegionResult
    from bibr.structure.pdf_parser import PDFParser

    p0[3]["content"] = r"$$E = m c^{2}$$"
    ocr_formula = OcrRegionResult.from_layout_region(p0[3], slot_idx=0, content=p0[3]["content"])
    parser = PDFParser([[ocr_formula]])
    parser.parse()
    assert len(parser.assembler.entries) == 1
    assert parser.assembler.entries[0].is_formula is True
    assert "$$" not in parser.assembler.entries[0].text
    # Skip region stays untouched.
    assert p0[5]["task_type"] == "skip"
    # Scan page clears every region for VLM OCR.
    assert all(not r.get("_native_text_used") and not r.get("_text_layer_unread") for r in p1)
    assert all(r["content"] == "" for r in p1)
    # Page verdicts propagate to pdf_inspection for run_table_specialist.
    assert [p.text_layer_ok for p in fs.pdf_inspection.pages] == [True, False]
    assert fs.page_kinds is None


async def test_refine_hybrid_tables_keeps_clean_and_escalates_doubtful_or_rejected(
    monkeypatch,
) -> None:
    clean_table = {
        "label": "table",
        "task_type": "table",
        "content": "<table>clean</table>",
        "_native_text_used": True,
        "_text_layer_kind": "table_rebuilt",
    }
    doubtful_table = {
        "label": "table",
        "task_type": "table",
        "content": "<table>doubtful</table>",
        "_native_text_used": True,
        "_text_layer_kind": "table_rebuilt",
    }
    rejected_table = {
        "label": "table",
        "task_type": "table",
        "content": "<table>rejected</table>",
        "_native_text_used": True,
        "_text_layer_kind": "table_rebuilt",
    }
    prose = {
        "label": "text",
        "task_type": "text",
        "content": "Born-digital paragraph.",
        "_native_text_used": True,
    }
    formula = {
        "label": "display_formula",
        "task_type": "formula",
        "content": "",
    }
    fs = SimpleNamespace(
        ocr_regions=None,
        layout_results=[[prose, clean_table, doubtful_table, rejected_table, formula]],
    )

    async def fake_tsr(ctx, pending):  # noqa: ARG001
        clean_table["_tsr_gate"] = "accept"
        clean_table["_text_layer_table_doubtful"] = False
        doubtful_table["_tsr_gate"] = "accept"
        doubtful_table["_text_layer_table_doubtful"] = True
        rejected_table["_tsr_gate"] = "reject:numbers_lost"
        rejected_table["_text_layer_table_doubtful"] = False
        return set()

    monkeypatch.setattr(
        "bibr.pipeline.ocr_specialists.run_table_specialist", AsyncMock(side_effect=fake_tsr)
    )

    settings = GlobalSettings()
    settings.ocr.hybrid_text_layer = True
    settings.ocr.table_specialist = "auto"
    ctx = SimpleNamespace(settings=settings, scratch={})

    await OcrStage._refine_hybrid_tables(ctx, [fs])

    # Prose and clean AE3-TL table remain bypassed (skipped by VLM OCR).
    assert prose["_native_text_used"] is True
    assert clean_table["_native_text_used"] is True
    assert clean_table["content"] == "<table>clean</table>"
    assert "_hybrid_table_escalated" not in clean_table

    # Doubtful and rejected tables are escalated back to VLM OCR.
    assert not doubtful_table.get("_native_text_used")
    assert doubtful_table["content"] == ""
    assert doubtful_table["_hybrid_table_escalated"] == "doubtful"

    assert not rejected_table.get("_native_text_used")
    assert rejected_table["content"] == ""
    assert rejected_table["_hybrid_table_escalated"] == "reject:numbers_lost"

    # Exactly 3 regions reach VLM OCR: doubtful table, rejected table, and display formula.
    assert _backend_region_count([fs]) == 3
    assert doubtful_table["_hybrid_table_fallback"]["content"] == "<table>doubtful</table>"


async def test_refine_hybrid_tables_records_warning_on_specialist_failure_and_restores_on_ocr_error(
    monkeypatch,
) -> None:
    from PIL import Image

    from bibr.ocr.profiles import GLM_PROFILE
    from bibr.pipeline.stages.ocr import ocr_page_regions
    from bibr.processing_warnings import ProcessingWarning, WarningCode

    table_region = {
        "label": "table",
        "task_type": "table",
        "bbox_2d": [10.0, 10.0, 500.0, 500.0],
        "content": "<table><tr><th>A</th></tr><tr><td>1</td></tr></table>",
        "_native_text_used": True,
        "_text_layer_kind": "table_rebuilt",
    }
    fs = SimpleNamespace(
        ocr_regions=None,
        warnings=[],
        layout_results=[[table_region]],
    )
    monkeypatch.setattr(
        "bibr.pipeline.ocr_specialists.run_table_specialist",
        AsyncMock(side_effect=lambda ctx, pending: {id(fs)}),
    )
    settings = GlobalSettings()
    settings.ocr.hybrid_text_layer = True
    settings.ocr.table_specialist = "auto"
    ctx = SimpleNamespace(settings=settings, scratch={})

    await OcrStage._refine_hybrid_tables(ctx, [fs])

    assert any(w.code == WarningCode.OCR_SPECIALIST_FAILED for w in fs.warnings)
    assert not table_region.get("_native_text_used")
    assert table_region["_hybrid_table_fallback"]["content"].startswith("<table>")

    # If VLM OCR fails on the escalated table, ocr_page_regions restores the text-layer fallback.
    async def failing_ocr(_img, _prompt):
        raise RuntimeError("transient timeout")

    page_warnings: list[ProcessingWarning] = []
    out = await ocr_page_regions(
        Image.new("RGB", (64, 64), color=(255, 255, 255)),
        [table_region],
        0,
        "test.pdf",
        failing_ocr,
        None,
        include_figures=False,
        settings=settings,
        profile=GLM_PROFILE,
        warning_sink=page_warnings.append,
    )
    assert len(out) == 1
    assert out[0]["content"] == "<table><tr><th>A</th></tr><tr><td>1</td></tr></table>"
    assert out[0]["_native_text_used"] is True
    assert any(w.code == WarningCode.OCR_TEXT_LAYER_FALLBACK for w in page_warnings)
