"""Integration tests: ``NativeTextStage`` populates born-digital text regions
via consolidated PDF inspection when ``Settings.ocr.native_text_enabled`` is
on, leaves them untouched when off, and ``ocr_page_regions`` skips pre-filled
regions.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

from bibr.config import Settings
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.stages.native_text import NativeTextStage
from bibr.pipeline.stages.ocr import ocr_page_regions
from bibr.pipeline.state import FileState

FIXTURE_NATIVE = Path(__file__).parent / "fixtures" / "native_text_sample.pdf"


def _ctx(fs: FileState) -> PipelineContext:
    return PipelineContext(
        file_states=[fs],
        progress=NullProgress(),
        resources=MagicMock(),
        config=RunConfig(),
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_native_text_stage_populates_and_skips_ocr(monkeypatch):
    """With the flag on, NativeTextStage fills text regions via inspect_pdf and
    ocr_page_regions skips OCR for those pre-filled regions."""
    monkeypatch.setattr(Settings.ocr, "native_text_enabled", True)

    fs = FileState(path=FIXTURE_NATIVE, pdf_bytes=FIXTURE_NATIVE.read_bytes())
    fs.layout_results = [
        [
            {
                "label": "text",
                "task_type": "text",
                "bbox_2d": [0, 0, 1000, 1000],
                "content": "",
            },
        ],
    ]

    await NativeTextStage().run(_ctx(fs))

    assert fs.error is None
    assert fs.layout_results[0][0]["_native_text_used"] is True
    assert "The quick brown fox" in fs.layout_results[0][0]["content"]

    page_img = Image.new("RGB", (1000, 1000), color="white")
    ocr_calls: list[str] = []

    async def fail_if_called(_img, prompt):
        ocr_calls.append(prompt)
        raise AssertionError("OCR should not be called for a pre-filled region")

    result = await ocr_page_regions(
        page_img,
        fs.layout_results[0],
        page_idx=0,
        filename=FIXTURE_NATIVE.name,
        ocr_fn=fail_if_called,
    )

    assert ocr_calls == []
    assert "The quick brown fox" in result[0]["content"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_native_text_stage_leaves_regions_unfilled_when_disabled(monkeypatch):
    """With native_text_enabled=False, NativeTextStage leaves region content
    empty so OcrStage sends the region to OCR."""
    monkeypatch.setattr(Settings.ocr, "native_text_enabled", False)

    fs = FileState(path=FIXTURE_NATIVE, pdf_bytes=FIXTURE_NATIVE.read_bytes())
    fs.layout_results = [
        [
            {
                "label": "text",
                "task_type": "text",
                "bbox_2d": [0, 0, 1000, 1000],
                "content": "",
            },
        ],
    ]

    await NativeTextStage().run(_ctx(fs))

    assert fs.error is None
    assert fs.pdf_inspection is not None
    assert "_native_text_used" not in fs.layout_results[0][0]
    assert fs.layout_results[0][0]["content"] == ""

    page_img = Image.new("RGB", (1000, 1000), color="white")
    ocr_calls: list[str] = []

    async def record_ocr(_img, prompt):
        ocr_calls.append(prompt)
        return "OCR_FALLBACK_TEXT"

    result = await ocr_page_regions(
        page_img,
        fs.layout_results[0],
        page_idx=0,
        filename=FIXTURE_NATIVE.name,
        ocr_fn=record_ocr,
    )

    assert len(ocr_calls) == 1
    assert result[0]["content"] == "OCR_FALLBACK_TEXT"


def test_local_pipeline_feature_enabled_by_default():
    """Feature flag is on by default after the 2026-04-17 eval (81% median bypass
    on born-digital corpus). Opt out by setting OCR_NATIVE_TEXT_ENABLED=False."""
    assert Settings.ocr.native_text_enabled is True
