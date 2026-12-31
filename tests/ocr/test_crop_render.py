"""Tests for lazy PDFium clip-rect crop rendering and adaptive DPI sizing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pypdfium2
import pytest

from bibr.config import GlobalSettings
from bibr.ocr.crop_render import (
    CropRequest,
    estimate_region_target_dpi,
    render_page_crops_from_pdf,
    should_use_lazy_crop_render,
)
from bibr.ocr.image_processing import crop_image_region
from bibr.ocr.pdfium_pool import render_pdf_crops_in_pool, shutdown_pdfium_pool, start_pdfium_pool
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.state import FileState

_FIXTURE_PDF = Path("tests/fixtures/native_text_sample.pdf")


def _ctx(*, config: RunConfig | None = None, settings: GlobalSettings | None = None, scratch=None):
    return PipelineContext(
        file_states=[FileState(path=Path("paper.pdf"), pdf_bytes=b"%PDF")],
        progress=NullProgress(),
        resources=MagicMock(),
        config=config or RunConfig(ocr_backend="paddle-vllm"),
        settings=settings or GlobalSettings(),
        scratch=scratch or {},
    )


def _rotated_pdf_bytes(pdf_bytes: bytes, rotation: int) -> bytes:
    """Return a single-page PDF with page 0 rotated by ``rotation`` degrees."""
    import io

    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        page = doc[0]
        try:
            page.set_rotation(rotation)
        finally:
            page.close()
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()
    finally:
        doc.close()


def _lazy(**ocr) -> GlobalSettings:
    settings = GlobalSettings()
    settings.ocr.lazy_crop_render = True
    for name, value in ocr.items():
        setattr(settings.ocr, name, value)
    return settings


def test_regions_are_cut_from_the_full_page_by_default():
    """Read from regions drawn one by one, fewer tables keep their rows and columns."""
    assert should_use_lazy_crop_render(_ctx()) is False
    assert should_use_lazy_crop_render(_ctx(settings=_lazy())) is True


@pytest.mark.parametrize(
    ("config", "lazy"),
    [
        (RunConfig(ocr_backend="paddle-vllm"), True),
        (RunConfig(ocr_backend="paddle"), True),
        (RunConfig(ocr_backend="paddle-http"), True),
        (RunConfig(ocr_backend="glm-llama"), False),
        (RunConfig(ocr_backend="text-layer"), False),
        (RunConfig(ocr_backend="paddle-vllm", include_figures=True), False),
    ],
)
def test_lazy_crop_render_is_for_engines_that_read_many_regions_at_once(config, lazy):
    assert should_use_lazy_crop_render(_ctx(config=config, settings=_lazy())) is lazy


def test_lazy_crop_render_needs_native_text_and_a_single_reading():
    assert should_use_lazy_crop_render(_ctx(settings=_lazy(native_text_enabled=False))) is False
    assert should_use_lazy_crop_render(_ctx(settings=_lazy(consensus_backend="glm-http"))) is False


def test_estimate_region_target_dpi_scales_tables_only():
    table_large = {"task_type": "table", "font_size": 10.0}
    table_small = {"task_type": "table", "font_size": 6.0}
    formula = {"task_type": "formula", "font_size": 10.0}

    assert estimate_region_target_dpi(table_large, base_dpi=200, font_scaled=False) == 200
    assert estimate_region_target_dpi(table_large, base_dpi=200, font_scaled=True) == 120
    assert estimate_region_target_dpi(table_small, base_dpi=200, font_scaled=True) == 180
    assert estimate_region_target_dpi(formula, base_dpi=200, font_scaled=True) == 200


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_clip_rect_crop_matches_full_page_crop_across_rotations(rotation):
    """Clip-rect cropping must match full-page rendering under all /Rotate angles."""
    pdf_bytes = _rotated_pdf_bytes(_FIXTURE_PDF.read_bytes(), rotation)
    bbox = (120.0, 150.0, 780.0, 480.0)
    req = CropRequest(page_idx=0, region_idx=3, bbox_2d=bbox, dpi=150, pad_pt=0.0)

    crops = render_page_crops_from_pdf(pdf_bytes, [req])
    assert (0, 3) in crops
    clip_img = crops[(0, 3)]

    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        page = doc[0]
        try:
            bm = page.render(scale=150 / 72.0, rev_byteorder=True)
            try:
                full_img = bm.to_pil()
            finally:
                bm.close()
        finally:
            page.close()
    finally:
        doc.close()

    ref_img = crop_image_region(full_img, list(bbox))

    # Dimensions agree within <=2 px rounding from ceil(cut * scale).
    assert abs(clip_img.width - ref_img.width) <= 2
    assert abs(clip_img.height - ref_img.height) <= 2

    # Shared interior pixels match almost identically (same content, orientation).
    w = min(clip_img.width, ref_img.width)
    h = min(clip_img.height, ref_img.height)
    a = np.asarray(clip_img)[:h, :w].astype(np.float32)
    b = np.asarray(ref_img)[:h, :w].astype(np.float32)
    assert np.abs(a - b).mean() < 3.0


def test_dense_page_crossover_and_polygon_mask():
    pdf_bytes = _FIXTURE_PDF.read_bytes()
    # 7 regions crosses _FULL_PAGE_CROP_COUNT (6) -> full-page render + slice path.
    reqs = [
        CropRequest(
            page_idx=0,
            region_idx=i,
            bbox_2d=(50.0, 80.0 * i + 20.0, 900.0, 80.0 * i + 90.0),
            dpi=120,
        )
        for i in range(7)
    ]
    crops = render_page_crops_from_pdf(pdf_bytes, reqs)
    assert len(crops) == 7
    assert all(img.width > 10 and img.height > 10 for img in crops.values())

    # Sparse polygon-masked clip-rect sets outside pixels to white (255).
    poly = ((200.0, 200.0), (500.0, 200.0), (500.0, 500.0))
    masked = render_page_crops_from_pdf(
        pdf_bytes,
        [
            CropRequest(
                page_idx=0,
                region_idx=0,
                bbox_2d=(100.0, 100.0, 600.0, 600.0),
                dpi=120,
                polygon=poly,
            )
        ],
    )[(0, 0)]
    arr = np.asarray(masked)
    # Bottom-left corner is strictly outside the upper-right triangle -> filled white.
    assert int(arr[-1, 0].min()) == 255


@pytest.mark.asyncio
async def test_render_pdf_crops_in_pool_roundtrip():
    pdf_bytes = _FIXTURE_PDF.read_bytes()
    reqs = [CropRequest(page_idx=0, region_idx=1, bbox_2d=(100.0, 100.0, 600.0, 400.0), dpi=150)]
    start_pdfium_pool(workers=1)
    try:
        pooled = await render_pdf_crops_in_pool(
            pdf_bytes,
            reqs,
            max_render_pixels=25_000_000,
            max_render_dimension=10_000,
            min_dpi=72,
        )
        direct = render_page_crops_from_pdf(pdf_bytes, reqs)
    finally:
        shutdown_pdfium_pool()

    assert pooled is not None
    assert (0, 1) in pooled
    assert pooled[(0, 1)].size == direct[(0, 1)].size
    assert np.array_equal(np.asarray(pooled[(0, 1)]), np.asarray(direct[(0, 1)]))
