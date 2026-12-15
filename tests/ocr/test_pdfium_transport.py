"""PDFium worker configuration and lossless RGB transport."""

from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from bibr.ocr import pdfium_pool
from bibr.ocr.image_utils import iter_pdf_pages_with_index


@pytest.mark.parametrize("codec", [True, False])
def test_worker_returns_exact_rendered_pixels_and_reductions(monkeypatch, codec):
    if not codec:
        monkeypatch.setattr(pdfium_pool, "_page_codec", lambda: None)
    data = files("bibr.data").joinpath("sample_paper.pdf").read_bytes()
    warnings = []
    baseline = list(
        iter_pdf_pages_with_index(
            data,
            200,
            1,
            1,
            1_000_000,
            10_000,
            min_dpi=24,
            on_reduced_dpi=lambda page, dpi: warnings.append((page, dpi)),
        )
    )
    packed, reduced = pdfium_pool._worker_render_pages(data, 200, 1, 1, 1_000_000, 10_000, 24)
    assert reduced == warnings and reduced[0][0] == 1
    assert len(packed) == 1
    assert packed[0][1].compressed is codec
    [(index, image)] = pdfium_pool._unpack_pages(packed)
    assert index == baseline[0][0]
    assert image == baseline[0][1].convert("RGB")


@pytest.mark.parametrize("noise", [True, False])
def test_packed_rgb_outlives_bitmap_and_incompressible_data_stays_raw(noise):
    raw = np.random.default_rng(12).bytes(256 * 256 * 3) if noise else bytes(256 * 256 * 3)
    bitmap = SimpleNamespace(
        width=256, height=256, stride=256 * 3, mode="RGB", buffer=bytearray(raw)
    )
    result = pdfium_pool._pack_bitmap(bitmap)
    bitmap.buffer[:] = b"x" * len(raw)
    assert result.compressed == (not noise)
    assert len(result.data) <= len(raw)
    assert pdfium_pool._unpack_pages([(7, result)])[0][1].tobytes() == raw


def test_padded_or_non_rgb_bitmap_uses_pil_conversion():
    image = Image.new("RGBA", (11, 5), (23, 71, 8, 255))
    bitmap = SimpleNamespace(width=11, height=5, stride=44, mode="RGBA", to_pil=lambda: image)
    packed = pdfium_pool._pack_bitmap(bitmap)
    assert not packed.compressed
    assert pdfium_pool._unpack_pages([(0, packed)]) == [(0, image.convert("RGB"))]


@pytest.mark.parametrize("young,expected", [(0, 0), (2000, 35000), (50000, 50000)])
def test_pdfium_worker_keeps_disabled_or_higher_gc_thresholds(monkeypatch, young, expected):
    thresholds = (young, 12, 14)

    def set_threshold(*values):
        nonlocal thresholds
        thresholds = values

    gc = SimpleNamespace(get_threshold=lambda: thresholds, set_threshold=set_threshold)
    monkeypatch.setattr(pdfium_pool, "gc", gc)
    pdfium_pool._initialize_worker()
    assert thresholds == (expected, 12, 14)
