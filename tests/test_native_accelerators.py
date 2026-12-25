"""Cross-check the optional extensions against the independent Python paths."""

from __future__ import annotations

import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image

from bibr import layout_onnx
from bibr.ner import crf_numpy
from bibr.ocr import _pdfium_bulk
from bibr.ocr.char_styles import page_char_styles
from bibr.ocr.native_text import PageCharTrace, _build_page_char_records
from bibr.ocr.utils import pdfium_lock
from tests.ocr.test_numbered_math_fonts import _equals_font, _pdf


def test_pdfium_native_matches_trace_and_styles(monkeypatch):
    ext = pytest.importorskip("_bibr_pdfium")
    with pdfium_lock, pdfium.PdfDocument("bibr/data/sample_paper.pdf") as doc:
        page = doc[0]
        tp = page.get_textpage()
        count = tp.count_chars()
        assert count > 0
        assert ext.read_chars(tp, count) is not None
        assert ext.object_ids(tp, count) is not None
        for trace_enabled in (False, True):
            outputs = []
            for reader in (None, ext):
                monkeypatch.setattr(_pdfium_bulk, "reader", reader)
                trace = PageCharTrace() if trace_enabled else None
                raw = {}
                records = _build_page_char_records(tp, trace, raw_out=raw)
                styles = page_char_styles(tp, **raw)
                outputs.append((raw, records, trace, styles))
            assert outputs[0] == outputs[1]
        assert ext.read_chars(tp, count + 1) is None
        assert ext.read_chars(object(), count) is None
        monkeypatch.setattr(pdfium.raw, "FPDFText_GetUnicode", lambda *_: 65)
        assert ext.read_chars(tp, count) is None
        tp.close()
        page.close()


@pytest.mark.parametrize("code", [10, 13, 32])
def test_pdfium_native_reads_a_sign_at_the_code_of_whitespace(monkeypatch, code):
    """The word spaces around a sign are found by its advance box."""
    ext = pytest.importorskip("_bibr_pdfium")
    font = _equals_font(b"/Encoding << /Differences [%d /H11005] >>" % code)
    font = font.replace(b"/FirstChar 2 /LastChar 2", b"/FirstChar %d /LastChar %d" % (code, code))
    line = b"".join(
        b"BT %s 10 Tf 1 0 0 1 %s 700 Tm %s Tj ET\n" % word
        for word in (
            (b"/F1", b"72", b"(pa)"),
            (b"/M0", b"84.8", b"<%02x>" % code),
            (b"/F1", b"92.3", b"(05)"),
        )
    )
    with pdfium_lock, pdfium.PdfDocument(_pdf([line], [font])) as doc:
        tp = doc[0].get_textpage()
        outputs = []
        for reader in (None, ext):
            monkeypatch.setattr(_pdfium_bulk, "reader", reader)
            outputs.append(_build_page_char_records(tp))
        tp.close()
    assert outputs[0] == outputs[1]
    assert "".join(record[0] for record in outputs[0]) == "pa = 05"


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 1024, 43), (8, 151, 25), (2, 4, 3)])
def test_viterbi_matches_numpy(monkeypatch, shape):
    ext = pytest.importorskip("_bibr_crf")
    rng = np.random.default_rng(42)
    batch, width, tags = shape
    em = rng.standard_normal(shape, dtype=np.float32)
    transitions = rng.standard_normal((tags, tags), dtype=np.float32)
    start, end = rng.standard_normal((2, tags), dtype=np.float32)
    mask = np.ones((batch, width), dtype=bool)
    if batch > 1:
        mask[0] = False
        mask[1, width // 2 :] = False
        transitions[0, 1] = -np.inf
    if batch == 2:
        em.fill(0)
        transitions.fill(0)
        start.fill(0)
        end.fill(0)
    if width == 1024:
        em[0, 9, 3:6] = np.nan
    paths = []
    for decoder in (None, ext.decode):
        monkeypatch.setattr(crf_numpy, "_native_decode", decoder)
        paths.append(
            crf_numpy.viterbi_decode(
                em[:, ::-1],
                mask,
                start_transitions=start,
                end_transitions=end,
                transitions=transitions.T,
            )
        )
    assert paths[0] == paths[1]


def test_native_rejects_bad_buffers():
    crf = pytest.importorskip("_bibr_crf")
    resize = pytest.importorskip("_bibr_resize")
    z = np.zeros(2, dtype=np.float32)
    with pytest.raises(ValueError, match="sequence length"):
        crf.decode(
            np.zeros((1, 1, 2), dtype=np.float32),
            np.array([2], dtype=np.intp),
            z,
            z,
            np.outer(z, z),
        )
    taps = np.zeros((1, 4), dtype=np.int64)
    weights = np.zeros_like(taps, dtype=np.float32)
    with pytest.raises(ValueError, match="horizontal tap"):
        resize.resize(
            np.zeros((1, 1, 3), dtype=np.uint8),
            taps - 1,
            weights,
            taps,
            weights,
            np.zeros((3, 256), dtype=np.float32),
            np.empty((3, 1, 1), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="vertical taps"):
        resize.resize(
            np.zeros((5, 1, 3), dtype=np.uint8),
            taps,
            weights,
            np.array([[0, 1, 2, 4]], dtype=np.int64),
            weights,
            np.zeros((3, 256), dtype=np.float32),
            np.empty((3, 1, 1), dtype=np.float32),
        )


@pytest.mark.parametrize("size", [(1, 1), (10, 30), (111, 193), (512, 512), (800, 800)])
def test_v4_preprocessing_is_pixel_exact(monkeypatch, size):
    ext = pytest.importorskip("_bibr_resize")
    rng = np.random.default_rng(19)
    src = rng.integers(0, 256, size=(111, 193, 3), dtype=np.uint8)
    src[:35] = 255
    src[-35:] = src[-35:, :, :1]
    # Alternate single-channel and color rows across multiple buffer wraps.
    src[35:75:2] = src[35:75:2, :, :1]
    images = [Image.fromarray(src), Image.fromarray(src[:, :, 0])]
    pixels = []
    for resize in (None, ext.resize):
        monkeypatch.setattr(layout_onnx, "_native_resize", resize)
        pixels.append(
            layout_onnx.preprocess_images(
                images,
                size=size,
                rescale_factor=1 / 255,
                image_mean=[0.0, 0.4, 0.2],
                image_std=[0.6, 1.0, 1.1],
                rescale_before_resize=True,
            )
        )
    np.testing.assert_array_equal(*pixels)
