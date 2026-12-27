"""Cross-check the optional extensions against the independent Python paths."""

from __future__ import annotations

import importlib
import os
from types import SimpleNamespace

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
from bibr.utils import native as native_loader
from tests.ocr.test_numbered_math_fonts import _equals_font, _pdf


def _require_or_skip(name: str):
    """Fail instead of skipping when CI requires the native companion."""
    if os.environ.get("BIBR_REQUIRE_NATIVE") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


def test_pdfium_native_matches_trace_and_styles(monkeypatch):
    ext = _require_or_skip("_bibr_pdfium")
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
    ext = _require_or_skip("_bibr_pdfium")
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
    ext = _require_or_skip("_bibr_crf")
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
    crf = _require_or_skip("_bibr_crf")
    resize = _require_or_skip("_bibr_resize")
    gbm = _require_or_skip("_bibr_gbm")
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
    # Out-of-range root and child node indices must fail cleanly instead of OOB indexing.
    x = np.zeros((1, 1), dtype=np.float64)
    feat = np.array([0], dtype=np.int32)
    thresh = np.array([0.0], dtype=np.float64)
    ml = np.array([0], dtype=np.uint8)
    val = np.array([0.0], dtype=np.float64)
    base = np.array([0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="did not reach a leaf"):
        gbm.raw_predict(
            x,
            feat,
            np.array([0, 0], dtype=np.int32),
            np.array([5], dtype=np.int32),
            thresh,
            ml,
            np.array([1], dtype=np.uint8),
            val,
            base,
            1,
            4,
        )
    with pytest.raises(ValueError, match="did not reach a leaf"):
        gbm.raw_predict(
            x,
            feat,
            np.array([9, 9], dtype=np.int32),
            np.array([0], dtype=np.int32),
            thresh,
            ml,
            np.array([0], dtype=np.uint8),
            val,
            base,
            1,
            4,
        )


@pytest.mark.parametrize("size", [(1, 1), (10, 30), (111, 193), (512, 512), (800, 800)])
def test_v4_preprocessing_is_pixel_exact(monkeypatch, size):
    ext = _require_or_skip("_bibr_resize")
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


def test_native_tokenizer_matches_python(monkeypatch, tmp_path):
    """_bibr_tokenizer Cython kernels match the pure-Python compact paths bit-for-bit."""
    ext = _require_or_skip("_bibr_tokenizer")
    from bibr.utils import compact_tokenizer as ct
    from tests.utils.test_compact_tokenizer import _make_bpe_json, _make_unigram_json

    bpe_path = _make_bpe_json(tmp_path / "bpe.json", extra_sep=True)
    uni_path = _make_unigram_json(tmp_path / "uni.json")
    bpe_data = __import__("json").loads(bpe_path.read_text(encoding="utf-8"))

    bpe = ct.open_or_build_compact_bpe(
        cache_key="native-bpe",
        cache_dir=tmp_path / "cache",
        load_base_dict=lambda: bpe_data,
    )
    uni = ct.open_or_build_compact_unigram(uni_path, cache_dir=tmp_path / "cache")
    assert bpe is not None and uni is not None
    try:
        bpe_samples = [
            "hello world",
            "a" * 80,
            "ab" * 45,
            "aaabbb" * 20,
            "hello <table> 😀 𐌀 <mask> [SEP] a",
        ]
        uni_samples = ["hello ab c", "xyz hello xyz", "a" * 80, "fi é <s> <mask> ab"]
        bpe_outs = []
        uni_outs = []
        for native_mod in (None, ext):
            monkeypatch.setattr(ct, "_native_tok", native_mod)
            bpe._word_cache.clear()
            uni._word_cache.clear()
            bpe_outs.append([(e.ids, e.offsets) for e in bpe.encode_batch(bpe_samples)])
            uni_outs.append([(e.ids, e.offsets) for e in uni.encode_batch(uni_samples)])
        assert bpe_outs[0] == bpe_outs[1]
        assert uni_outs[0] == uni_outs[1]
    finally:
        bpe.close()
        uni.close()


def test_native_gbm_matches_numpy(monkeypatch):
    """_bibr_gbm Cython tree walker matches NumPy TreeEnsemble bit-for-bit."""
    ext = _require_or_skip("_bibr_gbm")
    from bibr.utils import gbm_bundle as gb

    arrays = {
        "baseline": np.array([0.1, -0.2, 0.05], dtype=np.float64),
        "feature_idx": np.array([0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=np.int64),
        "threshold": np.array([0.5, 0.0, 0.0, -0.1, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        "left": np.array([1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=np.int64),
        "right": np.array([2, 0, 0, 2, 0, 0, 2, 0, 0], dtype=np.int64),
        "missing_go_to_left": np.array([1, 0, 0, 0, 0, 0, 1, 0, 0], dtype=np.uint8),
        "is_leaf": np.array([0, 1, 1, 0, 1, 1, 0, 1, 1], dtype=np.uint8),
        "value": np.array([0.0, 0.3, -0.4, 0.0, 0.7, -0.1, 0.0, -0.2, 0.9], dtype=np.float64),
        "tree_offsets": np.array([0, 3, 6, 9], dtype=np.int64),
        "tree_class": np.array([0, 1, 2], dtype=np.int64),
    }
    ens = gb.TreeEnsemble(arrays, classes=[0, 1, 2], loss="multinomial", n_features=2)
    x = np.array([[0.2, -0.5], [0.8, 0.4], [np.nan, np.nan], [0.5, -0.1]], dtype=np.float64)
    outs = []
    for native_fn in (None, ext.raw_predict):
        monkeypatch.setattr(gb, "_native_raw_predict", native_fn)
        outs.append(ens.predict_proba(x))
    np.testing.assert_array_equal(outs[0], outs[1])


def test_all_five_native_extensions_bind_at_call_sites():
    """Verify the real bibr call sites bound every extension when bibr-native is installed."""
    for ext_name, _, api in native_loader.MODULES:
        mod = _require_or_skip(ext_name)
        assert getattr(mod, "API_VERSION", None) == api
    statuses = native_loader.collect_status()
    assert len(statuses) == 5
    assert set(statuses.values()) == {"active"}, statuses
    level, msg = native_loader.format_status()
    assert level == "ok"
    assert "5/5" in msg


def test_native_loader_handles_disable_version_mismatch_and_broken_import(monkeypatch, caplog):
    """Loader respects BIBR_NATIVE=0, rejects mismatched API_VERSION, and flags broken imports."""
    monkeypatch.setattr(native_loader, "STATUS", {})
    monkeypatch.setenv("BIBR_NATIVE", "0")
    assert native_loader.load("_fake_ext", api=1) is None
    assert native_loader.STATUS["_fake_ext"] == "disabled"

    monkeypatch.setenv("BIBR_NATIVE", "1")
    monkeypatch.setattr(
        native_loader.importlib,
        "import_module",
        lambda _name: SimpleNamespace(API_VERSION=999),
    )
    with caplog.at_level("WARNING", logger="bibr.utils.native"):
        assert native_loader.load("_fake_ext", api=1) is None
    assert "incompatible" in native_loader.STATUS["_fake_ext"]

    def _raise_broken(_name: str):
        raise ImportError("undefined symbol: foo")

    monkeypatch.setattr(native_loader.importlib, "import_module", _raise_broken)
    with caplog.at_level("WARNING", logger="bibr.utils.native"):
        assert native_loader.load("_fake_ext", api=1) is None
    assert native_loader.STATUS["_fake_ext"].startswith("broken:")

    def _raise_missing(name: str):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(native_loader.importlib, "import_module", _raise_missing)
    assert native_loader.load("_fake_ext", api=1) is None
    assert native_loader.STATUS["_fake_ext"] == "absent"
