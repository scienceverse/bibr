"""PDF geometry and conservative ruling-line evidence for TATR."""

from importlib.resources import files
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from bibr.config import GlobalSettings
from bibr.ocr.image_utils import render_pdf_pages_with_index
from bibr.ocr.profiles import text_layer_identity
from bibr.ocr.table_tsr import (
    TatrPrediction,
    TatrTableRecognizer,
    arbitrate_table_structure,
    crop_table_image_with_norm_box,
    decode_tatr_predictions,
    normalize_rules_to_crop,
    normalize_words_to_crop,
)
from bibr.ocr.text_layer_tables import (
    RebuiltTable,
    RulingLine,
    _turn,
    _turn_rule,
    build_table_structure,
)
from bibr.pipeline.context import RunConfig
from bibr.pipeline.ocr_cache import _key as ocr_cache_key
from bibr.pipeline.stages.ocr import OcrStage
from tests.ocr.test_phase1_tables_and_math_fonts import _placed
from tests.ocr.test_table_tsr import _make_tatr_outputs


@pytest.fixture(scope="module")
def renders():
    pdf = files("bibr.data").joinpath("sample_paper.pdf").read_bytes()
    low, high = (render_pdf_pages_with_index(pdf, dpi, 1, 1)[0][1] for dpi in (100, 200))
    return pdf, low, high


@pytest.mark.parametrize("turn", [-1, 0, 1])
@pytest.mark.parametrize(
    "bbox", [(0, 0, 420, 230), (104.5, 325, 675, 575.5), (600, 680, 1000, 1000)]
)
def test_pdfium_crop_matches_full_resolution_reference(renders, bbox, turn):
    pdf, low, high = renders
    crop, norm = crop_table_image_with_norm_box(low, bbox, turn, pdf_bytes=pdf, page_index=1)
    reference, expected = crop_table_image_with_norm_box(high, bbox, turn, pad_px=8)
    assert norm == expected
    assert crop.size == reference.size
    # Compare away from the clipping edge, where PDFium can antialias differently.
    inner = (4, 4, crop.width - 4, crop.height - 4)
    assert crop.crop(inner) == reference.crop(inner)


def test_crop_fallback_and_budgets(renders, monkeypatch):
    pdf, low, high = renders
    box = (110, 150, 490, 400)
    fallback = crop_table_image_with_norm_box(low, box)
    for kwargs in (
        {"pdf_bytes": b"invalid"},
        {"pdf_bytes": pdf, "max_pixels": 100},
        {"pdf_bytes": pdf, "max_dimension": 200},
        {"pdf_bytes": pdf, "dpi": 100},
    ):
        assert crop_table_image_with_norm_box(low, box, **kwargs) == fallback
    assert crop_table_image_with_norm_box(
        high, box, pdf_bytes=pdf
    ) == crop_table_image_with_norm_box(high, box)
    render = Mock()
    monkeypatch.setattr("bibr.ocr.table_tsr._render_table_crop", render)
    crop_table_image_with_norm_box(low, (0, 0, 1000, 1000), pdf_bytes=pdf)
    crop_table_image_with_norm_box(low, box)
    render.assert_not_called()


def test_crop_dpi_is_part_of_only_the_active_specialists_cache_key():
    settings = GlobalSettings()
    settings.layout.text_layer_dpi = 100
    fs = SimpleNamespace(content_sha256="a" * 64)

    def key(dpi):
        settings.layout.dpi = dpi
        return ocr_cache_key(
            fs, RunConfig(ocr_backend="text-layer"), text_layer_identity(), settings
        )

    settings.ocr.table_specialist = "auto"
    assert key(100) != key(200) == key(300)
    settings.ocr.table_specialist = "off"
    assert key(100) == key(200)


@pytest.mark.parametrize("turn", [-1, 0, 1])
def test_rule_rotation_uses_the_same_padded_crop_as_the_words(turn):
    bbox = (102, 310, 700, 663)
    _, norm = crop_table_image_with_norm_box(Image.new("RGB", (817, 1056)), bbox, turn)
    line = RulingLine("h", 110, 400, 660, 400)
    word = ("A", 110, 400, 660, 411)
    if turn:
        line = _turn_rule(line, turn)
        word = _turn(word, turn)
    (r,) = normalize_rules_to_crop([line], norm, turn)
    ((_, x0, y0, x1, y1),) = normalize_words_to_crop([word], norm, turn)
    if turn:
        assert r.orientation == "v"
        assert r.x0 == r.x1 == (x1 if turn > 0 else x0)
        assert (r.y0, r.y1) == (y0, y1)
    else:
        assert r == RulingLine("h", x0, y0, x1, y0)


def test_text_layer_keeps_the_turned_rules_for_the_specialist():
    chars = _placed(
        [
            [("Item", 80), ("Q1", 190), ("Q2", 290)],
            [("X", 80), ("2.0", 190), ("4.1", 290)],
            [("Y", 80), ("2.3", 190), ("8.6", 290)],
        ],
        [100, 124, 148],
    )
    h = RulingLine("h", 75, 120, 330, 120)
    v = RulingLine("v", 150, 90, 150, 180)
    meta = {}
    assert build_table_structure(
        [_turn(w, -1) for w in chars], rules=[_turn_rule(r, -1) for r in (h, v)], tsr_meta=meta
    )
    assert meta["turn"] == 1
    assert meta["h_rules"] == [h]
    assert meta["v_rules"] == [v]


def _h(y, start=0, end=1):
    return RulingLine("h", start, y, end, y)


def _v(x):
    return RulingLine("v", x, 0, x, 1)


def _boxes(rows=4, cols=3, header=1, spans=()):
    return _make_tatr_outputs(
        [
            *((1, 1, (i / cols, 0, (i + 1) / cols, 1)) for i in range(cols)),
            *((2, 1, (0, i / rows, 1, (i + 1) / rows)) for i in range(rows)),
            (3, 1, (0, 0, 1, header / rows)),
            *((5, 1, span) for span in spans),
        ]
    )


def _words(grid):
    return [
        (
            value,
            (c + 0.25) / len(row),
            (r + 0.3) / len(grid),
            (c + 0.75) / len(row),
            (r + 0.7) / len(grid),
        )
        for r, row in enumerate(grid)
        for c, value in enumerate(row)
        if value
    ]


def _example():
    grid = [["", "", ""], ["Item", "Mean", "SD"], ["X", "5.2", "1.1"], ["Y", "2.1", "3.2"]]
    return [("Trial", 0.60, 0.08, 0.73, 0.17), *_words(grid)]


_RULES = [_h(0.01), _h(0.25, 0.35, 0.97), _h(0.5), _h(0.99)]


def test_booktabs_recovers_a_tier_and_its_centered_spanner_preserving_markup():
    words = _example()
    plain = decode_tatr_predictions(*_boxes(), words)
    assert plain.header_rows == 1 and not plain.has_spans
    pred = decode_tatr_predictions(
        *_boxes(),
        words,
        h_rules_rel=_RULES,
        words_html=["Tria<sup>l</sup>", *[None] * (len(words) - 1)],
    )
    assert pred.header_rows == 2
    assert pred.rebuilt.grid[0] == ["", "Trial", "Trial"]
    assert '<th colspan="2">Tria<sup>l</sup></th>' in pred.rebuilt.html
    assert pred.rebuilt.html.count("Tria") == 1
    assert pred.rebuilt.grid[1:] == plain.rebuilt.grid[1:]
    assert pred.char_coverage == 1
    assert (
        arbitrate_table_structure(plain.rebuilt, pred, words_rel=words, h_rules_rel=_RULES)[0]
        == pred.rebuilt
    )


def test_booktabs_recovers_multi_word_centered_spanner_across_columns():
    grid = [["", "", ""], ["Item", "Mean", "SD"], ["X", "5.2", "1.1"], ["Y", "2.1", "3.2"]]
    # Two words whose centers fall in col 1 and col 2, tightly spaced and centered over [0.35, 0.97].
    words = [
        ("Treatment", 0.49, 0.08, 0.66, 0.17),
        ("Group", 0.68, 0.08, 0.83, 0.17),
        *_words(grid),
    ]
    pred = decode_tatr_predictions(*_boxes(), words, h_rules_rel=_RULES)
    assert pred.header_rows == 2
    assert pred.has_spans
    assert pred.rebuilt.grid[0] == ["", "Treatment Group", "Treatment Group"]
    assert '<th colspan="2">Treatment Group</th>' in pred.rebuilt.html


def test_midrule_corrects_one_extra_tier_with_a_repeated_measurement_column():
    words = _words(
        [
            ["Site", "Value", "Type", "Method"],
            ["A", "1.5", "Fresh", "Wet"],
            ["B", "1.2", "4", "Dry"],
            ["C", "3.1", "9", "Both"],
        ]
    )
    outputs = _boxes(cols=4, header=2)
    assert decode_tatr_predictions(*outputs, words).header_rows == 2
    assert decode_tatr_predictions(*outputs, words, h_rules_rel=[_h(0.25)]).header_rows == 1


@pytest.mark.parametrize(
    "case", ["grid", "vertical", "prose", "integer", "crossing", "rowspan", "partial", "long"]
)
def test_ambiguous_evidence_preserves_the_original_decoding(case):
    h, v, words, spans = list(_RULES), [], _example(), []
    if case == "grid":
        h.extend([_h(0.25), _h(0.75)])
    elif case == "vertical":
        v.append(_v(0.3))
    elif case in {"prose", "integer"}:
        words = [
            (("description" if case == "prose" else "2023") if "." in t else t, *box)
            for t, *box in words
        ]
    elif case == "crossing":
        words[1] = ("Item", 0.1, 0.32, 0.2, 0.53)
    elif case == "rowspan":
        spans = [(0, 0.25, 0.33, 0.75)]
    elif case == "partial":
        h[2] = _h(0.5, 0.2, 0.8)
    elif case == "long":
        words[1] = ("Long prose sentence " * 4, *words[1][1:])
    outputs = _boxes(spans=spans)
    assert decode_tatr_predictions(
        *outputs, words, h_rules_rel=h, v_rules_rel=v
    ) == decode_tatr_predictions(*outputs, words)


@pytest.mark.parametrize(
    "case", ["different_labels", "offset", "misaligned", "existing", "no_children"]
)
def test_partial_rule_alone_does_not_authorize_a_span(case):
    words, h, spans = _example(), list(_RULES), []
    if case == "different_labels":
        words[0] = ("A", 0.43, 0.08, 0.51, 0.17)
        words.append(("B", 0.76, 0.08, 0.85, 0.17))
    elif case == "offset":
        words[0] = ("A", 0.41, 0.08, 0.56, 0.17)
    elif case == "misaligned":
        h[1] = _h(0.25, 0.44, 0.9)
    elif case == "existing":
        spans = [(0, 0, 0.66, 0.25)]
    elif case == "no_children":
        words.pop(3)
    pred = decode_tatr_predictions(*_boxes(header=2, spans=spans), words, h_rules_rel=h)
    assert pred.header_rows == 2
    assert pred.has_spans == bool(spans)
    assert pred.rebuilt.grid[0][-2:] != ["Trial", "Trial"]


@pytest.mark.parametrize(("rows", "cols"), [(4, 2), (3, 3), (2, 2)])
def test_complete_grid_vetoes_mismatch_only_when_every_word_matches(rows, cols):
    grid = [["Item", "Mean"], ["X", "1.2"], ["Y", "2.1"]]
    words = _words(grid)
    tl = RebuiltTable("original", grid, 1)
    pred = decode_tatr_predictions(*_boxes(rows=rows, cols=cols), words)
    h, v = [_h(i / 3) for i in range(4)], [_v(i / 2) for i in range(3)]

    def decide():
        return arbitrate_table_structure(tl, pred, words_rel=words, h_rules_rel=h, v_rules_rel=v)

    assert decide() == (tl, "reject:ruled_grid", False)
    h[1] = _h(1 / 3, 0.2)
    assert decide()[2]
    h[1] = _h(1 / 3)
    words[0] = ("Other", *words[0][1:])
    assert decide()[2]


def test_complete_grid_handles_wrapped_multiline_cells():
    grid = [["Item", "Mean"], ["Long label", "1.2"], ["Y", "2.1"]]
    words = [
        ("Item", 0.10, 0.08, 0.40, 0.20),
        ("Mean", 0.60, 0.08, 0.90, 0.20),
        # Wrapped cell where second line sits further left than first line.
        ("Long", 0.18, 0.37, 0.40, 0.47),
        ("label", 0.10, 0.50, 0.36, 0.60),
        ("1.2", 0.60, 0.42, 0.85, 0.55),
        ("Y", 0.15, 0.75, 0.30, 0.88),
        ("2.1", 0.60, 0.75, 0.85, 0.88),
    ]
    tl = RebuiltTable("original", grid, 1)
    pred = decode_tatr_predictions(*_boxes(rows=4, cols=2), words)
    h, v = [_h(i / 3) for i in range(4)], [_v(i / 2) for i in range(3)]
    assert arbitrate_table_structure(tl, pred, words_rel=words, h_rules_rel=h, v_rules_rel=v) == (
        tl,
        "reject:ruled_grid",
        False,
    )


def test_recognizer_carries_rules_through_single_and_batch():
    rec = TatrTableRecognizer.__new__(TatrTableRecognizer)
    rec._loaded = True
    rec._session = Mock(spec=["run"])
    rec._session.run.return_value = _boxes()
    rec._device = "cpu"
    rec._input_name = "pixel_values"
    crop, words = Image.new("RGB", (100, 80)), _example()
    first = rec.recognize(crop, words, h_rules_rel=_RULES)
    assert first.header_rows == 2
    batch = rec.recognize_batch([(crop, words, None, _RULES, []), (crop, words)])
    assert batch[0] == first
    assert batch[1].header_rows == 1
    # Also exercise the sequential defer_shrink path (used on CUDA and low-core CPU hosts).
    rec._device = "cuda"
    seq_batch = rec.recognize_batch([(crop, words, None, _RULES, []), (crop, words)])
    assert seq_batch == batch


async def test_stage_renders_only_candidates_and_falls_back_from_batch_with_rules(renders):
    pdf, low, _ = renders
    box = [100, 100, 500, 300]
    region = {
        "_text_layer_table": True,
        "_native_text_used": True,
        "_text_layer_table_rows": [["A"], ["1"]],
        "_text_layer_table_tsr_meta": {
            "crop_bbox": box,
            "words_turned": [("A", 140, 110, 180, 130)],
            "h_rules": [_h(150, 105, 495)],
            "v_rules": [RulingLine("v", 180, 110, 180, 290)],
        },
    }
    fs = SimpleNamespace(
        pdf_bytes=pdf,
        page_indices=[1],
        page_images=[low],
        layout_results=[
            [
                dict(region, _text_layer_table_tsr_meta=region["_text_layer_table_tsr_meta"].copy())
                for _ in range(9)
            ]
        ],
    )
    rec = Mock()
    rec.recognize_batch.side_effect = ValueError()
    rec.recognize.return_value = TatrPrediction(None, failed=True)
    ctx = SimpleNamespace(
        resources=SimpleNamespace(ensure_table_tsr=lambda: rec), settings=GlobalSettings()
    )
    await OcrStage._run_table_specialist(ctx, [fs])
    assert len(rec.recognize_batch.call_args.args[0]) == 8
    assert rec.recognize.call_count == 9
    crop, norm = crop_table_image_with_norm_box(low, box, pdf_bytes=pdf, page_index=1)
    assert crop.width > low.width * 0.7
    assert rec.recognize.call_args.args[0] == crop
    for axis in ("h_rules", "v_rules"):
        assert rec.recognize.call_args.kwargs[axis + "_rel"] == normalize_rules_to_crop(
            region["_text_layer_table_tsr_meta"][axis], norm
        )
    assert all(r["_tsr_gate"] == "reject:failed" for r in fs.layout_results[0])


async def test_stage_invalid_pdf_bytes_falls_back_without_deadlock(renders):
    _, low, _ = renders
    box = [100, 100, 500, 300]
    region = {
        "_text_layer_table": True,
        "_native_text_used": True,
        "_text_layer_table_rows": [["A"], ["1"]],
        "_text_layer_table_tsr_meta": {
            "crop_bbox": box,
            "words_turned": [("A", 140, 110, 180, 130)],
        },
    }
    fs = SimpleNamespace(
        pdf_bytes=b"not-a-valid-pdf",
        page_indices=[1],
        page_images=[low],
        layout_results=[[region]],
    )
    rec = Mock()
    rec.recognize.return_value = TatrPrediction(None, failed=True)
    ctx = SimpleNamespace(
        resources=SimpleNamespace(ensure_table_tsr=lambda: rec), settings=GlobalSettings()
    )
    await OcrStage._run_table_specialist(ctx, [fs])
    assert rec.recognize.call_count == 1
    expected_crop, _ = crop_table_image_with_norm_box(low, box)
    assert rec.recognize.call_args.args[0] == expected_crop
    assert region["_tsr_gate"] == "reject:failed"
