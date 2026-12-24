"""What the printed lines of a table say about its header."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from bibr.config import GlobalSettings
from bibr.ocr.table_tsr import (
    TableObject,
    decode_table_objects,
    normalize_rules_to_crop,
    normalize_words_to_crop,
    padded_table_box,
)
from bibr.ocr.text_layer_tables import RulingLine, _turn, _turn_rule, build_table_structure
from bibr.pipeline.ocr_specialists import run_table_specialist
from tests.ocr.test_phase1_tables_and_math_fonts import _placed
from tests.ocr.test_table_tsr import table_objects


@pytest.mark.parametrize("turn", [-1, 0, 1])
def test_rule_rotation_uses_the_same_padded_box_as_the_words(turn):
    norm = padded_table_box((102, 310, 700, 663), (817, 1056))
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
    return table_objects(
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
    plain = decode_table_objects(_boxes(), words)
    assert plain.header_rows == 2 and not plain.has_spans
    pred = decode_table_objects(
        _boxes(),
        words,
        h_rules_rel=_RULES,
        words_html=["Tria<sup>l</sup>", *[None] * (len(words) - 1)],
    )
    assert pred.header_rows == 2
    assert pred.rebuilt.grid[0] == ["", "Trial", "Trial"]
    assert '<th colspan="2">Tria<sup>l</sup></th>' in pred.rebuilt.html
    assert pred.rebuilt.html.count("Tria") == 1
    assert pred.rebuilt.grid[1:] == plain.rebuilt.grid[1:]


def test_booktabs_recovers_multi_word_centered_spanner_across_columns():
    grid = [["", "", ""], ["Item", "Mean", "SD"], ["X", "5.2", "1.1"], ["Y", "2.1", "3.2"]]
    # Two words whose centers fall in col 1 and col 2, tightly spaced and centered over [0.35, 0.97].
    words = [
        ("Treatment", 0.49, 0.08, 0.66, 0.17),
        ("Group", 0.68, 0.08, 0.83, 0.17),
        *_words(grid),
    ]
    pred = decode_table_objects(_boxes(), words, h_rules_rel=_RULES)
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
    assert decode_table_objects(outputs, words).header_rows == 2
    assert decode_table_objects(outputs, words, h_rules_rel=[_h(0.25)]).header_rows == 1


def test_names_below_column_numbers_reach_the_header_of_the_table():
    words = _words([["", "(1)", "(2)"], ["VARIABLES", "N", "mean"], ["lnA", "638.0", "0.6"]])
    assert decode_table_objects(_boxes(rows=3), words).header_rows == 2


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
    assert decode_table_objects(
        outputs, words, h_rules_rel=h, v_rules_rel=v
    ) == decode_table_objects(outputs, words)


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
    pred = decode_table_objects(_boxes(header=2, spans=spans), words, h_rules_rel=h)
    assert pred.header_rows == 2
    assert pred.has_spans == bool(spans)
    assert pred.rebuilt.grid[0][-2:] != ["Trial", "Trial"]


@pytest.mark.parametrize("batch_works", [True, False])
async def test_the_stage_brings_the_rules_of_each_table_to_its_decoding(batch_works):
    """Nine pages, one table each. Without a working batch every page is read alone."""
    left, top, width, height = 100, 100, 800, 400

    def on_page(x0, y0, x1, y1):
        return left + x0 * width, top + y0 * height, left + x1 * width, top + y1 * height

    objects = [TableObject(*o[:2], *(v / 1000 for v in on_page(*o[2:]))) for o in _boxes()]
    regions = [
        {
            "_text_layer_table": True,
            "_native_text_used": True,
            "_text_layer_table_rows": [["Item", "Trial Mean", "SD"], ["X", "5.2", "1.1"]],
            "_text_layer_table_tsr_meta": {
                "crop_bbox": [left, top, left + width, top + height],
                "words_turned": [(text, *on_page(*box)) for text, *box in _example()],
                "h_rules": [RulingLine("h", *on_page(r.x0, r.y0, r.x1, r.y1)) for r in rules],
                "v_rules": [],
            },
        }
        for rules in [_RULES] * 8 + [[]]
    ]
    fs = SimpleNamespace(
        page_indices=list(range(9)),
        page_images=[Image.new("RGB", (1000, 1000), "white") for _ in regions],
        layout_results=[[region] for region in regions],
        warnings=[],
    )
    rec = Mock()
    rec.recognize.return_value = objects
    rec.recognize_batch.side_effect = lambda pages: [objects] * (len(pages) if batch_works else 1)
    ctx = SimpleNamespace(
        resources=SimpleNamespace(ensure_table_tsr=lambda: rec), settings=GlobalSettings()
    )
    assert await run_table_specialist(ctx, [fs]) == set()
    assert [len(call.args[0]) for call in rec.recognize_batch.call_args_list] == [4, 4]
    assert rec.recognize.call_count == (1 if batch_works else 9)
    assert all(region["_tsr_gate"] == "accept" for region in regions)
    spanned = ['<th colspan="2">Trial</th>' in region["content"] for region in regions]
    assert spanned == [True] * 8 + [False]
