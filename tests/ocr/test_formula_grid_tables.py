"""A table the layout model boxed cell by cell as formulas becomes one table region again."""

from __future__ import annotations

import pytest

from bibr.ocr.formula_grid_tables import recover_formula_grid_tables


def _region(index: int, label: str, bbox: list[int], **extra) -> dict:
    return {"index": index, "label": label, "task_type": "text", "bbox_2d": bbox, **extra}


def _grid(rows: int, cols: int, *, top: int = 110, left: int = 200, label: str = "inline_formula"):
    return [
        _region(
            10 + r * cols + c,
            label,
            [left + 75 * c, top + 16 * r, left + 55 + 75 * c, top + 12 + 16 * r],
            task_type="formula",
            content="0.78 ± 0.01",
            _native_text_used=True,
        )
        for r in range(rows)
        for c in range(cols)
    ]


def _captions(texts: dict[tuple[int, ...], str]):
    return lambda box: texts.get(tuple(box), "")


CAPTION = [162, 74, 561, 99]
FOOTNOTE = [161, 295, 561, 329]


def _page(cells: list[dict], caption_label: str = "figure_title") -> list[dict]:
    return [
        _region(0, "header", [33, 33, 120, 44]),
        _region(1, caption_label, CAPTION),
        *cells,
        _region(900, "vision_footnote", FOOTNOTE),
        _region(901, "text", [161, 337, 562, 506]),
    ]


def test_a_grid_of_formula_boxes_under_a_table_caption_becomes_one_table():
    """10.3390_molecules31234326 page 9: 74 inline formulas under "Table 3." and no table."""
    regions = _page(_grid(10, 5))
    made = recover_formula_grid_tables(
        regions, _captions({tuple(CAPTION): "Table 3. Conductivity"})
    )

    assert made == 1
    tables = [r for r in regions if r["label"] == "table"]
    assert len(tables) == 1
    table = tables[0]
    assert table["task_type"] == "table"
    # From the caption's bottom to the last row, and as wide as the caption.
    assert table["bbox_2d"] == [162, 100, 561, 268]
    # Nothing of the formula reading is left on the region.
    assert "content" not in table and "_native_text_used" not in table
    assert not [r for r in regions if r["label"] == "inline_formula"]
    discarded = [r for r in regions if r["label"] == "aside_text"]
    assert len(discarded) == 49
    assert all(r["task_type"] == "abandon" and "content" not in r for r in discarded)
    assert len(regions) == 54


def test_a_grid_under_a_table_block_is_a_further_block_of_that_table():
    """10.3390_diagnostics16233950 page 20: a third block of ± values under two table boxes."""
    regions = [
        _region(1, "figure_title", [162, 74, 561, 120]),
        _region(2, "table", [163, 124, 561, 280], task_type="table"),
        _region(3, "table", [164, 291, 559, 431], task_type="table"),
        *_grid(7, 4, top=465, left=247),
        _region(900, "vision_footnote", [164, 583, 537, 596]),
    ]
    made = recover_formula_grid_tables(
        regions, _captions({(162, 74, 561, 120): "Table 10. Failures"})
    )

    assert made == 1
    assert [r["bbox_2d"] for r in regions if r["label"] == "table"] == [
        [163, 124, 561, 280],
        [164, 291, 559, 431],
        [164, 432, 559, 575],
    ]


def test_display_equations_under_a_caption_are_left_alone():
    """A derivation stands one equation to a row."""
    regions = _page(_grid(12, 1, label="display_formula"))
    before = [dict(r) for r in regions]
    assert recover_formula_grid_tables(regions, _captions({tuple(CAPTION): "Table 3. Model"})) == 0
    assert regions == before


def test_a_grid_under_a_figure_caption_is_left_alone():
    regions = _page(_grid(10, 5))
    before = [dict(r) for r in regions]
    assert (
        recover_formula_grid_tables(regions, _captions({tuple(CAPTION): "Figure 3. Scheme"})) == 0
    )
    assert regions == before


def test_a_grid_far_under_the_caption_is_left_alone():
    regions = _page(_grid(5, 5, top=200))
    assert recover_formula_grid_tables(regions, _captions({tuple(CAPTION): "Table 3. Values"})) == 0


@pytest.mark.parametrize("rows,cols", [(2, 3), (3, 2)])
def test_too_few_boxes_are_left_alone(rows, cols):
    regions = _page(_grid(rows, cols))
    assert recover_formula_grid_tables(regions, _captions({tuple(CAPTION): "Table 3. Values"})) == 0


def test_a_region_among_the_boxes_keeps_them_formulas():
    """Text or a formula number among the boxes: these are equations in a layout, not cells."""
    cells = _grid(10, 5)
    regions = _page(cells)
    regions.insert(5, _region(500, "formula_number", [540, 150, 558, 162]))
    assert recover_formula_grid_tables(regions, _captions({tuple(CAPTION): "Table 3. Values"})) == 0


def test_a_table_the_layout_model_found_keeps_its_formula_cells():
    """A table region under the caption ends the band before any cell."""
    regions = _page(_grid(10, 5))
    regions.insert(2, _region(2, "table", [162, 104, 561, 290], task_type="table"))
    before = [dict(r) for r in regions]
    assert recover_formula_grid_tables(regions, _captions({tuple(CAPTION): "Table 3. Values"})) == 0
    assert regions == before


def _label_glyphs(
    word: str, x: float, y: float
) -> list[tuple[str, tuple[float, float, float, float]]]:
    return [(ch, (x + 5.0 * i, y, x + 5.0 * i + 4.0, y + 8.0)) for i, ch in enumerate(word)]


def test_row_labels_outside_the_caption_width_widen_the_table():
    """10.3390_molecules31234326 page 9: the label column starts left of the caption."""
    regions = _page(_grid(10, 5))
    glyphs = [g for r in range(10) for g in _label_glyphs("-7 days", 120.0, 112.0 + 16 * r)]
    made = recover_formula_grid_tables(
        regions, _captions({tuple(CAPTION): "Table 3. Conductivity"}), glyphs
    )

    assert made == 1
    (table,) = [r for r in regions if r["label"] == "table"]
    assert table["bbox_2d"] == [120, 100, 561, 268]


def test_text_another_region_holds_does_not_widen_the_table():
    """A paragraph in the next column, level with the rows, is not a row label."""
    regions = _page(_grid(10, 5))
    regions.append(_region(950, "text", [20, 100, 150, 300]))
    glyphs = [g for r in range(10) for g in _label_glyphs("prose", 120.0, 112.0 + 16 * r)]
    made = recover_formula_grid_tables(
        regions, _captions({tuple(CAPTION): "Table 3. Conductivity"}), glyphs
    )

    assert made == 1
    (table,) = [r for r in regions if r["label"] == "table"]
    assert table["bbox_2d"] == [162, 100, 561, 268]


def test_text_above_the_rows_or_far_away_does_not_widen_the_table():
    regions = _page(_grid(10, 5))
    glyphs = _label_glyphs("margin", 120.0, 60.0) + _label_glyphs("7", 950.0, 150.0)
    recover_formula_grid_tables(
        regions, _captions({tuple(CAPTION): "Table 3. Conductivity"}), glyphs
    )

    (table,) = [r for r in regions if r["label"] == "table"]
    assert table["bbox_2d"] == [162, 100, 561, 268]


def test_only_pages_with_formula_boxes_and_an_anchor_are_candidates():
    from bibr.ocr.formula_grid_tables import may_hold_formula_grid

    assert may_hold_formula_grid(_page(_grid(10, 5)))
    assert not may_hold_formula_grid(_page(_grid(1, 7)))
    assert not may_hold_formula_grid(_grid(10, 5))


def test_the_recovered_table_is_rebuilt_from_the_page_glyphs():
    """The whole path on one page: candidate, recovery, and the text-layer table rebuild."""
    import re

    from bibr.ocr.text_layer import _fill_region, _PageText, _reads_a_table

    def word(text: str, x: float, y: float):
        return [(ch, (x + 6.0 * k, y, x + 6.0 * k + 4.0, y + 10.0)) for k, ch in enumerate(text)]

    caption = [300, 90, 740, 110]
    regions = [_region(1, "figure_title", caption)]
    glyphs = []
    for row in range(5):
        y = 120.0 + 16 * row
        glyphs += word(f"row{row}", 110.0, y)
        for col in range(3):
            x = 300.0 + 150 * col
            glyphs += [(" ", (0.0, 0.0, 0.0, 0.0)), *word(f"{row}.{col}5", x, y)]
            regions.append(
                _region(
                    10 + 3 * row + col,
                    "inline_formula",
                    [int(x) - 2, int(y) - 1, int(x) + 40, int(y) + 11],
                    task_type="formula",
                )
            )
    page = _PageText(0, (0, 0, 595, 842), 0, len(glyphs), False, [], glyphs, [])

    # The page loader keeps the glyph boxes only for pages this is true for.
    assert _reads_a_table(regions)
    assert recover_formula_grid_tables(regions, lambda box: "Table 1. Values", page.chars) == 1
    (table,) = [r for r in regions if r["label"] == "table"]
    assert _fill_region(page, table, min_printable_ratio=0.85) == "filled"

    cells = re.findall(r"<t[dh](?:\s[^>]*)?>(.*?)</t[dh]>", table["content"])
    assert [cells[i : i + 4] for i in range(0, len(cells), 4)] == [
        [f"row{row}", f"{row}.05", f"{row}.15", f"{row}.25"] for row in range(5)
    ]
