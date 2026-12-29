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


def _word_glyphs(
    text: str, x: float, y: float
) -> list[tuple[str, tuple[float, float, float, float]]]:
    return [(ch, (x + 6.0 * k, y, x + 6.0 * k + 4.0, y + 10.0)) for k, ch in enumerate(text)]


def _build_grid_page(
    matrix: list[list[str]],
    *,
    caption_text: str = "Table 1. Values",
    caption_label: str = "figure_title",
    cell_label: str = "inline_formula",
    row_labels: list[str] | None = None,
    extra_regions: list[dict] | None = None,
):
    from bibr.ocr.text_layer import _PageText

    caption_box = [280, 90, 760, 110]
    regions: list[dict] = [
        _region(
            1,
            caption_label,
            caption_box,
            _page_w=595.0,
            _page_h=842.0,
            _bbox_pdf_pts=[166.6, 749.38, 452.2, 766.22],
        )
    ]
    records: list[tuple[str, float, float, bool]] = []
    glyphs: list[tuple[str, tuple[float, float, float, float]]] = []

    # Put caption text into records (PDF-point space) and glyphs (0..1000 layout space).
    for k, ch in enumerate(caption_text):
        gx0 = 285.0 + 5.0 * k
        gx1 = gx0 + 4.0
        gy0, gy1 = 94.0, 106.0
        glyphs.append((ch, (gx0, gy0, gx1, gy1)))
        records.append(
            (
                ch,
                ((gx0 + gx1) / 2.0) / 1000.0 * 595.0,
                (1.0 - ((gy0 + gy1) / 2.0) / 1000.0) * 842.0,
                False,
            )
        )
    records.append(("\n", 0.0, 0.0, True))

    col_step = 150.0
    for r, row in enumerate(matrix):
        y = 120.0 + 18.0 * r
        if row_labels is not None:
            for ch, box in _word_glyphs(row_labels[r], 120.0, y):
                glyphs.append((ch, box))
                records.append(
                    (
                        ch,
                        ((box[0] + box[2]) / 2.0) / 1000.0 * 595.0,
                        (1.0 - ((box[1] + box[3]) / 2.0) / 1000.0) * 842.0,
                        False,
                    )
                )
        for c, cell_text in enumerate(row):
            x = 290.0 + col_step * c
            glyphs.append((" ", (0.0, 0.0, 0.0, 0.0)))
            word_g = _word_glyphs(cell_text, x, y)
            glyphs.extend(word_g)
            for ch, box in word_g:
                records.append(
                    (
                        ch,
                        ((box[0] + box[2]) / 2.0) / 1000.0 * 595.0,
                        (1.0 - ((box[1] + box[3]) / 2.0) / 1000.0) * 842.0,
                        False,
                    )
                )
            records.append(("\n", 0.0, 0.0, True))
            right_x = int(x + max(40.0, 6.0 * len(cell_text) + 4.0))
            regions.append(
                _region(
                    10 + len(row) * r + c,
                    cell_label,
                    [int(x) - 2, int(y) - 1, right_x, int(y) + 11],
                    task_type="formula",
                    score=0.91,
                    read_order=10 + len(row) * r + c,
                    _page_w=595.0,
                    _page_h=842.0,
                    _bbox_pdf_pts=[
                        (x - 2.0) / 1000.0 * 595.0,
                        (1.0 - (y + 11.0) / 1000.0) * 842.0,
                        right_x / 1000.0 * 595.0,
                        (1.0 - (y - 1.0) / 1000.0) * 842.0,
                    ],
                )
            )
    if extra_regions:
        regions.extend(extra_regions)
    page = _PageText(0, (0.0, 0.0, 595.0, 842.0), 0, len(glyphs), False, records, glyphs, [])
    return page, regions


def test_real_3x3_formula_table_recovers_transactionally_and_preserves_page_keys():
    from bibr.ocr.text_layer import TextLayerRead, _read_page

    matrix = [
        ["0.78", "0.81", "0.85"],
        ["0.64", "0.70", "0.73"],
        ["0.52", "0.59", "0.61"],
    ]
    page, regions = _build_grid_page(matrix, row_labels=["row0", "row1", "row2"])
    result = TextLayerRead(layout_results=[regions], pages=[], warnings=[])
    verdict = _read_page(page, regions, result, min_printable_ratio=0.85)

    assert verdict.ok
    assert result.tables_rebuilt == 1
    tables = [r for r in regions if r["label"] == "table"]
    assert len(tables) == 1
    table = tables[0]
    assert table["_text_layer_table"] is True
    assert table["_page_w"] == 595.0
    assert table["_page_h"] == 842.0
    assert "_bbox_pdf_pts" in table
    assert table["score"] == 0.91
    assert len(table["_text_layer_table_rows"]) == 3
    assert len(table["_text_layer_table_rows"][0]) == 4
    discarded = [r for r in regions if r["label"] == "aside_text"]
    assert len(discarded) == 8
    assert all(r["_page_w"] == 595.0 and r["_page_h"] == 842.0 for r in discarded)


def test_matrix_of_independent_equations_is_rejected_without_formula_loss():
    from bibr.ocr.text_layer import TextLayerRead, _read_page

    eq_matrix = [
        ["x=a+b", "y=c+d", "z=e+f"],
        ["u=g-h", "v=j+k", "w=m-n"],
        ["p=q+r", "s=t-u", "k=a+c"],
    ]
    page, regions = _build_grid_page(eq_matrix, caption_text="Table 1. System")
    originals = [
        (
            r["index"],
            r["label"],
            r["task_type"],
            list(r["bbox_2d"]),
            r["_page_w"],
            r["_page_h"],
            list(r["_bbox_pdf_pts"]),
        )
        for r in regions
        if r["label"] == "inline_formula"
    ]
    result = TextLayerRead(layout_results=[regions], pages=[], warnings=[])
    verdict = _read_page(page, regions, result, min_printable_ratio=0.85)

    assert verdict.ok
    assert result.tables_rebuilt == 0
    assert not [r for r in regions if r["label"] == "table"]
    assert not [r for r in regions if r["label"] == "aside_text"]
    formulas = [r for r in regions if r["label"] == "inline_formula"]
    assert len(formulas) == 9
    assert [
        (
            r["index"],
            r["label"],
            r["task_type"],
            list(r["bbox_2d"]),
            r["_page_w"],
            r["_page_h"],
            list(r["_bbox_pdf_pts"]),
        )
        for r in formulas
    ] == originals
    assert all(r.get("_formula_source") == "text_layer" for r in formulas)


def test_staggered_equations_without_repeated_columns_are_rejected():
    # Rows have >= 2 boxes, but horizontal intervals overlap across gutters into 1 mega-column.
    staggered = [
        _region(10, "display_formula", [180, 110, 340, 122], task_type="formula", _page_w=595.0),
        _region(11, "display_formula", [360, 110, 520, 122], task_type="formula", _page_w=595.0),
        _region(12, "display_formula", [260, 128, 430, 140], task_type="formula", _page_w=595.0),
        _region(13, "display_formula", [450, 128, 550, 140], task_type="formula", _page_w=595.0),
        _region(14, "display_formula", [200, 146, 370, 158], task_type="formula", _page_w=595.0),
        _region(15, "display_formula", [390, 146, 510, 158], task_type="formula", _page_w=595.0),
        _region(16, "display_formula", [240, 164, 410, 176], task_type="formula", _page_w=595.0),
        _region(17, "display_formula", [430, 164, 540, 176], task_type="formula", _page_w=595.0),
    ]
    regions = _page(staggered)
    before = [dict(r) for r in regions]
    assert recover_formula_grid_tables(regions, _captions({tuple(CAPTION): "Table 3. Model"})) == 0
    assert regions == before


def test_right_margin_formula_number_aborts_grid_and_preserves_all_keys():
    cells = _grid(3, 3)
    for cell in cells:
        cell["_page_w"] = 595.0
        cell["_page_h"] = 842.0
        cell["_bbox_pdf_pts"] = [1.0, 2.0, 3.0, 4.0]
    regions = _page(cells)
    # Formula number sits in the right margin outside CAPTION[2]=561, level with row 1.
    regions.append(_region(501, "formula_number", [580, 126, 610, 138]))
    before = [dict(r) for r in regions]

    assert recover_formula_grid_tables(regions, _captions({tuple(CAPTION): "Table 3. Values"})) == 0
    assert regions == before


def test_footnote_followed_by_body_equation_does_not_abort_valid_formula_grid():
    cells = _grid(10, 5)
    body_eq = _region(
        999,
        "display_formula",
        [210, 336, 480, 352],
        task_type="formula",
        content="E = mc^2",
        _page_w=595.0,
    )
    regions = _page(cells)
    # Insert body equation right below FOOTNOTE ([161, 295, 561, 329]), within 2 * cell_height reach.
    regions.append(body_eq)

    made = recover_formula_grid_tables(
        regions, _captions({tuple(CAPTION): "Table 3. Conductivity"})
    )
    assert made == 1
    assert len([r for r in regions if r["label"] == "table"]) == 1
    # Body equation below the footnote stays completely untouched.
    assert body_eq["label"] == "display_formula"
    assert body_eq["task_type"] == "formula"
    assert body_eq["content"] == "E = mc^2"
    assert body_eq["_page_w"] == 595.0


@pytest.mark.parametrize(
    ("caption", "should_recover"),
    [
        ("Tab. 2. Conductivity", True),
        ("Tab.2 Conductivity", True),
        ("Table 3. Conductivity", True),
        ("Tablet 2. Dosing", False),
        ("Tab. 2 shows the conductivity values", False),
    ],
)
def test_header_boxed_caption_and_tab_abbreviations(caption, should_recover):
    from bibr.ocr.formula_grid_tables import may_hold_formula_grid

    cells = _grid(3, 3)
    regions = [
        _region(1, "header", CAPTION),
        *cells,
        _region(900, "vision_footnote", FOOTNOTE),
    ]
    assert may_hold_formula_grid(regions)
    # A header already filled with non-caption running-head text is not a candidate anchor.
    non_caption_page = [_region(1, "header", CAPTION, content="Journal of Science"), *cells]
    assert not may_hold_formula_grid(non_caption_page)

    before = [dict(r) for r in regions]
    made = recover_formula_grid_tables(regions, _captions({tuple(CAPTION): caption}))
    if should_recover:
        assert made == 1
        assert len([r for r in regions if r["label"] == "table"]) == 1
    else:
        assert made == 0
        assert regions == before


def test_overlapping_candidate_anchors_do_not_consume_cells_on_failed_proposal():
    cells = _grid(3, 3, top=115)
    for cell in cells:
        cell["_page_w"] = 595.0
        cell["_page_h"] = 842.0
    anchor_a = _region(1, "figure_title", [162, 74, 561, 95])
    anchor_b = _region(2, "header", [162, 82, 561, 102])
    regions = [anchor_a, anchor_b, *cells]

    # Case 1: first anchor fails validation (raises), second anchor succeeds on the same cells.
    attempts: list[int] = []

    def fail_first_then_accept(candidate: dict, _provisional: list[dict]) -> bool:
        attempts.append(candidate["bbox_2d"][1])
        if len(attempts) == 1:
            raise RuntimeError("first anchor rebuild failed")
        return True

    made = recover_formula_grid_tables(
        regions,
        _captions({(162, 74, 561, 95): "Table 1. Bad", (162, 82, 561, 102): "Tab. 1. Good"}),
        validate=fail_first_then_accept,
    )
    assert made == 1
    assert len(attempts) == 2
    tables = [r for r in regions if r["label"] == "table"]
    assert len(tables) == 1
    assert tables[0]["bbox_2d"][1] == 103
    assert tables[0]["_page_w"] == 595.0

    # Case 2: when first anchor succeeds, overlapping second anchor is skipped (no double consume).
    cells2 = _grid(3, 3, top=115)
    regions2 = [dict(anchor_a), dict(anchor_b), *cells2]
    calls = 0

    def accept_all(_candidate: dict, _provisional: list[dict]) -> bool:
        nonlocal calls
        calls += 1
        return True

    made2 = recover_formula_grid_tables(
        regions2,
        _captions({(162, 74, 561, 95): "Table 1. First", (162, 82, 561, 102): "Tab. 1. Second"}),
        validate=accept_all,
    )
    assert made2 == 1
    assert calls == 1


def test_forced_builder_exception_proves_zero_formula_loss_and_preserves_metadata(monkeypatch):
    from bibr.ocr import text_layer_tables
    from bibr.ocr.text_layer import TextLayerRead, _read_page

    matrix = [
        ["0.78", "0.81", "0.85"],
        ["0.64", "0.70", "0.73"],
        ["0.52", "0.59", "0.61"],
    ]
    page, regions = _build_grid_page(matrix, row_labels=["row0", "row1", "row2"])
    originals = [
        (
            r["index"],
            r["label"],
            r["task_type"],
            list(r["bbox_2d"]),
            r["score"],
            r["read_order"],
            r["_page_w"],
            r["_page_h"],
            list(r["_bbox_pdf_pts"]),
        )
        for r in regions
        if r["label"] == "inline_formula"
    ]

    def explode(*_args, **_kwargs):
        raise RuntimeError("forced table builder failure")

    monkeypatch.setattr(text_layer_tables, "build_table_structure", explode)

    result = TextLayerRead(layout_results=[regions], pages=[], warnings=[])
    verdict = _read_page(page, regions, result, min_printable_ratio=0.85)

    assert verdict.ok
    assert result.tables_rebuilt == 0
    assert not [r for r in regions if r["label"] == "table"]
    assert not [r for r in regions if r["label"] == "aside_text"]
    formulas = [r for r in regions if r["label"] == "inline_formula"]
    assert len(formulas) == 9
    assert [
        (
            r["index"],
            r["label"],
            r["task_type"],
            list(r["bbox_2d"]),
            r["score"],
            r["read_order"],
            r["_page_w"],
            r["_page_h"],
            list(r["_bbox_pdf_pts"]),
        )
        for r in formulas
    ] == originals
    assert all(r.get("_formula_source") == "text_layer" and r.get("content") for r in formulas)


def test_failed_page_verdict_rolls_back_committed_formula_grid(monkeypatch):
    from bibr.ocr import text_layer
    from bibr.ocr.text_layer import TextLayerRead, _read_page
    from bibr.ocr.text_layer_quality import PageGateResult

    matrix = [
        ["0.78", "0.81", "0.85"],
        ["0.64", "0.70", "0.73"],
        ["0.52", "0.59", "0.61"],
    ]
    page, regions = _build_grid_page(matrix, row_labels=["row0", "row1", "row2"])
    originals = [
        (r["index"], r["label"], r["task_type"], list(r["bbox_2d"]), r["_page_w"], r["_page_h"])
        for r in regions
        if r["label"] == "inline_formula"
    ]

    monkeypatch.setattr(text_layer, "_judge", lambda *_a, **_kw: PageGateResult("low_coverage"))

    result = TextLayerRead(layout_results=[regions], pages=[], warnings=[])
    verdict = _read_page(page, regions, result, min_printable_ratio=0.85)

    assert not verdict.ok
    assert verdict.reason == "low_coverage"
    assert not [r for r in regions if r["label"] == "table"]
    assert not [r for r in regions if r["label"] == "aside_text"]
    formulas = [r for r in regions if r["label"] == "inline_formula"]
    assert len(formulas) == 9
    assert [
        (r["index"], r["label"], r["task_type"], list(r["bbox_2d"]), r["_page_w"], r["_page_h"])
        for r in formulas
    ] == originals
