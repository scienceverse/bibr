"""The end of a table's header."""

import pytest

from bibr.ocr.table_headers import complete_header, detect_header_rows
from bibr.ocr.table_tsr import (
    TatrPrediction,
    arbitrate_table_structure,
    retag_table_header_rows,
)
from bibr.ocr.text_layer_tables import RebuiltTable, RulingLine, build_table_structure
from tests.ocr.test_phase1_tables_and_math_fonts import _placed


@pytest.mark.parametrize(
    ("rows", "titles", "header"),
    [
        # Below titles over several columns, on one or two levels. "1 2" are names here.
        (
            [
                "Item | Height | | P value |",
                "| 1 | 2 | Linear | Cubic",
                "pH | 4.3 | 4.2 | .06 | .09",
            ],
            [(0, 1, 2), (0, 3, 4)],
            2,
        ),
        (
            [
                "Factor | Overall | performance | score |",
                "| Module | 1 | Module | 3",
                "(Hypothesis) | rho | p | rho | p",
                "Size | 0.02 | .936 | -0.12 | .676",
            ],
            [(0, 1, 4), (1, 1, 2), (1, 3, 4)],
            3,
        ),
        # The span of "Primary" was missed.
        (["Cause | Primary | | Total", "| n | % |", "Atony | 21 | 30.4 | 22"], [], 2),
        (["| (1) | (2)", "VARIABLES | N | mean", "lnA | 638.0 | 0.6"], [], 2),
        # The title of a group of rows is no name.
        (["| (1) | (2)", "VARIABLES | N | mean", "Panel A | |", "lnA | 638.0 | 0.6"], [], 2),
        # The caption was read as the first row, and "Low n=132" stands on two lines.
        (
            [
                "Table A3 Death | literacy | profiles",
                "Variable | Low | P",
                "| n=132 |",
                "Age | 13 | .02",
            ],
            [],
            3,
        ),
        # Below the caption stands a question on two lines, not a row of names.
        (
            [
                "Table 2 Answers of | all | participants",
                "Do you read (original | articles, | reviews,",
                "books)? n, (%) | |",
                "Yes | 186 | (98.9)",
            ],
            [],
            1,
        ),
        # Every column has a name, and the row below writes under one that has.
        (["Item | A | B", "Sex | male | female", "Age | 12.1 | 13.5"], [], 1),
        (
            [
                "Virus | SFTSV | THOV | EBOV |",
                "New | HUIV | ABV | KIKV | BDBV",
                "Share | 6.1 | 6.2 | 7.3 | 7.4",
            ],
            [(0, 3, 4)],
            1,
        ),
        # The rows below hold a group's title, values, or names for too few columns.
        (["Panel | |", "Buffers | |", "NaCl | 2.5 | 3.1"], [], 1),
        (["| (1) | (2)", "lnA | 638.0 | 0.6", "lnB | 638.0 | 0.1"], [], 1),
        (["Var | (1) | (2)", "fin | −0.28*** (0.08) | −0.26*** (0.08)", "Obs | 638 | 638"], [], 1),
        (["Var | (1) | (2)", "sub | −4.48 ∗∗ (−1.99) | 0.57 ∗", "Obs | 638 | 638"], [], 1),
        (["| (1) | (2)", "Girls | 12 | 15", "Boys | 1.2 | 3.1"], [], 1),
        (["| (1) | (2)", "Girls | 12 | yes", "Boys | 1.2 | 3.1"], [], 1),
        (["| (1) | (2)", f"Aim | {'to read ' * 20} | N", "Boys | 1.2 | 3.1"], [], 1),
        (["| N | % |", "Born | | | –", "1939 | 29 | 2.5 |"], [], 1),
        (["| (1) | (2) | (3)", "Panel A | Sales | |", "lnA | 638.0 | 0.6 | 0.7"], [], 1),
        # No numbers follow.
        (["| (1) | (2)", "| North | South"], [], 1),
        (["| (1) | (2)", "Region | North | South", "Design | Survey | Trial"], [], 1),
        (["| DLT | | CLT", "ADJ | | acl |", "ADP | (*) | advcl | *"], [], 1),
    ],
)
def test_the_header_goes_on_until_every_column_has_a_name(rows, titles, header):
    cells = [[text.strip() for text in row.split("|")] for row in rows]
    spans = [(row, row, left, right, 0.9) for row, left, right in titles]
    assert complete_header(1, [*cells, cells[-1]], spans) == header


@pytest.mark.parametrize(
    ("rows", "merged", "header"),
    [
        # Titles over several columns, on one or two levels.
        (["Item | Girls | Girls", "| M | SD", "Age | 12.1 | 1.4"], [(0, 0, 1, 2)], 2),
        (
            ["| Phase 1 | Phase 1", "| Arm A | Arm B", "Var | Mean | Mean", "Age | 42.1 | 41.8"],
            [(0, 0, 1, 2)],
            3,
        ),
        # Every column has a name: the next row is data, also below an empty corner
        # or with a merged cell.
        (["| Setting | Design", "Study 1 | Online | Between", "Study 2 | Lab | Within"], [], 1),
        (
            ["Study | Setting | Design", "One | Online | Between", "One | Lab | Within"],
            [(1, 2, 0, 0)],
            1,
        ),
        # The title of a group of rows, in the first column or over all columns.
        (["| Girls | Boys", "Panel A: age | |", "Mean | 12.1 | 13.5"], [], 1),
        (["| Girls | Boys", "Age | Age | Age", "Mean | 12.1 | 13.5"], [(1, 1, 0, 2)], 1),
        (
            ["Item | Girls | Girls", "| M | SD", "Age | Age | Age", "Mean | 12.1 | 13.5"],
            [(0, 0, 1, 2), (2, 2, 0, 2)],
            2,
        ),
        # The title of the table stands above its names.
        (["Sample | Sample | Sample", "Item | M | SD", "Age | 12.1 | 1.4"], [(0, 0, 0, 2)], 2),
        # Column numbers are no names, but "1 2 3" below a title are.
        (["| (1) | (2)", "VARIABLES | N | mean", "lnA | 638.0 | 0.6"], [], 2),
        (["Item | Day | Day | Day", "| 1 | 2 | 3", "pH | 4.1 | 4.2 | 4.6"], [(0, 0, 1, 3)], 2),
        (["Item | Day | Day | Day", "pH | 4 | 2 | 6", "Salt | 4 | 2 | 6"], [(0, 0, 1, 3)], 1),
        # A first cell over two rows belongs to the header with both of them.
        (
            ["Country | Sex | Sex | Age", "Country | m | f | 20–39", "Oman | 1 | 0 | 2"],
            [(0, 1, 0, 0), (0, 0, 1, 2)],
            2,
        ),
        (
            ["Country | Age | Age", "Country | < 20 | 20–39", "Oman | 1 | 0"],
            [(0, 1, 0, 0), (0, 0, 1, 2)],
            2,
        ),
        # The second line of the names says what the numbers below are.
        (["Predictor | Rare | Common", "| OR (95% CI) | OR (95% CI)", "Age | 0.9 | 0.8"], [], 2),
        (["Theme | Quote | Source", "| Another quote | Diary", "Fear | A quote | Blog"], [], 1),
        (["Item | Girls | Boys", "| M (SD) | M (SD)", "Sizes | |", "Arm | 1.2 | 1.3"], [], 2),
        (["| Girls | Boys", "Item | (n = 50) | (n = 52)", "Age | 12.1 | 13.5"], [], 2),
        (["| Wage | Wage | Hours", "| (1) | (2) | (3)", "Age | 0.12 | 0.13 | 0.14"], [], 2),
        # A column that only the second line names, and one that has no name at all.
        (["Item | Standard | Standard |", "| score | error | p", "Age | 0.2 | 0.1 | .01"], [], 2),
        (["| Method | Dataset |", "Smith | CNN | Images |", "Jones | SVM | Texts |"], [], 1),
        # Below a title, numbers are names when nothing stands in front of them. Years are, too.
        (["| Dose | Dose | Dose", "| 0 | 10 | 50", "Alive | 99 | 80 | 40"], [(0, 0, 1, 3)], 2),
        (["| Year | Year", "Region | 2018 | 2021", "North | 100 | 200"], [(0, 0, 1, 2)], 2),
        (["| Room | Room", "Mean | .55 | .60", "SD | .17 | .21"], [(0, 0, 1, 2)], 1),
        # The label of several rows of a table, and one that begins beside the header.
        (
            ["Theme | Quotes | Quotes", "Fear | good | fine", "Fear | bad | poor", "Joy | a | b"],
            [(0, 0, 1, 2), (1, 2, 0, 0)],
            1,
        ),
        (
            ["Task | Score | Score", "Recall | Right | Right", "Recall | M | SD", "| 13.3 | 2.9"],
            [(0, 0, 1, 2), (1, 2, 0, 0), (1, 1, 1, 2)],
            3,
        ),
        # Dashes and plus signs stand for values.
        (
            ["Strain | 1 | 1", "Strain | Low | Low", "A | — | —", "B | + | ++"],
            [(0, 1, 0, 0), (0, 0, 1, 2), (1, 1, 1, 2)],
            2,
        ),
    ],
)
def test_the_header_ends_where_every_column_has_a_name(rows, merged, header):
    cells = [[text.strip() for text in row.split("|")] for row in rows]
    spans = [(*cell, 1.0) for cell in merged]
    assert detect_header_rows([*cells, cells[-1]], spans) == header


def test_a_cell_over_two_rows_is_not_cut_by_the_end_of_the_header():
    cells = [["", "(1)", "(2)"], ["Model", "N", "mean"], ["", "", ""], ["lnA", "638.0", "0.6"]]
    assert complete_header(1, cells, [(1, 2, 0, 0, 0.9)]) == 1


def test_a_needless_box_over_two_rows_hides_no_names():
    cells = [["Item", "Summer", "", "", ""], ["", "n", "%", "95%", "CI"]]
    cells += [["", "", "", "LL", "UL"], ["pH", "4", "4.2", "0.6", "0.9"]]
    titles = [(0, 0, 1, 4, 1.0), (1, 1, 3, 4, 1.0)]
    assert complete_header(1, cells, titles) == 3
    assert complete_header(1, cells, [*titles, (1, 2, 1, 2, 0.6)]) == 3


def test_the_text_layer_table_gets_the_complete_header():
    columns = [60.0, 260.0, 420.0]
    rows = [["", "(1)", "(2)"], ["VARIABLES", "N", "mean"], ["lnA", "638.0", "0.6"]]
    rows.append(["lnB", "638.0", "0.1"])
    lines = [[(text, x) for text, x in zip(row, columns, strict=True) if text] for row in rows]
    table = build_table_structure(_placed(lines, [100.0, 120.0, 140.0, 160.0]))
    assert table.grid == rows
    assert table.header_rows == 2


def test_a_title_over_ruled_columns_names_none_of_them():
    columns = [60.0, 260.0, 340.0, 480.0, 560.0]
    rows = [["", "1", "2", "3", "4"], ["pH", "4.3", "4.2", "0.6", "0.9"]]
    rows.append(["Salt", "1.3", "1.2", "0.1", "0.2"])
    lines = [[("Item", 60.0), ("Summer", 290.0), ("Winter", 510.0)]]
    lines += [[(text, x) for text, x in zip(row, columns, strict=True) if text] for row in rows]
    rules = [RulingLine("h", x, 115.0, x + 150.0, 115.0) for x in (250.0, 470.0)]
    table = build_table_structure(_placed(lines, [100.0, 120.0, 140.0, 160.0]), rules=rules)
    assert table.grid == [["Item", "Summer", "Summer", "Winter", "Winter"], *rows]
    assert table.header_rows == 2


def _table(grid, header_rows):
    rows = ["".join(f"<td>{text}</td>" for text in row) for row in grid]
    html = "<table>" + "".join(f"<tr>{row}</tr>" for row in rows) + "</table>"
    return retag_table_header_rows(RebuiltTable(html, grid, 0), header_rows)


@pytest.mark.parametrize("names", [["Model", "N", "mean"], ["Model", "Mean", "SD"]])
def test_the_lines_of_the_text_layer_decide_when_the_model_joined_them(names):
    grid = [["", "Girls", "Boys"], names, ["lnA", "638.0", "0.6"], ["lnB", "1", "2"]]
    joined = [[f"{a} {b}".strip() for a, b in zip(*grid[:2], strict=True)], *grid[2:]]
    model = TatrPrediction(
        _table(joined, 1),
        n_rows=4,
        n_cols=3,
        header_rows=1,
        n_raw_preds=10,
        char_coverage=1.0,
    )
    words = [(text, 0.1, 0.1, 0.2, 0.2) for row in grid for text in row if text]
    table, _, used = arbitrate_table_structure(_table(grid, 1), model, words_rel=words)
    assert used and table.header_rows == 2
    assert table.html.count("<th>") == 6
