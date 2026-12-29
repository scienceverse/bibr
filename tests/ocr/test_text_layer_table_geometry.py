"""The text-layer table builder against what real text layers do to its measures.

Every table here is hand-built from glyph boxes: no PDF, no layout model, no
OCR model. The boxes are tight, as PDFium gives them, set in points on an A4
page and then mapped to the 0..1000 layout space the builder reads, where a
unit across the page is shorter than a unit down it.
"""

from __future__ import annotations

import re

from bibr.ocr.text_layer_tables import (
    _drop_leader_rules,
    build_table_grid,
    prepare_table_words,
)

_PAGE_W, _PAGE_H = 595.0, 842.0
_SPACE = (" ", 0.0, 0.0, 0.0, 0.0)
_ASCENDERS = set("bdfhklt") | set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_DESCENDERS = set("gjpqy")
# A 7 pt face with a low x-height: an "a" is 3.3 pt tall, a "d" stands 1.9 pt over it
# and a "y" hangs 1.8 pt under.
_X_HEIGHT, _RISE, _DROP, _ADVANCE = 3.3, 1.9, 1.8, 3.4
_MARK, _MARK_ADVANCE = 0.7, 1.6
_PITCH = 9.0


def _word(word: str, x: float, baseline: float) -> list:
    """*word* as tight glyph boxes in points (y down), from *x* on *baseline*."""
    glyphs = []
    for ch in word:
        if ch in ".,":
            glyphs.append((ch, x + 0.3, baseline - _MARK, x + 0.3 + _MARK, baseline))
            x += _MARK_ADVANCE
            continue
        top = baseline - _X_HEIGHT - (_RISE if ch in _ASCENDERS else 0.0)
        bottom = baseline + (_DROP if ch in _DESCENDERS else 0.0)
        glyphs.append((ch, x, top, x + _ADVANCE - 0.5, bottom))
        x += _ADVANCE
    return glyphs


def _cell(text: str, x: float, baseline: float) -> list:
    chars: list = []
    for word in text.split(" "):
        chars += _word(word, x, baseline) + [_SPACE]
        x += _ADVANCE * (len(word) + 1)
    return chars


def _table(rows: list[list[tuple[str, float]]], *, top: float = 100.0) -> list:
    chars: list = []
    for k, cells in enumerate(rows):
        for text, x in cells:
            chars += _cell(text, x, top + _PITCH * k)
    return chars


def _upright(chars: list) -> list:
    """Points to layout space, the table printed upright."""
    return [
        g if g[0] == " " else (g[0], g[1] / _PAGE_W * 1000, g[2] / _PAGE_H * 1000,
                               g[3] / _PAGE_W * 1000, g[4] / _PAGE_H * 1000)
        for g in chars
    ]  # fmt: skip


def _turned(chars: list) -> list:
    """Points to layout space, the table printed turned a quarter anticlockwise."""
    return [
        g if g[0] == " " else (g[0], g[2] / _PAGE_W * 1000, (_PAGE_H - g[3]) / _PAGE_H * 1000,
                               g[4] / _PAGE_W * 1000, (_PAGE_H - g[1]) / _PAGE_H * 1000)
        for g in chars
    ]  # fmt: skip


def _grid(chars: list) -> list[list[str]]:
    built = build_table_grid(chars)
    assert built is not None
    return built[1]


_PROSE_ROWS = [
    [("measure", 60), ("main outcome seen", 200)],
    [("an uneven delivery", 60), ("some never recover", 200)],
    [("a common cause", 60), ("can produce a severe one", 200)],
    [("our own review", 60), ("a zone seen every day", 200)],
    [("an easy case", 60), ("more or less the same", 200)],
]


def test_a_letter_standing_over_or_hanging_under_the_line_stays_in_its_word():
    chars = _table(_PROSE_ROWS)
    # Most glyphs are as low as an "a": the median glyph is, and half of it is less
    # than the centre of a "y" sits under that of "deliver", or a "d" over "pro".
    heights = sorted(g[4] - g[2] for g in chars if g[0] != " ")
    assert abs(heights[len(heights) // 2] - _X_HEIGHT) < 1e-6

    grid = _grid(_upright(chars))

    assert grid[1] == ["an uneven delivery", "some never recover"]
    assert grid[2] == ["a common cause", "can produce a severe one"]
    assert grid[3] == ["our own review", "a zone seen every day"]
    assert len(grid) == 5


def test_the_chars_of_one_ligature_glyph_stay_in_their_word():
    chars = _table([[("area", 60), ("outcome", 200)], [("nerve", 60), ("same", 200)]])
    y = 100.0 + 2 * _PITCH
    # "fibrous": the text layer gives the one "fi" glyph as "f" and "i" with its box.
    fi = (60.0, y - _X_HEIGHT - _RISE, 64.5, y)
    chars += [("f", *fi), ("i", *fi)] + _word("brous", 65.0, y) + [_SPACE]
    chars += _cell("scarred", 200, y)
    y += _PITCH
    # "baffle": the three chars of one "ffl" glyph, mid-word.
    ffl = (66.8, y - _X_HEIGHT - _RISE, 74.0, y)
    chars += _word("ba", 60, y) + [("f", *ffl), ("f", *ffl), ("l", *ffl)]
    chars += _word("e", 74.5, y) + [_SPACE] + _cell("worse", 200, y)

    grid = _grid(_upright(chars))

    assert grid[2] == ["fibrous", "scarred"]
    assert grid[3] == ["baffle", "worse"]


def test_a_line_starting_right_under_the_end_of_a_word_is_not_joined_to_it():
    chars: list = []
    # Leading as tight as type is set: the second line starts where the first ends,
    # the text layer has no space between them, and only its height keeps it apart.
    chars += _word("dog", 60, 100.0) + _word("yak", 60 + 3 * _ADVANCE, 100.0 + 7.0) + [_SPACE]
    chars += _cell("12", 200, 100.0) + _cell("34", 200, 107.0)
    for k in range(2, 6):
        chars += _cell("cat", 60, 100.0 + 7.0 * k) + _cell("56", 200, 100.0 + 7.0 * k)

    grid = _grid(_upright(chars))

    assert grid[0] == ["dog", "12"]
    assert grid[1] == ["yak", "34"]


_NUMBER_ROWS = [
    [("Dose", 60), ("Low", 140), ("Mid", 220), ("High", 300)],
    *[[(f"d{k}", 60), (f"0.{k}1", 140), (f"1.{k}2", 220), (f"2.{k}3", 300)] for k in range(1, 8)],
]


def test_a_turned_table_of_decimals_is_read_upright():
    chars = _table(_NUMBER_ROWS)
    # Every number has a point at the foot of its line: a step across the line to it
    # and one back. Turned, those are most of the steps the table has.
    upright, turned = _grid(_upright(chars)), _grid(_turned(chars))

    assert upright[1] == ["d1", "0.11", "1.12", "2.13"]
    assert turned == upright


def _dotted_rule(y: float, *, x0: float = 56.0, x1: float = 330.0, pitch: float = 3.0) -> list:
    dots = []
    x = x0
    while x < x1:
        dots += [(".", x, y - _MARK, x + _MARK, y), _SPACE]
        x += pitch
    return dots


def _ruled(rows: list[list[tuple[str, float]]]) -> list:
    chars: list = []
    for k, cells in enumerate(rows):
        chars += _table([cells], top=100.0 + _PITCH * k)
        chars += _dotted_rule(100.0 + _PITCH * k + 3.0)
    return chars


def test_rules_set_as_rows_of_dots_do_not_tear_the_table_apart():
    ruled = _ruled(_NUMBER_ROWS)
    # There are far more dots than letters and digits.
    assert sum(g[0] == "." for g in ruled) > 5 * sum(g[0] not in ". " for g in ruled)

    grid = _grid(_upright(ruled))

    assert grid == _grid(_upright(_table(_NUMBER_ROWS)))
    assert not any(re.fullmatch(r"[. ]+", cell) for row in grid for cell in row)


def test_rules_of_dots_set_a_space_apart_are_rules_too():
    chars: list = []
    for k, cells in enumerate(_NUMBER_ROWS):
        chars += _table([cells], top=100.0 + _PITCH * k)
        chars += _dotted_rule(100.0 + _PITCH * k + 3.0, pitch=4.0)

    assert _grid(_upright(chars)) == _grid(_upright(_table(_NUMBER_ROWS)))


def test_dotted_rules_of_a_turned_table_are_dropped_too():
    assert _grid(_turned(_ruled(_NUMBER_ROWS))) == _grid(_upright(_table(_NUMBER_ROWS)))


def test_one_dash_per_cell_down_a_column_is_not_a_rule():
    # Column by column, as some text layers are ordered: eight dashes in a row of
    # the text layer, each a row's height from the one before.
    labels: list = []
    dashes: list = []
    values: list = []
    for k in range(8):
        y = 100.0 + _PITCH * k
        labels += _cell(f"row{k}", 60, y)
        dashes += [("-", 140.0, y - 2.0, 142.0, y - 1.4), _SPACE]
        values += _cell(f"{k}.5", 220, y)
    chars = _upright(labels + dashes + values)

    assert _drop_leader_rules(chars) == chars
    assert [row[1] for row in _grid(chars)] == ["-"] * 8


def test_a_run_of_dashes_set_against_text_is_text():
    chars = _table(_NUMBER_ROWS)
    y = 100.0 + _PITCH * len(_NUMBER_ROWS)
    # A gapped sequence, and dot leaders that run on from a word.
    chars += _word("acgt", 60, y)
    chars += [("-", 73.6 + _ADVANCE * k, y - 2.0, 76.0 + _ADVANCE * k, y - 1.4) for k in range(8)]
    chars += _word("acgt", 73.6 + _ADVANCE * 8, y) + [_SPACE]
    chars += _word("etc", 220, y)
    chars += [(".", 231.0 + 1.6 * k, y - _MARK, 231.0 + 1.6 * k + _MARK, y) for k in range(9)]
    chars = _upright(chars)

    assert _drop_leader_rules(chars) == chars
    assert _grid(chars)[-1][0] == "acgt--------acgt"


def test_a_few_dots_in_a_cell_are_text():
    chars = _table(_NUMBER_ROWS)
    y = 100.0 + _PITCH * len(_NUMBER_ROWS)
    chars += _word("etc", 60, y)
    chars += [(".", 71.0 + 1.5 * k, y - _MARK, 71.0 + 1.5 * k + _MARK, y) for k in range(3)]
    chars = _upright(chars)

    assert _drop_leader_rules(chars) == chars


def test_upright_table_with_dense_vertical_headers_and_sparse_body_is_not_turned():
    # Six rotated vertical headers (including decimal dots) outweigh the sparse
    # upright stub words and single-symbol body cells by raw step count, yet
    # the table is upright and must collapse into Law 1.23 .. Law 6.78 headers.
    headers = [
        ("Law 1.23", 180.0),
        ("Law 2.34", 220.0),
        ("Law 3.45", 260.0),
        ("Law 4.56", 300.0),
        ("Law 5.67", 340.0),
        ("Law 6.78", 380.0),
    ]
    chars: list = []
    for text, x in headers:
        y = 160.0
        for ch in text:
            if ch == " ":
                chars.append(_SPACE)
                y -= _ADVANCE
                continue
            if ch == ".":
                chars.append((".", x - _MARK, y - _MARK, x, y))
                y -= _MARK_ADVANCE
                continue
            chars.append((ch, x - _X_HEIGHT, y - _ADVANCE + 0.5, x, y))
            y -= _ADVANCE
        chars.append(_SPACE)
    # Short horizontal stub labels plus single-symbol body cells under each header.
    chars += _cell("ZoneA", 60.0, 190.0)
    chars += _cell("ZoneB", 60.0, 210.0)
    for _, x in headers:
        chars += _cell("x", x - 2.0, 190.0)
        chars += _cell("-", x - 2.0, 210.0)
    grid = _grid(_upright(chars))

    assert grid[0] == ["", "Law 1.23", "Law 2.34", "Law 3.45", "Law 4.56", "Law 5.67", "Law 6.78"]
    assert grid[1] == ["ZoneA", "x", "x", "x", "x", "x", "x"]
    assert grid[2] == ["ZoneB", "-", "-", "-", "-", "-", "-"]


def test_words_on_a_wide_page_are_no_upright_headers():
    # The centres of the letters "get" rise from one to the next, and on a wide page they
    # stand few layout units apart. A cell of two lines stands half a line above and below
    # its row.
    chars = _table([[("Living", 60.0), ("Aim", 200.0), ("People", 320.0)]])
    for y, number in ((120.0, "25817"), (145.0, "10482"), (170.0, "99312")):
        chars += _cell("Together", 60.0, y)
        chars += _cell("Budget", 200.0, y - _PITCH / 2) + _cell("target", 200.0, y + _PITCH / 2)
        chars += _cell(number, 320.0, y)
    wide = [
        g if g[0] == " " else (g[0], g[1] / _PAGE_H * 1000, g[2] / _PAGE_W * 1000,
                               g[3] / _PAGE_H * 1000, g[4] / _PAGE_W * 1000)
        for g in chars
    ]  # fmt: skip
    words = [word.text for word in prepare_table_words(wide, _PAGE_W / _PAGE_H).words]

    assert words == [
        *("Living", "Aim", "People"),
        *("Together", "Budget", "target", "25817"),
        *("Together", "Budget", "target", "10482"),
        *("Together", "Budget", "target", "99312"),
    ]


def test_turned_table_with_two_glyph_horizontal_subscripts_still_rotates():
    # Two 2-glyph horizontal tokens on distinct y-bands inside a genuinely
    # turned table must not trigger upright classification.
    chars = _table(_NUMBER_ROWS)
    turned = _turned(chars)
    # Add two tiny 2-glyph horizontal subscripts in layout coordinates at distinct y-bands.
    turned += [
        ("i", 120.0, 210.0, 124.0, 215.0),
        ("j", 124.5, 210.0, 128.5, 215.0),
        _SPACE,
        ("a", 120.0, 310.0, 124.0, 315.0),
        ("b", 124.5, 310.0, 128.5, 315.0),
        _SPACE,
    ]
    from bibr.ocr.text_layer_tables import _rotation

    vis = [g for g in turned if g[0] and not g[0].isspace()]
    assert _rotation(vis) == 1
