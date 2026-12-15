"""The text-layer table builder against what real text layers do to its measures.

Every table here is hand-built from glyph boxes: no PDF, no layout model, no
OCR model. The boxes are tight, as PDFium gives them, set in points on an A4
page and then mapped to the 0..1000 layout space the builder reads, where a
unit across the page is shorter than a unit down it.
"""

from __future__ import annotations

from bibr.ocr.text_layer_tables import build_table_grid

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
