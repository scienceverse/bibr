import ctypes
import io
import json
import unicodedata
from pathlib import Path

import pypdfium2
import pypdfium2.raw as pdfium_raw
import pytest

from bibr.ocr.native_text import (
    _build_page_char_records,
    _has_disallowed_control_char,
    _is_native_text_usable,
    _normalized_bbox_to_pdf_points,
    _printable_ratio,
    _printed_capitals,
    _reconstruct_text_from_records,
    fill_font_metadata,
    fill_regions_from_native_text,
    get_native_text_in_bbox,
)

FIXTURE_PDF = Path(__file__).parent / "fixtures" / "native_text_sample.pdf"
PUA_SOURCE_FIXTURE = Path(__file__).parent / "fixtures" / "native_text_pua.json"


class _FakeTextPage:
    raw = object()

    def __init__(self, boxes):
        self._boxes = boxes

    def count_chars(self):
        return len(self._boxes)

    def get_charbox(self, index):
        return self._boxes[index]


def test_page_char_records_combine_utf16_surrogate_pair(monkeypatch):
    code_units = [0xD835, 0xDC46]
    monkeypatch.setattr(
        pypdfium2.raw,
        "FPDFText_GetUnicode",
        lambda _raw, index: code_units[index],
    )

    records = _build_page_char_records(_FakeTextPage([(0.0, 0.0, 2.0, 2.0), (2.0, 0.0, 4.0, 2.0)]))

    assert records == [("𝑆", 2.0, 1.0, False)]
    assert all(unicodedata.category(ch) != "Cs" for ch, *_rest in records)
    assert records[0][0].encode("utf-8") == b"\xf0\x9d\x91\x86"


@pytest.mark.parametrize("code_unit", [0xD835, 0xDC46])
def test_page_char_records_replace_unpaired_surrogate(monkeypatch, code_unit):
    monkeypatch.setattr(
        pypdfium2.raw,
        "FPDFText_GetUnicode",
        lambda _raw, _index: code_unit,
    )

    records = _build_page_char_records(_FakeTextPage([(1.0, 2.0, 3.0, 4.0)]))

    assert records == [("\ufffd", 2.0, 3.0, False)]


class _BoxTextPage:
    """Fake textpage serving recorded ``(char, tight box, loose box)`` triples."""

    raw = object()

    def __init__(self, chars):
        self._chars = chars

    def count_chars(self):
        return len(self._chars)

    def get_charbox(self, index, loose=False):
        return self._chars[index][2 if loose else 1]


def _line_text(monkeypatch, chars, left, bottom, right, top):
    monkeypatch.setattr(
        pypdfium2.raw, "FPDFText_GetUnicode", lambda _raw, index: ord(chars[index][0])
    )
    # The recorded spaces count as printed ones.
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_IsGenerated", lambda _raw, _index: 0)
    records = _build_page_char_records(_BoxTextPage(chars))
    return _reconstruct_text_from_records(records, left, bottom, right, top)


# Char boxes recorded with pypdfium2 from the dev-set PDFs each comment describes.
_SEX_TRAFFICKING = [  # a born-digital title: "ffi" ligature, then a space inside it
    ("S", (43.64, 527.02, 58.56, 548.3), (42.52, 522.23, 59.52, 549.14)),
    ("e", (60.64, 527.13, 73.8, 541.16), (59.74, 522.23, 74.36, 549.14)),
    ("x", (74.33, 527.41, 89.64, 540.82), (74.08, 522.23, 89.78, 549.14)),
    (" ", (89.78, 527.41, 97.06, 527.44), (89.78, 522.23, 97.06, 549.14)),
    ("T", (97.23, 527.41, 117.14, 548.16), (97.06, 522.23, 117.31, 549.14)),
    ("r", (116.47, 527.41, 128.28, 541.13), (115.77, 522.23, 128.42, 549.14)),
    ("a", (129.24, 527.21, 143.71, 541.13), (128.14, 522.23, 143.71, 549.14)),
    ("f", (144.3, 527.41, 168.52, 548.97), (143.6, 522.23, 169.22, 549.14)),
    ("f", (144.3, 527.41, 168.52, 548.97), (143.6, 522.23, 169.22, 549.14)),
    ("i", (144.3, 527.41, 168.52, 548.97), (143.6, 522.23, 169.22, 549.14)),
    (" ", (152.14, 527.41, 159.42, 527.44), (152.14, 522.23, 159.42, 549.14)),
    ("c", (170.12, 527.13, 183.16, 541.16), (169.22, 522.23, 183.44, 549.14)),
    ("k", (183.78, 527.41, 199.82, 549.0), (183.22, 522.23, 200.1, 549.14)),
    ("i", (200.92, 527.41, 208.45, 547.79), (200.08, 522.23, 209.15, 549.14)),
    ("n", (209.82, 527.41, 225.72, 541.18), (209.12, 522.23, 226.28, 549.14)),
    ("g", (226.68, 521.44, 242.44, 541.24), (226.26, 521.44, 242.44, 549.14)),
]
_SOFI_OKSANEN = [  # same PDF, page 3: the space after a word-final "fi" ligature is real
    ("S", (88.91, 612.5, 94.1, 619.84), (88.41, 610.81, 94.63, 619.84)),
    ("o", (95.19, 612.5, 99.53, 617.75), (94.63, 610.81, 100.09, 619.78)),
    ("f", (100.36, 612.62, 105.28, 619.9), (100.04, 610.81, 106.24, 619.9)),
    ("i", (100.36, 612.62, 105.28, 619.9), (100.04, 610.81, 106.24, 619.9)),
    (" ", (103.14, 612.62, 105.29, 612.63), (103.14, 610.81, 105.29, 619.78)),
    ("O", (108.97, 612.5, 114.39, 619.84), (108.39, 610.81, 114.97, 619.84)),
    ("k", (115.96, 612.62, 120.15, 619.84), (114.97, 610.81, 120.33, 619.84)),
]
_OF_PERVASIVE = [  # a paper's abstract: an italic "f" hangs over the space
    ("o", (461.81, 363.21, 465.7, 367.34), (461.55, 360.55, 466.05, 372.52)),
    ("f", (464.49, 361.38, 470.28, 369.65), (464.49, 360.55, 470.28, 372.52)),
    (" ", (468.55, 363.31, 470.8, 363.32), (468.55, 360.55, 470.8, 372.52)),
    ("p", (469.59, 361.39, 474.83, 367.34), (469.59, 360.55, 475.08, 372.52)),
    ("e", (475.35, 363.21, 478.95, 367.34), (475.08, 360.55, 479.07, 372.52)),
]
_MODEL_ANALYSIS = [  # same PDF, title, last line
    ("M", (190.76, 626.86, 210.12, 643.09), (190.4, 619.74, 210.41, 648.49)),
    ("O", (211.78, 626.65, 224.16, 643.33), (210.41, 619.74, 225.53, 648.49)),
    ("D", (225.92, 626.86, 239.74, 643.09), (225.53, 619.74, 241.11, 648.49)),
    ("E", (241.49, 626.86, 252.89, 643.09), (241.11, 619.74, 254.02, 648.49)),
    ("L", (254.43, 626.86, 265.37, 643.09), (254.02, 619.74, 266.04, 648.49)),
    (" ", (266.04, 626.86, 273.17, 626.89), (266.04, 619.74, 273.17, 648.49)),
    ("A", (272.96, 626.86, 289.88, 643.33), (272.96, 619.74, 289.88, 648.49)),
    ("N", (290.12, 626.86, 305.38, 643.09), (289.64, 619.74, 305.64, 648.49)),
]
_AFTER_A_COMMA = [  # another paper's byline: a comma hangs below the baseline
    ("i", (111.25, 323.24, 113.49, 330.28), (110.96, 320.17, 113.74, 333.64)),
    ("n", (114.02, 323.24, 118.92, 327.91), (113.96, 320.17, 118.96, 333.64)),
    ("a", (119.42, 323.16, 123.48, 327.91), (119.06, 320.17, 123.5, 333.64)),
    ("1", (123.82, 326.57, 125.34, 330.57), (123.14, 324.78, 126.05, 332.63)),
    (",", (126.25, 325.6, 127.09, 327.15), (125.93, 324.78, 127.39, 332.63)),
    ("2", (127.69, 326.57, 130.24, 330.57), (127.57, 324.78, 130.48, 332.63)),
    (",", (131.2, 321.58, 132.65, 324.23), (130.66, 320.17, 133.16, 333.64)),
    (" ", (133.16, 323.24, 135.66, 323.25), (133.16, 320.17, 135.66, 333.64)),
    ("R", (135.83, 323.24, 142.42, 329.96), (135.66, 320.17, 142.42, 333.64)),
    (".", (143.18, 323.11, 144.26, 324.2), (142.47, 320.17, 144.97, 333.64)),
    ("I", (145.19, 323.24, 148.03, 329.96), (144.94, 320.17, 148.27, 333.64)),
]
_AFTER_A_QUOTE = [  # another paper's table title: a closing quote sits high
    ("t", (416.37, 587.09, 420.06, 594.55), (416.16, 584.76, 420.7, 595.73)),
    ("a", (421.22, 587.08, 426.48, 592.52), (420.7, 584.76, 426.55, 595.73)),
    ("n", (426.93, 587.2, 432.78, 592.46), (426.55, 584.76, 433.04, 595.73)),
    ("t", (432.93, 587.09, 436.61, 594.55), (432.72, 584.76, 437.26, 595.73)),
    ("”", (437.39, 592.03, 441.19, 595.5), (437.26, 584.76, 441.19, 595.73)),
    (" ", (446.03, 587.19, 446.03, 587.19), (446.03, 587.19, 446.03, 587.19)),
    ("o", (446.38, 587.09, 451.52, 592.53), (446.03, 584.76, 451.88, 595.73)),
    ("r", (452.22, 587.2, 456.1, 592.46), (451.88, 584.76, 456.42, 595.73)),
    (" ", (460.32, 587.19, 460.32, 587.19), (460.32, 587.19, 460.32, 587.19)),
    ("H", (460.81, 587.2, 468.59, 595.36), (460.32, 584.76, 469.08, 595.73)),
]

# A body line set with LaTeX (recorded from a dev-set PDF): a bracketed
# superscript citation, then the space pdfium generates on the superscript's
# own raised baseline.
_SENSING_WHERE = [
    ("i", (420.7, 548.37, 422.84, 554.53), (420.51, 546.07, 423.04, 555.09)),
    ("n", (423.23, 548.37, 428.07, 552.54), (423.04, 546.07, 428.24, 555.09)),
    ("g", (428.54, 546.08, 432.61, 552.54), (428.24, 546.07, 432.79, 555.09)),
    (",", (433.29, 547.19, 434.49, 549.3), (432.79, 546.07, 435.03, 555.09)),
    ("[", (435.44, 550.06, 436.35, 555.46), (435.03, 549.98, 436.52, 555.99)),
    ("7", (437.36, 551.24, 439.81, 555.62), (437.03, 549.98, 440.02, 555.99)),
    ("]", (440.69, 550.06, 441.6, 555.46), (440.52, 549.98, 442.01, 555.99)),
    (" ", (440.77, 551.51, 440.77, 551.51), (440.77, 551.51, 440.77, 551.51)),
    ("w", (444.98, 548.26, 451.31, 552.43), (444.98, 546.07, 451.31, 555.09)),
    ("h", (451.38, 548.37, 456.22, 554.98), (451.31, 546.07, 456.4, 555.09)),
    ("e", (456.69, 548.26, 460.25, 552.54), (456.4, 546.07, 460.53, 555.09)),
]
# A line of a scan's text layer (recorded from a dev-set PDF): the spaces sit
# on the baseline, above the short descenders of "y" and "p".
_OS_Y_DE_PUBLIC = [
    ("o", (311.04, 362.9, 315.3, 367.49), (310.51, 360.58, 315.85, 371.09)),
    ("s", (315.93, 362.95, 319.77, 367.47), (315.18, 360.58, 320.52, 371.09)),
    (" ", (320.52, 363.06, 325.86, 363.07), (320.52, 360.58, 325.86, 371.09)),
    ("y", (322.49, 361.5, 327.7, 367.32), (322.43, 360.58, 327.77, 371.09)),
    (" ", (327.77, 363.06, 333.11, 363.07), (327.77, 360.58, 333.11, 371.09)),
    ("d", (331.85, 362.92, 336.71, 369.35), (331.61, 360.58, 336.95, 371.09)),
    ("e", (337.69, 362.95, 341.9, 367.53), (337.13, 360.58, 342.47, 371.09)),
    (" ", (342.47, 363.06, 347.81, 363.07), (342.47, 360.58, 347.81, 371.09)),
    ("p", (344.73, 361.5, 349.59, 367.4), (344.67, 360.58, 350.01, 371.09)),
    ("u", (349.51, 362.92, 354.33, 367.32), (349.25, 360.58, 354.59, 371.09)),
    ("b", (354.01, 362.92, 359.0, 369.35), (353.84, 360.58, 359.18, 371.09)),
]
# The end of a reference line in a scan's text layer (recorded from a dev-set
# PDF): pdfium generates the space after "London." with no line break, so the
# glyph after it opens the next line.
_LONDON_THEN_MILES = [
    ("n", (473.41, 692.34, 476.99, 696.54), (473.25, 689.98, 477.16, 699.97)),
    (".", (478.66, 692.21, 479.58, 693.38), (477.16, 689.98, 481.08, 699.97)),
    (" ", (482.86, 692.34, 482.86, 692.34), (482.86, 692.34, 482.86, 692.34)),
    ("M", (308.28, 685.98, 311.37, 691.43), (308.16, 683.57, 311.49, 693.77)),
    ("i", (312.02, 685.98, 314.29, 692.35), (311.49, 683.57, 314.82, 693.77)),
]


def test_space_drawn_inside_a_ligature_does_not_split_the_word(monkeypatch):
    text = _line_text(monkeypatch, _SEX_TRAFFICKING, 0, 500, 400, 560)

    assert text == "Sex Trafficking"


def test_code_point_past_unicode_after_a_ligature_space_reads_as_a_replacement(monkeypatch):
    # A broken ToUnicode map can hand pdfium a code point above U+10FFFF. The
    # inner-space check reads the glyph after the space as well; it must see
    # the replacement glyph the page records keep, not raise and send the page
    # to OCR.
    codes = [ord(ch) for ch, _tight, _loose in _SEX_TRAFFICKING]
    codes[11] = 0x110000  # the "c" after the space inside the "ffi" ligature
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_GetUnicode", lambda _raw, index: codes[index])
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_IsGenerated", lambda _raw, _index: 0)

    records = _build_page_char_records(_BoxTextPage(_SEX_TRAFFICKING))

    assert _reconstruct_text_from_records(records, 0, 500, 400, 560) == "Sex Traffi\ufffdking"


def test_word_space_after_a_word_final_ligature_is_kept(monkeypatch):
    text = _line_text(monkeypatch, _SOFI_OKSANEN, 0, 600, 400, 630)

    assert text == "Sofi Ok"


def test_space_under_an_italic_f_overhang_is_kept(monkeypatch):
    text = _line_text(monkeypatch, _OF_PERVASIVE, 400, 350, 560, 380)

    assert text == "of pe"


def test_flat_space_box_stays_with_its_line(monkeypatch):
    # The title region's bottom edge (626.91 pt) sits just above the
    # baseline the space box is flat on, below the letters' centres.
    text = _line_text(monkeypatch, _MODEL_ANALYSIS, 78.236, 626.91, 493.795, 728.702)

    assert text == "MODEL AN"


def test_flat_space_box_is_not_lowered_to_a_comma_below_the_baseline(monkeypatch):
    # The byline region's bottom edge (323.15 pt) sits between the comma's
    # centre and the baseline: the comma falls out, the space after it stays.
    text = _line_text(monkeypatch, _AFTER_A_COMMA, 65.48, 323.15, 516.1, 346.96)

    assert text == "ina1,2 R.I"


def test_flat_space_box_is_not_raised_to_a_quote_above_the_baseline(monkeypatch):
    # The table title region's top edge (591.62 pt) sits between the letters'
    # centres and the closing quote's: the quote falls out, the space after it
    # stays.
    text = _line_text(monkeypatch, _AFTER_A_QUOTE, 110.77, 538.56, 497.56, 591.62)

    assert text == "tant or H"


def test_space_after_a_superscript_is_not_raised_above_the_letters_after_it(monkeypatch):
    # A region top edge (552.0 pt) that cuts the superscript citation off the
    # line, above the space's own centre and the letters': the citation falls
    # out, the space between the words stays.
    text = _line_text(monkeypatch, _SENSING_WHERE, 400.0, 540.0, 480.0, 552.0)

    assert text == "ing, whe"


def test_space_before_a_descender_stays_with_the_glyph_before_it(monkeypatch):
    # The region's bottom edge (364.5 pt) cuts the descenders of "y" and "p"
    # off the line, above the spaces' baseline. A space on the line's baseline
    # still rises to the glyph before it, whatever the glyph after it.
    text = _line_text(monkeypatch, _OS_Y_DE_PUBLIC, 290.0, 364.5, 380.0, 380.0)

    assert text == "os de ub"


def test_space_before_the_next_line_stays_with_the_glyph_before_it(monkeypatch):
    # The glyph after the space is on the line below, so the space is not on
    # a raised baseline: it still rises to the full stop, above the region's
    # bottom edge (692.5 pt).
    text = _line_text(monkeypatch, _LONDON_THEN_MILES, 460.0, 692.5, 490.0, 705.0)

    assert text == "n. "


_GLYPH_W = 5.0
_GLYPH_H = 10.0


def _generated_space_lines(lines, *, stray, left=100.0, top=700.0):
    """Lines of 5-pt glyphs whose word gaps are pdfium-generated spaces.

    Each space is a flat box on the baseline; the first *stray* of them lie
    150 pt past their gap, beyond the end of the line, the rest in their gap.
    Returns ``(chars, generated)``: the recorded triples and the indexes of
    the generated spaces. Lines are 20 pt apart, separated by a line break.
    """
    chars, generated = [], set()
    for row, line in enumerate(lines):
        y = top - 20.0 * row
        x = left
        for ch in line:
            if ch == " ":
                at = x + (150.0 if len(generated) < stray else 1.0)
                generated.add(len(chars))
                chars.append((" ", (at, y, at, y), (at, y - 2.0, at, y + _GLYPH_H)))
                x += 3.0
                continue
            box = (x, y, x + _GLYPH_W, y + _GLYPH_H)
            chars.append((ch, box, (x, y - 2.0, x + _GLYPH_W, y + _GLYPH_H)))
            x += _GLYPH_W + 0.5
        chars.append(("\n", None, None))
    return chars, generated


def _generated_space_records(monkeypatch, chars, generated):
    monkeypatch.setattr(
        pypdfium2.raw, "FPDFText_GetUnicode", lambda _raw, index: ord(chars[index][0])
    )
    monkeypatch.setattr(
        pypdfium2.raw, "FPDFText_IsGenerated", lambda _raw, index: int(index in generated)
    )
    return _build_page_char_records(_BoxTextPage(chars))


# Invented words, four gaps per line: six lines hold 24 generated spaces.
_STRAY_SPACE_LINES = [
    "brel tomo vask quil rend",
    "sorn plim adet voru kesh",
    "mant ilso trev bonu cald",
    "fesk orim lupa gant wern",
    "dosi hark mepu tolv zenk",
    "rasp ulmo biko feln sart",
]
# The first line ends at x = 100 + 20 * 5.5 + 4 * 3 = 222 pt.
_FIRST_LINE = (99.0, 699.0, 222.0, 711.0)


def test_page_of_stray_generated_spaces_puts_them_after_the_glyph_before_them(monkeypatch):
    # Every generated space lies 150 pt past its gap, outside the line's region:
    # without the repair the words of a region run together.
    chars, generated = _generated_space_lines(_STRAY_SPACE_LINES, stray=24)

    records = _generated_space_records(monkeypatch, chars, generated)

    assert _reconstruct_text_from_records(records, *_FIRST_LINE) == "brel tomo vask quil rend"


def test_moved_generated_space_still_rises_to_its_line(monkeypatch):
    # The region's bottom edge lies between the baseline the flat space box
    # sits on and the letters' centres; the moved space is raised with its line.
    chars, generated = _generated_space_lines(_STRAY_SPACE_LINES, stray=24)

    records = _generated_space_records(monkeypatch, chars, generated)
    left, _bottom, right, top = _FIRST_LINE

    assert _reconstruct_text_from_records(records, left, 703.0, right, top) == (
        "brel tomo vask quil rend"
    )


def test_a_few_stray_generated_spaces_stay_where_pdfium_put_them(monkeypatch):
    # 19 stray spaces are too few to say the page boxes its spaces wrongly.
    chars, generated = _generated_space_lines(_STRAY_SPACE_LINES, stray=19)

    records = _generated_space_records(monkeypatch, chars, generated)

    assert _reconstruct_text_from_records(records, *_FIRST_LINE) == "breltomovaskquilrend"


def test_stray_generated_spaces_on_a_page_of_mostly_placed_ones_stay(monkeypatch):
    # 20 stray spaces of 28: fewer than 80% of the page's generated spaces.
    chars, generated = _generated_space_lines(
        [*_STRAY_SPACE_LINES, "pelo dun riva wesk sond"], stray=20
    )
    assert len(generated) == 28

    records = _generated_space_records(monkeypatch, chars, generated)

    assert _reconstruct_text_from_records(records, *_FIRST_LINE) == "breltomovaskquilrend"


def test_generated_spaces_out_of_place_gate():
    from bibr.ocr.native_text import _generated_spaces_misplaced

    assert _generated_spaces_misplaced(20, 5)
    assert not _generated_spaces_misplaced(19, 0)
    assert not _generated_spaces_misplaced(20, 6)


def test_generated_space_placement_is_judged_only_between_glyphs_of_one_line():
    from bibr.ocr.native_text import _generated_space_misplaced

    before, after = (100.0, 700.0, 105.0, 710.0), (108.0, 700.0, 113.0, 710.0)
    assert _generated_space_misplaced((105.5, 700.0, 107.5, 700.0), before, after) is False
    assert _generated_space_misplaced((190.0, 700.0, 190.0, 700.0), before, after) is True
    assert _generated_space_misplaced((90.0, 700.0, 90.0, 700.0), before, after) is True
    below = (60.0, 680.0, 65.0, 690.0)
    assert _generated_space_misplaced((190.0, 700.0, 190.0, 700.0), before, below) is None


def _encode_wide(text: str):
    """Encode a Python str as the ctypes c_ushort array FPDFText_SetText wants."""
    return (ctypes.c_ushort * (len(text) + 1))(*[ord(c) for c in text], 0)


def _make_single_text_pdf(
    text: str,
    *,
    font_name: bytes = b"Helvetica",
    page_width: float = 595.0,
    page_height: float = 842.0,
    with_text: bool = True,
) -> bytes:
    """Build a one-page PDF with *text* set in *font_name* (a standard-14 font).

    ``with_text=False`` produces a blank page (no text layer) with the given
    dimensions — used to prove page-size metadata is attached even when a page
    would fall back to OCR.
    """
    doc = pypdfium2.PdfDocument.new()
    page = doc.new_page(page_width, page_height)
    if with_text:
        font_raw = pdfium_raw.FPDFText_LoadStandardFont(doc.raw, font_name)
        text_obj = pdfium_raw.FPDFPageObj_CreateTextObj(doc.raw, font_raw, ctypes.c_float(12))
        pdfium_raw.FPDFText_SetText(text_obj, _encode_wide(text))
        # Place near page centre so a full-page bbox's centre-probe
        # (FPDFText_GetCharIndexAtPos) lands on the text.
        pdfium_raw.FPDFPageObj_Transform(text_obj, 1, 0, 0, 1, page_width * 0.2, page_height * 0.5)
        pdfium_raw.FPDFPage_InsertObject(page.raw, text_obj)
    pdfium_raw.FPDFPage_GenerateContent(page.raw)
    page.close()
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def test_fill_font_metadata_sets_is_italic_true_for_oblique_font():
    """Standard-14 oblique/italic fonts expose italic only via the font name
    (pdfium leaves the descriptor Italic flag unset for them), so name-based
    detection must flag the region as italic."""
    pdf_bytes = _make_single_text_pdf("Italic words here now", font_name=b"Helvetica-Oblique")
    regions = [[{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]]
    fill_font_metadata(pdf_bytes, regions)
    assert regions[0][0]["_is_italic"] is True


def test_fill_font_metadata_sets_is_italic_false_for_regular_font():
    pdf_bytes = _make_single_text_pdf("Regular upright words here", font_name=b"Helvetica")
    regions = [[{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]]
    fill_font_metadata(pdf_bytes, regions)
    assert regions[0][0]["_is_italic"] is False


def test_fill_font_metadata_sets_page_dimensions():
    pdf_bytes = _make_single_text_pdf("Some page text here", page_width=612.0, page_height=792.0)
    regions = [[{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]]
    fill_font_metadata(pdf_bytes, regions)
    assert regions[0][0]["_page_w"] == pytest.approx(612.0)
    assert regions[0][0]["_page_h"] == pytest.approx(792.0)


def test_fill_font_metadata_sets_page_dimensions_even_on_textless_page():
    """Page dimensions are available regardless of a text layer; a scanned /
    image-only page that will fall back to OCR must still carry page_w/page_h."""
    pdf_bytes = _make_single_text_pdf("", page_width=500.0, page_height=700.0, with_text=False)
    regions = [[{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]]
    fill_font_metadata(pdf_bytes, regions)
    assert regions[0][0]["_page_w"] == pytest.approx(500.0)
    assert regions[0][0]["_page_h"] == pytest.approx(700.0)


def test_extracts_text_from_region_bbox():
    """A bbox covering the full first page should yield the page's native text."""
    pdf_bytes = FIXTURE_PDF.read_bytes()
    bbox = [0, 0, 1000, 1000]
    text = get_native_text_in_bbox(pdf_bytes, page_idx=0, bbox_normalized=bbox)
    assert "The quick brown fox" in text


def test_empty_bbox_returns_empty_string():
    pdf_bytes = FIXTURE_PDF.read_bytes()
    text = get_native_text_in_bbox(pdf_bytes, page_idx=0, bbox_normalized=[0, 0, 1, 1])
    assert text == ""


def test_scanned_pdf_returns_empty_string():
    """A scanned/image-only PDF has no text layer."""
    scanned = Path(__file__).parent / "fixtures" / "scanned_sample.pdf"
    text = get_native_text_in_bbox(
        scanned.read_bytes(), page_idx=0, bbox_normalized=[0, 0, 1000, 1000]
    )
    assert text == ""


def test_coordinate_conversion_matches_expected_values():
    """Sanity-check the y-flip math on a known-size page with origin (0,0).

    CropBox (0, 0, 612, 792) (US Letter), bbox [0, 0, 500, 250] in image-space
    (top-left quadrant half-height).
    Expected PDF-point coords: left=0, top=792, right=306, bottom=594.
    """
    left, bottom, right, top = _normalized_bbox_to_pdf_points(
        [0, 0, 500, 250], crop_box=(0, 0, 612, 792)
    )
    assert left == pytest.approx(0.0)
    assert right == pytest.approx(306.0)
    assert top == pytest.approx(792.0)  # y-flip: image y=0 (top) -> PDF y=crop top
    assert bottom == pytest.approx(594.0)  # 792 - 250/1000*792 = 594


def test_coordinate_conversion_full_page():
    """Full-page normalized bbox produces full-page PDF-point bbox."""
    left, bottom, right, top = _normalized_bbox_to_pdf_points(
        [0, 0, 1000, 1000], crop_box=(0, 0, 612, 792)
    )
    assert (left, bottom, right, top) == pytest.approx((0.0, 0.0, 612.0, 792.0))


def test_coordinate_conversion_offsets_by_crop_origin():
    """Pages with a non-zero CropBox origin must offset bboxes by that origin.

    pypdfium2 renders the CropBox to the image the layout bboxes index into,
    but text coords live in the page's native (MediaBox) space. Assuming a
    (0,0) origin shifts every box, slicing text columns. Regression test for
    native-text garbling on publisher PDFs (e.g. Elsevier) whose CropBox
    origin is non-zero.
    """
    # CropBox origin (40, 50), 600 wide x 800 tall. Right-half top quadrant.
    left, bottom, right, top = _normalized_bbox_to_pdf_points(
        [500, 0, 1000, 250], crop_box=(40, 50, 640, 850)
    )
    assert left == pytest.approx(340.0)  # 40 + 500/1000*600
    assert right == pytest.approx(640.0)  # 40 + 1000/1000*600
    assert top == pytest.approx(850.0)  # crop top (y1); image y=0
    assert bottom == pytest.approx(650.0)  # 850 - 250/1000*800


def test_nonzero_crop_origin_does_not_slice_columns():
    """End-to-end: a PDF whose MediaBox origin is (100,100) must not have its
    text columns sliced. The fixture places ALPHA near the left and OMEGA near
    the right edge; a right-half bbox must return OMEGA, not empty.
    """
    fixture = Path(__file__).parent / "fixtures" / "cropbox_offset_sample.pdf"
    pdf_bytes = fixture.read_bytes()
    right_half = get_native_text_in_bbox(
        pdf_bytes, page_idx=0, bbox_normalized=[600, 0, 1000, 1000]
    )
    assert "OMEGA" in right_half
    assert "ALPHA" not in right_half
    left_half = get_native_text_in_bbox(pdf_bytes, page_idx=0, bbox_normalized=[0, 0, 400, 1000])
    assert "ALPHA" in left_half
    assert "OMEGA" not in left_half


def _inherited_mediabox_pdf(lines: list[tuple[float, str]]) -> bytes:
    """An A4 page whose MediaBox sits on the page tree, not the page dictionary.

    *lines* are ``(baseline y in points, text)`` pairs set in 12 pt Helvetica.
    """
    stream = "".join(f"BT /F1 12 Tf 72 {y} Td ({text}) Tj ET\n" for y, text in lines).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 595.28 841.89] >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def test_inherited_mediabox_maps_regions_onto_the_rendered_page():
    """``get_cropbox()`` reads the page dictionary alone and falls back to US
    Letter; the page renders at its inherited A4 MediaBox. The Letter box put
    the byline's text under the title region (a preprint
    exported the byline "DanSnow1" as its title)."""
    pdf_bytes = _inherited_mediabox_pdf([(742, "Biased Perceptions"), (698, "Dan Snow")])
    page_height = 841.89
    # The title line's band, 88-104 pt below the top of the rendered page.
    title_band = [0, 88 / page_height * 1000, 1000, 104 / page_height * 1000]

    text = get_native_text_in_bbox(pdf_bytes, page_idx=0, bbox_normalized=title_band)

    assert text == "Biased Perceptions"


_BLEED_FIXTURE = Path(__file__).parent / "fixtures" / "native_text_bbox_bleed_sample.pdf"


def test_bbox_intersection_does_not_leak_clipped_neighboring_line():
    """A region bbox whose top edge slices through the line above it must not
    pull in the partial glyphs of that neighboring line as garbage.

    Regression test: ``get_text_bounded`` treats a char as "inside" whenever
    its bounding box merely INTERSECTS the query rect, so a bbox edge that
    slices through the line above the region bleeds in stray partial-glyph
    garbage (the fixture's upper-line descender fragments, ``pyy``) before
    the real text. The committed synthetic fixture replaces the uncommitted
    ``data/hrv.pdf`` sample with the same geometry: a query whose top edge
    cuts through the upper line's glyph boxes while their centers stay out.
    """
    pdf_bytes = _BLEED_FIXTURE.read_bytes()
    text = get_native_text_in_bbox(pdf_bytes, page_idx=0, bbox_normalized=[0, 117, 1000, 154])
    assert text == "Second line of body text content here"


@pytest.mark.parametrize("bottom_pt", [420.0, 421.3, 423.0, 425.0])
def test_region_edge_above_the_baseline_keeps_the_spaces(bottom_pt):
    """pdfium's box for a space is flat on the baseline (no ink). A region
    whose bottom edge crosses the line between the baseline (421 pt here) and
    the letters' centres (~425 pt) kept the letters but dropped the space
    ("MODELANALYSIS" in the title of the _MODEL_ANALYSIS paper)."""
    pdf_bytes = _make_single_text_pdf("MODEL ANALYSIS")
    bbox = [0, (842.0 - 440.0) / 842.0 * 1000, 1000, (842.0 - bottom_pt) / 842.0 * 1000]

    text = get_native_text_in_bbox(pdf_bytes, page_idx=0, bbox_normalized=bbox)

    assert text == "MODEL ANALYSIS"


def test_fill_populates_text_regions_from_native_pdf():
    """Text regions get their `content` pre-filled with native text."""
    pdf_bytes = FIXTURE_PDF.read_bytes()
    regions_per_page = [
        [  # page 0
            {"label": "text", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
        ],
    ]
    filled = fill_regions_from_native_text(
        pdf_bytes,
        regions_per_page,
        min_chars=5,
        eligible_labels=frozenset({"text"}),
    )
    assert filled[0][0]["_native_text_used"] is True
    assert "The quick brown fox" in filled[0][0]["content"]


def test_fill_skips_table_regions():
    pdf_bytes = FIXTURE_PDF.read_bytes()
    regions = [
        [{"label": "table", "task_type": "table", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]
    ]
    filled = fill_regions_from_native_text(
        pdf_bytes, regions, min_chars=5, eligible_labels=frozenset({"text"})
    )
    assert "_native_text_used" not in filled[0][0]
    assert filled[0][0]["content"] == ""


def test_eligible_labels_include_header_footer():
    """x-performance-3 behind OCR_NATIVE_TEXT_HEADER_FOOTER (default on).

    The setting adds header/footer to the eligible set; off, they go to OCR. Short running heads keep the short-text
    allowance in both cases (it only matters once they are eligible).
    """
    from bibr.config import GlobalSettings
    from bibr.ocr.native_text import (
        _SHORT_NATIVE_TEXT_LABELS,
        DEFAULT_ELIGIBLE_LABELS,
        HEADER_FOOTER_LABELS,
        resolve_eligible_labels,
    )

    assert GlobalSettings().ocr.native_text_header_footer is True
    assert "header" not in DEFAULT_ELIGIBLE_LABELS
    assert "footer" not in DEFAULT_ELIGIBLE_LABELS
    assert resolve_eligible_labels(False) == DEFAULT_ELIGIBLE_LABELS
    assert resolve_eligible_labels(True) == DEFAULT_ELIGIBLE_LABELS | HEADER_FOOTER_LABELS
    assert "header" in HEADER_FOOTER_LABELS
    assert "footer" in HEADER_FOOTER_LABELS
    assert "header" in _SHORT_NATIVE_TEXT_LABELS
    assert "footer" in _SHORT_NATIVE_TEXT_LABELS


def test_header_footer_setting_gates_the_fill(monkeypatch):
    """The setting gates the behavior: off skips header/footer, on fills."""
    import bibr.ocr.native_text as native_mod
    from bibr.config import GlobalSettings
    from bibr.ocr.native_text import resolve_eligible_labels

    # A whole-page box around two lines is no first-page masthead.
    monkeypatch.setattr(native_mod, "_masthead_needs_ocr", lambda *a, **k: False)
    monkeypatch.setenv("OCR_NATIVE_TEXT_HEADER_FOOTER", "false")
    assert GlobalSettings().ocr.native_text_header_footer is False

    pdf_bytes = FIXTURE_PDF.read_bytes()
    regions_off = [
        [
            {"label": "header", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
        ]
    ]
    filled_off = fill_regions_from_native_text(
        pdf_bytes, regions_off, min_chars=5, eligible_labels=resolve_eligible_labels(False)
    )
    assert "_native_text_used" not in filled_off[0][0]

    regions_on = [
        [
            {"label": "header", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
        ]
    ]
    filled_on = fill_regions_from_native_text(
        pdf_bytes, regions_on, min_chars=5, eligible_labels=resolve_eligible_labels(True)
    )
    assert filled_on[0][0]["_native_text_used"] is True


def test_fill_populates_header_footer_from_native_pdf(monkeypatch):
    """Header/footer regions fill from the text layer like body text (same
    printable-ratio gate): every such region otherwise costs an OCR call."""
    import bibr.ocr.native_text as native_mod
    from bibr.ocr.native_text import resolve_eligible_labels

    # A whole-page box around two lines is no first-page masthead.
    monkeypatch.setattr(native_mod, "_masthead_needs_ocr", lambda *a, **k: False)
    pdf_bytes = FIXTURE_PDF.read_bytes()
    regions = [
        [
            {"label": "header", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
            {"label": "footer", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
            {"label": "text", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
        ]
    ]
    filled = fill_regions_from_native_text(
        pdf_bytes, regions, min_chars=5, eligible_labels=resolve_eligible_labels(True)
    )
    for region in filled[0]:
        assert region["_native_text_used"] is True, region["label"]
        assert _printable_ratio(region["content"]) >= 0.85
    assert "The quick brown fox" in filled[0][0]["content"]
    assert filled[0][0]["content"] == filled[0][2]["content"]


def test_fill_accepts_short_header_footer_below_body_min_chars(monkeypatch):
    """Running headers/footers ("Cell Biology", "Benartzi et al.") are shorter
    than the body min_chars: the short-text allowance covers them."""
    import bibr.ocr.native_text as native_mod
    from bibr.ocr.native_text import resolve_eligible_labels

    pdf_bytes = FIXTURE_PDF.read_bytes()
    monkeypatch.setattr(native_mod, "_text_from_bbox_on_textpage", lambda *a, **k: "Cell Biology")
    # A whole-page box around two lines is no first-page masthead.
    monkeypatch.setattr(native_mod, "_masthead_needs_ocr", lambda *a, **k: False)

    regions = [
        [
            {"label": "header", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
            {"label": "footer", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
            {"label": "text", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
        ]
    ]
    filled = fill_regions_from_native_text(
        pdf_bytes, regions, min_chars=20, eligible_labels=resolve_eligible_labels(True)
    )

    assert filled[0][0]["_native_text_used"] is True
    assert filled[0][0]["content"] == "Cell Biology"
    assert filled[0][1]["_native_text_used"] is True
    assert filled[0][2].get("_native_text_used", False) is False


def test_fill_header_footer_still_reject_corrupt_text(monkeypatch):
    """Guard: the printable-ratio gate still applies to headers/footers, so a
    broken text layer falls back to OCR instead of ingesting mojibake."""
    import bibr.ocr.native_text as native_mod
    from bibr.ocr.native_text import resolve_eligible_labels

    pdf_bytes = FIXTURE_PDF.read_bytes()
    monkeypatch.setattr(
        native_mod, "_text_from_bbox_on_textpage", lambda *a, **k: "(cid:1) (cid:2) \x01 soup"
    )

    regions = [
        [
            {"label": "header", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
            {"label": "footer", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
        ]
    ]
    filled = fill_regions_from_native_text(
        pdf_bytes, regions, min_chars=5, eligible_labels=resolve_eligible_labels(True)
    )

    for region in filled[0]:
        assert "_native_text_used" not in region, region["label"]


def test_formula_number_setting_defaults_off_and_resolves(monkeypatch):
    """OCR_NATIVE_TEXT_FORMULA_NUMBER (default off) adds formula_number to the
    eligible labels; off leaves the default set unchanged."""
    from bibr.config import GlobalSettings
    from bibr.ocr.native_text import (
        DEFAULT_ELIGIBLE_LABELS,
        FORMULA_NUMBER_LABELS,
        HEADER_FOOTER_LABELS,
        resolve_eligible_labels,
    )

    assert GlobalSettings().ocr.native_text_formula_number is False
    assert "formula_number" not in DEFAULT_ELIGIBLE_LABELS
    assert {"formula_number"} == FORMULA_NUMBER_LABELS
    assert resolve_eligible_labels(False, False) == DEFAULT_ELIGIBLE_LABELS
    assert resolve_eligible_labels(False, True) == DEFAULT_ELIGIBLE_LABELS | FORMULA_NUMBER_LABELS
    assert resolve_eligible_labels(True, True) == (
        DEFAULT_ELIGIBLE_LABELS | HEADER_FOOTER_LABELS | FORMULA_NUMBER_LABELS
    )

    monkeypatch.setenv("OCR_NATIVE_TEXT_FORMULA_NUMBER", "true")
    assert GlobalSettings().ocr.native_text_formula_number is True


@pytest.mark.parametrize(
    ("native", "filled"),
    [
        ("(3)", "(3)"),
        ("7", "7"),
        ("(2.14a)", "(2.14a)"),
        ("(S12)", "(S12)"),
        ("(A.1)", "(A.1)"),
        ("ii", "ii"),
        ("(iv)", "(iv)"),
        ("(IV)", "(IV)"),
        ("(a)", None),  # a letter alone is no equation number
        ("(S)", None),
        ("(ix)", "(ix)"),
        ("(xii)", "(xii)"),
        ("(XIV)", "(XIV)"),
        ("(c)", None),  # roman digits beyond i, v and x are letters here
        ("(d)", None),
        ("(L)", None),
        ("(mid)", None),
        ("(iiii)", None),  # not a well-formed numeral
        ("(vx)", None),
        ("( 1 )", "(1)"),
        ("x = \\alpha + \\beta (3)", None),  # 22 chars: the box caught the formula
        ("g (3)", None),  # a formula glyph the box caught
        ("\u00f01\u00de", None),  # "(1)" in a symbol font's encoding
        ("()", None),
    ],
)
def test_fill_formula_number_short_text_allowance(monkeypatch, native, filled):
    """Equation numbers fill below the body min_chars when they look like one;
    longer or malformed text falls back to OCR."""
    import bibr.ocr.native_text as native_mod
    from bibr.ocr.native_text import resolve_eligible_labels

    pdf_bytes = FIXTURE_PDF.read_bytes()
    monkeypatch.setattr(native_mod, "_text_from_bbox_on_textpage", lambda *a, **k: native)

    def regions():
        return [
            [
                {
                    "label": "formula_number",
                    "task_type": "text",
                    "bbox_2d": [0, 0, 1000, 1000],
                    "content": "",
                }
            ]
        ]

    off = fill_regions_from_native_text(
        pdf_bytes, regions(), min_chars=20, eligible_labels=resolve_eligible_labels(True, False)
    )
    assert "_native_text_used" not in off[0][0]

    on = fill_regions_from_native_text(
        pdf_bytes, regions(), min_chars=20, eligible_labels=resolve_eligible_labels(False, True)
    )
    assert on[0][0].get("_native_text_used", False) is (filled is not None)
    assert on[0][0]["content"] == (filled or "")


def test_fill_formula_number_still_rejects_corrupt_text(monkeypatch):
    """The printable-ratio gate still applies to equation numbers."""
    import bibr.ocr.native_text as native_mod
    from bibr.ocr.native_text import resolve_eligible_labels

    pdf_bytes = FIXTURE_PDF.read_bytes()
    monkeypatch.setattr(native_mod, "_text_from_bbox_on_textpage", lambda *a, **k: "(\ufffd\ufffd)")
    regions = [
        [
            {
                "label": "formula_number",
                "task_type": "text",
                "bbox_2d": [0, 0, 1000, 1000],
                "content": "",
            }
        ]
    ]
    filled = fill_regions_from_native_text(
        pdf_bytes, regions, min_chars=5, eligible_labels=resolve_eligible_labels(False, True)
    )
    assert "_native_text_used" not in filled[0][0]


def test_fill_respects_min_chars_threshold():
    """fill_regions_from_native_text skips / fills based on the min_chars threshold."""
    pdf_bytes = FIXTURE_PDF.read_bytes()
    full_page_bbox = [0, 0, 1000, 1000]
    total_chars = len(
        get_native_text_in_bbox(pdf_bytes, page_idx=0, bbox_normalized=full_page_bbox)
    )
    assert total_chars > 0, "fixture PDF must have native text"

    def _make_regions():
        return [[{"label": "text", "task_type": "text", "bbox_2d": full_page_bbox, "content": ""}]]

    # min_chars one above total: should NOT fill
    filled = fill_regions_from_native_text(
        pdf_bytes, _make_regions(), min_chars=total_chars + 1, eligible_labels=frozenset({"text"})
    )
    assert filled[0][0].get("_native_text_used", False) is False

    # min_chars ten below total: should fill
    filled = fill_regions_from_native_text(
        pdf_bytes, _make_regions(), min_chars=total_chars - 10, eligible_labels=frozenset({"text"})
    )
    assert filled[0][0]["_native_text_used"] is True


def test_fill_accepts_short_heading_native_text_below_body_min_chars(monkeypatch):
    """Short layout headings should use the native PDF text instead of OCR fallback."""
    import bibr.ocr.native_text as native_mod

    pdf_bytes = FIXTURE_PDF.read_bytes()
    monkeypatch.setattr(native_mod, "_text_from_bbox_on_textpage", lambda *a, **k: "Method")

    regions = [
        [
            {
                "label": "paragraph_title",
                "task_type": "text",
                "bbox_2d": [0, 0, 1000, 1000],
                "content": "",
            },
            {"label": "text", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""},
        ]
    ]
    filled = fill_regions_from_native_text(
        pdf_bytes,
        regions,
        min_chars=20,
        eligible_labels=frozenset({"paragraph_title", "text"}),
    )

    assert filled[0][0]["_native_text_used"] is True
    assert filled[0][0]["content"] == "Method"
    assert filled[0][1].get("_native_text_used", False) is False
    assert filled[0][1]["content"] == ""


def test_fill_is_idempotent_on_scanned_pdf():
    scanned = (FIXTURE_PDF.parent / "scanned_sample.pdf").read_bytes()
    regions = [
        [{"label": "text", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]
    ]
    filled = fill_regions_from_native_text(
        scanned, regions, min_chars=5, eligible_labels=frozenset({"text"})
    )
    assert filled[0][0].get("_native_text_used", False) is False
    assert filled[0][0]["content"] == ""


def test_text_fast_paths_preserve_unicode_categories():
    from bibr.ocr.text_layer import _drop_private_use

    chars = [chr(i) for i in range(256)]
    chars.extend("中Δя\u0301∞�\u200d\ud800")
    for boundary in (0xE000, 0xF8FF, 0xF0000, 0xFFFFD, 0x100000, 0x10FFFD):
        chars.extend(chr(boundary + offset) for offset in (-1, 0, 1))
    for ch in chars:
        category = unicodedata.category(ch)
        allowed = ch in "\t\n\r\f\v"
        assert _has_disallowed_control_char(ch) == (category == "Cc" and not allowed)
        reasonable = allowed or category[0] in "LMNPZ" or category == "Sm"
        assert _printable_ratio("x" + ch) == (1.0 if reasonable else 0.5)
        expected = ("x", 1, 1) if category == "Co" else (ch + "x", 0, 0)
        assert _drop_private_use(ch + "x") == expected


def test_printable_ratio_clean_ascii_text_is_high():
    text = "The quick brown fox jumps over the lazy dog. It was a bright cold day in April."
    assert _printable_ratio(text) == pytest.approx(1.0)


def test_printable_ratio_clean_multilingual_scientific_text_is_high():
    """Diacritics, Greek letters, math symbols, dashes, curly quotes are all 'reasonable'."""
    text = (
        "Müller, J., & Garcia-López, M. (2023). Föhn effects on café résumé—a "
        "pilot study of α, β, and Ω coefficients (p < .001, χ² = 4.2, r = .85 ± .03). "
        "The effect size (Cohen’s d = 0.62) was “significant” across ∑ conditions "
        "and ∫ f(x)dx converged for n = 30 participants."
    )
    assert _printable_ratio(text) > 0.9


def test_printable_ratio_control_char_soup_is_low():
    text = "".join(chr(c) for c in range(1, 20)) * 5
    assert _printable_ratio(text) < 0.3


def test_printable_ratio_cid_artifacts_counted_as_printable_chars():
    """(cid:N) runs are ASCII letters/digits/punctuation — caught by a separate
    artifact check, not by the printable-ratio calculation itself."""
    text = "(cid:72)(cid:88)(cid:94)" * 10
    assert _printable_ratio(text) == pytest.approx(1.0)


def test_printable_ratio_empty_text_is_treated_as_usable():
    assert _printable_ratio("") == 1.0


def test_is_native_text_usable_accepts_clean_scientific_text():
    text = (
        "Müller, J., & Garcia-López, M. (2023). Föhn effects on café résumé—a "
        "pilot study of α, β, and Ω coefficients (p < .001, χ² = 4.2, r = .85 ± .03). "
        "The effect size (Cohen’s d = 0.62) was “significant” across ∑ conditions."
    )
    assert _is_native_text_usable(text, min_printable_ratio=0.85) is True


def test_is_native_text_usable_rejects_cid_artifact_runs():
    text = "(cid:72)(cid:88)(cid:94)(cid:98)(cid:100)(cid:103)" * 5
    assert _is_native_text_usable(text, min_printable_ratio=0.85) is False


def test_is_native_text_usable_rejects_fffd_heavy_text():
    text = "abc���def���ghi���" * 5
    assert _is_native_text_usable(text, min_printable_ratio=0.85) is False


def test_is_native_text_usable_rejects_control_char_soup():
    text = "".join(chr(c) for c in range(1, 20)) * 5
    assert _is_native_text_usable(text, min_printable_ratio=0.85) is False


def test_is_native_text_usable_rejects_symbol_gibberish():
    text = "".join(chr(c) for c in range(0xE000, 0xE030)) * 5  # Private Use Area
    assert _is_native_text_usable(text, min_printable_ratio=0.85) is False


def test_is_native_text_usable_threshold_is_configurable():
    """A noisy-but-not-garbage text is rejected at a strict threshold but
    accepted once the caller relaxes it via config."""
    text = "clean words here" + "★☆♦♣" * 5
    assert _is_native_text_usable(text, min_printable_ratio=0.85) is False
    assert _is_native_text_usable(text, min_printable_ratio=0.2) is True


def test_is_native_text_usable_accepts_normal_whitespace_controls():
    """Tab/newline/CR/FF/VT are legitimate whitespace, not corruption."""
    text = "Line one.\nLine two.\tTabbed.\r\nCRLF too.\x0cFF.\x0bVT." * 3
    assert _is_native_text_usable(text, min_printable_ratio=0.85) is True


def test_is_native_text_usable_rejects_single_c0_control_char():
    """A single non-whitespace C0 control char (e.g. a broken CID leak, like
    U+000F from a LaTeX math font's broken ToUnicode CMap) must reject the
    whole native-text region, even though it barely dents the printable
    ratio in an otherwise clean paragraph."""
    text = (
        "This is a clean paragraph of scientific prose with plenty of words "
        "so that a single stray control character would never trip the "
        "overall printable-ratio gate on its \x0fown, yet it must still be "
        "rejected because genuine text never contains raw control bytes."
    )
    assert _is_native_text_usable(text, min_printable_ratio=0.85) is False


def test_is_native_text_usable_accepts_clean_paragraph_without_control_chars():
    text = (
        "This is a clean paragraph of scientific prose with plenty of words "
        "and no control characters anywhere, so it should be accepted as "
        "genuine native text extracted from the PDF's text layer."
    )
    assert _is_native_text_usable(text, min_printable_ratio=0.85) is True


def test_fill_skips_region_with_corrupt_cid_native_text(monkeypatch):
    """A region whose native text is corrupt (cid artifacts) must be left
    unfilled so the OCR stage falls back to GLM-OCR for it, even though the
    text clears the min_chars threshold."""
    import bibr.ocr.native_text as native_mod

    pdf_bytes = FIXTURE_PDF.read_bytes()
    corrupt_text = "(cid:72)(cid:88)(cid:94)(cid:98)(cid:100)" * 10

    monkeypatch.setattr(native_mod, "_text_from_bbox_on_textpage", lambda *a, **k: corrupt_text)

    regions = [
        [{"label": "text", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]
    ]
    filled = fill_regions_from_native_text(
        pdf_bytes, regions, min_chars=5, eligible_labels=frozenset({"text"})
    )
    assert filled[0][0].get("_native_text_used", False) is False
    assert filled[0][0]["content"] == ""


@pytest.mark.parametrize(
    ("elsewhere", "expected"),
    [
        ("In another paragraph: 10.4321/\r\nABC/ZTXYZQ.", "ZTXYZQ"),
        ("The accession is ABC/ZT-XYZQ.", "ZT-XYZQ"),
        ("Indeterminate ABC/ZTXYZQ or ABC/ZT-XYZQ.", "ZT-XYZQ"),
        ("The other study used ABC/ZTXYZQR.", "ZT-XYZQ"),
        ("In another paragraph: ABC/ZTXYZQ\x02MN.", "ZT-XYZQ"),
        ("An unrelated abbreviation: ZTXYZQ.", "ZT-XYZQ"),
        ("A different repository: DEF/ZTXYZQ.", "ZT-XYZQ"),
    ],
)
def test_another_printing_can_resolve_a_wrapped_accession(elsewhere, expected):
    from bibr.input.consolidate_text import fix_ocr_artifacts
    from bibr.utils.link_targets import LinkTargets

    prefix = "https://doi.org/10.4321/ABC/"
    text = prefix + "ZT\x02XYZQ"
    records = [(ch, 1.0, 1.0, False) for ch in text + "\n" + elsewhere]
    spellings = _printed_capitals(text, records)
    assert fix_ocr_artifacts(text, printed_capitals=spellings) == prefix + expected
    # An explicit target wins over the page's other words.
    links = LinkTargets([prefix + "ZT-XYZQ"])
    assert fix_ocr_artifacts(text, printed_capitals=spellings, links=links) == prefix + "ZT-XYZQ"


def test_a_repeated_acronym_preserves_a_compound_hyphen_even_without_a_link():
    from bibr.input.consolidate_text import fix_ocr_artifacts

    text = "The ZT\x02XYZQ protocol."
    records = [(ch, 1.0, 1.0, False) for ch in "Code ZT‐XYZQ. " + text]
    spellings = _printed_capitals(text, records)
    assert fix_ocr_artifacts(text, printed_capitals=spellings) == "The ZT-XYZQ protocol."
    assert not _printed_capitals(text, None)
    assert not _printed_capitals("off\x02line", records)


@pytest.mark.parametrize(
    "printed,outside,y",
    [
        ("ORCID: https://orcid.org/0000-0001-2345-678X", ".pg", 9.0),
        ("www.example.org/page and data.example.org/archive", ".pg", 9.0),
        ("See https://doi.org/10.4321/\nijbs.12345", ".pg", 9.0),
        ("04.044.", ".", 9.0),  # the end of a wrapped DOI
        ("Retinoid Therapy for Neuroblastoma", "py", 9.0),
        ("feedback (F1,109=4.397; P=.04)", ",.", 9.0),
        ("Zifang Zheng, Yingtong Feng, https://doi.org/10.1017/s1", ",.", 7.5),
        ("References", "Rf", 21.0),
    ],
)
def test_extraction_reads_a_line_on_the_edge_of_a_region_whole(printed, outside, y):
    records = [(ch, i, y if ch in outside else 12.0, ch == "\n") for i, ch in enumerate(printed)]
    assert _reconstruct_text_from_records(records, 0, 10, 100, 20, complete_lines=True) == (
        printed.replace("\n", "\r\n")
    )
    strict = _reconstruct_text_from_records(records, 0, 10, 100, 20)
    assert strict and not set(outside) & set(strict)


def _cut_at_a_side(line: str):
    """The letters of *line*, six points apart, and where its "|" stands: at the side of a box.

    "~" is a wide space, as before the number of a page, and "+" one a little wider than
    between two words. An accent stands on the letter before it and has no text of its own.
    """
    records: list[tuple[str, float, float, bool]] = []
    x = side = 0.0
    for ch in line:
        if ch == "|":
            side = x + 3.0
            continue
        x += {"~": 16.0, "+": 7.0, "\u0301": 0.0}.get(ch, 6.0)
        records.append(({"~": " ", "+": " ", "\u0301": ""}.get(ch, ch), x, 12.0, False))
    return records, side


@pytest.mark.parametrize(
    ("line", "read"),
    [
        ("a survey of pupi|ls", "a survey of pupils"),
        ("https://doi.org/10.1000/12345|6", "https://doi.org/10.1000/123456"),
        ("the end of the line|.", "the end of the line."),
        ("Table |4", "Table 4"),
        ("Table| 4", "Table 4"),
        ("the end of the lin|e~12", "the end of the line"),
        ("the end of the line|~12", "the end of the line"),
        ("the end of the line|~Next", "the end of the line"),
        ("A|~C", "A"),  # the letters of two pictures
        # The number of the line stands further away than the words from each other.
        ("the end of the line|+12", "the end of the line"),
        ("the end of the lin|e+12", "the end of the line"),
        ("the end of the line|+12+Next", "the end of the line"),
        ("the end of the line| 12", "the end of the line 12"),
        ("the end of+the line|+12", "the end of the line 12"),
        ("the end of the line|+12.", "the end of the line 12."),
        ("the end of the line|+or", "the end of the line or"),
        ("the end of the year 201|2", "the end of the year 2012"),
        ("Table|+4", "Table 4"),
        ("Ta\u0301bla|+4", "Tabla 4"),
    ],
)
def test_a_line_goes_on_beyond_the_right_side_of_a_region(line, read):
    records, side = _cut_at_a_side(line)
    box, beside = (0, 0, side, 20), (side, 0, 999, 20)
    strict = line[: line.index("|")].replace("+", " ").replace("\u0301", "")
    assert _reconstruct_text_from_records(records, *box) == strict
    assert _reconstruct_text_from_records(records, *box, complete_lines=True) == read
    # A word with a hyphen goes on in the next column.
    columns = [box, beside]
    assert (
        _reconstruct_text_from_records(records, *box, complete_lines=True, others=columns) == strict
    )


@pytest.mark.parametrize(
    ("line", "read"),
    [
        ("Do|e, J., & Roe, R.", "Doe, J., & Roe, R."),
        ("12 |the first word", "the first word"),  # the number of the line
        ("12| the first word", " the first word"),
        ("12 th|e first word", "the first word"),
    ],
)
def test_a_region_too_narrow_on_the_left_gets_the_rest_of_a_word(line, read):
    records, side = _cut_at_a_side(line)
    box, beside = (side, 0, 999, 20), (0, 0, side, 20)
    strict = line[line.index("|") + 1 :]
    assert _reconstruct_text_from_records(records, *box, complete_lines=True) == read
    columns = [box, beside]
    assert (
        _reconstruct_text_from_records(records, *box, complete_lines=True, others=columns) == strict
    )


def test_a_line_ends_where_the_next_region_begins():
    records, side = _cut_at_a_side("the end of the line|. Next")
    box, beside = (0, 0, side, 20), (side + 9, 0, 999, 20)
    text = _reconstruct_text_from_records(records, *box, complete_lines=True, others=[box, beside])
    assert text == "the end of the line."


def test_a_line_that_two_regions_hold_is_read_whole_in_both():
    """The box of a reference list is narrower than that of one of its entries."""
    records, side = _cut_at_a_side("a survey of pupi|ls")
    reference_list, entry = (0, 0, side, 90), (0, 0, side + 20, 20)
    for box in (reference_list, entry):
        text = _reconstruct_text_from_records(
            records, *box, complete_lines=True, others=[reference_list, entry]
        )
        assert text == "a survey of pupils"


def test_the_next_word_is_left_to_the_region_that_holds_the_whole_line():
    """The letter of a panel has a box of its own."""
    records, side = _cut_at_a_side("(B)| Herons by pond")
    panel, line = (0, 0, side, 20), (0, 0, 999, 20)
    text = _reconstruct_text_from_records(
        records, *panel, complete_lines=True, others=[panel, line]
    )
    assert text == "(B)"


def test_the_gap_between_two_columns_is_no_usual_distance():
    records, _side = _cut_at_a_side("the streets|")
    x = records[-1][1] + 200.0
    records += [(ch, x + 6.0 * k, 12.0, False) for k, ch in enumerate("ok")]
    records.append(("2", x + 28.0, 12.0, False))
    text = _reconstruct_text_from_records(records, 0, 0, x + 3.0, 20, complete_lines=True)
    assert text == "the streetsok"


def test_a_line_inside_two_regions_is_read_in_both():
    records, side = _cut_at_a_side("Figure |3.")
    box, below = (0, 5, side, 40), (0, -60, 999, 15)

    def read(records):
        return [
            _reconstruct_text_from_records(records, *b, complete_lines=True, others=[box, below])
            for b in (box, below)
        ]

    assert read(records) == ["Figure ", "Figure 3."]
    # The edge of one region cuts the next line, which PDFium counts as part of this one.
    records += [(ch, 6.0 * k, 4.0, False) for k, ch in enumerate("Two")]
    assert read(records) == ["", "Figure 3.Two"]


@pytest.mark.parametrize("letters", [2, 30])
def test_a_region_does_not_read_the_next_line_of_turned_text(letters):
    """In a table printed sideways the next line stands to the right."""
    records = [
        (ch, x, 5.0 * i, False) for ch, x in (("a", 10.0), ("b", 20.0)) for i in range(letters)
    ]
    text = _reconstruct_text_from_records(records, 5, -5, 15, 200, complete_lines=True)
    assert text == "a" * letters


def test_a_line_that_runs_through_a_corner_of_a_region_is_read_whole():
    line = "https://example.org"
    records = [(ch, 6.0 * i, 9.0 if ch in ".org" else 12.0, False) for i, ch in enumerate(line)]
    assert _reconstruct_text_from_records(records, 0, 10, 80, 20) == "https://example"[:14]
    assert _reconstruct_text_from_records(records, 0, 10, 80, 20, complete_lines=True) == line


def _two_lines(first, second, inside, *, edge=20.0, step=2.0):
    """Two lines with the edge of a box between them, which the *inside* letters of the first cross.

    The box reaches from the edge down, or with a negative *step* up.
    """
    records = [
        (ch, i, edge - step / 4 if ch in inside else edge + step, False)
        for i, ch in enumerate(first)
    ]
    records.append(("\n", 0.0, 0.0, True))
    return records + [(ch, i, edge - 4 * step, False) for i, ch in enumerate(second)]


@pytest.mark.parametrize(
    "line,inside",
    [
        ("Fig. 12.", "g."),  # the label of a figure
        ("Adjusted for age, sex, NEWS2, CFS, and frailty.", ",."),
        ("*Contributed equally", "gqy*"),
    ],
)
def test_extraction_leaves_out_the_pieces_of_the_line_next_to_a_region(line, inside):
    lower, upper = (0, 0, 100, 20), (0, 20, 100, 40)

    def read(records, box):
        return _reconstruct_text_from_records(
            records, *box, complete_lines=True, others=[lower, upper]
        )

    above = _two_lines(line, "Schematic pipeline", inside)
    assert read(above, lower) == "Schematic pipeline"
    assert _reconstruct_text_from_records(above, *lower) != "Schematic pipeline"
    below = _two_lines(line, "Schematic pipeline", inside, step=-2.0)
    assert read(below, upper) == "Schematic pipeline"


@pytest.mark.parametrize(
    ("inside", "other", "read"),
    [
        ("g.", None, True),  # three of seven letters
        ("g", None, False),
        # Another box holds one, three or four letters of the line, or none.
        ("g.", (4.5, 21, 5.5, 40), True),
        ("g.", (0, 21, 5.5, 40), True),
        ("g.", (0, 21, 100, 40), False),
        ("g.", (0, 30, 100, 40), True),
        # A box around both lines reads them.
        ("g.", (0, 0, 100, 40), False),
    ],
)
def test_a_line_is_read_with_a_third_of_it_where_no_other_region_holds_more(inside, other, read):
    """The layout model can miss a line that stands close to a region: nobody else reads it."""
    records = _two_lines("Fig. 12.", "Schematic pipeline", inside)
    box = (0, 0, 100, 20)
    others = [box] if other is None else [box, other]
    content = _reconstruct_text_from_records(records, *box, complete_lines=True, others=others)
    assert content == ("Fig. 12.\r\nSchematic pipeline" if read else "Schematic pipeline")


def test_a_line_between_two_regions_belongs_to_the_one_that_holds_most_of_it():
    records = _two_lines("Key Points", "Schematic pipeline", "eyons")
    lower, upper, around = (0, 0, 100, 20), (0, 17, 100, 40), (0, 0, 100, 40)

    def read(box, *others):
        return _reconstruct_text_from_records(records, *box, complete_lines=True, others=others)

    both = "Key Points\r\nSchematic pipeline"
    assert read(lower, lower) == both
    assert read(lower, lower, upper) == "Schematic pipeline"
    assert read(upper, lower, upper) == "Key Points"
    # A list around its entries is compared with them later.
    assert read(lower, lower, around) == read(around, lower, around) == both


@pytest.mark.parametrize("gap", [0.0, 0.5])
def test_a_line_that_two_regions_hold_in_equal_parts_belongs_to_the_lower_one(gap):
    records = _two_lines("bdpq", "Schematic pipeline", "pq")
    lower, upper = (0, 0, 100, 20 - gap), (0, 20 + gap, 100, 40)

    def read(box):
        others = [upper, lower]
        return _reconstruct_text_from_records(records, *box, complete_lines=True, others=others)

    assert (read(upper), read(lower)) == ("", "bdpq\r\nSchematic pipeline")


def test_the_styled_text_of_a_region_has_the_characters_of_its_content():
    """The byline tells raised numbers from it, if the characters are the same."""
    from bibr.ocr.char_styles import styled_text_in_box
    from bibr.ocr.native_text import _IndexedRecords
    from bibr.utils.inline_markup import SUP

    names = "Ann Lee1, Bo Ro2"
    byline = "Ann Lee<sup>1</sup>, Bo Ro<sup>2</sup>"
    for records, content, styled in [
        # The line above the box, and a line of the box with its numbers outside.
        (_two_lines("Fig. 12.", names, "g."), names, byline),
        (_two_lines(names, "Lab", "AnLeBoR, "), names + "\r\nLab", byline + "\nLab"),
    ]:
        records = _IndexedRecords(records)
        styles = {(float(x), y): SUP for ch, x, y, _ in records if ch in "12"}
        box, above = (0, 0, 100, 20), (0, 20, 100, 40)
        assert styled_text_in_box(records, styles, *box, others=[box, above]) == styled
        assert content == _reconstruct_text_from_records(
            records, *box, complete_lines=True, others=[box, above]
        )
    # A raised number to the right of the box, and a line that ends beyond it.
    records, side = _cut_at_a_side("Ann Lee, Bo Ro|2")
    records = _IndexedRecords(records)
    assert styled_text_in_box(records, {(records[-1][1], 12.0): SUP}, 0, 0, side, 20) == (
        "Ann Lee, Bo Ro<sup>2</sup>"
    )


@pytest.mark.parametrize("height", [19.0, 20.0], ids=["in the box", "on the edge of two boxes"])
def test_a_raised_mark_at_the_end_of_the_line_before_stays_with_the_line_it_opens(height):
    """PDFium puts the 9 of "9 Department" behind "Bulgaria"."""
    line = "Plovdiv, Bulgaria "
    records = [(ch, i + 9, 19.5 if ch == "," else 22.0, False) for i, ch in enumerate(line)]
    records += [("9", 3, height, False), ("\n", 0.0, 0.0, True)]
    records += [(ch, i + 5, 12.0, False) for i, ch in enumerate("Department of Ice")]
    above = (0, 20, 100, 40)
    assert (
        _reconstruct_text_from_records(
            records, 0, 0, 100, 20, complete_lines=True, others=[(0, 0, 100, 20), above]
        )
        == "9\r\nDepartment of Ice"
    )


def test_a_line_that_runs_up_the_page_can_belong_to_two_regions():
    records = [(ch, 50.0, float(3 * i), False) for i, ch in enumerate("Number of glaciers")]
    strict = _reconstruct_text_from_records(records, 40, 0, 60, 20)
    assert strict == "Number "
    assert _reconstruct_text_from_records(records, 40, 0, 60, 20, complete_lines=True) == strict


def test_a_line_that_runs_up_the_page_keeps_its_first_letter():
    line = "Number of glaciers"
    records = [(ch, 50.0, float(3 * i), False) for i, ch in enumerate(line)]
    assert _reconstruct_text_from_records(records, 40, 1.5, 60, 60) == line[1:]
    assert _reconstruct_text_from_records(records, 40, 1.5, 60, 60, complete_lines=True) == line


def test_line_completion_leaves_the_raised_mark_that_opens_the_next_line():
    line = "Plovdiv, Bulgaria "
    records = [(ch, i + 9, 9.0 if ch == "," else 12.0, False) for i, ch in enumerate(line)]
    records.append(("9", 3, 9.0, False))
    assert _reconstruct_text_from_records(records, 0, 10, 100, 20, complete_lines=True) == line


def test_line_completion_does_not_take_a_mark_from_another_line():
    records = [
        (ch, i, -1 if ch == "." else 12, False) for i, ch in enumerate("https://example.org")
    ]
    assert _reconstruct_text_from_records(records, 0, 10, 100, 20, complete_lines=True) == (
        "https://exampleorg"
    )


def test_fill_resolves_stx_soft_hyphens_before_corruption_gate(monkeypatch):
    """PDFium uses STX for benign line-end hyphens in some native text layers.

    Resolve the marker with the shared OCR-artifact logic instead of rejecting
    the whole region as a corrupt CMap. The resolver joins wrapped words while
    preserving genuine compound hyphens.
    """
    import bibr.ocr.native_text as native_mod

    pdf_bytes = FIXTURE_PDF.read_bytes()
    native_text = "Interviews were con\x02ducted with self\x02proclaimed users."
    monkeypatch.setattr(native_mod, "_text_from_bbox_on_textpage", lambda *a, **k: native_text)

    regions = [
        [{"label": "text", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]
    ]
    filled = fill_regions_from_native_text(
        pdf_bytes, regions, min_chars=5, eligible_labels=frozenset({"text"})
    )

    assert filled[0][0]["_native_text_used"] is True
    assert filled[0][0]["content"] == "Interviews were conducted with self-proclaimed users."


@pytest.mark.parametrize(
    "critical_label",
    ["text", "content", "vertical_text", "reference", "reference_content"],
)
def test_fill_rejects_source_backed_private_use_critical_region_only(monkeypatch, critical_label):
    """A single PUA glyph in a citation-critical region forces OCR, while a
    clean sibling remains on the native path with its exact source geometry."""
    import bibr.ocr.native_text as native_mod

    source = json.loads(PUA_SOURCE_FIXTURE.read_text(encoding="utf-8"))
    clean, corrupt = source["regions"]
    by_bbox = {
        tuple(clean["bbox_2d"]): clean["native_text"],
        tuple(corrupt["bbox_2d"]): corrupt["native_text"],
    }
    monkeypatch.setattr(
        native_mod,
        "_text_from_bbox_on_textpage",
        lambda _textpage, _crop_box, bbox, **_kwargs: by_bbox[tuple(bbox)],
    )
    regions = [
        [
            {"label": clean["label"], "task_type": "text", "bbox_2d": clean["bbox_2d"]},
            {"label": critical_label, "task_type": "text", "bbox_2d": corrupt["bbox_2d"]},
        ]
    ]

    fill_regions_from_native_text(FIXTURE_PDF.read_bytes(), regions, min_chars=5)

    assert source["source_page"] == 3
    assert regions[0][0]["_native_text_used"] is True
    assert regions[0][0]["content"] == clean["native_text"]
    assert "_native_text_candidate" not in regions[0][0]
    assert regions[0][1].get("_native_text_used") is None
    assert regions[0][1]["_native_text_candidate"] == corrupt["native_text"]
    assert regions[0][1]["_native_text_rejection_reason"] == "private_use"


def test_private_use_fallback_is_label_scoped_not_global(monkeypatch):
    """PUA fallback must not alter the general usability predicate or broaden
    beyond citation-critical labels."""
    import bibr.ocr.native_text as native_mod

    text = "A sufficiently long document title with one private glyph  in context"
    monkeypatch.setattr(native_mod, "_text_from_bbox_on_textpage", lambda *_a, **_k: text)
    regions = [[{"label": "doc_title", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000]}]]

    fill_regions_from_native_text(FIXTURE_PDF.read_bytes(), regions, min_chars=5)

    assert _is_native_text_usable(text, min_printable_ratio=0.85) is True
    assert regions[0][0]["_native_text_used"] is True
    assert regions[0][0]["content"] == text
    assert "_native_text_rejection_reason" not in regions[0][0]


def test_fill_skips_region_with_fffd_heavy_native_text(monkeypatch):
    import bibr.ocr.native_text as native_mod

    pdf_bytes = FIXTURE_PDF.read_bytes()
    corrupt_text = "�" * 40

    monkeypatch.setattr(native_mod, "_text_from_bbox_on_textpage", lambda *a, **k: corrupt_text)

    regions = [
        [{"label": "text", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]
    ]
    filled = fill_regions_from_native_text(
        pdf_bytes, regions, min_chars=5, eligible_labels=frozenset({"text"})
    )
    assert filled[0][0].get("_native_text_used", False) is False


def test_fill_respects_custom_min_printable_ratio(monkeypatch):
    """Callers can relax the printable-ratio gate (e.g. via config) to accept
    noisier-but-not-garbage text."""
    import bibr.ocr.native_text as native_mod

    pdf_bytes = FIXTURE_PDF.read_bytes()
    noisy_text = "clean words here" + "★☆♦♣" * 5

    monkeypatch.setattr(native_mod, "_text_from_bbox_on_textpage", lambda *a, **k: noisy_text)

    regions = [
        [{"label": "text", "task_type": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]
    ]
    filled = fill_regions_from_native_text(
        pdf_bytes,
        regions,
        min_chars=5,
        eligible_labels=frozenset({"text"}),
        min_printable_ratio=0.85,
    )
    assert filled[0][0].get("_native_text_used", False) is False

    filled = fill_regions_from_native_text(
        pdf_bytes,
        regions,
        min_chars=5,
        eligible_labels=frozenset({"text"}),
        min_printable_ratio=0.2,
    )
    assert filled[0][0]["_native_text_used"] is True


def test_fill_partial_mutation_can_be_cleaned_up():
    """If fill is interrupted mid-iteration, the caller can restore regions
    to an OCR-eligible state by clearing the _native_text_used flag and content."""
    # Simulate a partial mutation: first region flagged, second not.
    pages_regions = [
        [
            {
                "label": "text",
                "bbox_2d": [0, 0, 1000, 500],
                "content": "pre-filled",
                "_native_text_used": True,
            },
            {"label": "text", "bbox_2d": [0, 500, 1000, 1000], "content": ""},
        ]
    ]
    # Caller cleanup (what the pipeline hooks' except blocks do):
    for page in pages_regions:
        for r in page:
            if r.pop("_native_text_used", False):
                r["content"] = ""

    assert pages_regions[0][0].get("_native_text_used") is None
    assert pages_regions[0][0]["content"] == ""
    assert pages_regions[0][1].get("_native_text_used") is None
    assert pages_regions[0][1]["content"] == ""


# --- Page /Rotate (audit [16]) ----------------------------------------------


def _rotated_pdf(rotate: int) -> bytes:
    """A 600x800 page with ALPHA near the top-left and OMEGA near the
    bottom-right in *unrotated* user space, carrying ``/Rotate rotate``."""
    content = b"BT /F1 24 Tf 50 750 Td (ALPHA) Tj ET\nBT /F1 24 Tf 460 50 Td (OMEGA) Tj ET\n"
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        (
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 800]/Rotate "
            + str(rotate).encode()
            + b"/Resources<</Font<</F1 5 0 R>>>>/Contents 4 0 R>>"
        ),
        b"<</Length " + str(len(content)).encode() + b">>stream\n" + content + b"endstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += str(index).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        b"trailer<</Size "
        + str(len(objects) + 1).encode()
        + b"/Root 1 0 R>>\nstartxref\n"
        + str(xref_at).encode()
        + b"\n%%EOF\n"
    )
    return bytes(out)


_ROTATION_QUADRANTS = {
    # (rotation) -> (quadrant holding ALPHA, quadrant holding OMEGA) in the
    # rendered image the layout detector indexes. Verified against
    # page.render(): rotation moves the ink, and the text layer does not move
    # with it.
    0: ("top-left", "bottom-right"),
    90: ("top-right", "bottom-left"),
    180: ("bottom-right", "top-left"),
    270: ("bottom-left", "top-right"),
}

_QUADRANT_BBOX = {
    "top-left": [0, 0, 300, 300],
    "top-right": [700, 0, 1000, 300],
    "bottom-left": [0, 700, 300, 1000],
    "bottom-right": [700, 700, 1000, 1000],
}


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_native_text_follows_page_rotation(rotation):
    """``page.render()`` applies ``/Rotate``, so on a 90/270 page the image is
    transposed while the CropBox and char boxes stay unrotated. Mapping the
    layout bbox through the CropBox alone returned '' for every text region."""
    pdf_bytes = _rotated_pdf(rotation)
    alpha_quadrant, omega_quadrant = _ROTATION_QUADRANTS[rotation]

    alpha = get_native_text_in_bbox(
        pdf_bytes, page_idx=0, bbox_normalized=_QUADRANT_BBOX[alpha_quadrant]
    )
    omega = get_native_text_in_bbox(
        pdf_bytes, page_idx=0, bbox_normalized=_QUADRANT_BBOX[omega_quadrant]
    )

    assert "ALPHA" in alpha
    assert "OMEGA" not in alpha
    assert "OMEGA" in omega
    assert "ALPHA" not in omega


# --- CropBox origin (audit [33]) --------------------------------------------


def test_bbox_pdf_pts_shares_the_frame_page_dimensions_describe():
    """``page.get_size()`` reports the CropBox extent while ``_bbox_pdf_pts``
    included the CropBox origin, so ``0 <= x1 <= x2 <= page_w`` was false on
    any page whose CropBox does not start at (0, 0) — and
    ``front_role_features.from_pdf_bbox`` divides by exactly those dimensions.
    """
    import pypdfium2

    from bibr.ocr.native_text import (
        _attach_bbox_pdf_pts,
        _attach_page_dimensions,
        _page_crop_box,
        _page_rotation,
    )

    fixture = Path(__file__).parent / "fixtures" / "cropbox_offset_sample.pdf"
    doc = pypdfium2.PdfDocument(fixture.read_bytes())
    try:
        page = doc[0]
        regions = [{"label": "text", "bbox_2d": [0, 0, 1000, 1000]}]
        _attach_page_dimensions(page, regions)
        _attach_bbox_pdf_pts(_page_crop_box(page), regions, _page_rotation(page))
        page.close()
    finally:
        doc.close()

    region = regions[0]
    x1, y1, x2, y2 = region["_bbox_pdf_pts"]
    assert 0 <= x1 <= x2 <= region["_page_w"] + 0.01
    assert 0 <= y1 <= y2 <= region["_page_h"] + 0.01


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#146: a figure caption printed sideways is read only by the text "
        "recognition, not from the text layer"
    ),
)
def test_rotated_figure_title_strip_uses_native_text():
    from bibr.ocr.native_text import fill_native_text_and_fonts, resolve_eligible_labels
    from tests.ocr.test_watermark_text import _bt, _pdf

    caption = "Figure 1. Rotated side caption strip."
    pdf_bytes = _pdf(_bt(caption, 50.0, 200.0, size=10.0, angle=90.0))
    regions = [{"label": "figure_title", "bbox_2d": [50.0, 200.0, 110.0, 750.0], "content": ""}]

    fill_native_text_and_fonts(
        pdf_bytes,
        [regions],
        min_chars=3,
        eligible_labels=resolve_eligible_labels(True, False),
    )

    assert regions[0].get("_native_text_used") is True
    assert "Figure 1." in regions[0]["content"]


def test_zero_ink_soft_hyphen_dropped_while_printed_soft_hyphen_kept(monkeypatch):
    """Mode A + Blocker 1/2: zero-ink U+00AD is dropped, raised 10−6 -> 10⁻⁶, inked U+00AD preserved."""
    from bibr.ocr.native_text import _resolve_region_hyphens
    from evaluation.jats_text import p_values

    # Recorded from 10.1186/s44342-026-00097-0 p.8: "×\u2009\xad10−6"
    sci_chars = [
        ("P", (315.0, 458.9, 320.0, 465.3), (314.5, 456.0, 320.5, 466.5)),
        ("=", (320.5, 460.5, 325.5, 463.5), (320.5, 456.0, 325.5, 466.5)),
        ("2", (326.0, 458.9, 330.0, 465.3), (325.8, 456.0, 330.2, 466.5)),
        (".", (330.3, 458.9, 332.0, 460.0), (330.2, 456.0, 332.2, 466.5)),
        ("4", (332.3, 458.9, 336.0, 465.3), (332.2, 456.0, 336.2, 466.5)),
        ("5", (336.3, 458.9, 339.0, 465.3), (336.2, 456.0, 339.2, 466.5)),
        ("\u00d7", (339.3, 458.7, 344.7, 464.1), (339.2, 456.0, 345.0, 466.5)),
        ("\u2009", (345.3, 458.9, 346.0, 458.9), (345.0, 456.0, 346.0, 466.5)),
        ("\u00ad", (346.0, 458.9, 346.6, 458.9), (346.0, 456.0, 346.6, 466.5)),  # zero height
        ("1", (347.5, 458.9, 350.9, 465.3), (347.0, 456.0, 351.2, 466.5)),
        ("0", (352.0, 458.8, 356.4, 465.3), (351.5, 456.0, 356.8, 466.5)),
        ("\u2212", (357.2, 464.3, 361.0, 464.8), (357.0, 461.5, 361.2, 468.0)),
        ("6", (361.8, 462.7, 364.8, 467.4), (361.4, 461.5, 365.0, 468.0)),
    ]
    got = _line_text(monkeypatch, sci_chars, 310.0, 450.0, 370.0, 475.0)
    assert got == "P=2.45\u00d7\u200910\u207b\u2076"
    assert "\u00ad" not in got
    resolved = _resolve_region_hyphens(got, "text")
    _, powers = p_values(resolved)
    assert powers == {("=", 2.45e-6, True): 1}

    # Zero-height U+00AD after NBSP before a word ("of\xa0\xadBrdU").
    word_chars = [
        ("o", (100.0, 458.9, 105.0, 464.0), (100.0, 456.0, 105.0, 466.5)),
        ("f", (105.2, 458.9, 108.5, 465.5), (105.0, 456.0, 108.5, 466.5)),
        ("\u00a0", (108.5, 458.9, 111.0, 458.9), (108.5, 456.0, 111.0, 466.5)),
        ("\u00ad", (111.0, 458.9, 111.6, 458.9), (111.0, 456.0, 111.6, 466.5)),  # zero height
        ("B", (111.8, 458.9, 117.0, 465.3), (111.6, 456.0, 117.2, 466.5)),
        ("r", (117.2, 458.9, 120.5, 464.0), (117.2, 456.0, 120.8, 466.5)),
    ]
    assert _line_text(monkeypatch, word_chars, 95.0, 450.0, 130.0, 475.0) == "of\u00a0Br"

    # Negative control: inked U+00AD (height = 0.58 pt) mid-word or minus stays literal "-".
    inked_chars = [
        ("t", (100.0, 458.9, 103.5, 465.0), (100.0, 456.0, 103.5, 466.5)),
        ("\u00ad", (103.8, 461.1, 106.5, 461.68), (103.6, 456.0, 106.7, 466.5)),
        ("s", (106.8, 458.9, 110.5, 464.0), (106.7, 456.0, 110.8, 466.5)),
    ]
    assert _line_text(monkeypatch, inked_chars, 95.0, 450.0, 120.0, 475.0) == "t\u00ads"
    assert _resolve_region_hyphens("y = 2 \u00d7 \u00ad10.5 and z = \u00adx", "text") == (
        "y = 2 \u00d7 -10.5 and z = -x"
    )
    assert _resolve_region_hyphens("SARS-\u00adCoV-2", "text") == "SARS-CoV-2"


def test_raised_non_breaking_hyphen_in_exponent_rewrites_to_superscript_not_inline_range(
    monkeypatch,
):
    """Mode B + Nit 1: raised 10‑4 / 10‐12 -> 10⁻⁴ / 10⁻¹² (no synthetic space); baseline (10‑12) stays."""
    # Raised U+2011 after "10" and before raised "4" (10.3892/or.2026.9232 geometry).
    exp_chars = [
        ("1", (100.0, 188.3, 105.0, 198.0), (99.5, 185.0, 105.5, 198.6)),
        ("0", (105.5, 188.3, 110.5, 198.0), (105.5, 185.0, 111.0, 198.6)),
        ("\u2011", (111.2, 194.0, 114.2, 195.0), (111.1, 191.2, 114.4, 199.4)),
        ("4", (114.5, 192.5, 118.0, 198.5), (114.4, 191.2, 118.2, 199.4)),
    ]
    assert _line_text(monkeypatch, exp_chars, 95.0, 180.0, 125.0, 205.0) == "10\u207b\u2074"

    # Multi-digit raised U+2010 with wider gap between sign and "12" must NOT get a synthetic space.
    exp12_chars = [
        ("1", (100.0, 188.3, 105.0, 198.0), (99.5, 185.0, 105.5, 198.6)),
        ("0", (105.5, 188.3, 110.5, 198.0), (105.5, 185.0, 111.0, 198.6)),
        ("\u2010", (111.2, 194.0, 114.2, 195.0), (111.1, 191.2, 114.4, 199.4)),
        ("1", (116.2, 192.5, 119.5, 198.5), (116.0, 191.2, 119.8, 199.4)),
        ("2", (119.8, 192.5, 123.0, 198.5), (119.8, 191.2, 123.3, 199.4)),
    ]
    assert _line_text(monkeypatch, exp12_chars, 95.0, 180.0, 130.0, 205.0) == "10\u207b\u00b9\u00b2"

    # Negative control: same-baseline range "(10‑12)" stays U+2011.
    range_chars = [
        ("(", (100.0, 129.0, 104.0, 141.0), (99.5, 127.2, 104.5, 144.1)),
        ("1", (104.5, 130.0, 110.0, 140.0), (104.5, 127.2, 110.2, 144.1)),
        ("0", (110.5, 130.0, 116.0, 140.0), (110.2, 127.2, 116.2, 144.1)),
        ("\u2011", (116.5, 133.5, 120.5, 135.0), (116.2, 127.2, 120.8, 144.1)),
        ("1", (121.0, 130.0, 126.5, 140.0), (120.8, 127.2, 126.8, 144.1)),
        ("2", (127.0, 130.0, 132.5, 140.0), (126.8, 127.2, 132.8, 144.1)),
        (")", (133.0, 129.0, 137.0, 141.0), (132.8, 127.2, 137.5, 144.1)),
    ]
    assert _line_text(monkeypatch, range_chars, 95.0, 120.0, 145.0, 150.0) == "(10\u201112)"


def test_generated_space_inside_raised_negative_exponent_dropped_but_printed_or_baseline_kept(
    monkeypatch,
):
    """Mode C: PDFium generated space in raised 10− 3 is dropped -> 10⁻³; printed/baseline spaces stay."""
    # Real 10.1002/nap2.70402 loose-box geometry where (117.8 - 116.7)/9.0 = 0.1222 > 0.12.
    raised_chars = [
        ("1", (106.5, 290.8, 111.0, 297.2), (106.2, 289.2, 111.3, 298.2)),
        ("0", (111.5, 290.8, 116.4, 297.2), (111.3, 289.2, 116.7, 298.2)),
        ("\u2212", (118.0, 296.0, 121.7, 296.8), (117.8, 293.9, 121.9, 299.5)),
        (" ", (121.9, 293.9, 123.3, 299.5), (121.9, 293.9, 123.3, 299.5)),
        ("3", (123.5, 294.8, 126.2, 299.2), (123.3, 293.5, 126.4, 299.8)),
    ]
    monkeypatch.setattr(
        pypdfium2.raw, "FPDFText_GetUnicode", lambda _raw, index: ord(raised_chars[index][0])
    )
    # Generated space (index 3) is dropped and exponent becomes Unicode superscript.
    monkeypatch.setattr(
        pypdfium2.raw, "FPDFText_IsGenerated", lambda _raw, index: 1 if index == 3 else 0
    )
    gen_records = _build_page_char_records(_BoxTextPage(raised_chars))
    assert (
        _reconstruct_text_from_records(gen_records, 100.0, 285.0, 135.0, 305.0) == "10\u207b\u00b3"
    )

    # Negative control 1: printed space (gen=0) is kept.
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_IsGenerated", lambda _raw, _index: 0)
    printed_records = _build_page_char_records(_BoxTextPage(raised_chars))
    assert (
        _reconstruct_text_from_records(printed_records, 100.0, 285.0, 135.0, 305.0) == "10\u2212 3"
    )

    # Negative control 2: baseline subtraction "10 − 3" keeps its generated space.
    baseline_chars = [
        ("1", (106.5, 290.8, 111.0, 297.2), (106.2, 289.2, 111.3, 298.2)),
        ("0", (111.5, 290.8, 116.4, 297.2), (111.3, 289.2, 116.7, 298.2)),
        ("\u2212", (118.0, 293.0, 121.7, 293.8), (117.8, 289.2, 121.9, 298.2)),
        (" ", (121.9, 289.2, 123.3, 298.2), (121.9, 289.2, 123.3, 298.2)),
        ("3", (123.5, 290.8, 126.2, 297.2), (123.3, 289.2, 126.4, 298.2)),
    ]
    monkeypatch.setattr(
        pypdfium2.raw, "FPDFText_GetUnicode", lambda _raw, index: ord(baseline_chars[index][0])
    )
    monkeypatch.setattr(
        pypdfium2.raw, "FPDFText_IsGenerated", lambda _raw, index: 1 if index == 3 else 0
    )
    base_records = _build_page_char_records(_BoxTextPage(baseline_chars))
    assert _reconstruct_text_from_records(base_records, 100.0, 285.0, 135.0, 305.0) == "10 \u2212 3"


def test_ocr_to_export_to_jats_p_power_end_to_end(monkeypatch):
    """End-to-end OCR -> PaperContents -> export_paper_to_json -> JATS p_power scorer check."""
    from bibr.export.json_export import export_paper_to_json
    from bibr.extract.equation_extractor import EquationExtractor
    from bibr.input.file import InputFile, InputFormat
    from bibr.input.xml_entities import parse_xml
    from bibr.ocr.native_text import _resolve_region_hyphens
    from bibr.paper import Paper
    from bibr.paper_contents import PaperContents, PaperSection, PaperSentence
    from evaluation.jats_metrics import read_key, read_prediction, score

    sci_chars = [
        ("P", (315.0, 458.9, 320.0, 465.3), (314.5, 456.0, 320.5, 466.5)),
        ("=", (320.5, 460.5, 325.5, 463.5), (320.5, 456.0, 325.5, 466.5)),
        ("2", (326.0, 458.9, 330.0, 465.3), (325.8, 456.0, 330.2, 466.5)),
        (".", (330.3, 458.9, 332.0, 460.0), (330.2, 456.0, 332.2, 466.5)),
        ("4", (332.3, 458.9, 336.0, 465.3), (332.2, 456.0, 336.2, 466.5)),
        ("5", (336.3, 458.9, 339.0, 465.3), (336.2, 456.0, 339.2, 466.5)),
        ("\u00d7", (339.3, 458.7, 344.7, 464.1), (339.2, 456.0, 345.0, 466.5)),
        ("\u2009", (345.3, 458.9, 346.0, 458.9), (345.0, 456.0, 346.0, 466.5)),
        ("\u00ad", (346.0, 458.9, 346.6, 458.9), (346.0, 456.0, 346.6, 466.5)),
        ("1", (347.5, 458.9, 350.9, 465.3), (347.0, 456.0, 351.2, 466.5)),
        ("0", (352.0, 458.8, 356.4, 465.3), (351.5, 456.0, 356.8, 466.5)),
        ("\u2212", (357.2, 464.3, 361.0, 464.8), (357.0, 461.5, 361.2, 468.0)),
        ("6", (361.8, 462.7, 364.8, 467.4), (361.4, 461.5, 365.0, 468.0)),
    ]
    cleaned = _resolve_region_hyphens(
        _line_text(monkeypatch, sci_chars, 310.0, 450.0, 370.0, 475.0), "text"
    )
    sec = PaperSection(section_id=1, header="Results", level=1, parent_section_id=None)
    sent = PaperSentence(text_id=1, text=cleaned, section_id=1, paragraph_id=1, from_ocr=False)
    contents = PaperContents(
        sentences=[sent], sections=[sec], tables=[], links=[], sections_text={1: cleaned}
    )
    contents.equations = EquationExtractor().extract_from_sentences(
        contents.sentences, contents.sections, repair_glitches=True
    )
    contents.finalize_text()
    out = export_paper_to_json(
        Paper(
            InputFile("paper.pdf", input_format=InputFormat(".pdf", "", "pdf")), contents=contents
        )
    )
    xml = (
        b"<article><front><article-meta/></front>"
        b"<body><p>P=2.45\xc3\x9710<sup>\xe2\x88\x926</sup></p></body><back/></article>"
    )
    asked = read_key(parse_xml(xml), "")
    assert score(asked, read_prediction(out, None, asked))["p_power"] == [1, 1, 1, 1]
    assert out["stat"][0]["rhs"] == "2.45\u00d7 10\u207b\u2076"
