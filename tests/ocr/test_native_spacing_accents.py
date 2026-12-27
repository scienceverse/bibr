"""Spacing accents set over or under a letter are composed with it.

TeX and some other generators set an accented letter as the letter plus a
spacing accent glyph moved onto it, and pdfium reports the two chars in either
order: reference and author names came out as "Bas¸kaya", "Brˇci´c",
"Ca´rcel". The fixtures draw each glyph as its own Helvetica object with
StandardEncoding codes for the accents, centred on the letter.
"""

from __future__ import annotations

import pypdfium2
import pytest

from bibr.ocr.native_text import (
    _spacing_accent_targets,
    fill_regions_from_native_text,
    get_native_text_in_bbox,
)
from bibr.ocr.pdf_inspection import inspect_pdf
from bibr.ocr.text_layer import read_text_layer
from tests.document._pdfs import serialize_pdf
from tests.ocr.test_watermark_text import _bt, _pdf, _width

_WHOLE_PAGE = [0.0, 0.0, 1000.0, 1000.0]
# StandardEncoding codes and Helvetica widths of the accent glyphs.
_ACCENTS = {
    "´": ("\xc2", 333),
    "ˇ": ("\xcf", 333),
    "¸": ("\xcb", 333),
    "¨": ("\xc8", 333),
    "`": ("\xc1", 333),
    "ˆ": ("\xc3", 333),
    "˜": ("\xc4", 333),
    "¯": ("\xc5", 333),
}
_DOTLESS_I = ("\xf5", 278)


def _name(
    parts: list[tuple[str, str | None]],
    *,
    x: float = 72.0,
    y: float = 700.0,
    accent_first: bool = False,
    accents_last: bool = False,
    size: float = 12.0,
) -> bytes:
    """Draw *parts* as (letter, accent or None); an accent is centred on its letter."""
    out = last = b""
    for letter, accent in parts:
        code, width = _DOTLESS_I if letter == "ı" else (letter, None)
        advance = (width / 1000.0 * size) if width else _width(letter, size)
        letter_obj = _bt(code, x, y, size=size)
        accent_obj = b""
        if accent is not None:
            accent_code, accent_width = _ACCENTS[accent]
            ax = x + (advance - accent_width / 1000.0 * size) / 2.0
            accent_obj = _bt(accent_code, ax, y, size=size)
        if accents_last:
            last += accent_obj
            accent_obj = b""
        out += accent_obj + letter_obj if accent_first else letter_obj + accent_obj
        x += advance
    return out + last


def _plain(text: str) -> list[tuple[str, str | None]]:
    return [(ch, None) for ch in text]


def _text(content: bytes) -> str:
    return get_native_text_in_bbox(_pdf(content), 0, _WHOLE_PAGE)


def test_caron_and_acute_before_their_letters():
    parts = _plain("Br") + [("c", "ˇ"), ("i", None), ("c", "´")]

    assert _text(_name(parts, accent_first=True)) == "Brčić"


def test_cedilla_after_its_letter():
    parts = _plain("Ba") + [("s", "¸")] + _plain("kaya")

    assert _text(_name(parts)) == "Başkaya"


def test_acute_after_its_letter():
    parts = [("C", None), ("a", "´")] + _plain("rcel")

    assert _text(_name(parts)) == "Cárcel"


def test_acute_on_a_dotless_i():
    parts = _plain("Mart") + [("ı", "´")] + _plain("nez")

    assert _text(_name(parts)) == "Martínez"


def test_acute_typed_as_an_apostrophe_stays():
    """The accent sits in its own advance between two letters, over neither."""
    content = _bt("don", 72.0, 700.0) + _bt("\xc2", 72.0 + _width("don"), 700.0)
    content += _bt("t", 72.0 + _width("don") + 4.0, 700.0)

    assert _text(content) == "don´t"


def test_reference_page_lines_are_composed():
    parts = _plain("Ba") + [("s", "¸")] + _plain("kaya, A. (2020). Title.")
    inspection = inspect_pdf(
        _pdf(_name(parts)),
        [[{"label": "text", "bbox_2d": [0.0, 0.0, 1000.0, 1000.0], "content": ""}]],
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=True,
        min_chars=3,
        min_printable_ratio=0.85,
    )

    assert [line["text"] for line in inspection.page_lines] == ["Başkaya, A. (2020). Title."]


def test_tilde_after_its_letter():
    parts = [*_plain("Pe"), ("n", "˜"), ("a", None)]

    assert _text(_name(parts)) == "Peña"


def test_circumflex_and_acute_before_their_letters():
    parts = [("C", None), ("o", "ˆ"), ("t", None), ("e", "´")]

    assert _text(_name(parts, accent_first=True)) == "Côté"


def test_grave_after_its_letter():
    parts = [*_plain("Universit"), ("a", "`")]

    assert _text(_name(parts)) == "Università"


def test_macron_after_its_letter():
    parts = [*_plain("T"), ("o", "¯"), *_plain("kyo")]

    assert _text(_name(parts)) == "Tōkyo"


def test_accents_that_are_drawn_after_their_line():
    """They came out as "Paez and Losing ´¨, 2017", and no citation found its reference."""
    parts = [("P", None), ("a", "´"), *_plain("ez and L"), ("o", "¨"), *_plain("sing, 2017")]

    assert _text(_name(parts, accents_last=True)) == "Páez and Lösing, 2017"


def test_an_accent_finds_its_letter_a_line_of_glyphs_back():
    """pdfium leaves some accents where the PDF draws them, at the end of the line."""
    letters = "PaezandLosing"
    glyphs = [(char, (6.0 * at, 0.0, 6.0 * at + 5.0, 5.0)) for at, char in enumerate(letters)]
    for char, accent in (("a", "´"), ("o", "¨")):
        left = 6.0 * letters.index(char)
        glyphs.append((accent, (left + 1.0, 6.0, left + 4.0, 8.0)))

    assert _spacing_accent_targets(glyphs) == {13: 1, 14: 8}


def test_accent_at_a_line_end_does_not_land_on_the_next_line():
    """A trailing accent over the first letter of the line below stays put."""
    line = _name(_plain("Peoples"), y=700.0)
    end = 72.0 + _width("Peoples", 12.0)
    accent = _bt("\xc2", end, 700.0, size=12.0)
    below = _name(_plain("et al."), x=end - 1.0, y=688.0)

    text = _text(line + accent + below)

    assert "ét" not in text
    assert "et al." in text


def test_generated_space_after_a_composed_capital_is_dropped():
    parts = [("E", "´"), *_plain("rica")]

    assert _text(_name(parts)) == "Érica"


@pytest.mark.parametrize(
    ("word", "link", "expected"),
    [
        ("caf", "https://osf.io/abc", "café https://osf.io/abc"),
        ("Jos", "jose@uni.es", "José jose@uni.es"),
    ],
)
def test_space_after_a_word_final_accent_stays_before_a_link(word, link, expected):
    first = _name([*_plain(word), ("e", "´")])
    x = 72.0 + _width(word + "e", 12.0) + 3.5

    assert expected in _text(first + _name(_plain(link), x=x))


def test_mismapped_tounicode_stx_accent_does_not_become_a_hyphen():
    """A mid-word accent glyph mapped to U+0002 via ToUnicode is never a hyphen."""
    size = 12.0
    y = 700.0
    x = 72.0
    content = b""
    for ch in "de":
        content += _bt(ch, x, y, size=size)
        x += _width(ch, size)
    e_width = _width("e", size)
    accent_x = (x - e_width) + (e_width - 333 / 1000.0 * size) / 2.0
    content += b"BT /F2 12 Tf 1 0 0 1 %.2f %.2f Tm <41> Tj ET\n" % (accent_x, y)
    for ch in "termin":
        content += _bt(ch, x, y, size=size)
        x += _width(ch, size)
    content += _bt("e", x, y, size=size)
    content += _bt("\xc2", x + (e_width - 333 / 1000.0 * size) / 2.0, y, size=size)
    x += e_width
    content += _bt(" dans le texte de cette etude sur la memoire.", x, y, size=size)

    accent_glyph = b"333 0 60 600 280 780 d1\n60 600 220 180 re f\n"
    cmap = (
        b"begincmap\n1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        b"1 beginbfchar\n<41> <0002>\nendbfchar\nendcmap"
    )
    font_stx = (
        b"<< /Type /Font /Subtype /Type3 /BaseFont /ABCDEF+CustomSerif "
        b"/FontBBox [0 0 333 800] /FontMatrix [0.001 0 0 0.001 0 0] "
        b"/CharProcs << /acute_x 6 0 R >> "
        b"/Encoding << /Type /Encoding /Differences [65 /acute_x] >> "
        b"/FirstChar 65 /LastChar 65 /Widths [333] /ToUnicode 8 0 R >>"
    )
    pdf_bytes = serialize_pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 7 0 R >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            font_stx,
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(accent_glyph), accent_glyph),
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(cmap), cmap),
        ]
    )

    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        textpage = doc[0].get_textpage()
        try:
            raw = pypdfium2.raw
            assert raw.FPDFText_GetUnicode(textpage.raw, 2) == 0x02
            assert raw.FPDFText_IsHyphen(textpage.raw, 2) == 0
            assert raw.FPDFText_HasUnicodeMapError(textpage.raw, 2) == 0
        finally:
            textpage.close()
    finally:
        doc.close()

    regions = [[{"label": "text", "bbox_2d": _WHOLE_PAGE, "content": ""}]]
    fill_regions_from_native_text(pdf_bytes, regions, min_chars=5)
    text_layer = read_text_layer(
        pdf_bytes, [[{"label": "text", "bbox_2d": _WHOLE_PAGE, "content": ""}]]
    )

    assert text_layer.pages[0].ok
    tl_content = text_layer.layout_results[0][0]["content"]
    assert "terminé" in tl_content
    assert "dans le texte" in tl_content
    assert "-" not in tl_content
    assert "-" not in regions[0][0].get("content", "")


@pytest.mark.xfail(
    strict=True,
    reason=(
        '#154: an accent in another word ("García") makes a first name divided at the '
        'line end keep its hyphen ("Eliza-veta")'
    ),
)
def test_composed_accent_in_surname_does_not_keep_wrapped_first_name_hyphen():
    """Composing a surname's accent in an English paper must not keep a wrapped name's hyphen."""
    content = (
        _bt("Visual Attention and Memory Recall in Experimental Studies", 72.0, 740.0)
        + _bt("Participants completed the memory recall task under two experimental", 72.0, 710.0)
        + _bt("conditions and reported their confidence ratings after every trial.", 72.0, 694.0)
        + _bt("The results confirmed our hypothesis across all age groups.", 72.0, 678.0)
        + _bt("The analysis follows Eliza-", 72.0, 580.0)
        + _name(_plain("veta Garc") + [("ı", "´")] + _plain("a and colleagues."), x=72.0, y=564.0)
    )
    pdf_bytes = _pdf(content)
    bbox_body = [50.0, 40.0, 950.0, 175.0]
    bbox_cite = [50.0, 240.0, 950.0, 320.0]

    regions = [
        [
            {"label": "text", "bbox_2d": bbox_body, "content": ""},
            {"label": "text", "bbox_2d": bbox_cite, "content": ""},
        ]
    ]
    fill_regions_from_native_text(pdf_bytes, regions, min_chars=5)
    text_layer = read_text_layer(
        pdf_bytes,
        [
            [
                {"label": "text", "bbox_2d": bbox_body, "content": ""},
                {"label": "text", "bbox_2d": bbox_cite, "content": ""},
            ]
        ],
    )

    assert regions[0][1]["_native_text_used"] is True
    assert text_layer.pages[0].ok
    assert "García" in regions[0][1]["content"]
    expected = "The analysis follows Elizaveta García and colleagues."
    assert regions[0][1]["content"] == expected
    assert text_layer.layout_results[0][1]["content"] == expected
