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


def _pdf_with_accents(content: bytes, signs: list[str], *, bottom: int = 600) -> bytes:
    """A page with a font F2 whose letters A, B, ... draw an accent and mean *signs* (hex)."""
    glyph = b"333 0 60 %d 280 %d d1\n60 %d 220 180 re f\n" % (bottom, bottom + 180, bottom)
    names = b" ".join(b"/accent%d" % n for n in range(len(signs)))
    procs = b" ".join(b"/accent%d 6 0 R" % n for n in range(len(signs)))
    codes = b"".join(b"<%02x> <%s>\n" % (65 + n, sign.encode()) for n, sign in enumerate(signs))
    cmap = (
        b"begincmap\n1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        b"%d beginbfchar\n%sendbfchar\nendcmap" % (len(signs), codes)
    )
    font = (
        b"<< /Type /Font /Subtype /Type3 /BaseFont /ABCDEF+CustomSerif "
        b"/FontBBox [0 0 333 1000] /FontMatrix [0.001 0 0 0.001 0 0] "
        b"/CharProcs << %s >> /Encoding << /Type /Encoding /Differences [65 %s] >> "
        b"/FirstChar 65 /LastChar %d /Widths [%s] /ToUnicode 8 0 R >>"
        % (procs, names, 64 + len(signs), b" ".join([b"333"] * len(signs)))
    )
    return serialize_pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 7 0 R >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            font,
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(glyph), glyph),
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(cmap), cmap),
        ]
    )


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


def _drawn_late(words: list[tuple[str, dict[int, str]]], *, size: float = 12.0) -> bytes:
    """Draw *words*, each followed by its accents: the letters of font F2 by their place."""
    code, narrow = _DOTLESS_I

    def width(text: str) -> float:
        plain = text.replace(code, "")
        return _width(plain, size) + (len(text) - len(plain)) * narrow / 1000.0 * size

    x, out = 72.0, b""
    for word, signs in words:
        out += _bt(word, x, 700.0, size=size)
        for place, sign in signs.items():
            at = x + width(word[:place]) + (width(word[place]) - 0.34 * size) / 2.0
            out += b"BT /F2 %d Tf 1 0 0 1 %.2f 700 Tm (%s) Tj ET\n" % (size, at, sign.encode())
        x += width(word)
    return out


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        # "Moreno, \u0301 A." and "Dagovic \u030c ,\u0301 S."
        (
            [("Moreno,", {3: "A"}), (" A. and ", {}), ("Dasovic,", {2: "B", 6: "A"}), (" S.", {})],
            "Moréno, A. and Dašović, S.",
        ),
        # The accents of two words behind the second one.
        (
            [("del R\xf5o A, Guten", {5: "A", 14: "A"}), ("berg A. Rivers", {})],
            "del Río A, Guténberg A. Rivers",
        ),
    ],
)
def test_combining_accents_that_are_drawn_after_the_word(words, expected):
    """Some publishers' fonts have combining signs, a little higher than the letters' own accents."""
    pdf = _pdf_with_accents(_drawn_late(words), ["0301", "030c"], bottom=750)

    assert get_native_text_in_bbox(pdf, 0, _WHOLE_PAGE).split() == expected.split()


def test_a_combining_cedilla_is_below_its_letter():
    # "Keskinates,\u0327"
    glyphs = [
        ("e", (0.0, 0.0, 4.0, 5.0)),
        ("s", (5.0, 0.0, 9.0, 5.0)),
        (",", (10.0, -1.0, 11.0, 1.0)),
    ]

    assert _spacing_accent_targets([*glyphs, ("\u0327", (6.0, -2.0, 8.0, -0.3))]) == {3: 1}
    assert _spacing_accent_targets([*glyphs, ("\u0327", (6.0, 5.5, 8.0, 7.2))]) == {}


@pytest.mark.parametrize(
    ("glyphs", "targets"),
    [
        # A font draws the sign beside its letter, almost over the next one.
        ([("o", (0.0, 5.5)), ("\u0308", (4.4, 7.4)), ("l", (6.7, 7.6))], {}),
        ([("o", (0.0, 5.5)), ("\u0308", (3.4, 6.4)), ("l", (6.0, 6.9))], {1: 0}),
        # Letters without their dot are printed for an accent, and this one is almost over the "t".
        ([("t", (0.0, 2.0)), ("ı", (2.7, 3.0)), ("\u0301", (0.9, 2.5)), ("n", (4.0, 7.0))], {2: 1}),
        # In Turkish it is a letter like others, and the sign can be an apostrophe.
        ([("ı", (0.0, 1.0)), ("\u00b4", (1.6, 3.0)), ("n", (3.6, 7.0))], {}),
        ([("\u0301", (9.0, 11.0)), ("n", (3.6, 7.0)), ("ı", (0.0, 1.0))], {}),
        # It goes to another letter only if it is over its middle, more or less.
        ([("S", (0.0, 6.0)), (")", (6.5, 8.0)), ("\u0304", (3.0, 6.0))], {2: 0}),
        ([("ı", (2.7, 3.0)), ("o", (4.0, 9.0)), ("\u0301", (2.3, 3.9))], {2: 0}),
        # An accent that is no combining sign needs to be over most of its letter only.
        ([("\u00b4", (0.5, 2.5)), ("e", (1.0, 6.0))], {0: 1}),
    ],
)
def test_a_combining_sign_stays_with_the_letter_before_it(glyphs, targets):
    boxes = [
        (
            char,
            (left, 6.0, right, 7.5)
            if char in "\u0301\u0304\u0308\u00b4"
            else (left, 0.0, right, 5.5),
        )
        for char, (left, right) in glyphs
    ]

    assert _spacing_accent_targets(boxes) == targets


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

    pdf_bytes = _pdf_with_accents(content, ["0002"])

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
