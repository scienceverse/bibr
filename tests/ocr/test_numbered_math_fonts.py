"""Fonts that number their glyphs are read through the PDF's own glyph names.

APA's journals draw "=", "<", "−" and Greek letters with fonts whose glyphs are
called H11005 or H11021 and get the codes 2, 3, ... in the order of first use.
PDFium reports the bare code. Code 2 is its line-end hyphen too, so "p < .001"
came out as "p .001". The fixtures draw invented text with Type 3 fonts that
carry such names.
"""

from __future__ import annotations

from collections.abc import Sequence

import pypdfium2
import pytest

from bibr.config import GlobalSettings
from bibr.document import views
from bibr.document.rebuild import render_budget
from bibr.ocr.math_font_repair import is_math_font, repair_legacy_math_code
from bibr.ocr.native_text import (
    _build_page_char_records,
    _reconstruct_text_from_records,
    open_text_page,
)
from bibr.ocr.pdf_inspection import inspect_pdf
from bibr.ocr.ref_geometry import _extract_page_chars
from bibr.ocr.text_layer import _fill_region, _PageText
from tests.document._pdfs import serialize_pdf

_SQUARE = b"600 0 60 0 540 480 d1\n60 0 480 480 re f\n"
_BAR = b"600 0 60 230 540 270 d1\n60 230 480 40 re f\n"
_BAR_GLYPHS = {"H11002", "C0", "bar"}

_PI = "ABCDEF+Universal-GreekwithMathPi"
_Line = Sequence[str | tuple[int, str]]
_Font = tuple[str, Sequence[str]]


def _stream(body: bytes) -> bytes:
    return b"<< /Length %d >>\nstream\n%s\nendstream" % (len(body), body)


def _math_font(name: str, glyphs: Sequence[str]) -> bytes:
    shapes = b" ".join(
        b"/%s %d 0 R" % (glyph.encode(), 7 if glyph in _BAR_GLYPHS else 6) for glyph in glyphs
    )
    return (
        b"<< /Type /Font /Subtype /Type3 /BaseFont /%s /FontBBox [0 0 600 600] "
        b"/FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << %s >> "
        b"/Encoding << /Type /Encoding /Differences [2 %s] >> "
        b"/FirstChar 2 /LastChar %d /Widths [%s] >>"
        % (
            name.encode(),
            shapes,
            b" ".join(b"/" + glyph.encode() for glyph in glyphs),
            len(glyphs) + 1,
            b" ".join([b"600"] * len(glyphs)),
        )
    )


def _pdf(lines: Sequence[_Line], fonts: Sequence[_Font], *, inline: bool = False) -> bytes:
    """One page. A str is drawn in Helvetica, (n, glyph) with that glyph of font n.

    A font is its base font name and its glyph names, which get the codes 2, 3, ...
    With *inline* the page holds the font dictionaries itself instead of references.
    """
    content = b""
    for row, line in enumerate(lines):
        content += b"BT 1 0 0 1 72 %d Tm " % (700 - 14 * row)
        for part in line:
            if isinstance(part, str):
                content += b"/F1 10 Tf (%s) Tj " % part.encode("latin-1")
            else:
                font, glyph = part
                code = list(fonts[font][1]).index(glyph) + 2
                content += b"/M%d 10 Tf <%02x> Tj " % (font, code)
        content += b"ET\n"
    math_fonts = [_math_font(name, glyphs) for name, glyphs in fonts]
    math = b" ".join(
        b"/M%d " % n + (body if inline else b"%d 0 R" % (8 + n))
        for n, body in enumerate(math_fonts)
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R %s >> >> >>" % math,
        _stream(content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        _stream(_SQUARE),
        _stream(_BAR),
    ]
    if not inline:
        objects += math_fonts
    return serialize_pdf(objects)


def _read(pdf_bytes: bytes) -> tuple[str, str]:
    """The page as region text is read, and as reference lines and tables are."""
    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        textpage = doc[0].get_textpage()
        try:
            records = _build_page_char_records(textpage)
            text = _reconstruct_text_from_records(records, 0.0, 0.0, 612.0, 792.0)
            return text, "".join(ch for ch, _box in _extract_page_chars(textpage))
        finally:
            textpage.close()
    finally:
        doc.close()


_STATISTICS: _Line = [
    "p ",
    (0, "H11021"),
    " .001, ",
    (0, "H9257"),
    "2 ",
    (0, "H11005"),
    " .13, d ",
    (0, "H11005"),
    " ",
    (0, "H11002"),
    "0.45",
]
_FILLERS = ["H9251", "H9252", "H9253", "H9254", "H9260", "H9261", "H9262"]


def test_the_fixture_has_the_fault():
    """PDFium reads code 2 as a bare code with a map error and leaves it out of its text."""
    doc = pypdfium2.PdfDocument(
        _pdf([_STATISTICS], [(_PI, ["H11021", "H9257", "H11005", "H11002"])])
    )
    try:
        textpage = doc[0].get_textpage()
        raw = pypdfium2.raw
        assert raw.FPDFText_GetUnicode(textpage.raw, 2) == 2
        assert raw.FPDFText_HasUnicodeMapError(textpage.raw, 2) == 1
        assert textpage.get_text_range().startswith("p  .001")
        textpage.close()
    finally:
        doc.close()


@pytest.mark.parametrize(
    "glyphs",
    [
        ["H11021", "H9257", "H11005", "H11002"],
        ["H11002", "H11005", "H9257", "H11021"],
        # The signs at codes 9, 10, 12 and 13: a tab, a line break, a form feed, a return.
        [*_FILLERS, "H11021", "H11005", "H11001", "H9257", "H11002"],
    ],
)
def test_the_signs_do_not_depend_on_their_codes(glyphs):
    text, chars = _read(_pdf([_STATISTICS], [(_PI, glyphs)]))

    assert text == "p < .001, η2 = .13, d = −0.45"
    assert chars == text


@pytest.mark.parametrize("inline", [False, True])
def test_each_font_keeps_its_own_encoding(inline):
    fonts = [
        ("ABCDEF+MathematicalPi-One", ["H11005", "H11002"]),
        ("Unknown", ["one"]),
        ("ABCDEF+MathematicalPi-Six", ["H11569"]),
    ]
    line = ["d ", (0, "H11005"), " ", (0, "H11002"), "0.45", (2, "H11569")]

    assert _read(_pdf([line], fonts, inline=inline))[0] == "d = −0.45*"


def test_a_slashed_sign_is_not_its_plain_form():
    line = ["a ", (0, "HS11005"), " b ", (0, "H11005"), " c"]

    assert _read(_pdf([line], [(_PI, ["H11005", "HS11005"])]))[0] == "a ≠ b = c"


def test_advent_tex_fonts_are_read_by_name_before_the_fixed_codes():
    """AdvP4C4E74 has a fixed map for codes 4 and 5, which holds for some PDFs only."""
    font = ("AdvP4C4E74", ["C0", "C15", "C24", "C2"])
    line = ["Z = ", (0, "C0"), "2.10 ", (0, "C15"), " ", (0, "C24"), "5 min, 2 ", (0, "C2"), " 2"]

    text, chars = _read(_pdf([line], [font]))

    assert text == "Z = −2.10 • ∼5 min, 2 × 2"
    assert chars == text


def test_a_code_with_two_meanings_in_fonts_of_one_name_is_not_guessed():
    fonts = [
        ("ABCDEF+MathematicalPi-One", ["H11005", "H11001"]),
        ("GHIJKL+MathematicalPi-One", ["H11021", "H11001"]),
    ]
    line = ["a ", (0, "H11005"), " b ", (1, "H11021"), " c ", (0, "H11001"), " d"]

    assert _read(_pdf([line], fonts))[0] == "a \ufffd b \ufffd c + d"


def test_a_glyph_with_no_character_at_code_2_is_no_hyphen():
    """It shows as U+FFFD and is counted, or is a minus if it is drawn as a bar."""
    pdf_bytes = _pdf([["Ku", (0, "cwedge"), "era (1967)"]], [("Phonetic", ["cwedge", "other"])])
    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        textpage = doc[0].get_textpage()
        records = _build_page_char_records(textpage)
        textpage.close()
    finally:
        doc.close()
    page = _PageText(0, (0.0, 0.0, 612.0, 792.0), 0, len(records), False, records, [], [])
    region = {"label": "text", "bbox_2d": [0.0, 0.0, 1000.0, 1000.0]}

    assert _fill_region(page, region, min_printable_ratio=0.85) == "filled"
    assert region["content"] == "Ku\ufffdera (1967)"
    assert region["_unmapped_glyphs"] == 1

    line = ["t(41) = ", (0, "bar"), "2.31"]
    assert _read(_pdf([line], [("Unknown", ["bar"])]))[0] == "t(41) = −2.31"


def test_a_table_can_mark_the_glyphs_pdfium_leaves_out():
    """PDFium's page text has no code 2 or 3, so the cells lost those signs without a trace."""
    line = ["1.2", (0, "one"), " 3.4", (0, "two")]

    assert _read(_pdf([line], [("Unknown", ["one", "two"])]))[1] == "1.2\x01 3.4\x01"


def test_line_end_hyphens_are_still_marked():
    text, _chars = _read(_pdf([["We report the utiliza-"], ["tion of signs."]], []))

    assert "utiliza\x02tion" in text.replace("\n", "").replace("\r", "")
    assert "\ufffd" not in text


def test_the_document_layer_reads_the_same_chars():
    line = [*_STATISTICS, " x", (1, "one"), "y", (1, "two"), "z"]
    fonts = [(_PI, ["H11021", "H9257", "H11005", "H11002"]), ("Unknown", ["one", "two"])]
    pdf_bytes = _pdf([["References"], line], fonts)

    inspection = inspect_pdf(
        pdf_bytes,
        [[]],
        page_indices=None,
        first_page_text="",
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=True,
        min_chars=1,
        min_printable_ratio=0.85,
        eligible_labels=frozenset(),
        reject_invisible_text_layer=False,
        include_doc_layer=True,
        render_budget=render_budget(GlobalSettings()),
    )

    page = inspection.document.page(0)
    assert "".join(ch for ch, _box in views.page_chars(page)) == _read(pdf_bytes)[1]
    assert views.page_lines(page) == [line for line in inspection.page_lines if line["page"] == 1]


def test_the_names_are_read_once_for_a_document_that_needs_them(monkeypatch):
    saved = []
    save = pypdfium2.PdfDocument.save
    monkeypatch.setattr(
        pypdfium2.PdfDocument, "save", lambda self, *args: saved.append(1) or save(self, *args)
    )
    _read(_pdf([["p = .03"]], []))
    assert saved == []

    _read(_pdf([_STATISTICS], [(_PI, ["H11021", "H9257", "H11005", "H11002"])]))
    assert saved == [1]


def test_a_document_that_cannot_be_copied_keeps_its_text(monkeypatch):
    def fail(*_args):
        raise pypdfium2.PdfiumError("Failed to save document.")

    monkeypatch.setattr(pypdfium2.PdfDocument, "save", fail)

    text, _chars = _read(_pdf([["n ", (0, "H11005"), " 40"]], [(_PI, ["H11005"])]))

    assert text == "n \ufffd 40"


@pytest.mark.parametrize(("name", "expected"), [(_PI, True), ("Unknown", False)])
def test_the_page_walk_finds_the_fonts(name, expected):
    doc = pypdfium2.PdfDocument(_pdf([["n ", (0, "H11005"), " 40"]], [(name, ["H11005"])]))
    try:
        cache = {}
        open_text_page(doc[0], page_cache=cache).close()
        assert cache["has_legacy_math_font"] is expected
    finally:
        doc.close()


def test_which_fonts_are_math_fonts():
    names = ("MathematicalPi-Six", "ABCDEF+Universal-NewswithCommPi", "AdvP4C4E59", "AdvPSMP13")
    assert all(is_math_font(name) for name in names)
    assert not any(is_math_font(name) for name in ("Times-Roman", "Helvetica", "Epigraph"))


@pytest.mark.parametrize(
    ("font", "printed", "signs"),
    [
        ("AdvPSUnvGMP", ",.3", "<>×"),
        ("AdvPSMP13", "abchqrsuvD/", "αβγθρστφχΔϕ"),
        ("AdvP7DA6", "ah", "αη"),
        ("AdvP80675", "6", "±"),
        ("AdvP7DED", "2", "−"),
        ("AdvP6658", "n", "■"),
    ],
)
def test_the_newer_fonts_of_apa_journals(font, printed, signs):
    assert "".join(chr(repair_legacy_math_code(font, ord(ch))) for ch in printed) == signs
