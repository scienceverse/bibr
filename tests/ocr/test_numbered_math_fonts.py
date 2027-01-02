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
from bibr.evidence import locate_quote
from bibr.extract.pdf_doi_evidence import _printed_char_records
from bibr.ocr.math_font_repair import (
    _document_signs,
    is_math_font,
    math_font_repairs,
    repair_legacy_math_code,
)
from bibr.ocr.native_text import (
    _build_page_char_records,
    _reconstruct_text_from_records,
    fill_regions_from_native_text,
    open_text_page,
)
from bibr.ocr.pdf_inspection import inspect_pdf
from bibr.ocr.ref_geometry import _extract_page_chars
from bibr.ocr.text_layer import _fill_region, _PageText
from tests.document._pdfs import serialize_pdf
from tests.ocr.test_font_tables import _table

_SQUARE = b"600 0 60 0 540 480 d1\n60 0 480 480 re f\n"
_BAR = b"600 0 60 230 540 270 d1\n60 230 480 40 re f\n"
_BAR_GLYPHS = {"H11002", "C0", "bar"}

_PI = "ABCDEF+Universal-GreekwithMathPi"
_Line = Sequence[str | tuple[int, str | bytes]] | bytes
_Font = tuple[str, Sequence[str]] | bytes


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


_LIST = b"/Type /Encoding /Differences [2 /H11005]"


def _equals_font(
    rest: bytes = b"/Encoding << %s >>" % _LIST,
    name: bytes = b"/ABCDEF+MathematicalPi-One",
    glyphs: bytes = b"/H11005 6 0 R",
) -> bytes:
    """A font with one glyph, "=" at code 2, which *rest* says."""
    return (
        b"<< /Type /Font /Subtype /Type3 /BaseFont %s /FontBBox [0 -200 600 900] "
        b"/FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << %s >> "
        b"/FirstChar 2 /LastChar 2 /Widths [600] %s >>" % (name, glyphs, rest)
    )


def _pdf(
    lines: Sequence[_Line],
    fonts: Sequence[_Font],
    *,
    inline: bool = False,
    catalog: bytes = b"",
    extra: Sequence[bytes] = (),
) -> bytes:
    """One page. A str is drawn in Helvetica, (n, glyph) with that glyph of font n.

    A font is its base font name and its glyph names, which get the codes 2, 3, ...
    With *inline* the page holds the font dictionaries itself instead of references.
    A font can also be its whole dictionary, whose glyphs are drawn by hex codes, and
    a line the page content that draws it. *catalog* adds entries to the catalog, and
    *extra* objects after the fonts.
    """
    content = b""
    for row, line in enumerate(lines):
        if isinstance(line, bytes):
            content += line
            continue
        content += b"BT 1 0 0 1 72 %d Tm " % (700 - 14 * row)
        for part in line:
            if isinstance(part, str):
                content += b"/F1 10 Tf (%s) Tj " % part.encode("latin-1")
            else:
                font, glyph = part
                if isinstance(glyph, str):
                    glyph = b"%02x" % (list(fonts[font][1]).index(glyph) + 2)
                content += b"/M%d 10 Tf <%s> Tj " % (font, glyph)
        content += b"ET\n"
    math_fonts = [font if isinstance(font, bytes) else _math_font(*font) for font in fonts]
    math = b" ".join(
        b"/M%d " % n + (body if inline else b"%d 0 R" % (8 + n))
        for n, body in enumerate(math_fonts)
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R %s >>" % catalog,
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
    return serialize_pdf([*objects, *extra])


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


def test_advent_tex_fonts_are_read_by_name():
    font = ("AdvP4C4E74", ["C0", "C15", "C24", "C2"])
    line = ["Z = ", (0, "C0"), "2.10 ", (0, "C15"), " ", (0, "C24"), "5 min, 2 ", (0, "C2"), " 2"]

    text, chars = _read(_pdf([line], [font]))

    assert text == "Z = −2.10 • ∼5 min, 2 × 2"
    assert chars == text


@pytest.mark.parametrize("name", ["AdvMacMthSyN", "ABCDEF+MacMthSyN"])
def test_macmillans_symbol_font_is_read_by_name_too(name):
    line = ["a ", (0, "C0"), " b", (0, "C138"), " ", (0, "C24"), " 2"]

    assert _read(_pdf([line], [(name, ["C0", "C138", "C24"])]))[0] == "a − b] ∼ 2"


def test_advents_symbol_font_names_its_glyphs_by_the_codes_of_symbol():
    assert _read(_pdf([[(0, "C211"), " 2026"]], [("AdvPSSym", ["C211"])]))[0] == "© 2026"


def test_a_code_with_two_meanings_in_fonts_of_one_name_is_not_guessed():
    fonts = [
        ("ABCDEF+MathematicalPi-One", ["H11005", "H11001"]),
        ("GHIJKL+MathematicalPi-One", ["H11021", "H11001"]),
    ]
    line = ["a ", (0, "H11005"), " b ", (1, "H11021"), " c ", (0, "H11001"), " d"]

    assert _read(_pdf([line], fonts))[0] == "a \x01 b \x01 c + d"


_COMPOSITE = (
    b"<< /Type /Font /Subtype /Type0 /BaseFont /GHIJKL+MathematicalPi-One "
    b"/Encoding /Identity-H /DescendantFonts [<< /Type /Font /Subtype /CIDFontType0 "
    b"/BaseFont /GHIJKL+MathematicalPi-One /CIDSystemInfo "
    b"<< /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>] >>"
)


def _less_font(name: bytes, rest: bytes = b"") -> bytes:
    """A font with one glyph, "<" at code 2."""
    return _equals_font(rest + b"/Encoding << /Differences [2 /H11021] >>", name, b"/H11021 6 0 R")


@pytest.mark.parametrize(
    ("font", "code"),
    [
        pytest.param(_COMPOSITE, b"0002", id="no-list"),
        pytest.param(
            _equals_font(
                b"/Encoding << /Differences [3 /H11001] >>",
                b"/GHIJKL+MathematicalPi-One",
                b"/H11001 6 0 R",
            ).replace(b"/FirstChar 2 /LastChar 2", b"/FirstChar 3 /LastChar 3"),
            b"02",
            id="other-codes",
        ),
        pytest.param(_less_font(b"(GHIJKL+MathematicalPi-One)"), b"02", id="name-is-a-string"),
        pytest.param(
            _less_font(b"/GHIJKL+MathematicalPi-One", b"/A /x#01y "), b"02", id="control-character"
        ),
    ],
)
def test_a_code_is_not_guessed_if_a_font_of_that_name_does_not_list_it(font, code):
    """PDFium gives both fonts one name, so a sign listed by one could be read into the other."""
    line = ["a ", (0, b"02"), " b ", (1, code), " c"]

    assert "=" not in _read(_pdf([line], [_equals_font(), font]))[0]


def test_a_name_with_a_zero_byte_is_a_name_of_its_own():
    other = _less_font(b"/GHIJKL+MathematicalPi-One#00B")
    line = ["a ", (0, b"02"), " b ", (1, b"02"), " c"]

    assert _read(_pdf([line], [_equals_font(), other]))[0] == "a = b < c"


@pytest.mark.parametrize(
    "font",
    [
        pytest.param(_equals_font(b"/Encoding 9 0 R"), id="encoding-object"),
        pytest.param(_equals_font(b"/Encoding << /Differences 10 0 R >>"), id="list-object"),
        pytest.param(_equals_font(name=b"11 0 R"), id="name-object"),
        pytest.param(_equals_font(name=b"/ABCDEF+Mathematical#20Pi#20One"), id="escaped-name"),
        pytest.param(
            _equals_font(b"/C (a >> b \\) ) /D <3e3e> /Encoding << %s >>" % _LIST), id="strings"
        ),
        pytest.param(
            _equals_font(glyphs=b"/Encoding 6 0 R /H11005 6 0 R"), id="glyph-called-encoding"
        ),
    ],
)
def test_the_glyph_names_are_found_wherever_a_font_keeps_them(font):
    extra = [b"<< %s >>" % _LIST, b"[2 /H11005]", b"/ABCDEF+MathematicalPi-One"]

    text, chars = _read(_pdf([["n ", (0, b"02"), " 40"]], [font], extra=extra))

    assert text == chars == "n = 40"


@pytest.mark.parametrize(
    ("differences", "expected"),
    [
        pytest.param(b"9 0 R /H11005 11 0 R /cwedge", "a = b c \x08 d", id="code-objects"),
        pytest.param(b"8 /cwedge 2 10 0 R /H11001", "a = b + c \x08 d", id="name-object"),
        pytest.param(b"3 /cwedge 2 /H11005 -1 /H11001", "a = b \x03 c d", id="negative-code"),
        pytest.param(b"3 /cwedge 2.9 /H11005", "a = b \x03 c d", id="decimal-code"),
        pytest.param(b"1 /H11001 /H11005 true /H11021 /H11022", "a \x01 b c d", id="true-is-1"),
        pytest.param(b"2 /H11005 99999999999 /H11001", "a = b c d", id="huge-code"),
        pytest.param(b"2 /H11005 7 /x#012 /cwedge", "a = b c \x08 d", id="control-character"),
    ],
)
def test_a_list_of_glyph_names_is_read_as_pdfium_reads_it_or_not_at_all(differences, expected):
    """PDFium draws no glyph for a code without a name, so its text shows which codes have one."""
    font = _equals_font(
        b"/Encoding << /Differences [%s] >>" % differences,
        glyphs=b"/H11005 6 0 R /H11001 6 0 R /H11022 6 0 R /cwedge 6 0 R",
    )
    line = ["a ", (0, b"02"), " b ", (0, b"03"), " c ", (0, b"08"), " d"]

    assert _read(_pdf([line], [font], extra=[b"2", b"/H11005", b"8"]))[0] == expected


_PLUS_FONT = b"/BaseFont /MathematicalPi-Two /Encoding << /Differences [2 /H11001] >>"


@pytest.mark.parametrize(
    ("font", "signs"),
    [
        pytest.param(_equals_font(), {2: "="}, id="listed"),
        pytest.param(
            _equals_font(b"/Resources << /Font << /F << %s >> >> >>" % _PLUS_FONT),
            {},
            id="listed-by-a-font-inside-it",
        ),
        pytest.param(_equals_font(b"/C (<<) /Encoding /WinAnsiEncoding"), {}, id="not-listed"),
        # Lists that PDFium does not use, or not always.
        pytest.param(_equals_font(b"/Encoding 11 0 R"), {}, id="stream"),
        pytest.param(_equals_font().replace(b"/Type3", b"/TrueType"), {}, id="truetype"),
        pytest.param(
            _COMPOSITE.replace(b"/GHIJKL+MathematicalPi-One", b"/Other", 1).replace(
                b"/CIDSystemInfo", b"/Encoding << %s >> /CIDSystemInfo" % _LIST
            ),
            {},
            id="composite-font",
        ),
    ],
)
def test_only_a_fonts_own_list_counts(font, signs):
    look_alike = _PLUS_FONT.replace(b"Two", b"One")
    catalog = b"/Note (<< %s >>) /Metadata 10 0 R" % look_alike
    # PDFium writes metadata as it is. This one looks like the end of a stream, and
    # then like another version of object 8, which is the font.
    stream = _stream(
        b"\r\nendstream\r\nendobj\r\n8 0 obj\r\n<< %s >>\r\nendobj\r\n" % look_alike
    ).replace(b"<< ", b"<< /Type /Metadata /Subtype /XML ", 1)
    other = _equals_font(name=b"/MathematicalPi-Six")
    extra = [stream, _stream(b"").replace(b"<< ", b"<< %s " % _LIST, 1)]
    doc = pypdfium2.PdfDocument(_pdf([["n"]], [font, other], catalog=catalog, extra=extra))
    try:
        assert _document_signs(doc)["mathematicalpi-one"] == signs
    finally:
        doc.close()


@pytest.mark.parametrize("code", [b"02", b"03"])
def test_a_glyph_with_no_character_is_marked_or_left_to_ocr(code):
    """Code 2 was taken for a line-end hyphen and dropped, so the text looked complete."""
    font = _equals_font(
        b"/Encoding << /Differences [2 /cwedge /cwedge] >>", b"/Phonetic", b"/cwedge 6 0 R"
    )
    line = ["According to Ku", (0, code), "era (1967), the results hold."]
    pdf_bytes = _pdf([line], [font])
    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        textpage = doc[0].get_textpage()
        records = _build_page_char_records(textpage)
        textpage.close()
    finally:
        doc.close()
    page = _PageText(0, (0.0, 0.0, 612.0, 792.0), 0, len(records), False, records, [], [])
    whole_page = [0.0, 0.0, 1000.0, 1000.0]

    region = {"label": "text", "bbox_2d": whole_page}
    assert _fill_region(page, region, min_printable_ratio=0.85) == "filled"
    assert region["content"] == "According to Ku\ufffdera (1967), the results hold."
    assert region["_unmapped_glyphs"] == 1

    formula = {"label": "display_formula", "bbox_2d": whole_page}
    assert _fill_region(page, formula, min_printable_ratio=0.85) == "rejected"

    regions = [[{"label": "text", "bbox_2d": whole_page}]]
    fill_regions_from_native_text(pdf_bytes, regions, min_chars=20)
    assert not regions[0][0].get("_native_text_used")


def test_a_glyph_with_no_character_that_is_a_bar_is_a_minus():
    line = ["t(41) = ", (0, "bar"), "2.31"]

    assert _read(_pdf([line], [("Unknown", ["bar"])]))[0] == "t(41) = −2.31"


@pytest.mark.parametrize("in_bulk", [True, False])
def test_a_table_can_mark_the_glyphs_pdfium_leaves_out(monkeypatch, in_bulk):
    """PDFium's page text has no code 2 or 3, so the cells lost those signs without a trace."""
    if not in_bulk:
        get_text = pypdfium2.raw.FPDFText_GetText
        calls = []

        def first_count_is_wrong(*args):
            calls.append(1)
            return get_text(*args) + (len(calls) == 1)

        monkeypatch.setattr(pypdfium2.raw, "FPDFText_GetText", first_count_is_wrong)
    line = ["1.2", (0, "one"), " 3.4", (0, "two")]

    assert _read(_pdf([line], [("Unknown", ["one", "two"])]))[1] == "1.2\x01 3.4\x01"


def test_a_page_can_hold_nothing_but_a_sign():
    """PDFium finds no text on it at all."""
    assert _read(_pdf([[(0, b"02")]], [_equals_font()])) == ("=", "=")


def test_the_doi_evidence_reads_the_signs():
    doc = pypdfium2.PdfDocument(_pdf([["52", (0, b"02"), "1::AID"]], [_equals_font()]))
    try:
        textpage = doc[0].get_textpage()
        assert "".join(record[0] for record in _printed_char_records(textpage)) == "52=1::AID"
        textpage.close()
    finally:
        doc.close()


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


@pytest.mark.parametrize("name", [_PI, "AdvP4C4E74", "MathematicalPi-One"])
def test_a_document_that_cannot_be_copied_keeps_its_text(monkeypatch, name):
    def fail(*_args):
        raise pypdfium2.PdfiumError("Failed to save document.")

    monkeypatch.setattr(pypdfium2.PdfDocument, "save", fail)
    glyphs = [f"C{n}" for n in range(1, 9)]
    line = ["n", *((0, glyph) for glyph in glyphs), "40"]

    text, _chars = _read(_pdf([line], [(name, glyphs)]))

    # Codes 2 to 9. The tab at code 9 is what PDFium says it is.
    assert text == "n\x01\x03\x04\x05\x06\x07\x08\t40"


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
        ("AdvP80675", "156", "+=±"),
        ("AdvP7DED", "2", "−"),
        ("AdvP6658", "n", "■"),
        ("AdvP4C4E74", "\ue001", "−"),
    ],
)
def test_the_newer_fonts_of_apa_journals(font, printed, signs):
    assert "".join(chr(repair_legacy_math_code(font, ord(ch))) for ch in printed) == signs


@pytest.mark.parametrize(
    ("font", "printed", "signs"),
    [
        ("AdvMacMthSyN", "ð1Þ¼½þ", "(1)=[+"),
        ("MacMthSyN", "ðÞ", "()"),
        ("AdvPS3F4C13", "mabD", "µαβΔ"),
        ("AdvPS4721B4", "abdlnqs3", "αβδλνθσε"),
        ("AdvPS3EA34C", "c", "˙"),
        ("AdvPS40C6FB", "/", "→"),
        ("AdvPS44A44B", "$]", "·="),
        ("AdvOT8817665d", "$", "≥"),
    ],
)
def test_the_fonts_of_nature_and_of_chemistry_journals(font, printed, signs):
    assert "".join(chr(repair_legacy_math_code(font, ord(ch))) for ch in printed) == signs


@pytest.mark.parametrize(
    ("font", "printed", "signs"),
    [
        ("OHNDPB+AdvOT3f84ef53", "abcdDgklmrtw", "αβχδΔγκλμρτω"),
        ("OHNEAC+AdvOT2f02755f.I", "abe", "αβε"),
        ("AdvOT463cc31e", "531", "=×+"),
        ("AdvP7DA6", "r", "ρ"),
        ("AdvTir_symb", "9", "×"),
        ("ESSTIX-Nine", "e", "ε"),
        ("Greek_Medium", "k", "κ"),
        ("TeX_CM_Maths_Italic", "=:;<>", "/.,<>"),
        ("AdvP4C4E51", "=:;", "/.,"),
        ("ABCDEF+AdvP4C4E59", "€~_^2", "¨˜˙^2"),
        ("TeX_CM_Roman", "€~\uf013", "¨˜´"),
        ("TeX_CM_Maths_Italic", "<\uf015", "<λ"),
        ("TeX_CM_Maths_Symbols", "!−\0", "→−−"),
        ("TeX_CM_Bold_Maths_Symbols", "þ", "+"),
        ("MathematicalPi-One", "#$5m9A", "≤≥=μ′A"),
        ("MathematicalPi-Four", "$5m", "$=m"),
        ("ABCDEF+Wingdings-Regular", "\xfb\xfc\uf0fc*", "✗✓✓*"),
        ("academicons", "\ufffd", "\ue840"),
    ],
)
def test_the_fonts_of_frontiers_and_other_journals(font, printed, signs):
    assert is_math_font(font)
    assert "".join(chr(repair_legacy_math_code(font, ord(ch))) for ch in printed) == signs


@pytest.mark.parametrize(
    ("font", "printed", "signs"),
    [
        ("ABCDEF+AdvP7DA6", "#$,.259?abm", "≤≥<>−=′·αβμ"),
        ("AdvP3D3256", "6", "±"),
        # The same code as in the two fonts above, and another sign.
        ("AdvPi1", "+68Dabm{", "±×°Δαβμ†"),
        ("AdvP7DB7", ",<", "∼≈"),
        ("AdvP697C", "+ams", "+αμσ"),
        ("AdvP44E6F4", "u", "°"),
        ("AdvP3EAA99", "Dabcdegklmpwxy", "Δαβγδεηκλμπφχψ"),
        ("AdvP43A417", "abc", "αβγ"),
        ("AdvP43B38B", "Dgx", "Δηχ"),
        ("AdvP7CAC", "HR", "®→"),
        ("AdvP7CA8", "N", "•"),
        ("AdvP40798", '"1¡', "¶§±"),
        # A code that no paper confirmed keeps its character.
        ("AdvP3D3256", "5", "5"),
        ("AdvPi1", "4", "4"),
        # Advent's fonts of text.
        ("AdvP40319B", "6,m", "6,m"),
    ],
)
def test_the_fonts_of_older_plos_papers(font, printed, signs):
    assert "".join(chr(repair_legacy_math_code(font, ord(ch))) for ch in printed) == signs


def test_an_older_plos_paper_keeps_its_statistics_and_units():
    """Each sign stood for a digit, a comma or a letter: "467±58" was read as "467658"."""

    def font(name: str, code: int) -> bytes:
        return (
            b"<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+%s /FirstChar %d "
            b"/LastChar %d /Widths [600] >>" % (name.encode(), code, code)
        )

    line: _Line = [
        "467",
        (0, b"36"),
        "58 and 10 ",
        (1, b"6d"),
        "g, r = ",
        (2, b"32"),
        "0.06, P ",
        (2, b"2c"),
        " 0.03, a 2",
        (3, b"36"),
        "2 ANOVA at 4",
        (4, b"75"),
        "C",
    ]
    fonts = [
        font("AdvP3D3256", 0x36),
        font("AdvP697C", 0x6D),
        font("AdvP7DA6", 0x2C),
        font("AdvPi1", 0x36),
        font("AdvP44E6F4", 0x75),
    ]

    text, chars = _read(_pdf([line], fonts))

    assert text == "467±58 and 10 μg, r = −0.06, P < 0.03, a 2×2 ANOVA at 4°C"
    assert chars == text


def _plos_font(name: str, table: int | None = None) -> bytes:
    mapping = b"/ToUnicode %d 0 R" % table if table else b""
    return (
        b"<< /Type /Font /Subtype /TrueType /BaseFont /%s /FirstChar 32 /LastChar 126 "
        b"/Widths [%s] %s >>" % (name.encode(), b"600 " * 95, mapping)
    )


@pytest.mark.parametrize(
    ("name", "codes", "mapped", "bare"),
    [
        ("AdvP7DA6", "523argm1", "=⁻⁵P5rm6", "=−×αργμ+"),
        ("AdvPi1", "+6m8D", "+6m8D", "±×μ°Δ"),
        ("AdvP7DB7", ",<", ",<", "∼≈"),
        ("AdvP3D3256", "65", "65", "±5"),
        ("AdvP40798", '1"', '1"', "§¶"),
        ("AdvP697C", "ams", "ams", "αμσ"),
        ("AdvP44E6F4", "ux", "ux", "°x"),
        ("AdvP3EAA99", "ab", "ab", "αβ"),
        ("AdvP43A417", "Dx", "Dx", "Δχ"),
        ("AdvP43B38B", "mp", "mp", "μπ"),
        ("AdvP7CAC", "HR", "HR", "®→"),
        ("AdvP7CA8", "Nx", "Nx", "•x"),
    ],
)
def test_plos_repairs_only_codes_without_a_usable_mapping(name, codes, mapped, bare):
    def read(table: bytes | None) -> tuple[str, str]:
        font = _plos_font("ABCDEF+" + name, 9 if table else None)
        line = [(0, codes.encode().hex().encode())]
        extra = [_stream(table)] if table else []
        return _read(_pdf([line], [font], extra=extra))

    # The same bytes with and without a table. PDFium reports no map error
    # even for the missing entries, since the codes are printable.
    entries = dict(zip(map(ord, codes), mapped, strict=True))
    assert read(None) == (bare, bare)
    assert read(_table(entries, 2)) == (mapped, mapped)
    first = ord(codes[0])
    partial = mapped[0] + bare[1:]
    assert read(_table({first: mapped[0]}, 2)) == (partial, partial)
    assert read(_table({first: "\ufffd"}, 2)) == (bare, bare)
    broken = _table({first: mapped[0]}, 2).replace(b"1 beginbfchar", b"2 beginbfchar")
    assert read(broken) == (bare, bare)


def test_plos_subsets_keep_their_own_tables():
    fonts = [_plos_font("ABCDEF+AdvPi1", 10), _plos_font("GHIJKL+AdvPi1")]
    line = ["10 ", (0, b"6d"), "g and 10 ", (1, b"6d"), "g"]
    table = b"begincmap 1 beginbfrange <6c> <6e> <006c> endbfrange endcmap"
    pdf = _pdf([line], fonts, extra=[_stream(table)])
    assert _read(pdf) == ("10 mg and 10 μg",) * 2


def test_plos_map_error_and_decoded_sign_can_report_the_same_character():
    # 5 maps to "=". The bare "=" with a map error still means ∇.
    font = _plos_font("AdvP7DA6", 9).replace(
        b"/Widths", b"/Encoding << /Differences [53 /C53 61 /C61] >> /Widths"
    )
    table = _table({53: "=", 50: "\ufffd", 51: "\x00"}, 2)
    pdf = _pdf([[(0, b"353d3233")]], [font], extra=[_stream(table)])
    assert _read(pdf) == ("=∇−×",) * 2


def test_plos_malformed_section_does_not_invalidate_another_section():
    # PDFium ignores the section with a wrong count, but keeps the first one.
    table = _table({53: "="}, 2).replace(
        b"endcmap", b"2 beginbfchar <32> <0032> endbfchar\nendcmap"
    )
    pdf = _pdf([[(0, b"3532")]], [_plos_font("AdvP7DA6", 9)], extra=[_stream(table)])
    assert _read(pdf) == ("=−",) * 2


def test_plos_unknown_character_with_two_possible_repairs_is_not_guessed():
    table = _table({53: "\ufffd", 54: "\ufffd"}, 2)
    pdf = _pdf([[(0, b"3536")]], [_plos_font("AdvP7DA6", 9)], extra=[_stream(table)])
    assert _read(pdf) == ("\ufffd\ufffd",) * 2


@pytest.mark.parametrize(("mapping", "expected"), [(None, "α"), ("m", "m"), ("\ufffd", "α")])
def test_plos_symbol_uses_the_numbered_glyph_before_the_fixed_code(mapping, expected):
    # Slot 109 is normally μ. This font puts C97 (α) there.
    font = _math_font("AdvP697C", ["C97"]).replace(b"[2 /", b"[109 /")
    font = font.replace(b"/FirstChar 2 /LastChar 2", b"/FirstChar 109 /LastChar 109")
    extra = []
    if mapping:
        font = font[:-2] + b"/ToUnicode 9 0 R >>"
        extra.append(
            _stream(b"begincmap 1 beginbfchar <6d> <%04x> endbfchar endcmap" % ord(mapping))
        )
    assert _read(_pdf([[(0, b"6d")]], [font], extra=extra)) == (expected, expected)


def test_plos_mapped_statistics_reach_the_export_with_their_signs_and_powers():
    from tests.test_phase2_stats_urls_native import _export_stats

    line = ["r ", (0, b"35"), " ", (0, b"32"), "0.06, p ", (0, b"25"), " 10", (0, b"4142")]
    table = _table({53: "=", 50: "−", 37: "≦", 65: "⁻", 66: "⁵"}, 2)
    pdf = _pdf([line], [_plos_font("AdvP7DA6", 9)], extra=[_stream(table)])
    payload, text = _export_stats(_read(pdf)[0])
    assert text == "r = −0.06, p ≦ 10⁻⁵"
    assert [(s["verbatim"], s["comp"], s["rhs"]) for s in payload["stat"]] == [
        ("r = −0.06", "=", "−0.06"),
        ("p ≦ 10⁻⁵", "≤", "10⁻⁵"),
    ]
    assert locate_quote(payload, "r = -0.06, p ≤ 10^-5").status == "found"
    assert locate_quote(payload, "r = 0.06, p ≤ 10^-5").sign_or_operator_diff
    assert locate_quote(payload, "r = -0.06, p ≥ 10^-5").sign_or_operator_diff


@pytest.mark.parametrize(
    ("name", "glyphs", "expected"),
    [
        ("GKBGHN+MTMI", ["epsilon", "Delta1"], "at t + Δt"),
        ("ABCDEF+RMTMIB", ["Delta1"], "at t + Δt"),
        # A font of text whose name only begins like that.
        ("MTMincho", ["Delta1"], "at t + \x01t"),
    ],
)
def test_mathtime_is_read_by_texs_names(name, glyphs, expected):
    line = ["at t + ", (0, "Delta1"), "t"]

    assert _read(_pdf([line], [(name, glyphs)]))[0] == expected


def test_the_large_and_small_signs_of_mathtime():
    fonts = [
        ("MTSYN", ["prime", "circledot"]),
        ("MTEX", ["parenleftbigg", "parenrightbigg", "summationdisplay", "radicaltp"]),
    ]
    line = ["d", (0, "prime"), " = ", (1, "summationdisplay"), (1, "parenleftbigg"), "x"]
    line += [(1, "parenrightbigg"), (0, "circledot"), "y", (1, "radicaltp"), "z"]

    # A piece of a drawn root is no character.
    assert _read(_pdf([line], fonts))[0] == "d′ = ∑(x)⊙y\x05z"


@pytest.mark.parametrize(
    ("font", "before", "ring", "after", "expected"),
    [
        ("TeX_CM_Maths_Symbols", "at 30 ", "◦", "C and", "at 30 °C and"),
        ("ABCDEF+MTSYN", "an angle of 10", "◦", " in", "an angle of 10° in"),
        ("TeXGyrePagellaMath-Regular", "T in ", "∘", "C, of", "T in °C, of"),
        ("STIXTwoMath", "T in ", "◦", " F", "T in ° F"),
        # The ring of an operator, before a letter that begins a word, or in a font of text.
        ("STIXTwoMath", "f ", "∘", " g", "f ∘ g"),
        ("CMSY10", "h ", "∘", " Cx", "h ∘ Cx"),
        ("TeX_CM_Maths_Symbols", "x1 ", "◦", " x2", "x1 ◦ x2"),
        ("Times-Roman", "30 ", "◦", "C", "30 ◦C"),
    ],
)
def test_a_ring_is_a_degree_sign_behind_a_digit_or_before_the_scale(
    font, before, ring, after, expected
):
    dictionary = (
        b"<< /Type /Font /Subtype /TrueType /BaseFont /%s /FirstChar 65 /LastChar 65 "
        b"/Widths [600] /ToUnicode 9 0 R >>" % font.encode()
    )
    table = b"begincmap 1 beginbfchar <41> <%04X> endbfchar endcmap" % ord(ring)
    pdf = _pdf([[before, (0, b"41"), after]], [dictionary], extra=[_stream(table)])

    text, chars = _read(pdf)

    assert text == expected
    assert chars == expected


_DOT = b"278 0 90 0 190 100 d1\n90 0 100 100 re f\n"
_COMMA = b"278 0 80 -140 190 100 d1\n80 -140 110 240 re f\n"
_COLON = b"278 0 90 0 190 450 d1\n90 0 100 100 re 90 350 100 100 re f\n"
_SEMICOLON = b"278 0 80 -140 190 450 d1\n80 -140 110 240 re 90 350 100 100 re f\n"
# A font whose name says nothing, with a glyph on the codes of ":" and ";".
_COLON_FONT = (
    b"<< /Type /Font /Subtype /Type3 /BaseFont /ABCDEF+AdvTT01234567.I "
    b"/FontBBox [0 -200 600 900] /FontMatrix [0.001 0 0 0.001 0 0] "
    b"/CharProcs << /colon 9 0 R /semicolon 10 0 R >> "
    b"/Encoding << /Type /Encoding /Differences [58 /colon /semicolon] >> "
    b"/FirstChar 58 /LastChar 59 /Widths [278 278] >>"
)


@pytest.mark.parametrize(
    ("colon", "semicolon", "printed"),
    [
        (_DOT, _COMMA, "p > 0.05, W 1,23 at .30"),
        (_COLON, _SEMICOLON, "p > 0:05, W 1;23 at :30"),
    ],
)
def test_a_colon_that_is_drawn_as_one_dot_is_a_decimal_point(colon, semicolon, printed):
    """TeX's italic font has the decimal point in the place of ":"; new Hindawi articles
    print every p-value with it, in a font whose name does not say so."""
    line = ["p > 0", (0, b"3a"), "05, W 1", (0, b"3b"), "23 at ", (0, b"3a"), "30"]
    pdf = _pdf([line], [_COLON_FONT], extra=[_stream(colon), _stream(semicolon)])
    assert _read(pdf) == (printed, printed)


@pytest.mark.parametrize(("colon", "point"), [(_DOT, True), (_COLON, False)])
def test_a_colon_keeps_its_two_dots_in_text_that_runs_up_the_page(colon, point):
    line = b"BT 0 1 -1 0 72 300 Tm /F1 10 Tf (9) Tj /M0 10 Tf <3a> Tj /F1 10 Tf (30) Tj ET\n"
    doc = pypdfium2.PdfDocument(
        _pdf([line], [_COLON_FONT], extra=[_stream(colon), _stream(_COMMA)])
    )
    textpage = doc[0].get_textpage()
    try:
        assert math_font_repairs(textpage) == ({1: ord(".")} if point else {})
    finally:
        textpage.close()
        doc.close()


@pytest.mark.parametrize(
    ("font", "reported", "sign"),
    [
        # The code with 0xF000 added, or the bare code.
        ("ABCDEF+SymbolMT", "\uf068", "η"),
        ("StandardSymL", "\uf0b3", "≥"),
        ("ABCDEF+Symbol", "a", "α"),
        ("ABCDEF+EuclidSymbol-Italic", "h", "η"),
        ("Symbol,Bold", "£", "≤"),
        # The sign itself, or another name of it.
        *(("ABCDEF+SymbolMT", sign, sign) for sign in "βχ×±<(-*µ•"),
        # Other fonts.
        ("ABCDEF+SegoeUISymbol", "a", "a"),
        ("ABCDEF+SymbolStd-Medium", "a", "a"),
        ("ABCDEF+LMMathSymbols10-Regular", "h", "h"),
    ],
)
def test_the_codes_of_the_symbol_font(font, reported, sign):
    dictionary = (
        b"<< /Type /Font /Subtype /TrueType /BaseFont /%s /FirstChar 65 /LastChar 65 "
        b"/Widths [600] /ToUnicode 9 0 R >>" % font.encode()
    )
    table = b"begincmap 1 beginbfchar <41> <%04X> endbfchar endcmap" % ord(reported)
    pdf = _pdf([["p < .001, ", (0, b"41"), "2 = .47"]], [dictionary], extra=[_stream(table)])

    text, chars = _read(pdf)

    assert text == f"p < .001, {sign}2 = .47"
    assert chars == text
