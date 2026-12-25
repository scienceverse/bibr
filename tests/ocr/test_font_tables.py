"""Text is read with the right characters, also where a font of the PDF names false ones.

The fixtures draw invented text with fonts whose ``/ToUnicode`` table is wrong in the ways
seen in PDFs from Word, Adobe's programs, Springer, Hindawi, Frontiers and the Royal Society
of Chemistry. The numbers of the glyphs in STIX Two Math are the real ones.
"""

from __future__ import annotations

import hashlib
import zlib
from unittest.mock import MagicMock

import pypdfium2
import pytest

from bibr.fusion import fuse
from bibr.ocr import _lzw, font_tables
from bibr.ocr.font_tables import _stix_two_math, _write_table, repaired_font_tables
from bibr.ocr.native_text import get_native_text_in_bbox
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.stages.validate import ValidateStage
from bibr.pipeline.state import FileState
from tests.document._pdfs import serialize_pdf

_STIX = b"ABCDEF+STIXTwoMath-Identity-H"
# The object numbers of the font, its glyph names and its table.
_FONT, _NAMES, _TABLE = 5, 6, 7

# "F(2, 41) = 7.36, p < .001" by the glyph numbers of STIX Two Math; 1 is the space.
_LINE = [
    *[3305, 1064, 1139, 1048, 1, 1141, 1138, 1065, 1, 1202, 1, 1144, 1052, 1140, 1143, 1048],
    *[1, 3343, 1, 1203, 1, 1052, 1137, 1137, 1138],
]
# What Springer's PDFs say about them: about half of the codes have a letter of another formula.
_FALSE = {
    **{1: " ", 1048: "𝐹", 1052: "𝛼", 1064: "𝐹", 1065: "𝐹", 1137: "𝛼", 1138: "𝐹", 1139: "2"},
    **{1140: "3", 1141: "4", 1143: "6", 1144: "𝑝", 1202: "𝛼", 1203: "𝑝"},
    **{3305: "𝐹𝐹", 3343: "𝑝𝑝"},
}


def _hex(text: str) -> bytes:
    return text.encode("utf-16-be").hex().upper().encode()


def _table(characters: dict[int, str], digits: int = 4) -> bytes:
    rows = b"\n".join(
        b"<%0*X> <%s>" % (digits, code, _hex(text)) for code, text in characters.items()
    )
    return (
        b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo\n"
        b"<< /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        b"/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n"
        b"<%s> <%s>\nendcodespacerange\n%d beginbfchar\n%s\nendbfchar\nendcmap\n"
        b"CMapName currentdict /CMap defineresource pop\nend\nend\n"
        % (b"0" * digits, b"F" * digits, len(characters), rows)
    )


def _stream(body: bytes, entries: bytes = b"", *, packed: bool = False) -> bytes:
    if packed:
        body, entries = zlib.compress(body), entries + b" /Filter /FlateDecode"
    return b"<< /Length %d %s >>\nstream\n%s\nendstream" % (len(body), entries, body)


def _objects(
    table: bytes, line: list[int], name: bytes = _STIX, *, packed: bool = True
) -> list[bytes]:
    """One page with *line*, drawn as one string, and the font's *table*."""
    content = b"BT /M 10 Tf 72 700 Td <%s> Tj ET" % b"".join(b"%04X" % code for code in line)
    return [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /M %d 0 R >> >> >>" % _FONT,
        _stream(content),
        b"<</BaseFont/%s/DescendantFonts[6 0 R]/Encoding/Identity-H/Subtype/Type0"
        b"/ToUnicode %d 0 R/Type/Font>>" % (name, _TABLE),
        b"<< /Type /Font /Subtype /CIDFontType0 /BaseFont /%s /DW 600 /FontDescriptor 8 0 R "
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>" % name,
        _stream(table, packed=packed),
        b"<< /Type /FontDescriptor /FontName /%s /Flags 4 /FontBBox [0 0 600 700] "
        b"/ItalicAngle 0 /Ascent 700 /Descent 0 /CapHeight 700 /StemV 80 >>" % name,
    ]


def _pdf(table: bytes, line: list[int], name: bytes = _STIX, *, packed: bool = True) -> bytes:
    return serialize_pdf(_objects(table, line, name, packed=packed))


def _named_objects(line: bytes, names: bytes, table: bytes) -> list[bytes]:
    """One page with *line*, a font that lists *names* for its glyphs, and its *table*."""
    objects = _objects(b"", [])
    objects[3] = _stream(b"BT /M 10 Tf 72 700 Td <%s> Tj ET" % line.hex().encode())
    objects[_FONT - 1] = (
        b"<</BaseFont/ABCDEF+MinionPro-Regular/Encoding %d 0 R/FirstChar 0/LastChar 127"
        b"/Subtype/Type1/ToUnicode %d 0 R/Type/Font/Widths[%s]>>"
        % (_NAMES, _TABLE, b" ".join([b"600"] * 128))
    )
    objects[_NAMES - 1] = b"<</BaseEncoding/WinAnsiEncoding/Differences[%s]/Type/Encoding>>" % names
    objects[_TABLE - 1] = table
    return objects


def _named_pdf(line: bytes, names: bytes, table: bytes) -> bytes:
    return serialize_pdf(_named_objects(line, names, table))


def _with_object_stream(objects: list[bytes], number: int) -> bytes:
    """The PDF with object *number* inside a compressed object stream, as PDF 1.5 allows."""
    head = b"%d 0 " % number
    holder, last = len(objects) + 1, len(objects) + 2
    bodies = {place: body for place, body in enumerate(objects, 1) if place != number}
    bodies[holder] = _stream(
        head + objects[number - 1], b"/Type /ObjStm /N 1 /First %d" % len(head), packed=True
    )
    out = bytearray(b"%PDF-1.5\n")
    rows = {0: (0, 0), number: (2, holder)}
    for place, body in bodies.items():
        rows[place] = (1, len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (place, body)
    rows[last] = (1, len(out))
    table = b"".join(bytes([rows[n][0]]) + rows[n][1].to_bytes(4) + b"\0" for n in range(last + 1))
    entries = b"/Type /XRef /Size %d /W [1 4 1] /Root 1 0 R" % (last + 1)
    out += b"%d 0 obj\n%s\nendobj\n" % (last, _stream(table, entries))
    return bytes(out) + b"startxref\n%d\n%%%%EOF\n" % rows[last][1]


def _read(pdf: bytes) -> str:
    doc = pypdfium2.PdfDocument(pdf)
    try:
        textpage = doc[0].get_textpage()
        try:
            return textpage.get_text_range()
        finally:
            textpage.close()
    finally:
        doc.close()


@pytest.mark.parametrize("packed", [True, False])
def test_false_letters_are_corrected_by_the_glyph_numbers(packed):
    pdf = _pdf(_table(_FALSE), _LINE, packed=packed)
    assert _read(pdf) == "𝐹𝐹𝐹2𝐹 4𝐹𝐹 𝛼 𝑝𝛼36𝐹 𝑝𝑝 𝑝 𝛼𝛼𝛼𝐹"

    repaired = repaired_font_tables(pdf)

    assert _read(repaired) == "F(2, 41) = 7.36, p < .001"
    # Only the table is new, in the place of the old one.
    start = pdf.index(b"%d 0 obj" % _TABLE)
    end = pdf.index(b"endstream", start)
    assert len(repaired) == len(pdf)
    assert repaired[:start] == pdf[:start]
    assert repaired[end:] == pdf[end:]


def test_the_font_can_stand_in_an_object_stream():
    pdf = _with_object_stream(_objects(_table(_FALSE), _LINE), _FONT)
    assert b"/Type0" not in pdf
    assert _read(pdf).startswith("𝐹𝐹𝐹2𝐹")

    assert _read(repaired_font_tables(pdf)) == "F(2, 41) = 7.36, p < .001"


def test_another_font_keeps_its_signs():
    """The numbers say nothing about a font of another name; its letters become plain."""
    pdf = _pdf(_table(_FALSE), _LINE, b"ABCDEF+CambriaMath")

    assert _read(repaired_font_tables(pdf)) == "FF2F 4FF α pα36F p p αααF"


def test_a_font_that_numbers_its_glyphs_anew_keeps_its_signs():
    table = _table({1: "𝑝", 2: "=", 3: ".", 4: "0", 5: "5"})
    pdf = _pdf(table, [1, 2, 3, 4, 5])

    assert _read(repaired_font_tables(pdf)) == "p=.05"


@pytest.mark.parametrize(
    ("characters", "text"),
    [
        ({1: " ", 2: "𝑝", 3: "𝑥", 4: "𝑁"}, " pxN"),  # 1 is the space in the font as well
        ({3: "𝐴", 10: "𝑝", 11: "𝑥"}, "Apx"),  # and 3 the letter A
    ],
)
def test_a_chance_match_does_not_prove_the_numbers(characters, text):
    pdf = _pdf(_table(characters), [*characters])

    assert _read(repaired_font_tables(pdf)) == text


@pytest.mark.parametrize(
    ("character", "plain"),
    [
        ("𝑝", "p"),
        ("𝑝𝑝", "p"),
        ("𝜎𝜎𝜎𝜎", "σ"),
        ("𝐑", "R"),
        ("𝟗", "9"),
        ("ℎ", "h"),
        ("\U0001d455", "h"),  # an empty place in Unicode, where the italic h would be
        ("𝛼", "α"),
        ("𝑎𝑏", "ab"),
        ("ff", "ff"),
        ("ℝ", "ℝ"),
        ("−", "−"),
    ],
)
def test_one_plain_letter_per_glyph(character, plain):
    pdf = _pdf(_table({1: character, 2: "𝑥"}), [2, 1, 2, 2], b"ABCDEF+CambriaMath")

    assert _read(repaired_font_tables(pdf)) == f"x{plain}xx"


@pytest.mark.parametrize(
    "entries",
    [
        b"1 beginbfrange <0001> <0003> <D835DC4E> endbfrange",
        b"1 beginbfrange\n<0001><0003>[<D835DC4E> <D835 DC4F>\n<d835dc50>]\nendbfrange",
        b"2 beginbfchar <0001><D835DC4E> <0002><D835DC4F> endbfchar "
        b"1 beginbfrange <0003><0003><D835DC50> endbfrange",
        b"1 beginbfrange <0001> <0003> <D835DC4E> endbfrange\n"
        b"%1 beginbfchar <0002> <0058> endbfchar\n",
        # PDFium takes the end of this range for 0003.
        b"1 beginbfrange <0001><0103><D835DC4E> endbfrange",
        # A later entry replaces an earlier one, and one with two digits says nothing.
        b"2 beginbfchar <0001><0058> <0001><D835DC4E> endbfchar "
        b"3 beginbfrange <0004><0004><C5> <0002><0002><D835DC4F> <0003><0003><D835DC50> endbfrange",
    ],
)
def test_every_way_to_write_a_table_is_read(entries):
    table = b"begincmap\n" + entries + b" " * 200

    assert _read(repaired_font_tables(_pdf(table, [1, 2, 3], packed=False))) == "abc"


@pytest.mark.parametrize(
    "entries",
    [
        # PDFium leaves out a section for one of these: a character that ends after three
        # bytes or is missing, a range with one code or with its end before its start, a
        # list that is too short, a number of entries that is wrong or missing, another word.
        b"1 beginbfchar <0001> <D835DC5DD835> endbfchar",
        b"1 beginbfchar <0001> endbfchar",
        b"1 beginbfrange <0001> <D835DC5D> endbfrange",
        b"2 beginbfrange <0003> <0002> <0041> <0001> <0001> <D835DC5D> endbfrange",
        b"1 beginbfrange <0001> <0003> [<D835DC5D>] endbfrange",
        b"2 beginbfchar <0001> <D835DC5D> endbfchar",
        b"beginbfchar <0001> <D835DC5D> endbfchar",
        b"1 beginbfchar <0001> <D835DC5D> x endbfchar",
        # It adds to another table, or numbers glyphs.
        b"/Adobe-Japan1-UCS2 usecmap 1 beginbfchar <0001> <D835DC5D> endbfchar",
        b"1 begincidrange <D835DC00> <D835DFFF> 0 endcidrange",
        # A code of three bytes.
        b"1 beginbfchar <010000> <D835DC5D> endbfchar",
    ],
)
def test_a_broken_table_stays(entries):
    pdf = _pdf(b"begincmap\n" + entries + b" " * 200, [1, 2, 3], packed=False)

    assert repaired_font_tables(pdf) is pdf


def test_joined_letters_and_digits_are_read_by_the_names_of_the_glyphs():
    """Hindawi's tables have the first letter of a joined glyph, and a space for some digits."""
    names = b"1/T_h/e/space/c/o/f_f_i/i/n/t/less/zero/period/one"
    table = _table(dict(enumerate(["T", *"e co", "f", *"int<0.", " "], 1)))
    line = bytes([1, 2, 3, 4, 5, 2, 6, 4, 7, 2, 8, 9, 3, 10, 11, 12, 11, 11, 13])
    pdf = _named_pdf(line, names, _stream(table))
    assert _read(pdf).rstrip() == "Te coefcient <0.00"

    assert _read(repaired_font_tables(pdf)) == "The coefficient <0.001"


def test_a_joined_glyph_without_a_character_is_read():
    """Frontiers' tables, which Ghostscript packs, leave it out. The other names are standard."""
    table = _lzw.compress(_table({code: chr(code) for code in b"dient r"}, digits=2))
    pdf = _named_pdf(b"di\0erent", b"0/f_f", _stream(table, b"/Filter /LZWDecode"))
    assert _read(pdf) == "dierent"

    assert _read(repaired_font_tables(pdf)) == "different"


def test_a_joined_glyph_with_a_wrong_letter_is_read():
    characters = {ord(ch): ch for ch in "ects"} | {0x0B: "R"}
    pdf = _named_pdf(b"e\x0bects", b"11/f_f", _stream(_table(characters, digits=2)))
    assert _read(pdf) == "eRects"

    assert _read(repaired_font_tables(pdf)) == "effects"


@pytest.mark.parametrize(
    ("names", "characters"),
    [
        # Glyphs made of several that are one character of their own.
        (b"1/a_e/s_s/hyphen_hyphen/exclam_equal", "æß–≠"),
        (b"1/f_i/one/two/three", "fa c"),
        # Nothing shows whether these names are true. The glyphs can well be spaces.
        (b"1/a/b", "  "),
        # The names are in another object, which bibr does not look for.
        (b"] /Differences 9 0 R /Other [1/one/two/p", "  p"),
    ],
)
def test_names_that_say_nothing_do_not_count(names, characters):
    codes = range(1, len(characters) + 1)
    table = _table(dict(zip(codes, characters, strict=True)))
    pdf = _named_pdf(bytes(codes), names, _stream(table))

    assert repaired_font_tables(pdf) is pdf


def test_names_are_only_for_the_fonts_that_refer_to_them():
    objects = _named_objects(b"\1nd", b"1/f_i", _stream(_table({1: "f", 110: "n", 100: "d"})))
    objects[_FONT - 1] = objects[_FONT - 1].replace(b"/Encoding %d 0 R" % _NAMES, b"")
    pdf = serialize_pdf(objects)
    assert repaired_font_tables(pdf) is pdf

    # The number of this object is too far away to be found.
    objects[_NAMES - 1] = b"<<" + b" " * 2000 + objects[_NAMES - 1][2:]
    pdf = serialize_pdf(objects)
    assert repaired_font_tables(pdf) is pdf


def test_a_list_of_names_can_have_comments():
    table = _table({1: "p", 2: " ", 3: " ", 4: "1"})
    pdf = _named_pdf(b"\1\3\2\3\4", b"1/p % /a\n/equal/space/one", _stream(table))

    assert _read(repaired_font_tables(pdf)) == "p = 1"


def test_a_table_of_two_fonts_with_other_names_stays():
    objects = _named_objects(b"\1nd", b"1/f_i", _stream(_table({1: "f", 110: "n", 100: "d"})))
    assert _read(repaired_font_tables(serialize_pdf(objects))) == "find"

    objects.append(objects[_FONT - 1].replace(b"%d 0 R" % _NAMES, b"10 0 R"))
    objects.append(objects[_NAMES - 1].replace(b"f_i", b"f_l"))
    pdf = serialize_pdf(objects)

    assert repaired_font_tables(pdf) is pdf


@pytest.mark.parametrize(
    ("name", "text"),
    [
        (b"ABCDEF+AdvOT999035f4+e1", "fiflft"),
        (b"ABCDEF+AdvOTaa6301a5.B+e0", "fiflft"),
        (b"ABCDEF+AdvOTce71c481.I+e1", "fiflft"),
        (b"ABCDEF+AdvOT1ef757c0+e1", "\ue103\ue104\ue09d"),
    ],
)
def test_the_private_codes_of_chemistry_journals(name, text):
    pdf = _pdf(_table({1: "\ue103", 2: "\ue104", 3: "\ue09d"}, digits=2), [1, 2, 3], name)

    assert _read(repaired_font_tables(pdf)) == text


def test_the_signs_that_hindawis_symbol_font_leaves_out():
    """Its table has U+FFFD for some codes. They are TeX's places, counted from 1."""
    signs = {1: "\ufffd", 3: "×", 7: "\ufffd", 0xBC: "=", 0xBD: "\ufffd"}
    line = [1, 3, 7, 0xBC, 0xBD]
    pdf = _pdf(_table(signs, digits=2), line, b"ABCDEF+TeX_CM_Maths_Symbols")

    assert _read(repaired_font_tables(pdf)) == "−×±=\ufffd"

    other = _pdf(_table(signs, digits=2), line, b"ABCDEF+CambriaMath")
    assert repaired_font_tables(other) is other


@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize(
    ("name", "places", "text"),
    [
        (b"ABCDEF+TeX_CM_Roman", [19, 20, 24, 94, 126, 127, 12, 65], "´ˇ¸ˆ˜¨fiA"),
        (b"ABCDEF+TeX_CM_Maths_Italic", [11, 26, 33, 58, 59, 61, 97], "αρω.,/a"),
        (b"ABCDEF+TeX_CM_Maths_Symbols", [6, 20, 33, 49, 78], "±≤→∞N"),
        (b"ABCDEF+TeX_CM_Bold_Maths_Symbols", [1, 2], "·×"),
    ],
)
def test_texs_fonts_with_a_table_like_a_font_of_text(first, name, places, text):
    """Elsevier's tables know no accent and no Greek letter: "Mu€ller", "Iba\ufffdn~ez"."""
    signs = {first + place: chr(place) if place > 31 else "\ufffd" for place in range(1, 127)}
    signs[first + 127] = "€"
    pdf = _pdf(_table(signs, digits=2), [first + place for place in places], name)

    assert _read(repaired_font_tables(pdf)) == text


def test_a_typed_power_in_a_tex_font_stays_one():
    """The sign at the place of the hat is a "^" that the author typed ("R^2", "10^-4")."""
    signs = {1 + place: chr(place) if place > 31 else "\ufffd" for place in range(1, 127)}
    for text in ("R^2=0.049", "p=10^-4"):
        line = [1 + ord(char) for char in text]
        pdf = repaired_font_tables(_pdf(_table(signs, digits=2), line, b"ABCDEF+TeX_CM_Roman"))
        assert get_native_text_in_bbox(pdf, 0, [0, 0, 1000, 1000]) == text


def test_a_table_that_two_tex_fonts_share():
    """ "Ibá" is in the roman font and "λ < b" in the italic one, by the same table."""
    signs = {1 + place: chr(place) if place > 31 else "\ufffd" for place in range(1, 127)}
    line = [1 + place for place in (*b"Ib", 19, *b"a", 32, 21, 32, *b"<", 32, *b"b")]
    objects = _objects(_table(signs, digits=2), line, b"ABCDEF+TeX_CM_Roman")
    roman, italic = (
        b"BT /%s 10 Tf %d 700 Td <%s> Tj ET" % (font, x, b"".join(b"%04X" % code for code in codes))
        for font, x, codes in ((b"M", 72, line[:4]), (b"I", 100, line[4:]))
    )
    objects[3] = _stream(roman + b" " + italic)
    objects[2] = objects[2].replace(b"/M %d 0 R" % _FONT, b"/M %d 0 R /I 9 0 R" % _FONT)
    for font, end in ((objects[_FONT - 1], b"[10 0 R]"), (objects[_FONT], b"")):
        font = font.replace(b"TeX_CM_Roman", b"TeX_CM_Maths_Italic")
        objects.append(font.replace(b"[6 0 R]", end))
    pdf = repaired_font_tables(serialize_pdf(objects))

    assert get_native_text_in_bbox(pdf, 0, [0, 0, 1000, 1000]).split() == ["Ib´a", "λ", "<", "b"]


def test_a_right_table_of_a_tex_font_stays():
    signs = {1: "·", 2: "×", 0x41: "𝒜", 0x88: "="}
    pdf = _pdf(_table(signs, digits=2), [1, 2, 0x88], b"ABCDEF+TeX_CM_Maths_Symbols")

    assert _read(repaired_font_tables(pdf)) == "·×="


def test_a_new_table_is_as_short_as_one_with_ranges():
    """This one has no room for a list of its 96 characters."""
    table = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n/CMapType 2 def\n"
        b"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        b"2 beginbfrange\n<01> <01> <0066>\n<20> <7E> <0020>\nendbfrange\nendcmap\nend\nend"
    )
    pdf = _named_pdf(b"\1nd", b"1/f_i", _stream(table))

    assert _read(repaired_font_tables(pdf)) == "find"


def test_pdfium_reads_a_table_as_it_was_written():
    texts = ["ABCDEFGHIJ", "½", "x", "ffi", *"abcdefgh", "ab", "z", "é"]
    # Above U+FFFF, PDFium cannot count on from U+1F3FF.
    texts += [chr(code) for code in range(0x1F3FC, 0x1F404)]
    characters = dict(enumerate([*texts[0], *texts[1:]], 0xF8))
    del characters[0x105]

    table = _write_table(characters, 4)

    assert _read(_pdf(table, [*characters])) == "".join(characters.values())


def test_a_character_that_stands_for_nothing_is_left_out():
    """PDFium reads U+FFFF as the first joined letter of the table."""
    pdf = _pdf(_table({1: "\uffff", 2: "fi", 3: "𝑝"}), [3, 1, 2])
    assert _read(pdf) == "𝑝fifi"

    assert _read(repaired_font_tables(pdf)).replace("\1", "") == "pfi"


def test_a_pdf_with_right_tables_is_left_alone():
    pdf = _pdf(_table({1: "p", 2: "<"}), [1, 2])
    assert repaired_font_tables(pdf) is pdf

    pdf = _named_pdf(b"\1\2", b"1/f_i/p", _stream(_table({1: "ﬁ", 2: "p"})))
    assert repaired_font_tables(pdf) is pdf


@pytest.mark.parametrize(
    "table",
    [
        # A few bytes that stand for 300 million characters.
        _stream(
            b"begincmap 1 beginbfrange <0000><00FF><D835DC5D%s> endbfrange" % (b"0041" * 1_200_000),
            packed=True,
        ),
        # Shorter than any new table.
        _stream(b"begincmap 1 beginbfchar <0001> <D835DC5D> endbfchar"),
        # Packed in a second way, or cut off.
        _stream(_table({1: "𝑝"}), b"/DecodeParms << /Predictor 12 >>", packed=True),
        _stream(_table({1: "𝑝"}), packed=True).replace(b"\nendstream", b"")[:-20] + b"\nendstream",
    ],
)
def test_a_table_that_cannot_be_repaired_stays(table):
    objects = _objects(b"", [1])
    objects[_TABLE - 1] = table
    pdf = serialize_pdf(objects)

    assert repaired_font_tables(pdf) == pdf


@pytest.mark.parametrize(
    "more",
    [
        b"stream\n" * 300,
        b"<</ToUnicode 7 0 R>>" * 120,
        b"/Differences[1/one/two/three]" * 60,
        _stream(b" " * 60_000, b"/Type/ObjStm", packed=True),
        _stream(b"begincmap" + b" " * 60_000, packed=True),
        _stream(_lzw.compress(b"/CIDInit begincmap")),
    ],
)
def test_a_pdf_that_would_take_too_long_stays(monkeypatch, more):
    pdf = _pdf(_table({1: "𝑝"}), [1])
    monkeypatch.setattr(font_tables, "_MAX_TIME", 1_000_000)
    assert _read(repaired_font_tables(pdf)) == "p"

    pdf += b"\n9 0 obj\n" + more

    assert repaired_font_tables(pdf) is pdf


def test_the_glyph_numbers_of_stix_two_math():
    glyphs = _stix_two_math()

    assert "".join(glyphs[number] for number in range(1137, 1147)) == "0123456789"
    assert [glyphs[number] for number in (1196, 1197, 1200, 1202, 1203, 1204)] == list("+−×=<>")
    # The letters "p" and "η" and, as an exponent or index, "2" and "p".
    assert [glyphs[number] for number in (3343, 4021, 4275, 4439)] == ["p", "η", "2", "p"]
    assert all(len(character) == 1 for character in glyphs.values())


@pytest.mark.asyncio
async def test_the_pipeline_reads_the_repaired_file(tmp_path):
    pdf = _pdf(_table(_FALSE), _LINE)
    path = tmp_path / "paper.pdf"
    path.write_bytes(pdf)
    state = FileState(path=path)

    await ValidateStage().run(
        PipelineContext(
            file_states=[state], progress=NullProgress(), resources=MagicMock(), config=RunConfig()
        )
    )

    assert state.error is None
    assert _read(state.pdf_bytes) == "F(2, 41) = 7.36, p < .001"
    assert state.content_sha256 == hashlib.sha256(pdf).hexdigest()


def test_the_pdf_of_a_jats_file_is_repaired(monkeypatch):
    seen = []
    monkeypatch.setattr(
        fuse, "build_pdf_fusion_index", lambda pdf: seen.append(pdf) or MagicMock(pages=[])
    )

    fuse.fuse_jats_with_pdf(MagicMock(), _pdf(_table(_FALSE), _LINE))

    assert _read(seen[0]) == "F(2, 41) = 7.36, p < .001"


async def test_a_ligature_mapped_to_a_wrong_letter_is_read_as_printed():
    """The text may be put right in the font table, in the text layer or in the parsed text."""
    from bibr.ocr.pdf_inspection import inspect_pdf
    from tests.layout_pages import post_parse_pages, region

    characters = {ord(letter): letter for letter in "Thect wrsmalinbog."}
    characters[0x0B] = "R"
    line = b"The e\x0bects were small in both groups."
    pdf = _named_pdf(line, b"11 /f_f", _stream(_table(characters, digits=2)))
    box = (50, 50, 950, 200)
    inspection = inspect_pdf(
        repaired_font_tables(pdf),
        [[region("text", "", box)]],
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=False,
        min_chars=3,
        min_printable_ratio=0.85,
    )
    printed = inspection.layout_results[0][0]["content"]

    paper = await post_parse_pages(
        [
            [
                region("doc_title", "Sleep and Memory in Two Groups of Adults", (50, 10, 950, 40)),
                region("text", printed, box),
            ]
        ]
    )

    assert [row.text for row in paper.contents.sentences] == [
        "The effects were small in both groups."
    ]
