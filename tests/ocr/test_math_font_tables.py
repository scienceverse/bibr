"""Formulas are read with plain letters, also where the PDF names false ones.

The fixtures draw invented statistics with a composite font whose ``/ToUnicode`` table
is wrong in the ways seen in PDFs from Word, Adobe's programs and Springer. The numbers
of the glyphs in STIX Two Math are the real ones.
"""

from __future__ import annotations

import hashlib
import zlib
from unittest.mock import MagicMock

import pypdfium2
import pytest

from bibr.fusion import fuse
from bibr.ocr.math_font_tables import _stix_two_math, plain_math_letters
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.stages.validate import ValidateStage
from bibr.pipeline.state import FileState
from tests.document._pdfs import serialize_pdf

_STIX = b"ABCDEF+STIXTwoMath-Identity-H"
# The object numbers of the math font and its table.
_FONT, _TABLE = 5, 7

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

    repaired = plain_math_letters(pdf)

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

    assert _read(plain_math_letters(pdf)) == "F(2, 41) = 7.36, p < .001"


def test_another_font_keeps_its_signs():
    """The numbers say nothing about a font of another name; its letters become plain."""
    pdf = _pdf(_table(_FALSE), _LINE, b"ABCDEF+CambriaMath")

    assert _read(plain_math_letters(pdf)) == "FF2F 4FF α pα36F p p αααF"


def test_a_font_that_numbers_its_glyphs_anew_keeps_its_signs():
    table = _table({1: "𝑝", 2: "=", 3: ".", 4: "0", 5: "5"})
    pdf = _pdf(table, [1, 2, 3, 4, 5])

    assert _read(plain_math_letters(pdf)) == "p=.05"


@pytest.mark.parametrize(
    ("characters", "text"),
    [
        ({1: " ", 2: "𝑝", 3: "𝑥", 4: "𝑁"}, " pxN"),  # 1 is the space in the font as well
        ({3: "𝐴", 10: "𝑝", 11: "𝑥"}, "Apx"),  # and 3 the letter A
    ],
)
def test_a_chance_match_does_not_prove_the_numbers(characters, text):
    pdf = _pdf(_table(characters), [*characters])

    assert _read(plain_math_letters(pdf)) == text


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

    assert _read(plain_math_letters(pdf)) == f"x{plain}xx"


@pytest.mark.parametrize(
    "entries",
    [
        b"1 beginbfrange <0001> <0003> <D835DC4E> endbfrange",
        b"1 beginbfrange\n<0001><0003>[<D835DC4E> <D835 DC4F>\n<d835dc50>]\nendbfrange",
        b"2 beginbfchar <0001><D835DC4E> <0002><D835DC4F> endbfchar "
        b"1 beginbfrange <0003><0003><D835DC50> endbfrange",
        b"1 beginbfrange <0001> <0003> <D835DC4E> endbfrange\n"
        b"%1 beginbfchar <0002> <0058> endbfchar\n",
        # PDFium takes the end of this range for 0002, before its start, and skips it.
        b"2 beginbfrange <0001><0003><D835DC4E> <0003><0102><0058> endbfrange",
    ],
)
def test_every_way_to_write_a_table_is_read(entries):
    table = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n" * 4 + entries

    assert _read(plain_math_letters(_pdf(table, [1, 2, 3]))) == "abc"


def test_a_pdf_without_styled_letters_is_left_alone():
    pdf = _pdf(_table({1: "p", 2: "<"}), [1, 2])

    assert plain_math_letters(pdf) is pdf


@pytest.mark.parametrize(
    "table",
    [
        # No character ends after three bytes, a range needs two codes and a list as many
        # characters.
        _stream(b"begincmap 1 beginbfchar <0001> <D835DC> endbfchar", packed=True),
        _stream(b"begincmap 1 beginbfrange <0001> <D835DC5D> endbfrange", packed=True),
        _stream(b"begincmap 1 beginbfrange <0001><0003>[<D835DC5D>] endbfrange", packed=True),
        # It adds to another table, or numbers glyphs.
        _stream(
            b"begincmap /Adobe-Japan1-UCS2 usecmap 1 beginbfchar <0002><D835DC5D> endbfchar",
            packed=True,
        ),
        _stream(b"begincmap 1 begincidrange <D835DC00><D835DFFF> 0 endcidrange", packed=True),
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

    assert plain_math_letters(pdf) == pdf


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
