"""A minus sign drawn by a glyph its font leaves unmapped is read as a minus.

Cambridge's Advent fonts (Psychological Medicine) draw the minus at char code 1
with no Unicode mapping, so pdfium reports U+0001: "t(41) = −2.31" came out as
"t(41) = 2.31" once the control char was stripped. The fixtures draw the same
thing with a Type 3 font: code 1 is a thin horizontal bar, code 5 a square, and
neither glyph name means anything to pdfium.
"""

from __future__ import annotations

import math

import pypdfium2
import pytest

from bibr.ocr.native_text import (
    REC_UNMAPPED_MINUS,
    UNMAPPED_MINUS,
    PageCharTrace,
    _build_page_char_records,
    _is_unmapped_minus,
    _reconstruct_text_from_records,
    get_native_text_in_bbox,
)

_WHOLE_PAGE = [0.0, 0.0, 1000.0, 1000.0]
_BAR = b"600 0 60 230 540 270 d1\n60 230 480 40 re f\n"
_SQUARE = b"600 0 60 0 540 480 d1\n60 0 480 480 re f\n"
_LINE = (
    b"BT /F1 10 Tf 1 0 0 1 72 700 Tm (t\\(41\\) = ) Tj /F2 10 Tf <01> Tj "
    b"/F1 10 Tf (2.31, d = ) Tj /F2 10 Tf <05> Tj /F1 10 Tf (0.4) Tj ET\n"
)


def _pdf(content: bytes, *, rotate: int = 0) -> bytes:
    """One page with Helvetica as /F1 and the Type 3 font as /F2."""
    bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate %d "
        b"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 8 0 R >>" % rotate,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 600 600] "
        b"/FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /g1 6 0 R /g5 7 0 R >> "
        b"/Encoding << /Type /Encoding /Differences [1 /g1 5 /g5] >> "
        b"/FirstChar 1 /LastChar 5 /Widths [600 0 0 0 600] >>",
        b"<< /Length %d >>\nstream\n" % len(_BAR) + _BAR + b"\nendstream",
        b"<< /Length %d >>\nstream\n" % len(_SQUARE) + _SQUARE + b"\nendstream",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(bodies, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(bodies) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(bodies) + 1,
        xref,
    )
    return bytes(out)


def _records(pdf_bytes: bytes, trace: PageCharTrace | None = None):
    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        textpage = doc[0].get_textpage()
        try:
            return _build_page_char_records(textpage, trace)
        finally:
            textpage.close()
    finally:
        doc.close()


def test_fixture_reproduces_the_unmapped_glyphs():
    """pdfium reports both Type 3 glyphs as their raw codes."""
    doc = pypdfium2.PdfDocument(_pdf(_LINE))
    try:
        textpage = doc[0].get_textpage()
        assert textpage.get_text_range() == "t(41) = \x012.31, d = \x050.4"
        textpage.close()
    finally:
        doc.close()


def test_a_bar_glyph_is_read_as_a_minus_and_a_square_one_is_not():
    records = _records(_pdf(_LINE))
    text = _reconstruct_text_from_records(records, 0.0, 0.0, 612.0, 792.0)
    assert text == "t(41) = −2.31, d = \x050.4"


def test_the_trace_keeps_the_raw_code_and_flags_the_record():
    trace = PageCharTrace()
    records = _records(_pdf(_LINE), trace)
    minus = [index for index, record in enumerate(records) if record[0] == UNMAPPED_MINUS]
    assert len(minus) == 1
    assert trace.record_flags[minus[0]] & REC_UNMAPPED_MINUS
    assert trace.codes[trace.record_src[minus[0]]] == 0x01
    assert sum(1 for flags in trace.record_flags if flags & REC_UNMAPPED_MINUS) == 1


def test_a_region_with_the_sign_keeps_its_text_layer():
    """The control char used to fail the native-text gate, sending the region to OCR."""
    pdf_bytes = _pdf(
        b"BT /F1 10 Tf 1 0 0 1 72 700 Tm (t\\(41\\) = ) Tj /F2 10 Tf <01> Tj "
        b"/F1 10 Tf (2.31, p = .03) Tj ET\n"
    )
    assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == "t(41) = −2.31, p = .03"


def test_a_bar_on_a_turned_page_is_measured_along_its_baseline():
    """A landscape table on a page with /Rotate 90: the bar is tall in page space."""
    content = (
        b"BT /F1 10 Tf 0 1 -1 0 300 200 Tm (b = ) Tj /F2 10 Tf <01> Tj /F1 10 Tf (0.25) Tj ET\n"
    )
    chars = "".join(record[0] for record in _records(_pdf(content, rotate=90)))
    assert UNMAPPED_MINUS + "0.25" in chars
    assert "\x01" not in chars


@pytest.mark.parametrize(
    ("code", "box", "angle", "expected"),
    [
        (0x01, (0.0, 0.0, 5.75, 0.4), 0.0, True),  # Cambridge's minus, 14 times as long as thick
        (0x03, (0.0, 0.0, 4.8, 0.4), -1.0, True),  # angle unknown: measured in page space
        (0x01, (0.0, 0.0, 0.31, 4.54), 3 * math.pi / 2, True),  # the same bar, page turned
        (0x01, (0.0, 0.0, 0.31, 4.54), 0.0, False),  # a tall thin piece (TeX extension)
        (0x01, (0.0, 0.0, 4.8, 4.8), 0.0, False),  # a square or bullet
        (0x18, (0.0, 0.0, 6.7, 2.3), 0.0, False),  # a tilde is about three times as wide
        (0x02, (0.0, 0.0, 5.0, 0.4), 0.0, False),  # STX is a soft-hyphen marker
        (0x00, (0.0, 0.0, 5.0, 0.4), 0.0, False),
        (0x0A, (0.0, 0.0, 5.0, 0.4), 0.0, False),
        (0x2D, (0.0, 0.0, 5.0, 0.4), 0.0, False),  # a mapped hyphen is left alone
        (0x01, None, 0.0, False),
        (0x01, (0.0, 0.0, 0.0, 0.0), 0.0, False),
    ],
)
def test_is_unmapped_minus(code, box, angle, expected):
    assert _is_unmapped_minus(code, box, lambda _index: angle, 0) is expected


def test_the_angle_is_read_only_for_a_bar():
    def fail(_index: int) -> float:
        raise AssertionError("angle read for a glyph that is no bar")

    assert _is_unmapped_minus(0x01, (0.0, 0.0, 4.8, 4.8), fail, 0) is False
