"""Rising superscripts keep attached when pdfium inserts a generated line break.

Typesetters that set a superscript (or a superscript right after a subscript,
such as ``ηp²`` or ``χ²``) in its own text object cause pdfium to emit a
generated ``\\r\\n`` between the lower glyph and the raised glyph. Downstream
line joining turns that break into a space (``"ηp 2 = 0.93"``), breaking
statistical effect-size extraction. Strictly generated line breaks between a
glyph and an immediately following rising superscript are dropped while printed
breaks, falling superscript exits (e.g. ``²Global`` affiliation markers), and
multi-line drop caps remain untouched.
"""

from __future__ import annotations

from bibr.ocr.native_text import _repair_word_boundaries


def _box(left: float, bottom: float, right: float, top: float) -> tuple[float, float, float, float]:
    return (left, bottom, right, top)


def test_drops_generated_break_before_rising_superscript() -> None:
    """``ηp\\r\\n2`` (subscript p -> superscript 2) joins to ``ηp2`` without a space."""
    # Coordinates match real Frontiers/Ubiquity PDFium loose boxes.
    records = [
        ("η", 307.0, 91.0, False),
        ("p", 310.3, 88.8, False),
        ("\r", 0.0, 0.0, True),
        ("\n", 0.0, 0.0, True),
        ("2", 312.9, 93.3, False),
    ]
    glyphs = [
        (0, "η", _box(304.7, 84.5, 309.3, 97.7)),
        (1, "p", _box(308.9, 85.2, 311.6, 92.3)),
        (4, "2", _box(311.6, 89.8, 314.1, 96.9)),
    ]
    meta = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
    out = _repair_word_boundaries(records, glyphs, generated_breaks={2, 3}, meta=meta)
    assert "".join(ch for ch, _, _, _ in out) == "ηp2"
    assert [src for src, _ in meta] == [0, 1, 4]


def test_drops_generated_break_from_base_to_superscript() -> None:
    """``χ\\r\\n2`` (base χ -> superscript 2) joins to ``χ2``."""
    records = [
        ("χ", 330.6, 361.9, False),
        ("\r", 0.0, 0.0, True),
        ("\n", 0.0, 0.0, True),
        ("2", 334.8, 364.6, False),
    ]
    glyphs = [
        (0, "χ", _box(328.3, 358.0, 332.9, 365.8)),
        (3, "2", _box(333.1, 361.3, 336.4, 367.9)),
    ]
    out = _repair_word_boundaries(records, glyphs, generated_breaks={1, 2})
    assert "".join(ch for ch, _, _, _ in out) == "χ2"


def test_keeps_printed_break_before_superscript() -> None:
    """A non-generated break (not in ``generated_breaks``) is preserved."""
    records = [
        ("η", 330.6, 361.9, False),
        ("\n", 0.0, 0.0, True),
        ("2", 334.8, 364.6, False),
    ]
    glyphs = [
        (0, "η", _box(328.3, 358.0, 332.9, 365.8)),
        (2, "2", _box(333.1, 361.3, 336.4, 367.9)),
    ]
    out = _repair_word_boundaries(records, glyphs, generated_breaks=set())
    assert "".join(ch for ch, _, _, _ in out) == "η\n2"


def test_keeps_generated_break_exiting_superscript_to_affiliation() -> None:
    """Falling from a superscript marker ``2`` to ``G`` in ``²Global`` keeps its break."""
    records = [
        ("2", 102.0, 704.0, False),
        ("\r", 0.0, 0.0, True),
        ("\n", 0.0, 0.0, True),
        ("G", 107.0, 700.0, False),
    ]
    glyphs = [
        (0, "2", _box(100.0, 701.5, 103.5, 707.0)),
        (3, "G", _box(103.6, 696.0, 110.0, 705.0)),
    ]
    out = _repair_word_boundaries(records, glyphs, generated_breaks={1, 2})
    assert "".join(ch for ch, _, _, _ in out) == "2\r\nG"


def test_keeps_generated_break_for_wide_gap_or_drop_cap() -> None:
    """A wide horizontal gap or a giant 3-line drop cap is not merged."""
    # Wide horizontal gap (e.g. separate column)
    records = [
        ("η", 100.0, 500.0, False),
        ("\n", 0.0, 0.0, True),
        ("2", 120.0, 504.0, False),
    ]
    glyphs = [
        (0, "η", _box(98.0, 496.0, 102.0, 504.0)),
        (2, "2", _box(118.0, 500.0, 122.0, 506.0)),
    ]
    out = _repair_word_boundaries(records, glyphs, generated_breaks={1})
    assert "".join(ch for ch, _, _, _ in out) == "η\n2"

    # Giant 3-line drop cap (ha=30pt vs hb=8pt -> hb < 0.35 * ha)
    records_dc = [
        ("I", 80.0, 685.0, False),
        ("\n", 0.0, 0.0, True),
        ("n", 95.0, 696.0, False),
    ]
    glyphs_dc = [
        (0, "I", _box(72.0, 670.0, 90.0, 700.0)),
        (2, "n", _box(90.5, 692.0, 96.0, 700.0)),
    ]
    out_dc = _repair_word_boundaries(records_dc, glyphs_dc, generated_breaks={1})
    assert "".join(ch for ch, _, _, _ in out_dc) == "I\nn"
