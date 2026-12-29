"""Tests for macOS Quartz Calibri disguised-ligature repair."""

from __future__ import annotations

import pytest

from bibr.ocr.native_text import _calibri_font_family, with_mac_calibri_ligatures


def _line(
    text: str,
    *,
    special: dict[int, tuple[float, float, float, float]],
    font: str = "Calibri",
) -> tuple[
    list[tuple[str, float, float, bool]], list[str], dict[int, tuple[float, float, float, float]]
]:
    """Build synthetic char records and tight glyph boxes on baseline y=100."""
    records: list[tuple[str, float, float, bool]] = []
    fonts: list[str] = []
    boxes: dict[int, tuple[float, float, float, float]] = {}
    x = 10.0
    for idx, ch in enumerate(text):
        if idx in special:
            w, h, db, _extra = special[idx]
            box = (x, 100.0 + db, x + w, 100.0 + db + h)
            x += w + 0.2
        elif ch == " ":
            box = (x, 100.0, x + 3.0, 100.0)
            x += 3.0
        elif ch in "gjpqy":
            box = (x, 97.5, x + 5.0, 105.5)
            x += 5.2
        elif ch.isupper() or ch in "bdfhklt":
            box = (x, 100.0, x + 5.5, 107.8)
            x += 5.7
        else:
            box = (x, 100.0, x + 5.0, 105.6)
            x += 5.2
        records.append((ch, (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, False))
        fonts.append(font)
        boxes[idx] = box
    return records, fonts, boxes


def _repair(
    text: str,
    *,
    special: dict[int, tuple[float, float, float, float]],
    font: str = "Calibri",
) -> str:
    records, fonts, boxes = _line(text, special=special, font=font)
    repaired = with_mac_calibri_ligatures(
        records,
        font_of=fonts,
        box_of=boxes.get,
    )
    return "".join(r[0] for r in repaired)


def test_calibri_font_family_strips_bold_italic_suffix() -> None:
    assert _calibri_font_family("ABCDEF+Calibri-BoldItalic") == "calibri"
    assert _calibri_font_family("Calibri-Bold") == "calibri"
    assert _calibri_font_family("Calibri-Italic") == "calibri"
    assert _calibri_font_family("ArialMT") == "arial"


@pytest.mark.parametrize(
    ("raw", "pos", "w", "h", "font", "expected"),
    [
        ("Popula;on", 6, 5.71, 7.86, "Calibri", "Population"),
        ("ar*cle", 2, 5.26, 7.23, "Calibri", "article"),
        ("Misinforma.on", 10, 10.40, 13.39, "Calibri-Bold", "Misinformation"),
        ("Objec>ves", 5, 6.26, 8.06, "Calibri-Bold", "Objectives"),
        ("Par$cipants", 3, 6.77, 8.06, "Calibri-BoldItalic", "Participants"),
        ("Affilia&ons", 7, 7.27, 9.35, "Calibri-Bold", "Affiliations"),
        ("Contribu?ons", 8, 5.76, 7.42, "Calibri-Bold", "Contributions"),
        ("h`ps://orcid.org", 1, 6.47, 6.76, "Calibri", "https://orcid.org"),
        ("le:ers", 2, 6.51, 6.76, "Calibri-Italic", "letters"),
        ("Dra$", 3, 7.16, 8.32, "Calibri-Bold", "Draft"),
        ("swi$ly", 3, 7.16, 8.32, "Calibri", "swiftly"),
        ("fi$h", 2, 7.16, 8.32, "Calibri", "fifth"),
        ("o$en", 1, 7.25, 8.32, "Calibri-Italic", "often"),
    ],
)
def test_mac_calibri_disguised_ligatures_repaired(
    raw: str, pos: int, w: float, h: float, font: str, expected: str
) -> None:
    assert _repair(raw, special={pos: (w, h, 0.0, 0.0)}, font=font) == expected


def test_real_punctuation_and_non_calibri_fonts_untouched() -> None:
    # Real dot in URL (tiny height 1.24)
    assert _repair("curtin.edu", special={6: (1.16, 1.24, 0.0, 0.0)}) == "curtin.edu"
    # Real asterisk in G*power (short & floating high above baseline)
    assert _repair("G*power", special={1: (3.75, 4.03, 3.69, 0.0)}) == "G*power"
    # Real colon in URI (narrow w/h = 0.23)
    assert _repair("cprof:oso", special={5: (1.24, 5.41, 0.0, 0.0)}) == "cprof:oso"
    # Real question mark in URL (narrow w/h = 0.52)
    assert _repair("uri?eid", special={3: (4.22, 8.10, 0.0, 0.0)}) == "uri?eid"
    # Real Calibri '&' has w/h = 0.96 -> never misread as 'tt'
    assert _repair("a&b", special={1: (7.68, 8.03, 0.0, 0.0)}) == "a&b"
    # Non-Calibri font stays untouched even with ligature-like dimensions
    assert _repair("Popula;on", special={6: (5.71, 7.86, 0.0, 0.0)}, font="ArialMT") == "Popula;on"


def test_word_initial_and_word_final_ti_ligature_repaired_with_mid_evidence() -> None:
    text = "Popula;on ;me sani;"
    # indices: ';' at 6 (mid), 10 (initial ';me'), 18 (final 'sani;')
    assert (
        _repair(
            text,
            special={
                6: (5.71, 7.86, 0.0, 0.0),
                10: (5.71, 7.86, 0.0, 0.0),
                18: (5.71, 7.86, 0.0, 0.0),
            },
        )
        == "Population time saniti"
    )
