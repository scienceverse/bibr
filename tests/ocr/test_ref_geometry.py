from pathlib import Path

import pytest

from bibr.ocr.ref_geometry import (
    LineRecord,
    group_chars_into_lines,
    record_to_dict,
    records_from_dicts,
    recover_reference_lines,
    reference_lines_from_pages,
)


def _chars(s, y, x0=72.0, dx=6.0):
    """Lay out string s as chars on one text-line at vertical position y."""
    out = []
    x = x0
    for ch in s:
        out.append((ch, (x, y, x + dx, y + 10.0)))
        x += dx
    return out


def test_group_chars_splits_on_newline_and_preserves_indent():
    chars = _chars("Aknin, L. (2013).", y=700, x0=72.0)
    chars.append(("\n", (0.0, 0.0, 0.0, 0.0)))
    chars += _chars("    continued line", y=688, x0=108.0)  # indented continuation
    lines = group_chars_into_lines(chars, page=5)
    assert [ln.text for ln in lines] == ["Aknin, L. (2013).", "continued line"]
    assert lines[0].x0 == pytest.approx(72.0)
    assert lines[1].x0 == pytest.approx(108.0)  # hanging indent preserved
    assert lines[0].page == 5
    assert lines[0].font_size == pytest.approx(10.0)


def test_group_chars_skips_blank_lines():
    chars = _chars("Real text", y=700)
    chars.append(("\n", (0, 0, 0, 0)))
    chars += [("   ", (0, 0, 0, 0))]  # whitespace-only -> dropped
    lines = group_chars_into_lines(chars, page=0)
    assert [ln.text for ln in lines] == ["Real text"]


def test_record_dict_round_trip():
    r = LineRecord("Aknin, L.", 5, 72.0, 710.0, 180.0, 700.0, 10.0)
    back = records_from_dicts([record_to_dict(r)])
    assert back == [r]


def _line(text: str, page: int, y_top: float) -> LineRecord:
    return LineRecord(text, page, 72.0, y_top, 400.0, y_top - 10.0, 10.0)


def test_reference_lines_remove_repeated_running_head_with_page_number():
    page_lines = {
        0: [
            _line("WILLINGNESS TO PRE-REGISTER 22", 0, 760.0),
            _line("References", 0, 700.0),
            _line("Smith, A. (2020). First.", 0, 660.0),
        ],
        1: [
            _line("WILLINGNESS TO PRE-REGISTER 23", 1, 760.0),
            _line("continues here.", 1, 700.0),
        ],
        2: [
            _line("WILLINGNESS TO PRE-REGISTER 24", 2, 760.0),
            _line("Jones, B. (2021). Second.", 2, 700.0),
        ],
    }

    lines = reference_lines_from_pages(page_lines, header_page=0)

    assert [line.text for line in lines] == [
        "Smith, A. (2020). First.",
        "continues here.",
        "Jones, B. (2021). Second.",
    ]


def test_reference_lines_keep_nonrepeated_top_page_continuation():
    page_lines = {
        0: [
            _line("References", 0, 700.0),
            _line("Smith, A. (2020). First.", 0, 660.0),
        ],
        1: [
            _line("continues here.", 1, 760.0),
            _line("Jones, B. (2021). Second.", 1, 700.0),
        ],
    }

    lines = reference_lines_from_pages(page_lines, header_page=0)

    assert "continues here." in [line.text for line in lines]


def test_reference_lines_keep_mid_page_lines_that_match_edge_furniture():
    # Gutter-aligned labels emitted as their own lines: "1." and "4." sit at a
    # page edge on two pages, so "#." is furniture there, but the labels
    # inside the pages are bibliography lines. So is a year-only
    # continuation that matches the page-number key.
    page_texts = {
        5: [
            "References",
            "1.",
            "Smith, J. A study. J 1, 1",
            "2015",
            "2.",
            "Roe, R. Another. J 2, 2 (2002).",
            "3.",
            "Poe, P. Third. J 3, 3 (2003).",
            "12",
        ],
        6: ["4.", "Lee, L. Fourth. J 4, 4 (2004).", "5.", "Kim, K. Fifth. J 5, 5 (2005).", "13"],
    }
    page_lines = {
        page: [_line(text, page, 760.0 - 20.0 * i) for i, text in enumerate(texts)]
        for page, texts in page_texts.items()
    }

    lines = reference_lines_from_pages(page_lines, header_page=5)

    assert [line.text for line in lines] == [
        "Smith, J. A study. J 1, 1",
        "2015",
        "2.",
        "Roe, R. Another. J 2, 2 (2002).",
        "3.",
        "Poe, P. Third. J 3, 3 (2003).",
        "Lee, L. Fourth. J 4, 4 (2004).",
        "5.",
        "Kim, K. Fifth. J 5, 5 (2005).",
    ]


def test_recover_reference_lines_from_gold_pdf():
    pdf = Path(__file__).parent.parent / "fixtures" / "ref_geometry_hanging_indent_sample.pdf"
    lines = recover_reference_lines(pdf.read_bytes())
    assert len(lines) > 20
    assert len({round(ln.x0) for ln in lines}) >= 2  # hanging-indent x0 levels


def test_recover_reference_lines_no_text_layer_returns_empty():
    pdf = Path(__file__).parent.parent / "fixtures" / "scanned_sample.pdf"
    assert recover_reference_lines(pdf.read_bytes()) == []


def test_two_column_corner_headers_and_footers_are_stripped_not_injected_midpage():
    # Repro 10.1093_jacamr_dlae158 (bottom-left page number) and 10.5751_es-07866-200406
    # (top-right running journal header + URL): corner furniture must stay at page edges
    # and be removed as repeating furniture, never moved between column 0 and column 1.
    def _lr(text: str, page: int, x0: float, x1: float, y: float) -> LineRecord:
        return LineRecord(
            text=text, page=page, x0=x0, y_top=y, x1=x1, y_bottom=y - 8.5, font_size=8.5
        )

    p3 = [
        _lr("Journal Title 20(4): 6", 3, 450.0, 560.0, 760.0),
        _lr("https://example.org/vol20/art6", 3, 390.0, 560.0, 749.0),
        _lr("References", 3, 42.0, 120.0, 700.0),
        _lr("1. Alpha A. First paper. 2020.", 3, 42.0, 295.0, 680.0),
        _lr("2. Beta B. Second paper. 2021.", 3, 42.0, 295.0, 660.0),
        _lr("3. Gamma C. Third paper. 2022.", 3, 315.0, 565.0, 680.0),
        _lr("4. Delta D. Fourth paper. 2023.", 3, 315.0, 565.0, 660.0),
        _lr("3", 3, 42.0, 48.0, 32.0),
    ]
    p4 = [
        _lr("Journal Title 20(4): 6", 4, 450.0, 560.0, 760.0),
        _lr("https://example.org/vol20/art6", 4, 390.0, 560.0, 749.0),
        _lr("5. Epsilon E. Fifth paper. 2020.", 4, 42.0, 295.0, 680.0),
        _lr("6. Zeta Z. Sixth paper. 2021.", 4, 42.0, 295.0, 660.0),
        _lr("7. Eta H. Seventh paper. 2022.", 4, 315.0, 565.0, 680.0),
        _lr("8. Theta T. Eighth paper. 2023.", 4, 315.0, 565.0, 660.0),
        _lr("4", 4, 42.0, 48.0, 32.0),
    ]
    out = reference_lines_from_pages({3: p3, 4: p4}, header_page=3)
    texts = [ln.text for ln in out]
    assert texts == [
        "1. Alpha A. First paper. 2020.",
        "2. Beta B. Second paper. 2021.",
        "3. Gamma C. Third paper. 2022.",
        "4. Delta D. Fourth paper. 2023.",
        "5. Epsilon E. Fifth paper. 2020.",
        "6. Zeta Z. Sixth paper. 2021.",
        "7. Eta H. Seventh paper. 2022.",
        "8. Theta T. Eighth paper. 2023.",
    ]


def test_wide_margin_single_column_prose_above_references_is_not_falsely_split():
    # Repro 10.1162_opmi.a.375 page 12: wide left-margin single-column discussion prose
    # (x=198..575) above a 2-column REFERENCES section (x=37..293 and x=319..576) must
    # never trigger a lopsided fake split at x=190 that puts prose after REFERENCES.
    def _lr(text: str, x0: float, x1: float, y: float) -> LineRecord:
        return LineRecord(
            text=text, page=11, x0=x0, y_top=y, x1=x1, y_bottom=y - 9.0, font_size=9.0
        )

    page12 = [
        *[_lr(f"Discussion prose line {i}", 198.0, 575.0, 700.0 - 15.0 * i) for i in range(18)],
        _lr("REFERENCES", 37.0, 86.0, 215.0),
        _lr("Baker C. (2017). Title one.", 37.0, 293.0, 195.0),
        _lr("doi.org/10.1000/short", 46.0, 182.0, 180.0),
        _lr("Chen Z. (2024). Title two.", 37.0, 293.0, 165.0),
        _lr("Coumans E. (2019). Title three.", 319.0, 575.0, 195.0),
        _lr("Csibra G. (2003). Title four.", 319.0, 575.0, 180.0),
        _lr("Cusumano M. (2019). Title five.", 319.0, 575.0, 165.0),
    ]
    out = reference_lines_from_pages({11: page12}, header_page=11)
    assert all("Discussion prose" not in ln.text for ln in out)
    assert out[0].text.startswith("Baker C.")
