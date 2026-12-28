"""Names on a title page that only a wide gap in the row keeps apart."""

from __future__ import annotations

import pytest

from bibr.input.name_gaps import rows_with_wide_gaps, set_names_apart


def _row(*groups: str, gap: float = 20.0, space: float = 2.5, y: float = 560.0):
    """The characters of one printed row: 4 points a letter, *gap* points between the groups."""
    chars, x = [], 54.0
    for number, group in enumerate(groups):
        if number:
            chars.append((" ", (x, y, x, y)))
            x += gap - space
        for char in group:
            if char == " ":
                chars.append((" ", (x, y, x, y)))
                x += space
            else:
                chars.append((char, (x, y, x + 4.0, y + 6.0)))
                x += 4.0
        x += space
    return [*chars, ("\r", (x, y, x, y)), ("\n", (x, y, x, y))]


def test_a_wide_gap_parts_the_names_of_a_row():
    page = _row("Ada Berg", "Carl N. Dahl", "Eva Falk") + _row(
        "Department of Botany, Oslo", y=540.0
    )
    assert rows_with_wide_gaps(page) == [("Ada Berg", "Carl N. Dahl", "Eva Falk")]


@pytest.mark.parametrize(
    "groups",
    [
        ("Ada Berg", "Carl"),  # one word is no full name
        ("Ada Berg1", "Carl Dahl2"),  # marks keep the names apart already
        ("Ada Berg,", "Carl Dahl"),
        ("Ada Berg |", "Carl Dahl"),
        ("Ada Berg", "| Carl Dahl"),
        ("Ada Berg", ", Carl Dahl"),
        ("Memory of Names", "Berg, Dahl, Falk"),
    ],
)
def test_other_rows_stay_as_they_are(groups):
    assert rows_with_wide_gaps(_row(*groups)) == []


def test_justified_words_are_no_names_set_apart():
    assert rows_with_wide_gaps(_row("Ada Berg", "Carl Dahl", gap=8.0, space=6.0)) == []


def test_the_names_get_the_line_that_other_pages_print():
    rows = [("Ada Berg", "Carl N. Dahl", "Eva Falk"), ("RESEARCH ARTICLE", "OPEN ACCESS")]
    text = "RESEARCH ARTICLE OPEN ACCESS\nAda Berg Carl N. Dahl\nEva Falk\nBotany, Oslo"
    assert set_names_apart(text, rows) == (
        "RESEARCH ARTICLE OPEN ACCESS\nAda Berg | Carl N. Dahl | Eva Falk\nBotany, Oslo"
    )
    assert set_names_apart("Ada Berg Carl N. Dahlberg", [("Ada Berg", "Carl N. Dahl")]) == (
        "Ada Berg Carl N. Dahlberg"
    )


def test_the_inspection_of_a_pdf_keeps_the_rows_of_its_title_page():
    from bibr.ocr.pdf_inspection import inspect_pdf
    from tests.extract.pdf_builder import Page, TextRun, build_pdf

    names = [TextRun(72, 700, "Ada Berg"), TextRun(150, 700, "Carl Dahl")]
    pdf = build_pdf([Page(runs=[*names, TextRun(72, 680, "Department of Botany, Oslo")])])
    layout = [[{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]]
    result = inspect_pdf(
        pdf,
        layout,
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=True,
        min_chars=1,
        min_printable_ratio=0.5,
    )
    assert result.metadata["_gap_rows"] == [("Ada Berg", "Carl Dahl")]
