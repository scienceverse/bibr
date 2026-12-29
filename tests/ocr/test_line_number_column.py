"""Manuscript line numbers stay out of the native text layer.

A line-numbered manuscript prints a number in the margin beside every line.
A layout box that reaches over the margin used to take the numbers with the
text: a heading "668 References", reference titles with "675" inside them.
The fixtures copy the shape of the reported preprint's reference page (12 pt
numbers right-aligned at x = 53, text from x = 73, 25 pt line pitch), on two
pages as a manuscript numbers page after page, and of the numbered columns
that must survive: a bare-numbered reference list, labels that touch their
text, a table's restarting row numbers or prefixed ids, one numbered page.
"""

from __future__ import annotations

import pypdfium2
import pytest

from bibr.ocr import native_text
from bibr.ocr.native_text import fill_native_text_and_fonts, strip_furniture_objects
from bibr.ocr.pdf_inspection import inspect_pdf
from tests.ocr.test_watermark_text import _bt, _pdf, _width

_PAGE_W, _PAGE_H = 612.0, 792.0
_NUMBER_RIGHT = 53.3
_TEXT_LEFT = 73.0


def _number(value: int, y: float, *, right: float = _NUMBER_RIGHT, size: float = 12.0) -> bytes:
    text = str(value)
    return _bt(text, right - _width(text, size), y, size=size)


def _region(top: float, bottom: float, label: str = "text", left: float = 30.0) -> dict:
    """A layout box in PDF points (y up), reaching over the left margin."""
    return {
        "label": label,
        "bbox_2d": [
            left / _PAGE_W * 1000.0,
            (_PAGE_H - top) / _PAGE_H * 1000.0,
            580.0 / _PAGE_W * 1000.0,
            (_PAGE_H - bottom) / _PAGE_H * 1000.0,
        ],
        "content": "",
    }


def _fill(pdf_bytes: bytes, regions: list[dict]) -> list[str]:
    fill_native_text_and_fonts(pdf_bytes, [regions], min_chars=3)
    return [region["content"] for region in regions]


_REFERENCE_LINES = [
    "Author A, Author B. A transcriptome atlas of healthy",
    "tissue across the lifespan. J Example 12, 1-9 (2020).",
    "Author C. Single-cell signatures of chronic disease.",
    "Example Reports 4, 10-19 (2021).",
    "Author D, Author E. Cohort profile: a population study.",
    "Int J Example 50, 20-29 (2022).",
    "Author F. Methods for spatial transcriptomics. Nat",
    "Example 3, 30-39 (2023).",
    "Author G, Author H. Ageing and the immune response.",
    "Example Medicine 8, 40-49 (2024).",
    "Author I. A reference genome for model organisms.",
]


def _reference_page(*, first: int = 668, pitch: float = 25.0) -> bytes:
    """The heading and reference entries, every printed line numbered in the margin."""
    content = b""
    top = 700.0
    lines = ["References", *_REFERENCE_LINES]
    for index, line in enumerate(lines):
        y = top - pitch * index
        content += _number(first + index, y) + _bt(line, _TEXT_LEFT, y)
    return _pdf(content, pages=2)


def test_heading_and_reference_lines_lose_the_margin_numbers():
    pdf_bytes = _reference_page()
    regions = [_region(712.0, 696.0, "paragraph_title"), _region(687.0, 440.0, "reference_content")]

    heading, references = _fill(pdf_bytes, regions)

    assert heading == "References"
    assert references.splitlines()[0] == _REFERENCE_LINES[0]
    assert not any(ch.isdigit() for ch in references.split("(2020)")[0].replace("12, 1-9", ""))
    for value in range(669, 680):
        assert str(value) not in references


def test_page_lines_for_the_reference_stream_lose_the_margin_numbers():
    pdf_bytes = _reference_page()
    inspection = inspect_pdf(
        pdf_bytes,
        [[_region(712.0, 696.0, "paragraph_title")]],
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=True,
        min_chars=3,
        min_printable_ratio=0.85,
    )

    texts = [line["text"] for line in inspection.page_lines]
    assert texts[0] == "References"
    assert texts[1:3] == _REFERENCE_LINES[:2]


def test_numbers_every_fifth_line_are_removed():
    content = b""
    for index in range(60):
        y = 760.0 - 12.0 * index
        if (index + 1) % 5 == 0:
            content += _number(index + 1, y, size=8.0)
        content += _bt(f"Body text line {index + 1} of the manuscript.", _TEXT_LEFT, y, size=10.0)

    (text,) = _fill(_pdf(content, pages=2), [_region(770.0, 30.0)])

    assert text.splitlines()[4] == "Body text line 5 of the manuscript."
    assert "55 Body" not in text


def test_right_hand_column_is_removed():
    content = b""
    for index in range(12):
        y = 700.0 - 25.0 * index
        content += _bt(f"Line {index} of a right-numbered page.", _TEXT_LEFT, y)
        content += _bt(str(index + 1), 572.0, y)

    (text,) = _fill(_pdf(content, pages=2), [_region(712.0, 420.0, left=60.0)])

    assert text.splitlines() == [f"Line {index} of a right-numbered page." for index in range(12)]


def test_numbers_drawn_inside_a_form_are_removed():
    form = b"".join(_number(668 + index, 700.0 - 25.0 * index) for index in range(12))
    body = b"".join(
        _bt(line, _TEXT_LEFT, 700.0 - 25.0 * index)
        for index, line in enumerate(["References", *_REFERENCE_LINES])
    )

    (heading,) = _fill(_pdf(body + b"/Fm1 Do\n", form=form, pages=2), [_region(712.0, 696.0)])

    assert heading == "References"


def _digits(value: int, y: float, *, right: float, size: float) -> bytes:
    """A number with every digit drawn on its own."""
    content, x = b"", right - _width(str(value), size)
    for digit in str(value):
        content += _bt(digit, x, y, size=size)
        x += _width(digit, size)
    return content


def _google_docs_page(*, gap: float = 4.5, size: float = 8.0) -> bytes:
    """Lines 95 to 106 the way Chrome prints a Google Docs manuscript: small
    numbers, one object per digit, close in front of the text."""
    content = b""
    for index, line in enumerate(["References", *_REFERENCE_LINES]):
        y = 700.0 - 25.0 * index
        content += _digits(95 + index, y, right=_TEXT_LEFT - gap, size=size)
        content += _bt(line, _TEXT_LEFT, y)
    return _pdf(content, pages=2)


def test_numbers_drawn_one_digit_at_a_time_are_removed():
    regions = [_region(712.0, 696.0, "paragraph_title"), _region(687.0, 420.0, "reference_content")]

    heading, references = _fill(_google_docs_page(), regions)

    assert heading == "References"
    assert references.splitlines() == _REFERENCE_LINES


def test_a_number_drawn_one_digit_at_a_time_is_recorded_once():
    pdf = pypdfium2.PdfDocument(_google_docs_page())
    furniture: list = []

    _, removed = strip_furniture_objects(pdf[0], furniture=furniture)

    assert [text for _, _, text in furniture] == [str(value) for value in range(95, 107)]
    assert removed == 5 * 2 + 7 * 3
    _, box, _ = furniture[-1]
    assert box[2] - box[0] > _width("10", 8.0)


def test_large_numbers_a_word_space_before_their_text_are_kept():
    """Numbers in the size of the text, with a word space behind them, are labels."""
    (text,) = _fill(_google_docs_page(size=12.0), [_region(712.0, 420.0)])

    assert text.splitlines()[0].startswith("95")
    assert "106" in text


def test_numbers_side_by_side_are_not_one_number():
    boxes = [(0, (40.0, 0.0, 44.0, 6.0), "12"), (1, (47.5, 0.0, 51.5, 6.0), "13")]
    assert [parts for parts, _, _ in native_text._joined_digits(boxes)] == [[0], [1]]
    boxes = [(0, (40.0, 0.0, 44.0, 6.0), "12"), (1, (45.0, -12.0, 49.0, -6.0), "13")]
    assert [parts for parts, _, _ in native_text._joined_digits(boxes)] == [[0], [1]]
    boxes = [(0, (40.0, 0.0, 44.0, 6.0), "123"), (1, (45.0, 0.0, 49.0, 6.0), "45")]
    assert native_text._joined_digits(boxes) == []


def test_numbers_beside_a_wide_margin_are_removed():
    """LaTeX's article class sets its text 111 pt in, and lineno the numbers 10 pt before it."""
    content = b""
    for index, line in enumerate(["References", *_REFERENCE_LINES]):
        y = 700.0 - 25.0 * index
        content += _number(95 + index, y, right=101.0, size=6.0) + _bt(line, 111.0, y)

    (text,) = _fill(_pdf(content, pages=2), [_region(712.0, 420.0, left=60.0)])

    assert text.splitlines() == ["References", *_REFERENCE_LINES]

    # The stamp of an archive runs up the margin of page 1.
    stamp = _bt("arXiv:2601.01234v1 [stat.ME] 3 Jan 2026", 40.0, 200.0, size=20.0, angle=90.0)
    (text,) = _fill(
        _pdf(content + stamp, extra_pages=(content,) * 2), [_region(712.0, 420.0, left=60.0)]
    )

    assert text.splitlines() == ["References", *_REFERENCE_LINES]


def test_numbers_on_the_right_of_a_wide_margin_are_removed():
    content = b""
    for index, line in enumerate(["References", *_REFERENCE_LINES]):
        y = 700.0 - 25.0 * index
        content += _bt(line, 72.0, y) + _bt(str(195 + index), 500.0, y, size=6.0)

    (text,) = _fill(_pdf(content, pages=2), [_region(712.0, 420.0, left=60.0)])

    assert text.splitlines() == ["References", *_REFERENCE_LINES]


def test_the_stamp_of_an_archive_over_the_margin_keeps_no_line_numbers():
    stamp = _bt("bioRxiv preprint doi: https://doi.org/10.1101/2026.01.01.000001", 30.0, 770.0)

    (text,) = _fill(_pdf(_numbered_lines() + stamp, pages=2), [_region(712.0, 420.0)])

    assert text.splitlines()[0] == "Line 0 of the text."


def _table_with_years() -> bytes:
    """Its first column begins where the text does, an inch from the edge of the page."""
    return b"".join(
        _bt(str(1990 + index), 72.0, 660.0 - 14.0 * index, size=10.0)
        + _bt("0.52  0.48  0.61", 140.0, 660.0 - 14.0 * index, size=10.0)
        for index in range(12)
    )


@pytest.mark.parametrize(
    ("over", "pages"),
    [
        ("Table A1. Tides and sand by year", 2),
        ("Year", 2),  # only the head of the column
        ("Year", 1),  # which the next page does not repeat
    ],
)
def test_the_first_column_of_a_table_in_a_short_appendix_stays(over, pages):
    """Every page has the table."""
    rows = _table_with_years()
    first = _bt(over, 72.0, 690.0, size=10.0) + rows

    (text,) = _fill(
        _pdf(first, pages=pages, extra_pages=(rows,) * (3 - pages)), [_region(712.0, 480.0)]
    )

    assert "1990 0.52" in text
    assert "2001 0.52" in text


def _numbered_lines(*, between: int = 0, right: float = _NUMBER_RIGHT) -> bytes:
    """Twelve numbered lines; under *between* of them stands one without a number."""
    content = b""
    for index in range(12):
        y = 700.0 - 25.0 * index
        content += _number(index + 1, y, right=right)
        content += _bt(f"Line {index} of the text.", right + 20.0, y)
        if index < between:
            content += _bt("x = y + z", right + 60.0, y - 12.5)
    return content


def test_a_page_of_formulas_in_a_numbered_manuscript_loses_its_numbers():
    formulas, plain = _numbered_lines(between=5), _numbered_lines()

    (text,) = _fill(_pdf(formulas, extra_pages=(plain,) * 2), [_region(712.0, 400.0)])
    assert text.splitlines()[0] == "Line 0 of the text."
    assert "12" not in text

    (text,) = _fill(_pdf(formulas, extra_pages=(formulas,) * 2), [_region(712.0, 400.0)])
    assert text.splitlines()[0].startswith("1")

    # Entries of two lines are a list, also where the line numbers would stand.
    entries = _numbered_lines(between=12)
    (text,) = _fill(_pdf(entries, extra_pages=(plain,) * 2), [_region(712.0, 400.0)])
    assert text.splitlines()[0].startswith("1")


def test_the_rows_of_a_table_in_a_numbered_manuscript_keep_their_numbers():
    """The table's page has no line numbers; its first column stands further in than they do."""
    table, plain = _numbered_lines(right=80.0), _numbered_lines()

    (text,) = _fill(_pdf(table, extra_pages=(table, *(plain,) * 7)), [_region(712.0, 400.0)])

    assert text.splitlines()[0].startswith("1")
    assert "12 Line 11" in text


def test_line_numbers_beside_a_chart_with_more_numbers_are_removed():
    """The numbers at the axis stand further in, and there are more of them."""
    axis = b"".join(
        _number(10 * index, 420.0 + 12.0 * index, right=100.0, size=6.0) for index in range(14)
    )

    (text,) = _fill(_pdf(_numbered_lines() + axis, pages=2), [_region(712.0, 400.0)])

    assert text.splitlines()[0] == "Line 0 of the text."
    assert "130" in text


def test_pages_with_such_a_table_do_not_count_as_numbered():
    """Two of eight pages have a numbered list in the margin: too few for line numbers."""
    table = _bt("Year", 72.0, 690.0, size=10.0) + _table_with_years()
    prose = b"".join(_bt("Text without numbers.", 72.0, 700.0 - 14.0 * i) for i in range(20))

    (text,) = _fill(
        _pdf(_numbered_lines(), pages=2, extra_pages=(table,) * 2 + (prose,) * 4),
        [_region(712.0, 400.0)],
    )

    assert text.splitlines()[0].startswith("1")


@pytest.mark.parametrize("side", ["left", "right"])
def test_line_numbers_beside_a_table_with_more_rows_are_removed(side):
    """The rows of the table are numbered as well, further in."""

    def number(value: int, y: float, further_in: float = 0.0) -> bytes:
        if side == "left":
            return _number(value, y, right=_NUMBER_RIGHT + further_in)
        return _bt(str(value), 560.0 - further_in, y)

    page = b"".join(
        number(index + 1, 700.0 - 25.0 * index)
        + _bt(f"Line {index} of the text.", 120.0, 700.0 - 25.0 * index)
        for index in range(10)
    )
    page += b"".join(
        number(index + 1, 440.0 - 14.0 * index, 45.0)
        + _bt("0.52  0.48  0.61", 120.0, 440.0 - 14.0 * index)
        for index in range(15)
    )

    lines, table = _fill(_pdf(page, pages=2), [_region(712.0, 465.0), _region(452.0, 230.0)])

    assert lines.splitlines() == [f"Line {index} of the text." for index in range(10)]
    assert "15" in table


def test_the_page_numbers_of_a_table_of_contents_in_a_numbered_manuscript_stay():
    contents = _numbered_lines() + b"".join(
        _bt(str(20 + index), 560.0, 700.0 - 25.0 * index) for index in range(12)
    )

    (text,) = _fill(_pdf(contents, extra_pages=(_numbered_lines(),) * 2), [_region(712.0, 400.0)])

    assert text.splitlines()[0].startswith("Line 0 of the text.")
    assert "20" in text
    assert "31" in text


def test_numbers_on_the_outer_side_of_facing_pages_are_removed():
    left = _numbered_lines()
    right = b"".join(
        _bt(f"Line {index} of the text.", _TEXT_LEFT, 700.0 - 25.0 * index)
        + _bt(str(index + 1), 560.0, 700.0 - 25.0 * index)
        for index in range(12)
    )

    (text,) = _fill(_pdf(right, extra_pages=(left, right, left)), [_region(712.0, 400.0)])

    assert text.splitlines() == [f"Line {index} of the text." for index in range(12)]


def test_bare_numbered_reference_list_keeps_its_numbers():
    """One number per two-line entry: the continuation line sits between the numbers."""
    content = b""
    for entry in range(10):
        y = 700.0 - 24.0 * entry
        content += _number(entry + 1, y, size=10.0)
        content += _bt(
            f"Author{entry} A. Title of work {entry} in a journal,", _TEXT_LEFT, y, size=10.0
        )
        content += _bt("J Example 1, 1-9 (2020).", _TEXT_LEFT, y - 12.0, size=10.0)

    (text,) = _fill(_pdf(content, pages=2), [_region(712.0, 450.0)])

    assert "3 Author2 A." in text
    assert "10 Author9 A." in text


def test_numbers_touching_their_text_are_kept():
    content = b""
    for index in range(12):
        y = 700.0 - 25.0 * index
        content += _number(index + 1, y) + _bt(f"Item {index} of a list.", _NUMBER_RIGHT + 2.0, y)

    (text,) = _fill(_pdf(content, pages=2), [_region(712.0, 420.0)])

    assert text.splitlines()[0].startswith("1")
    assert "12" in text


def test_short_column_is_kept():
    content = b""
    for index in range(7):
        y = 700.0 - 25.0 * index
        content += _number(index + 1, y) + _bt(f"Line {index} of a short page.", _TEXT_LEFT, y)

    (text,) = _fill(_pdf(content, pages=2), [_region(712.0, 530.0)])

    assert text.splitlines()[0].startswith("1")


def test_restarting_table_row_numbers_are_kept():
    """A table's first column repeats 2-6 for each block: not a line count."""
    content = b""
    values = [2, 3, 4, 5, 6] * 3
    for index, value in enumerate(values):
        y = 700.0 - 14.0 * index
        content += _number(value, y, size=10.0) + _bt("0.52  0.48  0.61", _TEXT_LEFT, y, size=10.0)

    (text,) = _fill(_pdf(content, pages=2), [_region(712.0, 480.0)])

    assert text.splitlines()[0].startswith("2")


def test_table_ids_with_a_prefix_further_out_are_kept():
    """Sample ids "ID-99", "ID-100", ... drawn as a prefix and a number: a table column."""
    content = b""
    for index in range(12):
        y = 700.0 - 19.0 * index
        content += _bt("ID-", 30.0, y, size=10.0) + _number(99 + index, y, size=10.0)
        content += _bt("3060.5  2446.5  6048.5", _TEXT_LEFT, y, size=10.0)

    (text,) = _fill(_pdf(content, pages=2), [_region(712.0, 480.0, left=20.0)])

    assert text.splitlines()[0].startswith("ID-99")
    assert "ID-110" in text


def test_numbered_column_on_a_single_page_is_kept():
    """A manuscript numbers page after page; one numbered page is a table or list."""
    content = b""
    for index in range(12):
        y = 700.0 - 25.0 * index
        content += _number(index + 1, y) + _bt(f"Row {index} of a numbered table.", _TEXT_LEFT, y)

    (text,) = _fill(_pdf(content), [_region(712.0, 420.0)])

    assert text.splitlines()[0].startswith("1")
    assert "12" in text


def test_numbered_table_on_two_pages_of_a_longer_paper_is_kept():
    """Items 1-12 on two pages of a six-page paper: a questionnaire, not line numbers."""
    content = b""
    for index in range(12):
        y = 700.0 - 25.0 * index
        content += _number(index + 1, y) + _bt(f"Item {index} of the questionnaire.", _TEXT_LEFT, y)
    prose = b"".join(
        _bt("Body text of an unnumbered page.", _TEXT_LEFT, 700.0 - 14.0 * i) for i in range(20)
    )

    (text,) = _fill(_pdf(content, pages=2, extra_pages=(prose,) * 4), [_region(712.0, 420.0)])

    assert text.splitlines()[0].startswith("1")
    assert "12" in text


def test_furniture_failure_falls_back_to_the_plain_text_layer(monkeypatch):
    def broken(page):
        raise RuntimeError("furniture pass failed")

    monkeypatch.setattr(native_text, "strip_furniture_objects", broken)

    (text,) = _fill(_reference_page(), [_region(687.0, 440.0, "reference_content")])

    assert "transcriptome atlas" in text


def test_document_scan_skips_pages_that_fail_to_load():
    class _BrokenDocument:
        def __len__(self) -> int:
            return 3

        def __getitem__(self, index: int):
            raise RuntimeError("page failed to load")

    assert native_text._line_number_columns(_BrokenDocument()) == []


def _lines(*values: int, right: float = _NUMBER_RIGHT) -> bytes:
    """Lines of text with *values* for their numbers, from the top of the page down."""
    return b"".join(
        _number(value, 700.0 - 20.0 * n, right=right)
        + _bt(f"Text of line {value}.", _TEXT_LEFT, 700.0 - 20.0 * n)
        for n, value in enumerate(values)
    )


def _removed(*pages: bytes) -> list[list[int]]:
    """The line numbers that the strip removes from each of the *pages*."""
    pdf = pypdfium2.PdfDocument(_pdf(pages[0], extra_pages=pages[1:]))
    removed = []
    for page in pdf:
        furniture: list = []
        _, count = strip_furniture_objects(page, furniture=furniture)
        removed.append([int(text) for kind, _, text in furniture if kind == "line_number"])
        assert count == len(removed[-1])
    return removed


_NO_NUMBERS = _bt("A page without line numbers.", _TEXT_LEFT, 700.0)


@pytest.mark.parametrize(
    "pages",
    [
        pytest.param([(1, 3), (4, 23), (24, 43)], id="the title page"),
        pytest.param([(1, 20), (21, 24), (25, 44)], id="the page of a figure"),
        pytest.param([(1, 20), (21, 21), (22, 22), (23, 42)], id="figures one after another"),
        pytest.param([(1, 20), (21, 40), (41, 43)], id="the last page"),
        pytest.param([(1, 20), (21, 40), (41, 43), (44, 44)], id="the last two"),
        pytest.param([(1, 1), None, (2, 3), (4, 23), (24, 43)], id="a page without any between"),
        pytest.param([(1, 20), (1, 5), (1, 20), (1, 1)], id="counted on each page"),
    ],
)
def test_the_few_line_numbers_of_a_short_page_are_removed(pages):
    numbers = [list(range(page[0], page[1] + 1)) if page else [] for page in pages]

    assert _removed(*(_lines(*page) if page else _NO_NUMBERS for page in numbers)) == numbers


def _rows_of_a_table(first: int, last: int) -> bytes:
    """A numbered row beside each number, where the text of the other pages begins."""
    return b"".join(
        _number(value, 700.0 - 14.0 * n, right=90.0, size=10.0)
        + _bt("0.52  0.48  0.61", 120.0, 700.0 - 14.0 * n, size=10.0)
        for n, value in enumerate(range(first, last + 1))
    )


def test_a_manuscript_with_a_long_supplement_without_numbers_loses_them():
    front = [_lines(*range(first, first + 20)) for first in (1, 21, 41, 61)]
    numbers = [list(range(first, first + 20)) for first in (1, 21, 41, 61)]

    assert _removed(*front, *[_NO_NUMBERS] * 12) == numbers + [[]] * 12
    # Behind a title page without numbers, with a page of three lines among them.
    pages = [_NO_NUMBERS, *front, _lines(81, 82, 83), _lines(*range(84, 104))]
    assert _removed(*pages, *[_NO_NUMBERS] * 12)[1:7] == [
        *numbers,
        [81, 82, 83],
        list(range(84, 104)),
    ]
    # The rows of a table in the supplement keep their numbers.
    rows = [_rows_of_a_table(first, first + 19) for first in (1, 21)]
    assert _removed(*front, *[_NO_NUMBERS] * 10, *rows) == numbers + [[]] * 12


@pytest.mark.parametrize(
    ("before", "firsts"),
    [
        pytest.param(0, (1, 21, 41), id="only three pages"),
        pytest.param(3, (1, 21, 41, 61, 81), id="further back"),
        pytest.param(0, (1, 1, 1, 1, 1), id="anew on every page"),
        pytest.param(0, (1, 21, 60, 80, 120), id="with gaps"),
    ],
)
def test_numbered_rows_on_a_few_pages_of_a_long_document_stay(before, firsts):
    rows = [_lines(*range(first, first + 20)) for first in firsts]

    removed = _removed(*[_NO_NUMBERS] * before, *rows, *[_NO_NUMBERS] * 12)
    assert removed == [[]] * (before + len(rows) + 12)


def test_every_fifth_number_of_a_short_page_is_removed():
    assert _removed(
        _lines(*range(5, 55, 5)), _lines(55, 60), _lines(*range(65, 115, 5)), _lines(115)
    ) == [list(range(5, 55, 5)), [55, 60], list(range(65, 115, 5)), [115]]


def test_a_number_joined_to_its_line_leaves_the_others_to_go():
    joined = _lines(21, 22) + _bt("23 Text.", 40.0, 640.0) + _number(24, 620.0)

    assert _removed(_lines(*range(1, 21)), joined, _lines(*range(25, 45)))[1] == [21, 22, 24]


@pytest.mark.parametrize(
    "page",
    [
        pytest.param(_lines(1, 2, 3, 4, 5), id="rows of a table"),
        pytest.param(_lines(2020, 2021, 2022), id="years"),
        pytest.param(_lines(21, 22, 23, right=90.0), id="further in than the line numbers"),
        pytest.param(_lines(30), id="the number of the page"),
    ],
)
def test_other_numbers_on_a_page_of_a_numbered_manuscript_stay(page):
    assert _removed(_lines(*range(1, 21)), page, _lines(*range(21, 41)))[1] == []


def test_the_rows_of_a_table_under_a_few_numbered_lines_stay():
    rows = b"".join(
        _number(n + 1, 600.0 - 14.0 * n, right=90.0, size=10.0)
        + _bt("0.52  0.48  0.61", 120.0, 600.0 - 14.0 * n, size=10.0)
        for n in range(12)
    )

    assert _removed(_lines(*range(1, 21)), _lines(21, 22) + rows, _lines(*range(23, 43))) == [
        list(range(1, 21)),
        [21, 22],
        list(range(23, 43)),
    ]


def test_a_note_among_the_few_line_numbers_keeps_its_mark():
    page = _lines(21, 22) + _number(7, 650.0) + _bt("A note.", _TEXT_LEFT, 650.0)

    assert _removed(_lines(*range(1, 21)), page, _lines(*range(23, 43)))[1] == [21, 22]


def test_numbers_that_grow_a_digit_further_in_are_removed():
    """Set flush left, "1000" ends further in than "999": two columns by their right edge."""

    def flush_left(first: int, last: int) -> bytes:
        numbers = range(first, last + 1)
        return b"".join(
            _bt(str(value), 30.0, 700.0 - 20.0 * n) + _bt("Text.", 90.0, 700.0 - 20.0 * n)
            for n, value in enumerate(numbers)
        )

    pages = [(970, 989), (990, 1009), (1010, 1029)]
    assert _removed(*(flush_left(*page) for page in pages)) == [
        list(range(first, last + 1)) for first, last in pages
    ]
    # Under the numbered lines a table can go on with other numbers.
    pages = [(970, 989), (990, 1003), (1004, 1023)]
    rows = _bt("1007", 30.0, 300.0) + _bt("12", 30.0, 280.0)
    first, second, third = (flush_left(*page) for page in pages)
    assert _removed(first, second + rows, third)[1] == list(range(990, 1004))


def test_a_cover_page_with_wider_margins_loses_its_numbers():
    numbers = list(range(1, 21))

    further_out = _lines(*numbers, right=40.0)
    assert _removed(further_out, *[_lines(*numbers)] * 3) == [numbers] * 4
    further_in = _lines(*numbers, right=66.0)
    assert _removed(further_in, *[_lines(*numbers)] * 3)[0] == []


def test_a_paper_without_line_numbers_costs_a_look_at_four_pages(monkeypatch):
    calls = []
    find = native_text._find_furniture
    monkeypatch.setattr(
        native_text, "_find_furniture", lambda *a, **k: calls.append(1) or find(*a, **k)
    )
    pages = [_bt("Text of a page.", _TEXT_LEFT, 700.0) + _number(n, 40.0) for n in range(1, 41)]

    assert _removed(*pages) == [[]] * 40
    assert len(calls) == 40 + 4
