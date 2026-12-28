"""A table's label that stands apart from its title or its table still names them."""

from __future__ import annotations

import time

import pytest

from bibr.structure.pdf_parser import PDFParser

_ROWS = "| Trait | n |\n|---|---|\n| Age | 12 |"


def _region(index, label, content="", bbox=None):
    return {"index": index, "label": label, "content": content, "bbox_2d": bbox}


def _captions(*page):
    contents = PDFParser([list(page)]).parse()
    return [(table.label, table.caption) for table in contents.tables]


def test_a_label_in_the_middle_of_the_page_is_read_before_the_title_and_the_narrow_table():
    assert _captions(
        _region(0, "figure_title", "Patient characteristics.", [114, 120, 312, 136]),
        _region(1, "table", _ROWS, [112, 141, 397, 820]),
        _region(2, "figure_title", "Table 1.", [472, 91, 527, 106]),
    ) == [("1", "Table 1. Patient characteristics.")]


def test_a_label_that_is_listed_after_the_title_is_read_before_it():
    assert _captions(
        _region(0, "figure_title", "Patient characteristics.", [114, 120, 312, 136]),
        _region(1, "figure_title", "Table 1.", [472, 91, 527, 106]),
        _region(2, "table", _ROWS, [112, 141, 397, 820]),
    ) == [("1", "Table 1. Patient characteristics.")]


@pytest.mark.parametrize("low", [700, 780])
def test_a_label_and_a_title_printed_up_the_page_belong_together(low):
    # However far apart they stand along the lines.
    assert _captions(
        _region(0, "table", _ROWS, [160, 420, 260, 855]),
        _region(1, "figure_title", "Data points log", [126, low, 143, 855]),
        _region(2, "figure_title", "TABLE 2.", [92, 470, 109, 535]),
    ) == [("2", "TABLE 2. Data points log")]


def test_the_label_of_the_next_table_stays_where_it_is():
    assert _captions(
        _region(0, "figure_title", "Table 1. Patient characteristics.", [112, 91, 700, 106]),
        _region(1, "table", _ROWS, [112, 141, 397, 420]),
        _region(2, "figure_title", "Table 2.", [472, 440, 527, 455]),
        _region(3, "figure_title", "Outcomes after one year.", [114, 460, 312, 476]),
        _region(4, "table", _ROWS, [112, 480, 397, 820]),
    ) == [
        ("1", "Table 1. Patient characteristics."),
        ("2", "Table 2. Outcomes after one year."),
    ]


@pytest.mark.parametrize(
    ("own", "second"),
    [
        (["text", "Table 2. Outcomes after one year."], ("2", "Table 2. Outcomes after one year.")),
        (None, (None, None)),
    ],
)
def test_a_wide_table_under_the_nearest_one_is_not_the_labels(own, second):
    wide = [_region(4, "table", _ROWS, [112, 480, 890, 820])]
    if own:
        wide.insert(0, _region(3, *own, [112, 450, 890, 470]))
    assert _captions(
        _region(0, "figure_title", "Table 1.", [472, 91, 527, 106]),
        _region(1, "figure_title", "Patient characteristics.", [114, 120, 312, 136]),
        _region(2, "table", _ROWS, [112, 141, 397, 420]),
        *wide,
    ) == [("1", "Table 1. Patient characteristics."), second]


def test_other_text_between_a_label_and_its_title_does_not_part_them():
    assert _captions(
        _region(0, "figure_title", "Table 2", [89, 442, 108, 486]),
        _region(1, "figure_title", "Results for the outcomes", [110, 495, 129, 858]),
        _region(2, "figure_title", "Scores from the first year", [149, 650, 167, 855]),
        _region(3, "table", _ROWS, [148, 169, 391, 856]),
    ) == [("2", "Table 2 Results for the outcomes")]


def test_the_second_table_of_a_page_can_have_its_label_last():
    assert _captions(
        _region(0, "figure_title", "Table 1. Patient characteristics.", [112, 91, 700, 106]),
        _region(1, "table", _ROWS, [112, 121, 397, 400]),
        _region(2, "figure_title", "Outcomes after one year.", [114, 460, 312, 476]),
        _region(3, "table", _ROWS, [112, 480, 397, 820]),
        _region(4, "figure_title", "Table 2.", [472, 440, 527, 455]),
    ) == [
        ("1", "Table 1. Patient characteristics."),
        ("2", "Table 2. Outcomes after one year."),
    ]


def test_a_label_that_a_table_above_it_has_no_part_in():
    assert _captions(
        _region(0, "table", _ROWS, [112, 121, 397, 400]),
        _region(1, "figure_title", "Table 2.", [112, 440, 170, 455]),
        _region(2, "figure_title", "Outcomes after one year.", [112, 460, 312, 476]),
        _region(3, "table", _ROWS, [112, 480, 397, 820]),
    ) == [(None, None), ("2", "Table 2. Outcomes after one year.")]


def test_a_low_table_above_a_label_is_nearer_but_not_its_table():
    assert _captions(
        _region(0, "table", _ROWS, [112, 390, 397, 420]),
        _region(1, "figure_title", "Table 2.", [112, 440, 170, 455]),
        _region(2, "figure_title", "Outcomes after one year.", [112, 460, 312, 520]),
        _region(3, "table", _ROWS, [112, 530, 397, 820]),
    ) == [(None, None), ("2", "Table 2. Outcomes after one year.")]


def test_a_table_half_a_page_below_a_label_is_not_its_table():
    assert _captions(
        _region(0, "table", _ROWS, [112, 500, 397, 820]),
        _region(1, "figure_title", "Table 2.", [472, 91, 527, 106]),
    ) == [(None, None)]


@pytest.mark.parametrize(
    "other",
    [
        # The caption of a figure over the label, a row title in the table, another column.
        [112, 60, 397, 76],
        [120, 300, 300, 316],
        [520, 120, 900, 136],
    ],
)
def test_other_captions_around_the_label_are_no_title(other):
    contents = PDFParser(
        [
            [
                _region(0, "figure_title", "Growth of the reeds over nine years.", other),
                _region(1, "table", _ROWS, [112, 141, 397, 820]),
                _region(2, "figure_title", "Table 1.", [230, 91, 290, 106]),
            ]
        ]
    ).parse()

    assert [table.caption for table in contents.tables] == ["Table 1."]


def test_a_label_belongs_to_the_table_right_below_it():
    assert _captions(
        _region(0, "table", _ROWS, [80, 118, 470, 820]),
        _region(1, "figure_title", "Table 2.", [510, 91, 570, 106]),
        _region(2, "figure_title", "Outcomes after one year.", [510, 108, 900, 119]),
        _region(3, "table", _ROWS, [510, 121, 920, 820]),
    ) == [(None, None), ("2", "Table 2. Outcomes after one year.")]


@pytest.mark.parametrize(
    "own",
    [
        [("Table 2. Outcomes.", [112, 120, 397, 136])],
        [("Table 2.", [112, 101, 180, 117]), ("Outcomes.", [112, 120, 397, 136])],
    ],
)
def test_a_label_over_a_table_with_a_label_of_its_own_stays_where_it_is(own):
    regions = [_region(n, "figure_title", *caption) for n, caption in enumerate(own)]

    assert _captions(
        *regions,
        _region(8, "table", _ROWS, [112, 141, 397, 820]),
        _region(9, "figure_title", "Table 3.", [472, 91, 527, 106]),
    ) == [("2", "Table 2. Outcomes.")]


@pytest.mark.parametrize(
    ("label", "caption"),
    [
        ("TABLE 1 |", "TABLE 1 | Patient characteristics."),
        ("Table:", "Table: Patient characteristics."),
    ],
)
def test_a_label_that_ends_with_a_bar_or_has_no_number_goes_with_its_title(label, caption):
    (found,) = _captions(
        _region(0, "figure_title", label, [112, 91, 170, 106]),
        _region(1, "figure_title", "Patient characteristics.", [112, 120, 312, 136]),
        _region(2, "table", _ROWS, [112, 141, 397, 820]),
    )

    assert found[1] == caption


@pytest.mark.parametrize("words", ["Table 3 | Patient characteristics.", "Table 3. Traits"])
def test_a_caption_that_was_boxed_as_a_page_head_names_the_table_under_it(words):
    assert _captions(
        _region(0, "header", words, [73, 40, 866, 55]),
        _region(1, "table", _ROWS, [73, 60, 919, 500]),
    ) == [("3", words)]


@pytest.mark.parametrize(
    ("words", "table"),
    [
        # An unlabelled continuation marker, a head that mentions a table in prose,
        # and a head over no table.
        ("(Continued)", [73, 60, 919, 500]),
        ("Table 3 of the report on traits", [73, 60, 919, 500]),
        ("Table 3 | Patient characteristics.", [73, 10, 919, 30]),
        ("Table 3 | Patient characteristics.", [880, 60, 980, 500]),
    ],
)
def test_other_page_heads_are_no_captions(words, table):
    contents = PDFParser(
        [[_region(0, "header", words, [73, 40, 866, 55]), _region(1, "table", _ROWS, table)]]
    ).parse()

    assert [table.caption for table in contents.tables] == [None]
    assert contents.detected_headers == [words]


def test_a_page_head_that_names_a_table_on_every_page_is_no_caption():
    head = "Table 3 | Patient characteristics."
    page = [
        _region(0, "header", head, [73, 40, 866, 55]),
        _region(1, "table", _ROWS, [73, 60, 919, 500]),
        _region(2, "text", "The herons were counted from a boat.", [73, 520, 919, 560]),
    ]

    contents = PDFParser([page] * 3).parse()

    assert not any(table.caption for table in contents.tables)
    assert contents.detected_headers == [head] * 3


_TEXT = [73, 100, 919, 500]


def _figures_under(head, box, *labels):
    pages = [
        [_region(0, label, head, box), _region(1, "image", "", [73, 60, 919, 500])]
        for label in labels
    ]
    contents = PDFParser(pages).parse()
    return [figure.caption for figure in contents.figures], contents.detected_headers


@pytest.mark.parametrize(
    "head", ["Butt et al. Preservation fluids", "It is made available\nunder a CC-BY license."]
)
def test_a_page_head_that_was_taken_for_a_caption_is_none(head):
    captions, heads = _figures_under(head, [88, 34, 359, 47], "header", "header", "figure_title")

    assert not any(captions)
    assert heads == [head] * 3


def test_a_page_head_that_was_taken_for_text_does_not_stand_in_a_sentence():
    head, box = "Reed et al.", [88, 34, 359, 47]
    pages = [
        [_region(0, "header", head, box), _region(1, "text", f"We saw {n} herons.", _TEXT)]
        for n in ("two", "nine")
    ]
    pages.append([_region(0, "header", head, box), _region(1, "text", "They were seen", _TEXT)])
    pages.append([_region(0, "text", head, box), _region(1, "text", "from a boat.", _TEXT)])

    parser = PDFParser(pages)
    parser.parse()

    assert "They were seen from a boat." in [entry.text for entry in parser.assembler.entries]


def test_a_section_heading_in_the_place_of_a_page_head_stays():
    box = [88, 34, 359, 47]
    pages = [
        [_region(0, "text", "Discussion", box), _region(1, "text", "The herons stay.", _TEXT)],
        *(
            [_region(0, "header", "Discussion", box), _region(1, "text", words, _TEXT)]
            for words in ("They like ponds.", "They like fish.")
        ),
    ]
    contents = PDFParser(pages).parse()

    assert "Discussion" in [section.header for section in contents.sections]


def test_a_long_page_head_is_read_quickly():
    page = [
        _region(0, "header", "Table 1" + " " * 3000 + ": x", [73, 40, 866, 55]),
        _region(1, "table", _ROWS, [73, 60, 919, 500]),
    ]
    start = time.perf_counter()
    PDFParser([page]).parse()
    assert time.perf_counter() - start < 10


def test_a_caption_in_the_place_of_one_other_page_head_stays():
    head = "Butt et al. Preservation fluids"

    captions, _ = _figures_under(head, [88, 34, 359, 47], "header", "figure_title")

    assert captions[-1] == head


@pytest.mark.parametrize(
    ("words", "box"),
    [
        ("Butt et al. Preservation fluids", [500, 34, 771, 47]),
        ("Butt et al. Preservation fluids\nand what they cost.", [88, 34, 359, 47]),
    ],
)
def test_a_caption_that_is_not_quite_a_page_head_stays(words, box):
    head = _region(0, "header", "Butt et al. Preservation fluids", [88, 34, 359, 47])
    image = _region(1, "image", "", [73, 60, 919, 500])

    contents = PDFParser(
        [[head, image], [head, image], [_region(0, "figure_title", words, box), image]]
    ).parse()

    assert contents.figures[-1].caption.split() == words.split()


def test_the_same_caption_on_three_pages_stays():
    head = "Figure 3. Continued."

    captions, _ = _figures_under(head, [88, 34, 359, 47], *["figure_title"] * 3)

    assert captions == [head] * 3
