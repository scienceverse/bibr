"""Captions that only a page break parts from their table or figure."""

from __future__ import annotations

import pytest

from bibr.structure.pdf_parser import PDFParser

_TABLE = "| Test | Result |\n|---|---|\n| Bartlett | .001 |"
_NAMES = "<table><tr><td>Test</td><td>Std.</td><td>error</td></tr></table>"
_PROSE = "The intervention reduced the primary outcome in every subgroup that was analysed."
_TOP = [110, 90, 880, 400]
_FOOT = [110, 830, 880, 850]


def _page(*regions):
    """Regions as (label, text, box), from the top of the page to its foot."""
    return [
        {"index": i, "label": label, "content": text, "bbox_2d": box}
        for i, (label, text, box) in enumerate(regions)
    ]


def _text(top=100, text=_PROSE):
    return ("text", text, [110, top, 880, top + 60])


def _parse(*pages):
    """Labels and captions of the tables and figures, and the other text of the paper."""
    parser = PDFParser(list(pages))
    contents = parser.parse()
    floats = [(item.label, item.caption) for item in (*contents.tables, *contents.figures)]
    return floats, [entry.text for entry in parser.assembler.entries]


@pytest.mark.parametrize(
    ("kind", "caption", "label"),
    [
        ("table", "Table 3. Means of both groups", "3"),
        ("table", "Table 3 Means of both groups", "3"),
        ("table", "Supplementary Table 3. Means of both groups", "S3"),
        ("chart", "Figure 3. Means of both groups", "3"),
        ("image", "Figure 3 Means of both groups", "3"),
    ],
)
@pytest.mark.parametrize("name", ["text", "figure_title", "footnote", "paragraph_title"])
def test_a_caption_at_the_foot_of_the_page_before(kind, caption, label, name):
    floats, text = _parse(
        _page(_text(), (name, caption, _FOOT)),
        _page((kind, _TABLE if kind == "table" else "", _TOP), _text(500)),
    )

    assert floats == [(label, caption)]
    assert text == [_PROSE, _PROSE]


@pytest.mark.parametrize("name", ["text", "figure_title", "header"])
def test_a_figure_caption_on_top_of_the_next_page(name):
    caption = "Figure 3. Means of both groups. Bars show standard errors."

    floats, text = _parse(
        _page(_text(), ("chart", "", [110, 300, 880, 900])),
        _page((name, caption, [110, 80, 880, 120]), _text(200)),
    )

    assert floats == [("3", caption)]
    assert text == [_PROSE, _PROSE]


@pytest.mark.parametrize(
    ("foot", "top", "caption"),
    [
        (
            [("paragraph_title", "Table 5", [110, 800, 180, 818])],
            [("text", "Distance scores of both groups", [110, 84, 600, 102])],
            "Table 5\nDistance scores of both groups",
        ),
        (
            [
                ("paragraph_title", "Table 5", [110, 800, 180, 818]),
                ("text", "Distance scores of both groups", [110, 845, 600, 863]),
            ],
            [],
            "Table 5\nDistance scores of both groups",
        ),
        (
            [("text", "Table 5", [110, 800, 180, 818])],
            [("header", "Distance scores of both groups", [110, 84, 600, 102])],
            "Table 5\nDistance scores of both groups",
        ),
        (
            [
                ("text", "Table 5", [110, 800, 180, 818]),
                ("text", "Distance scores of the groups that were asked", [110, 845, 880, 863]),
            ],
            [("text", "again after a year", [110, 84, 300, 102])],
            "Table 5\nDistance scores of the groups that were asked\nagain after a year",
        ),
    ],
    ids=["on the next page", "at the foot", "taken for a head", "on both pages"],
)
def test_the_title_of_a_label_on_a_line_of_its_own(foot, top, caption):
    floats, text = _parse(
        _page(_text(), *foot), _page(*top, ("table", _TABLE, [110, 115, 880, 400]), _text(500))
    )

    assert floats == [("5", caption)]
    assert text == [_PROSE, _PROSE]


def test_a_running_title_is_not_the_title_of_a_table():
    head = [("header", f"{page} MEANS OF BOTH GROUPS", [110, 40, 500, 58]) for page in (1, 2)]

    floats, _text_rows = _parse(
        _page(head[0], _text(), ("text", "Table 5", _FOOT)),
        _page(head[1], ("table", _TABLE, _TOP), _text(500)),
    )

    assert floats == [("5", "Table 5")]


def test_what_the_margins_print_is_not_between_the_two():
    number, head = ("number", "12", [480, 940, 520, 955]), "MEANS OF BOTH GROUPS"
    note = ("footnote", "1 We thank all schools.", [110, 880, 600, 900])
    pages = [_page(("header", head, [110, 40, 500, 58]), _text()) for _ in range(3)]
    pages[0] = _page(
        ("header", head, [110, 40, 500, 58]),
        _text(),
        ("text", "Table 1. Means", _FOOT),
        note,
        number,
    )
    pages[1] = _page(("header", head, [110, 40, 500, 58]), ("table", _TABLE, _TOP), _text(500))

    floats, _text_rows = _parse(*pages)

    assert floats == [("1", "Table 1. Means")]


def test_the_note_under_a_figure_goes_on_with_its_title():
    title, note = "Figure 4\nScores by age", "Note. Bars show standard errors."
    floats, _text_rows = _parse(
        _page(
            _text(),
            ("paragraph_title", "Figure 4", [110, 800, 200, 818]),
            ("text", "Scores by age", [110, 845, 500, 863]),
        ),
        _page(("chart", "", _TOP), ("figure_title", note, [110, 410, 880, 430]), _text(500)),
    )

    assert floats == [("4", f"{title}\n{note}")]


def test_a_paragraph_taken_for_the_caption_goes_back_to_the_text():
    caption = "Figure 4. Scores by age"
    floats, text = _parse(
        _page(_text(), ("text", caption, _FOOT)),
        _page(("chart", "", _TOP), ("figure_title", _PROSE, [110, 420, 880, 480])),
    )

    assert floats == [("4", caption)]
    assert text == [_PROSE, _PROSE]


def test_all_panels_of_the_figure_on_the_next_page_are_one_figure():
    panels = [
        ("chart", "", [110, 90, 480, 300]),
        ("chart", "", [500, 90, 880, 300]),
        ("chart", "", [110, 310, 480, 520]),
    ]
    floats, _text_rows = _parse(
        _page(_text(), ("text", "Figure 4. Scores by age", _FOOT)), _page(*panels, _text(600))
    )

    assert floats == [("4", "Figure 4. Scores by age")]


def test_the_names_of_the_table_can_stand_under_its_caption():
    """The row is too short for the table, so the caption finds no table on its page."""
    floats, _text_rows = _parse(
        _page(
            _text(),
            ("text", "Table 2. Means", [110, 800, 500, 818]),
            ("table", _NAMES, [110, 830, 880, 850]),
        ),
        _page(("table", _TABLE, _TOP), _text(500)),
    )

    assert floats == [("2", "Table 2. Means")]


def _figure(number, top, over):
    """A figure and its caption, over it or under it."""
    caption = ("figure_title", f"Figure {number}. Scores in year {number}", None)
    box = [110, top + 30, 880, top + 200] if over else [110, top, 880, top + 170]
    line = [110, top, 600, top + 20] if over else [110, top + 180, 600, top + 200]
    parts = [("chart", "", box), (*caption[:2], line)]
    return parts[::-1] if over else parts


def test_a_label_at_the_foot_leaves_the_figure_above_it():
    """Each figure of this paper stands under its caption, also the one on the next page."""
    floats, _text_rows = _parse(
        _page(*_figure(1, 90, over=True), *_figure(2, 400, over=True)),
        _page(_text(), ("text", "Figure 3. Scores in year 3", _FOOT)),
        _page(("chart", "", _TOP), _text(420), ("text", "Figure 4. Scores in year 4", _FOOT)),
        _page(("chart", "", _TOP), _text(500)),
    )

    assert floats == [(str(n), f"Figure {n}. Scores in year {n}") for n in range(1, 5)]


def test_a_caption_on_top_leaves_the_figure_under_it():
    """Each figure of this paper stands over its caption, also the one at the foot."""
    floats, _text_rows = _parse(
        _page(*_figure(1, 90, over=False), *_figure(2, 400, over=False)),
        _page(_text(), ("chart", "", [110, 300, 880, 900])),
        _page(
            ("figure_title", "Figure 3. Scores in year 3", [110, 80, 600, 100]),
            _text(140),
            *_figure(4, 230, over=False),
        ),
    )

    assert floats == [(str(n), f"Figure {n}. Scores in year {n}") for n in range(1, 5)]


@pytest.mark.parametrize("over", [False, True])
def test_a_caption_on_top_with_a_figure_right_below_it_follows_the_papers_habit(over):
    """The two figures before show whether "Figure 3" names the figure over it or under it."""
    floats, _text_rows = _parse(
        _page(*_figure(1, 90, over=over), *_figure(2, 400, over=over)),
        _page(_text(), ("chart", "", [110, 300, 880, 900])),
        _page(
            ("figure_title", "Figure 3. Scores in year 3", [110, 80, 600, 100]),
            ("chart", "", [110, 120, 880, 400]),
            *(
                []
                if over
                else [("figure_title", "Figure 4. Scores in year 4", [110, 410, 600, 430])]
            ),
            _text(500),
        ),
    )

    captions = [(str(n), f"Figure {n}. Scores in year {n}") for n in range(1, 5)]
    assert floats == ([*captions[:2], (None, None), captions[2]] if over else captions)


def test_a_caption_on_top_stays_with_the_figure_below_it_without_a_habit():
    caption = "Figure 1. Scores by age"

    floats, _text_rows = _parse(
        _page(_text(), ("chart", "", [110, 300, 880, 900])),
        _page(("figure_title", caption, [110, 80, 600, 100]), ("chart", "", [110, 120, 880, 400])),
    )

    assert floats == [(None, None), ("1", caption)]


def _figures_over_which_captions_stand(*last):
    """A paper that prints two captions over their figures, and a third on top of a page."""
    return _parse(
        _page(*_figure(1, 90, over=True), *_figure(2, 400, over=True)),
        _page(_text(), ("chart", "", [110, 300, 880, 900])),
        _page(("figure_title", "Figure 3. Scores in year 3", [110, 80, 600, 100]), *last),
    )[0]


def test_what_the_paper_does_elsewhere_counts_only_where_there_is_a_choice():
    """A supplement can print its captions under the figures, the paper itself over them."""
    captions = [(str(n), f"Figure {n}. Scores in year {n}") for n in range(1, 4)]

    assert _figures_over_which_captions_stand(_text(140)) == captions


def test_a_caption_that_could_belong_to_a_figure_below_it_is_not_joined():
    floats = _figures_over_which_captions_stand(
        _text(140), ("paragraph_title", "Discussion", [110, 220, 300, 240]), ("chart", "", _LOW)
    )

    assert floats[2:] == [(None, None), (None, None)]


_LOW = [110, 300, 880, 600]
_CAPTION = ("text", "Figure 3. Scores by age", _FOOT)
_CHART = ("chart", "", _TOP)


def test_the_last_panel_can_be_taken_for_a_table():
    caption = "Figure 3. Scores by age"
    floats, _text_rows = _parse(
        _page(_text(), ("chart", "", [110, 300, 880, 600]), ("table", "", [110, 620, 880, 900])),
        _page(("text", caption, [110, 80, 880, 100]), _text(200)),
    )

    assert floats == [("3", caption)]


def test_the_name_of_the_first_panel_can_stand_under_the_title():
    label, title, panel = "Figure 3", "Scores of the groups by age", "(a) Reading"
    foot = [
        ("paragraph_title", label, [110, 800, 200, 818]),
        ("text", title, [110, 835, 600, 853]),
        ("text", panel, [110, 870, 300, 888]),
    ]

    floats, text = _parse(_page(_text(), *foot), _page(_CHART, _text(500)))

    assert floats == [("3", f"{label}\n{title}\n{panel}")]
    assert text == [_PROSE, _PROSE]


@pytest.mark.parametrize(
    "pages",
    [
        [_page(_text(), _CAPTION), _page(_text(80), ("chart", "", [110, 160, 880, 400]))],
        [_page(_text(), _CAPTION, _text(870)), _page(_CHART, _text(500))],
        [_page(_text(), _CAPTION), _page(_text()), _page(_CHART)],
        [_page(_text(), _CAPTION), _page(("table", _TABLE, _TOP), _text(500))],
        [_page(_text(), ("text", "Figure 3 shows the scores by age.", _FOOT)), _page(_CHART)],
        [
            _page(_text(), ("text", "Figure 2. Sites", [110, 790, 880, 810]), _CAPTION),
            _page(_CHART, _text(500)),
        ],
        [
            _page(
                _text(),
                ("text", "Figure S2 Sites of the study", [110, 790, 880, 810]),
                ("text", "Figure S3 Means of both groups", _FOOT),
            ),
            _page(_CHART, _text(500)),
        ],
        [
            _page(_text(), ("text", "Table 3. Scores by age", _FOOT)),
            _page(_CHART, _text(500)),
        ],
        [
            _page(_text(), ("table", _TABLE, [110, 300, 880, 900])),
            _page(("text", "Table 3. Scores by age", [110, 80, 880, 100]), _text(200)),
        ],
    ],
    ids=[
        "text before the figure",
        "text after the caption",
        "a page between them",
        "a table on the next page",
        "a sentence about the figure",
        "a list of captions",
        "a list of captions taken for text",
        "the caption of a table before a figure",
        "a table over its caption",
    ],
)
def test_nothing_is_joined_that_may_not_belong_together(pages):
    floats, _text_rows = _parse(*pages)

    assert floats == [(None, None)]


def test_a_table_over_its_caption_in_a_paper_that_prints_them_so():
    caption = "Table 2. Scores by age"
    floats, _text_rows = _parse(
        _page(
            ("table", _TABLE, _TOP),
            ("figure_title", "Table 1. Scores by sex", [110, 410, 600, 430]),
            _text(500),
            ("table", _TABLE, [110, 600, 880, 900]),
        ),
        _page(("figure_title", caption, [110, 80, 880, 100]), _text(200)),
    )

    assert floats == [("1", "Table 1. Scores by sex"), ("2", caption)]


def test_a_continued_table_joins_its_first_page():
    more = "| Test | Result |\n|---|---|\n| Levene | .02 |"
    parser = PDFParser(
        [
            _page(
                ("figure_title", "Table 2. Tests", [110, 90, 600, 110]),
                ("table", _TABLE, [110, 120, 880, 700]),
                ("text", "Table 2 (continued)", _FOOT),
            ),
            _page(("table", more, _TOP), _text(500)),
        ]
    )

    [table] = parser.parse().tables

    assert (table.label, table.caption) == ("2", "Table 2. Tests")
    assert table.df["Test"].tolist() == ["Bartlett", "Levene"]


def test_a_figure_with_a_caption_keeps_it():
    floats, text = _parse(
        _page(_text(), ("text", "Figure 3. Scores by age", _FOOT)),
        _page(_CHART, ("figure_title", "Figure 4. Scores by sex", [110, 410, 600, 430])),
    )

    assert floats == [("4", "Figure 4. Scores by sex")]
    assert "Figure 3. Scores by age" in text


def test_the_text_after_a_label_under_a_figure_stays_text():
    """All that this paper prints under its figures is their label."""
    floats, text = _parse(
        _page(
            ("chart", "", [110, 90, 880, 700]),
            ("figure_title", "Figure 3", [110, 710, 200, 728]),
            _text(760),
        ),
        _page(_CHART, ("figure_title", "Figure 4", [110, 410, 200, 428]), _text(500)),
    )

    assert floats == [("3", "Figure 3"), ("4", "Figure 4")]
    assert text == [_PROSE, _PROSE]


_LABEL_AND_TITLE = [
    ("vision_footnote", "FIGURE 4", [110, 710, 180, 722]),
    ("figure_title", "Scores by age. Bars show standard errors.", [110, 726, 880, 760]),
]


def test_a_label_with_its_title_takes_no_text_of_the_next_page():
    """The figure above the label fills the page and was taken for a table without text."""
    _floats, text = _parse(
        _page(_text(text="None of the groups that were asked again")),
        _page(("table", "", [110, 90, 880, 700]), *_LABEL_AND_TITLE),
        _page(
            ("text", "after a year had lower scores. Doe", [110, 90, 480, 130]),
            ("text", "et al. found the same in both", [500, 90, 880, 130]),
            ("chart", "", [110, 300, 880, 700]),
        ),
    )

    assert "asked again after a year had lower scores. Doe et al. found" in " ".join(text)


def test_a_label_with_its_title_on_top_of_a_page_takes_no_text_below_it():
    floats, text = _parse(
        _page(_text(), ("chart", "", [110, 300, 880, 900])),
        _page(
            *(
                (label, words, [x0, y0 - 620, x1, y1 - 620])
                for label, words, (x0, y0, x1, y1) in _LABEL_AND_TITLE
            ),
            _text(200),
        ),
    )

    assert floats == [("4", "FIGURE 4\nScores by age. Bars show standard errors.")]
    assert text == [_PROSE, _PROSE]


def test_a_caption_on_top_of_a_page_belongs_to_the_figure_right_under_it():
    floats, _text_rows = _parse(
        _page(_text(), ("chart", "", [110, 300, 880, 900])),
        _page(
            ("paragraph_title", "Figure 3", [110, 80, 200, 98]),
            ("paragraph_title", "Scores by age", [110, 110, 500, 128]),
            ("chart", "", [110, 150, 880, 500]),
            _text(600),
        ),
    )

    assert floats[0] == (None, None)


def test_a_caption_that_stays_text_follows_an_unfinished_paragraph():
    caption = "Figure 3. Scores by age"
    _floats, text = _parse(
        _page(_text(100, "The scores of all groups are given in the"), ("text", caption, _FOOT))
    )

    assert text == ["The scores of all groups are given in the", caption]
