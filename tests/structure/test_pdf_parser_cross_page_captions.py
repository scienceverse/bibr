"""Captions and floats on neighbouring pages."""

from __future__ import annotations

import pytest

from bibr.structure.pdf_parser import PDFParser


def _region(index, label, content="", bbox=None, image_b64=None):
    value = {"index": index, "label": label, "content": content, "bbox_2d": bbox}
    if image_b64 is not None:
        value["image_b64"] = image_b64
    return value


def test_table_caption_is_not_lost_to_a_table_on_the_previous_page():
    """An uncaptioned cover-sheet table shifts the provisional table ids by
    one, so "Table 2" matched the number of the previous page's table, which
    ends at the page foot. That cross-page edge won the solve and was then
    vetoed, leaving Table 2 uncaptioned (a 54-page preprint; issue #133)."""
    table = "| Test | Result |\n|---|---|\n| Bartlett | p < .001 |"
    note = "*p<0.05, **p<0.01, ***p<0.001"
    contents = PDFParser(
        [
            [_region(0, "table", table, [109, 315, 891, 765])],
            [
                _region(0, "figure_title", "Table 1: Descriptive statistics", [82, 119, 248, 140]),
                _region(1, "table", table, [61, 141, 874, 830]),
                _region(2, "vision_footnote", note, [83, 831, 324, 848]),
            ],
            [
                _region(
                    0, "figure_title", "Table 2: Validation tests and results", [82, 121, 293, 139]
                ),
                _region(1, "table", table, [77, 137, 922, 643]),
            ],
        ]
    ).parse()

    assert [(item.label, item.caption) for item in contents.tables] == [
        (None, None),
        ("1", "Table 1: Descriptive statistics"),
        ("2", "Table 2: Validation tests and results"),
    ]


_FULL_PAGE = [100, 80, 900, 850]
_FOOT = [100, 870, 500, 885]
_LEGEND = "Fig. 2 Survival curves of both groups. A Women. B Men"


def _figures_and_other_text(pages):
    parser = PDFParser(pages)
    captions = [figure.caption for figure in parser.parse().figures]
    other = [entry.text for entry in parser.assembler.entries]
    return captions, other + [note[0] for note in parser._footnotes]


@pytest.mark.parametrize("label", ["figure_title", "footnote", "text", "abstract", "footer"])
@pytest.mark.parametrize(
    ("pointer", "legend_page"),
    [("Fig. 2 (See legend on previous page.)", 0), ("Fig. 2 | Legend on next page.", 2)],
)
def test_a_legend_on_the_named_page_is_the_caption(pointer, legend_page, label):
    """A figure that fills its page prints only where its legend is."""
    pages = [[_region(0, "text", "Outcomes were recorded.", [100, 80, 900, 300])] for _ in range(3)]
    pages[1] = [
        _region(0, "image", bbox=_FULL_PAGE),
        _region(1, "figure_title", pointer, _FOOT),
    ]
    pages[legend_page].append(_region(1, label, _LEGEND, [100, 400, 900, 450]))

    captions, other = _figures_and_other_text(pages)

    assert captions == [_LEGEND]
    assert not any("Survival" in text or "egend on" in text for text in other)


@pytest.mark.parametrize(
    "legend",
    ["Fig. 3 Hazard ratios of both groups", "Fig. 2 shows the survival curves of both groups."],
    ids=["another label", "a sentence"],
)
def test_a_pointer_without_its_legend_stays_the_caption(legend):
    pointer = "Fig. 2 (See legend on previous page.)"
    pages = [
        [_region(0, "text", legend, [100, 400, 900, 450])],
        [_region(0, "image", bbox=_FULL_PAGE), _region(1, "figure_title", pointer, _FOOT)],
    ]

    captions, other = _figures_and_other_text(pages)

    assert captions == [pointer]
    assert legend in other


def test_two_legends_with_the_label_leave_the_pointer_the_caption():
    pointer = "Fig. 2 (See legend on previous page.)"
    twins = [
        _region(i, "text", legend, [100, 200 * i, 900, 200 * i + 50])
        for i, legend in enumerate([_LEGEND, "Fig. 2 Hazard ratios of both groups"], start=1)
    ]
    page = [_region(0, "image", bbox=_FULL_PAGE), _region(1, "figure_title", pointer, _FOOT)]

    captions, other = _figures_and_other_text([twins, page])

    assert captions == [pointer]
    assert _LEGEND in other[0]


def test_the_place_of_a_pointer_stays_its_own():
    """The legend stands at the head of the next page, the pointer at the foot of its own,
    under the second of two figures."""
    first = "Fig. 1 Hazard ratios of both groups."
    pages = [
        [
            _region(0, "image", bbox=[100, 60, 900, 300], image_b64="1"),
            _region(1, "figure_title", first, [100, 310, 900, 330]),
            _region(2, "image", bbox=[100, 360, 900, 850], image_b64="2"),
            _region(3, "figure_title", "Fig. 2 (See legend on next page.)", _FOOT),
        ],
        [_region(0, "figure_title", _LEGEND, [100, 60, 900, 90])],
    ]

    figures = PDFParser(pages).parse().figures

    assert {figure.image_b64: figure.caption for figure in figures} == {"1": first, "2": _LEGEND}


def test_a_legend_at_a_figure_of_its_own_page_stays_there():
    """The figure takes two pages, and both pages have its label."""
    pointer = "Fig. 2 (See legend on next page.)"
    pages = [
        [_region(0, "image", bbox=_FULL_PAGE), _region(1, "figure_title", pointer, _FOOT)],
        [
            _region(0, "image", bbox=[100, 60, 900, 600]),
            _region(1, "figure_title", _LEGEND, [100, 620, 900, 650]),
        ],
    ]

    figures = PDFParser(pages).parse().figures

    assert [(figure.label, figure.caption) for figure in figures] == [
        ("2", pointer),
        ("2", _LEGEND),
    ]


def test_a_legend_at_the_next_figure_belongs_to_the_page_before():
    """The page after a full-page figure prints its legend, then a figure of its own."""
    title = "Fig. 3 Hazard ratios of both groups."
    pages = [
        [
            _region(0, "image", bbox=_FULL_PAGE),
            _region(1, "figure_title", "Fig. 2 (See legend on next page.)", _FOOT),
        ],
        [
            _region(0, "figure_title", _LEGEND, [100, 60, 900, 90]),
            _region(1, "image", bbox=[100, 120, 900, 600]),
            _region(2, "figure_title", title, [100, 610, 900, 640]),
        ],
    ]

    captions, _other = _figures_and_other_text(pages)

    assert captions == [_LEGEND, title]


_LEGENDS = [
    "Figure 1. Survival curves for treated and control cohorts.",
    "Figure 2. Subgroup hazard ratios across participating sites.",
]


def _legend_list(legends=_LEGENDS):
    return [
        _region(0, "paragraph_title", "Figure Legends", [100, 80, 400, 110]),
        *(
            _region(i, "figure_title", legend, [100, 70 + 60 * i, 900, 110 + 60 * i])
            for i, legend in enumerate(legends, start=1)
        ),
    ]


def _figure_page(*below):
    return [_region(0, "chart", bbox=[100, 100, 900, 600], image_b64="fig"), *below]


_WATERMARK = (
    "The copyright holder for this preprint is the author, who has granted a licence to it."
)


def test_a_legend_list_captions_the_figure_pages_after_it_in_order():
    """Layout gave the last legend two boxes, and a watermark is on the last page."""
    twice = _region(3, "figure_title", _LEGENDS[-1], [100, 190, 900, 231])
    last = _figure_page(_region(1, "footer", _WATERMARK, [100, 950, 900, 970]))

    captions, other = _figures_and_other_text([[*_legend_list(), twice], _figure_page(), last])

    assert captions == _LEGENDS
    assert not set(_LEGENDS) & set(other)


def test_a_second_list_of_legends_is_not_for_figures_that_have_theirs():
    captioned = [
        _figure_page(_region(1, "figure_title", legend, [100, 610, 900, 640]))
        for legend in _LEGENDS
    ]

    captions, _other = _figures_and_other_text(
        [*captioned, _legend_list(), _figure_page(), _figure_page()]
    )

    assert captions == [*_LEGENDS, None, None]


@pytest.mark.parametrize("label", ["text", "figure_title"])
def test_a_legend_list_captions_the_figures_with_its_labels(label):
    numbers = [_figure_page(_region(1, label, f"Figure {n}", [450, 620, 550, 650])) for n in (2, 1)]

    captions, _other = _figures_and_other_text([_legend_list(), *numbers])

    assert captions == _LEGENDS[::-1]


def test_a_paragraph_that_goes_on_with_a_sentence_is_no_legend():
    """The column before stops inside the sentence, and the figure names its number."""
    paragraph = "Figure 1. The yield rose in all plots that had been treated with lime."
    pages = [
        [
            _region(0, "text", "All results of the trial are given in", [100, 60, 480, 900]),
            _region(1, "text", paragraph, [520, 60, 900, 300]),
        ],
        _figure_page(_region(1, "figure_title", "Figure 1", [450, 620, 550, 650])),
    ]

    captions, other = _figures_and_other_text(pages)

    assert captions == ["Figure 1"]
    assert "The yield rose" in " ".join(other)


_PROSE = "The intervention reduced the primary outcome in every subgroup that was analysed so far."
_BELOW = [100, 700, 900, 800]
_TABLE = "| Test | Result |\n|---|---|\n| Bartlett | p < .001 |"
_ENTRY = "1. Smith J, Doe A. A study of the harvest."


@pytest.mark.parametrize(
    "pages",
    [
        [_legend_list(), _figure_page()],
        [_legend_list([_LEGENDS[1], "Figure 3. Sites."]), _figure_page(), _figure_page()],
        [_figure_page(), _figure_page(), _legend_list()],
        [_legend_list(), _figure_page(), _figure_page(), _figure_page()],
        [_legend_list(), _figure_page(), _figure_page(_region(1, "text", _PROSE, _BELOW))],
        [_legend_list(), _figure_page(), _figure_page(_region(1, "table", _TABLE, _BELOW))],
        [_legend_list(), _figure_page(), _figure_page(_region(1, "reference", _ENTRY, _BELOW))],
        [
            _legend_list(),
            [_region(0, "text", "Assessed for eligibility (n = 412).", [100, 60, 900, 200])],
            _figure_page(),
            _figure_page(),
        ],
    ],
    ids=[
        "a figure is missing",
        "not from the first figure on",
        "figures before the list",
        "one figure more",
        "a page with text",
        "a page with a table",
        "a page with references",
        "a page without a figure",
    ],
)
def test_a_legend_list_that_does_not_fit_the_figures_stays_text(pages):
    captions, _other = _figures_and_other_text(pages)

    assert not any(captions)


def test_the_only_legend_is_for_the_figure_on_the_next_page():
    captions, other = _figures_and_other_text([_legend_list(_LEGENDS[:1]), _figure_page()])

    assert captions == _LEGENDS[:1]
    assert _LEGENDS[0] not in other


def test_separate_legend_list_binds_to_figure_with_same_printed_label():
    contents = PDFParser(
        [
            [
                _region(0, "doc_title", "Manuscript Title", [50, 50, 950, 100]),
                _region(1, "text", "Results are plotted in Figure 1.", [50, 120, 950, 180]),
            ],
            [
                _region(0, "paragraph_title", "Figure Legends", [50, 50, 400, 90]),
                _region(
                    1,
                    "figure_title",
                    "Figure 1. Growth curve across temperatures.",
                    [50, 110, 950, 170],
                ),
            ],
            [
                _region(0, "image", "", [100, 150, 900, 600], image_b64="fig1"),
                _region(1, "text", "Figure 1", [450, 620, 550, 650]),
            ],
        ]
    ).parse()

    assert len(contents.figures) == 1
    assert contents.figures[0].label == "1"
    assert contents.figures[0].caption == "Figure 1. Growth curve across temperatures."


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#146: the metadata table of a repository cover sheet is counted as table 1, so "
        "the paper's Table 1 gets table_id 2"
    ),
)
async def test_cover_sheet_metadata_table_does_not_shift_table_numbering():
    from bibr.export.json_export import _export_paper_payload
    from tests.layout_pages import post_parse_pages, region

    def table(*rows: tuple[str, str]) -> str:
        cells = "".join(f"<tr><td>{left}</td><td>{right}</td></tr>" for left, right in rows)
        return f"<table>{cells}</table>"

    paper = await post_parse_pages(
        [
            [
                region(
                    "text",
                    "HAL is a multi-disciplinary open access archive for the deposit and "
                    "dissemination of scientific research documents.",
                    (50, 50, 950, 100),
                ),
                region(
                    "table",
                    table(("HAL Id", "hal-01234567"), ("Submitted on", "3 Mar 2021")),
                    (50, 120, 950, 300),
                ),
            ],
            [
                region("doc_title", "Actual Article Title", (50, 50, 950, 100)),
                region("figure_title", "Table 1. Experimental results.", (50, 200, 950, 230)),
                region("table", table(("Group", "Mean"), ("A", "4.2")), (50, 240, 950, 450)),
            ],
        ]
    )

    tables = _export_paper_payload(paper)["table"]
    assert [table["table_id"] for table in tables if table["label"] == "1"] == [1]


def test_caption_on_facing_page_attaches_to_adjacent_page_figure():
    contents = PDFParser(
        [
            [
                _region(
                    0,
                    "figure_title",
                    "Figure 1. Plate shown on facing page.",
                    [100, 700, 900, 780],
                )
            ],
            [_region(0, "image", "", [100, 100, 900, 800], image_b64="plate1")],
        ]
    ).parse()

    assert len(contents.figures) == 1
    assert contents.figures[0].caption == "Figure 1. Plate shown on facing page."
