"""Small caption rules: captions read as notes, label grammar gaps (#136).

Geometry is modelled on the reported papers (0..1000 page space); the text is
synthetic.
"""

from __future__ import annotations

import pytest

from bibr.structure.pdf_parser import PDFParser

_TABLE = "| Group | n |\n|---|---|\n| Treated | 95 |"


def _region(index, label, content="", bbox=None, image_b64=None):
    value = {"index": index, "label": label, "content": content, "bbox_2d": bbox}
    if image_b64 is not None:
        value["image_b64"] = image_b64
    return value


def _parse(pages):
    parser = PDFParser(pages)
    return parser, parser.parse()


def test_full_table_caption_read_as_a_note_captions_its_table():
    """A trial report: the layout model read the table's caption, printed
    under it, as a note; the table was exported uncaptioned."""
    page = [
        _region(1, "table", _TABLE, [204, 161, 549, 624]),
        _region(
            2,
            "vision_footnote",
            "Table 1: Characteristics of the intention-to-treat population at baseline",
            [207, 631, 545, 644],
        ),
        _region(3, "vision_footnote", "Data are n (%). HR=hazard ratio.", [207, 650, 545, 662]),
    ]

    parser, contents = _parse([page])

    (table,) = contents.tables
    assert (
        table.caption == "Table 1: Characteristics of the intention-to-treat population at baseline"
    )
    assert [note[0] for note in parser._footnotes] == ["Data are n (%). HR=hazard ratio."]


@pytest.mark.parametrize("label", ["Table 1", "Supplementary Table 1", "Table S1."])
def test_a_label_alone_in_a_text_box_captions_the_table_with_its_title(label):
    title = "Schools and pupils of both towns"
    page = [
        _region(0, "text", "Results were consistent across sites.", [110, 90, 880, 200]),
        _region(1, "text", label, [110, 267, 326, 287]),
        _region(2, "text", title, [110, 298, 783, 318]),
        _region(3, "table", _TABLE, [110, 327, 880, 656]),
    ]

    parser, contents = _parse([page])

    (table,) = contents.tables
    assert table.caption == f"{label} {title}"
    assert [entry.text for entry in parser.assembler.entries] == [page[0]["content"]]


def test_caption_shaped_note_without_a_float_of_its_kind_stays_a_note():
    page = [
        _region(0, "text", "Results were consistent across sites.", [100, 100, 900, 150]),
        _region(
            1, "vision_footnote", "Table 2: values are adjusted for age.", [100, 900, 900, 915]
        ),
    ]

    parser, contents = _parse([page])

    assert contents.tables == []
    assert [note[0] for note in parser._footnotes] == ["Table 2: values are adjusted for age."]


@pytest.mark.parametrize("caption", ["Table Il", "T able |"])
def test_garbled_table_caption_never_captions_a_figure(caption):
    """A conference paper's scan: "Table II" read as "Table Il" was typed as
    a figure caption and took the figure under it from its own caption."""
    page = [
        _region(0, "figure_title", caption, [269, 600, 319, 611]),
        _region(1, "table", _TABLE, [106, 622, 466, 684]),
        _region(2, "image", bbox=[130, 700, 450, 870], image_b64="fig9"),
        _region(3, "figure_title", "Fig.9. Filter method for haze removal", [156, 887, 419, 900]),
    ]

    _parser, contents = _parse([page])

    (figure,) = contents.figures
    assert figure.caption == "Fig.9. Filter method for haze removal"
    assert figure.label == "9"


def test_fig_dot_label_without_a_space_is_a_caption_in_body_text():
    """Old journal scans print "Fig.2." with no space after the dot; read as
    body text, such a caption stayed in the body."""
    page = [
        _region(0, "image", bbox=[73, 360, 527, 700], image_b64="fig2"),
        _region(
            1,
            "text",
            "Fig.2. Temperature-shift experiments. a, Temperature-sensitive periods of the mutant.",
            [73, 76, 527, 347],
        ),
    ]

    _parser, contents = _parse([page])

    (figure,) = contents.figures
    assert figure.label == "2"
    assert figure.caption.startswith("Fig.2. Temperature-shift experiments.")


def test_body_sentence_opening_with_a_figure_mention_stays_body():
    page = [
        _region(0, "image", bbox=[73, 360, 527, 700], image_b64="fig2"),
        _region(1, "text", "Fig.2 shows the temperature-sensitive periods.", [73, 76, 527, 100]),
    ]

    parser, contents = _parse([page])

    assert [entry.text for entry in parser.assembler.entries] == [
        "Fig.2 shows the temperature-sensitive periods."
    ]


def test_named_supplementary_figure_caption_labels_its_figure():
    page = [
        _region(0, "chart", bbox=[69, 120, 937, 770], image_b64="sup"),
        _region(
            1,
            "figure_title",
            "Sup. Fig. PT - Proximal tubule injury states in relation to proteinuria",
            [69, 788, 937, 835],
        ),
    ]

    _parser, contents = _parse([page])

    assert [(figure.label, len(figure.parts)) for figure in contents.figures] == [("PT", 1)]


def test_panel_letter_inside_a_single_captioned_figure_does_not_take_its_caption():
    """A supplementary figure page: one figure box, a panel letter printed
    inside it, the caption under it. The letter outscored the caption."""
    page = [
        _region(1, "figure_title", "C", [575, 114, 592, 130]),
        _region(2, "image", bbox=[63, 116, 908, 823], image_b64="sup"),
        _region(4, "figure_title", "Sup. Fig. PSEUDOTIME -", [58, 852, 358, 877]),
        _region(5, "figure_title", "e", [588, 480, 607, 496]),
    ]

    _parser, contents = _parse([page])

    (figure,) = contents.figures
    assert figure.caption.startswith("Sup. Fig. PSEUDOTIME")


@pytest.mark.parametrize(
    ("word", "box", "caption"),
    [
        ("EVs", [480, 287, 496, 299], None),
        ("Vesicles", [560, 430, 640, 442], "Vesicles"),
        ("Isolated vesicles", [480, 287, 560, 299], "Isolated vesicles"),
    ],
    ids=["word inside", "word under", "two words"],
)
def test_a_word_inside_a_figure_is_a_part_of_the_picture(word, box, caption):
    page = [
        _region(0, "image", bbox=[476, 284, 874, 426], image_b64="fig"),
        _region(1, "figure_title", word, box),
        _region(2, "text", "Results were consistent across sites.", [100, 500, 900, 550]),
    ]

    parser, contents = _parse([page])

    (figure,) = contents.figures
    assert figure.caption == caption
    assert [entry.text for entry in parser.assembler.entries] == [
        "Results were consistent across sites."
    ]


_CONTROL_TABLE = "| Group | n |\n|---|---|\n| Control | 52 |"


def _preceding_roman_pages(above: bool = True):
    if above:
        return [
            [
                _region(0, "table_title", "Table XI. Baseline cohort", [100, 100, 800, 125]),
                _region(1, "table", _TABLE, [100, 140, 800, 365]),
            ],
            [
                _region(0, "table_title", "Table XII. Secondary cohort", [100, 100, 800, 125]),
                _region(1, "table", _TABLE, [100, 140, 800, 365]),
            ],
        ]
    return [
        [
            _region(0, "table", _TABLE, [100, 140, 800, 365]),
            _region(1, "table_title", "Table XI. Baseline cohort", [100, 380, 800, 405]),
        ],
        [
            _region(0, "table", _TABLE, [100, 140, 800, 365]),
            _region(1, "table_title", "Table XII. Secondary cohort", [100, 380, 800, 405]),
        ],
    ]


def test_roman_tables_with_both_bodies_present_assign_both_captions():
    page3 = [
        _region(0, "table_title", "Table XIII. Scores for treatment", [100, 100, 800, 125]),
        _region(1, "table", _TABLE, [100, 140, 800, 365]),
        _region(2, "table_title", "Table XIV. Scores for controls", [100, 368, 800, 393]),
        _region(3, "table", _CONTROL_TABLE, [100, 408, 800, 633]),
    ]

    _parser, contents = _parse([*_preceding_roman_pages(above=True), page3])

    assert [
        (t.label, t.caption, t.df.iloc[0, 0], t.df.iloc[0, 1]) for t in contents.tables[2:]
    ] == [
        ("XIII", "Table XIII. Scores for treatment", "Treated", "95"),
        ("XIV", "Table XIV. Scores for controls", "Control", "52"),
    ]


def test_missing_final_table_body_keeps_table_xiii_caption_on_treated_data():
    """Removing only Table XIV's body must not reassign Table XIV's caption to Table XIII's data."""
    page3 = [
        _region(0, "table_title", "Table XIII. Scores for treatment", [100, 100, 800, 125]),
        _region(1, "table", _TABLE, [100, 140, 800, 365]),
        _region(2, "table_title", "Table XIV. Scores for controls", [100, 368, 800, 393]),
    ]

    parser, contents = _parse([*_preceding_roman_pages(above=True), page3])

    assert len(contents.tables) == 3
    last = contents.tables[-1]
    assert last.label == "XIII"
    assert last.caption == "Table XIII. Scores for treatment"
    assert (last.df.iloc[0, 0], last.df.iloc[0, 1]) == ("Treated", "95")
    assert any(
        issue.code == "VAL_CAPTION_OWNERSHIP" for issue in parser._structure_validation_issues
    )


def test_missing_first_table_body_with_captions_below_tables_keeps_table_xiv_caption():
    page3 = [
        _region(0, "table_title", "Table XIII. Scores for treatment", [100, 100, 800, 125]),
        _region(1, "table", _CONTROL_TABLE, [100, 128, 800, 353]),
        _region(2, "table_title", "Table XIV. Scores for controls", [100, 368, 800, 393]),
    ]

    _parser, contents = _parse([*_preceding_roman_pages(above=False), page3])

    assert len(contents.tables) == 3
    last = contents.tables[-1]
    assert last.label == "XIV"
    assert last.caption == "Table XIV. Scores for controls"
    assert (last.df.iloc[0, 0], last.df.iloc[0, 1]) == ("Control", "52")


def test_missing_table_body_abstains_when_caption_position_is_ambiguous():
    """With no preceding pages establishing usual caption side, neither caption should
    be confidently assigned to the single table body — and unowned recovery must not undo it."""
    page = [
        _region(0, "table_title", "Table XIII. Scores for treatment", [100, 100, 800, 125]),
        _region(1, "table", _TABLE, [100, 140, 800, 365]),
        _region(2, "table_title", "Table XIV. Scores for controls", [100, 368, 800, 393]),
    ]

    parser, contents = _parse([page])

    (table,) = contents.tables
    assert table.caption is None
    assert table.label is None
    assert (table.df.iloc[0, 0], table.df.iloc[0, 1]) == ("Treated", "95")
    assert any(
        issue.code == "VAL_CAPTION_OWNERSHIP" for issue in parser._structure_validation_issues
    )


def test_continued_table_with_missing_following_body_still_merges_continuation():
    """When Table 2 continues onto page 3 and Table 3's body disappears below it,
    Table 2 (continued) must keep the continuation and merge it into Table 2."""
    p1 = [
        _region(0, "table_title", "Table 1. Baseline", [100, 100, 800, 125]),
        _region(1, "table", _TABLE, [100, 140, 800, 365]),
    ]
    p2 = [
        _region(0, "table_title", "Table 2. Treatment", [100, 100, 800, 125]),
        _region(1, "table", _TABLE, [100, 140, 800, 880]),
    ]
    p3 = [
        _region(0, "table_title", "Table 2 (continued)", [100, 100, 800, 125]),
        _region(1, "table", _CONTROL_TABLE, [100, 140, 800, 365]),
        _region(2, "table_title", "Table 3. Follow-up", [100, 368, 800, 393]),
    ]

    _parser, contents = _parse([p1, p2, p3])

    assert [(t.label, t.caption, len(t.parts), len(t.df)) for t in contents.tables] == [
        ("1", "Table 1. Baseline", 1, 1),
        ("2", "Table 2. Treatment", 2, 2),
    ]


@pytest.mark.parametrize(
    ("page3", "expected_label", "expected_caption", "expected_group"),
    [
        (
            [
                _region(0, "table_title", "Table 3. Scores for treatment", [100, 100, 800, 125]),
                _region(1, "table", _TABLE, [100, 140, 800, 365]),
                _region(2, "table_title", "Table 4. Scores for controls", [100, 368, 800, 393]),
            ],
            "3",
            "Table 3. Scores for treatment",
            "Treated",
        ),
        (
            [
                _region(0, "table_title", "Table 3. Scores for treatment", [100, 100, 800, 125]),
                _region(1, "table_title", "Table 4. Scores for controls", [100, 368, 800, 393]),
                _region(2, "table", _CONTROL_TABLE, [100, 408, 800, 633]),
            ],
            "4",
            "Table 4. Scores for controls",
            "Control",
        ),
    ],
    ids=["missing final body", "missing first body"],
)
def test_ordinary_arabic_tables_handle_missing_body_without_misassignment(
    page3, expected_label, expected_caption, expected_group
):
    p1 = [
        _region(0, "table_title", "Table 1. First", [100, 100, 800, 125]),
        _region(1, "table", _TABLE, [100, 140, 800, 365]),
    ]
    p2 = [
        _region(0, "table_title", "Table 2. Second", [100, 100, 800, 125]),
        _region(1, "table", _TABLE, [100, 140, 800, 365]),
    ]

    _parser, contents = _parse([p1, p2, page3])

    assert len(contents.tables) == 3
    last = contents.tables[-1]
    assert last.label == expected_label
    assert last.caption == expected_caption
    assert last.df.iloc[0, 0] == expected_group
