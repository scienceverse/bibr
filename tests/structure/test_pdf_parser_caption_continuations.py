"""A caption the layout model split into several regions is parsed as one (#134).

Geometry is modelled on the reported papers (0..1000 page space); the text is
synthetic.
"""

from __future__ import annotations

import pytest

from bibr.structure.floats_normalize import merge_figure_panels_with_remap
from bibr.structure.pdf_parser import PDFParser

_PARAGRAPH = (
    "The cohort was followed for a median of five years, and outcomes were "
    "recorded at every scheduled visit by staff unaware of the allocation."
)


def _region(index, label, content="", bbox=None, image_b64=None):
    value = {"index": index, "label": label, "content": content, "bbox_2d": bbox}
    if image_b64 is not None:
        value["image_b64"] = image_b64
    return value


def _parse(pages):
    parser = PDFParser(pages)
    contents = parser.parse()
    body = [entry.text for entry in parser.assembler.entries]
    return contents, body, [note[0] for note in parser._footnotes]


def test_two_column_caption_under_a_full_width_figure_is_one_caption():
    """A journal review's figure: the caption runs in both columns under the
    figure, read as two caption regions; the right half went to the body."""
    page = [
        _region(3, "image", bbox=[97, 102, 906, 521], image_b64="fig"),
        _region(
            4,
            "figure_title",
            "Figure 1. Transvenous embolization of the lesion. (A) Angiogram before "
            "treatment with the draining vein marked by the black",
            [94, 543, 479, 641],
        ),
        _region(
            5,
            "figure_title",
            "arrow and the catheter tip by the white arrow). The coil was deployed distally.",
            [509, 543, 893, 630],
        ),
        _region(6, "text", _PARAGRAPH, [84, 671, 346, 741]),
    ]

    contents, body, _notes = _parse([page])

    (figure,) = contents.figures
    assert figure.caption.startswith("Figure 1. Transvenous embolization")
    assert figure.caption.endswith("The coil was deployed distally.")
    assert not any("catheter tip" in text for text in body)


def test_right_column_half_read_as_body_text_joins_the_caption():
    """A case series' figure: the left half is a caption region, the right
    half a text region; it became a body paragraph."""
    page = [
        _region(8, "image", bbox=[197, 322, 800, 797], image_b64="fig"),
        _region(
            9,
            "figure_title",
            "Figure 1. (A) Head computed tomography scan showing a mass in the lateral "
            "ventricle and (B) follow-up",
            [193, 806, 478, 883],
        ),
        _region(
            10,
            "text",
            "magnetic resonance imaging after 2 months revealing enhancement in the tumor bed.",
            [509, 806, 797, 883],
        ),
    ]

    contents, body, _notes = _parse([[], [], [], [], page])

    (figure,) = contents.figures
    assert figure.caption.endswith("enhancement in the tumor bed.")
    assert not any("tumor bed" in text for text in body)


def test_bare_label_above_its_title_line_is_one_caption():
    page = [
        _region(0, "image", bbox=[100, 100, 900, 500], image_b64="fig"),
        _region(1, "figure_title", "FIGURE 2", [100, 510, 180, 525]),
        _region(
            2, "vision_footnote", "Flow of participants through the trial", [100, 528, 600, 545]
        ),
    ]

    contents, _body, notes = _parse([page])

    (figure,) = contents.figures
    assert "Flow of participants through the trial" in figure.caption
    assert not any("Flow of participants" in note for note in notes)


@pytest.mark.parametrize("label", ["vision_footnote", "text", "paragraph_title"])
def test_bare_label_boxed_apart_from_its_caption_is_its_first_line(label):
    page = [
        _region(0, "chart", bbox=[90, 280, 470, 436], image_b64="fig"),
        _region(1, label, "FIGURE 7", [98, 441, 144, 450]),
        _region(2, "figure_title", "Explained variance by component.", [97, 446, 371, 462]),
        _region(3, "text", _PARAGRAPH, [75, 516, 492, 717]),
    ]

    contents, body, notes = _parse([page])

    (figure,) = contents.figures
    assert (figure.label, figure.caption) == ("7", "FIGURE 7\nExplained variance by component.")
    assert body == [_PARAGRAPH]
    assert not notes
    assert [section.header for section in contents.sections if section.level > 0] == []


@pytest.mark.parametrize("captioned", [False, True])
def test_label_and_title_both_boxed_as_notes_caption_the_figure_without_one(captioned):
    page = [
        _region(0, "chart", bbox=[84, 81, 908, 364], image_b64="fig"),
        _region(1, "vision_footnote", "FIGURE 2", [99, 367, 144, 377]),
        _region(2, "vision_footnote", "Risk factors for infection.", [99, 375, 536, 389]),
        _region(3, "text", _PARAGRAPH, [77, 427, 490, 527]),
    ]
    if captioned:
        page.insert(1, _region(4, "figure_title", "FIGURE 2 Risk factors.", [99, 60, 536, 74]))

    contents, _body, notes = _parse([page])

    (figure,) = contents.figures
    if captioned:
        assert figure.caption == "FIGURE 2 Risk factors."
    else:
        assert (figure.label, figure.caption) == ("2", "FIGURE 2\nRisk factors for infection.")
        assert not notes


@pytest.mark.parametrize(
    ("over", "under"),
    [
        ("FIGURE 7", "FIGURE 7\nExplained variance by component."),  # printed once, read twice
        ("Table 7", "Explained variance by component."),
        ("*p < 0.05", "Explained variance by component."),
    ],
)
def test_other_note_over_a_caption_is_not_its_first_line(over, under):
    page = [
        _region(0, "chart", bbox=[90, 280, 470, 436], image_b64="fig"),
        _region(1, "vision_footnote", over, [98, 441, 144, 450]),
        _region(2, "figure_title", under, [97, 446, 371, 462]),
    ]

    contents, _body, _notes = _parse([page])

    (figure,) = contents.figures
    assert figure.caption == under


_DESCRIPTION = (
    "Flow of participants through the trial. Of 412 people who were screened, 188 were "
    "assigned to one of the two arms and 171 were followed for five years."
)


@pytest.mark.parametrize("label", ["figure_title", "vision_footnote", "text", "paragraph_title"])
@pytest.mark.parametrize("paragraph", ["text", "abstract"])
def test_the_paragraph_under_a_bare_label_at_the_figure_is_its_caption(label, paragraph):
    """An author manuscript: every figure on a page of its own behind the references."""
    page = [
        _region(0, "image", bbox=[107, 107, 893, 420], image_b64="fig"),
        _region(1, label, "Fig. 1.", [110, 432, 160, 445]),
        _region(2, paragraph, _DESCRIPTION, [108, 444, 890, 520]),
        _region(3, "footer", "J Trials. Author manuscript.", [140, 940, 700, 955]),
    ]

    contents, body, notes = _parse([page])

    (figure,) = contents.figures
    assert (figure.label, figure.caption) == ("1", f"Fig. 1.\n{_DESCRIPTION}")
    assert not body and not notes


def test_the_title_between_a_bare_label_and_the_figure_is_its_caption():
    """A manuscript in APA style prints the title over the figure, like a paragraph."""
    page = [
        _region(0, "text", _PARAGRAPH, [118, 90, 880, 190]),
        _region(1, "paragraph_title", "Figure 1", [118, 214, 190, 228]),
        _region(2, "text", "Flow of Participants Through the Trial", [119, 244, 480, 260]),
        _region(3, "image", bbox=[118, 280, 880, 700], image_b64="fig"),
    ]

    contents, body, _notes = _parse([page])

    (figure,) = contents.figures
    assert figure.caption == "Figure 1\nFlow of Participants Through the Trial"
    assert body == [_PARAGRAPH]


@pytest.mark.parametrize(
    "text,caption",
    [
        (
            "Flow of Participants Through the Trial",
            "Figure 2\nFlow of Participants Through the Trial",
        ),
        (_PARAGRAPH, "Figure 2"),
    ],
)
def test_between_two_figures_only_a_title_is_a_caption(text, caption):
    page = [
        _region(0, "image", bbox=[118, 90, 880, 400], image_b64="over"),
        _region(1, "paragraph_title", "Figure 2", [118, 412, 190, 428]),
        _region(2, "text", text, [119, 445, 880, 461]),
        _region(3, "image", bbox=[118, 480, 880, 800], image_b64="under"),
    ]

    contents, body, _notes = _parse([page])

    assert caption in [figure.caption for figure in contents.figures]
    assert (text in body) is (caption == "Figure 2")


@pytest.mark.parametrize("label,title", [("Figure 2", "Scree Plot"), ("Table 2", "Descriptives")])
def test_a_note_belongs_to_the_nearest_label_over_it(label, title):
    first = "Figure 1. Flow of participants through the trial."
    note = "Note. Error bars show the standard error of the mean in each arm."
    page = [
        _region(0, "figure_title", first, [118, 60, 480, 74]),
        _region(1, "image", bbox=[118, 90, 880, 400], image_b64="fig"),
        _region(2, "text", label, [118, 430, 190, 444]),
        _region(3, "text", title, [119, 454, 300, 468]),
        _region(4, "image", bbox=[118, 480, 880, 760], image_b64="fig"),
        _region(5, "text", note, [118, 770, 880, 800]),
    ]

    contents, _body, _notes = _parse([page])

    assert first in [figure.caption for figure in contents.figures]


def test_a_note_under_the_panels_of_a_figure_keeps_them_together():
    """The title stands over four panels, the note under them; the box of the caption
    must not cover the panels between the two."""
    note = "Note. Error bars show the standard error of the mean in each arm."
    panels = [
        [141, 120, 497, 340],
        [514, 120, 876, 340],
        [142, 350, 495, 570],
        [500, 350, 876, 570],
    ]
    page = [
        _region(0, "figure_title", "Figure B1", [118, 60, 190, 74]),
        _region(1, "figure_title", "Flow of Participants Through the Trial", [119, 84, 480, 98]),
        *(_region(n, "chart", bbox=box, image_b64="fig") for n, box in enumerate(panels, 2)),
        _region(6, "text", note, [118, 585, 875, 630]),
    ]

    contents, _body, _notes = _parse([page])
    figures, _remap = merge_figure_panels_with_remap(contents.figures)

    (figure,) = figures
    assert figure.caption == f"Figure B1\nFlow of Participants Through the Trial\n{note}"


def test_a_caption_reaches_down_to_the_last_of_its_boxes():
    """Its label stands nearer to the figure over it, its last line to its own below."""
    legend = "Flow of participants through the trial, with the reasons why some of them left"
    page = [
        _region(1, "image", bbox=[118, 20, 880, 60], image_b64="other"),
        _region(2, "figure_title", "Figure 7", [118, 100, 190, 114]),
        _region(3, "figure_title", legend, [118, 116, 880, 300]),
        _region(4, "image", bbox=[118, 310, 880, 600], image_b64="own"),
    ]

    contents, _body, _notes = _parse([page])

    captions = {figure.image_b64: figure.caption for figure in contents.figures}
    assert captions["own"] == f"Figure 7\n{legend}"
    assert not captions.get("other")


@pytest.mark.parametrize("note_label", ["figure_title", "text", "vision_footnote"])
@pytest.mark.parametrize("between,joined", [("A", True), ("The pretest went as planned.", False)])
def test_the_note_under_an_apa_figure_belongs_to_the_title_over_it(note_label, between, joined):
    note = "Note. Error bars show the standard error of the mean in each arm."
    page = [
        _region(1, "figure_title", "Figure 7", [118, 214, 190, 228]),
        _region(2, "text", "Flow of Participants Through the Trial", [119, 244, 480, 260]),
        _region(3, "image", bbox=[118, 280, 880, 480], image_b64="fig"),
        _region(4, "text", between, [118, 490, 880, 505]),
        _region(5, "image", bbox=[118, 510, 880, 700], image_b64="fig"),
        _region(6, note_label, note, [118, 715, 880, 760]),
    ]

    contents, _body, _notes = _parse([page])

    caption = next(figure.caption for figure in contents.figures if figure.label == "7")
    title = "Figure 7\nFlow of Participants Through the Trial"
    assert caption == (f"{title}\n{note}" if joined else title)


@pytest.mark.parametrize(
    "text,label_box,box,figure",
    [
        # The last line of a sentence began with the label.
        ("adapted from [16] illustrates the flow of participants.", 0, 0, 0),
        # The paragraph stands further right, or lower, or has no figure beside it.
        (_DESCRIPTION, 0, [180, 444, 890, 520], 0),
        (_DESCRIPTION, 0, [108, 490, 890, 560], 0),
        # The label is all that is printed under the figure.
        (_DESCRIPTION, 0, [108, 462, 890, 540], 0),
        (_DESCRIPTION, 0, 0, [107, 700, 893, 900]),
        # The figure over the next column is not this one.
        (_DESCRIPTION, [110, 432, 160, 445], [108, 444, 480, 520], [520, 107, 893, 420]),
    ],
)
def test_other_paragraphs_under_a_bare_label_stay_body(text, label_box, box, figure):
    page = [
        _region(0, "image", bbox=figure or [107, 107, 893, 420], image_b64="fig"),
        _region(1, "figure_title", "Fig. 1.", label_box or [110, 432, 160, 445]),
        _region(2, "text", text, box or [108, 444, 890, 520]),
    ]

    _contents, body, _notes = _parse([page])

    assert text in body


def test_body_paragraph_under_a_finished_caption_stays_body():
    page = [
        _region(0, "image", bbox=[100, 100, 900, 500], image_b64="fig"),
        _region(1, "figure_title", "Figure 2. Flow of participants.", [100, 510, 600, 525]),
        _region(2, "text", _PARAGRAPH, [100, 530, 900, 600]),
    ]

    contents, body, _notes = _parse([page])

    assert contents.figures[0].caption == "Figure 2. Flow of participants."
    assert any(text.startswith("The cohort was followed") for text in body)


def test_capitalised_heading_under_an_unfinished_caption_is_not_joined():
    """An appendix: a caption without a full stop, then the next appendix's
    heading read as a caption region directly under it."""
    page = [
        _region(0, "image", bbox=[119, 105, 479, 284], image_b64="fig"),
        _region(1, "figure_title", "Figure D5: A larger woven basket", [119, 290, 479, 305]),
        _region(2, "figure_title", "Appendix E\nTextiles and Clothing", [119, 310, 479, 340]),
    ]

    contents, _body, _notes = _parse([page])

    assert contents.figures[0].caption == "Figure D5: A larger woven basket"


_LEFT_COLUMN = [87, 480, 487, 560]
_RIGHT_COLUMN = [512, 480, 912, 558]


@pytest.mark.parametrize(
    "first_half",
    ["Fig. 1 Setup of the trial. a Overview of", "Fig. 1 Setup of the trial. a Overview."],
    ids=["mid-sentence", "finished sentence"],
)
def test_second_column_under_a_figure_narrower_than_the_caption_joins_it(first_half):
    """The figure is centred over a caption that is set in two full columns."""
    second_half = "The object. b Timing of the stimuli"
    page = [
        _region(0, "image", bbox=[220, 100, 780, 465], image_b64="fig"),
        _region(1, "figure_title", first_half, _LEFT_COLUMN),
        _region(2, "figure_title", second_half, _RIGHT_COLUMN),
    ]

    contents, body, _notes = _parse([page])

    (figure,) = contents.figures
    assert figure.caption == f"{first_half}\n{second_half}"
    assert body == []


def test_a_second_column_taken_for_body_text_joins_when_the_sentence_reads_on():
    page = [
        _region(0, "image", bbox=[220, 100, 780, 465], image_b64="fig"),
        _region(1, "text", "Fig. 1 | Setup. a Training works best when it falls in", _LEFT_COLUMN),
        _region(2, "text", "the window. b Timing of the stimuli.", _RIGHT_COLUMN),
    ]

    contents, body, _notes = _parse([page])

    assert contents.figures[0].caption.endswith("falls in\nthe window. b Timing of the stimuli.")
    assert body == []


@pytest.mark.parametrize(
    ("first_half", "second_half"),
    [
        ("Fig. 1 | Setup. a, Overview of the task.", "b, Timing of the stimuli in a trial."),
        ("Fig. 1 Cell viability. Cells were treated with", "DMSO as control. Bars show errors."),
        ("Fig. 1 Exported data. The box marks the time value", "(14987 ms). It is subtracted."),
    ],
    ids=["next panel letter", "sentence stops at a small word", "bracket"],
)
def test_a_second_column_taken_for_body_text_joins_without_a_small_letter(first_half, second_half):
    page = [
        _region(0, "chart", bbox=[90, 100, 910, 465], image_b64="fig"),
        _region(1, "figure_title", first_half, _LEFT_COLUMN),
        _region(2, "text", second_half, _RIGHT_COLUMN),
    ]

    contents, body, _notes = _parse([page])

    assert contents.figures[0].caption == f"{first_half}\n{second_half}"
    assert body == []


@pytest.mark.parametrize(
    "paragraph",
    ["2. Participants completed four blocks of trials.", "C. elegans worms were grown on plates."],
    ids=["numbered list", "species"],
)
def test_a_paragraph_that_opens_like_a_panel_or_a_number_stays_body(paragraph):
    title = "Fig. 1 Setup. A Overview. B Timing"
    page = [
        _region(0, "chart", bbox=[90, 100, 910, 465], image_b64="fig"),
        _region(1, "figure_title", title, _LEFT_COLUMN),
        _region(2, "text", paragraph, _RIGHT_COLUMN),
    ]

    contents, body, _notes = _parse([page])

    assert contents.figures[0].caption == title
    assert body == [paragraph]


def test_the_next_column_of_the_text_beside_a_table_title_stays_body():
    """A wide table ends above the title of the next one, and the text under that table
    goes on at the head of the next column (10.1186/s40359-026-05611-1, p. 6)."""
    title = "Table 4 Differences between coefficients across"
    page = [
        _region(0, "table", _TABLE, [90, 348, 904, 497]),
        _region(1, "figure_title", title, [89, 550, 456, 564]),
        _region(2, "table", _TABLE, [90, 570, 488, 737]),
        _region(3, "text", "Results were unchanged, with distress", [88, 804, 491, 913]),
        _region(4, "text", "remaining a significant correlate.", [505, 547, 906, 577]),
    ]

    contents, body, _notes = _parse([page])

    assert contents.tables[1].caption == title
    assert body == ["Results were unchanged, with distress remaining a significant correlate."]


@pytest.mark.parametrize(
    ("table_box", "is_title"),
    [([90, 112, 910, 280], True), ([90, 112, 488, 280], False)],
    ids=["one table under both", "table in the first column"],
)
def test_a_table_title_that_stops_at_a_comma_goes_on_beside(table_box, is_title):
    title = "Table 1 Variables analyzed at each center, with glucose (above 200 mg/dL),"
    rest = "Glasgow coma scale (GCS), and mortality in children"
    page = [
        _region(0, "figure_title", title, [90, 70, 488, 108]),
        _region(1, "text", rest, [509, 70, 910, 98]),
        _region(2, "table", _TABLE, table_box),
    ]

    contents, body, _notes = _parse([page])

    (table,) = contents.tables
    assert table.caption == (f"{title}\n{rest}" if is_title else title)
    assert body == ([] if is_title else [rest])


def test_a_second_column_that_names_graph_a_stays_in_the_caption():
    """ "Graph A" can open the caption of another float, "graph A shows" cannot."""
    first_half = "Fig. 1 Growth in both media, where"
    second_half = "graph A shows the first medium and graph B the second."
    page = [
        _region(0, "image", bbox=[90, 100, 910, 465], image_b64="fig"),
        _region(1, "figure_title", first_half, _LEFT_COLUMN),
        _region(2, "figure_title", second_half, _RIGHT_COLUMN),
    ]

    contents, _body, _notes = _parse([page])

    assert contents.figures[0].caption == f"{first_half}\n{second_half}"


_PANELS = [
    ("image", "", [90, 100, 480, 465]),
    ("image", "", [520, 100, 910, 465]),
]


def test_second_column_that_reads_on_under_a_row_of_panels_joins_the_caption():
    """No panel reaches over the gap between the columns; the sentence does."""
    page = [
        *(
            _region(i, label, text, box, image_b64="fig")
            for i, (label, text, box) in enumerate(_PANELS)
        ),
        _region(2, "figure_title", "Fig. 1 Mean reaction time in the first and the", _LEFT_COLUMN),
        _region(3, "figure_title", "second experiment. Bars show errors", _RIGHT_COLUMN),
    ]

    contents, body, _notes = _parse([page])

    (figure,) = contents.figures
    assert figure.caption.endswith("the\nsecond experiment. Bars show errors")
    assert body == []


def test_second_column_that_reads_on_joins_the_caption_with_no_figure_over_it():
    """The panel on the right ends far above the caption."""
    page = [
        _region(0, "chart", bbox=[90, 100, 569, 465], image_b64="fig"),
        _region(1, "chart", bbox=[626, 100, 882, 300], image_b64="fig"),
        _region(2, "figure_title", "Fig. 1 Contacts. A Layout. B Chromatin contact", _LEFT_COLUMN),
        _region(3, "figure_title", "maps before and after. The red line shows it", _RIGHT_COLUMN),
    ]

    contents, body, _notes = _parse([page])

    (figure,) = contents.figures
    assert figure.caption.endswith(
        "B Chromatin contact\nmaps before and after. The red line shows it"
    )
    assert body == []


def test_second_column_of_the_caption_over_it_is_not_given_to_the_one_beside_it():
    page = [
        _region(0, "chart", bbox=[90, 100, 480, 465], image_b64="left"),
        _region(1, "chart", bbox=[520, 100, 910, 440], image_b64="right"),
        _region(2, "figure_title", "Fig. 1 Growth of the treated cells", [90, 480, 487, 510]),
        _region(3, "figure_title", "Fig. 2 Growth of the", [512, 450, 912, 465]),
        _region(4, "figure_title", "untreated cells in the same medium", [512, 480, 912, 510]),
    ]

    contents, _body, _notes = _parse([page])

    assert [figure.caption for figure in contents.figures] == [
        "Fig. 1 Growth of the treated cells",
        "Fig. 2 Growth of the\nuntreated cells in the same medium",
    ]


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Fig. 1 Survival of the treated group.", "Survival curves of the control group"),
        ("Fig. 1 The square before the fire", "The same square five years later"),
        ("Fig. 1 Synthesis of the", "Scheme 2 Synthesis of the second compound"),
    ],
    ids=["finished caption", "title without a full stop", "another kind of float"],
)
def test_the_unnumbered_caption_of_a_figure_beside_another_stays_apart(left, right):
    page = [
        *(
            _region(i, label, text, box, image_b64="fig")
            for i, (label, text, box) in enumerate(_PANELS)
        ),
        _region(2, "figure_title", left, _LEFT_COLUMN),
        _region(3, "figure_title", right, _RIGHT_COLUMN),
    ]

    contents, _body, _notes = _parse([page])

    assert contents.figures[0].caption == left


def test_body_text_under_the_second_of_two_figures_stays_body():
    """The figures end at the gap between the columns: each has a column of its own."""
    title = "Figure 1. Distribution of lesion sizes across cohorts"
    paragraph = "in the second experiment, participants completed four blocks of trials."
    page = [
        *(
            _region(i, label, text, box, image_b64="fig")
            for i, (label, text, box) in enumerate(_PANELS)
        ),
        _region(2, "figure_title", title, _LEFT_COLUMN),
        _region(3, "text", paragraph, _RIGHT_COLUMN),
    ]

    contents, body, _notes = _parse([page])

    assert contents.figures[0].caption == title
    assert paragraph in body


def test_short_body_paragraph_beside_a_column_wide_caption_stays_body():
    """The figure spans the page, its title only the left column. The title has no
    full stop, but the capitalised paragraph beside it does not go on from it."""
    title = "Figure 1. Distribution of lesion sizes across cohorts"
    paragraph = "In the second experiment, participants completed four blocks of trials."
    page = [
        _region(0, "image", bbox=[80, 80, 920, 450], image_b64="fig"),
        _region(1, "figure_title", title, [80, 460, 480, 520]),
        _region(2, "text", _PARAGRAPH, [80, 540, 480, 700]),
        _region(3, "text", paragraph, [510, 460, 920, 530]),
    ]

    contents, body, _notes = _parse([page])

    assert contents.figures[0].caption == title
    assert paragraph in body


_TITLE = "Figure 1 Change in total score from intake to discharge"


@pytest.mark.parametrize(
    ("label", "note"),
    [
        ("figure_title", "Note: Negative values indicate improvement."),
        ("text", "Notes. Error bars represent the standard error."),
        ("text", "Panel A: Scores by group. Panel B: Scores by age."),
        ("vision_footnote", "Mean score by year of training, before and after the course."),
    ],
)
def test_the_note_under_a_figure_caption_is_part_of_it(label, note):
    page = [
        _region(0, "image", bbox=[90, 100, 900, 440], image_b64="fig"),
        _region(1, "figure_title", _TITLE, [90, 450, 600, 465]),
        _region(2, label, note, [90, 467, 900, 500]),
    ]

    contents, body, notes = _parse([page])

    (figure,) = contents.figures
    assert figure.caption == f"{_TITLE}\n{note}"
    assert body == notes == []


_SENTENCES = "Nominal 95% prediction intervals of the fitted curves. Red points were left out."


def test_the_sentences_under_a_figure_title_belong_to_the_caption():
    """Two boxes around lines printed close together overlap a little."""
    page = [
        _region(0, "image", bbox=[155, 138, 855, 721], image_b64="fig"),
        _region(1, "figure_title", _TITLE, [94, 733, 427, 746]),
        _region(2, "figure_title", _SENTENCES, [93, 739, 914, 818]),
        _region(3, "text", _PARAGRAPH, [93, 840, 498, 910]),
    ]

    contents, body, _notes = _parse([page])

    (figure,) = contents.figures
    assert figure.caption == f"{_TITLE}\n{_SENTENCES}"
    assert body == [_PARAGRAPH]


@pytest.mark.parametrize(
    ("text", "is_legend"),
    [
        ("Abbreviations: CI, confidence interval; SE, standard error.", True),
        ("*Note. Higher scores mean less distress.", True),
        ("A–B Maps of the clusters in both groups.", True),
        ("P3 and P4 lie on opposite sides of the front.", False),
        ("A Bayesian model shows the same.", False),
    ],
)
def test_the_sentences_under_a_finished_title_say_what_they_are(text, is_legend):
    """Layout can take a paragraph of the text under a caption for a caption, too."""
    title = f"{_TITLE}."
    page = [
        _region(0, "image", bbox=[155, 138, 855, 721], image_b64="fig"),
        _region(1, "figure_title", title, [94, 733, 427, 746]),
        _region(2, "figure_title", text, [94, 748, 914, 818]),
    ]

    contents, body, _notes = _parse([page])

    assert contents.figures[0].caption == (f"{title}\n{text}" if is_legend else title)
    assert body == ([] if is_legend else [text])


@pytest.mark.parametrize(
    ("text", "box", "next_figure"),
    [
        ("Appendix E\nTextiles and Clothing", [94, 748, 427, 778], None),
        (_SENTENCES, [300, 748, 914, 778], None),
        (_SENTENCES, [94, 748, 914, 778], [94, 785, 914, 950]),
    ],
    ids=["heading", "indented", "title of the next figure"],
)
def test_other_caption_regions_under_a_figure_title_stay_apart(text, box, next_figure):
    page = [
        _region(0, "image", bbox=[155, 138, 855, 721], image_b64="fig"),
        _region(1, "figure_title", _TITLE, [94, 733, 427, 746]),
        _region(2, "figure_title", text, box),
    ]
    if next_figure:
        page.append(_region(3, "image", bbox=next_figure, image_b64="next"))

    contents, _body, _notes = _parse([page])

    assert contents.figures[0].caption == _TITLE


_PANEL_TEXTS = [
    "(A) Power rose during stimulation.",
    "(B) Firing rates rose as well.",
    "(C and D) Phase locking by animal.",
    "(F) Accuracy in the long delay.",
    "(G) Response times in the long delay.",
]


@pytest.mark.parametrize("label", ["text", "vision_footnote", "figure_title"])
def test_the_paragraphs_under_a_title_that_go_through_the_panels_are_its_legend(label):
    page = [
        _region(0, "image", bbox=[90, 100, 900, 440], image_b64="fig"),
        _region(1, "figure_title", _TITLE, [90, 450, 600, 465]),
        *(
            _region(i + 2, label, text, [90, 466 + 15 * i, 900, 480 + 15 * i])
            for i, text in enumerate(_PANEL_TEXTS)
        ),
        _region(7, "text", _PARAGRAPH, [90, 542, 900, 600]),
    ]

    contents, body, notes = _parse([page])

    (figure,) = contents.figures
    assert figure.caption == "\n".join([_TITLE, *_PANEL_TEXTS])
    assert body == [_PARAGRAPH]
    assert notes == []


@pytest.mark.parametrize(
    ("title", "paragraph"),
    [
        (_TITLE, "(B) Firing rates rose as well."),
        (_TITLE, "(1) Firing rates rose as well."),
        ("Table 1 Change in total score", "(A) Power rose during stimulation."),
    ],
    ids=["no first panel", "numbered list", "table"],
)
def test_other_paragraphs_with_a_mark_in_brackets_are_no_legend(title, paragraph):
    page = [
        _region(0, "image", bbox=[90, 100, 900, 440], image_b64="fig"),
        _region(1, "figure_title", title, [90, 450, 600, 465]),
        _region(2, "text", paragraph, [90, 467, 900, 482]),
    ]

    _contents, body, _notes = _parse([page])

    assert paragraph in body


def test_a_joined_caption_keeps_the_styles_of_all_its_parts():
    parser = PDFParser(
        [
            [
                _region(0, "image", bbox=[90, 100, 900, 440], image_b64="fig"),
                _region(1, "figure_title", _TITLE, [90, 450, 600, 465])
                | {"_styled": _TITLE.replace("Figure 1", "<b>Figure 1</b>")},
                _region(2, "vision_footnote", "Note. Bars show errors.", [90, 467, 900, 500])
                | {"_styled": "<i>Note</i>. Bars show errors."},
            ]
        ]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [])
    parser.create_content_sections(contents)

    (caption,) = contents.sentences
    assert "<b>Figure 1</b>" in caption.styled_source
    assert "<i>Note</i>" in caption.styled_source


@pytest.mark.parametrize(
    ("caption", "label", "note"),
    [
        (f"{_TITLE}.", "vision_footnote", "Mean score by year of training."),
        (_TITLE, "vision_footnote", "* Present address: Example University."),
        (_TITLE, "text", "Mean score by year of training."),
        ("Table 1 Change in total score", "vision_footnote", "Note: Values are means."),
    ],
    ids=["finished caption", "marked footnote", "body text", "table"],
)
def test_other_text_under_a_caption_is_not_its_note(caption, label, note):
    page = [
        _region(0, "image", bbox=[90, 100, 900, 440], image_b64="fig"),
        _region(1, "figure_title", caption, [90, 450, 600, 465]),
        _region(2, label, note, [90, 467, 900, 500]),
    ]

    _contents, body, notes = _parse([page])

    assert note in [*body, *notes]


@pytest.mark.parametrize(
    ("note_box", "is_note"),
    [([225, 442, 775, 480], True), ([120, 442, 880, 480], False)],
    ids=["as wide as the figure", "as wide as the page"],
)
def test_a_note_in_the_body_text_is_no_wider_than_the_figure(note_box, is_note):
    title = "Figure 1. The graph G and its minimal spanning tree."
    note = "Note. The converse of Theorem 2.3 fails for infinite graphs."
    page = [
        _region(0, "image", bbox=[250, 100, 490, 400], image_b64="left"),
        _region(1, "image", bbox=[510, 100, 750, 400], image_b64="right"),
        _region(2, "figure_title", title, [250, 410, 600, 425]),
        _region(3, "text", note, note_box),
    ]

    contents, body, _notes = _parse([page])

    assert contents.figures[0].caption == (f"{title}\n{note}" if is_note else title)
    assert body == ([] if is_note else [note])


_BESIDE_THE_FIGURE = [600, 380, 900, 440]


def _title_over_a_figure(title, label, note, box):
    return [
        _region(0, "figure_title", title, [90, 100, 600, 115]),
        _region(1, "chart", bbox=[90, 135, 580, 440], image_b64="fig"),
        _region(2, label, note, box),
    ]


@pytest.mark.parametrize(
    "box", [_BESIDE_THE_FIGURE, [90, 450, 580, 490]], ids=["beside the figure", "under the figure"]
)
def test_the_note_at_the_figure_under_a_title_belongs_to_the_caption(box):
    note = "Mean score by year of training, before and after the course."

    contents, body, notes = _parse([_title_over_a_figure(_TITLE, "vision_footnote", note, box)])

    (figure,) = contents.figures
    assert figure.caption == f"{_TITLE}\n{note}"
    assert body == notes == []


@pytest.mark.parametrize(
    ("title", "label", "note", "box"),
    [
        (f"{_TITLE}.", "vision_footnote", "Mean score by year of training.", _BESIDE_THE_FIGURE),
        (_TITLE, "vision_footnote", "* Present address: Example University.", _BESIDE_THE_FIGURE),
        (_TITLE, "text", "Mean score by year of training.", _BESIDE_THE_FIGURE),
        (_TITLE, "vision_footnote", "Doe et al. Example Journal", [740, 380, 900, 440]),
    ],
    ids=["finished caption", "marked footnote", "body text", "further away"],
)
def test_other_text_at_a_figure_is_not_its_note(title, label, note, box):
    contents, body, notes = _parse([_title_over_a_figure(title, label, note, box)])

    assert contents.figures[0].caption == title
    assert note in [*body, *notes]


_TABLE = "| Test | Result |\n|---|---|\n| Bartlett | p < .001 |"


@pytest.mark.parametrize(
    "others",
    [
        [_region(3, "table", _TABLE, [600, 135, 900, 375])],
        [_region(3, "vision_footnote", "Scores range from 0 to 40.", [90, 450, 580, 490])],
    ],
    ids=["nearer to a table", "one of two"],
)
def test_a_note_at_a_figure_that_may_not_be_its_own_stays_a_note(others):
    note = "Mean score by year of training, before and after the course."
    page = _title_over_a_figure(_TITLE, "vision_footnote", note, _BESIDE_THE_FIGURE)

    contents, _body, _notes = _parse([[*page, *others]])

    assert contents.figures[0].caption == _TITLE


@pytest.mark.parametrize("over_the_first", [True, False])
def test_the_note_of_the_next_figure_is_not_given_to_the_caption_over_it(over_the_first):
    """Captions stand below their figures here: a figure stands over the first
    caption, or a caption under the second figure."""
    note = "Error bars show one standard deviation of the mean"
    page = [
        _region(1, "figure_title", "Fig. 1 Study area and sampling sites", [100, 410, 500, 425]),
        _region(2, "image", bbox=[100, 450, 900, 800], image_b64="2"),
    ]
    if over_the_first:
        page.insert(0, _region(0, "image", bbox=[100, 60, 900, 400], image_b64="1"))
        page.append(_region(3, "vision_footnote", note, [100, 806, 600, 820]))
    else:
        title = "Fig. 2 Yield of wheat by treatment."
        page.append(_region(3, "figure_title", title, [100, 806, 500, 818]))
        page.append(_region(4, "vision_footnote", note, [100, 822, 600, 835]))

    contents, _body, notes = _parse([page])

    assert not any(note in (figure.caption or "") for figure in contents.figures)
    assert notes == [note]


@pytest.mark.parametrize(
    ("first_half", "second_half", "native", "caption"),
    [
        ("Fig. 1 An over-", "view of the trial", True, "Fig. 1 An overview of the trial"),
        (
            "Fig. 1 Six months of follow-",
            "up in both arms",
            False,
            "Fig. 1 Six months of follow-up in both arms",
        ),
        ("Fig. 1 Count of T-", "Bet cells by group", True, "Fig. 1 Count of T-Bet cells by group"),
    ],
    ids=["wrapped word", "hyphen that OCR read", "hyphen before a capital"],
)
def test_a_hyphen_between_two_columns(first_half, second_half, native, caption):
    """In native text, the hyphen at the end of a region is pdfium's mark of a wrapped
    word. OCR does not mark a wrapped word, so its hyphen can be a printed one."""
    page = [
        _region(0, "image", bbox=[220, 100, 780, 465], image_b64="fig"),
        _region(1, "figure_title", first_half, _LEFT_COLUMN) | {"_native_text_used": native},
        _region(2, "figure_title", second_half, _RIGHT_COLUMN) | {"_native_text_used": native},
    ]

    contents, _body, _notes = _parse([page])

    assert contents.figures[0].caption.replace("\n", "") == caption


def test_two_captions_side_by_side_stay_apart():
    page = [
        _region(0, "image", bbox=[60, 100, 480, 400], image_b64="left"),
        _region(1, "image", bbox=[520, 100, 940, 400], image_b64="right"),
        _region(2, "figure_title", "Figure 1. Left panel results by", [60, 410, 480, 430]),
        _region(3, "figure_title", "Figure 2. Right panel results.", [520, 410, 940, 430]),
    ]

    contents, _body, _notes = _parse([page])

    assert sorted(figure.caption for figure in contents.figures) == [
        "Figure 1. Left panel results by",
        "Figure 2. Right panel results.",
    ]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#134: a legend printed in an L shape around its figure is not joined; its "
        "first half goes to the body text"
    ),
)
def test_l_shaped_legend_around_a_figure_is_one_caption():
    """A scanned page: the legend begins left of the figure and goes on below it."""
    page = [
        _region(0, "image", bbox=[360, 100, 920, 480], image_b64="fig3"),
        _region(
            1,
            "figure_title",
            "Fig. 3 A genetic pathway controlling early segmentation in larval",
            [60, 410, 340, 560],
        ),
        _region(
            2,
            "figure_title",
            "development of wild-type and mutant embryos stained with antibody.",
            [360, 490, 920, 560],
        ),
    ]

    contents, body, _notes = _parse([page])

    (figure,) = contents.figures
    assert figure.label == "3"
    assert figure.caption.startswith("Fig. 3 A genetic pathway")
    assert figure.caption.endswith("stained with antibody.")
    assert not any("genetic pathway" in text for text in body)
    assert not any("stained with antibody" in text for text in body)
