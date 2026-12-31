"""Printed figure/table labels and resolving in-text mentions by them.

A float's label is what its caption prints after the word ("3.1", "S2",
"A1", "IV"). A mention resolves by label when any float of its kind has one,
or by the number that is left for a float without one, else by position;
every mention yields a row, with no target when it names no float or two.
"""

import time

import pandas as pd
import pytest

from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperFigure,
    PaperSection,
    PaperSentence,
    PaperTable,
    Provenance,
)
from bibr.structure.float_labels import (
    caption_label,
    is_supplementary_label,
    label_element_label,
    named_otherwise,
    normalize_label,
    opening_label,
)
from bibr.structure.xref_utils import detect_caption_xrefs, detect_xrefs


@pytest.mark.parametrize(
    ("caption", "kind", "label"),
    [
        ("Table 3.1. Descriptive statistics", "table", "3.1"),
        ("Table S2: Robustness checks", "table", "S2"),
        ("Figure A1. Sensitivity", "figure", "A1"),
        ("TABLE IV", "table", "IV"),
        ("Table C Appendix items", "table", "C"),
        ("Supplementary Table 4. Items", "table", "S4"),
        ("Suppl. Fig. 4 Traces", "figure", "S4"),
        ("Supplementary Table S4. Items", "table", "S4"),
        ("Table S 1. Items", "table", "S1"),
        ("Fig. 2a Panel", "figure", "2a"),
        ("Table 3 (Continued)", "table", "3"),
        ("Table 2 - Results by condition", "table", "2"),
        # No label: none printed, the other kind's word, a year, prose.
        ("Table showing the results", "table", None),
        ("Table 2. Values", "figure", None),
        ("Table 2019 statistics", "table", None),
        ("table civil", "table", None),
        (None, "table", None),
        # An eLife supplement is not its parent: no duplicate "1".
        ("Figure 1—figure supplement 1. Controls", "figure", None),
        ("Table 2—source data 1", "table", None),
    ],
)
def test_caption_label(caption, kind, label):
    assert caption_label(caption, kind) == label


@pytest.mark.parametrize(
    ("text", "kind", "label"),
    [
        ("Table 2", "table", "2"),
        ("Fig. 3.", "figure", "3"),
        ("S1", "table", "S1"),
        ("S1 Table", "table", "S1"),
        ("Supplementary Table 1", "table", "S1"),
        ("2", "figure", "2"),
        ("Scheme 1", "figure", None),
        ("Figure 1—figure supplement 1", "figure", None),
    ],
)
def test_label_element_label(text, kind, label):
    assert label_element_label(text, kind) == label


@pytest.mark.parametrize(
    ("text", "label"),
    [
        # A caption goes on with a title, or ends with its label.
        ("Figure 2. Mean scores by condition", "2"),
        ("Fig. 3 Kaplan–Meier survival curves", "3"),
        ("Fig. 2\u2002\u2009Example interface", "2"),
        ("FIGURE 1\u202f|\u202fLegend on next page.", "1"),
        ("Fig. 5 (See legend on previous page.)", "5"),
        ("Fig. 4 (A) Response to treatment", "4"),
        ("Fig. 2 a–c Representative images", "2"),
        ("Figure 3: “Yes” responses", "3"),
        ("Figure 3: the task and its stimuli", "3"),
        ("Fig. 2. (continued on next page)", "2"),
        ("Figure 2. A comparison of both groups", "2"),
        ("Figure S1. Sensitivity", "S1"),
        ("Figure 4", "4"),
        ("Figure 4.", "4"),
        # A sentence about the figure goes on in lower case or closes a bracket.
        ("Figure 2 shows the mean scores", None),
        ("Figures 2 and 3 show the scores", None),
        ("Figure 2 (left) shows the scores", None),
        ("Fig. 2 (A) shows the scores", None),
        ("Fig. 2 B shows the scores", None),
        ("Fig. 2 A and B show the scores", None),
        ("Fig. 3). Table 1 summarizes the studies", None),
        ("Fig. 2 G). Marker genes assigned these cells", None),
        ("Fig. 3, taken at a lower magnification", None),
        # It also names panels and ranges, or prints the word in lower case.
        ("Fig. 2A. The visible shift", None),
        ("Figs. S5–S8). The model", None),
        ("figure 3. The groups differ", None),
        ("Table 2. Mean scores", None),
    ],
)
def test_only_a_text_that_opens_a_caption_gives_its_label(text, label):
    assert opening_label(text, "figure") == label


def test_a_long_list_of_panels_after_a_label_is_read_in_linear_time():
    start = time.perf_counter()
    assert opening_label("Fig. 2 " + "(a)-" * 26 + "xy", "figure") is None
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize(
    ("caption", "otherwise"),
    [
        ("Scheme 2 Synthesis of the particles", True),
        ("Graphical abstract", True),
        ("Table 3. Participants", True),
        ("Figure 1—figure supplement 1. Controls", True),
        ("Extended Data Fig. 1 Controls", True),
        ("Appendix Figure A1: Controls", True),
        ("Рис. 1. Схема", True),
        (None, False),
        ("Figure: Mean scores", False),
        # Text inside the figure that was taken for its caption.
        ("High-Frequency words", False),
        ("Box plots of the scores", False),
    ],
)
def test_a_caption_without_a_label_can_name_something_else(caption, otherwise):
    assert named_otherwise(caption) is otherwise


def test_labels_compare_case_insensitively_without_whitespace():
    assert normalize_label("S 2") == normalize_label("s2")
    assert is_supplementary_label("S2") and is_supplementary_label("s1.3")
    assert not is_supplementary_label("SA") and not is_supplementary_label("3")


def _sent(text: str) -> list[PaperSentence]:
    return [PaperSentence(text_id=1, text=text, section_id=1, paragraph_id=1)]


def _table(table_id: int, label: str | None = None, page: int | None = None) -> PaperTable:
    return PaperTable(
        table_id=table_id,
        df=pd.DataFrame(),
        tbl_html="",
        section_id=1,
        page_number=page,
        label=label,
    )


def _figure(figure_id: int, label: str | None = None, page: int | None = None) -> PaperFigure:
    return PaperFigure(
        figure_id=figure_id,
        section_id=1,
        image_b64=None,
        caption=None,
        page_number=page,
        label=label,
    )


def _links(text, tables=(), figures=()):
    return [
        (xref.xref_type, xref.xref_id, xref.tier)
        for xref in detect_xrefs(_sent(text), list(tables), list(figures))
    ]


@pytest.mark.parametrize(
    ("kind", "word"),
    [
        ("figure", word)
        for word in (
            "Figura",
            "Abb.",
            "Abbildung",
            "Рисунок",
            "Рис.",
            "Ryc.",
            "Rys.",
            "Gambar",
            "図",
            "图",
        )
    ]
    + [
        ("table", word)
        for word in (
            "Tabla",
            "Tabela",
            "Tableau",
            "Tabelle",
            "Tabella",
            "Quadro",
            "Cuadro",
            "Tab.",
            "Таблица",
            "Табл.",
            "表",
            "Tablica",
        )
    ],
)
def test_caption_element_and_prose_share_float_words(kind, word):
    marker = f"{word} 3"
    assert caption_label(f"{marker}. Results", kind) == "3"
    assert label_element_label(marker, kind) == "3"
    sentence = f"({marker.lower()})"
    (xref,) = detect_xrefs(_sent(sentence), [_table(7, "3")], [_figure(9, "3")])
    assert xref.xref_type == kind
    assert xref.xref_id == (7 if kind == "table" else 9)
    assert sentence[xref.start : xref.end] == marker.lower()


@pytest.mark.parametrize(
    "text", ["Tablas 1 y 2", "Tabelas 1 e 2", "в таблице 1 и 2", "见表１、２所示"]
)
def test_multilingual_lists(text):
    assert _links(text, [_table(8, "1"), _table(7, "2")]) == [
        ("table", 8, "label"),
        ("table", 7, "label"),
    ]


def test_multilingual_boundaries():
    assert _links("на подписи. конфигурация 1. desfigura 2. арис. 2. 表明了") == []
    assert _links("結果は図２に示す", figures=[_figure(9, "2")]) == [("figure", 9, "label")]
    assert _links("参照PDF図２", figures=[_figure(9, "2")]) == [("figure", 9, "label")]


LABELLED = [
    _table(10, "1"),
    _table(11, "3.1"),
    _table(12, "3.2"),
    _table(13, "S2"),
    _table(14, "A1"),
    _table(15, "IV"),
    _table(16, "C"),
]


class TestResolveByLabel:
    @pytest.mark.parametrize(
        ("text", "target"),
        [
            ("Table 3.1 lists", 11),
            ("Table S2 lists", 13),
            ("Table s2 lists", 13),
            ("Table A1 lists", 14),
            ("Table IV lists", 15),
            ("Table C lists", 16),
            ("Supplementary Table 2 lists", 13),
        ],
    )
    def test_a_printed_label_finds_its_table(self, text, target):
        assert _links(text, LABELLED) == [("table", target, "label")]

    def test_a_dotted_list_and_range(self):
        assert _links("Tables 3.1 and 3.2 list", LABELLED) == [
            ("table", 11, "label"),
            ("table", 12, "label"),
        ]
        tables = [_table(1, "3.1"), _table(2, "3.2"), _table(3, "3.3")]
        assert [x[1] for x in _links("Tables 3.1–3.3 list", tables)] == [1, 2, 3]

    def test_the_number_is_not_the_id(self):
        # "Table 1" is table 10 here; a missed float shifts no later link.
        assert _links("Table 1 lists", LABELLED) == [("table", 10, "label")]

    def test_an_unmatched_label_keeps_its_row_without_target(self):
        assert _links("Table 9 lists", LABELLED) == [("table", 0, "label")]

    def test_a_label_two_floats_print_is_ambiguous(self):
        tables = [_table(1, "2"), _table(2, "2")]
        assert _links("Table 2 lists", tables) == [("table", 0, "label")]

    def test_an_unmerged_continuation_does_not_make_its_label_ambiguous(self):
        """A continued piece that was not merged repeats its float's label;
        the piece not marked as continued is the one the text means."""
        first, piece = _table(1, "2", page=3), _table(2, "2", page=4)
        first.caption, piece.caption = "Table 2. Results.", "Table 2 (continued)"
        assert _links("Table 2 lists", [first, piece]) == [("table", 1, "label")]
        figure, cont = _figure(1, "2"), _figure(2, "2")
        cont.caption = "FIGURE 2 (Cont.) Panels C and D."
        assert _links("Figure 2 shows", figures=[figure, cont]) == [("figure", 1, "label")]

    @pytest.mark.parametrize("caption", ["Table 3 continued", "Table 3. Cont.", "TABLE 3: Cont'd"])
    def test_a_caption_that_only_says_continued(self, caption):
        first, piece = _table(1, "3"), _table(2, "3")
        first.caption, piece.caption = "Table 3. Demographics.", caption
        assert _links("Table 3 lists", [first, piece]) == [("table", 1, "label")]

    def test_the_captioned_piece_can_come_last(self):
        """A figure split across pages can print its caption under the last
        piece and mark the earlier ones "Figure 3. Cont."."""
        cont, figure = _figure(1, "3", page=15), _figure(2, "3", page=16)
        cont.caption, figure.caption = "Figure 3. Cont.", "Figure 3. Four dendrograms."
        assert _links("Figure 3a shows", figures=[cont, figure]) == [("figure", 2, "label")]

    def test_continued_as_caption_prose_is_not_a_marker(self):
        """The unbracketed word counts only when the caption says nothing else."""
        first, second = _table(1, "3"), _table(2, "3")
        first.caption = "Table 3. Demographics."
        second.caption = "Table 3. Trials continued after the pilot."
        assert _links("Table 3 lists", [first, second]) == [("table", 0, "label")]

    def test_roman_and_arabic_labels_are_different_strings(self):
        assert _links("Table 4 lists", LABELLED) == [("table", 0, "label")]

    def test_a_lettered_list(self):
        tables = [_table(1, "II"), _table(2, "III")]
        assert [x[1] for x in _links("Tables II and III list", tables)] == [1, 2]

    def test_panel_letters_are_not_figures(self):
        figures = [_figure(1, "1"), _figure(2, "2")]
        assert _links("Fig. 2A, B and Figure 1b show", figures=figures) == [
            ("figure", 2, "label"),
            ("figure", 1, "label"),
        ]
        # A float printed as "1a" is found before its "1" would be.
        figures = [_figure(1, "1a"), _figure(2, "1b")]
        assert _links("Figure 1b shows", figures=figures) == [("figure", 2, "label")]

    def test_lettered_labels_after_a_lowercase_word_are_prose(self):
        assert _links("the table I made", LABELLED) == []

    def test_kinds_resolve_separately(self):
        assert _links("Figure S2 shows", LABELLED, [_figure(1, "1")]) == [
            ("supplementary", 2, None)
        ]


class TestSupplements:
    def test_an_s_label_no_float_carries_is_a_supplement(self):
        assert _links("Table S5 lists", LABELLED) == [("supplementary", 5, None)]
        assert _links("Table S5 lists", [_table(1)]) == [("supplementary", 5, None)]

    @pytest.mark.parametrize("tables", [LABELLED, [_table(1), _table(2), _table(3), _table(4)]])
    def test_supplementary_table_4_is_one_supplementary_row(self, tables):
        # Not also a "table" row pointing at the main Table 4.
        assert _links("Supplementary Table 4 lists", tables) == [("supplementary", 4, None)]

    @pytest.mark.parametrize("dash", ["-", "\u2010", "\u2011", "\u2012", "–", "\u2212"])
    def test_a_range_can_be_printed_with_any_dash(self, dash):
        tables = [_table(1, "1"), _table(2, "2"), _table(3, "3")]
        assert [x[1] for x in _links(f"Tables 1{dash}3 list", tables)] == [1, 2, 3]

    def test_s_prefixed_range_takes_the_prefix(self):
        tables = [_table(1, "S1"), _table(2, "S2"), _table(3, "S3")]
        assert [x[1] for x in _links("Tables S1–3 list", tables)] == [1, 2, 3]

    def test_named_supplements_without_a_label_still_link_nothing(self):
        assert _links("See Supplementary Materials and Supplementary Tables.", LABELLED) == [
            ("supplementary", 0, None),
            ("supplementary", 0, None),
        ]


class TestPositionFallback:
    def test_no_labels_means_the_number_is_a_position(self):
        # Page order, a float without a page first, then list order.
        figures = [_figure(20, page=2), _figure(21, page=1), _figure(22), _figure(23, page=2)]
        assert _links("Figures 1-5 show", figures=figures) == [
            ("figure", 22, "position"),
            ("figure", 21, "position"),
            ("figure", 20, "position"),
            ("figure", 23, "position"),
            ("figure", 0, "position"),
        ]

    def test_a_panel_mention_takes_its_figure_position(self):
        figures = [_figure(5), _figure(6)]
        assert _links("Fig. 2b shows", figures=figures) == [("figure", 6, "position")]

    def test_a_label_that_is_not_a_number_has_no_position(self):
        assert _links("Table 3.1 lists", [_table(1), _table(2), _table(3)]) == [
            ("table", 0, "position")
        ]

    def test_one_labelled_float_switches_the_kind_to_labels(self):
        # Two tables stand before table 2, so neither can be said to be table 1.
        tables = [_table(1), _table(2), _table(3, "2")]
        assert _links("Tables 1 and 2 list", tables) == [
            ("table", 0, "label"),
            ("table", 3, "label"),
        ]


class TestInferredNumber:
    """An unlabelled float gets the number its labelled neighbours leave open."""

    def test_the_only_figure_between_two_labelled_ones(self):
        figures = [_figure(1, "1", page=2), _figure(2, page=3), _figure(3, "3", page=5)]
        assert _links("Figure 2b and Figure 3 show", figures=figures) == [
            ("figure", 2, "position"),
            ("figure", 3, "label"),
        ]
        assert figures[1].label is None

    def test_before_the_first_and_after_the_last(self):
        tables = [_table(1), _table(2, "2"), _table(3)]
        assert _links("Tables 1–3 list", tables) == [
            ("table", 1, "position"),
            ("table", 2, "label"),
            ("table", 3, "position"),
        ]

    def test_as_many_numbers_as_figures_go_in_page_order(self):
        figures = [_figure(1, "1"), _figure(2, page=6), _figure(3, page=4), _figure(4, "4", page=7)]
        assert _links("Figures 2 and 3 show", figures=figures) == [
            ("figure", 3, "position"),
            ("figure", 2, "position"),
        ]

    def test_labels_outside_the_count_do_not_break_it(self):
        figures = [_figure(1), _figure(2, "S1"), _figure(3, "2a"), _figure(4, "2b"), _figure(5)]
        assert _links("Figures 1, 2b and 3 show", figures=figures) == [
            ("figure", 1, "position"),
            ("figure", 4, "label"),
            ("figure", 5, "position"),
        ]

    def test_a_scheme_is_no_figure(self):
        figures = [_figure(1, "1"), _figure(2), _figure(3), _figure(4, "3")]
        figures[1].caption = "Scheme 1 Synthesis of the particles"
        assert _links("Figure 2 shows", figures=figures) == [("figure", 3, "position")]
        assert _links("Figure 2 shows", figures=[*figures[:2], figures[3]]) == [
            ("figure", 0, "label")
        ]

    @pytest.mark.parametrize(
        ("bbox", "caption", "target"),
        [
            ((60, 190, 150, 280), None, 0),  # a portrait
            ((60, 190, 150, 280), "Tidal levels at the pier", 1),
            ((60, 190, 660, 480), None, 1),
        ],
    )
    def test_a_small_picture_without_a_caption_gets_no_number(self, bbox, caption, target):
        figures = [_figure(1, page=2), _figure(2, "2", page=3)]
        figures[0].provenance = [Provenance(page_no=2, bbox=bbox)]
        figures[0].caption = caption
        assert [x[1] for x in _links("Figure 1 shows", figures=figures)] == [target]

    @pytest.mark.parametrize(
        ("labels", "text"),
        [
            # More figures than numbers: one may be a panel or a logo.
            (["1", None, None, "3"], "Figures 1, 2 and 3 show"),
            # More numbers than figures: one was not extracted.
            (["1", None, "4"], "Figures 1, 2, 3 and 4 show"),
            (["1", None], "Figures 1, 2 and 3 show"),
            # No number is missing, or the text never mentions the one that is.
            (["1", None, "2"], "Figures 1, 2 and 9 show"),
            (["1", None, None, "4"], "Figures 1, 2 and 4 show"),
        ],
    )
    def test_no_number_when_the_neighbours_leave_a_choice(self, labels, text):
        figures = [_figure(k, label) for k, label in enumerate(labels, start=1)]
        assert "position" not in [tier for _type, _id, tier in _links(text, figures=figures)]

    @pytest.mark.parametrize(("page", "target"), [(8, 0), (9, 1)])
    def test_not_when_the_caption_is_printed_on_another_page(self, page, target):
        """The figure on page 9 was exported as a table; the one on page 8 is a
        code listing without a number."""
        sentences = [
            PaperSentence(1, "The rows are shaded in Figure 1.", 1, 1, page_number=9),
            PaperSentence(2, "Figure 1 Example of the exported data.", 1, 2, page_number=9),
        ]
        figures = [_figure(1, page=page), _figure(2, "2", page=12)]
        assert [x.xref_id for x in detect_xrefs(sentences, [], figures)] == [target, target]


class TestCaptions:
    """Figure 2 has a caption, and the paper has a note; both are rows of their own."""

    @staticmethod
    def _links(text, section_type=CanonicalSection.FIGURE):
        figures = [_figure(1, "1"), _figure(2, "2"), _figure(3, "3")]
        if section_type is CanonicalSection.FIGURE:
            figures[1].section_id = 2
        contents = PaperContents(
            sentences=[
                PaperSentence(1, "Table 1 is in the body.", 1, 1),
                PaperSentence(2, text, 2, 2),
            ],
            sections=[
                PaperSection(section_id=1, header="Results", level=1, parent_section_id=0),
                PaperSection(
                    section_id=2,
                    header="",
                    level=1,
                    parent_section_id=0,
                    section_type=section_type,
                    synthetic_kind=section_type.value,
                ),
            ],
            tables=[_table(1, "1")],
            links=[],
            sections_text={},
            figures=figures,
        )
        xrefs = detect_caption_xrefs(contents)
        assert {x.text_id for x in xrefs} <= {2}
        return [(x.xref_type, x.xref_id, x.contents) for x in xrefs]

    def test_a_caption_refers_to_others_and_not_to_itself(self):
        text = "Fig. 2 Growth. Groups as in Table 1 and Fig. 1b; see Table S4. Fig. 2A shows men."
        assert self._links(text) == [
            ("table", 1, "Table 1"),
            ("supplementary", 4, "Table S4"),
            ("figure", 1, "Fig. 1b"),
        ]
        assert self._links("Extended Data Fig. 3 | Growth.") == []

    def test_a_note_refers_to_figures_but_does_not_open_with_one(self):
        note = CanonicalSection.FOOTNOTE
        assert self._links("a Adjusted for age (Fig. 3).", note) == [("figure", 3, "Fig. 3")]
        assert self._links("Fig. 3 Growth of the two groups.", note) == []

    @pytest.mark.parametrize(
        ("text", "own"),
        [
            ("Fig. 2 Growth. Adapted from Smith et al., Figure 3.", False),
            ("Fig. 2 Growth. Reproduced from Figure 3 with permission.", False),
            ("Fig. 2 Growth. Data from Lee et al. ([15], Table 1).", False),
            ("Fig. 2 Growth. Data as reported (Lee et al. 2019, Table 1).", False),
            ("Fig. 2 Growth. Redrawn after Fig. 3 in ref. 14.", False),
            ("Fig. 2 Growth. The model is that of Fig. 3 in Lee et al. [14].", False),
            ("Fig. 2 Growth. Note: Taken from Figs. 1 and 3, Lee et al. (2013, p. 470).", False),
            ("Fig. 2 Growth of men (a), taken from Fig. 3 (p. 11), and women (b).", False),
            ("Fig. 2 Growth. Copied from Fig. 3, Lee & Kim, 2013.", False),
            ("Fig. 2 Growth. Values taken from Fig. 3, Group A only.", True),
            ("Fig. 2 Growth. Values taken from Fig. 3 (N = 11).", True),
            ("Fig. 2 Growth. Adapted from the values in Fig. 3.", True),
            ("Fig. 2 Growth. Samples were taken from the sites in Fig. 3.", True),
            ("Fig. 2 Growth. Data are from Lee et al. [15]. Colours as in Fig. 3.", True),
        ],
    )
    def test_a_figure_of_another_work_is_not_one_of_this_paper(self, text, own):
        assert bool(self._links(text)) == own


@pytest.mark.parametrize(
    ("caption", "kind", "label"),
    [
        # A preprint's supplement: "Sup." and named supplementary figures (#136).
        ("Sup. Fig. PSEUDOTIME. Pseudotime trajectory.", "figure", "PSEUDOTIME"),
        ("Sup. Fig. PSEUDOTIME2", "figure", "PSEUDOTIME2"),
        ("Sup. Fig. PT - Proximal tubule injury states", "figure", "PT"),
        ("Sup. Fig. COMP1 (a) Per-glomerulus module scores", "figure", "COMP1"),
        ("Sup. Table 1 – Patient characteristics", "table", "S1"),
        ("Sup. Fig. 2a", "figure", "S2a"),
        # A name is a label only after a supplement word, in capitals.
        ("Figure PSEUDO", "figure", None),
        ("SUPPLEMENTARY TABLE OF CONTENTS", "table", None),
        ("SUPPLEMENTARY FIGURE LEGENDS", "figure", None),
        ("Supplementary Figures and tables", "figure", None),
    ],
)
def test_named_and_abbreviated_supplementary_labels(caption, kind, label):
    assert caption_label(caption, kind) == label
