"""Heading levels read from the type a heading is printed in."""

import pytest

from bibr.paper_contents import CanonicalSection, PaperSection, Provenance
from bibr.structure.heading_styles import nest_below_introduction, nest_by_print
from bibr.structure.pdf_parser import PDFParser
from bibr.structure.section_classifier import classify_headers_batch
from bibr.structure.section_tree import assign_hierarchy_from_top_level, detect_study_markers

BIG = (14.0, 7, True)
MIDDLE = (12.0, 7, True)
SMALL = (10.0, 7, True)
ITALIC = (12.0, 7, False)
CENTRED = (12.0, 7, True, True)


def _sections(rows: list[tuple[str, tuple | None]]) -> list[PaperSection]:
    """Sections as the classifier and the rule by name and order leave them.

    A style without a fourth value is that of a heading at the left."""
    sections = []
    for index, (header, style) in enumerate(rows, start=1):
        section = PaperSection(
            section_id=index,
            header=header,
            level=2,
            parent_section_id=0,
            print_style=(*style, False)[:4] if style else None,
        )
        section.section_type, section.classification_score = classify_headers_batch([header])[0]
        if section.classification_score:
            exact = section.classification_score >= 1
            section.classification_source = "exact_alias" if exact else "substring_alias"
        sections.append(section)
    assign_hierarchy_from_top_level(sections, marker_ids=set(detect_study_markers(sections)))
    return sections


def _tree(rows: list[tuple[str, tuple | None]]) -> list[tuple[str, int, str]]:
    """Header, level and parent of every heading after both rules."""
    sections = _sections(rows)
    nest_by_print(sections, set(detect_study_markers(sections)))
    headers = {section.section_id: section.header for section in sections}
    return [(s.header, s.level, headers.get(s.parent_section_id or 0, "")) for s in sections]


def test_size_then_italics_give_three_levels():
    assert _tree(
        [
            ("Introduction", BIG),
            ("Methods", BIG),
            ("Participants", MIDDLE),
            ("Recruitment", ITALIC),
            ("Consent", ITALIC),
            ("Procedure", MIDDLE),
            ("Results", BIG),
            ("Main effects", MIDDLE),
        ]
    ) == [
        ("Introduction", 1, ""),
        ("Methods", 1, ""),
        ("Participants", 2, "Methods"),
        ("Recruitment", 3, "Participants"),
        ("Consent", 3, "Participants"),
        ("Procedure", 2, "Methods"),
        ("Results", 1, ""),
        ("Main effects", 2, "Results"),
    ]


def test_bold_and_semibold_of_one_size_are_two_levels():
    tree = _tree(
        [
            ("Methods", BIG),
            ("Data Collection", (10.0, 7, True)),
            ("Classroom Observations", (10.0, 6, True)),
            ("Video Interviews", (10.0, 6, True)),
            ("Results", BIG),
        ]
    )
    assert [level for _, level, _ in tree] == [1, 2, 3, 3, 1]


def test_capitals_are_a_level_where_the_parts_are_set_in_them():
    tree = _tree(
        [
            ("INTRODUCTION", SMALL),
            ("Earlier work", SMALL),
            ("METHODS", SMALL),
            ("Participants", SMALL),
            ("RESULTS", SMALL),
        ]
    )
    assert [level for _, level, _ in tree] == [1, 2, 1, 2, 1]


def test_an_acronym_is_not_a_heading_in_capitals():
    tree = _tree(
        [
            ("Methods", BIG),
            ("Cell culture", MIDDLE),
            ("ELISA", MIDDLE),
            ("Western blot", MIDDLE),
            ("Results", BIG),
        ]
    )
    assert [level for _, level, _ in tree] == [1, 2, 2, 2, 1]


def test_headings_in_one_type_are_on_one_level():
    """A review sets its topics like its introduction: none is inside it."""
    tree = _tree(
        [
            ("Introduction", SMALL),
            ("Repeat expansions in the population", SMALL),
            ("Penetrance", SMALL),
            ("Conclusions", SMALL),
            ("References", SMALL),
        ]
    )
    assert [level for _, level, _ in tree] == [1, 1, 1, 1, 1]


def test_a_study_holds_its_parts():
    assert _tree(
        [
            ("Introduction", BIG),
            ("Study 1", BIG),
            ("Method", MIDDLE),
            ("Participants", ITALIC),
            ("Results", MIDDLE),
            ("Discussion", MIDDLE),
            ("Study 2", BIG),
            ("Method", MIDDLE),
            ("Results", MIDDLE),
            ("General Discussion", BIG),
        ]
    ) == [
        ("Introduction", 1, ""),
        ("Study 1", 1, ""),
        ("Method", 2, "Study 1"),
        ("Participants", 3, "Method"),
        ("Results", 2, "Study 1"),
        ("Discussion", 2, "Study 1"),
        ("Study 2", 1, ""),
        ("Method", 2, "Study 2"),
        ("Results", 2, "Study 2"),
        ("General Discussion", 1, ""),
    ]


def test_a_part_is_never_inside_another_part():
    """One journal sets "Results" smaller than "Methods" by mistake."""
    tree = _tree(
        [
            ("Introduction", BIG),
            ("Methods", BIG),
            ("Participants", MIDDLE),
            ("Results", MIDDLE),
            ("Main effects", SMALL),
            ("Discussion", BIG),
        ]
    )
    assert [(level, parent) for _, level, parent in tree] == [
        (1, ""),
        (1, ""),
        (2, "Methods"),
        (1, ""),
        (2, "Results"),
        (1, ""),
    ]


def test_a_conclusion_may_be_inside_the_discussion():
    tree = _tree(
        [
            ("Methods", BIG),
            ("Results", BIG),
            ("Discussion", BIG),
            ("Limitations", MIDDLE),
            ("Conclusion", MIDDLE),
        ]
    )
    assert tree[-1] == ("Conclusion", 2, "Discussion")


def test_numbers_give_the_levels_where_a_paper_has_them():
    """Two levels in one type: the numbers know better."""
    tree = _tree(
        [
            ("1. Introduction", MIDDLE),
            ("2. Methods", MIDDLE),
            ("2.1 Participants", MIDDLE),
            ("2.2 Procedure", MIDDLE),
            ("3. Results", MIDDLE),
        ]
    )
    assert [level for _, level, _ in tree] == [1, 1, 2, 2, 1]


def test_numbers_that_start_again_in_every_part_are_not_the_papers():
    tree = _tree(
        [
            ("INTRODUCTION", BIG),
            ("METHODS", BIG),
            ("1. Research design", MIDDLE),
            ("2. Instruments", MIDDLE),
            ("1) Appetite", ITALIC),
            ("RESULTS", BIG),
            ("1. General characteristics", MIDDLE),
            ("DISCUSSION", BIG),
        ]
    )
    assert [(level, parent) for _, level, parent in tree] == [
        (1, ""),
        (1, ""),
        (2, "METHODS"),
        (2, "METHODS"),
        (3, "2. Instruments"),
        (1, ""),
        (2, "RESULTS"),
        (1, ""),
    ]


def test_back_matter_keeps_its_place_after_the_discussion():
    tree = _tree(
        [
            ("Methods", BIG),
            ("Participants", MIDDLE),
            ("Results", BIG),
            ("Discussion", BIG),
            ("Limitations", MIDDLE),
            ("Funding", SMALL),
            ("Data availability", SMALL),
            ("References", BIG),
        ]
    )
    assert [level for _, level, _ in tree] == [1, 2, 1, 1, 2, 1, 1, 1]


def test_methods_after_the_references_are_read_like_the_others():
    """Cell Press prints "STAR★METHODS" last, over parts in capitals."""
    tree = _tree(
        [
            ("INTRODUCTION", SMALL),
            ("RESULTS", SMALL),
            ("Prediction accuracy", SMALL),
            ("DISCUSSION", SMALL),
            ("REFERENCES", (7.0, 7, True)),
            ("STAR★METHODS", MIDDLE),
            ("METHOD DETAILS", SMALL),
            ("Simulation", SMALL),
        ]
    )
    assert tree[-3:] == [
        ("STAR★METHODS", 1, ""),
        ("METHOD DETAILS", 2, "STAR★METHODS"),
        ("Simulation", 3, "METHOD DETAILS"),
    ]


def test_the_title_and_boxes_before_the_introduction_do_not_count():
    tree = _tree(
        [
            ("A study of something", (24.0, 7, True)),
            ("Key points", (16.0, 7, True)),
            ("Abstract", MIDDLE),
            ("Introduction", MIDDLE),
            ("Methods", MIDDLE),
            ("Participants", SMALL),
        ]
    )
    assert [level for _, level, _ in tree[3:]] == [1, 1, 2]


def test_a_heading_without_a_type_stays_below_its_parent():
    """OCR read "Exclusions" from a picture; the section it belongs to moved."""
    tree = _tree(
        [
            ("Study 1", BIG),
            ("Methods", MIDDLE),
            ("Exclusions", None),
            ("Results", MIDDLE),
            ("Study 2", BIG),
            ("Methods", MIDDLE),
        ]
    )
    assert tree[1:3] == [("Methods", 2, "Study 1"), ("Exclusions", 3, "Methods")]


@pytest.mark.parametrize("reason", ["no type", "one part name", "outline"])
def test_the_rule_by_name_and_order_stands(reason: str):
    rows = [("Methods", BIG), ("Participants", BIG), ("Recruitment", MIDDLE), ("Results", BIG)]
    if reason == "no type":
        rows = [(header, None) for header, _ in rows]
    if reason == "one part name":
        rows = rows[:-1]
    sections = _sections(rows)
    sections[0].outline_level_authoritative = reason == "outline"
    before = [(s.level, s.parent_section_id) for s in sections]
    nest_by_print(sections)
    assert [(s.level, s.parent_section_id) for s in sections] == before


def _place(rows, *headers: str) -> list[tuple[int, str]]:
    found = {}
    for header, level, parent in _tree(rows):
        found.setdefault(header, (level, parent))
    return [found[header] for header in headers]


def test_a_manuscript_in_apa_style_keeps_its_subsections():
    """APA style centres "Method" and sets "Participants" to the left, both in
    12 pt bold: the type does not tell the two levels apart."""
    rows = [
        ("Method", MIDDLE),
        ("Participants", MIDDLE),
        ("Materials", MIDDLE),
        ("Procedure", MIDDLE),
        ("Results", MIDDLE),
        ("Manipulation Check", MIDDLE),
        ("Discussion", MIDDLE),
        ("Limitations", MIDDLE),
        ("References", MIDDLE),
    ]
    assert _place(rows, "Method", "Participants", "Procedure", "Manipulation Check") == [
        (1, ""),
        (2, "Method"),
        (2, "Method"),
        (2, "Results"),
    ]


@pytest.mark.parametrize(
    "headers",
    [
        ["Method", "> Participants and Design", "> Materials and Procedure"]
        + ["Results", "> Attitude change", "Discussion", "References"],
        ["Method", "> Participants and Procedure", "> Measures", "> Data Analysis"]
        + ["Results", "> Preliminary Analyses", "Discussion"],
        ["Method", "> Participants", "> Interview Guide", "Findings", "> Being heard"]
        + ["> Being left alone", "Discussion", "> Implications"],
        ["Introduction", "Method", "> Literature Search", "> Inclusion Criteria"]
        + ["Results", "> Study Characteristics", "Discussion"],
        # ... all of them in capitals.
        ["INTRODUCTION", "METHODS", "> STUDY DESIGN", "> PARTICIPANTS", "> SAMPLE SIZE"]
        + ["> OUTCOMES", "RESULTS", "> BASELINE DATA", "DISCUSSION", "REFERENCES"],
        # A short report has one.
        ["Method", "> Participants and Procedure", "Results", "Discussion", "References"],
    ],
)
def test_a_manuscript_in_one_type_keeps_its_subsections(headers: list[str]):
    names = [header.removeprefix("> ") for header in headers]
    levels = [level for _, level, _ in _tree([(name, MIDDLE) for name in names])]
    assert levels == [2 if header.startswith("> ") else 1 for header in headers]


@pytest.mark.parametrize(
    "names",
    [
        ("Participants and Design", "Materials and Procedure"),
        # Names that no list of headings holds.
        ("Field sites", "Ice cores"),
    ],
)
def test_more_headings_in_italics_do_not_hide_the_one_type_of_a_manuscript(names: tuple[str, str]):
    rows = [
        ("Method", MIDDLE),
        (names[0], MIDDLE),
        (names[1], MIDDLE),
        ("Word lists", ITALIC),
        ("Faces", ITALIC),
        ("Filler task", ITALIC),
        ("Results", MIDDLE),
        ("Discussion", MIDDLE),
    ]
    assert _place(rows, *names) == [(2, "Method"), (2, "Method")]


def test_a_name_with_digits_and_capitals_is_not_a_heading_in_capitals():
    """Science Advances prints "MATERIALS AND METHODS" and what is in it in one type."""
    rows = [("INTRODUCTION", SMALL), ("RESULTS", SMALL), ("Curing of the resin", SMALL)]
    rows += [("DISCUSSION", SMALL), ("MATERIALS AND METHODS", SMALL), ("Materials", SMALL)]
    rows += [("2D-HSQC NMR", SMALL), ("FTIR microscopy", SMALL), ("Drying of the films", SMALL)]
    assert (
        _place(rows, "2D-HSQC NMR", "FTIR microscopy", "Drying of the films")
        == [(2, "MATERIALS AND METHODS")] * 3
    )


def test_two_acronyms_do_not_make_one_type_of_two():
    rows = [
        ("METHODS", SMALL),
        ("Measures", SMALL),
        ("HADS", SMALL),
        ("PANSS", SMALL),
        ("RESULTS", SMALL),
        ("DISCUSSION", SMALL),
        ("AUTHORSHIP", SMALL),
    ]
    assert _place(rows, "HADS", "PANSS", "AUTHORSHIP") == [
        (2, "METHODS"),
        (2, "METHODS"),
        (1, ""),
    ]


def test_a_reference_standard_is_not_the_reference_list():
    """A model can take the words for the list; it stands under the methods."""
    sections = _sections(
        [
            ("Methods", BIG),
            ("Index test", MIDDLE),
            ("Reference standard", MIDDLE),
            ("Readers", MIDDLE),
            ("Results", BIG),
        ]
    )
    sections[2].section_type = CanonicalSection.REFERENCES
    sections[2].classification_source = "model"
    nest_by_print(sections)
    assert [section.level for section in sections] == [1, 2, 2, 2, 1]


def test_what_is_printed_beside_the_introduction_is_not_in_it():
    """A margin column or a box on the first page, in a smaller type."""
    rows = [
        ("INTRODUCTION", BIG),
        ("Funding", SMALL),
        ("Author Contributions", SMALL),
        ("WHAT THIS STUDY ADDS", SMALL),
        ("METHODS", BIG),
        ("Study population", MIDDLE),
        ("Patient and public involvement", SMALL),
        ("RESULTS", BIG),
        ("DISCUSSION", BIG),
    ]
    assert _place(rows, "Funding", "Author Contributions", "WHAT THIS STUDY ADDS") == [(1, "")] * 3
    assert _place(rows, "Study population", "Patient and public involvement") == [
        (2, "METHODS"),
        (3, "Study population"),
    ]


def test_statements_after_results_and_discussion_are_not_in_it():
    rows = [
        ("Introduction", MIDDLE),
        ("Experimental", MIDDLE),
        ("Chemicals", ITALIC),
        ("Results and discussion", MIDDLE),
        ("Yield", ITALIC),
        ("Acknowledgements", SMALL),
        ("Conflict of interest", SMALL),
        ("References", SMALL),
        ("Supplementary material", SMALL),
    ]
    statements = ("Acknowledgements", "Conflict of interest", "Supplementary material")
    assert _place(rows, *statements) == [(1, "")] * 3
    assert _place(rows, "Yield") == [(2, "Results and discussion")]


def test_the_general_discussion_is_not_in_the_last_study():
    """Some journals set it in the type of the parts of a study."""
    rows = [
        ("Introduction", MIDDLE),
        ("Experiment 1", MIDDLE),
        ("Method", SMALL),
        ("Results", SMALL),
        ("Experiment 2", MIDDLE),
        ("Method", SMALL),
        ("Results", SMALL),
        ("General Discussion", SMALL),
        ("Funding", (8.0, 7, True)),
        ("References", MIDDLE),
    ]
    assert _place(rows, "General Discussion", "Funding") == [(1, ""), (1, "")]


def test_the_chapters_of_a_thesis_hold_their_own_sections():
    rows = [
        ("CHAPTER 1: INTRODUCTION", (16.0, 7, True)),
        ("Background", BIG),
        ("CHAPTER 2: LITERATURE REVIEW", (16.0, 7, True)),
        ("Introduction", BIG),
        ("Conclusion", BIG),
        ("CHAPTER 3: METHODOLOGY", (16.0, 7, True)),
        ("Participants", BIG),
        ("CHAPTER 4: RESULTS", (16.0, 7, True)),
        ("Reading speed", BIG),
    ]
    assert _place(rows, "Background", "Participants", "Reading speed") == [
        (2, "CHAPTER 1: INTRODUCTION"),
        (2, "CHAPTER 3: METHODOLOGY"),
        (2, "CHAPTER 4: RESULTS"),
    ]


def test_an_acronym_under_parts_in_capitals_is_a_subsection():
    """BMJ journals print "METHODS" and "Study population" in the same type."""
    rows = [
        ("INTRODUCTION", SMALL),
        ("METHODS", SMALL),
        ("Study population", SMALL),
        ("HADS", SMALL),
        ("Statistical analysis", SMALL),
        ("RESULTS", SMALL),
        ("DISCUSSION", SMALL),
        ("AUTHORSHIP", SMALL),
    ]
    assert _place(rows, "HADS", "Statistical analysis", "AUTHORSHIP") == [
        (2, "METHODS"),
        (2, "METHODS"),
        (1, ""),
    ]


def test_a_study_numbered_with_a_zero_holds_its_parts():
    rows = [
        ("1.0 Introduction", MIDDLE),
        ("2.0 Experiment 1", MIDDLE),
        ("2.1 Method", SMALL),
        ("2.2 Results", SMALL),
        ("3.0 Experiment 2", MIDDLE),
        ("3.1 Method", SMALL),
    ]
    assert _place(rows, "1.0 Introduction", "2.0 Experiment 1", "2.2 Results", "3.1 Method") == [
        (1, ""),
        (1, ""),
        (2, "2.0 Experiment 1"),
        (2, "3.0 Experiment 2"),
    ]


@pytest.mark.parametrize(
    ("abstract", "page", "levels"),
    [
        (["Introduction", "Methods", "Trial registration"], 2, [1, 1, 2]),
        (
            ["Background", "Methodology/Principal findings", "Conclusions/Significance"],
            2,
            [1, 1, 2],
        ),
        # The author summary stands on the page between the two.
        (
            ["Abstract", "Background", "Methods and findings", "Conclusions"]
            + ["Author summary", "What do these findings mean?"],
            3,
            [1, 1, 2],
        ),
        (["Abstract", "Introduction", "Methods", "Trial registration"], 3, [1, 1, 2]),
        # Some pages on, it is the introduction of a part.
        (["Introduction", "Methods", "Trial registration"], 5, [2, 2, 3]),
    ],
)
def test_the_headings_of_an_abstract_are_not_the_top_level(abstract, page, levels):
    """PLOS sets the headings of the abstract half a point larger than those of the body."""
    body = [("Introduction", (11.0, 7, True)), ("Methods", (11.0, 7, True)), ("Sample", SMALL)]
    sections = _sections([*((header, (11.5, 7, True)) for header in abstract), *body])
    for index, section in enumerate(sections):
        section.provenance = [Provenance(page_no=1 if index < len(abstract) else page, bbox=None)]
    nest_by_print(sections)
    assert [section.level for section in sections[len(abstract) :]] == levels


def test_a_manuscript_in_apa_style_centres_its_parts():
    """All in 12 pt bold: the parts in the middle, their subsections at the left."""
    assert _tree(
        [
            # The title of the paper stands over the introduction and fills the line.
            ("Introduction", MIDDLE),
            ("The present study", MIDDLE),
            ("Method", CENTRED),
            ("Participants", MIDDLE),
            ("Materials", MIDDLE),
            ("Attention task", ITALIC),
            ("Results", CENTRED),
            ("Manipulation check", MIDDLE),
            ("Discussion", CENTRED),
            ("Constraints on generality", MIDDLE),
            ("References", CENTRED),
        ]
    ) == [
        ("Introduction", 1, ""),
        ("The present study", 2, "Introduction"),
        ("Method", 1, ""),
        ("Participants", 2, "Method"),
        ("Materials", 2, "Method"),
        ("Attention task", 3, "Materials"),
        ("Results", 1, ""),
        ("Manipulation check", 2, "Results"),
        ("Discussion", 1, ""),
        ("Constraints on generality", 2, "Discussion"),
        ("References", 1, ""),
    ]


def test_studies_and_topics_in_the_middle_hold_the_headings_at_the_left():
    studies = [("Introduction", CENTRED), ("Study 1", CENTRED), ("Method", MIDDLE)]
    studies += [("Participants", ITALIC), ("Results", MIDDLE), ("Study 2", CENTRED)]
    studies += [("Method", MIDDLE), ("Results", MIDDLE), ("General Discussion", CENTRED)]
    levels = [level for _, level, _ in _tree([*studies, ("References", CENTRED)])]
    assert levels == [1, 1, 2, 3, 2, 1, 2, 2, 1, 1]

    # A paper on theory names few parts.
    topics = [("Introduction", CENTRED), ("Scope", MIDDLE), ("Two kinds of cue", CENTRED)]
    topics += [("The inferential view", MIDDLE), ("Calibration", MIDDLE), ("Conclusion", CENTRED)]
    levels = [level for _, level, _ in _tree([*topics, ("References", CENTRED)])]
    assert levels == [1, 2, 1, 2, 2, 1, 1]


def _two_studies(study: tuple, method: tuple, subsection: tuple) -> list[int]:
    rows = [("Introduction", CENTRED)]
    for title in ("Study 1: Recall of words", "Study 2: Recall of pictures"):
        rows += [(title, study), ("Method", method), ("Participants", subsection)]
        rows += [("Results", method), ("Discussion", method)]
    rows += [("General Discussion", CENTRED), ("References", CENTRED)]
    return [level for _, level, _ in _tree(rows)]


def test_the_title_of_a_study_can_fill_its_line():
    """It does not show then whether it is centred. The others in its type are."""
    filled = (*MIDDLE, None)
    in_two_levels = [1, *[1, 2, 3, 2, 2] * 2, 1, 1]
    assert _two_studies(CENTRED, MIDDLE, ITALIC) == in_two_levels
    assert _two_studies(filled, MIDDLE, ITALIC) == in_two_levels


def test_a_study_that_fills_its_line_is_where_the_other_studies_are():
    title = "Study 2: Effects of the cue and of the delay on the recall of the words"
    # The other one is centred, over what it holds.
    rows = [("Introduction", CENTRED), ("Study 1: Words", CENTRED), ("Participants", MIDDLE)]
    rows += [(title, (*MIDDLE, None)), ("Participants", MIDDLE), ("General Discussion", CENTRED)]
    levels = [level for _, level, _ in _tree([*rows, ("References", CENTRED)])]
    assert levels == [1, 1, 2, 1, 2, 1, 1]
    # The other one is at the left, inside the results.
    rows = [("Introduction", CENTRED), ("Method", CENTRED), ("Participants", MIDDLE)]
    rows += [("Results", CENTRED), ("Study 1: Words", MIDDLE), ("Coding", ITALIC)]
    rows += [(title, (*MIDDLE, None)), ("Coding", ITALIC), ("References", CENTRED)]
    levels = [level for _, level, _ in _tree(rows)]
    assert levels == [1, 1, 2, 1, 2, 3, 2, 3, 1]


def test_a_study_without_a_readable_type_holds_its_parts():
    """Its title can be an image."""
    rows = [("Introduction", BIG), ("Study 1", BIG), ("Method", MIDDLE), ("Results", MIDDLE)]
    rows += [("Study 2", None), ("Method", MIDDLE), ("Results", MIDDLE), ("References", BIG)]
    assert _tree(rows)[4:7] == [
        ("Study 2", 1, ""),
        ("Method", 2, "Study 2"),
        ("Results", 2, "Study 2"),
    ]


def test_studies_at_the_left_over_centred_parts_are_in_none_of_them():
    beside = [1, *[1, 1, 2, 1, 1] * 2, 1, 1]
    assert _two_studies(CENTRED, CENTRED, MIDDLE) == beside
    assert _two_studies(MIDDLE, CENTRED, MIDDLE) == beside
    # At the left over their parts in italics, they hold them.
    assert _two_studies(MIDDLE, ITALIC, (12.0, 4, False)) == [1, *[1, 2, 3, 2, 2] * 2, 1, 1]


def test_the_results_of_a_study_at_the_left_are_in_the_centred_results():
    rows = [("Introduction", CENTRED), ("Results", CENTRED), ("Study 1: Words", MIDDLE)]
    rows += [("Study 2: Pictures", MIDDLE), ("Methods", CENTRED), ("Participants", MIDDLE)]
    levels = [level for _, level, _ in _tree([*rows, ("References", CENTRED)])]
    assert levels == [1, 1, 2, 2, 1, 2, 1]

    rows = [("Introduction", CENTRED)]
    for part in ("Methods", "Results", "Discussion"):
        rows += [(part, CENTRED), ("Study 1", MIDDLE), ("Study 2", MIDDLE)]
    levels = [level for _, level, _ in _tree([*rows, ("References", CENTRED)])]
    assert levels == [1, *[1, 2, 2] * 3, 1]


def test_a_long_subsection_that_fills_its_line_is_not_centred():
    rows = [("Introduction", CENTRED), ("Method", CENTRED), ("Participants", MIDDLE)]
    rows += [("Effects of the cue and of the delay on the recall of words", (*MIDDLE, None))]
    levels = [
        level for _, level, _ in _tree([*rows, ("Results", CENTRED), ("References", CENTRED)])
    ]
    assert levels == [1, 1, 2, 2, 1, 1]


def test_a_heading_printed_like_its_appendix_is_in_it():
    rows = [("Introduction", BIG), ("Methods", BIG), ("Sample", MIDDLE), ("Discussion", BIG)]
    rows += [("References", BIG), ("Appendix 1", BIG), ("Questionnaire", BIG)]
    rows += [("Items", MIDDLE), ("Appendix 2", BIG), ("Interview guide", MIDDLE)]
    rows += [("Opening questions", ITALIC)]
    assert _tree(rows)[5:] == [
        ("Appendix 1", 1, ""),
        ("Questionnaire", 2, "Appendix 1"),
        ("Items", 2, "Appendix 1"),
        ("Appendix 2", 1, ""),
        ("Interview guide", 2, "Appendix 2"),
        ("Opening questions", 3, "Interview guide"),
    ]


def test_only_the_heading_right_behind_an_appendix_can_be_its_title():
    rows = [("Introduction", BIG), ("Methods", BIG), ("Sample", MIDDLE), ("Discussion", BIG)]
    rows += [("References", BIG), ("Appendix 1", BIG), ("Appendix 2", BIG)]
    rows += [("Search terms", MIDDLE), ("Glossary of Māori words", BIG), ("Plants", MIDDLE)]
    assert _tree(rows)[5:] == [
        ("Appendix 1", 1, ""),
        ("Appendix 2", 1, ""),
        ("Search terms", 2, "Appendix 2"),
        ("Glossary of Māori words", 1, ""),
        ("Plants", 2, "Glossary of Māori words"),
    ]


@pytest.mark.parametrize(
    ("header", "holder"),
    [
        ("familiar – said one of them.", "Results"),
        ("mRNA of the two groups", "mRNA of the two groups"),
        ("Themes of the interviews.", "Themes of the interviews."),
    ],
)
def test_a_line_of_text_taken_for_a_heading_holds_nothing(header: str, holder: str):
    rows = [("Introduction", BIG), ("Results", BIG), (header, MIDDLE)]
    rows += [("Family", ITALIC), ("Work", ITALIC), ("Discussion", BIG)]
    assert [(name, parent) for name, _, parent in _tree(rows)[2:5]] == [
        (header, "Results"),
        ("Family", holder),
        ("Work", holder),
    ]


@pytest.mark.parametrize(
    "label",
    ["ARTICLE HISTORY", "Submitted: 05-May-2026", "Abbreviations", "List of abbreviations:"],
)
def test_a_label_beside_the_introduction_is_not_its_subsection(label):
    """The introduction goes on behind the label, in the next column."""
    rows = [("Background", BIG), (label, SMALL), ("Methods", BIG), ("Participants", MIDDLE)]
    sections = _sections([*rows, ("Results", BIG), ("References", BIG)])
    sections[1].level, sections[1].parent_section_id = 1, 0
    nest_by_print(sections)
    assert [section.level for section in sections] == [1, 1, 1, 2, 1, 1]


def test_a_heading_that_a_model_takes_for_an_abstract_stays_in_the_body():
    rows = [("Abstract", CENTRED), ("The null hypothesis", CENTRED), ("Can it be true?", MIDDLE)]
    rows += [("Can a test show the absence of an effect?", MIDDLE)]
    rows += [("Can a test show an effect?", MIDDLE), ("Discussion", CENTRED)]
    sections = _sections([*rows, ("Conclusion", CENTRED), ("References", CENTRED)])
    sections[3].section_type = CanonicalSection.ABSTRACT
    sections[3].classification_source = "model"
    nest_by_print(sections)
    assert [section.level for section in sections] == [1, 1, 2, 2, 2, 1, 1, 1]


# An APA manuscript prints its title again where others print "Introduction".
UNTITLED_INTRODUCTION = [
    ("Abstract", CENTRED),
    ("Two kinds of cue", MIDDLE),
    ("Cues of memory", ITALIC),
    ("The present study", MIDDLE),
    ("Method", CENTRED),
    ("Participants", MIDDLE),
    ("Results", CENTRED),
    ("References", CENTRED),
]


def _add_introduction(sections: list[PaperSection]) -> None:
    introduction = PaperSection(section_id=99, header="Introduction", level=1, parent_section_id=0)
    introduction.section_type = CanonicalSection.INTRODUCTION
    introduction.header_is_synthetic = True
    abstract = next(i for i, section in enumerate(sections) if section.header == "Abstract")
    sections.insert(abstract + 1, introduction)


async def test_the_added_introduction_gets_its_subsections_in_the_pipeline(monkeypatch):
    from bibr.pipeline.stages import post_parse as stage

    async def add_introduction(contents, *args, **kwargs):
        _add_introduction(contents.sections)

    monkeypatch.setattr(stage, "_normalize_section_structure", add_introduction)
    page = [
        {
            "index": index,
            "label": "paragraph_title",
            "content": header,
            "bbox_2d": [100, 40 * index, 500, 40 * index + 20],
            "_print_style": [*style, False][:4],
        }
        for index, (header, style) in enumerate(UNTITLED_INTRODUCTION, start=1)
    ]
    contents = PDFParser([page]).parse()
    await stage.post_parse(contents=contents, file_name="x.pdf", file_hash="0" * 8, no_llm=True)
    places = {s.header: (s.level, s.parent_section_id, s.section_type) for s in contents.sections}
    assert places["Two kinds of cue"] == (2, 99, CanonicalSection.INTRODUCTION)
    assert places["Cues of memory"][0] == 3
    assert places["Method"][:2] == (1, 0)


def test_an_introduction_without_a_heading_gets_its_subsections():
    sections = _sections(UNTITLED_INTRODUCTION)
    lower = nest_by_print(sections)
    before = [(section.level, section.parent_section_id) for section in sections]
    assert nest_below_introduction(sections, lower) == set()
    assert [(section.level, section.parent_section_id) for section in sections] == before

    _add_introduction(sections)
    assert nest_below_introduction(sections, lower) == {2, 3, 4}
    headers = {section.section_id: section.header for section in sections}
    assert [
        (section.header, section.level, headers.get(section.parent_section_id, ""))
        for section in sections
    ] == [
        ("Abstract", 1, ""),
        ("Introduction", 1, ""),
        ("Two kinds of cue", 2, "Introduction"),
        ("Cues of memory", 3, "Two kinds of cue"),
        ("The present study", 2, "Introduction"),
        ("Method", 1, ""),
        ("Participants", 2, "Method"),
        ("Results", 1, ""),
        ("References", 1, ""),
    ]


def test_a_label_of_the_first_page_is_not_in_the_added_introduction():
    """The box "Abbreviations" of FEBS Open Bio, and a label that a model calls keywords."""
    for header in ("Abbreviations", "Subject terms"):
        sections = _sections(
            [UNTITLED_INTRODUCTION[0], (header, SMALL), *UNTITLED_INTRODUCTION[4:]]
        )
        sections[1].section_type = CanonicalSection.KEYWORDS
        sections[1].classification_source = "model"
        lower = nest_by_print(sections)
        _add_introduction(sections)
        assert nest_below_introduction(sections, lower) == set(), header


def test_a_heading_printed_like_the_parts_stands_beside_the_introduction():
    """A paper on theory: "Two kinds of cue" is centred like "Method"."""
    rows = [(h, CENTRED if h == "Two kinds of cue" else s) for h, s in UNTITLED_INTRODUCTION]
    sections = _sections(rows)
    lower = nest_by_print(sections)
    _add_introduction(sections)
    assert nest_below_introduction(sections, lower) == set()
    assert [section.level for section in sections] == [1, 1, 1, 2, 2, 1, 2, 1, 1]


def test_a_paper_without_headings_stays_as_it_is():
    for rows in ([], [("Title of the paper", BIG)], [("Introduction", None)]):
        sections = _sections(rows)
        before = [(section.level, section.parent_section_id) for section in sections]
        nest_by_print(sections)
        assert [(section.level, section.parent_section_id) for section in sections] == before


def test_one_centred_part_does_not_make_centred_a_level():
    """A journal that centres "Bibliography" only."""
    rows = [("Introduction", MIDDLE), ("Research hypotheses", MIDDLE), ("Methodology", MIDDLE)]
    rows += [("Results", MIDDLE), ("Recommendations", MIDDLE), ("Bibliography", CENTRED)]
    assert _tree(rows) == _tree([(header, MIDDLE) for header, _ in rows])


def test_the_headings_of_a_supplement_lie_below_its_title():
    rows = [("Introduction", BIG), ("Methods", BIG), ("Sample", MIDDLE), ("Results", BIG)]
    rows += [("Discussion", BIG), ("References", BIG), ("Supplementary figures", (20.0, 4, True))]
    rows += [("Supplementary text", (20.0, 4, True)), ("Recording of the sessions", MIDDLE)]
    rows += [("Second analysis of the data", BIG), ("Exclusions", MIDDLE)]
    assert _tree(rows)[6:] == [
        ("Supplementary figures", 1, ""),
        ("Supplementary text", 1, ""),
        ("Recording of the sessions", 2, "Supplementary text"),
        ("Second analysis of the data", 2, "Supplementary text"),
        ("Exclusions", 3, "Second analysis of the data"),
    ]


def test_a_study_behind_a_list_of_references_keeps_its_place():
    """The introduction can end in a list of its own, long before the body does."""
    regular = (12.0, 4, True)
    rows = [("Introduction", MIDDLE), ("References", None), ("Methods", MIDDLE)]
    rows += [("Experiment 1: Online sample", regular), ("Participants", regular)]
    rows += [("Results", MIDDLE), ("Discussion", MIDDLE)]
    assert _tree(rows)[2:5] == [
        ("Methods", 1, ""),
        ("Experiment 1: Online sample", 2, "Methods"),
        ("Participants", 2, "Methods"),
    ]


def test_the_parser_keeps_the_type_of_a_heading():
    """Also where the layout calls the heading a text."""
    page = [
        {
            "index": index,
            "label": label,
            "content": header,
            "bbox_2d": [100, 100 * index, 500, 100 * index + 20],
            "_print_style": style,
        }
        for index, (label, header, style) in enumerate(
            [
                ("paragraph_title", "Methods", [14.0, 7, True, True]),
                ("text", "Experiment 1: Online sample", [12.0, 4, True, False]),
                ("paragraph_title", "Participants", None),
            ],
            start=1,
        )
    ]
    contents = PDFParser([page]).parse()
    styles = {s.header: s.print_style for s in contents.sections}
    assert styles["Methods"] == (14.0, 7, True, True)
    assert styles["Experiment 1: Online sample"] == (12.0, 4, True, False)
    assert styles["Participants"] is None
