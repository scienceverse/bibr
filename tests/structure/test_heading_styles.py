"""Heading levels read from the type a heading is printed in."""

import pytest

from bibr.paper_contents import PaperSection
from bibr.structure.heading_styles import nest_by_print
from bibr.structure.pdf_parser import PDFParser
from bibr.structure.section_classifier import classify_headers_batch
from bibr.structure.section_tree import assign_hierarchy_from_top_level, detect_study_markers

BIG = (14.0, 7, True)
MIDDLE = (12.0, 7, True)
SMALL = (10.0, 7, True)
ITALIC = (12.0, 7, False)


def _sections(rows: list[tuple[str, tuple[float, int, bool] | None]]) -> list[PaperSection]:
    """Sections as the classifier and the rule by name and order leave them."""
    sections = []
    for index, (header, style) in enumerate(rows, start=1):
        section = PaperSection(
            section_id=index, header=header, level=2, parent_section_id=0, print_style=style
        )
        section.section_type, section.classification_score = classify_headers_batch([header])[0]
        if section.classification_score:
            section.classification_source = "exact_alias"
        sections.append(section)
    assign_hierarchy_from_top_level(sections, marker_ids=set(detect_study_markers(sections)))
    return sections


def _tree(rows: list[tuple[str, tuple[float, int, bool] | None]]) -> list[tuple[str, int, str]]:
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


def test_the_parser_keeps_the_type_of_a_heading():
    page = [
        {
            "index": index,
            "label": "paragraph_title",
            "content": header,
            "bbox_2d": [100, 100 * index, 500, 100 * index + 20],
            "_print_style": style,
        }
        for index, (header, style) in enumerate(
            [("Methods", [14.0, 7, True]), ("Participants", None)], start=1
        )
    ]
    contents = PDFParser([page]).parse()
    styles = {s.header: s.print_style for s in contents.sections}
    assert styles["Methods"] == (14.0, 7, True)
    assert styles["Participants"] is None
