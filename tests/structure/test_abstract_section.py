"""The sentences of an abstract that is printed without a heading."""

from __future__ import annotations

import pytest

from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperFigure,
    PaperSection,
    PaperSentence,
)
from bibr.structure.abstract_section import METHOD, section_abstract_rows

T, A, U = CanonicalSection.TITLE, CanonicalSection.ABSTRACT, CanonicalSection.UNKNOWN
INTRO, KEY = CanonicalSection.INTRODUCTION, CanonicalSection.KEYWORDS
TITLE = "Sleep and Memory in Shift Workers"
AUTHORS = (
    "Lena Moser 1 , Paul Adeyemi 2 1 Department of Psychology, University of Bern, Switzerland"
)
ABSTRACT = [
    "Background: Shift work disturbs sleep, and it is not known how much memory suffers.",
    "Methods: We tested 212 nurses before and after four weeks of night shifts.",
    "Results: Recall fell by nine per cent and recovered within two weeks.",
    "Conclusion: Rest periods of two weeks protect the memory of shift workers.",
]
FIELD = " ".join(ABSTRACT)
BODY = "Shift workers sleep one to two hours less than people who work during the day."


def _paper(*sections):
    """Contents from (header, type, rows[, "made up"]); each row is a paragraph of its own."""
    contents = PaperContents(
        sentences=[],
        sections=[PaperSection(0, "Root", 0, None)],
        tables=[],
        links=[],
        sections_text={},
    )
    contents.detected_title = TITLE
    for number, (header, kind, rows, *made_up) in enumerate(sections, start=1):
        contents.sections.append(
            PaperSection(number, header, 1, 0, kind, header_is_synthetic=bool(made_up))
        )
        for text in rows:
            row = len(contents.sentences) + 1
            contents.sentences.append(PaperSentence(row, text, number, row, page_number=1))
        contents.sections_text[number] = " ".join(rows)
    return contents


def _sections(contents):
    held = {}
    for sent in contents.sentences:
        held.setdefault(sent.section_id, []).append(sent.text)
    return [
        (s.header, s.section_type, held.get(s.section_id, [])) for s in contents.sections if s.level
    ]


def test_an_abstract_under_the_authors_gets_a_section():
    contents = _paper((TITLE, T, [AUTHORS, *ABSTRACT]), ("Introduction", INTRO, [BODY]))

    assert section_abstract_rows(contents, FIELD) == 4

    assert _sections(contents) == [
        (TITLE, T, [AUTHORS]),
        ("Abstract", A, ABSTRACT),
        ("Introduction", INTRO, [BODY]),
    ]
    added = contents.sections[2]
    assert added.header_is_synthetic
    assert added.classification_source == METHOD
    assert contents.sections_text[1] == AUTHORS
    assert contents.sections_text[added.section_id] == FIELD


def test_its_first_rows_join_the_section_that_was_opened_too_late():
    contents = _paper(
        (TITLE, T, [AUTHORS, *ABSTRACT[:3]]),
        ("Abstract", A, ABSTRACT[3:], "made up"),
        ("KEYWORDS", KEY, ["memory, sleep, shift work"]),
        ("Introduction", INTRO, [BODY]),
    )

    assert section_abstract_rows(contents, FIELD) == 3

    assert _sections(contents)[:2] == [(TITLE, T, [AUTHORS]), ("Abstract", A, ABSTRACT)]
    assert len(contents.sections) == 5


def test_an_abstract_in_its_section_is_left_alone():
    contents = _paper((TITLE, T, [AUTHORS]), ("Abstract", A, ABSTRACT))
    before = _sections(contents)

    assert section_abstract_rows(contents, FIELD) == 0

    assert _sections(contents) == before


def test_rows_under_a_printed_heading_stay_there():
    # BMJ Open prints "Introduction" over the first part of the abstract.
    contents = _paper(
        (TITLE, T, [AUTHORS]),
        ("Introduction", INTRO, ABSTRACT),
        ("INTRODUCTION", INTRO, [BODY]),
    )
    before = _sections(contents)

    assert section_abstract_rows(contents, FIELD) == 0

    assert _sections(contents) == before


def test_a_part_under_another_heading_does_not_hold_back_the_rest():
    # "Trial registration" can be a heading of its own below the abstract.
    field = f"{FIELD} DRKS00012345."
    contents = _paper(
        (TITLE, T, [AUTHORS, *ABSTRACT]),
        ("Trial registration", U, ["DRKS00012345."]),
        ("Introduction", INTRO, [BODY]),
    )

    assert section_abstract_rows(contents, field) == 4

    assert _sections(contents)[1:3] == [
        ("Abstract", A, ABSTRACT),
        ("Trial registration", U, ["DRKS00012345."]),
    ]


def test_a_word_of_it_alone_makes_no_section():
    contents = _paper(
        (TITLE, T, [AUTHORS, "Background"]),
        ("Introduction", INTRO, ABSTRACT),
    )

    assert section_abstract_rows(contents, f"Background {FIELD}") == 0


@pytest.mark.parametrize(
    "next_row", ["Keywords memory; sleep; shift work", "Palabras clave: sueño"]
)
def test_an_abstract_leaves_an_introduction_of_bibrs_own_before_the_keywords(next_row):
    contents = _paper(
        (TITLE, T, [AUTHORS, "Background"]),
        ("Introduction", INTRO, [*ABSTRACT, next_row, BODY], "made up"),
    )

    assert section_abstract_rows(contents, f"Background {FIELD}") == 5

    assert _sections(contents) == [
        (TITLE, T, [AUTHORS]),
        ("Abstract", A, ["Background", *ABSTRACT]),
        ("Introduction", INTRO, [next_row, BODY]),
    ]


def test_the_opening_of_an_introduction_stays_when_nothing_else_ends_the_abstract():
    # What was read as the abstract can be the first paragraph of a paper that has none.
    contents = _paper((TITLE, T, [AUTHORS]), ("Introduction", INTRO, [*ABSTRACT, BODY], "made up"))

    assert section_abstract_rows(contents, FIELD) == 0


def test_an_emptied_section_of_bibrs_own_goes():
    contents = _paper(
        (TITLE, T, [AUTHORS]),
        ("Introduction", INTRO, ABSTRACT, "made up"),
        ("INTRODUCTION", INTRO, [BODY]),
    )
    contents.figures.append(PaperFigure(1, 2, None, "Graphical abstract"))

    assert section_abstract_rows(contents, FIELD) == 4

    assert _sections(contents) == [
        (TITLE, T, [AUTHORS]),
        ("Abstract", A, ABSTRACT),
        ("INTRODUCTION", INTRO, [BODY]),
    ]
    assert contents.figures[0].section_id == contents.sections[2].section_id


@pytest.mark.parametrize("header", ["Abstract", "ABSTRACT:", "Summary", "Resumen"])
def test_a_section_headed_abstract_gets_its_type_back(header):
    contents = _paper(("RESEARCH", CanonicalSection.METHODS, []), (header, U, ABSTRACT))

    assert section_abstract_rows(contents, FIELD) == 4

    section = contents.sections[2]
    assert (section.section_type, section.classification_source) == (A, METHOD)
    assert section.header == header
    assert not section.header_is_synthetic


def test_the_print_may_differ_from_the_field():
    rows = [
        "Abstract Background: Shift work dis- turbs sleep, and it is not known how much memory suffers.",
        "www.journal.example 3",
        *ABSTRACT[1:3],
        "Conclusion : Rest periods of two weeks protect the memory of shift workers .",
    ]
    contents = _paper((TITLE, T, [AUTHORS, *rows]), ("Introduction", INTRO, [BODY]))

    assert section_abstract_rows(contents, FIELD) == 4

    # The line of the page between two columns is not the abstract's.
    assert _sections(contents)[:2] == [
        (TITLE, T, [AUTHORS, rows[1]]),
        ("Abstract", A, [rows[0], *rows[2:]]),
    ]


@pytest.mark.parametrize(
    "abstract",
    [None, "", "Shift work disturbs sleep.", f"{FIELD[:120]} Words that are printed nowhere here."],
)
def test_no_abstract_or_one_that_is_not_printed_so(abstract):
    contents = _paper((TITLE, T, [AUTHORS, *ABSTRACT]), ("Introduction", INTRO, [BODY]))
    before = _sections(contents)

    assert section_abstract_rows(contents, abstract) == 0

    assert _sections(contents) == before
