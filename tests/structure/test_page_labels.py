"""Page labels and author names that the layout model boxed as headings."""

from __future__ import annotations

import pytest

from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperFigure,
    PaperSection,
    PaperSentence,
    PaperURLLink,
    Provenance,
)
from bibr.structure.page_labels import is_title_again, unsection_page_labels

TITLE = "Memory for Faces in Old Age"
AUTHORS = [("Léna", "Nadarević"), ("Daria", "Ford")]
PROSE = "Older adults remember faces less well than young adults do in most laboratory tasks."


def _paper(*sections):
    """Build contents from (header, type, rows[, page[, parent]])."""
    contents = PaperContents(
        sentences=[],
        sections=[PaperSection(0, "Root", 0, None)],
        tables=[],
        links=[],
        sections_text={},
    )
    contents.detected_title = TITLE
    for number, (header, kind, rows, *place) in enumerate(sections, start=1):
        page = place[0] if place else 1
        parent = place[1] if len(place) > 1 else 0
        where = [Provenance(page_no=page, bbox=(100, 50 * number, 900, 50 * number + 20))]
        contents.sections.append(
            PaperSection(number, header, 1 + bool(parent), parent, kind, provenance=where)
        )
        for text in rows:
            row = len(contents.sentences) + 1
            contents.sentences.append(PaperSentence(row, text, number, row, page_number=page))
    return contents


def _sections(contents):
    held = {}
    for sent in contents.sentences:
        held.setdefault(sent.section_id, []).append(sent.text)
    return [(s.header, held.get(s.section_id, [])) for s in contents.sections[1:]]


T, A, U = CanonicalSection.TITLE, CanonicalSection.ABSTRACT, CanonicalSection.UNKNOWN
INTRO, NOTE = CanonicalSection.INTRODUCTION, CanonicalSection.FOOTNOTE


def test_labels_around_the_title_are_no_text():
    contents = _paper(
        ("VIROLOGY", T, []),  # typed as the title, as it stands right over it
        ("Open Access", U, []),
        (TITLE, T, ["Lena Nadarević"]),
        ("REVIEW ARTICLE", U, []),
        ("Abstract", A, [PROSE]),
        ("Introduction", INTRO, [PROSE], 2),
    )
    # The layout model called the label a title too, and the badge stands beside the title.
    contents.detected_title = "VIROLOGY"
    contents.sections[2].provenance = [Provenance(page_no=1, bbox=(20, 150, 90, 170))]

    assert unsection_page_labels(contents, TITLE, AUTHORS) == [
        "Open Access",
        "VIROLOGY",
        "REVIEW ARTICLE",
    ]
    assert _sections(contents) == [
        (TITLE, ["Lena Nadarević"]),
        ("Abstract", [PROSE]),
        ("Introduction", [PROSE]),
    ]
    assert [sent.paragraph_id for sent in contents.sentences] == [1, 2, 3]


@pytest.mark.parametrize(
    "header",
    [
        "RETRACTED ARTICLE",  # tells about the paper
        "Memory for Faces",  # the first part of the title, boxed on its own
        "Gedächtnis Alter Menschen",  # the title in another language
        "老年人的面孔记忆",
        "DAS GEDÄCHTNIS FÜR GESICHTER IM HOHEN ALTER",
        "The Aging Mind:",  # the first part of a title that was read without it
    ],
)
def test_line_over_the_title_that_is_no_label_becomes_text(header):
    contents = _paper((header, U, []), (TITLE, T, ["Lena Nadarević"]), ("Abstract", A, [PROSE]))
    contents.links.append(PaperURLLink("https://osf.io/abc", 5, paragraph_id=2))

    assert unsection_page_labels(contents, TITLE, AUTHORS) == [header]
    assert _sections(contents) == [(TITLE, [header, "Lena Nadarević"]), ("Abstract", [PROSE])]
    # The new row has an id of its own, and paragraph ids keep the reading order.
    assert len({sent.text_id for sent in contents.sentences}) == 3
    assert [sent.paragraph_id for sent in contents.sentences] == [1, 2, 3]
    assert contents.links[0].paragraph_id == contents.sentences[2].paragraph_id
    assert contents.sections_text[2].startswith(header)


def test_line_in_capitals_over_a_title_in_capitals_can_be_a_title_too():
    contents = _paper(("ROSTROS EN LA VEJEZ", U, []), (TITLE.upper(), T, []), ("Abstract", A, []))

    unsection_page_labels(contents, TITLE, AUTHORS)
    assert _sections(contents)[0] == (TITLE.upper(), ["ROSTROS EN LA VEJEZ"])


def test_unusual_article_type_under_the_title_becomes_text():
    contents = _paper((TITLE, T, []), ("A registered report", U, []), ("Abstract", A, [PROSE]))

    assert unsection_page_labels(contents, TITLE, AUTHORS) == ["A registered report"]
    assert _sections(contents)[0] == (TITLE, ["A registered report"])


@pytest.mark.parametrize(
    "header",
    [
        "Methods and results",  # of a structured abstract, in a column beside its text
        "Simple Summary",
        "What are the main findings?",
    ],
)
def test_heading_whose_text_was_read_as_the_abstract_stays(header):
    contents = _paper((TITLE, T, []), (header, U, []), ("Abstract", A, [PROSE]))

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []
    assert _sections(contents) == [(TITLE, []), (header, []), ("Abstract", [PROSE])]


def test_label_printed_over_the_title_but_read_later_is_a_label():
    contents = _paper(
        (TITLE, T, []),
        ("Open Access", U, []),
        ("Contributions to the literature", U, [PROSE], 1, 2),
        ("Abstract", A, [PROSE]),
    )
    contents.sections[2].provenance = [Provenance(page_no=1, bbox=(700, 20, 900, 40))]

    assert unsection_page_labels(contents, TITLE, []) == ["Open Access"]
    assert [s.header for s in contents.sections[1:]] == [
        TITLE,
        "Contributions to the literature",
        "Abstract",
    ]
    assert (contents.sections[2].parent_section_id, contents.sections[2].level) == (0, 1)


@pytest.mark.parametrize("page", [1, 2])
def test_empty_heading_over_its_first_subheading_stays_before_the_abstract(page):
    contents = _paper(
        (TITLE, T, []),
        ("At a glance", U, []),
        ("Our aim", U, [PROSE], page),
        ("Abstract", A, [PROSE], page),
    )
    if page == 2:  # at the top of its page, higher than the title on the page before
        contents.sections[3].provenance = [Provenance(page_no=2, bbox=(100, 10, 900, 30))]

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []


def test_article_type_read_after_the_abstract_it_stands_over_is_a_label():
    contents = _paper(
        (TITLE, T, []),
        ("ABSTRACT", A, [PROSE]),
        ("CORRESPONDING AUTHOR:", NOTE, ["University of Mannheim"]),
        ("REVIEW ARTICLE", U, []),
        ("Key points", U, []),
        ("EDITORIAL", U, [PROSE]),
        ("Introduction", INTRO, [PROSE], 2),
    )
    # The boxes of a side column, higher than the abstract but not over the title.
    for section in contents.sections[4:7]:
        section.provenance = [Provenance(page_no=1, bbox=(700, 80, 900, 95))]

    assert unsection_page_labels(contents, TITLE, AUTHORS) == ["REVIEW ARTICLE"]
    assert _sections(contents)[0] == (TITLE, [])
    assert "REVIEW ARTICLE" not in [sent.text for sent in contents.sentences]


def test_title_heading_wins_over_a_label_typed_as_the_title():
    """The metadata can hold a longer title than the heading."""
    contents = _paper(("VIROLOGY", T, []), (TITLE, T, []), ("Abstract", A, [PROSE]))
    contents.sections[2].classification_source = "title"

    assert unsection_page_labels(contents, f"{TITLE}: A Review", AUTHORS) == ["VIROLOGY"]
    assert _sections(contents)[0] == (TITLE, [])


def test_line_of_the_first_page_does_not_go_to_a_section_of_a_later_one():
    contents = _paper(
        ("Lena Nadarević", U, []),
        ("Introduction", INTRO, [PROSE]),
        ("Old age", U, [PROSE], 2),
        (TITLE.lower(), U, [PROSE], 3),
    )

    assert unsection_page_labels(contents, TITLE, AUTHORS) == ["Lena Nadarević"]
    assert (contents.sentences[0].text, contents.sentences[0].section_id) == ("Lena Nadarević", 0)
    assert [header for header, _ in _sections(contents)] == [
        "Introduction",
        "Old age",
        TITLE.lower(),
    ]


def test_article_type_that_caught_the_byline_gives_it_to_the_title():
    contents = _paper(
        (TITLE, T, []),
        ("RESEARCH ARTICLE", U, ["DARIA FORD", "LENA NADAREVIĆ"]),
        ("ABSTRACT", A, [PROSE]),
    )

    assert unsection_page_labels(contents, TITLE, AUTHORS) == ["RESEARCH ARTICLE"]
    assert _sections(contents)[0] == (TITLE, ["DARIA FORD", "LENA NADAREVIĆ"])


@pytest.mark.parametrize(
    "section",
    [
        # Its own text follows.
        ("OPEN ACCESS", U, ["Citation: Ford D (2026) Memory for Faces."]),
        ("CASE REPORT", U, [PROSE, PROSE, PROSE]),
        # Names a section, or where to write to.
        ("Keywords", CanonicalSection.KEYWORDS, []),
        ("CORRESPONDING AUTHOR:", NOTE, []),
        # Printed after the first page.
        ("Faces in the wild", U, [], 2),
    ],
)
def test_headings_before_the_abstract_that_stay(section):
    contents = _paper((TITLE, T, []), section, ("Abstract", A, [PROSE], *section[3:]))
    headers = [s.header for s in contents.sections]

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []
    assert [s.header for s in contents.sections] == headers


@pytest.mark.parametrize("header", ["Section B", "PART ONE: FOUNDATIONS", "1 Foundations"])
def test_numbered_heading_over_the_introduction_stays(header):
    contents = _paper((TITLE, T, []), (header, U, []), ("1.1 Introduction", INTRO, [PROSE]))

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []


@pytest.mark.parametrize("header", ["Faces", "Case report"])
def test_empty_heading_after_the_abstract_stays(header):
    contents = _paper(
        (TITLE, T, []), ("Abstract", A, [PROSE]), (header, U, []), ("Case 1", U, [PROSE])
    )

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []


def test_author_names_go_to_the_title_or_the_affiliations():
    contents = _paper(
        (TITLE, T, []),
        ("DARIA FORD", INTRO, []),  # a guess of the classifier
        ("LENA NADAREVIC", U, ["*Author affiliations can be found in the back matter"]),
        ("Abstract", A, [PROSE]),
        ("AUTHOR AFFILIATIONS", NOTE, ["Daria Ford", "University of Mannheim"], 9),
        ("Lena Nadarević, PhD orcid.org/0000-0003-1852-5019", U, ["Charlotte Fresenius"], 9, 5),
        ("Contributions", U, ["Both wrote the text."], 9, 6),
        ("REFERENCES", CanonicalSection.REFERENCES, ["Ford, D. (2020). Faces."], 9),
    )

    unsection_page_labels(contents, TITLE, AUTHORS)

    assert contents.sections[4].parent_section_id == 5

    assert _sections(contents) == [
        (
            TITLE,
            [
                "DARIA FORD",
                "LENA NADAREVIC",
                "*Author affiliations can be found in the back matter",
            ],
        ),
        ("Abstract", [PROSE]),
        (
            "AUTHOR AFFILIATIONS",
            [
                "Daria Ford",
                "University of Mannheim",
                "Lena Nadarević, PhD orcid.org/0000-0003-1852-5019",
                "Charlotte Fresenius",
            ],
        ),
        ("Contributions", ["Both wrote the text."]),
        ("REFERENCES", ["Ford, D. (2020). Faces."]),
    ]


def test_author_name_over_an_unheaded_introduction_and_after_the_text():
    contents = _paper(
        (TITLE, T, []),
        ("Daria Ford and Lena Nadarević", INTRO, [PROSE, PROSE, PROSE]),
        ("Faces in the wild", INTRO, [PROSE], 2),  # a guess of the classifier
        ("Lena Nadarević 1,2", U, ["1Charlotte Fresenius University"], 2),
    )

    assert unsection_page_labels(contents, TITLE, AUTHORS) == ["Daria Ford and Lena Nadarević"]
    assert _sections(contents) == [
        (TITLE, ["Daria Ford and Lena Nadarević"]),
        ("Introduction", [PROSE, PROSE, PROSE]),
        ("Faces in the wild", [PROSE]),
        ("Lena Nadarević 1,2", ["1Charlotte Fresenius University"]),
    ]
    assert contents.sections[2].header_is_synthetic


def test_author_name_over_text_before_the_printed_introduction_stays():
    """What stands there is an abstract or a summary, not a second introduction."""
    contents = _paper(
        (TITLE, T, []),
        ("Lena Nadarević", INTRO, [PROSE, PROSE, PROSE]),
        ("Introduction", INTRO, [PROSE], 2),
    )

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []


def test_names_that_sign_the_text_on_the_first_page_stay_there():
    printed = [
        (TITLE, T, []),
        ("To the editor", U, [PROSE, PROSE, PROSE]),
        ("Daria Ford, MD", U, ["University of Mannheim"]),
        ("Lena Nadarević", U, ["Charlotte Fresenius University"]),
        ("References", CanonicalSection.REFERENCES, ["Ford, D. (2020). Faces."]),
    ]
    contents = _paper(*printed)

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []
    assert _sections(contents) == [(header, rows) for header, _, rows in printed]


def test_name_after_text_without_a_title_keeps_its_section():
    contents = _paper(("EDITORIAL", U, [PROSE]), ("Daria Ford", U, ["University of Mannheim"]))
    contents.detected_title = None

    assert unsection_page_labels(contents, None, AUTHORS) == []


def test_byline_between_a_summary_and_the_abstract_goes_to_the_title():
    text = [PROSE, PROSE, PROSE]
    contents = _paper(
        (TITLE, T, []),
        ("Significance", U, text),
        ("Daria Ford", U, ["University of Mannheim"]),
        ("Abstract", A, text),
    )

    assert unsection_page_labels(contents, TITLE, AUTHORS) == ["Daria Ford"]
    assert _sections(contents) == [
        (TITLE, ["Daria Ford", "University of Mannheim"]),
        ("Significance", text),
        ("Abstract", text),
    ]


def test_name_over_what_the_author_wrote_stays():
    """A letter on the first page, and the parts that two authors sign."""
    contents = _paper(
        (TITLE, T, []),
        ("Lena Nadarević", U, [PROSE, PROSE, PROSE]),
        ("CORRESPONDING AUTHOR:", NOTE, ["University of Mannheim"]),
        ("Daria Ford", U, [PROSE, PROSE, PROSE]),
        ("AUTHOR AFFILIATIONS", NOTE, ["University of Mannheim"], 2),
        ("Daria Ford", INTRO, [PROSE, PROSE, PROSE], 2),
        ("AUTHOR AFFILIATIONS", NOTE, ["University of Mannheim"], 2),
        ("Lena Nadarević", U, [PROSE], 3),
    )

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []


@pytest.mark.parametrize("header", ["Ford and the memory for faces", "Ford", "Daria Fordham"])
def test_heading_that_is_not_a_full_author_name_stays(header):
    contents = _paper((TITLE, T, []), ("Abstract", A, [PROSE]), (header, U, [PROSE], 2))

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []


def test_heading_over_a_figure_before_the_abstract_stays():
    contents = _paper((TITLE, T, []), ("Visual summary", U, []), ("Abstract", A, [PROSE]))
    contents.figures.append(PaperFigure(1, 2, None, None))

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []


def test_dates_after_the_references_are_not_a_section():
    dates = "Received: 12 May 2026 / Accepted: 24 August 2026"
    contents = _paper(
        (TITLE, T, []),
        ("References", CanonicalSection.REFERENCES, ["Ford, D. (2020). Faces."], 8),
        (dates, U, [], 8),
    )

    assert unsection_page_labels(contents, TITLE, []) == [dates]
    assert contents.sentences[-1].text == dates
    assert contents.sentences[-1].section_id == 0


@pytest.mark.parametrize(
    "header",
    ["Revised Rule 23 (2003)", "Accepted: a 2003 view", "Revised: 1 May 1997 and later"],
)
def test_heading_with_a_year_over_a_subheading_stays(header):
    contents = _paper((TITLE, T, []), (header, U, [], 2), ("Scope", U, [PROSE], 2))

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []


@pytest.mark.parametrize("again", [TITLE.upper(), "Memory for the Faces in Old Age"])
@pytest.mark.parametrize(
    ("printed", "extracted"), [(TITLE, "Another title"), ("Another title", TITLE)]
)
def test_title_printed_again_over_the_text_opens_no_section(again, printed, extracted):
    contents = _paper(
        (printed, T, ["Lena Nadarević"]),
        ("Author Note", CanonicalSection.ENDNOTE, [PROSE]),
        ("Abstract", A, [PROSE]),
        (again, U, [], 2),
        ("Introduction", INTRO, [PROSE], 2),
    )

    assert unsection_page_labels(contents, extracted, AUTHORS) == [again]


LONG = "How the Children of Two Small Towns Learn to Count Boats"


@pytest.mark.parametrize(
    ("header", "title", "again"),
    [
        # The authors were read as a part of the title, or its last line was not.
        (LONG, f"{LONG} Jane Doe1, John Roe2", True),
        (f"{LONG} and Other Things That Float on Lakes", LONG, True),
        # Eight words in a row are enough.
        ("HOW THE CHILDREN OF TWO SMALL TOWNS: LEARN", LONG, True),
        ("How the Children of Two Small Towns", LONG, False),
        ("The Children of the Two Towns Learn to Count Boats", f"{LONG} Jane Doe1", False),
        (LONG, None, False),
        ("", LONG, False),
    ],
)
def test_title_again_can_have_more_words_or_fewer(header, title, again):
    assert is_title_again(header, title) is again


def test_heading_without_letters_is_not_the_title_again():
    contents = _paper((TITLE, T, []), ("Abstract", A, [PROSE]), ("12", U, [], 2))

    assert unsection_page_labels(contents, None, AUTHORS) == []


def test_section_named_like_the_paper_stays():
    contents = _paper(
        (TITLE, T, []),
        ("Introduction", INTRO, [PROSE]),
        (TITLE, U, [], 2),
        ("Faces of strangers", U, [PROSE], 2),
    )

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []


@pytest.mark.parametrize("header", ["Our aim", "Received: 12 May 2026"])
def test_heading_without_a_place_on_the_page_stays(header):
    """bibr adds some headings itself ("Funding" over a statement); those are not printed."""
    contents = _paper((TITLE, T, []), (header, U, []), ("Abstract", A, [PROSE]))
    contents.sections[2].provenance = []

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []


def test_title_section_itself_is_never_removed():
    """Whatever the title says: rows of the first page have gone to it."""
    dates = "Received: 12 May 2026"
    contents = _paper((dates, T, []), ("Daria Ford", U, []), ("Abstract", A, [PROSE]))
    contents.detected_title = dates

    assert unsection_page_labels(contents, None, AUTHORS) == ["Daria Ford"]
    assert _sections(contents)[0] == (dates, ["Daria Ford"])


def test_headings_a_file_declares_are_left_alone():
    contents = _paper((TITLE, T, []), ("RESEARCH ARTICLE", U, []), ("Abstract", A, [PROSE]))
    for item in (*contents.sections, *contents.sentences):
        item.provenance, item.page_number = [], None

    assert unsection_page_labels(contents, TITLE, AUTHORS) == []
