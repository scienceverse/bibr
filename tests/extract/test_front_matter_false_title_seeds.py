"""Rows that must not root a second front-matter record.

A row that is only a link, a qualified article-type label and a structured
abstract box are page furniture or abstract text. Read as titles (or, for the
label, as a byline) they developed a second record beside the article's own,
and a single article abstained as a multi-item document. Synthetic records.
"""

from __future__ import annotations

import pytest

from bibr.extract.front_matter import (
    collect_front_matter_candidates,
    group_front_matter_blocks,
    resolve_front_matter,
)
from bibr.extract.front_role import FrontRolePredictions, RoleScores
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
    Provenance,
    RegionSummary,
)

TITLE = "Seasonal Tide Patterns of the Northern Shelf"
ABSTRACT = (
    "Tides move sand along the northern shelf in two seasons of the year, and the "
    "survey reported here measures how far it travels between them."
)


def _section(section_id, header, *, section_type=CanonicalSection.UNKNOWN, bbox=None):
    return PaperSection(
        section_id=section_id,
        header=header,
        level=0 if section_id == 0 else 1,
        parent_section_id=None,
        section_type=section_type,
        provenance=[Provenance(page_no=1, bbox=bbox)] if bbox is not None else [],
    )


def _row(text_id, text, *, top, label="text", section_id=0, font_size=9.0):
    bbox = (90.0, float(top), 500.0, float(top) + 30.0)
    return PaperSentence(
        text_id=text_id,
        text=text,
        section_id=section_id,
        paragraph_id=text_id,
        page_number=1,
        provenance=[Provenance(page_no=1, bbox=bbox)],
        region_meta={"region_type": label, "font_size": font_size, "font_bold": False},
    )


def _contents(sentences, sections=None, *, byline_scores=(), role="byline"):
    """*byline_scores*: the text ids the front-role classifier calls a byline, or another *role*."""
    sections = sections or [_section(0, "Root")]
    summaries = [
        RegionSummary(
            page=1,
            index=sentence.text_id,
            label=sentence.region_meta["region_type"],
            bbox=sentence.provenance[0].bbox,
            section_id=sentence.section_id,
        )
        for sentence in sentences
    ]
    predictions = None
    if byline_scores:
        probs = dict.fromkeys(
            (
                "title",
                "doi_line",
                "affiliation",
                "keywords",
                "abstract",
                "ref_header",
                "heading",
                "masthead",
                "body",
            ),
            0.0,
        )
        probs.update({"byline": 0.0, "other": 0.08, role: 0.92})
        scores = RoleScores(probs=probs, top=role, confidence=0.92)
        predictions = FrontRolePredictions(
            {(1, text_id): scores for text_id in byline_scores}, model_version="test"
        )
    return PaperContents(
        sentences=sentences,
        sections=sections,
        tables=[],
        links=[],
        sections_text={section.section_id: "" for section in sections},
        detected_title=None,
        region_summaries=summaries if byline_scores else [],
        front_role_predictions=predictions,
    )


def _roles(contents):
    return {c.raw_text: c.roles for c in collect_front_matter_candidates(contents)}


def _link_heading_contents(link):
    # The article's title, its DOI row, then the link set as a heading the
    # section classifier typed TITLE, with the byline and abstract under it.
    return _contents(
        [
            _row(1, TITLE, top=60, label="doc_title", font_size=18.0),
            _row(2, "Ada Kell and Ivo Marn", top=160, section_id=1),
            _row(3, "Norland University, Department of Geography", top=200, section_id=1),
            _row(4, ABSTRACT, top=260, label="abstract", section_id=1),
        ],
        sections=[
            _section(0, "Root"),
            _section(
                1, link, section_type=CanonicalSection.TITLE, bbox=(90.0, 110.0, 500.0, 140.0)
            ),
        ],
    )


@pytest.mark.parametrize(
    "link",
    [
        "http://doi.org/10.1234/shelf.5678",
        "https://doi.org/10.1234/shelf.5678",
        "DOI: 10.1234/shelf.5678",
        "www.shelf-letters.example/vol4",
    ],
)
def test_a_heading_that_is_only_a_link_roots_no_record(link):
    contents = _link_heading_contents(link)

    assert "title" not in _roles(contents)[link]
    resolution, issues = resolve_front_matter(contents, target_required=True)

    assert len(resolution.blocks) == 1
    assert resolution.selection_method == "unique_block"
    assert issues == ()


def test_a_heading_with_words_beside_its_link_can_still_be_a_title():
    heading = "Tide tables at www.shelf-letters.example and how to read them"
    contents = _link_heading_contents(heading)

    assert "title" in _roles(contents)[heading]


@pytest.mark.parametrize(
    "kicker",
    [
        "Full Length Research Paper",
        "Original Research Article",
        "Review Article",
        "Brief Report",
        "Short Communications",
    ],
)
def test_a_qualified_article_type_label_is_neither_title_nor_byline(kicker):
    # The classifier reads the capitalised label as a byline; under a journal's
    # name that made the name a record of its own, with the DOI row above it.
    contents = _contents(
        [
            _row(1, "Volume 9, pages 420-426. DOI: 10.1234/shelf.5678", top=40),
            _row(2, kicker, top=120),
            _row(3, TITLE, top=160, label="doc_title", font_size=18.0),
            _row(4, "Ada Kell and Ivo Marn", top=200),
            _row(5, "Norland University, Department of Geography", top=240),
            _row(6, ABSTRACT, top=300, label="abstract"),
        ],
        sections=[
            _section(0, "Root"),
            _section(
                1,
                "Shelf Letters of the Northern Seas",
                section_type=CanonicalSection.TITLE,
                bbox=(90.0, 80.0, 500.0, 110.0),
            ),
        ],
        byline_scores=(2,),
    )

    assert _roles(contents)[kicker].isdisjoint({"title", "byline"})
    candidates = collect_front_matter_candidates(contents)
    assert len(group_front_matter_blocks(candidates)) == 1
    resolution, issues = resolve_front_matter(contents, target_required=True)
    assert resolution.selected_block_id is not None
    assert issues == ()


@pytest.mark.parametrize(
    "text",
    ["Review", "Editorial", "A Research Paper on Tides", "Paper Boats in Research Reports"],
)
def test_a_bare_type_word_or_a_title_naming_a_type_stays_eligible(text):
    contents = _contents([_row(1, text, top=60, label="doc_title", font_size=18.0)])

    assert "title" in _roles(contents)[text]


@pytest.mark.parametrize("line_break", ["\n", "\r\n"])
def test_a_structured_abstract_box_is_abstract_text_not_a_second_title(line_break):
    box = line_break.join(
        [
            "ABSTRACT",
            "STUDY DESIGN",
            "METHOD OBJECTIVE",
            "PLACE AND DURATION OF THE STUDY",
            "RESULTS CONCLUSION",
            "KEYWORDS To measure how far sand travels along the shelf, "
            "a survey was run over two seasons, and the distances were compared.",
        ]
    )
    contents = _contents(
        [
            _row(1, TITLE.upper(), top=60, label="doc_title", font_size=18.0),
            _row(2, "Ada Kell and Ivo Marn", top=110),
            _row(3, "Norland University, Department of Geography", top=150),
            _row(4, box, top=200),
            _row(5, "E-mail: kell@norland.example Submitted: July 24, 2023", top=420),
        ]
    )

    assert _roles(contents)[box].isdisjoint({"title", "byline"})
    resolution, issues = resolve_front_matter(contents, target_required=True)

    assert len(resolution.blocks) == 1
    assert resolution.selected_block_id is not None
    assert issues == ()


def test_a_title_region_that_opens_with_an_abstract_kicker_stays_a_title():
    # A conference abstract prints "ABSTRACT" over its title in the title's own
    # region: the layout calls the region a title, and the box rule stands aside.
    text = f"ABSTRACT\n{TITLE}"
    contents = _contents([_row(1, text, top=60, label="doc_title", font_size=18.0)])

    assert "title" in _roles(contents)[text]


@pytest.mark.parametrize(
    "title", ["Abstract Algebra for Tide Tables", "Abstract Algebra\nfor Tide Tables"]
)
def test_a_title_that_only_starts_with_the_word_abstract_stays_a_title(title):
    contents = _contents([_row(1, title, top=60, label="doc_title", font_size=18.0)])

    assert "title" in _roles(contents)[title]


@pytest.mark.parametrize(
    "cited",
    [
        f"Kell A and Marn IB (2026) {TITLE}.",
        f"Kell A, Marn IB, van der Orr C-D (2026) {TITLE}.",
        f"Kell, A., & Marn, I. B. (2026). {TITLE}.",
        f"Kell A, et al. (2026) {TITLE}.",
        f"Kell A (2026) {TITLE}.",
    ],
)
def test_the_papers_own_citation_in_a_box_roots_no_record(cited):
    # The box beside the title repeats it. As a second title it made two records
    # of one page, and the paper lost its title, its authors and its abstract.
    contents = _contents(
        [
            _row(1, "Edited by Ola Finn, Norland University", top=40),
            _row(2, cited, top=90, section_id=1),
            _row(3, "J. Tides 4:26. doi: 10.1234/shelf.5678", top=120, section_id=1),
            _row(4, "Ada Kell and Ivo B Marn", top=200, section_id=2),
            _row(5, "Norland University, Department of Geography", top=240, section_id=2),
            _row(6, ABSTRACT, top=300, label="abstract", section_id=2),
        ],
        sections=[
            _section(0, "Root"),
            _section(1, "CITATION", bbox=(90.0, 75.0, 500.0, 88.0)),
            _section(
                2, TITLE, section_type=CanonicalSection.TITLE, bbox=(90.0, 160.0, 500.0, 190.0)
            ),
        ],
        byline_scores=(2,),
        role="title",
    )

    assert "title" not in _roles(contents)[cited]
    resolution, issues = resolve_front_matter(contents, target_required=True)

    assert resolution.selection_method == "unique_block"
    assert issues == ()


@pytest.mark.parametrize(
    "title",
    [
        "The tides of the northern shelf (2019) and what they carry",
        "Sand, wind and water (2019): a survey of the northern shelf",
    ],
)
def test_a_title_with_a_year_in_it_can_still_be_a_title(title):
    contents = _contents(
        [
            _row(1, title, top=60),
            _row(2, "Ada Kell and Ivo Marn", top=100),
            _row(3, ABSTRACT, top=160, label="abstract"),
        ],
        byline_scores=(1,),
        role="title",
    )

    assert "title" in _roles(contents)[title]
