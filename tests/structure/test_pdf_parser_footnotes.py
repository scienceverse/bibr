"""Tests for footnote handling in PDFParser."""

import pytest


def test_footnote_xref_targets_the_footnote_text():
    """A footnote xref points at the footnote's own text row (``text_id``), the
    key the export's ``target_id`` names, not at its ordinal or the section id
    the parser counter assigned."""
    from bibr.paper_contents import PaperContents
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(json_result=[])
    contents = PaperContents(
        sentences=[],
        sections=[],
        tables=[],
        links=[],
        sections_text={},
    )
    # Seed two pending footnotes, printed with their marks.
    parser._footnotes.record(
        text="1 first footnote text", page_number=1, body_section_id=0, deferred_text_index=0
    )
    parser._footnotes.record(
        text="2 second footnote text", page_number=1, body_section_id=0, deferred_text_index=1
    )
    parser._deferred_last_text_id = [None]
    parser._section_counter = 5
    parser._sentence_counter = 100
    parser._paragraph_counter = 50

    parser.create_content_sections(contents)
    foot_xrefs = [x for x in contents.xrefs if x.xref_type == "foot"]
    footnote_text_ids = [s.text_id for s in contents.sentences if "footnote text" in s.text]
    assert footnote_text_ids == [100, 101]
    assert [x.xref_id for x in foot_xrefs] == footnote_text_ids
    assert [x.contents for x in foot_xrefs] == ["1", "2"]


def test_a_note_without_a_mark_is_referenced_from_nowhere():
    """An author note or text taken for a note prints no mark, so no sentence
    refers to it: it becomes a footnote row without a xref, instead of one
    whose contents is an ordinal printed nowhere."""
    from bibr.paper_contents import PaperContents
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(json_result=[])
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    parser._footnotes.record(
        text="Correspondence should be addressed to J. Doe.",
        page_number=1,
        body_section_id=0,
        deferred_text_index=0,
    )
    parser._footnotes.record(
        text="* All prices are in euros.",
        page_number=1,
        body_section_id=0,
        deferred_text_index=0,
    )
    parser._deferred_last_text_id = [None]
    parser._sentence_counter = 100

    parser.create_content_sections(contents)

    notes = [s for s in contents.sections if s.synthetic_kind == "footnote"]
    assert [n.footnote_label for n in notes] == [None, "*"]
    assert [x.contents for x in contents.xrefs if x.xref_type == "foot"] == ["*"]


@pytest.mark.parametrize(
    ("note", "page", "referenced"),
    [
        ("4 Department of Medicine, Nord University, Bodø, Norway", 1, False),
        ("9 Northwell Health, Manhasset, NY, USA", 2, False),
        ("* Corresponding author. 149 College Street, Toronto, Canada.", 1, False),
        ("* Jane Doe j.doe@uni.example", 1, False),
        ("* Jane‑Ann Doe j.doe@uni.example; doe@mail.example", 1, False),
        ("† Jane Doe and Max Roe contributed equally to this work.", 1, False),
        ("1 The interviews were held at the University of Haifa.", 1, True),
        ("1 This work was supported by the Ministry of Health.", 1, True),
        ("1 The data can be had from j.doe@uni.example", 1, True),
        ("2 Both factors contributed equally to the variance.", 1, True),
        # A source is a list of names and places as well.
        ("1 Jane Doe, A History of Towns (London: Faber, 1990), 5.", 1, True),
        ("2 National Archives, London, Colonial Office Papers.", 2, True),
        ("3 Ministry of Health, Annual Report (Oslo, 1990).", 1, True),
        ("4 Ministry of Health, Annual Report, Oslo, 12–14.", 1, True),
        # Later in a paper an institution is the source of something.
        ("12 Ministry of Health, Annual Report, Oslo", 7, True),
        ("* Fisher’s exact test, t test, and chi-square test.", 1, True),
    ],
)
def test_the_mark_of_an_author_note_is_no_reference_from_the_text(note, page, referenced):
    from bibr.paper_contents import PaperContents, PaperSentence
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(json_result=[])
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    parser.sentences = [PaperSentence(1, "A sentence.", 0, 1, page_number=1)]
    parser._footnotes.record(text=note, page_number=page, body_section_id=0, deferred_text_index=0)
    parser._deferred_last_text_id = [1]
    parser._sentence_counter = 100

    parser.create_content_sections(contents)

    assert [s.text for s in contents.sentences] == [note]
    assert [x.xref_type for x in contents.xrefs] == (["foot"] if referenced else [])


def test_footnote_xref_skips_display_formula_anchor():
    """Foot xrefs must not anchor on display-formula sentences.

    Display formulas export as "[equation]" placeholders, so an anchor
    there points consumers at text they never see. Mined from v12 econ
    outputs (48 xrefs / 25 papers): the last body sentence before a
    page-bottom footnote block is often the display formula itself
    ("The model is described as follows:" → formula → footnote block).
    """
    from bibr.paper_contents import PaperContents, PaperSentence
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(json_result=[])
    contents = PaperContents(
        sentences=[],
        sections=[],
        tables=[],
        links=[],
        sections_text={},
    )
    parser.sentences = [
        PaperSentence(
            text_id=10,
            text="The staggered DID model is described as follows:",
            section_id=1,
            paragraph_id=1,
        ),
        PaperSentence(
            text_id=11,
            text=r"y_{it} = \beta D_{it} + \epsilon_{it}",
            section_id=1,
            paragraph_id=2,
            is_display_formula=True,
        ),
    ]
    parser._footnotes.record(
        text="1 a real prose footnote", page_number=1, body_section_id=1, deferred_text_index=2
    )
    parser._deferred_last_text_id = [10, 11]

    parser.create_content_sections(contents)
    foot_xrefs = [x for x in contents.xrefs if x.xref_type == "foot"]
    assert len(foot_xrefs) == 1
    assert foot_xrefs[0].text_id == 10, (
        f"anchor should skip the formula sentence (11) for the prose one (10), "
        f"got {foot_xrefs[0].text_id}"
    )


def test_footnote_xref_keeps_formula_anchor_when_nothing_else_precedes():
    """If only formulas precede the footnote, the nearest formula anchor is
    still better than jumping to the document-start fallback."""
    from bibr.paper_contents import PaperContents, PaperSentence
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(json_result=[])
    contents = PaperContents(
        sentences=[],
        sections=[],
        tables=[],
        links=[],
        sections_text={},
    )
    parser.sentences = [
        PaperSentence(
            text_id=11,
            text=r"y = X\beta + \epsilon",
            section_id=1,
            paragraph_id=1,
            is_display_formula=True,
        ),
    ]
    parser._footnotes.record(
        text="1 footnote after a leading formula",
        page_number=1,
        body_section_id=1,
        deferred_text_index=1,
    )
    parser._deferred_last_text_id = [11]

    parser.create_content_sections(contents)
    foot_xrefs = [x for x in contents.xrefs if x.xref_type == "foot"]
    assert len(foot_xrefs) == 1
    assert foot_xrefs[0].text_id == 11


def _parser_with_entries(pages):
    """Parser whose deferred entry *i* printed on ``pages[i]`` emitted text_id i + 1."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(json_result=[])
    for index, page in enumerate(pages):
        parser.assembler.append(f"Sentence {index + 1}.", page, 1, True)
    parser._deferred_last_text_id = list(range(1, len(pages) + 1))
    return parser


def test_footnote_anchor_skips_an_entry_printed_after_the_note_page():
    """An entry that starts on a later page never anchors a note."""
    parser = _parser_with_entries([1, 2])

    assert parser._find_nearest_text_id(2, page_limit=1) == 1
    assert parser._find_nearest_text_id(2) == 2


def test_pageless_entry_does_not_win_over_an_on_page_sentence():
    """An entry without a page is only a fallback when nothing on the page precedes."""
    assert _parser_with_entries([1, None])._find_nearest_text_id(2, page_limit=1) == 1
    assert _parser_with_entries([None, 3])._find_nearest_text_id(2, page_limit=1) == 1


def test_paper_figure_has_body_section_id_field():
    from dataclasses import fields

    from bibr.paper_contents import PaperFigure, PaperTable

    fig_fields = {f.name for f in fields(PaperFigure)}
    tbl_fields = {f.name for f in fields(PaperTable)}
    assert "_body_section_id" in fig_fields
    assert "_body_section_id" in tbl_fields


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#146: a note whose box overlaps the caption box is exported in the caption and "
        "again as a footnote"
    ),
)
def test_vision_footnote_overlapping_caption_box_is_not_duplicated():
    from tests.layout_pages import parse_pages, region

    note = "Asterisks indicate p < 0.05."
    # The note's box lies half outside the caption's, so the layout step keeps both.
    contents = parse_pages(
        [
            [
                region("doc_title", "Test Paper", (50, 20, 950, 60)),
                region("paragraph_title", "Results", (50, 65, 950, 85)),
                region("text", "See Figure 1.", (50, 90, 950, 115)),
                region("image", "", (100, 120, 900, 400)),
                region("figure_title", f"Figure 1. Survival curves. {note}", (100, 410, 900, 480)),
                region("vision_footnote", note, (100, 450, 900, 505)),
            ]
        ]
    )

    assert sum(note in sentence.text for sentence in contents.sentences) == 1
