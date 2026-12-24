"""Sections for end-matter statements printed under a run-in label."""

from __future__ import annotations

import pytest

from bibr.paper_contents import CanonicalSection, PaperContents, PaperSection, PaperSentence
from bibr.structure.statement_sections import METHOD, section_labelled_statements

PROSE = "The intervention reduced symptoms in both cohorts and the effect held at follow-up."


def _contents(sections: list[PaperSection], sentences: list[PaperSentence]) -> PaperContents:
    sections_text: dict[int, str] = {}
    for sent in sentences:
        sections_text[sent.section_id] = (
            sections_text.get(sent.section_id, "") + " " + sent.text
        ).strip()
    return PaperContents(
        sentences=sentences, sections=sections, tables=[], links=[], sections_text=sections_text
    )


def _row(text_id: int, text: str, section_id: int, paragraph_id: int, styled: str | None = None):
    return PaperSentence(text_id, text, section_id, paragraph_id, styled_source=styled)


def _springer_tail():
    sections = [
        PaperSection(1, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
        PaperSection(2, "Conclusion", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias"),
        PaperSection(3, "References", 1, 0, CanonicalSection.REFERENCES, 1.0, "exact_alias"),
    ]
    sentences = [
        _row(1, "Patients were enrolled at two centres.", 1, 1),
        _row(2, PROSE, 2, 2),
        _row(3, "Larger trials are needed.", 2, 2),
        _row(
            4,
            "Funding This study was supported by the Swiss National Science Foundation.",
            2,
            3,
            "<b>Funding</b> This study was supported by the Swiss National Science Foundation. "
            "Open access funding provided by the University of Bern.",
        ),
        _row(5, "Open access funding provided by the University of Bern.", 2, 3),
        _row(
            6,
            "Data availability The datasets are available from the corresponding author.",
            2,
            4,
            "<b>Data availability</b> The datasets are available from the corresponding author.",
        ),
        _row(7, "Acknowledgements We thank the nursing staff.", 2, 5),
        _row(8, "Conflict of interest: The authors declare none.", 2, 6),
        _row(9, "Smith J. A trial. Lancet. 2020.", 3, 7),
    ]
    return _contents(sections, sentences), sentences


def test_labelled_paragraphs_that_close_a_conclusion_get_their_sections():
    contents, sentences = _springer_tail()
    before = [sent.text for sent in sentences]

    done = section_labelled_statements(contents)

    assert done == ["funding", "open_data", "coi"]
    by_type = {s.section_type: s for s in contents.sections if s.classification_source == METHOD}
    funding = by_type[CanonicalSection.FUNDING]
    data = by_type[CanonicalSection.OPEN_DATA]
    coi = by_type[CanonicalSection.COI]
    assert [funding.header, data.header, coi.header] == [
        "Funding",
        "Data availability",
        "Conflict of interest",
    ]
    assert all(s.header_is_synthetic and s.level == 1 for s in (funding, data, coi))
    assert [s.section_id for s in sentences] == [
        1,
        2,
        2,
        funding.section_id,
        funding.section_id,
        data.section_id,
        2,
        coi.section_id,
        3,
    ]
    # The text is untouched and the new sections follow the Conclusion in print order.
    assert [sent.text for sent in sentences] == before
    assert [s.section_id for s in contents.sections] == [
        1,
        2,
        funding.section_id,
        data.section_id,
        coi.section_id,
        3,
    ]
    assert contents.sections_text[funding.section_id].startswith("Funding This study")
    assert "Funding" not in contents.sections_text[2]


def test_statement_under_another_statements_section_or_a_container_moves():
    sections = [
        PaperSection(1, "Declarations", 1, 0, CanonicalSection.UNKNOWN, 0.0, None),
        PaperSection(2, "Funding", 2, 1, CanonicalSection.FUNDING, 1.0, "exact_alias"),
    ]
    sentences = [
        _row(1, "Ethics approval: The study was approved by the regional committee.", 1, 1),
        _row(2, "Consent for publication Not applicable.", 1, 2),
        _row(3, "No external funding was received.", 2, 3),
        _row(4, "Competing interests. None declared.", 2, 4),
        _row(5, "Funding: repeated here by the typesetter.", 2, 5),
    ]
    contents = _contents(sections, sentences)

    assert section_labelled_statements(contents) == ["ethics", "coi"]

    types = {s.section_id: s.section_type for s in contents.sections}
    assert types[sentences[0].section_id] == CanonicalSection.ETHICS
    assert sentences[1].section_id == 1
    assert sentences[2].section_id == 2
    assert types[sentences[3].section_id] == CanonicalSection.COI
    assert sentences[4].section_id == 2  # already in a section of its type
    ethics = next(s for s in contents.sections if s.section_type == CanonicalSection.ETHICS)
    coi = next(s for s in contents.sections if s.section_type == CanonicalSection.COI)
    # Both are printed under "Declarations", like the "Funding" heading there.
    assert (ethics.level, ethics.parent_section_id) == (2, 1)
    assert (coi.level, coi.parent_section_id) == (2, 1)


def test_run_in_statements_are_listed_under_the_declarations_heading_before_them():
    """Springer prints the licence below the statements: the heading's own first row
    comes last, and the heading was exported behind the statements it groups."""
    from bibr.export.structure_ids import export_ids

    sections = [
        PaperSection(1, "Conclusion", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias"),
        PaperSection(2, "Declarations", 1, 0, CanonicalSection.UNKNOWN, 0.0, None),
        PaperSection(3, "References", 1, 0, CanonicalSection.REFERENCES, 1.0, "exact_alias"),
    ]
    sentences = [
        _row(1, PROSE, 1, 1),
        _row(2, "Competing interests: The authors declare none.", 2, 2),
        _row(3, "Ethical approval: The regional committee approved the study.", 2, 3),
        _row(4, "Open Access This article is licensed under a Creative Commons licence.", 2, 4),
        _row(5, "Smith J. A trial. Lancet. 2020.", 3, 5),
    ]
    contents = _contents(sections, sentences)

    assert section_labelled_statements(contents) == ["coi", "ethics"]

    ids = export_ids(contents)
    assert [(s.header, s.level, ids.section_id(s.parent_section_id)) for s in ids.sections] == [
        ("Conclusion", 1, None),
        ("Declarations", 1, None),
        ("Competing interests", 2, 2),
        ("Ethical approval", 2, 2),
        ("References", 1, None),
    ]


@pytest.mark.parametrize(
    "text, styled",
    [
        # A sentence that happens to open with the word.
        ("Funding Agencies should weigh these findings when they set priorities.", None),
        # The whole paragraph is bold: nothing sets the label off.
        (
            "Funding This study was supported by the foundation.",
            "<b>Funding This study was supported by the foundation.</b>",
        ),
        # Only part of the label is in the face.
        (
            "Data availability The datasets are public.",
            "<b>Data</b> availability The datasets are public.",
        ),
        # The label alone is a heading row, not a paragraph.
        ("Conflict of interest", "<b>Conflict of interest</b>"),
    ],
)
def test_a_label_that_does_not_stand_apart_is_left(text, styled):
    sections = [
        PaperSection(1, "Conclusion", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias")
    ]
    sentences = [_row(1, PROSE, 1, 1), _row(2, text, 1, 2, styled)]
    contents = _contents(sections, sentences)

    assert section_labelled_statements(contents) == []
    assert [s.section_id for s in sentences] == [1, 1]
    assert len(contents.sections) == 1


def test_labelled_paragraph_inside_the_body_stays():
    """Before later body rows, or followed by more discussion, the paragraph is body text."""
    sections = [
        PaperSection(1, "Discussion", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias"),
        PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
        PaperSection(3, "Conclusions", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias"),
    ]
    sentences = [
        _row(1, "Ethical considerations. Generative models raise questions of consent.", 1, 1),
        _row(2, "Samples were sequenced on one platform.", 2, 2),
        _row(3, "Ethical considerations. Consent models need rethinking for such data.", 3, 3),
        _row(4, PROSE, 3, 4),
    ]
    contents = _contents(sections, sentences)

    assert section_labelled_statements(contents) == []
    assert [s.section_id for s in sentences] == [1, 2, 3, 3]


@pytest.mark.parametrize(
    "section_type",
    [
        CanonicalSection.ABSTRACT,
        CanonicalSection.KEYWORDS,
        CanonicalSection.TITLE,
        CanonicalSection.FOOTNOTE,
        CanonicalSection.REFERENCES,
        CanonicalSection.METHODS,
    ],
)
def test_front_matter_notes_references_and_body_sections_keep_their_rows(section_type):
    sections = [PaperSection(1, "Section", 1, 0, section_type, 1.0, "exact_alias")]
    sentences = [_row(1, "Funding: The work was funded by the national agency.", 1, 1)]
    contents = _contents(sections, sentences)

    assert section_labelled_statements(contents) == []
    assert sentences[0].section_id == 1


def test_mdpi_run_in_author_contributions_and_acknowledgments_split_out_of_discussion():
    sections = [
        PaperSection(
            1, "2. Materials and Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"
        ),
        PaperSection(2, "4. Conclusions", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias"),
        PaperSection(3, "References", 1, 0, CanonicalSection.REFERENCES, 1.0, "exact_alias"),
    ]
    sentences = [
        _row(1, "Samples were collected at two field sites.", 1, 1),
        _row(2, PROSE, 2, 2),
        _row(
            3,
            "Author Contributions: Conceptualization, A.K. and B.M.; writing, A.K.",
            2,
            3,
        ),
        _row(4, "Funding: This research was funded by the Alpine Science Board, grant 42.", 2, 4),
        _row(
            5,
            "Institutional Review Board Statement: Approved by the Northbridge Ethics Board.",
            2,
            5,
        ),
        _row(
            6,
            "Informed Consent Statement: Informed consent was obtained from all participants.",
            2,
            6,
        ),
        _row(
            7,
            "Data Availability Statement: Data are available on request from the authors.",
            2,
            7,
        ),
        _row(8, "Acknowledgments: We thank the greenhouse technicians for assistance.", 2, 8),
        _row(9, "Conflicts of Interest: The authors declare no conflict of interest.", 2, 9),
        _row(10, "Roe J. Field protocol. Flora. 2022.", 3, 10),
    ]
    contents = _contents(sections, sentences)

    done = section_labelled_statements(contents)

    assert done == [
        "author_contributions",
        "funding",
        "ethics",
        "ethics",
        "open_data",
        "acknowledgment",
        "coi",
    ]
    split = [s for s in contents.sections if s.classification_source == METHOD]
    assert [(s.section_type, s.header, s.level, s.parent_section_id) for s in split] == [
        (CanonicalSection.AUTHOR_CONTRIBUTIONS, "Author Contributions", 1, 0),
        (CanonicalSection.FUNDING, "Funding", 1, 0),
        (CanonicalSection.ETHICS, "Institutional Review Board Statement", 1, 0),
        (CanonicalSection.ETHICS, "Informed Consent Statement", 1, 0),
        (CanonicalSection.OPEN_DATA, "Data Availability Statement", 1, 0),
        (CanonicalSection.ACKNOWLEDGMENT, "Acknowledgments", 1, 0),
        (CanonicalSection.COI, "Conflicts of Interest", 1, 0),
    ]
    assert [s.text_id for s in sentences if s.section_id == 2] == [2]


@pytest.mark.parametrize("chapter", [CanonicalSection.DISCUSSION, CanonicalSection.RESULTS])
def test_run_in_statements_closing_a_discussion_subsection_are_level_one(chapter):
    sections = [
        PaperSection(1, "4. Results and Discussion", 1, 0, chapter, 1.0, "exact_alias"),
        PaperSection(2, "4.1. Limitations", 2, 1, CanonicalSection.DISCUSSION, 1.0, "exact_alias"),
        PaperSection(3, "References", 1, 0, CanonicalSection.REFERENCES, 1.0, "exact_alias"),
    ]
    sentences = [
        _row(1, PROSE, 1, 1),
        _row(2, "The sample size was modest and warrants replication.", 2, 2),
        _row(3, "Funding: Supported by the Alpine Science Board.", 2, 3),
        _row(4, "Data Availability Statement: Data are openly archived.", 2, 4),
        _row(5, "Conflicts of Interest: The authors declare no conflict of interest.", 2, 5),
        _row(6, "Roe J. Field protocol. Flora. 2022.", 3, 6),
    ]
    contents = _contents(sections, sentences)

    done = section_labelled_statements(contents)

    assert done == ["funding", "open_data", "coi"]
    split = [s for s in contents.sections if s.classification_source == METHOD]
    assert [(s.header, s.level, s.parent_section_id) for s in split] == [
        ("Funding", 1, 0),
        ("Data Availability Statement", 1, 0),
        ("Conflicts of Interest", 1, 0),
    ]


def test_authors_contributions_with_a_curly_apostrophe_get_their_section():
    sections = [
        PaperSection(1, "Appendix", 1, 0, CanonicalSection.APPENDIX, 1.0, "exact_alias"),
        PaperSection(2, "Glossary", 2, 1, CanonicalSection.UNKNOWN, 1.0, "exact_alias"),
    ]
    sentences = [
        _row(1, "Whānau: the extended family.", 2, 1),
        _row(
            2,
            "Authors’ contributions JR planned the study.",
            2,
            2,
            "<b>Authors’ contributions</b> JR planned the study.",
        ),
    ]
    contents = _contents(sections, sentences)

    assert section_labelled_statements(contents) == ["author_contributions"]
    new = contents.sections[-1]
    assert (new.header, new.level, new.parent_section_id) == ("Authors’ contributions", 1, 0)


def test_a_paragraph_going_on_in_lower_case_stays_with_its_statement():
    # A page break cut the paragraph in two.
    contents, sentences = _springer_tail()
    sentences[7:8] = [
        _row(8, "Conflict of interest: JR has received fees from Northwind, Contoso,", 2, 6),
        _row(10, "and Fabrikam, among others", 2, 8),
        _row(11, "e-mail: jane.roe@example.org", 2, 9),
    ]

    section_labelled_statements(contents)

    assert sentences[7].section_id == sentences[8].section_id != 2
    assert sentences[9].section_id == 2


@pytest.mark.parametrize(
    ("statement", "following"),
    [
        ("Conflict of interest: None.", "a) See the list."),
        ("Conflict of interest: None", "The journal stays neutral."),
    ],
)
def test_the_paragraph_after_a_finished_statement_stays_where_it_was(statement, following):
    sections = [PaperSection(1, "Declarations", 1, 0, CanonicalSection.UNKNOWN)]
    sentences = [_row(1, statement, 1, 1), _row(2, following, 1, 2)]

    assert section_labelled_statements(_contents(sections, sentences)) == ["coi"]
    assert sentences[1].section_id == 1


def test_a_statement_outside_every_section_gets_a_section_at_level_one():
    sections = [PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN)]
    contents = _contents(sections, [_row(1, "Funding: Supported by the Alpine Board.", 0, 1)])

    assert section_labelled_statements(contents) == ["funding"]
    assert (contents.sections[-1].level, contents.sections[-1].parent_section_id) == (1, 0)


@pytest.mark.parametrize(
    ("heading", "done"),
    [("OPEN ACCESS", ["funding", "coi"]), ("Study setting", [])],
    ids=["masthead", "part of the text"],
)
def test_statements_in_the_margin_of_the_first_page_get_their_sections(heading, done):
    sections = [
        PaperSection(1, heading, 1, 0, CanonicalSection.UNKNOWN),
        PaperSection(2, "Introduction", 1, 0, CanonicalSection.INTRODUCTION, 1.0, "exact_alias"),
    ]
    sentences = [
        _row(1, "Citation: Nadarević L (2026) Faces in old age. J Mem 21(5): e1.", 1, 1),
        _row(2, "Funding: This study was supported by the Alpine Research Board.", 1, 2),
        _row(3, "Competing interests: The authors have declared none.", 1, 3),
        _row(4, PROSE, 2, 4),
    ]
    contents = _contents(sections, sentences)

    assert section_labelled_statements(contents) == done
    assert [sent.section_id for sent in sentences] == [1, *([3, 4] if done else [1, 1]), 2]


def test_labels_printed_in_lower_case_open_a_statement_each():
    contents, sentences = _springer_tail()
    sentences[3:8] = [
        _row(4, "funding: Alpine Science Board", 2, 3),
        _row(5, "conflicts of interest: none", 2, 4),
        _row(6, "data availability: on request", 2, 5),
        _row(7, "consent to participate: obtained", 2, 6),
    ]

    assert section_labelled_statements(contents) == ["funding", "coi", "open_data", "ethics"]


@pytest.mark.parametrize(
    "last",
    [
        "Authorship contributions: JR planned the study.",
        "CRediT author statement: JR planned the study.",
        "Publisher’s Note The publisher remains neutral.",
    ],
)
def test_statements_before_another_labelled_paragraph_get_their_sections(last):
    contents, sentences = _springer_tail()
    sentences.insert(8, _row(10, last, 2, 8))

    assert section_labelled_statements(contents)[:3] == ["funding", "open_data", "coi"]


@pytest.mark.parametrize(
    "label", ["Authors’ contributions", "Authors' contributions", "Consent to participate"]
)
def test_merge_runin_statement_labels_leaves_a_label_without_a_field_of_its_own(label):
    from bibr.structure.assembler import DocumentAssembler
    from bibr.structure.pdf_parser import _merge_runin_statement_labels

    assembler = DocumentAssembler()
    assembler.append(
        f"{label} JR obtained it.", page_number=9, section_id=3, needs_segmentation=True
    )

    assert _merge_runin_statement_labels(assembler, [[label, "JR obtained it."]]) == [
        [label, "JR obtained it."]
    ]


def test_merge_runin_statement_labels_joins_a_label_closed_by_a_mark():
    from bibr.structure.assembler import DocumentAssembler
    from bibr.structure.pdf_parser import _merge_runin_statement_labels

    assembler = DocumentAssembler()
    assembler.append(
        "Acknowledgments: We thank Ada.", page_number=9, section_id=3, needs_segmentation=True
    )

    assert _merge_runin_statement_labels(assembler, [["Acknowledgments:", "We thank Ada."]]) == [
        ["Acknowledgments: We thank Ada."]
    ]


def test_a_label_in_a_row_of_its_own_opens_the_section_of_its_paragraph():
    sections = [PaperSection(1, "Declarations", 1, 0, CanonicalSection.UNKNOWN)]
    styled = "<b>Authors’ contributions</b> JR planned the study."
    sentences = [
        _row(1, "Authors’ contributions", 1, 1, styled),
        _row(2, "JR planned the study.", 1, 1, styled),
        # No label, but a heading in a paragraph of its own, and a sentence in one face.
        _row(3, "Funding", 1, 2, "<b>Funding</b>"),
        _row(4, "The Alpine Board paid.", 1, 3),
        _row(5, "Acknowledgements", 1, 4, "Acknowledgements We thank the editors."),
        _row(6, "We thank the editors.", 1, 4, "Acknowledgements We thank the editors."),
    ]
    contents = _contents(sections, sentences)

    assert section_labelled_statements(contents) == ["author_contributions"]
    assert contents.sections[-1].header == "Authors’ contributions"
    assert [s.section_id for s in sentences] == [2, 2, 1, 1, 1, 1]


def test_merge_runin_statement_labels_keeps_ethics_label_attached_to_method_prose():
    from bibr.structure.assembler import DocumentAssembler
    from bibr.structure.pdf_parser import _merge_runin_statement_labels

    assembler = DocumentAssembler()
    assembler.append(
        "Ethics approval and consent to participate 200 paraffin-embedded samples.",
        page_number=2,
        section_id=3,
        needs_segmentation=True,
    )
    assembler.append(
        "Please see the ethics approval. Controls were matched.",
        page_number=2,
        section_id=3,
        needs_segmentation=True,
    )

    merged = _merge_runin_statement_labels(
        assembler,
        [
            ["Ethics approval and consent to participate", "200 paraffin-embedded samples."],
            ["Please see the ethics approval.", "Controls were matched."],
        ],
    )

    assert merged == [
        ["Ethics approval and consent to participate 200 paraffin-embedded samples."],
        ["Please see the ethics approval.", "Controls were matched."],
    ]


def test_cross_page_capitalized_institutional_continuation_joins_while_new_paragraph_stays_split():
    from bibr.structure.parse_text import TextHandlersMixin

    assert TextHandlersMixin._is_capitalized_cross_page_continuation(
        "‘‘The study was approved by the Ethics Committee of the First Affiliated Hospital of Xi'an",
        "Jiaotong University School’’. (Ethical Application Ref: 2024-01).",
    )
    assert TextHandlersMixin._is_capitalized_cross_page_continuation(
        "The study was approved by the Ethics Committee of the First Affiliated Hospital of Xi'an",
        "Jiaotong University School. Informed consent was obtained.",
    )
    assert not TextHandlersMixin._is_capitalized_cross_page_continuation(
        "An intentionally incomplete fragment",
        "A New Paragraph starts here.",
    )


def test_run_in_statements_stand_under_their_printed_labels():
    """The statement tagger comes first, then the run-in labels, as in a run."""
    from bibr.statement_tagger.pipeline import apply_section_statements, content_blocks
    from tests.statement_tagger.test_pipeline import KeywordTagger

    sections = [
        PaperSection(
            1, "2. Materials and Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"
        ),
        PaperSection(2, "4. Conclusions", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias"),
        PaperSection(3, "References", 1, 0, CanonicalSection.REFERENCES, 1.0, "exact_alias"),
    ]
    labelled = [
        ("Author Contributions", "A.K. and B.M. contributed to the design and the writing."),
        ("Funding", "This research was funded by the Alpine Science Board, grant 42."),
        ("Institutional Review Board Statement", "Approved by the Northbridge Ethics Board."),
        ("Informed Consent Statement", "Informed consent was obtained from all participants."),
        ("Data Availability Statement", "Data are available on request from the authors."),
        ("Acknowledgements", "We thank the greenhouse technicians for assistance."),
        ("Conflicts of Interest", "The authors declare no conflicts of interest."),
    ]
    sentences = [
        _row(1, "Samples were collected at two field sites.", 1, 1),
        _row(2, PROSE, 2, 2),
        *(
            _row(number, f"{label}: {text}", 2, number)
            for number, (label, text) in enumerate(labelled, start=3)
        ),
        _row(10, "Roe J. Field protocol. Flora. 2022.", 3, 10),
    ]
    contents = _contents(sections, sentences)
    blocks = content_blocks(contents)
    statements = KeywordTagger().tag([block.text for block in blocks])

    apply_section_statements(contents, statements, blocks)
    section_labelled_statements(contents)

    section_of = {section.section_id: section for section in contents.sections}
    placed = [section_of[sentence.section_id] for sentence in contents.sentences]
    assert [section.header for section in placed] == [
        "2. Materials and Methods",
        "4. Conclusions",
        *(label for label, _text in labelled),
        "References",
    ]
    assert {section.level for section in placed} == {1}
