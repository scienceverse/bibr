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
