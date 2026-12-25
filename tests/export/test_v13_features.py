"""Tests for schema v13.0 features: text.kind, equation/stat split, bib_author,
7-pool xref resolution, identifier normalization, CorePaperExport, and opt-in diagnostics."""

from __future__ import annotations

import pandas as pd
import pytest

from bibr.export.json_export import _export_paper_payload, validate_export
from bibr.export.models import (
    CorePaperExport,
    PaperExport,
    PaperExportReader,
)
from bibr.input.file import InputFile, InputFormat
from bibr.models import Affiliation, FundingEntry, PaperAuthor, PaperMetadata, PaperReference
from bibr.paper import Paper
from bibr.paper_contents import (
    CanonicalSection,
    CaptionAssignment,
    CaptionAssignmentReceipt,
    CaptionCandidate,
    CitationCandidate,
    CitationLinkingReceipt,
    PaperContents,
    PaperEquation,
    PaperFigure,
    PaperSection,
    PaperSentence,
    PaperSupplement,
    PaperTable,
    PaperURLLink,
    PaperXref,
    ReferenceSegmentationAttempt,
    ReferenceYieldReceipt,
)
from tests.export.conftest import extraction_block


def _rich_v13_paper() -> Paper:
    """A paper exercising every new v13 feature in one object."""
    sections = [
        PaperSection(section_id=0, header="Root", level=0, parent_section_id=None),
        PaperSection(
            section_id=1,
            header="Abstract",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.ABSTRACT,
        ),
        PaperSection(
            section_id=2,
            header="1. Introduction",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.INTRODUCTION,
        ),
        PaperSection(
            section_id=3,
            header="2.1 Methods",
            level=2,
            parent_section_id=2,
            section_type=CanonicalSection.METHODS,
        ),
        PaperSection(
            section_id=4,
            header="References",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.REFERENCES,
        ),
        PaperSection(
            section_id=90,
            header="Figure 1",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.FIGURE,
            synthetic_kind="figure",
        ),
        PaperSection(
            section_id=91,
            header="Footnote 1",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.FOOTNOTE,
            synthetic_kind="footnote",
            footnote_label="1",
        ),
    ]
    sentences = [
        PaperSentence(
            text_id=1, text="Summary of work.", section_id=1, paragraph_id=1, page_number=1
        ),
        PaperSentence(
            text_id=2,
            text="See [1], Figure 1, Table 1, note 1, Data S1, Eq. (1), and Section 2.1.",
            section_id=2,
            paragraph_id=2,
            page_number=1,
        ),
        # Display formula interleaved in body — extracted to equation[], text_ids renumbered contiguously.
        PaperSentence(
            text_id=3,
            text=r"E = m c^2 \tag{1}",
            section_id=2,
            paragraph_id=3,
            page_number=1,
            is_display_formula=True,
        ),
        PaperSentence(
            text_id=4,
            text="The effect was significant, t(28) = 3.42, p < .001.",
            section_id=3,
            paragraph_id=4,
            page_number=2,
        ),
        PaperSentence(
            text_id=5,
            text=r"y = a + b x (A.1)",
            section_id=3,
            paragraph_id=5,
            page_number=2,
            is_display_formula=True,
        ),
        PaperSentence(
            text_id=6,
            text="Doe, J., & Smith, A. Jr. (2020). First work.",
            section_id=4,
            paragraph_id=6,
            page_number=3,
        ),
        PaperSentence(
            text_id=7,
            text="——— (2021). Second work by same authors.",
            section_id=4,
            paragraph_id=7,
            page_number=3,
        ),
        PaperSentence(
            text_id=8,
            text="Figure 1. Sample plot.",
            section_id=90,
            paragraph_id=8,
            page_number=2,
        ),
        PaperSentence(
            text_id=9,
            text="A clarifying footnote.",
            section_id=91,
            paragraph_id=9,
            page_number=2,
        ),
    ]
    xrefs = [
        PaperXref(xref_id=1, xref_type="bib", contents="[1]", text_id=2),
        PaperXref(xref_id=1, xref_type="figure", contents="Figure 1", text_id=2),
        PaperXref(xref_id=1, xref_type="table", contents="Table 1", text_id=2),
        PaperXref(xref_id=9, xref_type="foot", contents="1", text_id=2),
        PaperXref(xref_id=1, xref_type="supplementary", contents="Data S1", text_id=2),
        PaperXref(xref_id=1, xref_type="equation", contents="Eq. (1)", text_id=2),
        PaperXref(xref_id=0, xref_type="section", contents="Section 2.1", text_id=2),
    ]
    equations = [
        PaperEquation(
            text_id=4,
            grp_id=1,
            lhs="t",
            df="28",
            comp="=",
            rhs="3.42",
        ),
        PaperEquation(
            text_id=4,
            grp_id=1,
            lhs="p",
            df="",
            comp="<",
            rhs=".001",
        ),
    ]
    contents = PaperContents(
        sentences=sentences,
        sections=sections,
        sections_text={},
        xrefs=xrefs,
        equations=equations,
        figures=[
            PaperFigure(
                figure_id=1,
                page_number=2,
                image_b64=None,
                label="1",
                caption="Figure 1. Sample plot.",
                section_id=90,
            )
        ],
        tables=[
            PaperTable(
                table_id=1,
                df=pd.DataFrame([["1"]], columns=["A"]),
                tbl_html="<table></table>",
                section_id=3,
                page_number=2,
                label="1",
                caption="Table 1.",
            )
        ],
        supplements=[
            PaperSupplement(supplement_id=1, label="Data S1", url="https://example.org/data-s1")
        ],
        links=[
            PaperURLLink(
                url="https://example.org/code",
                link_text="code",
                section_id=3,
                paragraph_id=4,
                text_id=4,
            )
        ],
        citation_receipt=CitationLinkingReceipt(
            style_scores={"numeric": 1.0},
            candidates=(
                CitationCandidate(
                    text_id=2,
                    start=4,
                    end=7,
                    raw="[1]",
                    style="numeric",
                    bib_ids=(1,),
                    evidence=("bracket",),
                    confidence=0.98,
                    accepted=True,
                    rejection_reasons=(),
                ),
            ),
            resolved_candidate_fraction=1.0,
            unique_linked_bib_fraction=0.5,
        ),
        caption_assignment_receipt=CaptionAssignmentReceipt(
            candidates=(
                CaptionCandidate(
                    caption_id="c1",
                    text="Figure 1. Sample plot.",
                    object_type="figure",
                    page_number=2,
                    bbox=None,
                    source_index=0,
                ),
            ),
            assignments=(
                CaptionAssignment(
                    caption_id="c1",
                    object_id="figure:1",
                    score=0.95,
                    reasons=("same_page",),
                ),
            ),
        ),
        reference_yield_receipt=ReferenceYieldReceipt(
            credible_source_starts=2,
            attempts=(
                ReferenceSegmentationAttempt(
                    strategy="geom",
                    spans=((0, 10),),
                    credible_starts=2,
                    selected=True,
                    reason_flags=(),
                ),
            ),
            selected_spans=((0, 10),),
            source_character_coverage=0.95,
            parsed_count=2,
            valid_count=2,
            duplicate_rate=0.0,
            reason_flags=(),
        ),
    )
    metadata = PaperMetadata(
        title="Rich v13 Paper",
        abstract="Summary of work.",
        doi="10.1234/V13.Test",
        pmid="PMID: 12345678",
        pmcid="pmc9876543",
        issn="1234567x",
        authors=[
            PaperAuthor(
                author_id=1, given="Jane", family="Doe", affiliation="University of Example"
            )
        ],
        affiliations=[Affiliation(text="University of Example", author_ids=[1])],
        funding=[FundingEntry(funder="Science Foundation", award_ids=["G-1"])],
        references=[
            PaperReference(
                bib_id=1,
                text_id=6,
                title="First work",
                authors="Doe, J., & Smith, A.",
                year=2020,
                pmid="PMID: 555666",
                first_page=None,
                volume=None,
                container=None,
            ),
            PaperReference(
                bib_id=2,
                text_id=7,
                title="Second work by same authors",
                authors="———",
                year=2021,
                first_page=None,
                volume=None,
                container=None,
            ),
        ],
    )
    inp = InputFile(
        path="/tmp/rich_v13.pdf",
        file_hash="a" * 16,
        sha256="a" * 64,
        input_format=InputFormat(".pdf", "application/pdf", "pdf"),
    )
    paper = Paper(input_file=inp, contents=contents, metadata=metadata)
    paper.extraction = extraction_block()
    return paper


def test_text_kinds_equation_split_and_contiguous_remapping():
    payload = _export_paper_payload(_rich_v13_paper())
    assert validate_export(payload) == []
    assert payload["schema_version"] == "13.0"

    # No "[equation]" sentinels remain in text[].
    assert not any(row["text"] == "[equation]" for row in payload["text"])
    # Contiguous 1..N text_ids after 2 display formulas were split out of 9 internal sentences -> 7.
    assert [row["text_id"] for row in payload["text"]] == list(range(1, 8))
    assert [row["kind"] for row in payload["text"]] == [
        "abstract",
        "body",
        "body",
        "reference",
        "reference",
        "caption",
        "footnote",
    ]

    # Display equations live in equation[] with extracted labels.
    assert len(payload["equation"]) == 2
    assert payload["equation"][0]["equation_id"] == 1
    assert payload["equation"][0]["label"] == "1"
    assert payload["equation"][0]["latex"] == r"E = m c^2 \tag{1}"
    assert payload["equation"][1]["equation_id"] == 2
    assert payload["equation"][1]["label"] == "A.1"
    assert payload["equation"][1]["latex"] == r"y = a + b x (A.1)"

    # Inline stats live in stat[], with text_id remapped (internal 4 -> exported 3).
    assert "eq" not in payload
    assert len(payload["stat"]) == 2
    assert [s["stat_id"] for s in payload["stat"]] == [1, 2]
    assert all(s["text_id"] == 3 for s in payload["stat"])
    assert [s["verbatim"] for s in payload["stat"]] == ["t(28) = 3.42", "p < .001"]
    # URL text_id also remapped from 4 -> 3.
    assert payload["url"][0]["text_id"] == 3


def test_bib_author_table_and_repeated_author_rule():
    payload = _export_paper_payload(_rich_v13_paper())
    # Verbatim bib[].authors is preserved untouched.
    assert payload["bib"][0]["authors"] == "Doe, J., & Smith, A."
    assert payload["bib"][1]["authors"] == "———"

    # Flat bib_author[] parses both references, resolving the repeated-author rule.
    by_bib = {bid: [r for r in payload["bib_author"] if r["bib_id"] == bid] for bid in (1, 2)}
    assert len(by_bib[1]) == 2
    assert [(r["position"], r["family"], r["given"]) for r in by_bib[1]] == [
        (1, "Doe", "J."),
        (2, "Smith", "A."),
    ]
    assert [(r["position"], r["family"], r["given"]) for r in by_bib[2]] == [
        (1, "Doe", "J."),
        (2, "Smith", "A."),
    ]
    assert [r["bib_author_id"] for r in payload["bib_author"]] == [1, 2, 3, 4]


def test_all_seven_xref_target_pools_and_normalized_types():
    payload = _export_paper_payload(_rich_v13_paper())
    by_type = {row["xref_type"]: row["target_id"] for row in payload["xref"]}
    assert by_type == {
        "bib": 1,
        "figure": 1,
        "table": 1,
        "footnote": 1,
        "supplement": 1,
        "equation": 1,
        "section": 3,  # section 3 is "2.1 Methods"
    }
    # Legacy aliases "foot" / "supplementary" never appear in v13 exports.
    assert "foot" not in by_type
    assert "supplementary" not in by_type


def test_identifier_normalization_and_uniform_columns():
    payload = _export_paper_payload(_rich_v13_paper())
    meta = payload["metadata"]
    assert meta["doi"] == "10.1234/v13.test"
    assert meta["pmid"] == "12345678"
    assert meta["pmcid"] == "PMC9876543"
    assert meta["issn"] == "1234-567X"
    assert payload["bib"][0]["pmid"] == "555666"

    # Uniform columns on content tables (explicit nulls rather than omitted keys).
    assert "title_formatted" in meta and meta["title_formatted"] is None
    assert "abstract_formatted" in meta and meta["abstract_formatted"] is None
    assert "ror" in payload["affiliation"][0] and payload["affiliation"][0]["ror"] is None
    assert "funder_doi" in payload["funding"][0] and payload["funding"][0]["funder_doi"] is None
    assert "table_id" in payload["url"][0] and payload["url"][0]["table_id"] is None
    assert "header_rows" in payload["table"][0] and payload["table"][0]["header_rows"] is None

    # All 28 root keys are always present.
    assert set(payload.keys()) == set(PaperExport.model_fields.keys())
    assert len(payload) == 28


def test_opt_in_diagnostics_and_core_paper_export():
    paper = _rich_v13_paper()
    default_payload = _export_paper_payload(paper)
    default_diag = default_payload["extraction"]["diagnostics"]
    assert "citation_linking" not in default_diag
    assert "caption_assignment" not in default_diag
    assert "reference_yield" not in default_diag

    diag_payload = _export_paper_payload(paper, include_diagnostics=True)
    full_diag = diag_payload["extraction"]["diagnostics"]
    assert full_diag["citation_linking"]["candidates"][0]["bib_ids"] == [1]
    assert full_diag["caption_assignment"]["candidates"][0]["source_index"] == 0
    assert full_diag["caption_assignment"]["assignments"][0]["object_id"] == "figure:1"
    assert full_diag["reference_yield"]["selected_spans"] == [[0, 10]]

    # CorePaperExport validates both payloads cleanly (and ignores extra diagnostic fields).
    core = CorePaperExport.model_validate(default_payload)
    assert core.schema_version == "13.0"
    assert core.metadata.title == "Rich v13 Paper"
    assert PaperExportReader.model_validate(diag_payload).schema_version == "13.0"

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        CorePaperExport.model_validate({**default_payload, "schema_version": "12.7"})
