"""The statement tagger in bibr: its blocks, how its statements join the resolution, its loading."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from bibr.config import MlOptions, snapshot_settings
from bibr.exceptions import ModelOverrideError
from bibr.extract.field_decisions import field_decisions_of
from bibr.extract.integrity_statements import (
    _STATEMENT_LABEL,
    apply_integrity_resolution,
    has_word_of,
    resolve_integrity_statements,
)
from bibr.front_tagger.assemble import TaggedFrontMatter
from bibr.models import PaperMetadata
from bibr.paper_contents import CanonicalSection, PaperContents, PaperSection, PaperSentence
from bibr.processing_warnings import WarningCode
from bibr.statement_tagger import pipeline
from bibr.statement_tagger.pipeline import (
    apply_section_statements,
    apply_statement_tagger,
    content_blocks,
    get_statement_tagger,
    statement_rows,
)
from bibr.statement_tagger.runtime import TaggedStatement
from bibr.utils.model_overrides import (
    begin_run,
    check_model_overrides,
    loaded_model_overrides,
    models_in_use,
    paper_scope,
    reset_loaded_model_overrides,
    run_records,
)

KEYWORDS = {
    "funded": "funding",
    "conflicts": "coi",
    "competing": "coi",
    "thank": "acknowledgment",
    "contributed": "author_contributions",
}


class KeywordTagger:
    """A stand-in for the model: a block is of a type when it holds the type's keyword."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def tag(self, texts):
        self.calls.append(list(texts))
        out: list[TaggedStatement] = []
        for kind in dict.fromkeys(KEYWORDS.values()):
            words = [w for w, k in KEYWORDS.items() if k == kind]
            hit = [any(w in t.lower() for w in words) for t in texts]
            k = 0
            while k < len(hit):
                if not hit[k]:
                    k += 1
                    continue
                end = k
                while end + 1 < len(hit) and hit[end + 1]:
                    end += 1
                out.append(TaggedStatement(kind, k, end, 0.97))
                k = end + 1
        return sorted(out, key=lambda s: (s.start, s.type))


class AllRowsTagger:
    """Tags every paragraph block acknowledgment, and the funding one funding too."""

    def tag(self, texts):
        out = [TaggedStatement("acknowledgment", k, k, 0.95) for k in range(len(texts))]
        out += [
            TaggedStatement("funding", k, k, 0.95)
            for k, text in enumerate(texts)
            if "funded" in text.lower()
        ]
        return sorted(out, key=lambda s: (s.start, s.type))


def _paper(spec) -> PaperContents:
    """``spec``: ``(section_id, header, level, type, [(text, paragraph_id), ...])`` per section."""
    sections = [PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN)]
    rows: list[PaperSentence] = []
    for section_id, header, level, kind, texts in spec:
        sections.append(PaperSection(section_id, header, level, 0, kind, 1.0, "exact_alias"))
        for text, paragraph_id in texts:
            rows.append(PaperSentence(len(rows) + 1, text, section_id, paragraph_id, page_number=1))
    return PaperContents(sentences=rows, sections=sections, tables=[], links=[], sections_text={})


def _discussion_paper() -> PaperContents:
    return _paper(
        [
            (1, "Introduction", 1, CanonicalSection.INTRODUCTION, [("We study things.", 1)]),
            (
                2,
                "Discussion",
                1,
                CanonicalSection.DISCUSSION,
                [
                    ("The results hold.", 2),
                    ("They hold widely.", 2),
                    ("We thank the staff for their help.", 3),
                    ("This study was funded by the Science Council.", 4),
                    ("Competing interests: none declared.", 5),
                ],
            ),
            (3, "References", 1, CanonicalSection.REFERENCES, [("Doe J. Work funded.", 6)]),
        ]
    )


def _shared_paragraph_paper() -> PaperContents:
    """The rules bound the funding statement to its sentence; the tagger reads the paragraph."""
    return _paper(
        [
            (1, "Introduction", 1, CanonicalSection.INTRODUCTION, [("We study things.", 1)]),
            (
                2,
                "Discussion",
                1,
                CanonicalSection.DISCUSSION,
                [
                    ("The results hold.", 2),
                    ("We thank the staff for their help.", 3),
                    ("This study was funded by the Science Council.", 3),
                    ("Competing interests: none declared.", 4),
                ],
            ),
        ]
    )


def _settings(**ml):
    settings = snapshot_settings()
    for name, value in ml.items():
        setattr(settings.ml, name, value)
    return settings


@pytest.fixture(autouse=True)
def _fresh():
    pipeline.reset_statement_tagger()
    reset_loaded_model_overrides()
    yield
    pipeline.reset_statement_tagger()
    reset_loaded_model_overrides()


# -- blocks ------------------------------------------------------------------------------


def test_blocks_are_paragraphs_after_their_printed_headings_without_the_reference_list():
    contents = _discussion_paper()
    contents.sentences.append(PaperSentence(99, "E = mc^2", 2, 9, is_display_formula=True))
    blocks = content_blocks(contents)
    assert [(b.text, b.text_ids) for b in blocks] == [
        ("Introduction", ()),
        ("We study things.", (1,)),
        ("Discussion", ()),
        ("The results hold. They hold widely.", (2, 3)),
        ("We thank the staff for their help.", (4,)),
        ("This study was funded by the Science Council.", (5,)),
        ("Competing interests: none declared.", (6,)),
    ]
    assert blocks[0].heading and not blocks[1].heading


def test_the_entries_of_a_list_are_not_blocks():
    rows = [("IRB Institutional Review Board", 1), ("Funding: none.", 2)]
    contents = _paper([(1, "Abbreviations", 1, CanonicalSection.UNKNOWN, rows)])
    contents.sentences[0].region_meta = {"list_entry": True}

    assert [b.text for b in content_blocks(contents)] == ["Abbreviations", "Funding: none."]


def test_synthetic_and_label_headings_are_not_blocks():
    contents = _paper(
        [
            (1, "Table 1", 1, CanonicalSection.TABLE, [("a b c", 1)]),
            (2, "Body", 1, CanonicalSection.DISCUSSION, [("Text.", 2)]),
        ]
    )
    contents.sections[2].header_is_synthetic = True
    assert [b.text for b in content_blocks(contents)] == ["a b c", "Text."]


def test_a_statement_is_trimmed_to_its_own_label_and_cut_at_the_next():
    contents = _paper(
        [
            (
                1,
                "Declarations",
                1,
                CanonicalSection.DISCUSSION,
                [
                    ("Funding: The work was funded by the Council.", 1),
                    ("Conflicts of interest: none.", 1),
                    ("The authors declare nothing else.", 1),
                ],
            )
        ]
    )
    blocks = content_blocks(contents)
    rows = {r.text_id: r for r in contents.sentences}
    run = TaggedStatement("funding", 1, 1, 0.9)
    assert statement_rows("funding_statement", run, blocks, rows) == (1,)
    assert statement_rows("coi_statement", run, blocks, rows) == (2, 3)


def test_a_declaration_can_follow_a_byline_and_another_statement_in_the_same_block():
    contents = _paper(
        [
            (
                1,
                "Author information",
                1,
                CanonicalSection.ENDNOTE,
                [
                    ("Alex Example, Department of Medicine.", 1),
                    ("Author roles: Writing and analysis.", 1),
                    ("Competing interests: None declared.", 1),
                    ("Grant information:", 1),
                    ("This research was funded by the Trust.", 1),
                    ("Copyright: 2022 The authors.", 1),
                ],
            )
        ]
    )
    blocks = content_blocks(contents)
    rows = {r.text_id: r for r in contents.sentences}
    run = TaggedStatement("funding", 0, len(blocks) - 1, 0.9)
    assert statement_rows("funding_statement", run, blocks, rows) == (4, 5)
    assert statement_rows("coi_statement", run, blocks, rows) == (3,)


@pytest.mark.parametrize("own_paragraph", [True, False])
def test_the_publishers_note_is_no_part_of_a_statement(own_paragraph):
    note = (
        "Springer Nature remains neutral with regard to jurisdictional claims in published maps "
        "and institutional affiliations."
    )
    contents = _paper(
        [
            (
                1,
                "Competing interests",
                1,
                CanonicalSection.COI,
                [("The authors declare no competing interests.", 1)],
            ),
            (2, "Publisher’s Note", 1, CanonicalSection.ENDNOTE, [(note, 2)]),
        ]
    )
    blocks = content_blocks(contents)
    rows = {r.text_id: r for r in contents.sentences}
    first = 2 if own_paragraph else 0
    run = TaggedStatement("coi", first, len(blocks) - 1, 0.9)
    assert statement_rows("coi_statement", run, blocks, rows) == (() if own_paragraph else (1,))


# -- the combination rule -----------------------------------------------------------------


def _resolve(contents, tagger):
    resolution = resolve_integrity_statements(contents, mode="shadow")
    before = resolution
    resolution = apply_statement_tagger(contents, resolution, None, tagger=tagger)
    metadata = PaperMetadata(doi="", title="T")
    apply_integrity_resolution(contents, metadata, resolution)
    return before, resolution, metadata


@pytest.mark.parametrize(
    ("heading", "answer", "expected_funding"),
    [
        ("Conflicts of interest", "None.", None),
        ("Ethics statement", "Not applicable.", None),
        ("Funding", "None declared.", "None declared."),
        ("Funding and conflicts of interest", "None.", "None."),
        (
            "Competing interests",
            "This study was funded by the Trust.",
            "This study was funded by the Trust.",
        ),
    ],
)
def test_tagger_respects_the_printed_heading_of_a_bare_answer(heading, answer, expected_funding):
    class FundingTagger:
        def tag(self, texts):
            return [TaggedStatement("funding", len(texts) - 1, len(texts) - 1, 0.96)]

    contents = _paper([(1, heading, 1, CanonicalSection.COI, [(answer, 1)])])
    _, _, metadata = _resolve(contents, FundingTagger())
    assert metadata.funding_statement == expected_funding
    if heading == "Conflicts of interest":
        assert metadata.coi_statement == answer


@pytest.mark.parametrize(
    ("heading", "body", "keep"),
    [
        ("Theoretical framework", "Our model predicts three distinct outcomes.", False),
        ("Computational studies", "Simulations confirmed the stability of the compounds.", False),
        ("Discussion", "Theoretical implications. Our model explains the observed effect.", False),
        ("Methods", "Computational model: The ethics committee approved this protocol.", True),
        ("Theoretical background", "The review board approved the experimental design.", True),
        ("Computational analysis", "We only used anonymized patient records.", True),
        ("Ethics statement", "All procedures followed our university's policy.", True),
    ],
)
def test_tagger_keeps_evidence_of_approval_under_a_topical_heading(heading, body, keep):
    class EthicsTagger:
        def tag(self, texts):
            return [TaggedStatement("ethics", 0, len(texts) - 1, 0.99)]

    contents = _paper([(1, heading, 1, CanonicalSection.DISCUSSION, [(body, 1)])])
    _, _, metadata = _resolve(contents, EthicsTagger())
    assert (body in (metadata.ethics_statement or "")) == keep


class SpanTagger:
    """Tags the paragraph blocks that open with one of the given texts."""

    def __init__(self, kind, *openings) -> None:
        self.kind, self.openings = kind, openings

    def tag(self, texts):
        return [
            TaggedStatement(self.kind, k, k, 0.97)
            for k, text in enumerate(texts)
            if text.startswith(self.openings)
        ]


ADDRESS = "Jane Roe, Department of Surgery, Northbridge Hospital. E-mail: jane.roe@example.org"
APPROVAL = "The study was approved by the ethics committee of Northbridge."


@pytest.mark.parametrize(
    "address",
    [ADDRESS, "5 Institute of Sleep, Aarhus, Denmark", "3. Eastern Health Trust, London, UK."],
)
@pytest.mark.parametrize(
    ("kind", "field"),
    [("coi", "coi_statement"), ("funding", "funding_statement"), ("ethics", "ethics_statement")],
)
def test_an_address_is_no_statement(kind, field, address):
    contents = _paper([(1, "Correspondence", 1, CanonicalSection.ENDNOTE, [(address, 1)])])
    _, _, metadata = _resolve(contents, SpanTagger(kind, address))
    assert getattr(metadata, field) is None


def test_a_statement_that_gives_an_address_is_kept():
    data = "The raw data can be obtained from the corresponding author (jane.roe@example.org)."
    contents = _paper([(1, "Notes", 1, CanonicalSection.ENDNOTE, [(data, 1)])])
    _, _, metadata = _resolve(contents, SpanTagger("data_availability", "The raw data"))
    assert metadata.data_availability == data


@pytest.mark.parametrize(
    ("kind", "field", "first", "labelled", "whole"),
    [
        (
            "funding",
            "funding_statement",
            ADDRESS,
            "Funding information Alpine Science Board",
            False,
        ),
        (
            "data_availability",
            "data_availability",
            "The reads are in the public archive (jane.roe@example.org).",
            "Code availability: The code is available at https://example.org/code.",
            True,
        ),
        (
            "coi",
            "coi_statement",
            "JR runs Northwind.",
            "Competing interests: The other authors declare none.",
            True,
        ),
    ],
)
def test_a_statement_starts_at_its_label_only_after_an_address(kind, field, first, labelled, whole):
    rows = [(first, 1), (labelled, 1)]
    contents = _paper([(1, "Correspondence", 1, CanonicalSection.ENDNOTE, rows)])
    _, _, metadata = _resolve(contents, SpanTagger(kind, first))
    assert getattr(metadata, field) == (f"{first} {labelled}" if whole else labelled)


NO_CONFLICT = "The authors have no conflicts of interest to report."


@pytest.mark.parametrize(
    ("kind", "before", "statement"),
    [
        ("coi", ["Tel.: +47 22000000.", "E-mail: jane.roe@example.org"], [NO_CONFLICT]),
        (
            "coi",
            [ADDRESS, "The data of Study 1 were part of an earlier paper."],
            [NO_CONFLICT, "We thank the reviewers for their time."],
        ),
        ("coi", ["https://osf.io/abcde/"], [NO_CONFLICT]),
        ("coi", ["jane.roe@example.org", "Jane Roe"], [NO_CONFLICT]),
        ("funding", ["jane.roe@example.org"], ["The study was supported by grant 12."]),
        (
            "funding",
            ["Correspondence concerning this article should be addressed to Jane Roe."],
            ["This work was supported in part by the Alpine Science Board."],
        ),
        (
            "coi",
            ["Funding statement: The work was paid for by the Alpine Science Board."],
            ["Conflict of Interest disclosure: We do not declare any."],
        ),
        (
            "coi",
            ["Tel.: +47 22000000.", "E-mail: jane.roe@example.org"],
            ["Declaration of Conflict of Interest", "The authors declare none."],
        ),
        (
            "ethics",
            [ADDRESS, "The trial ran in two hospitals."],
            ["The trial was approved by the review board."],
        ),
    ],
)
def test_a_statement_starts_behind_what_is_printed_in_front_of_it(kind, before, statement):
    rows = [(text, 1) for text in [*before, *statement]]
    contents = _paper([(1, "Author note", 1, CanonicalSection.ENDNOTE, rows)])
    _, _, metadata = _resolve(contents, SpanTagger(kind, before[0]))
    assert getattr(metadata, f"{kind}_statement") == " ".join(statement)


@pytest.mark.parametrize(
    ("kind", "rows"),
    [
        # nothing in front but the statement's own first sentences
        ("coi", ["Jane Roe runs Northwind.", NO_CONFLICT]),
        ("funding", ["Jane Roe is a fellow of the academy.", "The study had no other support."]),
        # no English word tells where it starts
        ("funding", [ADDRESS, "Die Arbeit wurde von der Alpenstiftung bezahlt."]),
    ],
)
def test_a_statement_with_nothing_else_in_front_is_whole(kind, rows):
    contents = _paper([(1, "Notes", 1, CanonicalSection.ENDNOTE, [(text, 1) for text in rows])])
    blocks, by_id = content_blocks(contents), {r.text_id: r for r in contents.sentences}
    run = TaggedStatement(kind, 0, len(blocks) - 1, 0.9)
    assert statement_rows(f"{kind}_statement", run, blocks, by_id) == tuple(by_id)


@pytest.mark.parametrize(
    ("rows", "is_kept"),
    [
        (
            [
                "Conflicts of interest: All authors declare none.",
                "Artificial intelligence: It was used neither for the analysis nor for the text.",
            ],
            False,
        ),
        (["Acknowledgements: Die Arbeit wurde von der Alpenstiftung bezahlt."], True),
        (["Acknowledgements: JR thanks the ERC and the reviewers."], True),
    ],
)
def test_another_statement_tagged_as_funding_is_none(rows, is_kept):
    contents = _paper([(1, "Notes", 1, CanonicalSection.ENDNOTE, [(text, 1) for text in rows])])
    _, _, metadata = _resolve(contents, SpanTagger("funding", rows[0]))
    assert metadata.funding_statement == (" ".join(rows) if is_kept else None)


@pytest.mark.parametrize(
    ("text", "is_label"),
    [
        ("Declaration of Conflict of Interest", True),
        ("Declaration of Conflicts of Interest: The authors declare none.", True),
        ("Disclosure of potential conflicts of interest: None.", True),
        ("Statement on competing interests: None.", True),
        ("Conflict of interest disclosure: None.", True),
        ("Disclosure of interest: The authors completed the form.", True),
        ("Declaration of conflicting interests The authors declare none.", True),
        ("Conflict of interest disclosures in medical journals are rare.", False),
        ("Statements on competing interests are often missing.", False),
        ("Disclosure of an illness at work is a risk.", False),
        ("Declaration of Helsinki: All procedures followed it.", False),
    ],
)
def test_the_labels_of_a_conflict_of_interest_statement(text, is_label):
    assert bool(_STATEMENT_LABEL["coi_statement"].match(text)) is is_label


def test_labels_printed_in_their_own_column_take_their_answers_not_the_whole_box():
    rows = [
        (ADDRESS, 1),
        ("Financial support: Conflict of interest:", 1),
        ("Supported by the Alpine Science Board (grant 4217)", 2),
        ("None declared", 2),
    ]
    contents = _paper([(1, "Corresponding Author", 1, CanonicalSection.ENDNOTE, rows)])
    _, _, metadata = _resolve(contents, SpanTagger("funding", "Jane Roe", "Supported by"))
    assert (metadata.funding_statement, metadata.coi_statement) == (rows[2][0], rows[3][0])


REGISTERED = "The review follows the reporting checklist and was registered before the search."


@pytest.mark.parametrize(
    ("kind", "field", "statement"),
    [
        ("coi", "coi_statement", "The authors declare no conflicts of interest."),
        ("ethics", "ethics_statement", APPROVAL),
        ("funding", "funding_statement", "The Alpine Science Board funded the work."),
    ],
)
@pytest.mark.parametrize("stated", [True, False])
@pytest.mark.parametrize(
    "section_type", [CanonicalSection.METHODS, CanonicalSection.RESULTS, CanonicalSection.FIGURE]
)
def test_body_text_on_other_matter_is_no_statement(kind, field, statement, section_type, stated):
    contents = _paper(
        [
            (1, "The review", 1, section_type, [(REGISTERED, 1)]),
            (2, "Notes", 1, CanonicalSection.ENDNOTE, [(statement if stated else "The end.", 2)]),
        ]
    )
    _, _, metadata = _resolve(contents, SpanTagger(kind, REGISTERED, statement))
    assert getattr(metadata, field) == (statement if stated else None)


@pytest.mark.parametrize(
    ("kind", "field", "heading", "type_", "statement"),
    [
        ("coi", "coi_statement", "Competing interests", CanonicalSection.COI, "None declared."),
        ("ethics", "ethics_statement", "Ethics statement", CanonicalSection.ETHICS, APPROVAL),
        (
            "funding",
            "funding_statement",
            "Funding",
            CanonicalSection.FUNDING,
            "The Alpine Science Board funded the work.",
        ),
    ],
)
def test_body_text_on_other_matter_does_not_replace_the_statement_of_the_rules(
    kind, field, heading, type_, statement
):
    contents = _paper(
        [
            (1, "Methods", 1, CanonicalSection.METHODS, [(REGISTERED, 1)]),
            (2, heading, 1, type_, [(statement, 2)]),
        ]
    )
    # The tagger tags the paragraph of the methods and misses the statement.
    _, _, metadata = _resolve(contents, SpanTagger(kind, REGISTERED))
    assert getattr(metadata, field) == statement


@pytest.mark.parametrize("case", ["rejected_candidate", "empty_rendered_candidate"])
def test_rejected_or_empty_rules_candidate_does_not_block_aside_model_prediction(case):
    """A rules candidate that is rejected or renders empty must not suppress a valid aside hit."""
    from bibr.extract.integrity_statements import (
        IntegrityStatementCandidate,
        IntegrityStatementResolution,
    )

    disclosure = "The authors report nothing to disclose."
    rules_row_text = "COI text that was rejected." if case == "rejected_candidate" else "   "
    contents = _paper(
        [
            (1, "Disclosure", 1, CanonicalSection.ENDNOTE, [(disclosure, 1)]),
            (2, "Conflict of interest", 1, CanonicalSection.COI, [(rules_row_text, 2)]),
        ]
    )
    cand = IntegrityStatementCandidate(
        field="coi_statement",
        method="trusted_section",
        heading="Conflict of interest",
        section_ids=(2,),
        text_ids=(2,),
        paragraph_ids=(2,),
        pages=(1,),
        classification_source="model",
        classification_score=0.5,
        reason_flags=("rejected",) if case == "rejected_candidate" else ("trusted_section",),
        accepted=case != "rejected_candidate",
    )
    resolution = IntegrityStatementResolution(
        mode="active",
        candidates=(cand,),
        legacy_candidate_indices=(),
        selected_candidate_indices=(("coi_statement", (0,)),),
        legacy_statement_snapshots=(),
        issues=(),
    )
    settings = _settings()
    merged = apply_statement_tagger(
        contents, resolution, settings, tagger=SpanTagger("coi", disclosure)
    )
    metadata = PaperMetadata(title="Test", doi="")
    apply_integrity_resolution(contents, metadata, merged)
    assert metadata.coi_statement == disclosure


@pytest.mark.parametrize("mode", ["shadow", "active"])
@pytest.mark.parametrize("section_type", [CanonicalSection.METHODS, CanonicalSection.ENDNOTE])
def test_transparency_and_openness_section_does_not_suppress_separate_unlabelled_data_statement(
    mode, section_type
):
    """Interaction between standard-heading-types and statement-model-v3.

    "Transparency and openness" maps deterministically to CanonicalSection.OPEN_DATA,
    which creates a rules candidate in shadow/legacy mode. A separate unlabelled data
    availability statement tagged by the statement tagger must still be recovered.
    """
    from bibr.structure.section_classifier import classify_header

    top_type, _ = classify_header("Transparency and openness")
    assert top_type == CanonicalSection.OPEN_DATA

    top_prose = (
        "We report how we determined our sample size, all data exclusions, "
        "all manipulations, and all measures in the study."
    )
    data_stmt = (
        "All analysis scripts and anonymized datasets are deposited at https://osf.io/abc12/."
    )
    contents = _paper(
        [
            (1, "Methods", 1, section_type, [(data_stmt, 1)]),
            (2, "Transparency and openness", 2, top_type, [(top_prose, 2)]),
        ]
    )
    resolution = resolve_integrity_statements(contents, mode=mode)
    settings = _settings()
    merged = apply_statement_tagger(
        contents, resolution, settings, tagger=SpanTagger("data_availability", data_stmt)
    )
    metadata = PaperMetadata(title="Test", doi="")
    apply_integrity_resolution(contents, metadata, merged)
    assert metadata.data_availability == data_stmt

    # If the tagger finds nothing, the TOP section still serves shadow/legacy rules.
    class EmptyTagger:
        def tag(self, texts):
            return []

    merged_empty = apply_statement_tagger(contents, resolution, settings, tagger=EmptyTagger())
    metadata_empty = PaperMetadata(title="Test", doi="")
    apply_integrity_resolution(contents, metadata_empty, merged_empty)
    if mode == "shadow":
        assert metadata_empty.data_availability == top_prose
    else:
        assert metadata_empty.data_availability is None


@pytest.mark.parametrize("stated", [True, False])
@pytest.mark.parametrize(
    ("section_type", "text"),
    [
        (CanonicalSection.ABSTRACT, "Age shapes the attitudes toward the devices."),
        (CanonicalSection.KEYWORDS, "Flow; honesty; music performance"),
        (CanonicalSection.INTRODUCTION, "It means being liked, approved of and included."),
        (CanonicalSection.INTRODUCTION, "Few studies in behavioral ethics tested the effect."),
        (CanonicalSection.RESULTS, "This met the requirements on privacy and saved time."),
        (CanonicalSection.DISCUSSION, "Doctors can plan the care of their patients with it."),
        (CanonicalSection.DISCUSSION, "Finally, there is an ethical dimension to the rule."),
        (CanonicalSection.DISCUSSION, "Mereka merasa aman untuk mengejar minat pribadi."),
        (CanonicalSection.FIGURE, "Figure 1 Theoretical Model"),
    ],
)
def test_a_passage_that_declares_nothing_is_no_ethics_statement(section_type, text, stated):
    contents = _paper(
        [
            (1, "The device", 1, section_type, [(text, 1)]),
            (2, "Notes", 1, CanonicalSection.ENDNOTE, [(APPROVAL if stated else "The end.", 2)]),
        ]
    )
    _, _, metadata = _resolve(contents, SpanTagger("ethics", text, APPROVAL))
    assert metadata.ethics_statement == (APPROVAL if stated else None)


@pytest.mark.parametrize(
    ("section_type", "heading", "text"),
    [
        (CanonicalSection.ABSTRACT, "Abstract", "The review board of Northbridge agreed."),
        (CanonicalSection.INTRODUCTION, "The device", "All of the adults gave their consent."),
        (CanonicalSection.RESULTS, "The device", "We followed the ethical guidelines of the NRC."),
        (CanonicalSection.DISCUSSION, "Limits", "It reports no studies on humans or animals."),
        (CanonicalSection.DISCUSSION, "Limits", "We used the anonymised records of a clinic."),
        (CanonicalSection.DISCUSSION, "Limits", "Ethics statement: Not needed for the review."),
        (CanonicalSection.DISCUSSION, "Ethics statement", "Not needed for the review."),
        (CanonicalSection.DISCUSSION, "Grenzen", "Die Ethikkommission hatte keine Bedenken."),
        # In the methods, any word of the field will do.
        (CanonicalSection.METHODS, "Sample", "The adults could withdraw and were debriefed."),
    ],
)
def test_an_ethics_statement_in_any_section_is_kept(section_type, heading, text):
    contents = _paper([(1, heading, 1, section_type, [(text, 1)])])
    _, _, metadata = _resolve(contents, SpanTagger("ethics", text))
    assert metadata.ethics_statement is not None
    assert text.endswith(metadata.ethics_statement)


@pytest.mark.parametrize("after", [(), ("Two of them were left out.",)])
def test_a_paragraph_behind_the_end_of_an_ethics_statement_goes_on_without_it(after):
    group = "Group A: mice that were given water."
    rows = [*((text, 1) for text in (APPROVAL, *after)), (group, 2)]
    contents = _paper([(1, "Animals", 1, CanonicalSection.METHODS, rows)])

    class RunTagger:
        def tag(self, texts):
            return [TaggedStatement("ethics", len(texts) - 2, len(texts) - 1, 0.97)]

    _, _, metadata = _resolve(contents, RunTagger())
    # A paragraph that is the statement to its end says nothing of the next one.
    assert (group in metadata.ethics_statement) == (not after)


def test_a_disclosure_tagged_as_funding_is_left_out_where_the_statement_is_found():
    contents = _paper(
        [
            (1, "Study Funding", 1, CanonicalSection.FUNDING, [("No targeted funding.", 1)]),
            (2, "Disclosure", 1, CanonicalSection.COI, [("The authors have nothing to tell.", 2)]),
        ]
    )
    _, _, metadata = _resolve(contents, SpanTagger("funding", "No targeted", "The authors"))
    assert metadata.funding_statement == "No targeted funding."


@pytest.mark.parametrize(
    ("section_type", "held"),
    [
        (CanonicalSection.DISCUSSION, "JR runs Northwind, which makes the device."),
        (CanonicalSection.METHODS, "JR owns the patent for the device."),
    ],
)
def test_an_interest_told_apart_stays_beside_the_declaration(section_type, held):
    others = "The other authors declare none."
    contents = _paper(
        [
            (1, "The device", 1, section_type, [(held, 1), ("It is small.", 2)]),
            (2, "Notes", 1, CanonicalSection.ENDNOTE, [(others, 3)]),
        ]
    )
    _, _, metadata = _resolve(contents, SpanTagger("coi", held, others))
    assert metadata.coi_statement == f"{held}\n\n{others}"


@pytest.mark.parametrize(
    "disclosure", ["The funders had no role in the study.", "JR runs Northwind."]
)
def test_the_tagger_does_not_bring_back_a_disclosure_of_other_matter(disclosure):
    declared = "The authors declare no conflicts of interest."
    contents = _paper(
        [
            (1, "Disclosure", 1, CanonicalSection.COI, [(disclosure, 1)]),
            (2, "Conflicts of Interest", 1, CanonicalSection.COI, [(declared, 2)]),
        ]
    )
    _, _, metadata = _resolve(contents, SpanTagger("coi", disclosure, declared))
    assert (disclosure in metadata.coi_statement) == disclosure.startswith("JR")
    assert declared in metadata.coi_statement


@pytest.mark.parametrize(
    "permit",
    [
        "Mice were kept and killed as authorised by the state office (G 0123/18).",
        # Not English: the words of the field are not known.
        "Os animais foram mantidos conforme as normas da universidade (123/18).",
    ],
)
def test_the_permit_for_animals_stays_beside_the_approval_for_patients(permit):
    contents = _paper(
        [
            (1, "Mice", 1, CanonicalSection.METHODS, [(permit, 1)]),
            (2, "Patients", 1, CanonicalSection.METHODS, [(APPROVAL, 2)]),
        ]
    )
    _, _, metadata = _resolve(contents, SpanTagger("ethics", permit, APPROVAL))
    assert metadata.ethics_statement == f"{permit}\n\n{APPROVAL}"


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ((), ("All participants gave written informed consent.",)),
        (("All procedures were licensed by the Home Office.", "Mice were group housed."), ()),
        (("Participants were informed of the aims and could withdraw at any time.",), ()),
        ((), ("The data were stored.", "Taking part was voluntary.")),
        ((), ("They were made aware of the aims.",)),
        ((), ("They could answer the questions upon agreeing to take part.",)),
        ((), ("The authors had no access to data that could identify participants.",)),
        # Killing the animals closes the statement; a step between makes it a method.
        ((), ("Mice were euthanised with carbon dioxide.",)),
        # One sentence among those on the care of the animals can have no word of it.
        (
            (),
            (
                "Humane endpoints were set in the protocol.",
                "How often they were scored depended on the time.",
                "Animal caretakers checked them every day.",
            ),
        ),
        # A sentence that was read as two rows.
        (("Infant samples (under 1 year at diagnosis)",), ()),
        ((), ("Consent was signed by the parents (or guardians)", "of every child.")),
        # "This session" is the one of the sentence before.
        (
            (
                "An information session was held a week before.",
                "During this session, participants were informed about the tasks.",
            ),
            (),
        ),
    ],
)
def test_the_ethics_statement_is_cut_out_of_a_methods_paragraph(before, after):
    statement = [*before, APPROVAL, *after]
    paragraph = [
        "Forty students took part (mean age 22 years).",
        "They were recruited by e-mail.",
        *statement,
        "Two of them were left out for lack of data.",
    ]
    own_section = [("Our university has a policy.", 2), (APPROVAL, 2)]
    contents = _paper(
        [
            (1, "Participants", 1, CanonicalSection.METHODS, [(text, 1) for text in paragraph]),
            (2, "Ethics", 1, CanonicalSection.ETHICS, own_section),
        ]
    )
    _, resolution, metadata = _resolve(contents, SpanTagger("ethics", "Forty", "Our university"))
    # The paragraph of a section that is the statement stays whole.
    assert metadata.ethics_statement == (
        f"{' '.join(statement)}\n\nOur university has a policy. {APPROVAL}"
    )
    chosen = [resolution.candidates[i] for i in resolution.selected_indices("ethics_statement")]
    assert chosen[0].text_ids == tuple(range(3, 3 + len(statement)))


@pytest.mark.parametrize(
    ("text", "on_ethics"),
    [
        ("Data were handled under Regulation (EU) 2016/679.", True),
        ("The study followed the General Data Protection Regulation.", True),
        ("Dutch law asks for no review of such a study.", True),
        ("All recordings were de-identified.", True),
        ("We studied the regulation of emotion.", False),
        ("They were students of Medicine, Law, Engineering or History.", False),
    ],
)
def test_words_that_make_a_sentence_one_on_ethics(text, on_ethics):
    assert has_word_of("ethics_statement", text) is on_ethics


@pytest.mark.parametrize(
    "paragraph",
    [
        (APPROVAL, "The tissue was frozen.", "Mice were euthanised after the last scan."),
        ("We ran a study of sleep.", f"For this study, consent was given. {APPROVAL}"),
    ],
)
def test_the_text_next_to_an_ethics_statement_that_stands_alone_is_left_out(paragraph):
    rows = [(text, 1) for text in paragraph]
    contents = _paper([(1, "Methods", 1, CanonicalSection.METHODS, rows)])
    _, _, metadata = _resolve(contents, SpanTagger("ethics", paragraph[0]))
    assert metadata.ethics_statement == next(text for text in paragraph if APPROVAL in text)


@pytest.mark.parametrize(
    ("kind", "field", "rows"),
    [
        # The words are English.
        (
            "ethics",
            "ethics_statement",
            [
                "O estudo foi aprovado pelo Comitê de Ética em Pesquisa (CAAE 123).",
                "Todos assinaram o termo, conforme a Declaração de Helsinki.",
            ],
        ),
        # The label opens the paragraph.
        (
            "ethics",
            "ethics_statement",
            ["Ethics approval: Given by the board of Northbridge.", "The letter is on file."],
        ),
        # What a file holds has no words of its own.
        (
            "data_availability",
            "data_availability",
            ["The data are available online.", "Each file comes with a codebook."],
        ),
    ],
)
def test_a_methods_paragraph_that_cannot_be_cut_safely_stays_whole(kind, field, rows):
    contents = _paper([(1, "Methods", 1, CanonicalSection.METHODS, [(r, 1) for r in rows])])
    _, _, metadata = _resolve(contents, SpanTagger(kind, rows[0]))
    assert getattr(metadata, field) == " ".join(rows)


@pytest.mark.parametrize(
    "others",
    [
        (),
        ("JR acknowledges a grant of the Coastal Trust.",),
        ("JR acknowledges the Northern Centre.",),
        ("AB thanks the Coastal Society.",),
        ("AB thanks NWO.",),
        ("AB thanks the Volkswagenstiftung.",),
        ("AB thanks Wellcome (203139).",),
        ("AB is a member of group 01GL1234.",),
    ],
)
def test_the_funding_statement_is_cut_out_of_an_acknowledgment(others):
    statement = [*others, "The work was funded by the Alpine Science Board (grant 4217)."]
    rows = [
        "We thank the nursing staff.",
        *statement,
        "A language tool was used to check the spelling.",
    ]
    contents = _paper(
        [(1, "Acknowledgments", 1, CanonicalSection.ACKNOWLEDGMENT, [(row, 1) for row in rows])]
    )
    _, _, metadata = _resolve(contents, SpanTagger("funding", "We thank"))
    assert metadata.funding_statement == " ".join(statement)


def test_an_address_without_a_full_stop_is_no_piece_of_the_sentence_after_it():
    funding = "The work was funded by the Alpine Science Board (grant 4217)."
    rows = [(ADDRESS, 1), (funding, 1)]
    contents = _paper([(1, "Acknowledgments", 1, CanonicalSection.ACKNOWLEDGMENT, rows)])
    _, _, metadata = _resolve(contents, SpanTagger("funding", "Jane Roe"))
    assert metadata.funding_statement == funding


def test_the_tagger_statement_takes_the_field_and_says_so():
    contents = _shared_paragraph_paper()
    before, resolution, metadata = _resolve(contents, KeywordTagger())
    (rules,) = before.candidate_indices("funding_statement")
    assert before.candidates[rules].text_ids == (4,)
    # The tagger's statement is its paragraph, the acknowledgment sentence with it.
    assert metadata.funding_statement == (
        "We thank the staff for their help. This study was funded by the Science Council."
    )
    sources = field_decisions_of(metadata).sources()
    assert sources["funding_statement"] == "statement_tagger"
    (index,) = resolution.selected_indices("funding_statement")
    candidate = resolution.candidates[index]
    assert candidate.method == "statement_tagger"
    assert candidate.classification_source == "statement_tagger"
    assert candidate.classification_score == pytest.approx(0.97)
    assert candidate.text_ids == (3, 4)
    assert candidate.reason_flags == ("statement_tagger", "replaces_rules")
    # The rules' candidates stay in the resolution.
    assert resolution.candidates[: len(before.candidates)] == before.candidates
    codes = [(w.code, w.message) for w in contents.processing_warnings]
    assert (
        WarningCode.STATEMENT_TAGGER,
        "funding_statement found by its content, with a model",
    ) in codes


def test_a_tagger_statement_that_reads_as_the_rules_changes_nothing():
    contents = _discussion_paper()
    before, resolution, metadata = _resolve(contents, KeywordTagger())
    expected = PaperMetadata(doi="", title="T")
    apply_integrity_resolution(_discussion_paper(), expected, before)
    # The tagger reads the funding and competing interests rows the rules chose.
    assert metadata.funding_statement == "This study was funded by the Science Council."
    assert metadata.coi_statement == "Competing interests: none declared."
    assert field_decisions_of(metadata).sources() == field_decisions_of(expected).sources()
    assert field_decisions_of(metadata).sources()["funding_statement"] != "statement_tagger"
    for field in ("funding_statement", "coi_statement"):
        assert resolution.selected_indices(field) == before.selected_indices(field)
        assert resolution.legacy_indices(field) == before.legacy_indices(field)
    assert not [c for c in resolution.candidates if c.method == "statement_tagger"]
    messages = [w.message for w in contents.processing_warnings]
    assert "funding_statement found by its content, with a model" not in messages
    assert "coi_statement found by its content, with a model" not in messages


def test_rows_that_differ_in_whitespace_only_read_as_the_same_statement():
    from dataclasses import replace

    contents = _discussion_paper()
    resolution = resolve_integrity_statements(contents, mode="shadow")
    (rules,) = resolution.candidate_indices("funding_statement")
    # The same sentence printed twice, the second time with other spacing.
    contents.sentences.append(
        PaperSentence(50, "This  study was funded\nby the Science  Council. ", 2, 9)
    )
    same = replace(resolution.candidates[rules], method="statement_tagger", text_ids=(50,))
    other = replace(same, text_ids=(4,))
    assert pipeline.unchanged_fields(contents, resolution, [("funding_statement", same)]) == {
        "funding_statement"
    }
    assert pipeline.unchanged_fields(contents, resolution, [("funding_statement", other)]) == set()


def test_a_tagger_statement_holding_the_rules_sentence_replaces_it():
    contents = _shared_paragraph_paper()
    _before, _resolution, metadata = _resolve(contents, KeywordTagger())
    source = field_decisions_of(metadata).sources()["funding_statement"]
    messages = [w.message for w in contents.processing_warnings]
    assert metadata.funding_statement.startswith("We thank the staff")
    assert source == "statement_tagger"
    assert "funding_statement found by its content, with a model" in messages
    assert "acknowledgment found by its content, with a model" in messages


def test_the_rules_value_stays_where_the_tagger_found_nothing():
    contents = _paper(
        [
            (
                1,
                "Funding",
                1,
                CanonicalSection.FUNDING,
                [("This work received support from the Council.", 1)],
            )
        ]
    )
    expected = PaperMetadata(doi="", title="T")
    apply_integrity_resolution(
        contents, expected, resolve_integrity_statements(contents, mode="shadow")
    )
    assert expected.funding_statement
    _before, _resolution, metadata = _resolve(_paper_copy(contents), KeywordTagger())
    assert metadata.funding_statement == expected.funding_statement
    assert field_decisions_of(metadata).sources()["funding_statement"] != "statement_tagger"


def _paper_copy(contents: PaperContents) -> PaperContents:
    import copy

    return copy.deepcopy(contents)


def test_flags_say_whether_the_tagger_replaced_the_rules_or_filled_a_gap():
    contents = _paper(
        [
            (
                1,
                "Discussion",
                1,
                CanonicalSection.DISCUSSION,
                [
                    ("We thank the staff for their help.", 1),
                    ("This study was funded by the Science Council.", 1),
                ],
            ),
            (2, "Notes", 1, CanonicalSection.DISCUSSION, [("Competing claims were set.", 2)]),
        ]
    )
    _before, resolution, _metadata = _resolve(contents, KeywordTagger())
    flags = {
        c.field: c.reason_flags for c in resolution.candidates if c.method == "statement_tagger"
    }
    assert flags["funding_statement"] == ("statement_tagger", "replaces_rules")
    assert flags["coi_statement"] == ("statement_tagger", "rules_found_none")


def test_an_acknowledgment_inside_a_body_section_gets_a_section_of_its_own():
    contents = _discussion_paper()
    _resolve(contents, KeywordTagger())
    by_id = {s.section_id: s for s in contents.sections}
    row = next(r for r in contents.sentences if r.text.startswith("We thank"))
    section = by_id[row.section_id]
    assert section.section_type == CanonicalSection.ACKNOWLEDGMENT
    assert section.header == "Acknowledgments" and section.header_is_synthetic
    assert section.classification_source == "statement_tagger"
    assert section.parent_section_id == 0 and section.level == 1
    # Right after the section the rows sat in; the other rows stay where they were.
    order = [s.section_id for s in contents.sections]
    assert order.index(section.section_id) == order.index(2) + 1
    assert {r.section_id for r in contents.sentences if r.text_id in (2, 3, 5, 6)} == {2}
    assert "We thank" in contents.sections_text[section.section_id]
    assert "We thank" not in contents.sections_text.get(2, "")
    codes = [(w.code, w.message) for w in contents.processing_warnings]
    assert (
        WarningCode.STATEMENT_TAGGER,
        "acknowledgment found by its content, with a model",
    ) in codes
    # The tagger read the funding row the rules chose: no change, no warning.
    assert (
        WarningCode.STATEMENT_TAGGER,
        "funding_statement found by its content, with a model",
    ) not in codes


def test_an_acknowledgment_under_declarations_is_a_subsection_of_it():
    contents = _paper(
        [
            (1, "Discussion", 1, CanonicalSection.DISCUSSION, [("The results hold.", 1)]),
            (
                2,
                "Declarations",
                1,
                CanonicalSection.UNKNOWN,
                [("We thank the staff.", 2), ("Open access under a Creative Commons licence.", 3)],
            ),
        ]
    )
    statements = KeywordTagger().tag([b.text for b in content_blocks(contents)])
    assert apply_section_statements(contents, statements, content_blocks(contents)) == [
        "acknowledgment"
    ]
    added = contents.sections[3]
    assert added.section_type == CanonicalSection.ACKNOWLEDGMENT
    assert (added.level, added.parent_section_id) == (2, 2)


def test_a_section_of_tagged_rows_only_is_retyped():
    contents = _paper(
        [
            (1, "Body", 1, CanonicalSection.DISCUSSION, [("Text.", 1)]),
            (2, "Notes", 1, CanonicalSection.UNKNOWN, [("Each author contributed equally.", 2)]),
        ]
    )
    statements = KeywordTagger().tag([b.text for b in content_blocks(contents)])
    done = apply_section_statements(contents, statements, content_blocks(contents))
    assert done == ["author_contributions"]
    notes = contents.sections[2]
    assert notes.header == "Notes" and notes.section_type == CanonicalSection.AUTHOR_CONTRIBUTIONS
    assert notes.classification_source == "statement_tagger"
    assert len(contents.sections) == 3


@pytest.mark.parametrize("heading", ["Discussion", "2. Methods", "Conclusions", "Appendix A"])
def test_a_section_under_a_printed_body_heading_is_never_retyped(heading):
    contents = _paper(
        [
            (1, "Introduction", 1, CanonicalSection.INTRODUCTION, [("Text.", 1)]),
            (
                2,
                heading,
                1,
                CanonicalSection.DISCUSSION,
                [("We thank the staff.", 2), ("This study was funded by the Council.", 3)],
            ),
        ]
    )
    before = [(s.section_id, s.header, s.section_type) for s in contents.sections]
    resolution = resolve_integrity_statements(contents, mode="shadow")
    resolution = apply_statement_tagger(contents, resolution, None, tagger=AllRowsTagger())
    # Every row is tagged acknowledgment, yet the heading says what the section is.
    assert [(s.section_id, s.header, s.section_type) for s in contents.sections] == before
    assert {r.section_id for r in contents.sentences if r.text_id in (2, 3)} == {2}
    messages = [w.message for w in contents.processing_warnings]
    assert "acknowledgment found by its content, with a model" not in messages
    # Its rows still give the statement fields their values.
    metadata = PaperMetadata(doi="", title="T")
    apply_integrity_resolution(contents, metadata, resolution)
    assert "funded by the Council" in metadata.funding_statement


@pytest.mark.parametrize("letter", [True, False])
def test_a_section_under_an_unrecognised_printed_heading_is_still_retyped(letter):
    contents = _paper(
        [
            (1, "Introduction", 1, CanonicalSection.INTRODUCTION, [("Text.", 1)]),
            (2, "Thanks", 1, CanonicalSection.UNKNOWN, [("We thank the staff.", 2)]),
        ]
    )
    contents.front_tagger_result = TaggedFrontMatter(None, None, prints_no_abstract=letter)
    statements = KeywordTagger().tag([b.text for b in content_blocks(contents)])
    assert apply_section_statements(contents, statements, content_blocks(contents)) == [
        "acknowledgment"
    ]
    assert contents.sections[2].section_type == CanonicalSection.ACKNOWLEDGMENT


@pytest.mark.parametrize("letter", [True, False])
def test_a_reply_that_opens_with_thanks_keeps_its_introduction(letter):
    contents = _paper(
        [
            (1, "Introduction", 1, CanonicalSection.INTRODUCTION, [("We thank A for asking.", 1)]),
            (2, "The count", 1, CanonicalSection.RESULTS, [("The reeds were counted.", 2)]),
        ]
    )
    contents.sections[1].header_is_synthetic = True
    contents.front_tagger_result = TaggedFrontMatter(None, None, prints_no_abstract=letter)
    statements = KeywordTagger().tag([b.text for b in content_blocks(contents)])
    assert statements
    done = apply_section_statements(contents, statements, content_blocks(contents))
    assert done == ([] if letter else ["acknowledgment"])
    assert (contents.sections[1].section_type == CanonicalSection.INTRODUCTION) is letter


THANKS = "We thank the staff."


@pytest.mark.parametrize(
    ("heading", "before", "made_up", "text", "after"),
    [
        ("A word of thanks", "INTRODUCTION", False, THANKS, "ACKNOWLEDGMENT"),
        ("Text", "UNKNOWN", True, THANKS, "ACKNOWLEDGMENT"),
        ("Introduction", "INTRODUCTION", True, "A and B contributed.", "AUTHOR_CONTRIBUTIONS"),
    ],
)
def test_other_statements_of_a_letter_are_still_retyped(heading, before, made_up, text, after):
    contents = _paper(
        [
            (1, heading, 1, CanonicalSection[before], [(text, 1)]),
            (2, "The count", 1, CanonicalSection.RESULTS, [("The reeds were counted.", 2)]),
        ]
    )
    contents.sections[1].header_is_synthetic = made_up
    contents.front_tagger_result = TaggedFrontMatter(None, None, prints_no_abstract=True)
    statements = KeywordTagger().tag([b.text for b in content_blocks(contents)])
    assert apply_section_statements(contents, statements, content_blocks(contents))
    assert contents.sections[1].section_type == CanonicalSection[after]


def test_a_paper_that_has_the_section_keeps_it_untouched():
    contents = _paper(
        [
            (1, "Acknowledgements", 1, CanonicalSection.ACKNOWLEDGMENT, [("We thank A.", 1)]),
            (2, "Discussion", 1, CanonicalSection.DISCUSSION, [("We thank B too.", 2)]),
        ]
    )
    statements = KeywordTagger().tag([b.text for b in content_blocks(contents)])
    assert apply_section_statements(contents, statements, content_blocks(contents)) == []
    assert [r.section_id for r in contents.sentences] == [1, 2]
    assert len(contents.sections) == 3


def test_rows_of_a_footnote_never_become_a_section():
    contents = _paper(
        [
            (1, "Body", 1, CanonicalSection.DISCUSSION, [("Text.", 1)]),
            (2, "Footnote 3", 1, CanonicalSection.FOOTNOTE, [("Each author contributed.", 2)]),
        ]
    )
    statements = KeywordTagger().tag([b.text for b in content_blocks(contents)])
    assert statements
    assert apply_section_statements(contents, statements, content_blocks(contents)) == []
    assert [s.section_type for s in contents.sections][2] == CanonicalSection.FOOTNOTE
    assert [r.section_id for r in contents.sentences] == [1, 2]


def _author_details_paper(rows) -> PaperContents:
    return _paper(
        [
            (1, "Body", 1, CanonicalSection.DISCUSSION, [("Text.", 1)]),
            (2, "Author details", 1, CanonicalSection.FOOTNOTE, rows),
        ]
    )


def test_a_printed_author_metadata_heading_is_a_block_though_typed_footnote():
    contents = _author_details_paper([("1 Dept. of X, City.", 2)])
    assert [b.text for b in content_blocks(contents)] == [
        "Body",
        "Text.",
        "Author details",
        "1 Dept. of X, City.",
    ]
    # A footnote's own section is still a label, not a printed heading.
    contents.sections[2].synthetic_kind = "footnote"
    assert "Author details" not in [b.text for b in content_blocks(contents)]


def test_a_statement_under_an_author_metadata_heading_gets_a_section_of_its_own():
    contents = _author_details_paper(
        [("1 Dept. of X, City.", 2), ("Each author contributed equally.", 3)]
    )
    statements = KeywordTagger().tag([b.text for b in content_blocks(contents)])
    done = apply_section_statements(contents, statements, content_blocks(contents))
    assert done == ["author_contributions"]
    details, added = contents.sections[2], contents.sections[3]
    assert details.header == "Author details" and details.section_type == CanonicalSection.FOOTNOTE
    assert added.section_type == CanonicalSection.AUTHOR_CONTRIBUTIONS and added.header_is_synthetic
    assert [r.section_id for r in contents.sentences] == [1, 2, added.section_id]


def test_a_section_under_an_author_metadata_heading_is_never_retyped():
    contents = _author_details_paper([("Each author contributed equally.", 2)])
    statements = KeywordTagger().tag([b.text for b in content_blocks(contents)])
    assert statements
    assert apply_section_statements(contents, statements, content_blocks(contents)) == []
    assert contents.sections[2].section_type == CanonicalSection.FOOTNOTE
    assert [r.section_id for r in contents.sentences] == [1, 2]


def test_run_in_labelled_statements_keep_their_printed_label_as_heading():
    contents = _paper(
        [
            (1, "Introduction", 1, CanonicalSection.INTRODUCTION, [("We study leaf optics.", 1)]),
            (
                2,
                "Discussion",
                1,
                CanonicalSection.DISCUSSION,
                [
                    ("The shade response held across cohorts.", 2),
                    (
                        "Author Contributions: A.K. and B.M. contributed equally to study design.",
                        3,
                    ),
                    ("Acknowledgements: We thank the greenhouse technicians.", 4),
                ],
            ),
        ]
    )
    blocks = content_blocks(contents)
    statements = KeywordTagger().tag([b.text for b in blocks])

    done = apply_section_statements(contents, statements, blocks)

    assert set(done) == {"author_contributions", "acknowledgment"}
    by_type = {
        s.section_type: s
        for s in contents.sections
        if s.classification_source == "statement_tagger"
    }
    assert (
        by_type[CanonicalSection.AUTHOR_CONTRIBUTIONS].header,
        by_type[CanonicalSection.ACKNOWLEDGMENT].header,
    ) == ("Author Contributions", "Acknowledgements")


def test_the_label_of_another_statement_is_no_heading_for_a_section():
    text = "Funding: We thank the Alpine Science Board."
    rows = [("The results hold.", 1), (text, 2)]
    contents = _paper([(1, "Discussion", 1, CanonicalSection.DISCUSSION, rows)])
    blocks = content_blocks(contents)
    statements = SpanTagger("acknowledgment", text).tag([b.text for b in blocks])

    apply_section_statements(contents, statements, blocks)

    assert contents.sections[-1].section_type == CanonicalSection.ACKNOWLEDGMENT
    assert contents.sections[-1].header == "Acknowledgments"


def test_a_section_split_out_of_a_subsection_stands_beside_the_discussion():
    contents = _paper(
        [
            (1, "Discussion", 1, CanonicalSection.DISCUSSION, [("The results hold.", 1)]),
            (
                2,
                "Limitations",
                2,
                CanonicalSection.DISCUSSION,
                [("The sample was small.", 2), ("AB and JR contributed equally.", 3)],
            ),
        ]
    )
    contents.sections[2].parent_section_id = 1
    blocks = content_blocks(contents)

    apply_section_statements(contents, KeywordTagger().tag([b.text for b in blocks]), blocks)

    new = contents.sections[-1]
    assert new.section_type == CanonicalSection.AUTHOR_CONTRIBUTIONS
    assert (new.level, new.parent_section_id) == (1, 0)


def test_applying_twice_adds_each_warning_once():
    contents = _discussion_paper()
    resolution = resolve_integrity_statements(contents, mode="shadow")
    tagger = KeywordTagger()
    apply_statement_tagger(contents, resolution, None, tagger=tagger)
    apply_statement_tagger(contents, resolution, None, tagger=tagger)
    codes = [
        w.message for w in contents.processing_warnings if w.code == WarningCode.STATEMENT_TAGGER
    ]
    assert len(codes) == len(set(codes))


# -- on by default, off when null ----------------------------------------------------------


def _published(settings):
    """``settings`` with the shipped tagger (the test session sets it to null)."""
    field = MlOptions.model_fields
    settings.ml.statement_tagger_model_id = field["statement_tagger_model_id"].default
    settings.ml.statement_tagger_revision = field["statement_tagger_revision"].default
    return settings


def test_the_tagger_is_on_by_default_at_a_pinned_commit():
    field = MlOptions.model_fields
    assert field["statement_tagger_model_id"].default == "scienceverse/bibr-statement-tagger-v2"
    assert len(field["statement_tagger_revision"].default) == 40
    assert "ML_STATEMENT_TAGGER_MODEL_ID" in models_in_use(_published(snapshot_settings()))


def test_the_tagger_set_to_null_is_off():
    settings = _settings(statement_tagger_model_id=None)
    assert "ML_STATEMENT_TAGGER_MODEL_ID" not in models_in_use(settings)
    assert get_statement_tagger(settings) is None
    contents = _discussion_paper()
    resolution = resolve_integrity_statements(contents, mode="shadow")
    sections = [(s.section_id, s.section_type) for s in contents.sections]
    assert apply_statement_tagger(contents, resolution, settings) is resolution
    assert [(s.section_id, s.section_type) for s in contents.sections] == sections
    assert contents.processing_warnings == []
    assert loaded_model_overrides() == []


def test_the_dry_run_lists_the_tagger_unless_it_is_null(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from bibr.config import Settings
    from bibr.local.cli import dry_run

    config = SimpleNamespace(no_llm=False, mode="standard", uses_llm=False)
    _published(Settings)
    specs = dict(dry_run._dry_run_model_specs(config, "geom", "ner", needs_ocr=False))
    assert "scienceverse/bibr-statement-tagger-v2" in specs["statement tagger"]
    monkeypatch.setattr(Settings.ml, "statement_tagger_model_id", None)
    labels = [
        label for label, _ in dry_run._dry_run_model_specs(config, "geom", "ner", needs_ocr=False)
    ]
    assert "statement tagger" not in labels
    monkeypatch.setattr(Settings.ml, "statement_tagger_model_id", str(tmp_path))
    specs = dict(dry_run._dry_run_model_specs(config, "geom", "ner", needs_ocr=False))
    assert specs["statement tagger"] == f"local bundle: {tmp_path}"
    config.no_llm = True
    assert "statement tagger" not in dict(
        dry_run._dry_run_model_specs(config, "geom", "ner", needs_ocr=False)
    )


# -- loading and the override path -----------------------------------------------------------


def test_a_bundle_that_does_not_exist_stops_the_run(tmp_path):
    settings = _settings(statement_tagger_model_id=str(tmp_path / "missing"))
    with pytest.raises(ModelOverrideError, match="ML_STATEMENT_TAGGER_MODEL_ID"):
        get_statement_tagger(settings)


def test_the_preflight_names_a_missing_or_wrong_bundle(tmp_path):
    pytest.importorskip("onnx")
    from tests.statement_tagger.bundle import write_bundle

    settings = _settings(statement_tagger_model_id=str(tmp_path / "missing"))
    (problem,), _ = check_model_overrides(settings)
    assert problem.startswith("ML_STATEMENT_TAGGER_MODEL_ID=") and "no such file" in problem
    settings.ml.statement_tagger_model_id = str(
        write_bundle(tmp_path / "other", model="ner_parser")
    )
    (problem,), _ = check_model_overrides(settings)
    assert "'ner_parser' model, not a 'statement_tagger'" in problem
    # A graph that does not answer as the manifest says is caught before the run.
    settings.ml.statement_tagger_model_id = str(write_bundle(tmp_path / "short", n_out=3))
    (problem,), _ = check_model_overrides(settings)
    assert "shape" in problem
    settings.ml.statement_tagger_model_id = str(write_bundle(tmp_path / "good"))
    assert check_model_overrides(settings) == ([], [])


def test_a_bundle_is_loaded_once_and_recorded_by_checksum(tmp_path):
    pytest.importorskip("onnx")
    from tests.statement_tagger.bundle import write_bundle

    bundle = write_bundle(tmp_path / "statements-candidate")
    settings = _settings(statement_tagger_model_id=str(bundle))
    first = get_statement_tagger(settings)
    assert get_statement_tagger(settings) is first
    (record,) = loaded_model_overrides()
    assert record["setting"] == "ML_STATEMENT_TAGGER_MODEL_ID" and record["loaded"] is True
    by_name = {Path(f["path"]).name: f["sha256"] for f in record["files"]}
    assert set(by_name) == {"bibr_onnx.json", "model.onnx", "tokenizer.json"}
    for name, digest in by_name.items():
        assert digest == hashlib.sha256((bundle / "onnx" / name).read_bytes()).hexdigest()


def test_the_export_lists_the_tagger_by_name_and_checksums(tmp_path):
    pytest.importorskip("onnx")
    from bibr.utils.model_provenance import export_models, reset_model_provenance
    from tests.statement_tagger.bundle import write_bundle

    reset_model_provenance()
    bundle = write_bundle(tmp_path / "machine" / "statements-candidate")
    (shipped,) = [
        row
        for row in export_models(_published(snapshot_settings()))
        if row["setting"] == "ML_STATEMENT_TAGGER_MODEL_ID"
    ]
    assert shipped["id"] == "scienceverse/bibr-statement-tagger-v2"
    assert shipped["override"] is False
    assert "ML_STATEMENT_TAGGER_MODEL_ID" not in {
        row["setting"] for row in export_models(_settings(statement_tagger_model_id=None))
    }
    rows = export_models(_settings(statement_tagger_model_id=str(bundle)))
    (row,) = [r for r in rows if r["setting"] == "ML_STATEMENT_TAGGER_MODEL_ID"]
    # A local bundle is named by its directory and a checksum of its files.
    assert row["model"] == "statement tagger"
    assert row["id"].partition("@")[0] == "statements-candidate"
    assert row["override"] is True and row["revision"] is None
    assert {f["name"] for f in row["files"]} == {
        "onnx/bibr_onnx.json",
        "onnx/model.onnx",
        "onnx/tokenizer.json",
    }
    assert str(tmp_path) not in repr(row)
    rows = export_models(_settings(statement_tagger_model_id=str(bundle)), extraction=False)
    assert "ML_STATEMENT_TAGGER_MODEL_ID" not in {r["setting"] for r in rows}
    reset_model_provenance()


def test_end_to_end_with_a_bundle_on_disk(tmp_path):
    pytest.importorskip("onnx")
    from tests.statement_tagger.bundle import write_bundle

    settings = _settings(statement_tagger_model_id=str(write_bundle(tmp_path / "t")))
    contents = _shared_paragraph_paper()
    resolution = resolve_integrity_statements(contents, mode="shadow")
    resolution = apply_statement_tagger(contents, resolution, settings)
    metadata = PaperMetadata(doi="", title="T")
    apply_integrity_resolution(contents, metadata, resolution)
    assert field_decisions_of(metadata).sources()["funding_statement"] == "statement_tagger"
    assert metadata.funding_statement.startswith("We thank the staff")
    assert "funded by the Science Council" in metadata.funding_statement


# -- an override that does not load, or does not run -----------------------------------------


def _hub_from(bundle: Path, calls: list[str]):
    """``hf_download_or_cached`` answering from ``bundle``'s ``onnx/`` as a Hub repo would."""

    def download(repo_id, filename, revision=None):
        calls.append(f"{repo_id}@{revision}:{filename}")
        return str(bundle / filename)

    return download


def test_a_hub_bundle_is_fetched_at_its_revision_and_loaded(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    from tests.statement_tagger.bundle import write_bundle

    calls: list[str] = []
    bundle = write_bundle(tmp_path / "hub")
    monkeypatch.setattr("bibr.utils.hf_cache.hf_download_or_cached", _hub_from(bundle, calls))
    settings = _settings(
        statement_tagger_model_id="org/statements", statement_tagger_revision="abc123"
    )
    assert check_model_overrides(settings) == ([], [])
    assert calls[0] == "org/statements@abc123:onnx/bibr_onnx.json"
    assert set(calls[1:]) == {
        "org/statements@abc123:onnx/model.onnx",
        "org/statements@abc123:onnx/tokenizer.json",
    }
    tagger = get_statement_tagger(settings)
    assert tagger is not None and tagger.directory == bundle / "onnx"


def test_a_hub_bundle_offline_and_not_cached_stops_the_run(monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    def offline(repo_id, filename, revision=None):
        raise LocalEntryNotFoundError(
            "Cannot find the requested files in the disk cache and outgoing traffic has been "
            "disabled."
        )

    monkeypatch.setattr("bibr.utils.hf_cache.hf_download_or_cached", offline)
    settings = _settings(statement_tagger_model_id="org/statements")
    (problem,), _ = check_model_overrides(settings)
    assert problem.startswith("ML_STATEMENT_TAGGER_MODEL_ID=")
    assert "the Hub could not be reached and the files are not in the local cache" in problem
    pipeline.reset_statement_tagger()
    begin_run(settings)
    contents = _discussion_paper()
    resolution = resolve_integrity_statements(contents, mode="shadow")
    with pytest.raises(ModelOverrideError, match="the Hub could not be reached"):
        apply_statement_tagger(contents, resolution, settings)
    (record,) = run_records()
    assert record["setting"] == "ML_STATEMENT_TAGGER_MODEL_ID" and record["loaded"] is False
    assert record["reason"].startswith("the Hub could not be reached")
    assert pipeline._TAGGER is None  # nothing in the tagger's place


def test_a_graph_that_does_not_open_stops_the_run(tmp_path):
    pytest.importorskip("onnx")
    from tests.statement_tagger.bundle import write_bundle

    bundle = write_bundle(tmp_path / "broken")
    (bundle / "onnx" / "model.onnx").write_bytes(b"not an onnx graph")
    settings = _settings(statement_tagger_model_id=str(bundle))
    (problem,), _ = check_model_overrides(settings)
    assert "does not open as an ONNX graph" in problem
    with pytest.raises(ModelOverrideError, match="does not open as an ONNX graph"):
        get_statement_tagger(settings)


def test_a_graph_that_fails_its_probe_stops_the_run_at_load(tmp_path):
    pytest.importorskip("onnx")
    from tests.statement_tagger.bundle import write_bundle

    settings = _settings(statement_tagger_model_id=str(write_bundle(tmp_path / "s", n_out=3)))
    with pytest.raises(ModelOverrideError, match=r"the graph returns probs of shape \(3, 3\)"):
        get_statement_tagger(settings)


def test_serve_refuses_to_start_on_a_broken_tagger(tmp_path):
    pytest.importorskip("onnx")
    from bibr.exceptions import ConfigurationError
    from bibr.serve.app import _check_model_overrides
    from tests.statement_tagger.bundle import write_bundle

    settings = _settings(statement_tagger_model_id=str(write_bundle(tmp_path / "s", n_out=3)))
    with pytest.raises(ConfigurationError, match="ML_STATEMENT_TAGGER_MODEL_ID"):
        _check_model_overrides(settings)
    settings.ml.statement_tagger_model_id = str(write_bundle(tmp_path / "good"))
    _check_model_overrides(settings)


class RaisingTagger:
    def tag(self, texts):
        raise RuntimeError("the graph fails on this input")


def test_an_inference_error_keeps_the_rules_and_three_in_a_row_stop_the_run(tmp_path):
    settings = _settings(statement_tagger_model_id=str(tmp_path / "candidate"))
    for paper in ("p1", "p2"):
        contents = _discussion_paper()
        resolution = resolve_integrity_statements(contents, mode="shadow")
        with paper_scope(paper):
            out = apply_statement_tagger(contents, resolution, settings, tagger=RaisingTagger())
        assert out is resolution  # the rules' statements, untouched
        assert [w.code for w in contents.processing_warnings] == [
            WarningCode.MODEL_OVERRIDE_INFERENCE_FAILED
        ]
        assert "ML_STATEMENT_TAGGER_MODEL_ID" in contents.processing_warnings[0].message
    contents = _discussion_paper()
    resolution = resolve_integrity_statements(contents, mode="shadow")
    with (
        paper_scope("p3"),
        pytest.raises(ModelOverrideError, match="raised at inference on 3 papers in a row"),
    ):
        apply_statement_tagger(contents, resolution, settings, tagger=RaisingTagger())


def test_a_paper_the_tagger_ran_on_ends_the_streak(tmp_path):
    settings = _settings(statement_tagger_model_id=str(tmp_path / "candidate"))
    for paper, tagger in (
        ("p1", RaisingTagger()),
        ("p2", RaisingTagger()),
        ("p3", KeywordTagger()),
        ("p4", RaisingTagger()),
        ("p5", RaisingTagger()),
    ):
        contents = _discussion_paper()
        resolution = resolve_integrity_statements(contents, mode="shadow")
        with paper_scope(paper):
            apply_statement_tagger(contents, resolution, settings, tagger=tagger)


def test_the_default_tagger_raising_on_a_paper_keeps_the_rules(caplog):
    contents = _discussion_paper()
    resolution = resolve_integrity_statements(contents, mode="shadow")
    with caplog.at_level("WARNING", logger="bibr.statement_tagger.pipeline"):
        out = apply_statement_tagger(
            contents, resolution, _published(_settings()), tagger=RaisingTagger()
        )
    assert out is resolution
    assert contents.processing_warnings == []
    assert "statement tagger raised on this paper" in caplog.text


def test_the_default_tagger_that_cannot_load_leaves_the_rules(monkeypatch, caplog):
    from huggingface_hub.errors import LocalEntryNotFoundError

    def offline(repo_id, filename, revision=None):
        raise LocalEntryNotFoundError("outgoing traffic has been disabled")

    monkeypatch.setattr("bibr.utils.hf_cache.hf_download_or_cached", offline)
    settings = _published(_settings())
    contents = _discussion_paper()
    resolution = resolve_integrity_statements(contents, mode="shadow")
    with caplog.at_level("WARNING", logger="bibr.statement_tagger.pipeline"):
        assert get_statement_tagger(settings) is None
        assert apply_statement_tagger(contents, resolution, settings) is resolution
    assert "keeps the rules' statements" in caplog.text
    assert pipeline._TAGGER is None  # the next paper tries again
