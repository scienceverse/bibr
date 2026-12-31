"""Unified research-integrity statement ownership regressions."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from bibr.config import PipelineOptions
from bibr.models import PaperAuthor, PaperMetadata
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
)
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.validation import ValidationIssue

_SYNTHETIC_OUTPUT = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "integrity_statements_synthetic.json").read_text()
)


def _synthetic_contents(case: str) -> PaperContents:
    """Build invented output rows with explicit provenance for ownership tests."""
    snapshot = _SYNTHETIC_OUTPUT[case]
    sections = [
        PaperSection(
            section_id=row["section_id"],
            header=row["header"],
            level=row["level"],
            parent_section_id=row["parent_section_id"],
            section_type=CanonicalSection(row["section_type"]),
            classification_source=row["classification_source"],
            classification_score=row["classification_score"],
        )
        for row in snapshot["sections"]
    ]
    sentences = [
        PaperSentence(
            text_id=row["text_id"],
            text=row["text"],
            section_id=row["section_id"],
            paragraph_id=row["paragraph_id"],
            page_number=row["page_number"],
        )
        for row in snapshot["sentences"]
    ]
    return PaperContents(
        sentences=sentences,
        sections=sections,
        tables=[],
        links=[],
        sections_text={},
    )


def _resolver_module():
    # Keep collection green during the RED phase: the new module is itself part
    # of the contract under test, so its absence must be reported as a failed
    # test rather than aborting collection.
    return importlib.import_module("bibr.extract.integrity_statements")


def _contents(
    sections_spec: list[
        tuple[
            int,
            str,
            CanonicalSection,
            str | None,
            float,
            list[str | tuple[str, int]],
        ]
    ],
    *,
    native: bool = False,
) -> PaperContents:
    sections = [PaperSection(section_id=0, header="Root", level=0, parent_section_id=None)]
    sentences: list[PaperSentence] = []
    text_id = 1
    for section_id, header, section_type, source, score, rows in sections_spec:
        sections.append(
            PaperSection(
                section_id=section_id,
                header=header,
                level=1,
                parent_section_id=0,
                section_type=section_type,
                classification_source=source,
                classification_score=score,
            )
        )
        for row in rows:
            text, paragraph_id = row if isinstance(row, tuple) else (row, text_id)
            sentences.append(
                PaperSentence(
                    text_id=text_id,
                    text=text,
                    section_id=section_id,
                    paragraph_id=paragraph_id,
                    page_number=section_id,
                )
            )
            text_id += 1
    contents = PaperContents(
        sentences=sentences,
        sections=sections,
        tables=[],
        links=[],
        sections_text={},
    )
    if native:
        contents.preparsed_metadata = PaperMetadata(doi="", title="Native title")
    return contents


def _paper_authors(*names: tuple[str, str]) -> tuple[PaperAuthor, ...]:
    return tuple(
        PaperAuthor(
            author_id=index,
            given=given,
            family=family,
            affiliation="",
        )
        for index, (given, family) in enumerate(names, start=1)
    )


def _resolve_apply(
    contents: PaperContents,
    mode: str,
    *,
    authors: tuple[PaperAuthor, ...] = (),
) -> tuple[object, PaperMetadata]:
    module = _resolver_module()
    resolution = module.resolve_integrity_statements(
        contents,
        mode=mode,
        author_names=tuple((author.given, author.family) for author in authors),
    )
    metadata = PaperMetadata(doi="", title="T", authors=list(authors))
    module.apply_integrity_resolution(contents, metadata, resolution)
    return resolution, metadata


def test_public_types_and_default_shadow_mode_are_frozen():
    module = _resolver_module()
    assert module.IntegrityStatementCandidate.__dataclass_params__.frozen is True
    assert module.IntegrityStatementResolution.__dataclass_params__.frozen is True
    assert PipelineOptions().integrity_statement_mode == "shadow"


@pytest.mark.parametrize(
    ("heading", "section_type", "field"),
    [
        ("Funding", CanonicalSection.FUNDING, "funding_statement"),
        ("Competing interests", CanonicalSection.COI, "coi_statement"),
        ("Ethics approval", CanonicalSection.ETHICS, "ethics_statement"),
        ("Data availability", CanonicalSection.OPEN_DATA, "data_availability"),
    ],
)
def test_strong_exact_declaration_heading_accepts_compact_negative(
    heading: str, section_type: CanonicalSection, field: str
):
    contents = _contents([(1, heading, section_type, "exact_alias", 1.0, ["Not applicable."])])
    _resolution, metadata = _resolve_apply(contents, "active")
    assert getattr(metadata, field) == "Not applicable."


def test_topical_philosophy_sections_are_retrieval_only():
    contents = _synthetic_contents("topical_ethics")
    original_body = tuple(vars(sentence).copy() for sentence in contents.sentences)
    legacy_resolution, legacy = _resolve_apply(contents, "legacy")
    shadow_resolution, shadow = _resolve_apply(contents, "shadow")
    resolution, active = _resolve_apply(contents, "active")

    # Each section is a four-paragraph chapter typed ETHICS by the section
    # model with no ethics declaration cue: a mistyped essay section, so the
    # compatibility value falls back to the lexical path, which finds nothing.
    assert legacy.ethics_statement is None
    assert shadow.ethics_statement is None
    assert active.ethics_statement is None
    assert legacy_resolution.issues == ()
    assert not any("ethics_statement" in issue.evidence_ids for issue in shadow_resolution.issues)
    assert tuple(vars(sentence).copy() for sentence in contents.sentences) == original_body
    section_candidates = {
        candidate.section_ids[0]: candidate
        for candidate in resolution.candidates
        if candidate.method == "classified_section"
    }
    assert section_candidates[1].text_ids == tuple(range(10, 22))
    assert section_candidates[2].text_ids == tuple(range(30, 42))
    assert section_candidates[3].text_ids == tuple(range(50, 62))
    assert section_candidates[1].paragraph_ids == (101, 102, 103, 104)
    assert section_candidates[1].pages == (1, 2)
    assert section_candidates[2].paragraph_ids == (111, 112, 113, 114)
    assert section_candidates[2].pages == (3, 4)
    assert section_candidates[3].paragraph_ids == (121, 122, 123, 124)
    assert section_candidates[3].pages == (5, 6)
    assert section_candidates[1].classification_score == 0.98
    assert section_candidates[2].classification_score == 0.97
    assert section_candidates[3].classification_score == 0.96


def test_shadow_comparison_evidence_names_every_implicated_section():
    contents = _synthetic_contents("topical_ethics")
    first_paragraph = {}
    for sentence in contents.sentences:
        first_paragraph.setdefault(sentence.section_id, sentence.paragraph_id)
    contents.sentences = [
        sentence
        for sentence in contents.sentences
        if sentence.paragraph_id == first_paragraph[sentence.section_id]
    ]

    shadow_resolution, shadow = _resolve_apply(contents, "shadow")

    # One short paragraph per model-typed section is still copied, while the
    # bounded selection rejects the topical prose.
    assert shadow.ethics_statement is not None
    issue = next(
        issue
        for issue in shadow_resolution.issues
        if issue.code == "VAL_STATEMENT_SUSPECT" and "ethics_statement" in issue.evidence_ids
    )
    assert issue.evidence_ids[:4] == (
        "ethics_statement",
        "section:1",
        "section:2",
        "section:3",
    )
    assert len(issue.evidence_ids) <= 20
    assert len(issue.evidence_ids) == len(set(issue.evidence_ids))


def test_model_classified_topical_funding_prose_needs_a_declaration_predicate():
    contents = _contents(
        [
            (
                1,
                "Funding and political influence",
                CanonicalSection.FUNDING,
                "model",
                0.997,
                ["Public funding shapes the priorities debated in science policy."],
            )
        ]
    )
    _resolution, metadata = _resolve_apply(contents, "active")
    assert metadata.funding_statement is None


def test_section_copy_stops_at_the_next_statement_label():
    contents = _contents(
        [
            (
                1,
                "Funding",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                [
                    ("This work was supported by NSF grant 123.", 7),
                    ("Ethics: Not applicable.", 7),
                ],
            )
        ]
    )

    _legacy_resolution, legacy = _resolve_apply(contents, "legacy")
    shadow_resolution, shadow = _resolve_apply(contents, "shadow")
    active_resolution, active = _resolve_apply(contents, "active")

    # "Ethics:" opens another statement, so the FUNDING copy ends before it
    # and agrees with the bounded selection.
    assert legacy.funding_statement == "This work was supported by NSF grant 123."
    assert shadow.funding_statement == legacy.funding_statement
    assert active.funding_statement == "This work was supported by NSF grant 123."
    assert active.ethics_statement == "Ethics: Not applicable."
    assert (
        _resolver_module().render_selected_integrity_statement(
            contents, active_resolution, "funding_statement"
        )
        == "This work was supported by NSF grant 123."
    )
    assert not any(
        issue.code == "VAL_STATEMENT_SUSPECT" and "funding_statement" in issue.evidence_ids
        for issue in shadow_resolution.issues
    )


def test_shadow_value_renders_from_final_clean_text_like_the_selection():
    contents = _contents(
        [
            (
                1,
                "Funding",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                [
                    ("This work was supported by NSF grant $^{123}$ .", 7),
                    ("Ethics: Not applicable.", 7),
                ],
            )
        ]
    )
    module = _resolver_module()
    resolution = module.resolve_integrity_statements(contents, mode="shadow")
    contents.finalize_text()
    metadata = PaperMetadata(doi="", title="T")

    module.apply_integrity_resolution(contents, metadata, resolution)

    assert metadata.funding_statement == "This work was supported by NSF grant 123 ."
    assert (
        module.render_selected_integrity_statement(contents, resolution, "funding_statement")
        == "This work was supported by NSF grant 123 ."
    )
    # The resolve-time snapshot (the shadow comparison baseline) keeps the
    # pre-cleaning text.
    assert dict(resolution.legacy_statement_snapshots)["funding_statement"] == (
        "This work was supported by NSF grant $^{123}$ ."
    )


def test_legacy_section_copy_collapses_raw_line_breaks():
    contents = _contents(
        [
            (
                1,
                "Funding",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                [
                    "  This work was supported by the NSF\r\nunder grant 123.  ",
                    "  Additional support came from the\r\n  Wellcome Trust.  ",
                ],
            )
        ]
    )

    for mode in ("legacy", "shadow"):
        _resolution, metadata = _resolve_apply(contents, mode)
        assert metadata.funding_statement == (
            "This work was supported by the NSF under grant 123. "
            "Additional support came from the Wellcome Trust."
        )


def test_formatting_only_final_clean_change_keeps_shadow_comparison_issue_free():
    contents = _contents(
        [
            (
                1,
                "Funding",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                ["This work was supported by NSF grant $^{123}$ ."],
            )
        ]
    )
    module = _resolver_module()
    resolution = module.resolve_integrity_statements(contents, mode="shadow")

    assert resolution.issues == ()
    assert isinstance(resolution.legacy_statement_snapshots, tuple)
    assert dict(resolution.legacy_statement_snapshots)["funding_statement"] == (
        "This work was supported by NSF grant $^{123}$ ."
    )

    contents.finalize_text()
    metadata = PaperMetadata(doi="", title="T")
    module.apply_integrity_resolution(contents, metadata, resolution)
    module.apply_integrity_resolution(contents, metadata, resolution)

    assert metadata.funding_statement == "This work was supported by NSF grant 123 ."
    assert (
        module.render_selected_integrity_statement(contents, resolution, "funding_statement")
        == "This work was supported by NSF grant 123 ."
    )
    assert resolution.issues == ()


def test_shadow_uses_exact_cross_paragraph_legacy_fallback_snapshot():
    contents = _contents(
        [
            (
                1,
                "Acknowledgments",
                CanonicalSection.ACKNOWLEDGMENT,
                "exact_alias",
                1.0,
                [
                    ("This work was supported by NSF grant 123.", 10),
                    ("The next paragraph describes unrelated analysis.", 11),
                    ("A final paragraph discusses the results.", 12),
                ],
            )
        ]
    )

    _legacy_resolution, legacy = _resolve_apply(contents, "legacy")
    shadow_resolution, shadow = _resolve_apply(contents, "shadow")
    _active_resolution, active = _resolve_apply(contents, "active")

    exact_legacy = (
        "This work was supported by NSF grant 123. "
        "The next paragraph describes unrelated analysis. "
        "A final paragraph discusses the results."
    )
    assert legacy.funding_statement == exact_legacy
    assert shadow.funding_statement == exact_legacy
    assert active.funding_statement == "This work was supported by NSF grant 123."
    assert any(
        issue.code == "VAL_STATEMENT_SUSPECT" and "funding_statement" in issue.evidence_ids
        for issue in shadow_resolution.issues
    )


@pytest.mark.parametrize("mode", ["legacy", "shadow"])
def test_legacy_lexical_fallback_warning_is_preserved_and_idempotent(mode: str):
    contents = _contents(
        [
            (
                1,
                "Acknowledgments",
                CanonicalSection.ACKNOWLEDGMENT,
                "exact_alias",
                1.0,
                ["This work was supported by NSF grant 123."],
            )
        ]
    )
    module = _resolver_module()
    resolution = module.resolve_integrity_statements(contents, mode=mode)
    metadata = PaperMetadata(doi="", title="T")

    module.apply_integrity_resolution(contents, metadata, resolution)
    module.apply_integrity_resolution(contents, metadata, resolution)

    assert contents.processing_warnings == [
        ProcessingWarning(
            WarningCode.STATEMENT_LEXICAL_FALLBACK,
            "funding_statement found by its wording, not under a heading",
        )
    ]


@pytest.mark.parametrize("canonical_rows", [[], ["   "]])
def test_empty_canonical_section_does_not_suppress_exact_legacy_lexical_fallback(
    canonical_rows: list[str],
):
    contents = _contents(
        [
            (
                1,
                "Funding",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                canonical_rows,
            ),
            (
                2,
                "Acknowledgments",
                CanonicalSection.ACKNOWLEDGMENT,
                "exact_alias",
                1.0,
                ["This work was supported by NSF grant 123."],
            ),
        ]
    )

    _legacy_resolution, legacy = _resolve_apply(contents, "legacy")
    shadow_resolution, shadow = _resolve_apply(contents, "shadow")

    assert legacy.funding_statement == "This work was supported by NSF grant 123."
    assert shadow.funding_statement == legacy.funding_statement
    assert not any(
        issue.code == "VAL_STATEMENT_SUSPECT" and "funding_statement" in issue.evidence_ids
        for issue in shadow_resolution.issues
    )


@pytest.mark.parametrize(
    ("heading", "section_type", "text", "field"),
    [
        (
            "Ethics and public policy",
            CanonicalSection.ETHICS,
            "The government approved a carbon tax after public debate.",
            "ethics_statement",
        ),
        (
            "Funding and political influence",
            CanonicalSection.FUNDING,
            "The policy debate was funded by private actors in several countries.",
            "funding_statement",
        ),
    ],
)
def test_model_classified_topical_action_prose_is_not_a_declaration(
    heading: str,
    section_type: CanonicalSection,
    text: str,
    field: str,
):
    contents = _contents([(1, heading, section_type, "model", 0.999, [text])])
    _resolution, metadata = _resolve_apply(contents, "active")
    assert getattr(metadata, field) is None


@pytest.mark.parametrize(
    ("heading", "section_type", "text", "field"),
    [
        (
            "Ethics and public policy",
            CanonicalSection.ETHICS,
            "Animal welfare policy was approved by the government after public debate.",
            "ethics_statement",
        ),
        (
            "Funding and political influence",
            CanonicalSection.FUNDING,
            "The policy debate was funded by the National Science Foundation after public "
            "consultation.",
            "funding_statement",
        ),
        (
            "Data availability policy",
            CanonicalSection.OPEN_DATA,
            "University data are available to administrators under the new government policy.",
            "data_availability",
        ),
        (
            "Data availability policy",
            CanonicalSection.OPEN_DATA,
            "Datasets are increasingly available to researchers, creating new ethical questions.",
            "data_availability",
        ),
        (
            "Data availability policy",
            CanonicalSection.OPEN_DATA,
            "Datasets are publicly available to researchers across disciplines.",
            "data_availability",
        ),
        (
            "Data availability policy",
            CanonicalSection.OPEN_DATA,
            "Code is freely available on modern platforms for teaching.",
            "data_availability",
        ),
    ],
)
def test_model_classified_topical_subject_does_not_own_integrity_declaration(
    heading: str,
    section_type: CanonicalSection,
    text: str,
    field: str,
):
    contents = _contents([(1, heading, section_type, "model", 0.999, [text])])
    _resolution, metadata = _resolve_apply(contents, "active")
    assert getattr(metadata, field) is None


@pytest.mark.parametrize(
    ("heading", "section_type", "text", "field"),
    [
        (
            "Ethics approval",
            CanonicalSection.ETHICS,
            "This study was approved by the Institutional Review Board.",
            "ethics_statement",
        ),
        (
            "Funding statement",
            CanonicalSection.FUNDING,
            "This work was funded by the National Science Foundation.",
            "funding_statement",
        ),
        (
            "Data availability statement",
            CanonicalSection.OPEN_DATA,
            "The datasets generated during this study are available from the repository.",
            "data_availability",
        ),
    ],
)
def test_model_classified_study_or_work_subject_owns_real_declaration(
    heading: str,
    section_type: CanonicalSection,
    text: str,
    field: str,
):
    contents = _contents([(1, heading, section_type, "model", 0.999, [text])])
    _resolution, metadata = _resolve_apply(contents, "active")
    assert getattr(metadata, field) == text


@pytest.mark.parametrize(
    ("text", "authors"),
    [
        ("J.W. was supported by NSF grant 123.", _paper_authors(("Jane", "Werner"))),
        (
            "Jane Doe received funding from NIH grant R01-MH123.",
            _paper_authors(("Jane", "Doe")),
        ),
        (
            "A.B. and C.D. were supported by NIH grant R01-MH123.",
            _paper_authors(("Alice", "Brown"), ("Carol", "Doe")),
        ),
        ("Jane W. Doe was supported by NSF grant 123.", _paper_authors(("Jane W.", "Doe"))),
        ("The present study was funded by NSF grant 123.", ()),
        ("Research reported in this publication was supported by NIH grant R01-MH123.", ()),
    ],
)
def test_author_specific_funding_declaration_remains_recoverable(
    text: str, authors: tuple[PaperAuthor, ...]
):
    contents = _contents(
        [(1, "Funding statement", CanonicalSection.FUNDING, "model", 0.999, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == text


def test_author_specific_funding_rejects_an_unlisted_name():
    text = "Jane Doe received funding from NIH grant R01-MH123."
    contents = _contents(
        [(1, "Funding statement", CanonicalSection.FUNDING, "model", 0.999, [text])]
    )

    _resolution, metadata = _resolve_apply(
        contents,
        "active",
        authors=_paper_authors(("Alice", "Roe")),
    )

    assert metadata.funding_statement is None


@pytest.mark.parametrize(
    ("text", "author"),
    [
        (
            "A.M.D.L.C. was supported by NSF grant 123.",
            _paper_authors(("Ana Maria", "de la Cruz")),
        ),
        (
            "A.D.L.C. was supported by NSF grant 123.",
            _paper_authors(("Ana Maria", "de la Cruz")),
        ),
        (
            "J.W.D.J. was supported by NSF grant 123.",
            _paper_authors(("Jane W.", "Doe Jr.")),
        ),
        (
            "J.D.J. was supported by NSF grant 123.",
            _paper_authors(("Jane W.", "Doe Jr.")),
        ),
    ],
)
def test_author_initial_aliases_include_particles_suffixes_and_short_given_form(
    text: str, author: tuple[PaperAuthor, ...]
):
    contents = _contents(
        [(1, "Funding statement", CanonicalSection.FUNDING, "model", 0.999, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=author)

    assert metadata.funding_statement == text


@pytest.mark.parametrize(
    ("authors", "expected"),
    [
        ((), None),
        (_paper_authors(("Alice", "Roe")), None),
        (
            _paper_authors(("Jane", "Doe")),
            "Funding: Jane Doe was funded by NSF grant 123.",
        ),
    ],
)
def test_labeled_named_funding_still_requires_a_grounded_author(
    authors: tuple[PaperAuthor, ...], expected: str | None
):
    text = "Funding: Jane Doe was funded by NSF grant 123."
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("authors", "expected"),
    [
        ((), None),
        (_paper_authors(("Alice", "Roe")), None),
        (_paper_authors(("Jane", "Doe")), "funded by NSF grant 123."),
    ],
)
def test_category_clipping_cannot_erase_named_funding_grounding(
    authors: tuple[PaperAuthor, ...], expected: str | None
):
    text = "Ethics approval was obtained; Jane Doe was funded by NSF grant 123."
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("text", "authors"),
    [
        (
            "Jane W. Doe, Jr. was supported by NSF grant 123.",
            _paper_authors(("Jane W.", "Doe, Jr.")),
        ),
        (
            "Jane W. Doe, Jr. and Alice Brown were supported by NSF grant 123.",
            _paper_authors(("Jane W.", "Doe, Jr."), ("Alice", "Brown")),
        ),
    ],
)
def test_grounded_comma_suffixes_are_not_mistaken_for_author_lists(
    text: str, authors: tuple[PaperAuthor, ...]
):
    contents = _contents(
        [(1, "Funding statement", CanonicalSection.FUNDING, "model", 0.999, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == text


@pytest.mark.parametrize(
    ("text", "authors", "expected"),
    [
        (
            "Jane W. Doe, Jr. was supported by NSF grant 123.",
            _paper_authors(("Jane W.", "Doe Jr.")),
            "Jane W. Doe, Jr. was supported by NSF grant 123.",
        ),
        (
            "Jane W. Doe Jr. was supported by NSF grant 123.",
            _paper_authors(("Jane W.", "Doe, Jr.")),
            "Jane W. Doe Jr. was supported by NSF grant 123.",
        ),
        (
            "Jane W. Doe, Jr., Alice Brown were supported by NSF grant 123.",
            _paper_authors(("Jane W.", "Doe, Jr."), ("Alice", "Brown")),
            "Jane W. Doe, Jr., Alice Brown were supported by NSF grant 123.",
        ),
        (
            "Jane W. Doe, Jr., Alice Brown were supported by NSF grant 123.",
            _paper_authors(("Jane W.", "Doe, Jr.")),
            None,
        ),
        (
            "i\u0307pek Doe was supported by NSF grant 123.",
            _paper_authors(("İpek", "Doe")),
            "i\u0307pek Doe was supported by NSF grant 123.",
        ),
    ],
)
def test_external_review_suffix_punctuation_and_list_partitioning(
    text: str,
    authors: tuple[PaperAuthor, ...],
    expected: str | None,
):
    contents = _contents(
        [(1, "Funding statement", CanonicalSection.FUNDING, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("text", "authors", "expected"),
    [
        (
            "Jane and Doe were supported by NSF grant 123.",
            _paper_authors(("Jane", "Doe")),
            None,
        ),
        (
            "A. and B. were supported by NSF grant 123.",
            _paper_authors(("Alice", "Brown")),
            None,
        ),
        (
            "Jane Doe and Alice Brown were supported by NSF grant 123.",
            _paper_authors(("Jane", "Doe"), ("Alice", "Brown")),
            "Jane Doe and Alice Brown were supported by NSF grant 123.",
        ),
        (
            "Jane Doe, Alice Brown were supported by NSF grant 123.",
            _paper_authors(("Jane", "Doe"), ("Alice", "Brown")),
            "Jane Doe, Alice Brown were supported by NSF grant 123.",
        ),
        (
            "Jane Doe and Alice Brown were supported by NSF grant 123.",
            _paper_authors(("Jane", "Doe")),
            None,
        ),
    ],
)
def test_author_list_delimiters_cannot_be_merged_into_one_alias(
    text: str,
    authors: tuple[PaperAuthor, ...],
    expected: str | None,
):
    contents = _contents(
        [(1, "Funding statement", CanonicalSection.FUNDING, "model", 0.999, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("text", "authors", "expected"),
    [
        (
            "Abel was supported by NSF grant 123.",
            _paper_authors(("Alice", "Brown"), ("Edward", "Lee")),
            None,
        ),
        (
            "ABCD was supported by NSF grant 123.",
            _paper_authors(("Alice", "Brown"), ("Carol", "Doe")),
            None,
        ),
        (
            "Alice BrownCarol Doe were supported by NSF grant 123.",
            _paper_authors(("Alice", "Brown"), ("Carol", "Doe")),
            None,
        ),
        (
            "Alice Brown, Carol Doe were supported by NSF grant 123.",
            _paper_authors(("Alice", "Brown"), ("Carol", "Doe")),
            "Alice Brown, Carol Doe were supported by NSF grant 123.",
        ),
        (
            "Alice Brown and Carol Doe were supported by NSF grant 123.",
            _paper_authors(("Alice", "Brown"), ("Carol", "Doe")),
            "Alice Brown and Carol Doe were supported by NSF grant 123.",
        ),
        (
            "Alice Brown & Carol Doe were supported by NSF grant 123.",
            _paper_authors(("Alice", "Brown"), ("Carol", "Doe")),
            "Alice Brown & Carol Doe were supported by NSF grant 123.",
        ),
        (
            "A.B., C.D. were supported by NSF grant 123.",
            _paper_authors(("Alice", "Brown"), ("Carol", "Doe")),
            "A.B., C.D. were supported by NSF grant 123.",
        ),
        (
            "AB & CD were supported by NSF grant 123.",
            _paper_authors(("Alice", "Brown"), ("Carol", "Doe")),
            "AB & CD were supported by NSF grant 123.",
        ),
        (
            "Alice Brown, Eve Fox were supported by NSF grant 123.",
            _paper_authors(("Alice", "Brown"), ("Carol", "Doe")),
            None,
        ),
    ],
)
def test_external_review_author_aliases_require_raw_list_delimiters(
    text: str,
    authors: tuple[PaperAuthor, ...],
    expected: str | None,
):
    contents = _contents(
        [(1, "Funding statement", CanonicalSection.FUNDING, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("text", "authors", "expected"),
    [
        (
            "Funding: Jane Doe acknowledges financial support from NSF.",
            _paper_authors(("Alice", "Brown")),
            None,
        ),
        (
            "Funding: Jane Doe acknowledges financial support from NSF.",
            _paper_authors(("Jane", "Doe")),
            "Funding: Jane Doe acknowledges financial support from NSF.",
        ),
        (
            "Funding: The authors acknowledge financial support from NSF.",
            (),
            "Funding: The authors acknowledge financial support from NSF.",
        ),
    ],
)
def test_labeled_funding_acknowledgments_obey_subject_grounding(
    text: str,
    authors: tuple[PaperAuthor, ...],
    expected: str | None,
):
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Funding: NSF grant 123.", "Funding: NSF grant 123."),
        ("Funding: Jane Doe thanks NSF.", None),
    ],
)
def test_labeled_funder_only_fallback_is_compact_and_not_person_led(
    text: str, expected: str | None
):
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("authors", "expected"),
    [
        (_paper_authors(("Alice", "Roe")), None),
        (
            _paper_authors(("Jane", "Doe")),
            "Jane Doe — supported by NSF grant 123.",
        ),
    ],
)
def test_dash_cannot_detach_a_named_subject_from_its_funding_action(
    authors: tuple[PaperAuthor, ...], expected: str | None
):
    text = "Jane Doe — supported by NSF grant 123."
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("text", "authors", "expected"),
    [
        (
            "Jane Doe; supported by NSF grant 123.",
            _paper_authors(("Alice", "Roe")),
            None,
        ),
        (
            "Funding: Jane Doe; supported by NSF grant 123.",
            _paper_authors(("Alice", "Roe")),
            None,
        ),
        ("Public Policy; funded by NSF grant 123.", (), None),
        (
            "J.D.; A.B. were supported by NSF grant 123.",
            _paper_authors(("Alice", "Brown")),
            None,
        ),
        (
            "Jane Doe; Alice Brown were supported by NSF grant 123.",
            _paper_authors(("Jane", "Doe"), ("Alice", "Brown")),
            "Jane Doe; Alice Brown were supported by NSF grant 123.",
        ),
        (
            "Ethics approval was obtained; This work was funded by NSF grant 123.",
            (),
            "funded by NSF grant 123.",
        ),
    ],
)
def test_semicolon_cannot_turn_a_named_subject_into_a_subjectless_fragment(
    text: str,
    authors: tuple[PaperAuthor, ...],
    expected: str | None,
):
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("text", "authors", "expected"),
    [
        (
            "Alice Roe was supported by NSF grant 123; "
            "This work was funded by NIH grant R01-MH123.",
            _paper_authors(("Jane", "Doe")),
            None,
        ),
        (
            "Jane Doe was supported by NSF grant 123; Alice Roe was funded by NIH grant R01-MH123.",
            _paper_authors(("Jane", "Doe")),
            None,
        ),
        (
            "This work was funded by NSF grant 123; "
            "The study was supported by NIH grant R01-MH123.",
            _paper_authors(("Jane", "Doe")),
            "This work was funded by NSF grant 123; "
            "The study was supported by NIH grant R01-MH123.",
        ),
        (
            "Jane Doe was supported by NSF grant 123; Alice Roe was funded by NIH grant R01-MH123.",
            _paper_authors(("Jane", "Doe"), ("Alice", "Roe")),
            "Jane Doe was supported by NSF grant 123; Alice Roe was funded by NIH grant R01-MH123.",
        ),
        (
            "This work was funded by NSF grant 123; "
            "Competing interests: Alice Roe received funding from NIH.",
            _paper_authors(("Jane", "Doe")),
            "This work was funded by NSF grant 123;",
        ),
    ],
)
def test_external_review_all_funding_clauses_obey_named_grounding(
    text: str,
    authors: tuple[PaperAuthor, ...],
    expected: str | None,
):
    contents = _contents(
        [(1, "Funding statement", CanonicalSection.FUNDING, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("text", "authors", "expected"),
    [
        ("Jane Doe was funded by NSF grant 123.", (), None),
        (
            "Jane Doe was funded by NSF grant 123.",
            _paper_authors(("Alice", "Roe")),
            None,
        ),
        (
            "Jane Doe was funded by NSF grant 123.",
            _paper_authors(("Jane", "Doe")),
            "Jane Doe was funded by NSF grant 123.",
        ),
        (
            "This work was funded by NSF grant 123.",
            (),
            "This work was funded by NSF grant 123.",
        ),
        ("NSF grant 123.", (), "NSF grant 123."),
    ],
)
def test_strong_funding_heading_cannot_override_failed_author_grounding(
    text: str,
    authors: tuple[PaperAuthor, ...],
    expected: str | None,
):
    contents = _contents(
        [(1, "Funding statement", CanonicalSection.FUNDING, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    "text",
    [
        "This project has received funding from the European Union's Horizon 2020 research "
        "and innovation programme under grant agreement No 101000000.",
        "The research leading to these results has received funding from the European "
        "Research Council under grant agreement No 123456.",
        "Preparation of this article was supported by NIH grant R01-MH123456.",
        "We gratefully acknowledge funding from the German Research Foundation (DFG, grant 12345).",
        "The authors gratefully acknowledge financial support from the Swiss National "
        "Science Foundation (grant 100019).",
        "The first author was supported by a doctoral fellowship from the Studienstiftung.",
        "This paper was supported by the Wellcome Trust (grant 206194).",
        "This project has also received funding from the European Research Council under "
        "grant agreement No 123456.",
        "We kindly acknowledge funding from the German Research Foundation (DFG, grant 12345).",
    ],
)
def test_standard_funding_wording_without_a_named_author_is_owned(text: str):
    """These subjects name no person, so author grounding must not reject them."""

    contents = _contents([(1, "Funding", CanonicalSection.FUNDING, "exact_alias", 1.0, [text])])
    authors = _paper_authors(("Jane", "Doe"), ("Alice", "Roe"))

    shadow_resolution, shadow = _resolve_apply(contents, "shadow", authors=authors)
    _active_resolution, active = _resolve_apply(contents, "active", authors=authors)

    # Shadow mode sends the bounded selection, not the scalar, to structured funding.
    assert (
        _resolver_module().render_selected_integrity_statement(
            contents, shadow_resolution, "funding_statement"
        )
        == text
    )
    assert shadow.funding_statement == text
    assert shadow_resolution.issues == ()
    assert active.funding_statement == text


@pytest.mark.parametrize(
    ("authors", "expected"),
    [
        (_paper_authors(("Alice", "Roe")), None),
        (
            _paper_authors(("Jane", "Doe")),
            "Jane Doe has received funding from the Wellcome Trust (grant 206194).",
        ),
    ],
)
def test_perfect_tense_named_funding_is_grounded_on_the_name(
    authors: tuple[PaperAuthor, ...], expected: str | None
):
    text = "Jane Doe has received funding from the Wellcome Trust (grant 206194)."
    contents = _contents([(1, "Funding", CanonicalSection.FUNDING, "exact_alias", 1.0, [text])])

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("text", "authors", "expected"),
    [
        (
            "Funding: Jane Doe received no funding.",
            _paper_authors(("Alice", "Roe")),
            None,
        ),
        (
            "Funding: Jane Doe received no funding.",
            _paper_authors(("Jane", "Doe")),
            "Funding: Jane Doe received no funding.",
        ),
        (
            "Funding: Jane Doe had no external funding.",
            _paper_authors(("Alice", "Roe")),
            None,
        ),
        (
            "Funding: Jane Doe has no funding.",
            _paper_authors(("Jane", "Doe")),
            "Funding: Jane Doe has no funding.",
        ),
        (
            "Funding: This study received no funding.",
            (),
            "Funding: This study received no funding.",
        ),
        (
            "Funding: This study had no external funding.",
            (),
            "Funding: This study had no external funding.",
        ),
        (
            "Funding: No funding was received.",
            (),
            "Funding: No funding was received.",
        ),
    ],
)
def test_negative_named_funding_requires_grounding_but_generic_negatives_do_not(
    text: str,
    authors: tuple[PaperAuthor, ...],
    expected: str | None,
):
    contents = _contents(
        [(1, "Funding statement", CanonicalSection.FUNDING, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active", authors=authors)

    assert metadata.funding_statement == expected


@pytest.mark.parametrize(
    ("heading", "section_type", "source", "text", "field", "expected"),
    [
        (
            "Funding",
            CanonicalSection.FUNDING,
            "model",
            "Policy was funded by NSF after public consultation.",
            "funding_statement",
            None,
        ),
        (
            "Discussion",
            CanonicalSection.DISCUSSION,
            "exact_alias",
            "Public Policy was supported by the Wellcome Trust in several countries.",
            "funding_statement",
            None,
        ),
        (
            "Discussion",
            CanonicalSection.DISCUSSION,
            "exact_alias",
            "Government Research was funded by NSF after public consultation.",
            "funding_statement",
            None,
        ),
        (
            "Methods",
            CanonicalSection.METHODS,
            "exact_alias",
            "A waiver was granted by the ethics committee.",
            "ethics_statement",
            "A waiver was granted by the ethics committee.",
        ),
    ],
)
def test_external_review_capitalized_subject_and_waiver_regressions(
    heading: str,
    section_type: CanonicalSection,
    source: str,
    text: str,
    field: str,
    expected: str | None,
):
    contents = _contents([(1, heading, section_type, source, 0.999, [text])])

    _resolution, metadata = _resolve_apply(contents, "active")

    assert getattr(metadata, field) == expected


def test_topical_waiver_question_is_not_an_ethics_declaration():
    text = "The analysis examined whether a waiver was granted by the ethics committee."
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.ethics_statement is None


@pytest.mark.parametrize(
    "text",
    [
        "This study examines projects funded by the National Science Foundation.",
        "Our research analyzes interventions supported by NIH grants.",
        "The study compares investigators who received funding from NSF.",
        "We surveyed organizations supported by the Wellcome Trust.",
    ],
)
def test_paper_subject_topical_funding_mentions_are_not_recovered(text: str):
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.funding_statement is None


@pytest.mark.parametrize(
    "text",
    [
        "Written informed consent was obtained from all participants.",
        "Participants provided informed consent before enrollment.",
        "Patients gave informed consent to participate.",
    ],
)
def test_declarative_participant_consent_remains_recoverable(text: str):
    contents = _contents([(1, "Methods", CanonicalSection.METHODS, "exact_alias", 1.0, [text])])

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.ethics_statement == text


@pytest.mark.parametrize(
    "text",
    [
        "Participants discussed informed consent requirements during training.",
        "Written informed consent is a widely debated ethical practice.",
        "This study examines whether procedures were approved by an ethics committee.",
        "Our research discusses informed consent as a legal concept.",
        "The study analyzes how informed consent affects recruitment.",
        "All participants debated informed consent during the workshop.",
    ],
)
def test_topical_consent_mentions_are_not_recovered(text: str):
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.ethics_statement is None


@pytest.mark.parametrize(
    "text",
    [
        "Raw data are available from the corresponding author on reasonable request.",
        "Anonymized data are available in the Zenodo repository.",
    ],
)
def test_modified_data_subject_declaration_remains_recoverable(text: str):
    contents = _contents(
        [(1, "Declarations", CanonicalSection.ENDNOTE, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.data_availability == text


@pytest.mark.parametrize(
    "text",
    [
        "The data show that materials used in other studies are available from the "
        "Zenodo repository.",
        "Our data indicate that code produced by competitors is available on GitHub.",
        "Data reveal that datasets generated by prior surveys are available upon request.",
    ],
)
def test_nested_topical_data_availability_mentions_are_not_recovered(text: str):
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.data_availability is None


@pytest.mark.parametrize(
    "text",
    [
        "This study examines authors who declare no conflicts of interest.",
        "Participants reported no conflicts of interest during interviews.",
        "The model assumes no competing interests among firms.",
        "We found no conflict of interest between the two measures.",
    ],
)
def test_topical_conflict_mentions_are_not_recovered(text: str):
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.coi_statement is None


def test_generic_exact_alias_is_not_copy_permission_for_topical_prose():
    contents = _contents(
        [
            (
                1,
                "Funding",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                ["Funding shapes the priorities debated in science policy."],
            )
        ]
    )
    _resolution, metadata = _resolve_apply(contents, "active")
    assert metadata.funding_statement is None


def test_strong_heading_does_not_promote_publisher_license_boilerplate():
    contents = _contents(
        [
            (
                1,
                "Data availability statement",
                CanonicalSection.OPEN_DATA,
                "exact_alias",
                1.0,
                ["Published under a Creative Commons license by Example Publisher."],
            )
        ]
    )
    _resolution, metadata = _resolve_apply(contents, "active")
    assert metadata.data_availability is None


@pytest.mark.parametrize("heading", ["Funding", "Funding statement"])
@pytest.mark.parametrize("source", ["model", "exact_alias"])
def test_cross_field_negative_label_is_not_owned_by_canonical_funding(heading: str, source: str):
    contents = _contents(
        [
            (
                1,
                heading,
                CanonicalSection.FUNDING,
                source,
                0.99,
                ["Ethics Not applicable."],
            )
        ]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.funding_statement is None


def test_bare_ethics_label_does_not_promote_topical_not_applicable_prose():
    contents = _contents(
        [
            (
                1,
                "Discussion",
                CanonicalSection.DISCUSSION,
                "exact_alias",
                1.0,
                [
                    ("Ethics", 7),
                    ("Not applicable to the scope of this philosophical discussion.", 7),
                ],
            )
        ]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.ethics_statement is None


def test_bare_funding_label_recovers_compact_negative_declaration():
    contents = _contents(
        [
            (
                1,
                "Declarations",
                CanonicalSection.ENDNOTE,
                "exact_alias",
                1.0,
                [("Funding", 7), ("None.", 7)],
            )
        ]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.funding_statement == "Funding None."


def test_data_corresponding_author_phrase_is_allowed_but_standalone_contact_is_boundary():
    contents = _contents(
        [
            (
                1,
                "Declarations",
                CanonicalSection.ENDNOTE,
                "exact_alias",
                1.0,
                [
                    (
                        "The datasets generated during this study are available from the "
                        "corresponding author on reasonable request.",
                        7,
                    ),
                    ("Corresponding author: Jane Doe, jane@example.org", 7),
                ],
            )
        ]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.data_availability == (
        "The datasets generated during this study are available from the corresponding "
        "author on reasonable request."
    )


def test_data_available_upon_request_from_corresponding_author_is_not_clipped():
    text = (
        "The datasets generated during this study are available upon reasonable request "
        "from the corresponding author."
    )
    contents = _contents(
        [
            (
                1,
                "Data availability",
                CanonicalSection.OPEN_DATA,
                "exact_alias",
                1.0,
                [text],
            )
        ]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.data_availability == text


@pytest.mark.parametrize(
    "text",
    [
        "The data are available by contacting the corresponding author.",
        "The data are accessible through the corresponding author.",
        "The data are available via the corresponding author.",
        "The data are available on request; please contact the corresponding author.",
    ],
)
def test_data_corresponding_author_contact_constructions_are_not_clipped(text: str):
    contents = _contents(
        [
            (
                1,
                "Data availability",
                CanonicalSection.OPEN_DATA,
                "exact_alias",
                1.0,
                [text],
            )
        ]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.data_availability == text


@pytest.mark.parametrize(
    ("heading", "section_type", "field", "text"),
    [
        (
            "Data availability",
            CanonicalSection.OPEN_DATA,
            "data_availability",
            "The data are available upon reasonable request to the corresponding author.",
        ),
        (
            "Data availability",
            CanonicalSection.OPEN_DATA,
            "data_availability",
            "The datasets can be obtained from the corresponding author on request.",
        ),
        (
            "Data availability",
            CanonicalSection.OPEN_DATA,
            "data_availability",
            "Data and analysis scripts are available at https://osf.io/abcde/.",
        ),
        (
            "Data availability",
            CanonicalSection.OPEN_DATA,
            "data_availability",
            "All data and materials are openly available on OSF (https://osf.io/abcde) "
            "under a CC-BY 4.0 license.",
        ),
        (
            "Data availability",
            CanonicalSection.OPEN_DATA,
            "data_availability",
            "All data are openly available on OSF (https://osf.io/abcde) under a Creative "
            "Commons Attribution 4.0 International licence.",
        ),
        (
            "Data availability",
            CanonicalSection.OPEN_DATA,
            "data_availability",
            "The data are available at https://osf.io/abcde/ under a Creative Commons "
            "Attribution (CC BY 4.0) licence.",
        ),
        (
            "Data availability",
            CanonicalSection.OPEN_DATA,
            "data_availability",
            "The raw data supporting the conclusions of this article will be made available "
            "by the authors, without undue reservation.",
        ),
        (
            "Ethics",
            CanonicalSection.ETHICS,
            "ethics_statement",
            "Ethical approval was received from the local ethics committee (ref. 2020-17).",
        ),
        (
            "Ethics",
            CanonicalSection.ETHICS,
            "ethics_statement",
            "Ethical approval was received on 12 March 2020 from the University Ethics "
            "Committee (ref. 2020-17).",
        ),
        (
            "Conflict of Interest",
            CanonicalSection.COI,
            "coi_statement",
            "The authors declare that the research was conducted in the absence of any "
            "commercial or financial relationships that could be construed as a potential "
            "conflict of interest.",
        ),
        (
            "Conflict of Interest",
            CanonicalSection.COI,
            "coi_statement",
            "The authors declare that they have no known competing financial interests or "
            "personal relationships that could have appeared to influence the work reported "
            "in this paper.",
        ),
    ],
)
def test_standard_declarations_under_generic_headings_are_kept_whole(
    heading: str, section_type: CanonicalSection, field: str, text: str
):
    contents = _contents([(1, heading, section_type, "exact_alias", 1.0, [text])])

    shadow_resolution, _shadow = _resolve_apply(contents, "shadow")
    _active_resolution, active = _resolve_apply(contents, "active")

    assert getattr(active, field) == text
    assert shadow_resolution.issues == ()


@pytest.mark.parametrize(
    ("heading", "section_type", "field", "rows"),
    [
        (
            "Ethics",
            CanonicalSection.ETHICS,
            "ethics_statement",
            [
                ("Ethical approval was obtained from the University Ethics Committee.", 7),
                ("Received 12 March 2020; accepted 3 June 2020.", 7),
            ],
        ),
        (
            "Data availability",
            CanonicalSection.OPEN_DATA,
            "data_availability",
            [
                ("Data are available at https://osf.io/abcde/.", 7),
                ("This article is distributed under a Creative Commons license.", 7),
            ],
        ),
        (
            "Data availability",
            CanonicalSection.OPEN_DATA,
            "data_availability",
            [
                ("Data are available at https://osf.io/abcde/.", 7),
                ("Reuse of the figures is governed by the journal licence.", 7),
            ],
        ),
    ],
)
def test_publisher_history_and_license_sentences_still_end_a_declaration(
    heading: str,
    section_type: CanonicalSection,
    field: str,
    rows: list[tuple[str, int]],
):
    contents = _contents([(1, heading, section_type, "exact_alias", 1.0, rows)])

    _resolution, active = _resolve_apply(contents, "active")

    assert getattr(active, field) == rows[0][0]


def test_licence_in_a_later_sentence_of_the_row_still_ends_a_data_statement():
    """Only a licence in the sentence that makes the data available is exempt."""

    text = (
        "Data are available at https://osf.io/abcde/. "
        "Figures are reproduced under the journal's licence."
    )
    contents = _contents(
        [(1, "Data availability", CanonicalSection.OPEN_DATA, "exact_alias", 1.0, [text])]
    )

    _resolution, active = _resolve_apply(contents, "active")

    assert active.data_availability is not None
    assert active.data_availability.startswith("Data are available at https://osf.io/abcde/.")
    assert "licence" not in active.data_availability


def test_secondary_data_provenance_is_not_a_data_availability_statement():
    text = (
        "The data were obtained from the authors of the original study, who used the "
        "publicly available Add Health dataset."
    )
    contents = _contents([(1, "Method", CanonicalSection.METHODS, "exact_alias", 1.0, [text])])

    shadow_resolution, _shadow = _resolve_apply(contents, "shadow")
    _active_resolution, active = _resolve_apply(contents, "active")

    assert active.data_availability is None
    assert shadow_resolution.issues == ()


def test_prefers_research_ethics_over_publication_consent_decoy():
    contents = _synthetic_contents("publication_consent_decoy")
    resolution, metadata = _resolve_apply(contents, "active")
    assert metadata.funding_statement == (
        "This research was supported by the Example Research Council under grant TEST-001."
    )
    assert metadata.data_availability == (
        "The datasets generated during this study are available from the authors on reasonable request."
    )
    assert metadata.ethics_statement == (
        "This study was approved by the institutional review board at Example University. "
        "All participants gave informed consent before the interview."
    )
    assert metadata.coi_statement == (
        "The authors report no competing interests related to this research."
    )
    section_candidates = {
        candidate.section_ids[0]: candidate
        for candidate in resolution.candidates
        if candidate.section_ids
        and candidate.field == "ethics_statement"
        and candidate.method != "anchored_paragraph"
    }
    assert section_candidates[3].text_ids == (3, 4)
    assert section_candidates[3].paragraph_ids == (3,)
    assert section_candidates[3].pages == (2,)
    assert section_candidates[3].classification_score == 0.55
    assert section_candidates[3].accepted is True
    assert section_candidates[4].text_ids == (5,)
    assert section_candidates[4].paragraph_ids == (4,)
    assert section_candidates[4].pages == (2,)
    assert section_candidates[4].classification_score == 0.95
    assert section_candidates[4].accepted is False


@pytest.mark.parametrize(
    "heading",
    [
        "Consent for publication:",
        "Consent for publication?",
        "Consent for publication!",
        "Consent for publication。",
        "Consent for publication：",
        "“Consent for publication”",
        "（Consent for publication）",
    ],
)
def test_publication_consent_heading_with_terminal_or_wrapping_punctuation_is_rejected(
    heading: str,
):
    contents = _contents(
        [
            (
                25,
                heading,
                CanonicalSection.ETHICS,
                "model",
                0.95,
                ["Not applicable."],
            )
        ]
    )
    _resolution, metadata = _resolve_apply(contents, "active")
    assert metadata.ethics_statement is None


def test_methods_embedded_ethics_is_a_valid_anchored_paragraph():
    contents = _contents(
        [
            (
                1,
                "Methods",
                CanonicalSection.METHODS,
                "exact_alias",
                1.0,
                [
                    "Participants completed the survey.",
                    "The institutional review board approved the study and all participants "
                    "gave informed consent.",
                ],
            )
        ]
    )
    _resolution, metadata = _resolve_apply(contents, "active")
    assert metadata.ethics_statement == (
        "The institutional review board approved the study and all participants gave "
        "informed consent."
    )


@pytest.mark.parametrize(
    ("field", "text"),
    [
        (
            "ethics_statement",
            "The role of the ethics committee in public deliberation remains contested.",
        ),
        (
            "coi_statement",
            "Authors report conflicts of interest as a recurring topic in the literature.",
        ),
        (
            "data_availability",
            "Data availability remains a major challenge for the research community.",
        ),
    ],
)
def test_topical_anchor_prose_is_not_a_declaration(field: str, text: str):
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )
    _resolution, metadata = _resolve_apply(contents, "active")
    assert getattr(metadata, field) is None


def test_shadow_preserves_legacy_lexical_scalar_while_active_rejects_topical_anchor():
    contents = _contents(
        [
            (
                1,
                "Discussion",
                CanonicalSection.DISCUSSION,
                "exact_alias",
                1.0,
                ["The role of the ethics committee in public deliberation remains contested."],
            )
        ]
    )
    _legacy_resolution, legacy = _resolve_apply(contents, "legacy")
    shadow_resolution, shadow = _resolve_apply(contents, "shadow")
    _active_resolution, active = _resolve_apply(contents, "active")

    assert legacy.ethics_statement == contents.sentences[0].text
    assert shadow.ethics_statement == legacy.ethics_statement
    assert active.ethics_statement is None
    assert any(
        issue.code == "VAL_STATEMENT_SUSPECT" and "ethics_statement" in issue.evidence_ids
        for issue in shadow_resolution.issues
    )


def test_only_independently_accepted_adjacent_declarations_are_joined():
    contents = _contents(
        [
            (
                1,
                "Funding",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                ["Supported by NSF grant 123."],
            ),
            (
                2,
                "Financial support",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                ["Additional support came from the Wellcome Trust."],
            ),
            (
                3,
                "Funding in public policy",
                CanonicalSection.FUNDING,
                "model",
                0.99,
                ["Funding can change institutional incentives."],
            ),
        ]
    )
    _resolution, metadata = _resolve_apply(contents, "active")
    assert metadata.funding_statement == (
        "Funding: Supported by NSF grant 123.\n\n"
        "Financial support: Additional support came from the Wellcome Trust."
    )


def test_trusted_section_stops_when_another_category_starts_in_same_sentence():
    contents = _contents(
        [
            (
                1,
                "Funding statement",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                [
                    "This work was supported by NSF grant 123. "
                    "Competing interests: The authors declare none."
                ],
            )
        ]
    )
    resolution, metadata = _resolve_apply(contents, "active")
    assert metadata.funding_statement == "This work was supported by NSF grant 123."
    section_candidate = next(
        candidate
        for candidate in resolution.candidates
        if candidate.method == "trusted_section" and candidate.field == "funding_statement"
    )
    assert "category_boundary_clipped" in section_candidate.reason_flags


def test_same_paragraph_bare_category_label_stops_funding_and_recovers_negative_ethics():
    contents = _contents(
        [
            (
                1,
                "Declarations",
                CanonicalSection.ENDNOTE,
                "exact_alias",
                1.0,
                [
                    ("This work was supported by NSF grant 123.", 7),
                    ("Ethics: Not applicable.", 7),
                ],
            )
        ]
    )
    _resolution, metadata = _resolve_apply(contents, "active")
    assert metadata.funding_statement == "This work was supported by NSF grant 123."
    assert metadata.ethics_statement == "Ethics: Not applicable."


def test_truly_bare_next_category_label_splits_and_recovers_following_declaration():
    contents = _contents(
        [
            (
                1,
                "Declarations",
                CanonicalSection.ENDNOTE,
                "exact_alias",
                1.0,
                [
                    ("This work was supported by NSF grant 123.", 7),
                    ("Ethics", 7),
                    ("Not applicable.", 7),
                ],
            )
        ]
    )

    _resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.funding_statement == "This work was supported by NSF grant 123."
    assert metadata.ethics_statement == "Ethics Not applicable."


def test_later_valid_funding_anchor_survives_rejected_anchor_in_same_paragraph():
    contents = _contents(
        [
            (
                1,
                "Discussion",
                CanonicalSection.DISCUSSION,
                "exact_alias",
                1.0,
                [
                    ("The conclusion was supported by University data.", 9),
                    ("This research was supported by NSF grant 123.", 9),
                ],
            )
        ]
    )

    resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.funding_statement == "This research was supported by NSF grant 123."
    funding_candidates = [
        candidate
        for candidate in resolution.candidates
        if candidate.field == "funding_statement" and candidate.method == "anchored_paragraph"
    ]
    assert len(funding_candidates) == 2
    assert funding_candidates[0].accepted is False
    assert funding_candidates[1].accepted is True


def test_topical_support_false_funding_preserves_output_provenance():
    contents = _synthetic_contents("topical_support")

    resolution, metadata = _resolve_apply(contents, "active")

    assert metadata.funding_statement is None
    candidate = next(
        candidate
        for candidate in resolution.candidates
        if candidate.field == "funding_statement" and candidate.method == "anchored_paragraph"
    )
    assert candidate.text_ids == (5,)
    assert candidate.paragraph_ids == (2,)
    assert candidate.section_ids == (2,)
    assert candidate.pages == (1,)
    assert candidate.classification_source == "llm"
    assert candidate.classification_score == 0.85
    assert candidate.accepted is False


@pytest.mark.parametrize("native", [False, True], ids=["pdf_or_docx", "native_jats"])
def test_pure_resolver_works_without_llm_for_native_and_non_native_inputs(native: bool):
    contents = _contents(
        [
            (
                1,
                "Competing interests",
                CanonicalSection.COI,
                "exact_alias",
                1.0,
                ["The authors declare no competing interests."],
            )
        ],
        native=native,
    )
    _resolution, metadata = _resolve_apply(contents, "active")
    assert metadata.coi_statement == "The authors declare no competing interests."


def test_apply_preserves_prepopulated_native_scalar_and_is_idempotent():
    contents = _contents(
        [
            (
                1,
                "Competing interests",
                CanonicalSection.COI,
                "exact_alias",
                1.0,
                ["The PDF text declares no competing interests."],
            )
        ],
        native=True,
    )
    module = _resolver_module()
    resolution = module.resolve_integrity_statements(contents, mode="active")
    metadata = PaperMetadata(doi="", title="T", coi_statement="Native JATS declaration.")
    module.apply_integrity_resolution(contents, metadata, resolution)
    module.apply_integrity_resolution(contents, metadata, resolution)
    assert metadata.coi_statement == "Native JATS declaration."


def test_active_replaces_non_native_scalar_only_with_an_accepted_candidate():
    accepted = _contents(
        [
            (
                1,
                "Funding statement",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                ["This work was supported by NSF grant 123."],
            )
        ]
    )
    module = _resolver_module()
    accepted_resolution = module.resolve_integrity_statements(accepted, mode="active")
    accepted_metadata = PaperMetadata(
        doi="", title="T", funding_statement="Unbounded legacy funding prose."
    )
    module.apply_integrity_resolution(accepted, accepted_metadata, accepted_resolution)
    assert accepted_metadata.funding_statement == "This work was supported by NSF grant 123."

    rejected = _contents(
        [
            (
                1,
                "Funding",
                CanonicalSection.FUNDING,
                "model",
                0.99,
                ["Funding changes political incentives."],
            )
        ]
    )
    rejected_resolution = module.resolve_integrity_statements(rejected, mode="active")
    rejected_metadata = PaperMetadata(
        doi="", title="T", funding_statement="Existing reviewed statement."
    )
    module.apply_integrity_resolution(rejected, rejected_metadata, rejected_resolution)
    assert rejected_metadata.funding_statement == "Existing reviewed statement."


def test_candidate_pages_omit_unknown_page_numbers():
    contents = _contents(
        [
            (
                1,
                "Competing interests",
                CanonicalSection.COI,
                "exact_alias",
                1.0,
                ["The authors declare no competing interests."],
            )
        ]
    )
    contents.sentences[0].page_number = None
    resolution = _resolver_module().resolve_integrity_statements(contents, mode="active")
    assert resolution.candidates
    assert all(candidate.pages == () for candidate in resolution.candidates)


def test_legacy_shadow_active_controls_and_typed_shadow_evidence():
    contents = _contents(
        [
            (
                200,
                "Ethical Choices in Shared Spaces",
                CanonicalSection.ETHICS,
                "model",
                0.999,
                ["This section discusses ethical choices in shared public spaces."],
            )
        ]
    )

    legacy_resolution, legacy = _resolve_apply(contents, "legacy")
    shadow_resolution, shadow = _resolve_apply(contents, "shadow")
    active_resolution, active = _resolve_apply(contents, "active")

    assert legacy.ethics_statement == shadow.ethics_statement
    assert legacy.ethics_statement is not None
    assert active.ethics_statement is None
    assert legacy_resolution.issues == ()
    assert any(
        isinstance(issue, ValidationIssue)
        and issue.code == "VAL_STATEMENT_SUSPECT"
        and "ethics_statement" in issue.evidence_ids
        for issue in shadow_resolution.issues
    )
    assert active_resolution.issues == ()

    repeated = _resolver_module().resolve_integrity_statements(contents, mode="shadow")
    assert repeated.issues == shadow_resolution.issues


def test_legacy_preserves_canonical_scalar_when_heading_points_to_another_field():
    contents = _contents(
        [
            (
                1,
                "Competing interests",
                CanonicalSection.FUNDING,
                "model",
                0.91,
                ["The authors declare no competing interests."],
            )
        ]
    )

    _legacy_resolution, legacy = _resolve_apply(contents, "legacy")
    shadow_resolution, shadow = _resolve_apply(contents, "shadow")
    _active_resolution, active = _resolve_apply(contents, "active")

    assert legacy.funding_statement == "The authors declare no competing interests."
    assert shadow.funding_statement == legacy.funding_statement
    assert active.funding_statement is None
    assert active.coi_statement == "The authors declare no competing interests."
    assert any(
        issue.code == "VAL_STATEMENT_SUSPECT" and "funding_statement" in issue.evidence_ids
        for issue in shadow_resolution.issues
    )


# ── Compatibility-value bounds (tester-reported cases, synthetic text) ──────


def _shadow_values(contents: PaperContents) -> PaperMetadata:
    module = _resolver_module()
    resolution = module.resolve_integrity_statements(contents, mode="shadow")
    contents.finalize_text()
    metadata = PaperMetadata(doi="", title="T")
    module.apply_integrity_resolution(contents, metadata, resolution)
    return metadata


def _statement_values(metadata: PaperMetadata) -> list[str]:
    return [
        value
        for field in ("funding_statement", "coi_statement", "ethics_statement", "data_availability")
        if (value := getattr(metadata, field)) is not None
    ]


def test_front_matter_block_statements_stop_at_the_next_label_and_lose_raw_breaks():
    # An F1000-style block the parser put under Keywords: each statement
    # ran on into the next label ("Grant information:", "Copyright: ©").
    contents = _contents(
        [
            (
                1,
                "Keywords",
                CanonicalSection.KEYWORDS,
                "exact_alias",
                1.0,
                [
                    ("Competing interests: No competing interests were disclosed.", 13),
                    ("Grant information:", 13),
                    (
                        "This project has received funding from the Example Framework Programme"
                        " as\r\npart of the COST Action CA00000, as supported by the COST"
                        " Association.",
                        13,
                    ),
                    (
                        "The funders had no role in study design, data collection and analysis,"
                        " decision to publish, or preparation of the manuscript.",
                        13,
                    ),
                    ("Copyright: © 2026 Author A.", 13),
                    (
                        "This is an open access article distributed under the terms of the"
                        " Creative Commons Attribution License.",
                        13,
                    ),
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == "Competing interests: No competing interests were disclosed."
    assert metadata.funding_statement == (
        "This project has received funding from the Example Framework Programme as part of the"
        " COST Action CA00000, as supported by the COST Association. The funders had no role in"
        " study design, data collection and analysis, decision to publish, or preparation of the"
        " manuscript."
    )
    assert not any("\r" in value or "\n" in value for value in _statement_values(metadata))


def test_funding_capture_stops_before_a_thanks_sentence():
    contents = _contents(
        [
            (
                1,
                "Acknowledgements",
                CanonicalSection.ACKNOWLEDGMENT,
                "exact_alias",
                1.0,
                [
                    (
                        "This research was supported by the Example Postdoctoral Fellowship"
                        " Program.",
                        40,
                    ),
                    ("Additionally, we thank A. Author and B. Author for their leadership.", 40),
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == (
        "This research was supported by the Example Postdoctoral Fellowship Program."
    )


def test_data_capture_stops_at_a_preprint_sidebar():
    contents = _contents(
        [
            (
                1,
                "Results",
                CanonicalSection.RESULTS,
                "exact_alias",
                1.0,
                [
                    (
                        "Data are available for review and are being deposited into a public"
                        " repository.",
                        50,
                    ),
                    ("All rights reserved. No reuse allowed without permission.", 51),
                    ("The copyright holder for this preprint is the author/funder.", 52),
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.data_availability == (
        "Data are available for review and are being deposited into a public repository."
    )


def test_statement_section_holding_only_a_licence_is_not_exported():
    contents = _contents(
        [
            (
                1,
                "Competing interests",
                CanonicalSection.COI,
                "model",
                0.998,
                [
                    ("Open Access", 67),
                    (
                        "This article is licensed under a Creative\r\nCommons Attribution 4.0"
                        " International License, which permits use and sharing in any medium.",
                        67,
                    ),
                    (
                        "To view a copy of this licence, visit"
                        " http://creativecommons.org/licenses/by/4.0/.",
                        68,
                    ),
                    ("© The Author(s) 2026", 69),
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement is None


def test_declaration_then_licence_in_one_row_keeps_only_the_declaration():
    contents = _contents(
        [
            (
                1,
                "Competing interests",
                CanonicalSection.COI,
                "exact_alias",
                1.0,
                [
                    "The authors declare no competing interests. This article is licensed"
                    " under a Creative Commons Attribution 4.0 International License."
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == "The authors declare no competing interests."


def test_leading_watermark_row_of_a_statement_section_is_skipped():
    contents = _contents(
        [
            (
                1,
                "Funding sources",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                [
                    (
                        "Disclaimer: The manuscript and its contents are confidential, intended"
                        " for journal review purposes only.",
                        30,
                    ),
                    ("This work was funded by the Example Research Council (grant 123).", 30),
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == (
        "This work was funded by the Example Research Council (grant 123)."
    )


def test_data_statement_keeps_its_request_to_the_corresponding_author():
    contents = _contents(
        [
            (
                1,
                "Data sharing",
                CanonicalSection.OPEN_DATA,
                "exact_alias",
                1.0,
                [
                    (
                        "Individual participant data will be made available beginning 9 months"
                        " after publication.",
                        70,
                    ),
                    (
                        "Proposals should be directed to the corresponding author and requesters"
                        " will need to sign a data access agreement.",
                        70,
                    ),
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.data_availability == (
        "Individual participant data will be made available beginning 9 months after"
        " publication. Proposals should be directed to the corresponding author and requesters"
        " will need to sign a data access agreement."
    )


def test_first_page_footnote_keeps_the_funding_after_the_history_line():
    contents = _contents(
        [
            (
                1,
                "Footnote 1",
                CanonicalSection.FOOTNOTE,
                "exact_alias",
                1.0,
                [
                    "Manuscript received May 1, 2020; revised June 2, 2020; accepted July 3,"
                    " 2020. This work was supported by the Example Science Foundation under"
                    " Grant 123."
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == (
        "This work was supported by the Example Science Foundation under Grant 123."
    )


def test_line_broken_anchor_is_matched_on_collapsed_text():
    contents = _contents(
        [
            (
                1,
                "Methods",
                CanonicalSection.METHODS,
                "exact_alias",
                1.0,
                ["Ethics \r\napproval was obtained from the University Ethics Board (2020/01)."],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.ethics_statement == (
        "Ethics approval was obtained from the University Ethics Board (2020/01)."
    )


def test_label_led_capture_is_preferred_over_an_earlier_prose_mention():
    contents = _contents(
        [
            (
                1,
                "Introduction",
                CanonicalSection.INTRODUCTION,
                "exact_alias",
                1.0,
                ["Earlier trials were funded by industry grants, which raised concerns."],
            ),
            (
                2,
                "Declarations",
                CanonicalSection.UNKNOWN,
                None,
                0.0,
                ["Funding: This study was funded by the Example Research Council (grant 123)."],
            ),
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == (
        "Funding: This study was funded by the Example Research Council (grant 123)."
    )


def test_long_model_typed_ethics_chapter_falls_back_to_a_lexical_capture():
    # A thesis chapter typed ETHICS by the section model is not a statement.
    filler = (
        "Ethical issues that may surface during data collection include confidentiality,"
        " deception and covert activities, and each step of the study was planned to avoid"
        " them while keeping the analysis transparent for later readers of this chapter."
    )
    rows: list[str | tuple[str, int]] = [
        (filler, paragraph) for paragraph in range(8) for _ in (0, 1, 2)
    ]
    rows.append(("Data collection began after IRB approval (approval no. 12-34-56).", 8))
    contents = _contents([(1, "Ethical Procedures", CanonicalSection.ETHICS, "model", 0.999, rows)])
    assert sum(len(row[0]) for row in rows if isinstance(row, tuple)) > 3000

    metadata = _shadow_values(contents)

    assert metadata.ethics_statement == (
        "Data collection began after IRB approval (approval no. 12-34-56)."
    )


@pytest.mark.parametrize(
    "text",
    [
        "Uno achieves a 2x speedup at the largest batch size supported by the base AR model.",
        "Smart homes are increasingly supported by AI and IoT services.",
        # A raw line break used to hide this anchor; collapsed, it must not
        # pass on the bare acronyms that follow it.
        "The cluster was defined as glomerular and supported \r\nby expression of the markers"
        " NPHS1, NPHS2, and PODXL.",
    ],
)
def test_supported_by_needs_a_funder_not_just_an_acronym(text: str):
    contents = _contents([(1, "Results", CanonicalSection.RESULTS, "exact_alias", 1.0, [text])])

    metadata = _shadow_values(contents)

    assert metadata.funding_statement is None


@pytest.mark.parametrize(
    "text",
    [
        "The first author was supported by a CONICET fellowship.",
        "This study was supported by FAPESP (process # 2011/14143-2).",
        "The project was supported by NSFC.",
        "Data collection was supported by the Example Science Society.",
    ],
)
def test_supported_by_a_named_funder_is_still_funding(text: str):
    contents = _contents(
        [(1, "Acknowledgements", CanonicalSection.ACKNOWLEDGMENT, "exact_alias", 1.0, [text])]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == text


def test_limitations_sentence_about_conflicts_of_interest_is_not_a_coi_statement():
    contents = _contents(
        [
            (
                1,
                "Limitations",
                CanonicalSection.DISCUSSION,
                "exact_alias",
                1.0,
                [
                    "To maintain credibility, avoid conflicts of interest, and ensure that only"
                    " nonproprietary data were used, I retrieved storm surveys from public"
                    " portals.",
                    "Researchers in the literature on conflicts of interest note that"
                    " disclosure alone is not enough.",
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement is None


@pytest.mark.parametrize(
    "text",
    [
        "The authors declare no conflict of interest.",
        "Conflict of interest statement: The authors report consulting fees from Example Ltd.",
        "This study was carried out without any conflict of interest.",
    ],
)
def test_declared_coi_sentence_is_kept(text: str):
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == text


def test_consent_listed_as_a_topic_is_not_an_ethics_statement():
    contents = _contents(
        [
            (
                1,
                "Methods",
                CanonicalSection.METHODS,
                "exact_alias",
                1.0,
                [
                    "Ethical issues during data collection can include informed consent"
                    " procedures, confidentiality, or deception.",
                    "Written informed consent was obtained from all participants.",
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.ethics_statement == (
        "Written informed consent was obtained from all participants."
    )


def test_role_of_the_funding_source_section_is_not_the_funding_statement():
    contents = _contents(
        [
            (
                1,
                "Role of the funding source",
                CanonicalSection.FUNDING,
                "llm",
                0.85,
                [
                    "The funders of the study had no role in study design, data collection,"
                    " data analysis, data interpretation, or writing of the report."
                ],
            ),
            (
                2,
                "Acknowledgments",
                CanonicalSection.ACKNOWLEDGMENT,
                "exact_alias",
                1.0,
                [
                    "The study was funded by the National Institute for Health and Care"
                    " Research (NIHR) Health Technology Assessment programme under grant"
                    " agreement 12/173/14."
                ],
            ),
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == (
        "The study was funded by the National Institute for Health and Care Research (NIHR)"
        " Health Technology Assessment programme under grant agreement 12/173/14."
    )


def test_ai_use_disclosure_section_is_not_joined_to_ethics():
    contents = _contents(
        [
            (
                1,
                "Ethics and consent",
                CanonicalSection.ETHICS,
                "model",
                0.999,
                ["Ethical approval and consent were not required for this study."],
            ),
            (
                2,
                "AI Tool disclosure",
                CanonicalSection.ETHICS,
                "model",
                0.775,
                ["No AI-assisted writing or revision tools were used."],
            ),
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.ethics_statement == (
        "Ethical approval and consent were not required for this study."
    )


def test_topical_ethics_heading_is_not_copied_as_a_statement():
    contents = _contents(
        [
            (
                1,
                "Time Discounting: An Ethical Problem",
                CanonicalSection.ETHICS,
                "model",
                0.999,
                ["This section discusses the ethics of discounting climate harms."],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.ethics_statement is None


@pytest.mark.parametrize(
    ("field", "text"),
    [
        (
            "funding_statement",
            "Moreover, developing countries have failed to manage the financial support"
            " provided by donors when national priorities and the GCF priorities conflict.",
        ),
        (
            "data_availability",
            "In Experiment 2, we included all public schools regardless of their school type"
            " or data availability.",
        ),
    ],
)
def test_label_noun_in_running_prose_is_not_a_statement(field: str, text: str):
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    metadata = _shadow_values(contents)

    assert getattr(metadata, field) is None


@pytest.mark.parametrize(
    "text",
    [
        "A. Author acknowledges the financial support of the European Research Council"
        " (grant 123456).",
        "We received financial support from the Example Science Foundation.",
        "Financial support: This research received no external funding.",
    ],
)
def test_financial_support_declaration_is_still_funding(text: str):
    contents = _contents(
        [(1, "Acknowledgments", CanonicalSection.ACKNOWLEDGMENT, "exact_alias", 1.0, [text])]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == text


def test_labelled_human_and_animal_rights_statement_is_ethics():
    text = (
        "Human and Animal Rights and Informed Consent This article does not contain any"
        " studies with human or animal subjects performed by any of the authors."
    )
    contents = _contents([(1, "Declarations", CanonicalSection.UNKNOWN, None, 0.0, [text])])

    metadata = _shadow_values(contents)

    assert metadata.ethics_statement == text


@pytest.mark.parametrize(
    "statement",
    [
        "Disclosure of interest: The authors completed the disclosure form and disclose no"
        " relevant interests.",
        "Disclosures of interest: J.D. has received honoraria from Example Pharma.",
        "Declarations of interest: none.",
    ],
)
def test_declaration_of_interest_inside_a_funding_paragraph_is_found(statement: str):
    funding = "This work was funded by the Example Research Council (grant 123)."
    contents = _contents(
        [
            (
                1,
                "Funding",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                [
                    (funding, 1),
                    (statement, 1),
                    ("Additional material Online Supplementary Document", 1),
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == statement
    assert metadata.funding_statement == funding


@pytest.mark.parametrize(
    "guideline",
    [
        "STROBE statement: The authors have read the STROBE Statement.",
        "CONSORT 2025 statement: The authors have read the CONSORT 2025 Statement.",
        "CARE Checklist (2016) statement: The authors have read the CARE Checklist (2016).",
        "Open-Access: This article is an open-access article that was selected by an editor.",
    ],
)
def test_data_sharing_and_interest_statements_stop_at_the_next_label(guideline: str):
    interest = "Conflict-of-interest statement: The authors have no conflicts of interest."
    data = "Data sharing statement: The dataset is available from the corresponding author."
    contents = _contents(
        [
            (1, "FOOTNOTES", CanonicalSection.UNKNOWN, None, 0.0, [(interest, 1), (guideline, 1)]),
            (2, "FOOTNOTES", CanonicalSection.UNKNOWN, None, 0.0, [(data, 2), (guideline, 2)]),
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == interest
    assert metadata.data_availability == data


def test_labelled_coi_after_the_reference_list_is_found():
    # The layout model typed the last-page end matter as reference content.
    statement = (
        "Conflict of interest statement: The authors declare that the article content was"
        " composed in the absence of any commercial or financial relationships that could"
        " be construed as a potential conflict of interest."
    )
    contents = _contents(
        [
            (
                1,
                "References",
                CanonicalSection.REFERENCES,
                "exact_alias",
                1.0,
                [
                    "1. Doe J, Roe R. A study of outcomes. J Example. 2017;12:1-9.",
                    statement,
                    "Received 3 May 2019; accepted 5 June 2019",
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == statement


def test_reference_entries_that_mention_statement_topics_are_not_statements():
    contents = _contents(
        [
            (
                1,
                "References",
                CanonicalSection.REFERENCES,
                "exact_alias",
                1.0,
                [
                    "2. Roe R. Conflicts of interest in clinical research: the authors declare"
                    " a problem. J Example. 2010;5:3-8.",
                    "3. Poe P. Research supported by the National Science Foundation."
                    " Example Press; 2012.",
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement is None
    assert metadata.funding_statement is None


def test_statement_fused_into_its_heading_region_is_recovered():
    contents = _contents(
        [
            (
                1,
                "Disclosure and competing interests statement The authors declare no"
                " competing interests.",
                CanonicalSection.COI,
                "model",
                0.998,
                [
                    "Open Access This article is licensed under a Creative Commons Attribution"
                    " 4.0 International License."
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == "The authors declare no competing interests."


@pytest.mark.parametrize(
    "header",
    [
        "Conflict of Interest Statement",
        "Competing Interests and Their Management in Peer Review",
        "Funding and Support",
    ],
)
def test_heading_without_a_declaration_sentence_has_no_tail(header: str):
    module = _resolver_module()

    fields = ("funding_statement", "coi_statement", "ethics_statement", "data_availability")
    assert all(module._heading_declaration_tail(field, header) is None for field in fields)


def test_joined_statement_sections_keep_their_headings():
    contents = _contents(
        [
            (
                1,
                "Availability of data and materials",
                CanonicalSection.OPEN_DATA,
                "exact_alias",
                1.0,
                [
                    "The datasets used in this study are available from the corresponding"
                    " author on reasonable request."
                ],
            ),
            (
                2,
                "Materials availability",
                CanonicalSection.OPEN_DATA,
                "exact_alias",
                1.0,
                ["Not applicable."],
            ),
            (
                3,
                "Code availability",
                CanonicalSection.OPEN_DATA,
                "exact_alias",
                1.0,
                ["Not applicable."],
            ),
            (
                4,
                "Ethics approval and consent to participate",
                CanonicalSection.ENDNOTE,
                "model",
                0.993,
                ["Not applicable."],
            ),
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.data_availability == (
        "Availability of data and materials: The datasets used in this study are available"
        " from the corresponding author on reasonable request.\n\n"
        "Materials availability: Not applicable.\n\n"
        "Code availability: Not applicable."
    )
    assert metadata.ethics_statement == "Not applicable."


def test_single_statement_section_is_not_prefixed_with_its_heading():
    contents = _contents(
        [
            (
                1,
                "5.2 Data availability",
                CanonicalSection.OPEN_DATA,
                "exact_alias",
                1.0,
                ["Data are available on OSF."],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.data_availability == "Data are available on OSF."


_FURNITURE_WORDS_INSIDE_STATEMENTS = [
    (
        CanonicalSection.OPEN_DATA,
        "Data availability statement",
        [
            "Due to copyright restrictions, the stimuli cannot be shared publicly.",
            "Anonymised trial data are on OSF.",
        ],
        "data_availability",
    ),
    (
        CanonicalSection.OPEN_DATA,
        "Data availability statement",
        [
            "The data are available at https://osf.io/abc.",
            "The questionnaire items cannot be shared for copyright reasons.",
        ],
        "data_availability",
    ),
    (
        CanonicalSection.OPEN_DATA,
        "Data availability",
        ["All data are shared on OSF under a Creative Commons Attribution 4.0 licence."],
        "data_availability",
    ),
    (
        CanonicalSection.OPEN_DATA,
        "Data availability",
        [
            "The dataset is published under a CC BY licence at Zenodo"
            " (https://doi.org/10.5281/zenodo.1)."
        ],
        "data_availability",
    ),
    (
        CanonicalSection.COI,
        "Competing interests",
        [
            "MW is the copyright holder of the Pain Catastrophizing Scale and receives royalties.",
            "The other authors declare no competing interests.",
        ],
        "coi_statement",
    ),
    (
        CanonicalSection.COI,
        "Conflict of interest",
        [
            "JS has received license fees from Pearson for the WAIS-IV.",
            "The remaining authors declare no conflicts.",
        ],
        "coi_statement",
    ),
    (
        CanonicalSection.COI,
        "Competing interests",
        [
            "AB is an employee of Springer Nature, the publisher of this journal;"
            " she was not involved in peer review."
        ],
        "coi_statement",
    ),
    (
        CanonicalSection.COI,
        "Competing interests",
        [
            "AB receives royalties for the BDI-II, published by Pearson.",
            "The other authors declare no conflicts of interest.",
        ],
        "coi_statement",
    ),
    (
        CanonicalSection.OPEN_DATA,
        "Data availability",
        [
            "The questionnaire is available under license from the publisher.",
            "All other data are on OSF.",
        ],
        "data_availability",
    ),
    (
        CanonicalSection.FUNDING,
        "Funding",
        [
            "This work was supported by the Swiss National Science Foundation.",
            "The first author received 15,000 CHF from the University of Bern.",
        ],
        "funding_statement",
    ),
    (
        CanonicalSection.FUNDING,
        "Funding",
        [
            "Each author received separate funding from the European Research Council"
            " (ERC-2020-StG)."
        ],
        "funding_statement",
    ),
]


@pytest.mark.parametrize(
    ("section_type", "heading", "rows", "field"), _FURNITURE_WORDS_INSIDE_STATEMENTS
)
def test_furniture_words_inside_a_statement_sentence_keep_the_statement_whole(
    section_type, heading, rows, field
):
    contents = _contents([(1, heading, section_type, "exact_alias", 1.0, rows)])

    metadata = _shadow_values(contents)

    assert getattr(metadata, field) == " ".join(rows)


def test_lexical_capture_keeps_a_sentence_holding_a_furniture_word_whole():
    row = "The authors declare no competing interests; JS holds the copyright of the ABC scale."
    contents = _contents(
        [
            (1, "Introduction", CanonicalSection.INTRODUCTION, "model", 0.9, ["We study things."]),
            (2, "Notes", CanonicalSection.ENDNOTE, "model", 0.9, [row]),
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == row


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (
            [
                "The authors declare no competing interests.",
                "Copyright © 2024 The Authors.",
            ],
            "The authors declare no competing interests.",
        ),
        (
            [
                "The authors declare no competing interests."
                " This article is licensed under a Creative Commons Attribution 4.0 licence."
            ],
            "The authors declare no competing interests.",
        ),
        (
            [
                "The authors declare no competing interests. Received: 3 May 2019; accepted 1 June 2019"
            ],
            "The authors declare no competing interests.",
        ),
    ],
)
def test_furniture_shapes_still_end_a_statement(rows, expected):
    contents = _contents(
        [(1, "Competing interests", CanonicalSection.COI, "exact_alias", 1.0, rows)]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == expected


@pytest.mark.parametrize(
    ("section_type", "heading", "field", "rows"),
    [
        (
            CanonicalSection.COI,
            "Conflict of interest",
            "coi_statement",
            [
                ("The authors declare no conflict of interest.", 1),
                (
                    "All claims expressed in this article are solely those of the authors and do"
                    " not necessarily represent those of the publisher.",
                    2,
                ),
            ],
        ),
        (
            CanonicalSection.OPEN_DATA,
            "Open Practices Statement",
            "data_availability",
            [
                ("The data are available at https://osf.io/abc.", 1),
                (
                    "A CC-BY license is applied to the Author Accepted Manuscript (AAM) arising"
                    " from this submission.",
                    1,
                ),
                ("CRediT taxonomy of author contributions, in alphabetical order:", 2),
            ],
        ),
    ],
)
def test_publisher_note_and_rights_retention_sentences_end_a_statement(
    section_type, heading, field, rows
):
    contents = _contents([(1, heading, section_type, "exact_alias", 1.0, rows)])

    metadata = _shadow_values(contents)

    assert getattr(metadata, field) == rows[0][0]


def test_grant_information_label_is_the_funding_label_not_furniture():
    row = (
        "Grant information: The author(s) declared that no grants were involved in"
        " supporting this work."
    )
    contents = _contents(
        [
            (1, "Introduction", CanonicalSection.INTRODUCTION, "model", 0.9, ["We study things."]),
            (2, "Grant information", CanonicalSection.FUNDING, "exact_alias", 1.0, [row]),
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == row


def test_grant_information_label_still_ends_a_competing_interests_statement():
    contents = _contents(
        [
            (
                1,
                "Competing interests",
                CanonicalSection.COI,
                "exact_alias",
                1.0,
                [
                    "No competing interests were disclosed.",
                    "Grant information: This work was supported by the Wellcome Trust [208].",
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == "No competing interests were disclosed."


def test_model_typed_data_section_with_four_short_paragraphs_is_copied_whole():
    rows: list[str | tuple[str, int]] = [
        (
            "Single-cell RNA-seq data have been deposited at GEO as GSE123456 and are publicly"
            " available as of the date of publication.",
            1,
        ),
        (
            "Microscopy data reported in this paper will be shared by the lead contact upon request.",
            2,
        ),
        (
            "All original code has been deposited at Zenodo and is publicly available at"
            " https://doi.org/10.5281/zenodo.1.",
            3,
        ),
        (
            "Any additional information required to reanalyze the data reported in this paper is"
            " available from the lead contact upon request.",
            4,
        ),
    ]
    contents = _contents(
        [(1, "Data and code availability", CanonicalSection.OPEN_DATA, "model", 0.97, rows)]
    )

    metadata = _shadow_values(contents)

    assert metadata.data_availability == " ".join(text for text, _ in rows)


def test_long_model_typed_section_without_an_anchor_keeps_its_opening_paragraphs():
    filler = (
        "Ethical issues that may surface during data collection include confidentiality,"
        " deception and covert activities, and each step of the study was planned to avoid"
        " them while keeping the analysis transparent for later readers of this chapter."
    )
    rows: list[str | tuple[str, int]] = [
        (f"{filler} ({paragraph})", paragraph) for paragraph in range(20)
    ]
    rows[1] = ("The procedures were discussed with the review board of the department.", 1)
    contents = _contents([(1, "Ethical Procedures", CanonicalSection.ETHICS, "model", 0.999, rows)])
    without_cue = _contents(
        [
            (
                1,
                "Ethical Procedures",
                CanonicalSection.ETHICS,
                "model",
                0.999,
                [(f"{filler} ({paragraph})", paragraph) for paragraph in range(20)],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.ethics_statement == " ".join(
        str(text) for text, _paragraph in rows[:3] if isinstance(text, str)
    )
    assert _shadow_values(without_cue).ethics_statement is None


def test_statement_sharing_a_paragraph_with_a_licence_line_is_kept():
    contents = _contents(
        [
            (
                1,
                "Funding",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                [
                    ("© The Author(s) 2024.", 7),
                    ("This research received no external funding.", 7),
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == "This research received no external funding."


def test_licence_paragraph_rows_are_skipped_up_to_the_statement():
    contents = _contents(
        [
            (
                1,
                "Competing interests",
                CanonicalSection.COI,
                "exact_alias",
                1.0,
                [
                    ("Open Access This article is licensed under a Creative Commons", 3),
                    ("Attribution 4.0 International License, which permits use, sharing,", 3),
                    ("adaptation, distribution and reproduction in any medium.", 3),
                    ("The authors declare no competing interests.", 3),
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == "The authors declare no competing interests."


def test_licence_block_continuing_into_the_next_paragraph_is_skipped():
    contents = _contents(
        [
            (
                1,
                "Disclosure and competing interests statement The authors declare no competing"
                " interests.",
                CanonicalSection.COI,
                "model",
                0.99,
                [
                    ("Open Access", 67),
                    (
                        "This article is licensed under a Creative Commons Attribution 4.0"
                        " International License, which permits use, sharing, adaptation,"
                        " distribution and reproduction in any medium or format, as long as you"
                        " give appropriate credit to the original author(s)",
                        67,
                    ),
                    (
                        "and the source, provide a link to the Creative Commons licence, and"
                        " indicate if changes were made.",
                        68,
                    ),
                    (
                        "The images or other third party material in this article are included in"
                        " the article's Creative Commons licence.",
                        68,
                    ),
                    (
                        "Creative Commons Public Domain Dedication waiver applies to the data"
                        " associated with this article.",
                        68,
                    ),
                    ("This waiver removes legal barriers to the re-use of research data.", 68),
                    (
                        "According to standard scholarly practice, it is recommended to provide"
                        " appropriate citation and attribution whenever technically possible.",
                        68,
                    ),
                    ("© The Author(s) 2026", 69),
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement == "The authors declare no competing interests."


@pytest.mark.parametrize(
    "text",
    [
        "Funding: This study was supported by the BMBF (01GL1234).",
        "Funding: The project was supported by the regional programme.",
        "This study was supported by FCT (UIDB/04501/2020).",
        "This research was partly supported by JST CREST.",
        "The trial was supported by grant 01KG2104 to the first author.",
    ],
)
def test_supported_by_with_a_label_grant_id_or_funder_acronym_is_funding(text: str):
    contents = _contents(
        [
            (1, "Introduction", CanonicalSection.INTRODUCTION, "model", 0.9, ["We study things."]),
            (2, "Notes", CanonicalSection.ENDNOTE, "model", 0.9, [text]),
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == text


def test_body_section_under_a_strong_funding_heading_is_not_copied():
    contents = _contents(
        [
            (
                1,
                "Financial support",
                CanonicalSection.RESULTS,
                "heading",
                0.9,
                [
                    "Students who received financial support from parents reported lower stress"
                    " (b = 0.3).",
                    "This effect was larger for first-generation students.",
                    "Table 3 shows the full model.",
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement is None


def test_methods_typed_bmc_data_section_under_a_strong_heading_is_still_copied():
    contents = _contents(
        [
            (
                1,
                "Availability of data and materials",
                CanonicalSection.METHODS,
                "exact_alias",
                1.0,
                ["Not applicable."],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.data_availability == "Not applicable."


def test_endnote_under_a_strong_funding_heading_is_still_copied():
    contents = _contents(
        [
            (
                1,
                "Financial support",
                CanonicalSection.ENDNOTE,
                "model",
                0.9,
                ["The study received no specific grant from any funding agency."],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == (
        "The study received no specific grant from any funding agency."
    )


def test_thanks_sentence_naming_funding_continues_the_funding_statement():
    rows = [
        "This research was funded by the Swiss National Science Foundation (grant 100014_123).",
        "We also thank the Jacobs Foundation for financial support (grant 2018-1234).",
    ]
    contents = _contents([(1, "Funding", CanonicalSection.FUNDING, "exact_alias", 1.0, rows)])

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == " ".join(rows)


def test_thanks_sentence_without_funding_still_ends_the_funding_statement():
    contents = _contents(
        [
            (
                1,
                "Funding",
                CanonicalSection.FUNDING,
                "exact_alias",
                1.0,
                [
                    "This research was funded by the Swiss National Science Foundation.",
                    "We thank our participants for their time.",
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == (
        "This research was funded by the Swiss National Science Foundation."
    )


@pytest.mark.parametrize(
    ("text", "field"),
    [
        (
            "The authors declare that there is no conflict of interest between the authors and"
            " the funding body.",
            "coi_statement",
        ),
        ("The authors are unaware of any conflicts of interest.", "coi_statement"),
        ("This study is free of any conflict of interest.", "coi_statement"),
        ("Written informed consent was collected from all participants.", "ethics_statement"),
        ("Informed consent was taken from the parents of every child.", "ethics_statement"),
    ],
)
def test_declarations_with_less_common_wording_are_captured(text: str, field: str):
    contents = _contents(
        [
            (1, "Introduction", CanonicalSection.INTRODUCTION, "model", 0.9, ["We study things."]),
            (2, "Notes", CanonicalSection.ENDNOTE, "model", 0.9, [text]),
        ]
    )

    metadata = _shadow_values(contents)

    assert getattr(metadata, field) == text


@pytest.mark.parametrize(
    "text",
    [
        "In the literature on conflicts of interest there is no consensus on disclosure rules.",
        "Researchers note that declarations of conflicts of interest between sponsors and"
        " authors vary widely.",
    ],
)
def test_topical_conflict_of_interest_prose_stays_rejected(text: str):
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "model", 0.9, ["We discuss.", text])]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement is None


def test_reference_title_that_opens_with_a_statement_label_is_not_a_statement():
    contents = _contents(
        [
            (
                1,
                "References",
                CanonicalSection.REFERENCES,
                "exact_alias",
                1.0,
                [
                    "1. Smith J, Doe A.",
                    "Conflicts of interest: a hidden threat to science.",
                    "J Ethics. 2019;3:1-9.",
                ],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.coi_statement is None


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (
            [
                (
                    "This article is licensed under a Creative Commons Attribution 4.0"
                    " International License.",
                    7,
                ),
                (
                    "The data that support the findings of this study are openly available in"
                    " OSF at https://osf.io/xyz.",
                    8,
                ),
            ],
            "The data that support the findings of this study are openly available in OSF at"
            " https://osf.io/xyz.",
        ),
        (
            [
                ("© The Author(s) 2024.", 7),
                ("All scripts needed to reproduce the analyses can be downloaded from GitHub.", 7),
            ],
            "All scripts needed to reproduce the analyses can be downloaded from GitHub.",
        ),
        (
            [
                ("Copyright restrictions prevent sharing the raw videos.", 7),
                ("Coded data and scripts can be downloaded from https://osf.io/abc.", 7),
            ],
            "Coded data and scripts can be downloaded from https://osf.io/abc.",
        ),
    ],
)
def test_data_statement_after_a_licence_or_copyright_row_is_kept(rows, expected):
    contents = _contents(
        [(1, "Data availability", CanonicalSection.OPEN_DATA, "heading", 0.9, rows)]
    )

    metadata = _shadow_values(contents)

    assert metadata.data_availability == expected


@pytest.mark.parametrize(
    ("heading", "section_type", "source", "rows", "field"),
    [
        (
            "Financial support",
            CanonicalSection.RESULTS,
            "heading",
            [
                "Parental contributions predicted lower stress (b = 0.3, p < .01).",
                "This effect was larger for first-generation students.",
            ],
            "funding_statement",
        ),
        (
            "Competing interests",
            CanonicalSection.DISCUSSION,
            "model",
            [
                "Stakeholders often disagree about land use.",
                "We discuss how planners mediate such disagreements.",
            ],
            "coi_statement",
        ),
    ],
)
def test_body_section_under_a_strong_heading_without_a_declaration_is_not_copied(
    heading, section_type, source, rows, field
):
    contents = _contents([(1, heading, section_type, source, 0.9, rows)])

    metadata = _shadow_values(contents)

    assert getattr(metadata, field) is None


@pytest.mark.parametrize(
    "row",
    [
        "The datasets used during the current study are available from the corresponding"
        " author on reasonable request.",
        "All data generated or analyzed during this study are included in this published"
        " article and its supplementary information files.",
    ],
)
def test_methods_typed_bmc_data_section_with_a_data_statement_is_copied(row: str):
    contents = _contents(
        [
            (
                1,
                "Availability of data and materials",
                CanonicalSection.METHODS,
                "exact_alias",
                1.0,
                [row],
            )
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.data_availability == row


_ESSAY = "Each interview lasted about an hour and was transcribed verbatim afterwards."


@pytest.mark.parametrize(
    ("heading", "section_type", "rows", "field"),
    [
        (
            "Financial support",
            CanonicalSection.RESULTS,
            [
                "The effect of family income on stress was not significant (p = .21).",
                "Older students reported less stress overall.",
            ],
            "funding_statement",
        ),
        (
            "Financial support",
            CanonicalSection.RESULTS,
            [
                "Parental support predicted lower stress (b = 0.3).",
                "The effect held across cohorts.",
            ],
            "funding_statement",
        ),
        (
            "Competing interests",
            CanonicalSection.DISCUSSION,
            [
                "Stakeholders do not agree about land use.",
                "We discuss how planners mediate such disagreements.",
            ],
            "coi_statement",
        ),
        (
            "Competing interests",
            CanonicalSection.DISCUSSION,
            [
                "Residents reported tensions between farming and tourism.",
                "Planners rarely resolved them.",
            ],
            "coi_statement",
        ),
        (
            "Data collection",
            CanonicalSection.OPEN_DATA,
            [
                ("Students were included if they were enrolled full time.", 1),
                (_ESSAY, 2),
                ("Sessions took place in a quiet room on campus.", 3),
                ("Two researchers coded every transcript independently.", 4),
            ],
            "data_availability",
        ),
        (
            "Moral judgement",
            CanonicalSection.ETHICS,
            [
                ("Social approval shapes moral choices.", 1),
                ("People weigh fairness against loyalty in many settings.", 2),
                ("These weights shift with group membership.", 3),
                ("We return to this tension in the next chapter.", 4),
            ],
            "ethics_statement",
        ),
    ],
)
def test_section_under_a_statement_heading_needs_a_phrase_level_cue(
    heading, section_type, rows, field
):
    contents = _contents([(1, heading, section_type, "model", 0.9, rows)])

    metadata = _shadow_values(contents)

    assert getattr(metadata, field) is None


@pytest.mark.parametrize(
    ("heading", "section_type", "source", "row", "field"),
    [
        (
            "Financial support",
            CanonicalSection.RESULTS,
            "heading",
            "Students without parental funding reported more stress.",
            "funding_statement",
        ),
        (
            "Financial support",
            CanonicalSection.RESULTS,
            "heading",
            "Students receiving Pell grants worked fewer hours.",
            "funding_statement",
        ),
        (
            "Financial support",
            CanonicalSection.DISCUSSION,
            "model",
            "Clubs with corporate sponsors kept more members.",
            "funding_statement",
        ),
        (
            "Competing interests",
            CanonicalSection.RESULTS,
            "heading",
            "Residents consulted planners before every vote.",
            "coi_statement",
        ),
        (
            "Competing interests",
            CanonicalSection.DISCUSSION,
            "heading",
            "Farming and tourism can coexist, and there is no conflict between the two goals.",
            "coi_statement",
        ),
    ],
)
def test_topic_like_strong_heading_over_body_text_is_not_copied(
    heading, section_type, source, row, field
):
    contents = _contents([(1, heading, section_type, source, 0.9, [row])])

    metadata = _shadow_values(contents)

    assert getattr(metadata, field) is None


_DATA_SHARING_RESULTS = [
    ("Most of the coded studies (88%) did not share any data.", 1),
    ("Data were shared in full for 31 studies and in part for 7.", 1),
    ("In 2% of the studies the authors said data were available upon request.", 1),
    ("Most shared data sat in public repositories, mainly OSF and GitHub.", 1),
    ("Code sharing was just as rare as data sharing in the sample.", 2),
    ("For 91% of the studies no code was shared at all.", 2),
    ("Full code was shared for 8% of the studies and partial code for under 1%.", 2),
    ("Data sharing grew slowly over time and reached 27% in the last year coded.", 3),
    ("Code sharing appeared later and reached 20% in the same year.", 3),
    ("Studies that shared data were far more likely to share code as well.", 3),
    ("Of the 42 studies that shared data, 27 also shared their code.", 4),
    ("Only 15 of the 434 studies that did not share data shared any code.", 4),
    ("In this field, one form of transparency tends to come with the others.", 4),
]
_OWN_DATA_STATEMENT = (
    "The codebook, data, and analysis code are available in this OSF repository: "
    "https://osf.io/abcde/."
)


@pytest.mark.parametrize("mode", ["shadow", "active"])
@pytest.mark.parametrize(
    ("heading", "source", "score"),
    [
        ("Data sharing", "exact_alias", 1.0),
        ("Open science practices", "substring_alias", 0.95),
        ("Data and code sharing", "model", 0.9),
    ],
)
def test_meta_science_data_sharing_results_do_not_beat_the_papers_own_statement(
    mode: str, heading: str, source: str, score: float
):
    # bibr#204: a results section on how other studies share data was copied
    # as the paper's data availability statement.
    contents = _contents(
        [
            (
                1,
                "Method",
                CanonicalSection.METHODS,
                "exact_alias",
                1.0,
                [
                    "We coded 476 empirical studies published between 2010 and 2022.",
                    _OWN_DATA_STATEMENT,
                ],
            ),
            (2, heading, CanonicalSection.OPEN_DATA, source, score, _DATA_SHARING_RESULTS),
        ]
    )

    _resolution, metadata = _resolve_apply(contents, mode)

    assert metadata.data_availability == _OWN_DATA_STATEMENT


@pytest.mark.parametrize(
    "text",
    [
        _OWN_DATA_STATEMENT,
        "Materials, data and code are available at https://osf.io/abcde/.",
        "The data, code, and materials are available at https://osf.io/abcde/.",
    ],
)
@pytest.mark.parametrize("mode", ["shadow", "active"])
def test_coordinated_data_subject_declaration_is_recovered(text: str, mode: str):
    contents = _contents([(1, "Method", CanonicalSection.METHODS, "exact_alias", 1.0, [text])])

    _resolution, metadata = _resolve_apply(contents, mode)

    assert metadata.data_availability == text


def test_long_data_availability_section_is_still_copied_in_shadow_mode():
    contents = _contents(
        [
            (
                1,
                "Method",
                CanonicalSection.METHODS,
                "exact_alias",
                1.0,
                [_OWN_DATA_STATEMENT],
            ),
            (
                2,
                "Data availability",
                CanonicalSection.OPEN_DATA,
                "exact_alias",
                1.0,
                _DATA_SHARING_RESULTS,
            ),
        ]
    )

    metadata = _shadow_values(contents)

    assert metadata.data_availability is not None
    assert metadata.data_availability.startswith(_DATA_SHARING_RESULTS[0][0])


def _references_ending_in(*rows: str) -> PaperContents:
    """End matter in one paragraph after the last reference, as Science prints it."""
    return _contents(
        [
            (
                1,
                "References",
                CanonicalSection.REFERENCES,
                "exact_alias",
                1.0,
                [("1. Doe J. A study of outcomes. J Example. 2017;12:1-9.", 1)]
                + [(row, 2) for row in rows],
            )
        ]
    )


def test_statements_in_the_end_matter_after_the_references_are_read_to_their_end():
    funding = (
        "Funding: This work was supported by the Alpine Science Board.",
        "JR is funded by a fellowship of the Coastal Trust.",
    )
    data = (
        "Data, code, and materials availability: All data are available in the main text.",
        "The maps were deposited in the public archive.",
        "The cell lines can be provided by JR.",
        "Requests go to the corresponding author.",
    )
    contents = _references_ending_in(
        "Acknowledgments: We thank the staff.",
        *funding,
        "Author contributions: Writing: JR.",
        "Competing interests: The authors declare that they have no competing interests.",
        *data,
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == " ".join(funding)
    assert metadata.data_availability == " ".join(data)
    assert metadata.coi_statement == (
        "Competing interests: The authors declare that they have no competing interests."
    )


@pytest.mark.parametrize(
    "label",
    [
        "Data and materials availability",
        "Data, materials, and software availability",
        "Data, code, and materials availability",
    ],
)
def test_joined_data_labels_open_a_data_statement(label: str):
    text = f"{label}: All of it is in the main text."
    contents = _contents(
        [(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, [text])]
    )

    assert _shadow_values(contents).data_availability == text


@pytest.mark.parametrize(
    "text",
    [
        "Material availability is a key factor in the choice of a structural system.",
        "Material availability: bamboo of the right size is sold in the rainy season only.",
        "Data and material availability limit the growth of the field.",
    ],
)
def test_the_supply_of_materials_is_no_data_statement(text: str):
    contents = _contents(
        [(1, "Introduction", CanonicalSection.INTRODUCTION, "exact_alias", 1.0, [text])]
    )

    assert _shadow_values(contents).data_availability is None


def test_a_label_for_materials_does_not_hide_the_data_statement_after_it():
    data = "Data and code availability: The reads were deposited in the public archive."
    rows = [("Materials availability: Plasmids can be requested from JR.", 1), (data, 2)]
    contents = _contents([(1, "Discussion", CanonicalSection.DISCUSSION, "exact_alias", 1.0, rows)])

    assert _shadow_values(contents).data_availability == data


def test_the_references_after_a_statement_are_no_part_of_it():
    funding = ("Funding: Supported by the Alpine Science Board.", "JR holds a grant (4217).")
    rows = [
        ("1. Doe J. A study of outcomes. J Example. 2017;12:1-9.", 1),
        *((row, 2) for row in funding),
        ("2. Roe R. A study of sleep. J Example. 2018;13:33-39.", 3),
        ("Conflict of interest: The authors declare none.", 3),
        ("3. Poe E. A study of words. J Example. 2019;14:4-9.", 3),
    ]
    contents = _contents([(1, "References", CanonicalSection.REFERENCES, "exact_alias", 1.0, rows)])

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == " ".join(funding)
    assert metadata.coi_statement == rows[4][0]


@pytest.mark.parametrize(
    "approval",
    [
        "All animal experiments were approved by the Institutional Animal Care and Use Committee.",
        "Ethical clearance was obtained prior to the experiment.",
    ],
)
def test_the_approval_is_found_without_the_text_around_it(approval: str):
    contents = _contents(
        [
            (
                1,
                "Animals",
                CanonicalSection.METHODS,
                "exact_alias",
                1.0,
                [("Mice were kept in groups.", 1), (approval, 1), ("Food was at hand.", 1)],
            )
        ]
    )

    assert _shadow_values(contents).ethics_statement == approval


@pytest.mark.parametrize(
    ("text", "declares"),
    [
        (
            "The survey collected differences in practice standards, licensure, informed consent,"
            " and prescribing rules.",
            False,
        ),
        ("Informed consent was collected from every participant.", True),
        ("After arrival, informed consent and assent were collected from the families.", True),
        ("By law, informed consent and assent were required of every family.", True),
        ("Age, medical history, informed consent, and blood samples were collected.", True),
        ("Each family provided an address, a phone number, informed consent, and assent.", True),
    ],
)
def test_informed_consent_as_one_topic_of_a_list_is_no_declaration(text: str, declares: bool):
    contents = _contents(
        [(1, "Background", CanonicalSection.INTRODUCTION, "exact_alias", 1.0, [text])]
    )

    assert _shadow_values(contents).ethics_statement == (text if declares else None)


def test_labels_printed_in_their_own_column_take_their_answers_in_order():
    rows = [
        "Jane Roe, Department of Surgery, e-mail: jane.roe@example.org",
        "Financial support: Conflict of interest:",
        "This study was supported by the Alpine Science Board (grant No. 4217)",
        "None declared",
    ]
    contents = _contents(
        [(1, "Corresponding Author:", CanonicalSection.ENDNOTE, "exact_alias", 1.0, rows)]
    )

    metadata = _shadow_values(contents)

    assert metadata.funding_statement == rows[2]
    assert metadata.coi_statement == rows[3]


def test_labels_in_a_column_without_an_answer_each_are_not_paired():
    rows = ["Financial support: Conflict of interest:", "None declared"]
    contents = _contents(
        [(1, "Corresponding Author:", CanonicalSection.ENDNOTE, "exact_alias", 1.0, rows)]
    )

    assert _shadow_values(contents).funding_statement != "None declared"


@pytest.mark.parametrize(
    ("disclosure", "kept"),
    [
        ("The funders have played no role in the manuscript.", False),
        ("No funding source had any role in the design.", False),
        ("JR affirms that this manuscript is an honest account.", False),
        ("All authors have read and approved the final version.", False),
        ("JR had full access to all of the data.", False),
        ("A preprint of this article is online.", False),
        ("JR holds stock in Northwind.", True),
        # Unknown wording is not taken for other matter.
        ("JR runs Northwind, which had no role in the study.", True),
        ("The funder pays JR and had a role in the design.", True),
        ("JR runs Northwind and had full access to all of the data.", True),
        ("No funder had a role, but JR is paid by Northwind.", True),
        ("The funders had no role in the design; JR is employed by Northwind.", True),
        ("JR founded the company behind a preprint server.", True),
    ],
)
def test_a_disclosure_of_other_matter_is_no_part_of_the_interests(disclosure: str, kept: bool):
    declared = "The authors declare no conflicts of interest."
    contents = _contents(
        [
            (1, "Disclosure", CanonicalSection.COI, "exact_alias", 1.0, [disclosure]),
            (2, "Conflicts of Interest", CanonicalSection.COI, "exact_alias", 1.0, [declared]),
        ]
    )

    value = _shadow_values(contents).coi_statement

    assert value is not None and declared in value
    assert (disclosure in value) == kept


@pytest.mark.parametrize(
    ("heading", "other_heading", "other_type"),
    [
        ("Disclosure", "Ethics", CanonicalSection.ETHICS),
        ("Disclosure", "Interests of the pupils", CanonicalSection.RESULTS),
        ("Conflicts of Interest", "Ethics", CanonicalSection.ETHICS),
    ],
)
def test_other_matter_stays_where_no_other_section_is_headed_by_interests(
    heading: str, other_heading: str, other_type: CanonicalSection
):
    text = "The funders have played no role in the manuscript."
    contents = _contents(
        [
            (1, heading, CanonicalSection.COI, "exact_alias", 1.0, [text]),
            (2, other_heading, other_type, "exact_alias", 1.0, ["The board met in May."]),
        ]
    )

    assert text in (_shadow_values(contents).coi_statement or "")


def _active_statement(header: str, sentence: str, field: str) -> str | None:
    """The active-mode value for a section typed as a run without a classifier types it."""
    from bibr.extract.integrity_statements import (
        render_integrity_statement,
        resolve_integrity_statements,
    )
    from bibr.structure.section_classifier import _classify_lookup_full

    section_type, score, trusted = _classify_lookup_full(header)
    source = "exact_alias"
    if not trusted:
        section_type, score, source = CanonicalSection.UNKNOWN, 0.0, None
    contents = _contents([(1, header, section_type, source, score, [sentence])])
    resolution = resolve_integrity_statements(contents, mode="active")
    return render_integrity_statement(contents, resolution, field)


@pytest.mark.xfail(
    strict=True,
    reason="#146: in active mode the statement resolver does not know this common wording",
)
@pytest.mark.parametrize(
    ("header", "sentence", "field"),
    [
        (
            "Acknowledgements",
            "No funds, grants, or other support were received.",
            "funding_statement",
        ),
        ("Conflicts of interest", "No competing interests were disclosed.", "coi_statement"),
        (
            "Methods",
            "Country-specific ethics approval was obtained for all sites.",
            "ethics_statement",
        ),
    ],
    ids=["no_support", "none_disclosed", "country_specific"],
)
def test_active_mode_finds_common_statement_wordings(header, sentence, field):
    assert _active_statement(header, sentence, field) == sentence


@pytest.mark.xfail(
    strict=True,
    reason="#146: in active mode the statement resolver does not know this heading",
)
@pytest.mark.parametrize(
    ("header", "sentence", "field"),
    [
        (
            "Declaration of interests",
            "The authors have nothing to disclose.",
            "coi_statement",
        ),
        (
            "Data sharing",
            "Deidentified participant data will be shared upon reasonable request.",
            "data_availability",
        ),
        (
            "Disclosures",
            "Dr. Smith received speaker fees from Example Pharma.",
            "coi_statement",
        ),
    ],
    ids=["declaration_of_interests", "data_sharing", "disclosures"],
)
def test_active_mode_reads_the_statement_under_its_usual_heading(header, sentence, field):
    assert _active_statement(header, sentence, field) == sentence


@pytest.mark.xfail(
    strict=True,
    reason="#146: in active mode the funding statement stops in the middle of a sentence",
)
def test_active_mode_does_not_stop_inside_a_clause():
    funding = "This work was supported by NIH grant R01-12345"
    sentence = f"{funding}, and the authors declare no competing interests."

    value = _active_statement("Acknowledgements", sentence, "funding_statement")

    assert value is not None
    assert value.rstrip(" .,") in {funding, sentence.rstrip(".")}


_APPROVED = "The study was approved by the ethics committee of the University of Riverside."


@pytest.mark.parametrize(
    ("parts", "kept"),
    [
        ([_APPROVED] * 3, [_APPROVED]),
        # The longer part stays, whether it stands behind or in front.
        ([_APPROVED, f"Ethics: {_APPROVED}"], [f"Ethics: {_APPROVED}"]),
        ([f"{_APPROVED} All agreed.", _APPROVED], [f"{_APPROVED} All agreed."]),
        # Capitals and signs make no difference.
        ([_APPROVED, f"* {_APPROVED.upper()[:-1]}"], [_APPROVED]),
        ([_APPROVED, "All agreed.", _APPROVED], [_APPROVED, "All agreed."]),
        # The caption above the statement took it in.
        ([f"Fig. 2. {_APPROVED}", _APPROVED], [_APPROVED]),
        ([_APPROVED, f"Table 2. Ages {_APPROVED}"], [_APPROVED]),
        ([f"Fig. 2. Ethics {_APPROVED}", "All agreed.", _APPROVED], ["All agreed.", _APPROVED]),
        # Two captions: the longer one stays, as elsewhere.
        (
            [f"Fig. 2. {_APPROVED}", f"Fig. 2. {_APPROVED} All agreed."],
            [f"Fig. 2. {_APPROVED} All agreed."],
        ),
        # A statement in a caption only.
        (["Fig. 2. All agreed.", _APPROVED],) * 2,
        # Not the same.
        (["Related interests: none.", "Unrelated interests: none."],) * 2,
        (["Ethics: Not applicable.", "Consent: Not applicable."],) * 2,
        # Within a part nothing is taken out.
        (["Consent to take part. All agreed. Consent to publication. All agreed."],) * 2,
        # A text, not a statement.
        (["All agreed."] * 51,) * 2,
    ],
)
def test_a_statement_holds_each_part_once(parts, kept):
    assert _resolver_module()._without_repeats(parts) == kept


@pytest.mark.parametrize("mode", ["legacy", "shadow", "active"])
def test_a_statement_printed_for_each_study_is_told_once(mode):
    study = ("Ethics approval", CanonicalSection.ETHICS, "exact_alias", 1.0)
    contents = _contents([(1, *study, [_APPROVED]), (2, *study, [_APPROVED])])

    _resolution, metadata = _resolve_apply(contents, mode)

    assert metadata.ethics_statement == f"Ethics approval: {_APPROVED}"
