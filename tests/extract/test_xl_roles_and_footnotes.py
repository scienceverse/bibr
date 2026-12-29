"""Tests for Phase 2.3: XL per-author contribution fallback, labelled FOOTNOTE
contribution evidence, and bounded EQUATION_REPAIR_GLITCHES opt-in contract.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from bibr.config import GlobalSettings, compute_behavior_fingerprint
from bibr.extract.equation_extractor import EquationExtractor
from bibr.extract.field_decisions import FieldCandidate, apply_decision, decide_authors
from bibr.extract.research_integrity import extract_structured_integrity
from bibr.models import ORGANIZATION_ROLE, PaperAuthor, PaperMetadata
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperEquation,
    PaperSection,
    PaperSentence,
)
from bibr.processing_warnings import WarningCode
from bibr.run_mode import standard_settings
from bibr.schemas import ResearchIntegrityLLM


def _contents(sections_spec: list[tuple[int, str, CanonicalSection, list[str]]]) -> PaperContents:
    sections = [PaperSection(section_id=0, header="Root", level=0, parent_section_id=None)]
    sentences: list[PaperSentence] = []
    tid = 1
    for section_id, header, section_type, sents in sections_spec:
        sections.append(
            PaperSection(
                section_id=section_id,
                header=header,
                level=1,
                parent_section_id=0,
                section_type=section_type,
            )
        )
        for text in sents:
            sentences.append(
                PaperSentence(text_id=tid, text=text, section_id=section_id, paragraph_id=tid)
            )
            tid += 1
    return PaperContents(
        sentences=sentences,
        sections=sections,
        tables=[],
        links=[],
        sections_text={},
    )


def _author(
    author_id: int,
    given: str,
    family: str,
    *,
    role: list[str] | None = None,
    affiliation: str = "",
) -> PaperAuthor:
    return PaperAuthor(
        author_id=author_id,
        given=given,
        family=family,
        affiliation=affiliation,
        role=list(role or ()),
    )


# ── 1. Per-Author Coverage Fallback in XL ───────────────────────────────


async def test_xl_partial_local_coverage_runs_bounded_fallback_for_unresolved_authors():
    """When local rules resolve 2 of 8 authors, XL keeps the statement for the
    remaining 6 and merges LLM roles ONLY into unresolved human authors."""
    statement = (
        "AS: Conceptualization, Software. OM: Supervision. "
        "The remaining authors carried out the experiments and analysis."
    )
    contents = _contents(
        [(1, "Author contributions", CanonicalSection.AUTHOR_CONTRIBUTIONS, [statement])]
    )
    authors = [
        _author(1, "Ana", "Silva"),
        _author(2, "Omar", "Morn"),
        _author(3, "Clara", "Berg"),
        _author(4, "David", "Chen"),
        _author(5, "Elena", "Diaz"),
        _author(6, "Farid", "Khan"),
        _author(7, "Grace", "Park"),
        _author(8, "Hugo", "Vega"),
    ]
    metadata = PaperMetadata(doi="", title="T")
    apply_decision(metadata, decide_authors([FieldCandidate("author", "llm", authors)]))

    llm_result = ResearchIntegrityLLM.model_validate(
        {
            "contributions": [
                # Must NOT overwrite or append onto locally resolved authors 0 and 1.
                {"author": "Ana Silva", "roles": ["Methodology", "Validation"]},
                {"author": "Omar Morn", "roles": ["Funding acquisition"]},
                # Multiple entries for the same unresolved author must still merge.
                {"author": "Clara Berg", "roles": ["Investigation"]},
                {"author": "Clara Berg", "roles": ["Formal analysis", "Investigation"]},
                {"author": "David Chen", "roles": ["Investigation"]},
                {"author": "Elena Diaz", "roles": ["Data curation"]},
                {"author": "Farid Khan", "roles": ["Formal analysis"]},
                {"author": "Grace Park", "roles": ["Visualization"]},
                {"author": "Hugo Vega", "roles": ["Writing - review & editing"]},
            ]
        }
    )
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock(return_value=llm_result)

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=True)

    client.extract_research_integrity.assert_awaited_once()
    kwargs = client.extract_research_integrity.await_args.kwargs
    assert kwargs["contributions_text"] == statement
    assert len(kwargs["author_names"]) == 8

    assert metadata.authors[0].role == ["Conceptualization", "Software"]
    assert metadata.authors[1].role == ["Supervision"]
    assert metadata.authors[2].role == ["Investigation", "Formal analysis"]
    assert metadata.authors[3].role == ["Investigation"]
    assert metadata.authors[4].role == ["Data curation"]
    assert metadata.authors[5].role == ["Formal analysis"]
    assert metadata.authors[6].role == ["Visualization"]
    assert metadata.authors[7].role == ["Writing - review & editing"]

    # Receipt transform recorded exactly once (not duplicated by local + LLM).
    receipt = metadata._field_decisions.get("author")
    assert receipt is not None
    assert receipt.selected.transforms == ("contribution_roles",)


async def test_xl_skips_contributions_when_all_human_authors_and_org_are_covered():
    """All human authors resolved locally + organization author -> skip LLM."""
    statement = "AS: Software. OM: Supervision."
    contents = _contents(
        [(1, "Author contributions", CanonicalSection.AUTHOR_CONTRIBUTIONS, [statement])]
    )
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[
            _author(1, "Ana", "Silva"),
            _author(2, "Omar", "Morn"),
            _author(3, "", "The Example Consortium", role=[ORGANIZATION_ROLE]),
        ],
    )
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock()

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=True)

    client.extract_research_integrity.assert_not_awaited()
    assert [a.role for a in metadata.authors] == [
        ["Software"],
        ["Supervision"],
        [ORGANIZATION_ROLE],
    ]


async def test_xl_preserves_native_jats_roles_when_all_authors_covered():
    """When native JATS roles already cover all human authors, XL skips
    contributions even when funding triggers the LLM call."""
    contents = _contents(
        [
            (1, "Author contributions", CanonicalSection.AUTHOR_CONTRIBUTIONS, ["AS: Software."]),
            (2, "Funding", CanonicalSection.FUNDING, ["Funded by NSF."]),
        ]
    )
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[
            _author(1, "Ana", "Silva", role=["Methodology"]),
            _author(2, "", "Consortium", role=[ORGANIZATION_ROLE]),
        ],
    )
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock(
        return_value=ResearchIntegrityLLM.model_validate(
            {
                "funding": [{"funder": "NSF", "award_ids": []}],
                "contributions": [
                    {"author": "Ana Silva", "roles": ["Software"]},
                    {"author": "Consortium", "roles": ["Resources"]},
                ],
            }
        )
    )

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=True)

    assert client.extract_research_integrity.await_args.kwargs["contributions_text"] == ""
    assert metadata.authors[0].role == ["Methodology"]
    assert metadata.authors[1].role == [ORGANIZATION_ROLE]
    assert [f.funder for f in metadata.funding] == ["NSF"]


async def test_xl_partial_native_jats_roles_preserved_while_filling_unresolved():
    """When JATS declared a role for author 0 but left author 1 empty, XL keeps
    author 0's native JATS role and org role untouched and fills only author 1."""
    contents = _contents(
        [
            (
                1,
                "Author contributions",
                CanonicalSection.AUTHOR_CONTRIBUTIONS,
                ["Ana Silva wrote the paper. Omar Morn analyzed the data."],
            )
        ]
    )
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[
            _author(1, "Ana", "Silva", role=["Methodology"]),
            _author(2, "Omar", "Morn"),
            _author(3, "", "Study Group", role=[ORGANIZATION_ROLE]),
        ],
    )
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock(
        return_value=ResearchIntegrityLLM.model_validate(
            {
                "contributions": [
                    {"author": "Ana Silva", "roles": ["Writing - original draft"]},
                    {"author": "Omar Morn", "roles": ["Formal analysis"]},
                    {"author": "Study Group", "roles": ["Resources"]},
                ]
            }
        )
    )

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=True)

    assert metadata.authors[0].role == ["Methodology"]
    assert metadata.authors[1].role == ["Formal analysis"]
    assert metadata.authors[2].role == [ORGANIZATION_ROLE]


async def test_xl_partial_fallback_preserves_surname_ambiguity_against_full_byline():
    """Ambiguous surname from LLM must still be dropped even if one namesake was
    already resolved locally."""
    statement = "Li Wang: Software. The second Wang assisted with data."
    contents = _contents(
        [(1, "Author contributions", CanonicalSection.AUTHOR_CONTRIBUTIONS, [statement])]
    )
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[_author(1, "Li", "Wang"), _author(2, "Wei", "Wang")],
    )
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock(
        return_value=ResearchIntegrityLLM.model_validate(
            {"contributions": [{"author": "Wang", "roles": ["Data curation"]}]}
        )
    )

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=True)

    assert metadata.authors[0].role == ["Software"]
    assert metadata.authors[1].role == []


async def test_xl_organization_author_protected_even_without_contribution_rules():
    contents = _contents(
        [(1, "Author contributions", CanonicalSection.AUTHOR_CONTRIBUTIONS, ["stmt"])]
    )
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[
            _author(1, "", "Consortium", role=[ORGANIZATION_ROLE]),
            _author(2, "Ana", "Silva"),
        ],
    )
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock(
        return_value=ResearchIntegrityLLM.model_validate(
            {
                "contributions": [
                    {"author": "Consortium", "roles": ["Resources"]},
                    {"author": "Ana Silva", "roles": ["Software"]},
                ]
            }
        )
    )

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=False)

    assert metadata.authors[0].role == [ORGANIZATION_ROLE]
    assert metadata.authors[1].role == ["Software"]


async def test_xl_discards_hallucinated_contributions_when_no_statement_exists():
    contents = _contents([(1, "Funding", CanonicalSection.FUNDING, ["Funded by NSF."])])
    metadata = PaperMetadata(doi="", title="T", authors=[_author(1, "Ana", "Silva")])
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock(
        return_value=ResearchIntegrityLLM.model_validate(
            {
                "funding": [{"funder": "NSF", "award_ids": []}],
                "contributions": [{"author": "Ana Silva", "roles": ["Software"]}],
            }
        )
    )

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=True)

    assert client.extract_research_integrity.await_args.kwargs["contributions_text"] == ""
    assert metadata.authors[0].role == []


async def test_xl_preserves_partial_local_roles_when_llm_fallback_fails():
    statement = "AS: Software. The second author handled recruitment."
    contents = _contents(
        [(1, "Author contributions", CanonicalSection.AUTHOR_CONTRIBUTIONS, [statement])]
    )
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[_author(1, "Ana", "Silva"), _author(2, "Omar", "Morn")],
    )
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock(side_effect=RuntimeError("timeout"))

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=True)

    assert metadata.authors[0].role == ["Software"]
    assert metadata.authors[1].role == []
    assert any(
        w.code == WarningCode.RESEARCH_INTEGRITY_LLM_FAILED for w in contents.processing_warnings
    )


# ── 2. Labelled FOOTNOTE Contribution Evidence in XL ────────────────────


async def test_xl_passes_strictly_labelled_footnote_contribution_without_contamination():
    """When contributions sit behind a label inside a FOOTNOTE section alongside
    correspondence, ORCID, and affiliation footnotes, XL sends ONLY the labelled
    contribution statement."""
    contents = _contents(
        [
            (
                1,
                "Footnotes",
                CanonicalSection.FOOTNOTE,
                [
                    "*Corresponding author: Ana Silva (ana.silva@example.edu)",
                    "ORCID: 0000-0001-2345-6789",
                    "1 Department of Psychology, Example University, Utrecht, The Netherlands",
                    "Author contributions: The first author designed the study and the second author analyzed the data.",
                    "E-mail: omar.morn@example.edu",
                    "Competing interests: The authors declare none.",
                ],
            )
        ]
    )
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[_author(1, "Ana", "Silva"), _author(2, "Omar", "Morn")],
    )
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock(
        return_value=ResearchIntegrityLLM.model_validate(
            {
                "contributions": [
                    {"author": "Ana Silva", "roles": ["designed the study"]},
                    {"author": "Omar Morn", "roles": ["analyzed the data"]},
                ]
            }
        )
    )

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=True)

    client.extract_research_integrity.assert_awaited_once()
    sent = client.extract_research_integrity.await_args.kwargs["contributions_text"]
    assert sent == (
        "Author contributions: The first author designed the study and the second author "
        "analyzed the data."
    )
    for forbidden in (
        "Corresponding author",
        "ORCID",
        "Department of Psychology",
        "E-mail",
        "Competing interests",
    ):
        assert forbidden not in sent
    assert metadata.authors[0].role == ["designed the study"]
    assert metadata.authors[1].role == ["analyzed the data"]


async def test_xl_uses_contribution_headed_footnote_section_and_stops_at_correspondence():
    contents = _contents(
        [
            (
                1,
                "Author contributions",
                CanonicalSection.FOOTNOTE,
                [
                    "The first author drafted the manuscript.",
                    "The second author supervised the work.",
                    "Correspondence: ana@example.edu",
                ],
            )
        ]
    )
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[_author(1, "Ana", "Silva"), _author(2, "Omar", "Morn")],
    )
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock(
        return_value=ResearchIntegrityLLM.model_validate(
            {
                "contributions": [
                    {"author": "Ana Silva", "roles": ["drafted the manuscript"]},
                    {"author": "Omar Morn", "roles": ["supervised the work"]},
                ]
            }
        )
    )

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=True)

    sent = client.extract_research_integrity.await_args.kwargs["contributions_text"]
    assert sent == "The first author drafted the manuscript. The second author supervised the work."
    assert "Correspondence" not in sent


async def test_xl_never_concatenates_raw_affiliation_orcid_or_correspondence_footnotes():
    contents = _contents(
        [
            (
                1,
                "Footnotes",
                CanonicalSection.FOOTNOTE,
                [
                    "Department of Biology, North University, Leeds, UK",
                    "https://orcid.org/0000-0002-1825-0097",
                    "Corresponding author: Ana Silva (ana@example.edu)",
                    "*These authors contributed equally to this work.",
                ],
            ),
            (
                2,
                "Author notes",
                CanonicalSection.FOOTNOTE,
                ["Present address: Institute of Health, Oslo, Norway."],
            ),
        ]
    )
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[_author(1, "Ana", "Silva"), _author(2, "Omar", "Morn")],
    )
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock()

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=True)

    client.extract_research_integrity.assert_not_awaited()
    assert [a.role for a in metadata.authors] == [[], []]


async def test_xl_ignores_generic_body_prose_labels_but_recovers_explicit_discussion_tail():
    # Body prose opening with "Conceptualization:" or "Contributors." must not trigger LLM.
    body_only = _contents(
        [
            (
                1,
                "Methods",
                CanonicalSection.METHODS,
                ["Conceptualization: In this framework we define trust operationally."],
            ),
            (
                2,
                "Introduction",
                CanonicalSection.INTRODUCTION,
                ["Contributors. Multiple environmental factors shape the outcome."],
            ),
        ]
    )
    metadata = PaperMetadata(doi="", title="T", authors=[_author(1, "Ana", "Silva")])
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock()
    await extract_structured_integrity(body_only, metadata, client, "h", contribution_rules=True)
    client.extract_research_integrity.assert_not_awaited()

    # An explicit "Author contributions:" label at the tail of Discussion IS recovered.
    with_explicit = _contents(
        [
            (
                1,
                "Discussion",
                CanonicalSection.DISCUSSION,
                [
                    "Our results support the hypothesis.",
                    "Author contributions: The first author designed the study.",
                    "Acknowledgments: We thank our colleagues.",
                ],
            )
        ]
    )
    client2 = AsyncMock()
    client2.extract_research_integrity = AsyncMock(
        return_value=ResearchIntegrityLLM.model_validate(
            {"contributions": [{"author": "Ana Silva", "roles": ["designed the study"]}]}
        )
    )
    await extract_structured_integrity(
        with_explicit, metadata, client2, "h", contribution_rules=True
    )
    assert (
        client2.extract_research_integrity.await_args.kwargs["contributions_text"]
        == "Author contributions: The first author designed the study."
    )
    assert metadata.authors[0].role == ["designed the study"]


async def test_xl_partial_local_and_llm_fallback_from_labelled_footnote():
    contents = _contents(
        [
            (
                1,
                "Footnotes",
                CanonicalSection.FOOTNOTE,
                [
                    "Corresponding author: ana@example.edu",
                    "Author contributions: AS designed the study. The second author collected the data.",
                    "ORCID: 0000-0001-2345-6789",
                ],
            )
        ]
    )
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[_author(1, "Ana", "Silva"), _author(2, "Omar", "Morn")],
    )
    client = AsyncMock()
    client.extract_research_integrity = AsyncMock(
        return_value=ResearchIntegrityLLM.model_validate(
            {
                "contributions": [
                    {"author": "Ana Silva", "roles": ["Supervision"]},
                    {"author": "Omar Morn", "roles": ["collected the data"]},
                ]
            }
        )
    )

    await extract_structured_integrity(contents, metadata, client, "h", contribution_rules=True)

    # Local rule role for AS preserved; LLM fills unresolved OM from the labelled footnote.
    assert metadata.authors[0].role == ["designed the study"]
    assert metadata.authors[1].role == ["collected the data"]
    sent = client.extract_research_integrity.await_args.kwargs["contributions_text"]
    assert "Corresponding author" not in sent
    assert "ORCID" not in sent


# ── 3. Bounded EQUATION_REPAIR_GLITCHES Contract in XL ──────────────────


def test_equation_repair_glitches_xl_default_opt_in_and_fingerprint(monkeypatch):
    monkeypatch.delenv("EQUATION_REPAIR_GLITCHES", raising=False)
    xl_default = GlobalSettings()
    assert xl_default.EQUATION_REPAIR_GLITCHES is False
    assert standard_settings(xl_default).EQUATION_REPAIR_GLITCHES is True

    monkeypatch.setenv("EQUATION_REPAIR_GLITCHES", "true")
    xl_opt_in = GlobalSettings()
    assert xl_opt_in.EQUATION_REPAIR_GLITCHES is True
    assert compute_behavior_fingerprint(xl_default) != compute_behavior_fingerprint(xl_opt_in)


@pytest.mark.parametrize(
    ("text", "is_display"),
    [
        ("$$t(28) = 3.42, p < .001$$", False),
        ("The rate was $p = 1.57 \\times 10^{-5}$ in both arms.", False),
        ("A chi-square test ($\\chi^2(1) = 3.84, p = .05$) held.", False),
        ("Results showed $F(1, 208) = 5.01, p = .026$ and $d = 0.45$.", False),
        ("x^2 + y^2 = 1", True),
        ("\\beta_0 + \\beta_1 x = y", True),
    ],
)
def test_equation_repair_glitches_opt_in_does_not_corrupt_vlm_latex_outputs(text, is_display):
    sections = [
        PaperSection(
            section_id=1,
            header="Results",
            level=1,
            parent_section_id=None,
            section_type=CanonicalSection.RESULTS,
        )
    ]
    sentence = PaperSentence(
        text_id=1, text=text, section_id=1, paragraph_id=1, is_display_formula=is_display
    )
    plain = EquationExtractor().extract_from_sentences([sentence], sections, repair_glitches=False)
    repaired = EquationExtractor().extract_from_sentences(
        [sentence], sections, repair_glitches=True
    )
    assert [(e.grp_id, e.lhs, e.df, e.comp, e.rhs) for e in repaired] == [
        (e.grp_id, e.lhs, e.df, e.comp, e.rhs) for e in plain
    ]


async def test_equation_repair_glitches_false_prevents_xl_llm_fallback_starvation():
    """Documents why EQUATION_REPAIR_GLITCHES stays False by default in XL:
    a partial glitch repair on a dropped threshold comparator ('p .05') extracts
    F alone, marking text_id extracted and preventing the LLM fallback from
    recovering the p-value."""
    sections = [
        PaperSection(
            section_id=1,
            header="Results",
            level=1,
            parent_section_id=None,
            section_type=CanonicalSection.RESULTS,
        )
    ]
    sentence = PaperSentence(
        text_id=1,
        text="The model fit (F (1, 208) 16.23, p .05) in the sample.",
        section_id=1,
        paragraph_id=1,
    )
    llm_client = AsyncMock()
    llm_client.extract_equations = AsyncMock(
        return_value=[
            PaperEquation(text_id=1, grp_id=0, lhs="F", df="1, 208", comp="=", rhs="16.23"),
            PaperEquation(text_id=1, grp_id=0, lhs="p", df="", comp="<", rhs=".05"),
        ]
    )

    # XL default (repair_glitches=False): regex returns [] -> LLM fallback runs and recovers both.
    ex_default = EquationExtractor()
    regex_default = ex_default.extract_from_sentences([sentence], sections, repair_glitches=False)
    assert regex_default == []
    out_default = await ex_default.extract_with_llm_fallback(
        [sentence], sections, llm_client, regex_equations=regex_default
    )
    llm_client.extract_equations.assert_awaited_once()
    assert [(e.lhs, e.comp, e.rhs) for e in out_default] == [
        ("F", "=", "16.23"),
        ("p", "<", ".05"),
    ]

    # Opt-in (repair_glitches=True): regex extracts F alone -> LLM fallback is skipped.
    llm_client.extract_equations.reset_mock()
    ex_opt_in = EquationExtractor()
    regex_repaired = ex_opt_in.extract_from_sentences([sentence], sections, repair_glitches=True)
    out_opt_in = await ex_opt_in.extract_with_llm_fallback(
        [sentence], sections, llm_client, regex_equations=regex_repaired
    )
    llm_client.extract_equations.assert_not_awaited()
    assert [(e.lhs, e.comp, e.rhs) for e in out_opt_in] == [("F", "=", "16.23")]
