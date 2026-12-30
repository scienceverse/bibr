"""Plain-sentence extraction of ethics, funding, and COI statements."""

from __future__ import annotations

import pytest

from bibr.extract.integrity_statements import (
    apply_integrity_resolution,
    render_integrity_statement,
    resolve_integrity_statements,
)
from bibr.extract.plain_statements import (
    METHOD,
    _ethics_rank,
    _funding_rank,
    _interests_rank,
    add_plain_statements,
    render_plain_statement,
)
from bibr.models import PaperMetadata
from bibr.paper_contents import CanonicalSection, PaperContents, PaperSection, PaperSentence


def _paper(*sections: tuple[str, CanonicalSection, list[str]]) -> PaperContents:
    rows: list[PaperSentence] = []
    secs: list[PaperSection] = []
    tid = 1
    for sid, (header, sec_type, texts) in enumerate(sections, start=1):
        secs.append(
            PaperSection(
                section_id=sid,
                header=header,
                section_type=sec_type,
                level=1,
                parent_section_id=None,
            )
        )
        for pid, text in enumerate(texts, start=1):
            rows.append(
                PaperSentence(
                    text_id=tid,
                    section_id=sid,
                    paragraph_id=pid,
                    text=text,
                    page_number=1,
                )
            )
            tid += 1
    return PaperContents(
        sections=secs,
        sentences=rows,
        tables=[],
        links=[],
        sections_text={
            s.header: "\n".join(texts) for s, (_, _, texts) in zip(secs, sections, strict=True)
        },
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The study was approved by the Institutional Review Board of North University.", 3),
        ("All procedures were cleared by the HREC (ref 2025-11).", 3),
        ("The ethics committee confirmed that human research law does not apply to this study.", 3),
        ("Data were collected after obtaining ethical approval.", 3),
        ("Ethical review was not required for this anonymous survey.", 3),
        ("The study was approved by the University of Norland.", 3),
        ("The Animal Care and Use Committee approved the plan.", 3),
        ("Permission was given by the Committee on Research with Human Participants.", 3),
        ("The Human Subjects Committee waived a review.", 3),
        ("This secondary analysis did not require ethical approval.", 3),
        ("Human subjects approval was obtained from the two universities.", 3),
        ("The survey was judged to be exempt from an evaluation of its ethics.", 3),
        ("The University of Norland approved the ethics of the project.", 3),
        ("The interviews were conducted after written approval by the city.", 3),
        ("Ethics statement: Not applicable.", 2),
        ("Ethical standards disclosure: N/A.", 2),
        ("The study was conducted in accordance with the Declaration of Helsinki.", 2),
        ("All procedures adhered to the APA ethical guidelines.", 2),
        ("We followed the code of professional ethics of the society.", 2),
        ("The authors are in compliance with human studies committees of the hospital.", 2),
        ("All participants provided written informed consent before testing.", 1),
        ("Written parental consent was obtained prior to data collection.", 1),
        ("They completed a consent form.", 1),
        # Non-matches / exclusions:
        ("After giving informed consent, participants read the instructions.", 0),
        ("Participants acknowledged that their consent was given.", 0),
        ("The use of the records was determined by the Institutional Review Board.", 0),
        ("Most parents approved of the ethics committee.", 0),
        ("Ethical principles are the topic of this chapter.", 0),
        ("The study was approved by the authors before submission.", 0),
        ("All authors gave their consent to the submission.", 0),
        ("Participants completed three cognitive tasks in random order.", 0),
    ],
)
def test_ethics_rank(text: str, expected: int) -> None:
    assert _ethics_rank(text) == expected


@pytest.mark.parametrize(
    ("text", "running", "expected"),
    [
        ("This study was funded by the National Science Foundation (grant BCS-123456).", True, 2),
        ("This work was supported in part by NIH grant R01MH123456.", False, 2),
        ("Data collection was funded by the University of Norland.", True, 2),
        ("The project was made possible by the Harbor Foundation.", True, 2),
        ("The project received a grant from the Harbor Foundation.", True, 2),
        ("Support for this research was provided by the University of Norland.", True, 2),
        ("Supported by the Harbor Trust.", False, 2),
        ("K. L. D. was supported by a fellowship of the Harbor Foundation.", False, 2),
        ("Kim Doe received a stipend from the University of Norland.", False, 2),
        ("We thank the Harbor Council for its support.", False, 2),
        ("Funding: ERC Starting Grant 948123.", False, 2),
        ("Funding information National Harbor Fund.", False, 2),
        ("The authors acknowledge the Harbor Foundation for funding.", False, 2),
        ("We are grateful to the University of Norland for financial support.", False, 2),
        ("Funding: None.", False, 1),
        ("Sources of support: Nil", False, 1),
        ("Financial support and sponsorship: Nil.", False, 1),
        ("The authors received no specific funding for this work.", False, 1),
        ("The authors did not receive any specific grant for this work.", False, 1),
        ("This study was not funded.", True, 1),
        ("This research was unfunded.", True, 1),
        ("This work was carried out without financial support.", True, 1),
        ("No external funding was received.", False, 1),
        ("There was no funding for the survey.", False, 1),
        ("We acknowledge financial support from the Swiss National Science Foundation.", False, 2),
        # Running text suppresses author-subject grants ("We received ..."):
        ("We acknowledge financial support from the Swiss National Science Foundation.", True, 0),
        # Personal disclosures / conflicts are excluded from funding:
        ("J.D. received speaker fees and honoraria from Acme Pharma.", False, 0),
        ("Kim Doe received a grant and consulting fees from the Harbor Foundation.", False, 0),
        # A prize, a life that is told, thanks for something else:
        ("Kim Doe was awarded the Harbor Award of the Academy.", False, 0),
        ("She received a fellowship from the Harbor Foundation.", False, 0),
        ("We thank the Harbor Council for the rooms.", False, 0),
        ("This paper analyzes public survey responses from 2024.", False, 0),
        ("These studies were funded by the National Science Foundation.", True, 0),
    ],
)
def test_funding_rank(text: str, running: bool, expected: int) -> None:
    assert _funding_rank(text, running=running) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The authors declare no competing financial interests.", 1),
        ("We have no conflicts of interest to disclose.", 1),
        ("The authors have nothing to declare.", 1),
        ("There are no potential conflicts of interest.", 1),
        ("No competing interests were reported.", 1),
        ("The authors report no commercial conflicts.", 1),
        ("The author has no conflicts to disclose.", 1),
        ("The remaining authors declare no conflicts of interest.", 0),
        ("Participants showed strong interest in the task.", 0),
    ],
)
def test_interests_rank(text: str, expected: int) -> None:
    assert _interests_rank(text) == expected


def test_add_plain_statements_recovers_missing_statements_and_keeps_adjacent_rows() -> None:
    contents = _paper(
        (
            "Methods",
            CanonicalSection.METHODS,
            [
                "Two hundred adults took part online.",
                "The study was approved by the University of Lake.",
                "All volunteers signed a digital consent form.",
                "We have no conflicts of interest to declare.",  # ignored in Methods (running)
            ],
        ),
        (
            "Author Note",
            CanonicalSection.ACKNOWLEDGMENT,
            [
                "This research was supported by the DFG (grant 456789).",
                "The authors declare no conflicts of interest.",
            ],
        ),
    )
    resolution = resolve_integrity_statements(contents, mode="active")
    assert render_integrity_statement(contents, resolution, "ethics_statement") is None
    enriched = add_plain_statements(contents, resolution)
    meta = PaperMetadata(doi="10.1234/test", title="Test")
    apply_integrity_resolution(contents, meta, enriched)

    assert meta.ethics_statement == (
        "The study was approved by the University of Lake. "
        "All volunteers signed a digital consent form."
    )
    assert meta.funding_statement == "This research was supported by the DFG (grant 456789)."
    assert meta.coi_statement == "The authors declare no conflicts of interest."
    assert any(c.method == METHOD for c in enriched.candidates)


def test_add_plain_statements_prefers_higher_ranked_ethics_and_skips_references() -> None:
    contents = _paper(
        (
            "Methods",
            CanonicalSection.METHODS,
            [
                "All volunteers signed a digital consent form before starting.",
                "Participants then completed a 20-minute memory task.",
                "The study was approved by the University of Harbor.",
            ],
        ),
        (
            "References",
            CanonicalSection.REFERENCES,
            [
                "Doe, J. (2022). Funding: NIH grant R01MH999999. Journal of Tests, 10:1-5.",
            ],
        ),
    )
    resolution = resolve_integrity_statements(contents, mode="active")
    assert render_integrity_statement(contents, resolution, "ethics_statement") is None
    enriched = add_plain_statements(contents, resolution)

    # Higher-ranked board/university approval (rank 3) wins over earlier consent (rank 1).
    ethics = render_integrity_statement(contents, enriched, "ethics_statement")
    assert ethics == "The study was approved by the University of Harbor."
    assert render_integrity_statement(contents, enriched, "funding_statement") is None


def test_add_plain_statements_does_not_override_existing_resolved_statement() -> None:
    contents = _paper(
        (
            "Funding",
            CanonicalSection.FUNDING,
            ["This study was funded by Wellcome Trust grant 221100."],
        ),
        (
            "Author Note",
            CanonicalSection.ACKNOWLEDGMENT,
            ["Funding: None."],
        ),
    )
    resolution = resolve_integrity_statements(contents, mode="active")
    before = render_integrity_statement(contents, resolution, "funding_statement")
    assert before and "Wellcome Trust" in before

    enriched = add_plain_statements(contents, resolution)
    assert render_integrity_statement(contents, enriched, "funding_statement") == before


def test_render_plain_statement_trims_unrelated_footnote_sentences() -> None:
    row = (
        "Correspondence to Jane Doe, Room 302. "
        "This study was funded by NSF grant 1928374. "
        "We thank Alex Roe for feedback."
    )
    rendered = render_plain_statement("funding_statement", [row], CanonicalSection.ACKNOWLEDGMENT)
    assert rendered == "This study was funded by NSF grant 1928374."


@pytest.mark.parametrize(
    "section_type",
    [CanonicalSection.INTRODUCTION, CanonicalSection.RESULTS, CanonicalSection.DISCUSSION],
)
@pytest.mark.parametrize(
    "sentence",
    [
        "Previous studies were approved by the ethics committee of North University.",
        "The trial of Doe et al. was approved by the ethics committee of North University.",
    ],
)
def test_approval_of_others_studies_is_ignored_in_intro_results_and_discussion(
    section_type: CanonicalSection, sentence: str
) -> None:
    contents = _paper((section_type.value.title(), section_type, [sentence]))
    resolution = resolve_integrity_statements(contents, mode="active")
    enriched = add_plain_statements(contents, resolution)
    assert render_integrity_statement(contents, enriched, "ethics_statement") is None


@pytest.mark.parametrize(
    "section_type",
    [CanonicalSection.INTRODUCTION, CanonicalSection.RESULTS, CanonicalSection.DISCUSSION],
)
@pytest.mark.parametrize(
    "sentence",
    [
        "All procedures were approved by the Institutional Review Board of North University.",
        "All participants gave written informed consent before the experiment.",
        "These studies were approved by the ethics committee of North University.",
    ],
)
def test_own_approval_counts_in_intro_results_and_discussion(
    section_type: CanonicalSection, sentence: str
) -> None:
    contents = _paper((section_type.value.title(), section_type, [sentence]))
    resolution = resolve_integrity_statements(contents, mode="active")
    enriched = add_plain_statements(contents, resolution)
    assert render_integrity_statement(contents, enriched, "ethics_statement") == sentence


def test_reference_entry_with_bracketed_year_is_skipped() -> None:
    contents = _paper(
        (
            "References",
            CanonicalSection.REFERENCES,
            ["Doe, J. [2010]. Funding: NIH grant R01MH999999. Journal of Tests."],
        ),
    )
    resolution = resolve_integrity_statements(contents, mode="active")
    enriched = add_plain_statements(contents, resolution)
    assert render_integrity_statement(contents, enriched, "funding_statement") is None
