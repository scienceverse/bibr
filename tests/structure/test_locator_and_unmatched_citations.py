"""Tests for numeric locator citations and opt-in unmatched author-year xrefs."""

from __future__ import annotations

import pytest

from bibr.config import GlobalSettings
from bibr.export.json_export import export_paper_to_json
from bibr.export.json_export import validate_export as validate_schema
from bibr.export.validation import _check_dangling_ref
from bibr.input.file import InputFile
from bibr.models import PaperMetadata, PaperReference
from bibr.paper import Paper
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
)
from bibr.structure.citation_linker import detect_bib_xrefs_with_receipt


def _refs(*entries: tuple[int, str, int | None]) -> list[PaperReference]:
    return [
        PaperReference(
            bib_id=bib_id,
            title=f"Study {bib_id}",
            authors=authors,
            year=year,
            container="Journal of Tests",
            volume=str(bib_id),
            first_page="1",
        )
        for bib_id, authors, year in entries
    ]


def _body(*texts: str) -> tuple[list[PaperSentence], list[PaperSection]]:
    sections = [
        PaperSection(
            section_id=1,
            header="Introduction",
            section_type=CanonicalSection.INTRODUCTION,
            level=1,
            parent_section_id=None,
        )
    ]
    sentences = [
        PaperSentence(
            text_id=idx,
            section_id=1,
            paragraph_id=idx,
            text=text,
            page_number=1,
        )
        for idx, text in enumerate(texts, start=1)
    ]
    return sentences, sections


@pytest.mark.parametrize(
    ("sentence", "expected_ids"),
    [
        ("As shown earlier [25, p. 295].", [25]),
        ("As shown earlier [25, pp. 10-12].", [25]),
        ("Согласно данным [25, с. 254].", [25]),
        ("Согласно данным [25, стр. 254–258].", [25]),
        ("Vergleiche hierzu [25, S. 12].", [25]),
        ("See prior derivations [11, p. 295; 12, pp. 10–14].", [11, 12]),
        ("See also [see 25, p. 295, 298].", [25]),
        ("Combined refs [1, 5, p. 12] and [see also 5, p. 10].", [1, 5, 5]),
        ("Details in [11, p. 295; 12].", [11, 12]),
        ("Chapter proof [25, ch. 3] and [12, sec. 2.1].", [25, 12]),
    ],
)
async def test_numeric_bracket_citations_with_page_locators_link_by_default(
    sentence: str, expected_ids: list[int]
) -> None:
    refs = _refs(*[(i, f"Author{i}, A.", 2000 + i) for i in range(1, 31)])
    sentences, sections = _body(sentence)

    xrefs, _receipt = await detect_bib_xrefs_with_receipt(sentences, sections, refs)
    linked = [x.xref_id for x in xrefs if x.xref_type == "bib"]
    assert linked == expected_ids


@pytest.mark.parametrize(
    "sentence",
    [
        "The effect was significant [1, p < 0.05].",
        "The test yielded [2, p = 0.001].",
        "No decimal page [2, p. 0.05].",
        "Out-of-bounds reference [99, p. 12].",
    ],
)
async def test_non_locator_brackets_do_not_link(sentence: str) -> None:
    refs = _refs(*[(i, f"Author{i}, A.", 2000 + i) for i in range(1, 10)])
    sentences, sections = _body(sentence)

    xrefs, _receipt = await detect_bib_xrefs_with_receipt(sentences, sections, refs)
    assert [x.xref_id for x in xrefs if x.xref_type == "bib"] == []


async def test_only_a_gap_in_an_established_bracket_style_is_retained():
    sentences, sections = _body(
        "Earlier studies [1].",
        "Another study [2].",
        "A later report [4].",
        "This agrees with [3].",
        "CI [3] and item [3].",
        "Use x[3] = 2.",
        "Equation [3] and [0, 1].",
        "The range [3–40] and [2019].",
        "A finding [5].",
        "A scale [3] = 1.",
    )
    refs = _refs((1, "Allen, A.", 2018), (2, "Baker, B.", 2017), (4, "Davis, D.", 2020))
    found, _ = await detect_bib_xrefs_with_receipt(
        sentences, sections, refs, emit_unmatched_citations=True
    )
    assert [(x.text_id, x.contents) for x in found if x.xref_id == 0] == [(4, "[3]")]
    for rows, emit in [(sentences[1:], True), (sentences, False)]:
        found, _ = await detect_bib_xrefs_with_receipt(
            rows, sections, refs, emit_unmatched_citations=emit
        )
        assert all(x.xref_id for x in found)


async def test_unmatched_author_year_xrefs_opt_in_and_default_off() -> None:
    assert GlobalSettings().EXPORT_UNMATCHED_CITATIONS is False

    refs = _refs(
        (1, "Alpha, A.", 2018),
        (2, "Beta, B.", 2019),
        (3, "Gamma, G.", 2020),
        (4, "Delta, D.", 2021),
        (5, "Epsilon, E.", 2022),
        # Two identical surname+year entries -> ambiguous_same_surname_year (must NOT emit null)
        (6, "Ambig, A.", 2020),
        (7, "Ambig, B.", 2020),
        # Yearless reference for YearlessAuthor -> must NOT emit null
        (8, "Yearless, Y.", None),
        # Two identical organisation+year entries -> ambiguous_same_surname_year (must NOT emit null)
        (9, "North Valley Council [NVC].", 2025),
        (10, "North Valley Council [NVC].", 2025),
    )
    refs.append(
        PaperReference(
            bib_id=11,
            title="National Energy Transition Blueprint. Energy Planning Unit",
            authors="Energy Planning Unit",
            year=2021,
            container="Policy Series",
            volume="1",
            first_page="1",
        )
    )
    sentences, sections = _body(
        "Prior work established this (Alpha, 2018; Beta, 2019; Gamma, 2020; Delta, 2021).",
        "Epsilon (2022) and Alpha (2018) confirmed the replication alongside Beta (2019).",
        "However, Missingone et al. (2021) and (Missingtwo, 2019) are absent from the bibliography.",
        "Ambiguous (Ambig, 2020), (North Valley Council [NVC], 2025), title-cited (National Energy Transition Blueprint, 2021), and yearless (Yearless, 2019) must not emit nulls.",
        "Citation: Norris and Zhang (2021) An example article.",
        "Ethical approval [Ethical Review (2017) No. 123].",
        "Non-citations like (PISA, 2018), (OECD, 2020), (Table, 2020), (SD=1052.97), Germany (2019), Python (2020), Brexit (2016), and London Olympics (2012) stay out.",
    )

    # Default OFF: zero target_id=null (xref_id=0) rows.
    xrefs_off, _ = await detect_bib_xrefs_with_receipt(sentences, sections, refs, rule_tier3=True)
    assert all(x.xref_id > 0 for x in xrefs_off)

    # Opt-in ON: emits ONLY Missingone (2021) and Missingtwo, 2019.
    xrefs_on, _ = await detect_bib_xrefs_with_receipt(
        sentences, sections, refs, rule_tier3=True, emit_unmatched_citations=True
    )
    linked_off = [(x.text_id, x.xref_id, x.contents) for x in xrefs_off]
    linked_on = [(x.text_id, x.xref_id, x.contents) for x in xrefs_on if x.xref_id > 0]
    assert linked_on == linked_off

    unmatched = [x for x in xrefs_on if x.xref_id == 0]
    assert len(unmatched) == 2
    assert all(x.text_id == 3 and x.xref_type == "bib" for x in unmatched)
    contents_joined = " | ".join(x.contents for x in unmatched)
    assert "Missingone" in contents_joined
    assert "Missingtwo" in contents_joined
    for blocked in (
        "Ambig",
        "Yearless",
        "PISA",
        "OECD",
        "Table",
        "1052",
        "Germany",
        "Python",
        "Brexit",
        "Olympics",
    ):
        assert blocked not in contents_joined

    # Schema v13 JSON export serializes xref_id=0 as target_id=None with zero dangling errors.
    contents = PaperContents(
        sections=sections,
        sentences=sentences,
        tables=[],
        links=[],
        xrefs=xrefs_on,
        sections_text={"Introduction": "\n".join(s.text for s in sentences)},
    )
    paper = Paper(
        input_file=InputFile(
            path="test_unmatched.pdf",
            file_name="test_unmatched.pdf",
            sha256="a" * 64,
        ),
        metadata=PaperMetadata(doi="10.1234/test", title="Test Paper", references=refs),
        contents=contents,
    )
    payload = export_paper_to_json(paper)
    null_bib_xrefs = [
        row for row in payload["xref"] if row["xref_type"] == "bib" and row["target_id"] is None
    ]
    assert len(null_bib_xrefs) == 2
    for row in null_bib_xrefs:
        assert sentences[row["text_id"] - 1].text[row["start"] : row["end"]] == row["contents"]
    assert validate_schema(payload) == []
    assert _check_dangling_ref(payload) == []


async def test_unmatched_author_year_blocked_when_bibliography_incomplete() -> None:
    refs = _refs(
        (1, "Alpha, A.", 2018),
        (2, "Beta, B.", 2019),
        (3, "Gamma, G.", 2020),
        (4, "Delta, D.", 2021),
        (5, "Epsilon, E.", 2022),
    )
    # Only 1 of 4 author-year citations links (25% < 65% gate) -> incomplete bibliography.
    sentences, sections = _body(
        "Alpha (2018) agrees, while Missingone (2019), Missingtwo (2020), and Missingthree (2021) differ."
    )
    xrefs, _ = await detect_bib_xrefs_with_receipt(
        sentences, sections, refs, rule_tier3=True, emit_unmatched_citations=True
    )
    assert [x for x in xrefs if x.xref_id == 0] == []
