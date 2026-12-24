"""The funders and award numbers a fast run reads from a funding statement without an LLM."""

from __future__ import annotations

import pytest

from bibr.extract.funding_rules import parse_funding_statement


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        (
            "Funding: This work was supported by the National Science Foundation (grant no. "
            "BCS-1734304) and the Deutsche Forschungsgemeinschaft (DFG) under grant 431549029.",
            [
                ("National Science Foundation", ["BCS-1734304"]),
                ("Deutsche Forschungsgemeinschaft (DFG)", ["431549029"]),
            ],
        ),
        # The award is printed before its funder, joined by "from".
        (
            "This study was funded by grant R01 MH075750 from the National Institute of Mental "
            "Health.",
            [("National Institute of Mental Health", ["R01 MH075750"])],
        ),
        # An acronym named again later is the same funder; its award joins the first mention.
        (
            "This work was funded by the Medical Research Council (MRC) and the Wellcome Trust. "
            "MRC grant MR/N0137941/1.",
            [("Medical Research Council (MRC)", ["MR/N0137941/1"]), ("Wellcome Trust", [])],
        ),
        # A bracket that names the funder again keeps that second name with it.
        (
            "Funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – "
            "Project-ID 390685813.",
            [("Deutsche Forschungsgemeinschaft (DFG, German Research Foundation)", ["390685813"])],
        ),
        # An award after the acronym inside its bracket belongs to the funder.
        (
            "Supported by a Vidi grant from the Netherlands Organization for Scientific Research "
            "(NWO; grant ID 452-17-002).",
            [("Netherlands Organization for Scientific Research (NWO)", ["452-17-002"])],
        ),
        # Horizon 2020 is the EU's programme, not a funder of its own ...
        (
            "This project has received funding from the European Union's Horizon 2020 research "
            "and innovation programme under grant agreement No 101025041.",
            [("European Union", ["101025041"])],
        ),
        # ... and a council funding "under" it keeps the award.
        (
            "This work was supported by the European Research Council (ERC) under the European "
            "Union's Horizon 2020 research and innovation programme (grant agreement No 817962).",
            [("European Research Council (ERC)", ["817962"])],
        ),
        # A line-break hyphen inside an identifier is closed up.
        (
            "Supported by the Research Council of Norway (grant CMS- CSST-2021-A01).",
            [("Research Council of Norway", ["CMS-CSST-2021-A01"])],
        ),
        # An acronym before its own numbered project is the funder.
        (
            "This work was supported through the USDA-ARS center project 6026-10700-001-000D.",
            [("USDA-ARS", ["6026-10700-001-000D"])],
        ),
        (
            "This work was supported by GSK study identifier: [218585].",
            [("GSK", ["218585"])],
        ),
    ],
)
def test_reads_the_funders_and_their_awards(statement, expected):
    assert parse_funding_statement(statement) == expected


@pytest.mark.parametrize(
    "statement",
    [
        "",
        "NA.",
        "This research received no external funding.",
        "The authors received no specific funding for this work. The funders had no role in "
        "study design, data collection and analysis.",
        "This study was approved by the ethics committee of the University of Example.",
        "This work was supported by HPC resources of the computing project.",
    ],
)
def test_a_statement_that_names_no_funding_gives_none(statement):
    assert parse_funding_statement(statement) == []


def test_an_award_of_a_funder_that_is_not_recognised_goes_to_nobody_else():
    statement = (
        "This work was supported by the Alpine Science Foundation (AB-1204) to R.S. R.A. is "
        "funded by a doctoral fellowship (CD-5678) from the Regió de Muntanya. J.D. is funded by "
        "a Ramón Vidal contract (EF-1213). Grant number: 91011."
    )
    assert parse_funding_statement(statement) == [
        ("Alpine Science Foundation", ["AB-1204", "91011"])
    ]


@pytest.mark.parametrize(
    "sentence",
    [
        "RA was supported by grant CD-5678.",
        "The first author was also supported by the Grant No. CD-5678.",
        "The project (grant number CD-5678) ran from January 2020 to December 2022.",
        "RA received the grant (CD-5678) from the Foundation.",
        "RA was supported by a Specific Research grant (CD-5678).",
        "RA was supported by a Junior Clinical Research Fellowship (CD-5678).",
    ],
)
def test_an_award_in_a_sentence_of_its_own_goes_to_the_funder_named_before(sentence):
    statement = f"This work was supported by the Alpine Science Foundation. {sentence}"
    assert parse_funding_statement(statement, [("Rosa", "Adler")]) == [
        ("Alpine Science Foundation", ["CD-5678"])
    ]


@pytest.mark.parametrize(
    "statement",
    [
        "The CORAL study (NCT01038583) was supported by the Alpine Science Foundation.",
        "The CORAL study (4217) was supported by the Alpine Science Foundation.",
        "Supported by the CORAL study (NCT01038583) and the Alpine Science Foundation.",
    ],
)
def test_the_name_of_a_study_is_no_funder(statement):
    assert [name for name, _ in parse_funding_statement(statement)] == ["Alpine Science Foundation"]


def test_a_name_known_by_two_spellings_always_joins_the_same_funder():
    # Eight pairs, because the order of a set of strings changes from process to process.
    for name, short in (
        ("National Science Foundation", "NSF"),
        ("Medical Research Council", "MRC"),
        ("European Research Council", "ERC"),
        ("Australian Research Council", "ARC"),
        ("Natural Environment Research Council", "NERC"),
        ("Swiss National Science Foundation", "SNSF"),
        ("Austrian Science Fund", "FWF"),
        ("Academy of Medical Sciences", "AMS"),
    ):
        assert parse_funding_statement(
            f"The study was funded by the {short} (grant 1111111). It was also funded by the "
            f"{name} (grant 2222222). The {name} ({short}) also funded it with grant 3333333."
        ) == [(short, ["1111111"]), (name, ["2222222", "3333333"])]


def test_an_authors_initials_are_not_a_funder():
    statement = "JB was supported by a Wellcome Trust fellowship (204841/Z/16/Z)."
    assert parse_funding_statement(statement, [("Jane", "Brown")]) == [
        ("Wellcome Trust", ["204841/Z/16/Z"])
    ]


def test_a_person_the_grant_was_awarded_to_is_not_a_funder():
    statement = (
        "This work was supported by the Swiss National Science Foundation (grant 100014_179134 "
        "awarded to Anna Keller)."
    )
    names = [name for name, _ in parse_funding_statement(statement, [("Anna", "Keller")])]
    assert names == ["Swiss National Science Foundation"]


def test_years_and_call_identifiers_are_not_awards():
    statement = (
        "Funded by the European Commission under call FP7-PEOPLE-2013-ITN in 2014 "
        "(grant agreement No. 607139)."
    )
    assert parse_funding_statement(statement) == [("European Commission", ["607139"])]
