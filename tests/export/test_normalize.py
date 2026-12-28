"""Normalized companions for printed metadata values."""

from __future__ import annotations

import pytest

from bibr.export.normalize import CREDIT_BASE_URI, arxiv_id, credit_roles, iso_date, license_ids


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("2026-01-15", "2026-01-15"),
        ("2026-1-5T10:00:00Z", "2026-01-05"),
        ("2026/01/15", "2026-01-15"),
        ("15 January 2026", "2026-01-15"),
        ("Published: 3rd Feb. 2021", "2021-02-03"),
        ("January 15, 2026", "2026-01-15"),
        ("2026 Jan 15", "2026-01-15"),
        ("2020, May 3", "2020-05-03"),  # APA reference dates
        ("(2020, Jan.)", "2020-01"),
        ("2020, Spring", None),
        ("September 2019", "2019-09"),
        ("2019", "2019"),
        ("Received 2 March 2020; Accepted 9 May 2020; Published online 1 June 2020", "2020-06-01"),
        ("Received 2 March 2020; Accepted 9 May 2020", None),  # two dates, no cue
        ("in press", None),
        ("2026-13-01", None),
        (None, None),
    ],
)
def test_iso_date(printed, expected):
    assert iso_date(printed) == expected


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        # Impossible calendar dates (audit export-11): the day is undetermined
        # but the printed month and year still are, so the value falls back to
        # YYYY-MM instead of shipping a date date.fromisoformat rejects.
        ("2021-02-30", "2021-02"),
        ("31 April 2020", "2020-04"),
        ("February 30, 2021", "2021-02"),
        ("2020-04-31", "2020-04"),
        ("2021-02-29", "2021-02"),  # 2021 is not a leap year
    ],
)
def test_iso_date_impossible_day_falls_back_to_month(printed, expected):
    assert iso_date(printed) == expected


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        # Guard: valid dates — including leap days and month ends — pass
        # through unchanged.
        ("2020-02-29", "2020-02-29"),  # leap day
        ("2020-04-30", "2020-04-30"),
        ("31 January 2020", "2020-01-31"),
        ("29 February 2020", "2020-02-29"),
        ("30 April 2020", "2020-04-30"),
        ("2021-02-28", "2021-02-28"),
        ("15 January 2026", "2026-01-15"),
    ],
)
def test_iso_date_valid_dates_unchanged(printed, expected):
    assert iso_date(printed) == expected


@pytest.mark.parametrize(
    ("printed", "url", "spdx"),
    [
        ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", "CC-BY-4.0"),
        (
            "CC-BY-NC-ND 4.0",
            "https://creativecommons.org/licenses/by-nc-nd/4.0/",
            "CC-BY-NC-ND-4.0",
        ),
        (
            "This article is licensed under a Creative Commons Attribution-NonCommercial 4.0 "
            "International License.",
            "https://creativecommons.org/licenses/by-nc/4.0/",
            "CC-BY-NC-4.0",
        ),
        (
            "Open access under http://creativecommons.org/licenses/by-sa/3.0/.",
            "http://creativecommons.org/licenses/by-sa/3.0/",
            "CC-BY-SA-3.0",
        ),
        ("Released under CC0.", "https://creativecommons.org/publicdomain/zero/1.0/", "CC0-1.0"),
        ("CC BY", None, None),  # version unknown: no SPDX id, no canonical URL
        ("© 2020 The Authors. All rights reserved.", None, None),
        ("See https://example.org/license", "https://example.org/license", None),
        (None, None, None),
    ],
)
def test_license_ids(printed, url, spdx):
    assert license_ids(printed) == (url, spdx)


def test_credit_roles_map_term_names_and_common_phrasings_in_credit_order():
    roles = ["Writing – review & editing", "wrote the manuscript", "Conceptualization", "tea"]
    assert credit_roles(roles) == [
        CREDIT_BASE_URI + "conceptualization/",
        CREDIT_BASE_URI + "writing-original-draft/",
        CREDIT_BASE_URI + "writing-review-editing/",
    ]
    assert credit_roles([]) == []


@pytest.mark.parametrize(
    "role",
    [
        "writing – original draft, review, and editing",
        "original draft and review, editing",
        "writing the original draft, reviewing and editing",
    ],
)
def test_credit_roles_read_both_writing_roles_from_one_phrase(role):
    assert credit_roles([role]) == [
        f"{CREDIT_BASE_URI}writing-original-draft/",
        f"{CREDIT_BASE_URI}writing-review-editing/",
    ]


@pytest.mark.parametrize(
    ("role", "expected_slugs"),
    [
        ("designed the study", ["conceptualization"]),
        ("study design", ["conceptualization"]),
        ("Study concept and design", ["conceptualization"]),
        ("curated data", ["data-curation"]),
        ("data management", ["data-curation"]),
        ("analyzed the data", ["formal-analysis"]),
        ("the data were analysed", ["formal-analysis"]),
        ("Statistical analysis", ["formal-analysis"]),
        ("analysis and interpretation of results", ["formal-analysis"]),
        ("secured funding", ["funding-acquisition"]),
        ("collected the data", ["investigation"]),
        ("data collection", ["investigation"]),
        ("performed experiments", ["investigation"]),
        ("collected the samples", ["investigation"]),
        ("developed the methods", ["methodology"]),
        ("experimental design", ["methodology"]),
        ("Administrative support", ["project-administration"]),
        ("coordinated the project", ["project-administration"]),
        ("contributed reagents", ["resources"]),
        ("provided materials", ["resources"]),
        ("wrote the code", ["software"]),
        ("oversaw the study", ["supervision"]),
        ("validated the results", ["validation"]),
        ("also made the figures", ["visualization"]),
        ("prepared the figures", ["visualization"]),
        ("wrote the paper", ["writing-original-draft"]),
        ("drafted the manuscript", ["writing-original-draft"]),
        ("Drafting of the paper", ["writing-original-draft"]),
        ("manuscript preparation", ["writing-original-draft"]),
        ("The text was drafted", ["writing-original-draft"]),
        ("critically revised", ["writing-review-editing"]),
        ("edited the manuscript", ["writing-review-editing"]),
        ("reviewed the paper", ["writing-review-editing"]),
        ("commented on the draft", ["writing-review-editing"]),
        ("Writing\u2010review", ["writing-review-editing"]),
    ],
)
def test_credit_roles_maps_common_academic_phrases(role, expected_slugs):
    assert credit_roles([role]) == [f"{CREDIT_BASE_URI}{slug}/" for slug in expected_slugs]


@pytest.mark.parametrize(
    "non_role",
    [
        "tea",
        "is the guarantor",
        "obtained ethical approval",
        "approved the final manuscript",
        "read and approved the final version",
        "contributed equally",
        "reviewed the literature",
        "analyzed blood samples",
        "designed a questionnaire",
        "misconception",
    ],
)
def test_credit_roles_does_not_overmatch_ambiguous_or_non_role_phrases(non_role):
    assert credit_roles([non_role]) == []


def test_arxiv_id_from_doi_or_the_page_one_stamp():
    assert arxiv_id("10.48550/arXiv.2101.12345", []) == "2101.12345"
    assert arxiv_id(None, ["arXiv:2101.12345v2 [cs.CL] 3 Feb 2021"]) == "2101.12345"
    # A cited arXiv ID without the category stamp is not the paper's own.
    assert arxiv_id("10.1234/x", ["see arXiv:1706.03762 for details"]) is None
