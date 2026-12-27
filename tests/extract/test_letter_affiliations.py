"""Verify that lettered address lists belong to the extracted byline."""

import pandas as pd
import pytest

from bibr.extract.letter_affiliations import reconcile_letter_byline
from bibr.paper import PaperAuthor


def _authors():
    return [
        PaperAuthor(
            author_id=1, given="Lena", family="Silva", affiliation="", email="l@example.org"
        ),
        PaperAuthor(author_id=2, given="Omar", family="Morn", affiliation=""),
    ]


def _frame(byline, *addresses):
    return pd.DataFrame(
        [(1, byline), *addresses],
        columns=["page_number", "text"],
    )


def test_complete_lettered_block_restores_clipped_names_across_a_page_break():
    frame = _frame(
        "Lena Silvaa,b,*,d , Omar Mornb,d , Ana Rosa Reedc",
        (1, "aDepartment of Biology, West University, York"),
        (1, "bEast University, York"),
        (1, "dThese authors contributed equally."),
        (1, "Lena Silva contributed substantially, coordinating the survey."),
        (2, "cCity Hospital, London"),
    )
    authors = reconcile_letter_byline(_authors(), frame, 1)
    assert [(a.author_id, a.given, a.family) for a in authors] == [
        (1, "Lena", "Silva"),
        (2, "Omar", "Morn"),
        (3, "Ana Rosa", "Reed"),
    ]
    assert authors[0].email == "l@example.org"
    assert [a.affiliation for a in authors] == [
        "Department of Biology, West University, York; East University, York",
        "East University, York",
        "City Hospital, London",
    ]


def test_late_label_resolves_glued_letters_and_ignores_numeric_notes():
    frame = _frame(
        "Lena Silvaa,1, and Omar Morna,b",
        (7, "Author affiliations: a West University, York; and b City Hospital, Leeds"),
    )
    original = _authors()
    original[0].family = "Silvaa"
    original[1].family = "Morna"
    resolved = reconcile_letter_byline(original, frame, 1)
    assert [(a.family, a.affiliation) for a in resolved] == [
        ("Silva", "West University, York"),
        ("Morn", "West University, York; City Hospital, Leeds"),
    ]
    assert original[0].family == "Silvaa"


def test_the_orcid_icon_of_the_byline_is_no_part_of_a_mark():
    # PNAS prints "iD" in a green disc behind the marks of each author.
    frame = _frame(
        "Lena Silvaa,b,1 ID , and Omar Mornb iD",
        (6, "Author affiliations: aWest University, York; and bState College, Boise ID, USA"),
    )
    assert [(a.family, a.affiliation) for a in reconcile_letter_byline(_authors(), frame, 1)] == [
        ("Silva", "West University, York; State College, Boise ID, USA"),
        ("Morn", "State College, Boise ID, USA"),
    ]


def test_an_address_without_a_word_for_an_institution_counts_when_it_ends_in_a_country():
    frame = _frame(
        "Lena Silvaa,b,1, and Omar Mornb",
        (
            6,
            "Author affiliations: aWest University, York; and bScience Hub Vienna, Vienna, Austria",
        ),
    )
    assert [a.affiliation for a in reconcile_letter_byline(_authors(), frame, 1)] == [
        "West University, York; Science Hub Vienna, Vienna, Austria",
        "Science Hub Vienna, Vienna, Austria",
    ]
    frame.loc[1, "text"] = "Author affiliations: aWest University, York; and bScience Hub, Vienna"
    assert not reconcile_letter_byline(_authors(), frame, 1)


def test_entirely_glued_markers_need_independent_confirmation_of_every_name():
    frame = _frame(
        "Lena Silvaa,*, Omar Mornb",
        (1, "a West University, York b East College, Leeds"),
        (1, "Omar Morn: writing and editing. Lena Silva: data analysis."),
    )
    assert [a.affiliation for a in reconcile_letter_byline(_authors(), frame, 1)] == [
        "West University, York",
        "East College, Leeds",
    ]
    frame.loc[2, "text"] = "Omar Morn: writing and editing."
    assert not reconcile_letter_byline(_authors(), frame, 1)


@pytest.mark.parametrize(
    "byline",
    [
        "Lena Silva, Omar Morn b",
        "Lena Silva a, Omar Morn b, Ana Mora",
    ],
)
def test_a_label_does_not_make_an_unmarked_surname_into_an_affiliation_key(byline):
    frame = _frame(
        byline,
        (3, "Author affiliations: a West University, York; and b City Hospital, Leeds"),
    )
    authors = _authors()
    assert not reconcile_letter_byline(authors, frame, 1)
    assert [a.family for a in authors] == ["Silva", "Morn"]


@pytest.mark.parametrize(
    ("byline", "definitions"),
    [
        ("Lena Silvaa, Omar Mornb", "a West University, York b East University, Leeds"),
        ("Lena Silva, Omar Morn b", "a West University, York b East University, Leeds"),
        ("Lena Silva a, Bo Stone b", "a West University, York b East University, Leeds"),
        ("Lena Silva a, Omar Morn b", "a West University, York"),
        ("Lena Silva a, Omar Morn b", "b East University, Leeds a West University, York"),
        ("Lena Silva a, Omar Morn b", "a West University, York b Some results, shown here"),
        ("Lena Silva a, Omar Morn b", "a West University, York a East University, Leeds"),
        (
            "Lena Silva a, Omar Morn b",
            "a West University, York b College, Leeds c University, Bath",
        ),
        ("Lena Silva a, Omar Morn b,d", "a West University, York b East University, Leeds"),
    ],
)
def test_no_guessing_from_unverified_names_or_definitions(byline, definitions):
    assert not reconcile_letter_byline(_authors(), _frame(byline, (1, definitions)), 1)


def test_an_existing_link_must_agree():
    authors = _authors()
    authors[0].affiliation = "Another College, London"
    frame = _frame(
        "Lena Silva a, Omar Morn b",
        (2, "a West University, York b East University, Leeds"),
    )
    assert not reconcile_letter_byline(authors, frame, 1)
    authors[0].affiliation = "West University, York"
    assert len(reconcile_letter_byline(authors, frame, 1)) == 2
    authors[0].affiliation = "University, York"
    assert not reconcile_letter_byline(authors, frame, 1)


def test_missing_middle_entries_preserve_contacts_and_links_in_order():
    authors = _authors()
    authors[0].affiliation = "West University, York"
    authors[1].affiliation = "East College, Leeds"
    authors.append(
        PaperAuthor(
            author_id=3,
            given="Mina",
            family="Kaur",
            affiliation="East College, Leeds",
            email="m@example.org",
        )
    )
    frame = _frame(
        "Lena Silva a,b, Omar Morn b, Erin Young a, Mina Kaur b",
        (1, "a West University, York b East College, Leeds"),
    )
    resolved = reconcile_letter_byline(authors, frame, 1)
    assert [(a.author_id, a.family) for a in resolved] == [
        (1, "Silva"),
        (2, "Morn"),
        (3, "Young"),
        (4, "Kaur"),
    ]
    assert resolved[-1].email == "m@example.org"
    assert resolved[-1].affiliation == "East College, Leeds"
    authors[-1].family = "Jones"
    assert not reconcile_letter_byline(authors, frame, 1)


def test_reconciles_inline_dot_without_space_between_letter_affiliations():
    frame = _frame(
        "Nora West a, Jo Reid b",
        (
            1,
            "aDepartment of Pediatrics, Federal University, São Paulo (SP), Brazil."
            "bHospital Central, Belo Horizonte (MG), Brazil.",
        ),
    )
    authors = [
        PaperAuthor(author_id=1, given="Nora", family="West", affiliation=""),
        PaperAuthor(author_id=2, given="Jo", family="Reid", affiliation=""),
    ]

    got = reconcile_letter_byline(authors, frame, 1)

    assert [(a.given, a.family, a.affiliation) for a in got] == [
        ("Nora", "West", "Department of Pediatrics, Federal University, São Paulo (SP), Brazil"),
        ("Jo", "Reid", "Hospital Central, Belo Horizonte (MG), Brazil"),
    ]
