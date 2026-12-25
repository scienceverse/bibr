"""Lists of addresses that name the people of each address in brackets behind it.

JAMA's journals and the CDC's print them behind a label, The Lancet's without one. The names and
institutions are made up.
"""

import pandas as pd
import pytest

from bibr.extract.core_metadata import _reconcile_address_list
from bibr.paper import PaperAuthor

_LAKE = "Lake University, York, UK"
_CITY = "City Hospital, Leeds, UK"
_HILL = "Hill College, London, UK"
_JONES, _YANG, _REED = "Nia A. Jones", "Bo Yang", "Jo Reed"


def _linked(names, *rows, before=None) -> list[str]:
    """The addresses that the authors *names* get from rows of (page, text)."""
    authors = [
        PaperAuthor(author_id=n, given=given, family=family, affiliation=affiliation)
        for n, ((given, _, family), affiliation) in enumerate(
            zip((name.rpartition(" ") for name in names), before or [""] * len(names), strict=True)
        )
    ]
    frame = pd.DataFrame(rows, columns=["page_number", "text"])
    _reconcile_address_list(authors, frame)
    return [author.affiliation for author in authors]


@pytest.mark.parametrize(
    ("page", "label", "people"),
    [
        # JAMA: family names at the end of the article, with an initial where two share one.
        (9, "Author Affiliations: ", ("Jones, B. Yang", "J. Yang", "Reed, Jones")),
        # The CDC: initials and family names in a note on page 1.
        (1, "Author affiliations: ", ("N.A. Jones, B. Yang", "J. Yang", "J. Reed, N.A. Jones")),
        (
            9,
            "ARTICLE INFORMATION Author Affiliation: ",
            ("Jones and B. Yang", "Jo Yang", "Reed, Jones"),
        ),
    ],
)
def test_a_labelled_list_names_the_people_of_each_address(page, label, people):
    listed = "; ".join(f"{a} ({p})" for a, p in zip((_LAKE, _CITY, _HILL), people, strict=True))
    rows = [(1, "An example"), (page, f"{label}{listed}.")]
    assert _linked([_JONES, _YANG, "Jo Yang", _REED], *rows) == [
        f"{_LAKE}; {_HILL}",
        _LAKE,
        _CITY,
        _HILL,
    ]


@pytest.mark.parametrize(
    "rows",
    [
        # The column ends within an address, and within the names.
        (f"{_LAKE} (Jones); City", f"Hospital, Leeds, UK (Yang); {_HILL} (Reed)."),
        (f"{_LAKE} (Jones); {_CITY} (B.", f"Yang); {_HILL} (Reed)."),
        (f"{_LAKE} (Jones); {_CITY} (Yang); {_HILL} (J.", "Reed)."),
        # A running foot stands in between.
        (f"{_LAKE} (Jones); {_CITY} (Yang);", "JAMA. 2026;336(4)", f"{_HILL} (Reed)."),
        # One address per line; the list ends with its full stop.
        (f"{_LAKE} (Jones)", f"{_CITY} (Yang)", f"{_HILL} (Reed).", f"{_LAKE} (Reed)"),
    ],
)
def test_a_labelled_list_goes_on_in_the_next_column(rows):
    first, *others = rows
    rows = [(9, f"Author Affiliations: {first}"), *((9, text) for text in others)]
    assert _linked([_JONES, _YANG, _REED], *rows) == [_LAKE, _CITY, _HILL]


def test_a_list_without_a_label_is_read_with_titles_and_degrees():
    # Between its parts the page has other text, and the summary has brackets of its own.
    rows = [
        (1, "Nia A Jones, Bo Yang, Jo Reed"),
        (1, f"{_LAKE} (Prof N A Jones PhD, B Yang MBBS MPH); INSERM (U1018),"),
        (1, "Findings In 40 hospitals (12 countries), 300 adults took part (mean age 61 years)."),
        (2, f"Paris, France (B Yang MBBS MPH); {_HILL} (J Reed MD, FRCPsych)"),
    ]
    assert _linked([_JONES, _YANG, _REED], *rows) == [
        _LAKE,
        f"{_LAKE}; INSERM (U1018), Paris, France",
        _HILL,
    ]


def test_degrees_behind_commas_are_no_names():
    text = f"{_LAKE} (N A Jones, PhD, MPH, B Yang, MD, MSc, FRCPsych); {_HILL} (J Reed, MD, PhD)"
    assert _linked([_JONES, _YANG, _REED], (1, text)) == [_LAKE, _LAKE, _HILL]


def test_an_address_with_text_of_the_summary_in_it_goes_to_nobody():
    # The layout model can read the narrow column of the list and the summary as one block.
    text = (
        f"{_LAKE} (N A Jones PhD); City Background Losses are large (lost work), and Hospital, "
        "Leeds, UK (B Yang MD). Methods We asked adults (aged 18 years). We used one form "
        f"(REDCap). All answers count (n=300). {_HILL} (J Reed MD)"
    )
    assert _linked([_JONES, _YANG, _REED], (1, text)) == [_LAKE, "", _HILL]


def test_a_byline_in_front_of_the_first_address_is_no_part_of_it():
    text = (
        f"Nia A. Jones, Bo Yang* and Jo Reed {_LAKE} (N A Jones PhD, B Yang MD); {_HILL} (J Reed)"
    )
    assert _linked([_JONES, _YANG, _REED], (1, text)) == [_LAKE, _LAKE, _HILL]


@pytest.mark.parametrize(
    ("names", "people"),
    [
        (["Hyun-Young Park", "Hye Yun Park"], ("H.-Y. Park", "H. Y. Park")),
        (["Mia D. Nichols", "Bo Yang"], ("M.D. Nichols", "B. Yang")),  # no doctor "Nichols"
        (["Nia Jones", "Nia A. Jones"], ("N. Jones", "N.A. Jones")),
        (["Jo Yang", "Jon Yang"], ("Jo Yang", "Jon Yang")),
    ],
)
def test_names_that_are_easily_confused(names, people):
    text = f"Author affiliations: {_LAKE} ({people[0]}); {_CITY} ({people[1]})"
    assert _linked(names, (1, text)) == [_LAKE, _CITY]


def test_a_name_that_fits_two_authors_or_none_gets_no_address():
    text = f"Author Affiliations: {_LAKE} (Jones, Reed); {_CITY} (Yang, Jones)."
    assert _linked([_JONES, _REED, "Bo Yang", "Jo Yang"], (9, text)) == [
        f"{_LAKE}; {_CITY}",
        _LAKE,
        "",
        "",
    ]


@pytest.mark.parametrize(
    "text",
    [
        # Family names without a label: nothing says what the list is.
        f"{_LAKE} (Jones); {_CITY} (Yang); {_HILL} (Reed)",
        # One link is no list, and neither is one of a study group.
        f"Author Affiliations: {_LAKE} (Jones).",
        f"Author Affiliations: {_LAKE} (Jones, Moss, Kell); {_CITY} (Yang, Till, Roth).",
        # Who did what, and prose.
        "Study design, data collection (N Jones, B Yang); analysis, writing (J Reed, N Jones)",
        f"The samples were read at {_LAKE} (N Jones); all others were read at {_CITY} (B Yang).",
    ],
)
def test_other_texts_with_names_in_brackets_are_no_list(text):
    assert _linked([_JONES, _YANG, _REED], (1, text)) == ["", "", ""]


def test_a_link_or_two_among_many_authors_are_no_list():
    text = f"Affiliations: {_LAKE} (Jones); {_CITY} (Yang)."
    assert _linked([_JONES, _YANG, _REED, "Al Kell", "Mo Moss"], (9, text)) == [""] * 5
    assert _linked([_JONES, _YANG], (1, f"{_LAKE} (N Jones PhD)")) == ["", ""]


def test_a_list_without_a_label_starts_in_the_front_matter():
    text = f"{_LAKE} (N Jones PhD); {_CITY} (B Yang MD); {_HILL} (J Reed MD)"
    rows = [(1, "An example"), (4, text)]
    assert _linked([_JONES, _YANG, _REED], *rows) == ["", "", ""]


@pytest.mark.parametrize(
    ("before", "unlisted"),
    [
        # JAMA prints the address of the corresponding author on page 1: it had gone to everybody.
        ([_LAKE] * 4, ["", ""]),
        # Addresses that differ were read one by one, and say something about the others too.
        ([_LAKE, _CITY, _LAKE, _HILL], [_LAKE, _HILL]),
    ],
)
def test_the_list_outranks_the_addresses_of_page_1(before, unlisted):
    text = f"Author Affiliations: {_LAKE} (Jones); {_CITY} (Yang)."
    got = _linked([_JONES, _YANG, _REED, "Al Kell"], (9, text), before=before)
    assert got == [_LAKE, _CITY, *unlisted]
