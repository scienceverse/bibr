"""Lists of addresses that name the people of each address in brackets behind it.

JAMA's journals and the CDC's print them behind a label, The Lancet's without one. The names and
institutions are made up.
"""

import time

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
        (9, "Affiliations: ", ("Jones, B. Yang", "J. Yang", "Reed, Jones")),
        # The CDC: initials and family names in a note on page 1.
        (1, "Author affiliations: ", ("N.A. Jones, B. Yang", "J. Yang", "J. Reed, N.A. Jones")),
        (
            9,
            "ARTICLE INFORMATION Author Affiliation: ",
            ("Jones and B. Yang", "Jo Yang", "Reed, Jones"),
        ),
        (9, "Authors and Affiliations: ", ("Jones, and B. Yang", "J. Yang", "Reed & Jones")),
        (9, "Author's affiliations: ", ("Jones, B. Yang", "J. Yang", "Reed, Jones")),
        (9, "Authors’ affiliations: ", ("Jones, B. Yang", "J. Yang", "Reed, Jones")),
        # JAMA in older years.
        (9, "Author Affiliations: ", ("Drs Jones and B. Yang", "Dr J. Yang", "Ms Reed, Dr Jones")),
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


def test_a_list_goes_on_on_the_next_page_wherever_its_rows_stand():
    first, second = f"Author Affiliations: {_LAKE} (Jones); City", f"Hospital, Leeds, UK ({_YANG})."
    assert _linked([_JONES, _YANG], (10, second), (9, first)) == [_LAKE, _CITY]


def test_a_list_without_a_label_can_end_with_a_full_stop_and_a_sentence_is_no_list():
    text = f"{_LAKE} (N A Jones PhD, B Yang MD); {_HILL} (J Reed MD)."
    assert _linked([_JONES, _YANG, _REED], (1, text)) == [_LAKE, _LAKE, _HILL]
    text = f"Some of {_LAKE}, saw all films (N Jones, B Yang)."
    assert _linked([_JONES, _YANG, _REED], (1, text)) == [""] * 3


def test_a_labelled_list_ends_with_its_full_stop():
    text = (
        f"Author Affiliations: {_LAKE} (Jones, Yang); {_HILL} (Reed). "
        "Author Contributions: Concept (Jones, Yang); drafting (Reed)."
    )
    assert _linked([_JONES, _YANG, _REED], (9, text)) == [_LAKE, _LAKE, _HILL]


@pytest.mark.parametrize(("others", "last"), [(4, _HILL), (5, "")])
def test_the_next_part_of_a_labelled_list_is_no_more_than_five_rows_away(others, last):
    rows = [
        (9, f"Author Affiliations: {_LAKE} (Jones); {_CITY} (Yang);"),
        *[(9, "JAMA. 2026;336(4)")] * others,
        (9, f"{_HILL} (Reed)."),
    ]
    assert _linked([_JONES, _YANG, _REED], *rows) == [_LAKE, _CITY, last]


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


def test_an_address_can_begin_in_the_last_row_of_a_page():
    rows = [
        (1, "Tides, kelp and sand"),
        (1, f"{_LAKE} (N A Jones PhD, B Yang MD);"),
        (1, "Genetics Unit, City"),
        (2, f"Hospital, Leeds, UK (B Yang MD); {_HILL} (J Reed MD)"),
    ]
    assert _linked([_JONES, _YANG, _REED], *rows) == [
        _LAKE,
        f"{_LAKE}; Genetics Unit, {_CITY}",
        _HILL,
    ]


@pytest.mark.parametrize(
    ("end", "between"),
    [
        (";", ["See Online for appendix"]),
        (";", ["Published Online October 5, 2026"]),
        (";", ["Tides move sand, kelp and more."]),
        (";", ["Tides, kelp and sand", "Methods We asked 40 adults."]),
        ("; City", ["Tides, kelp and sand"]),
    ],
)
def test_other_rows_between_the_parts_of_a_list_are_no_part_of_an_address(end, between):
    rest = _CITY.removeprefix("City ") if end == "; City" else _CITY
    rows = [
        (1, f"{_LAKE} (N A Jones PhD){end}"),
        *((1, text) for text in between),
        (2, f"{rest} (B Yang MD); {_HILL} (J Reed MD)"),
    ]
    assert _linked([_JONES, _YANG, _REED], *rows) == [_LAKE, _CITY, _HILL]


def test_degrees_behind_commas_are_no_names():
    text = f"{_LAKE} (N A Jones, PhD, MPH, B Yang, MD, MSc, FRCPsych); {_HILL} (J Reed, MD, PhD)"
    assert _linked([_JONES, _YANG, _REED], (1, text)) == [_LAKE, _LAKE, _HILL]


def test_an_address_with_text_of_the_summary_in_it_goes_to_nobody():
    # The layout model can read the narrow column of the list and the summary as one block.
    text = (
        f"{_LAKE} (N A Jones PhD); City Background Losses are large (lost work), and Hospital, "
        "Leeds, UK (B Yang MD); Methods We asked adults (aged 18 years). We used one form "
        f"(REDCap). All answers count (n=300). {_HILL} (J Reed MD)"
    )
    assert _linked([_JONES, _YANG, _REED], (1, text)) == [_LAKE, "", _HILL]


@pytest.mark.parametrize(
    "text",
    [
        "Tides: a survey.",
        "Work (lost days),",
        *(f"Tides {verb} strong." for verb in ("is", "are", "was", "were", "has", "have", "had")),
    ],
)
def test_what_marks_other_text_in_an_address(text):
    listed = f"{_LAKE} (N A Jones PhD); {text} {_CITY} (B Yang MD); {_HILL} (J Reed MD)"
    assert _linked([_JONES, _YANG, _REED], (1, listed)) == [_LAKE, "", _HILL]


@pytest.mark.parametrize(
    "hill",
    [
        "Hill College (formerly Hill School), London, UK",
        "Diarrhoeal Disease Research (icddr,b), Dhaka, Bangladesh",
        "Integrative Biodiversity Research (iDiv), Leipzig, Germany",
        # A town with the name of an author.
        "Hill College (HC), Reed, UK",
        "Hill College (London, Reed), UK",
    ],
)
def test_other_brackets_stay_a_part_of_the_address(hill):
    text = f"Author Affiliations: {_LAKE} (N A Jones PhD, B Yang MD); {hill} (J Reed MD)"
    assert _linked([_JONES, _YANG, _REED], (1, text)) == [_LAKE, _LAKE, hill]


def test_an_address_without_a_semicolon_behind_its_people_is_not_read_into_the_next_one():
    """One of its people is no author bibr knows."""
    others = ["Lin Kell", "Oda Silva", "Cy Roe", "Dan Moe"]
    text = (
        f"{_LAKE} (N A Jones PhD, B Yang MD, K Moss MD), {_HILL} (J Reed MD);"
        f" {_CITY} (L Kell MD, O Silva MD, C Roe MD, D Moe MD)"
    )
    assert _linked([_JONES, _YANG, _REED, *others], (1, text)) == ["", "", "", *[_CITY] * 4]


def test_a_list_of_posts_is_no_list_of_addresses():
    text = (
        "Author Affiliations: Professor (Dr Jones); Associate Professor (Dr Yang);"
        " and Statistician (Ms Reed), School of Nursing, East University, Bern."
    )
    school = ["School of Nursing, East University, Bern"] * 3
    assert _linked([_JONES, _YANG, _REED], (1, text), before=school) == school


def test_a_degree_is_no_family_name_of_an_author_when_its_owner_is_none():
    text = f"{_LAKE} (Y Ma PhD); {_CITY} (Y Zhang MA); {_HILL} (J Reed MD)"
    assert _linked(["Yan Ma", _REED], (1, text)) == [_LAKE, _HILL]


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
        # "MA" and "DO" are no family names.
        (["Yan Ma", "Yi Zhang"], ("Y Ma PhD", "Y Zhang MA")),
        (["Yan Z. Ma", "Yi Zhang"], ("Y Z Ma PhD", "Y Zhang MA")),
        (["Tim D. Do", "Tim Doyle"], ("T D DO", "T Doyle DO")),
        (["Mia C. Kell", "Johannes T. Moss"], ("Mia Carla Kell", "J Th Moss")),
        (["Quang Huy Nguyen", "Quoc Hung Nguyen"], ("Quang H. Nguyen", "Quoc H. Nguyen")),
    ],
)
def test_names_that_are_easily_confused(names, people):
    text = f"Author affiliations: {_LAKE} ({people[0]}); {_CITY} ({people[1]})"
    assert _linked(names, (1, text)) == [_LAKE, _CITY]


@pytest.mark.parametrize(
    ("printed", "found"),
    [
        # bibr takes "Souza" for the family name of Bruno Lins de Souza, the journal more words.
        ("de Souza", _LAKE),
        ("Lins de Souza", _LAKE),
        ("Lins De Souza", _LAKE),
        ("Bruno Lins de Souza", _LAKE),
        ("Lins Souza", ""),
        ("ins de Souza", ""),
    ],
)
def test_a_family_name_can_have_more_words_than_bibr_took(printed, found):
    text = f"Author Affiliations: {_LAKE} ({printed}); {_CITY} (Yang); {_HILL} (Reed)."
    assert _linked(["Bruno Lins de Souza", _YANG, _REED], (9, text)) == [found, _CITY, _HILL]


def test_the_end_of_two_names_is_nobody():
    text = f"Author Affiliations: {_LAKE} (de Souza); {_CITY} (Yang); {_HILL} (Reed)."
    names = ["Bruno Lins de Souza", _YANG, _REED, "Ana de Souza"]
    assert _linked(names, (9, text)) == ["", _CITY, _HILL, ""]


@pytest.mark.parametrize(
    ("name", "address"),
    [
        ("Ali", "Aligarh University, Aligarh, India"),
        ("Jo Reed", "Jo Reedham Institute, York"),
        ("Leeds", "Leeds Hospital, Leeds, UK"),
    ],
)
def test_a_name_is_not_cut_out_of_an_address(name, address):
    text = f"Author affiliations: {address} ({name.split()[-1]}); {_CITY} (Yang)"
    assert _linked([name, _YANG], (1, text)) == [address, _CITY]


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
        f"Two raters at {_LAKE}, saw all films (N Jones, B Yang). One of {_CITY}, saw ten (J Reed).",
        "They report these affiliations: Kelp Institute, fees (Jones); Tide Institute (Yang, Reed).",
        # Commas between the groups: where an address begins is not clear.
        f"Author Affiliations: {_LAKE} (Jones), {_CITY} (Yang), and {_HILL} (Reed); {_LAKE} (Yang).",
    ],
)
def test_other_texts_with_names_in_brackets_are_no_list(text):
    assert _linked([_JONES, _YANG, _REED], (1, text)) == ["", "", ""]


def test_a_link_or_two_among_many_authors_are_no_list():
    text = f"Affiliations: {_LAKE} (Jones); {_CITY} (Yang)."
    assert _linked([_JONES, _YANG, _REED, "Al Kell", "Mo Moss"], (9, text)) == [""] * 5
    assert _linked([_JONES, _YANG], (1, f"{_LAKE} (N Jones PhD)")) == ["", ""]


@pytest.mark.parametrize(("page", "found"), [(3, [_LAKE, _CITY, _HILL]), (4, [""] * 3)])
def test_a_list_without_a_label_stands_on_the_first_three_pages(page, found):
    text = f"{_LAKE} (N Jones PhD); {_CITY} (B Yang MD); {_HILL} (J Reed MD)"
    assert _linked([_JONES, _YANG, _REED], (1, "An example"), (page, text)) == found


@pytest.mark.parametrize("words", ["KELP " * 1000, "kelp and " * 1000, "K" * 4000 + "1"])
def test_a_long_bracket_is_read_in_little_time(words):
    text = f"{_LAKE} (N Jones PhD); {_CITY} (B Yang MD); {_HILL} (J Reed MD, {words})"
    started = time.perf_counter()
    assert _linked([_JONES, _YANG, _REED], (1, text))[:2] in ([_LAKE, _CITY], ["", ""])
    assert time.perf_counter() - started < 1.0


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


@pytest.mark.parametrize(
    ("text", "found"),
    [
        (f"Author affiliation: {_LAKE}", _LAKE),
        (f"Author affiliation: {_LAKE} YO1 7HH", f"{_LAKE} YO1 7HH"),
        (f"Author Affiliations: {_LAKE}.", _LAKE),
        # The list can go on in another row.
        (f"Author affiliations: {_LAKE}", ""),
        ("Author affiliation: Lake University, York,", ""),
        (f"Author affiliation: {_LAKE}. Corresponding author: Nia Jones.", ""),
        (f"Author affiliation: {_LAKE}; {_CITY}", ""),
        (f"Author affiliation: {_LAKE} (Reed)", ""),
        (f"Current affiliation: {_LAKE}", ""),
        ("Author Affiliations: The affiliations of Lake University, York, are at the end.", ""),
        ("Author affiliation: Kelp, sand and tides", ""),
    ],
)
def test_one_address_behind_the_label_is_everybodys(text, found):
    assert _linked([_JONES, _YANG], (1, text)) == [found] * 2
    assert _linked([_JONES], (1, text)) == [found]
    # It says nothing new where an address or a whole list was found.
    assert _linked([_JONES, _YANG], (1, text), before=[_HILL, ""]) == [_HILL, ""]
    listed = (9, f"Author Affiliations: {_HILL} (Jones); {_CITY} (Yang).")
    assert _linked([_JONES, _YANG], (1, text), listed) == [_HILL, _CITY]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        # An answer that says more than what could be read of the list.
        (f"{_HILL}; {_CITY}", f"{_HILL}; {_CITY}"),
        # A piece of the list itself, with this address or behind it.
        (f"{_CITY} (Yang); {_HILL} (Reed)", _CITY),
        (f"{_CITY}; {_LAKE} (Jones, Yang", _CITY),
        (_HILL, _CITY),
    ],
)
def test_a_list_takes_nothing_from_an_answer_that_says_more(before, after):
    text = f"Author Affiliations: {_LAKE} (Jones); {_CITY} (Yang)."
    assert _linked([_JONES, _YANG], (9, text), before=[_LAKE, before]) == [_LAKE, after]
