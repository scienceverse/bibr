"""The parts of a printed affiliation string a fast run reads without an LLM."""

from __future__ import annotations

import pytest

from bibr.extract.affiliation_rules import parse_affiliation


@pytest.mark.parametrize(
    ("text", "institution", "department", "city", "country"),
    [
        (
            "Department of Psychology, University of Example, Utrecht, The Netherlands",
            "University of Example",
            "Department of Psychology",
            "Utrecht",
            "The Netherlands",
        ),
        # A region after the city is not the city.
        (
            "School of Nursing, Example State University, Muncie, Indiana, United States",
            "Example State University",
            "School of Nursing",
            "Muncie",
            "United States",
        ),
        # A state that ends the address is no country, though it ends in one ("Mexico").
        (
            "Department of Psychology, University of Example, Albuquerque, New Mexico",
            "University of Example",
            "Department of Psychology",
            "Albuquerque",
            None,
        ),
        ("Example University, Atlanta, Georgia", "Example University", None, "Atlanta", None),
        # After one of its cities, Georgia is the country.
        (
            "Example State University, Tbilisi, Georgia",
            "Example State University",
            None,
            "Tbilisi",
            "Georgia",
        ),
        # City, state code and country in one segment.
        (
            "Department of Psychology, Example University, Cambridge MA USA",
            "Example University",
            "Department of Psychology",
            "Cambridge",
            "USA",
        ),
        # Nor is a district before the city.
        (
            "Example Medical University, 35 Dingxi East Road, Chengguan District, Lanzhou 730000, "
            "People’s Republic of China",
            "Example Medical University",
            None,
            "Lanzhou",
            "People’s Republic of China",
        ),
        (
            "Example University, Haidian District, Beijing, China",
            "Example University",
            None,
            "Beijing",
            "China",
        ),
        # Alone or with only a postcode behind it, it is the closest there is to a city.
        (
            "Example University, Haidian District, 100871, China",
            "Example University",
            None,
            "Haidian District",
            "China",
        ),
        (
            "Unit of Care, Hospital District, Helsinki, Finland",
            "Hospital District",
            "Unit of Care",
            "Helsinki",
            "Finland",
        ),
        # A street and a postcode are not the city; "75000 Paris" is Paris.
        (
            "Institute of Example Studies, 12 Example Street, 75000 Paris, France",
            "Institute of Example Studies",
            None,
            "Paris",
            "France",
        ),
        # Without a university, the last place is the city.
        ("Example Agency, London UK", "Example Agency", None, "London", "UK"),
        ("Example University (España)", "Example University", None, None, "España"),
        # A role is not a department, and a company keeps its "Inc.".
        (
            "Assistant Professor, Dept. of Physics, Example Institute of Technology, Pune, India",
            "Example Institute of Technology",
            "Dept. of Physics",
            "Pune",
            "India",
        ),
        (
            "Example Pharmaceuticals, Inc., Chapel Hill, NC, USA",
            "Example Pharmaceuticals, Inc.",
            None,
            "Chapel Hill",
            "USA",
        ),
    ],
)
def test_reads_the_printed_parts(text, institution, department, city, country):
    assert parse_affiliation(text) == {
        "institution": institution,
        "department": department,
        "city": city,
        "country": country,
    }


@pytest.mark.parametrize(
    ("text", "institution", "department"),
    [
        # The last name of an address without a university may be a place, a street or a unit.
        ("Example Medical Center, Chengdu, Sichuan, China", "Example Medical Center", None),
        (
            "Institute of Testing, KU Example, Tiensestraat, Leuven, BE",
            "KU Example",
            "Institute of Testing",
        ),
        (
            "Internal Medicine A, Example Medical Center, Afula, Israel",
            "Example Medical Center",
            "Internal Medicine A",
        ),
        (
            "German Centre for Examples (DZX), Partner Site North, Kiel, Germany",
            "German Centre for Examples (DZX)",
            None,
        ),
        (
            "Example Clinic, Department of Pathology and Medicine Jacksonville, FL, USA",
            "Example Clinic",
            "Department of Pathology and Medicine Jacksonville",
        ),
        (
            "LMU München, Lehrstuhl für Psychologie, München, Germany",
            "LMU München",
            "Lehrstuhl für Psychologie",
        ),
        # A unit that carries the name of its university.
        (
            "University of Example, Faculty of Medicine and University Hospital Example, Germany",
            "University of Example",
            "Faculty of Medicine and University Hospital Example",
        ),
        (
            "Example Hospital, Sleep Program of University of Example, Hangzhou, China",
            "Example Hospital",
            "Sleep Program of University of Example",
        ),
        (
            "Example Hospital, Corporate Member of University of Example, Berlin, Germany",
            "Example Hospital",
            None,
        ),
        # The number of a French laboratory is not a postcode.
        (
            "Example Lab, UMR 5022, University of Example, Lyon, France",
            "University of Example",
            "Example Lab, UMR 5022",
        ),
        # Two names printed without a space between them, and a name written that way.
        (
            "School of Medicine, Example HealthLakeside University, Geelong, Australia",
            "Lakeside University",
            "School of Medicine, Example Health",
        ),
        ("Example JiaoTong University, Shanghai, China", "Example JiaoTong University", None),
        # An institute or a school is the institution where no other organisation is printed.
        ("Institute of Testing, Rome, Italy", "Institute of Testing", None),
        ("Institute of Testing, Example Bank, Rome", "Example Bank", "Institute of Testing"),
        ("Yale School of Medicine, New Haven, CT, USA", "Yale School of Medicine", None),
        (
            "College of Nursing, College of Charleston, Charleston, SC, USA",
            "College of Charleston",
            "College of Nursing",
        ),
        # The university before its hospital, and a hospital that prints no name of its own.
        (
            "University of Example, Example University Hospital, Oslo, Norway",
            "University of Example",
            "Example University Hospital",
        ),
        (
            "Department of Neurology, University Hospital, LMU Munich, Munich, Germany",
            "LMU Munich",
            "Department of Neurology, University Hospital",
        ),
        # The words between a department and its university belong to neither.
        (
            "Faculty of Medicine of the University of Example, Porto, Portugal",
            "University of Example",
            "Faculty of Medicine",
        ),
        # A building is part of the address, "Building" also a subject.
        (
            "Department of Building, Energy and Tests, Example University, 15 Example Office Tower",
            "Example University",
            "Department of Building, Energy and Tests",
        ),
        # A name that ends in a country keeps it.
        ("Research Department, Bank of Canada", "Bank of Canada", "Research Department"),
        # A name with a comma in it, and the running head of the page after a name.
        (
            "Example Center on Cognition, Brain and Language, San Sebastián, Spain",
            "Example Center on Cognition, Brain and Language",
            None,
        ),
        (
            "School of Management, University of Bath Psychological Science 2022, Vol. 33(3) 364-370",
            "University of Bath",
            "School of Management",
        ),
    ],
)
def test_the_institution_is_the_top_organisation(text, institution, department):
    parts = parse_affiliation(text)
    assert (parts["institution"], parts["department"]) == (institution, department)


@pytest.mark.parametrize(
    ("text", "department"),
    [
        ("Department of Example Methods, 46010 Valencia, Spain", "Department of Example Methods"),
        ("Independent Researcher, Berlin, Germany", None),
        ("Zürich, Schweiz", None),
        ("Boston, MA", None),
        ("Portugal, Braga", None),
        ("Queen Square, London WC1N 3AR, UK", None),
        ("Department of Tests, Uppsala, Region Uppsala, Sweden", "Department of Tests"),
        # The country is known, so the place before it is the city.
        ("Department of Tests, Blantyre, Malawi", "Department of Tests"),
        ("Department of Tests, Boston, MA, U.S.A.", "Department of Tests"),
        ("Department of Tests, Leeds, England, UK", "Department of Tests"),
        ("Department of Tests, Jeddah, Kingdom of Saudi Arabia", "Department of Tests"),
        ("(J.A.F.)", None),
        ("and", None),
        # Several names are left, and none says which one is the organisation.
        ("Department of Tests, EXMPL, Bengaluru, Karnataka, India", "Department of Tests"),
        ("Research Group, Leuven, Belgium", "Research Group"),
        ("Research Group Health Tests, Leuven, Belgium", "Research Group Health Tests"),
        ("National Heart, Lung, and Blood Institute, Bethesda, MD, USA", None),
        # Nothing shows where the department ends and the name begins, or where the name ends.
        ("Department of Physics Example University", None),
        ("University of ExampleRomeItaly", None),
    ],
)
def test_the_institution_stays_empty_when_it_is_not_printed_or_not_clear(text, department):
    parts = parse_affiliation(text)
    assert (parts["institution"], parts["department"]) == (None, department)


@pytest.mark.parametrize(
    ("text", "institution", "department"),
    [
        ("World Example Group, Washington, DC, USA", "World Example Group", None),
        ("The Example Insights Team, London, UK", "The Example Insights Team", None),
        ("Example Lab, Beijing, China", "Example Lab", None),
        ("Example Lab, University of Tests, Leeds, UK", "University of Tests", "Example Lab"),
        (
            "Example Lab, Department of Tests, Leeds, UK",
            None,
            "Example Lab, Department of Tests",
        ),
        (
            "Department of Composition, Example Conservatory of Music, Leeds, UK",
            "Example Conservatory of Music",
            "Department of Composition",
        ),
    ],
)
def test_a_name_that_ends_like_a_unit_is_the_institution_when_it_stands_alone(
    text, institution, department
):
    parts = parse_affiliation(text)
    assert (parts["institution"], parts["department"]) == (institution, department)


@pytest.mark.parametrize(
    ("text", "institution", "country"),
    [
        (
            "Institute of Tests, Bosnia and Herzegovina",
            "Institute of Tests",
            "Bosnia and Herzegovina",
        ),
        ("Example Hospital, Trinidad & Tobago", "Example Hospital", "Trinidad & Tobago"),
        ("Example Hospital, Newfoundland and Labrador, Canada", "Example Hospital", "Canada"),
        # The end of a name with a comma in it, not a place.
        (
            "Ministry of Tests, Labour and Welfare, Japan",
            "Ministry of Tests, Labour and Welfare",
            "Japan",
        ),
    ],
)
def test_a_country_or_region_with_and_in_its_name(text, institution, country):
    parts = parse_affiliation(text)
    assert (parts["institution"], parts["city"], parts["country"]) == (institution, None, country)


def test_a_region_after_the_university_is_no_department():
    parts = parse_affiliation("Example University, Leeds, Newfoundland and Labrador, Canada")
    assert (parts["department"], parts["city"], parts["country"]) == (None, "Leeds", "Canada")


@pytest.mark.parametrize(
    ("text", "institution", "city"),
    [
        # "Tel." and "fax" are contact details, "Tel Aviv" and "Fairfax" are not.
        ("Tel Aviv University, Tel Aviv, Israel", "Tel Aviv University", "Tel Aviv"),
        ("Example University, Fairfax, VA, USA", "Example University", "Fairfax"),
        ("Example University, Leeds, UK. Tel: 0113 000", "Example University", "Leeds"),
        # A street or a town with the word in its name, and the university named again.
        ("Example University, 12 University Road, Leeds, UK", "Example University", "Leeds"),
        ("Example University, University Park, PA, USA", "Example University", "University Park"),
        (
            "Example University, Universiteitsplein 1, Antwerp, Belgium",
            "Example University",
            "Antwerp",
        ),
        ("Universidad Example, Av. Universidad 3004, Lima, Peru", "Universidad Example", "Lima"),
        (
            "Universidade Example, Cidade Universitária, Recife, Brazil",
            "Universidade Example",
            "Recife",
        ),
        ("Example Hospital, Jalan Hospital, Kuching, Malaysia", "Example Hospital", "Kuching"),
        (
            "Example Institute, L'Hospitalet de Llobregat, Barcelona",
            "Example Institute",
            "Barcelona",
        ),
        ("VIA University College, Aarhus, Denmark", "VIA University College", "Aarhus"),
        ("Hospital 12 de Octubre, Madrid, Spain", "Hospital 12 de Octubre", "Madrid"),
        ("LMU University Hospital, LMU Munich, Munich", "LMU University Hospital", "Munich"),
        # An Australian state code is not the city, nor is the end of a department's name.
        ("Example Centre, Sydney, NSW, Australia", "Example Centre", "Sydney"),
        (
            "Example University, School of Speech, Voice and Hearing, Leeds",
            "Example University",
            "Leeds",
        ),
        ("Novo Example, Lanzhou, 730000 People’s Republic of China", "Novo Example", "Lanzhou"),
        # A laboratory's acronym before the city; a city in capitals; Colorado, not "Co".
        ("Example Univ, CNRS, LPC, Marseille, France", "Example Univ", "Marseille"),
        ("Example University, BAGALKOT, India", "Example University", "BAGALKOT"),
        ("Example Hospital, Denver, CO, USA", "Example Hospital", "Denver"),
    ],
)
def test_words_of_an_organisation_in_a_place_name(text, institution, city):
    parts = parse_affiliation(text)
    assert (parts["institution"], parts["city"]) == (institution, city)


@pytest.mark.parametrize("text", ["", "Corresponding author: Jane Doe", "(NY)", "Street 1, (NY)"])
def test_a_string_that_is_not_an_affiliation_gives_no_parts(text):
    assert set(parse_affiliation(text).values()) == {None}


def test_a_single_name_gives_no_place():
    assert parse_affiliation("Example University") == {
        "institution": "Example University",
        "department": None,
        "city": None,
        "country": None,
    }


def test_affiliation_rules_edge_cases():
    # German "mit" must not trigger MIT as university
    res_mit = parse_affiliation(
        "Zentrum für Forschung mit Kindern, Universität Zürich, Zürich, Schweiz"
    )
    assert res_mit["institution"] == "Universität Zürich"
    assert res_mit["city"] == "Zürich"
    assert res_mit["country"] == "Schweiz"

    # Abbreviations like "Univ. Tokyo" must not split into "Univ, Tokyo"
    res_abbr = parse_affiliation("Dept. Physics, Univ. Tokyo, Tokyo, Japan")
    assert res_abbr["institution"] == "Univ. Tokyo"
    assert res_abbr["city"] == "Tokyo"
    assert res_abbr["country"] == "Japan"

    # US states must not be returned as city
    res_state = parse_affiliation("University of Michigan, Michigan, USA")
    assert res_state["institution"] == "University of Michigan"
    assert res_state["city"] is None
    assert res_state["country"] == "USA"

    res_hosp = parse_affiliation("Henry Ford Hospital, Michigan, USA")
    assert res_hosp["institution"] == "Henry Ford Hospital"
    assert res_hosp["city"] is None
    assert res_hosp["country"] == "USA"

    # Lowercase "us" / "can" must not match as country codes
    res_low = parse_affiliation("Center for Studies of us, Example University")
    assert res_low["country"] is None
    res_can = parse_affiliation("Research Group can, Example University")
    assert res_can["country"] is None
