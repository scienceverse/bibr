"""Names read off a CRediT contribution statement keep a suffix in the family name.

The statement is the last author source, used when no byline reached the
extraction; "John Smith Jr.: Conceptualization" used to come back as a person
whose family name is "Jr.".
"""

import pytest

from bibr.extract.core_metadata import _split_credited_names, credit_statement_authors
from bibr.paper import PaperAuthor
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
    RegionSummary,
)


def _statement(*lines: str) -> PaperContents:
    return PaperContents(
        sentences=[
            PaperSentence(index, line, 1, index, page_number=9)
            for index, line in enumerate(lines, start=1)
        ],
        sections=[
            PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN),
            PaperSection(1, "Author contributions", 1, 0, CanonicalSection.AUTHOR_CONTRIBUTIONS),
        ],
        tables=[],
        links=[],
        sections_text={},
    )


@pytest.mark.parametrize(
    ("line", "name"),
    [
        ("John Smith Jr.: Conceptualization, Writing.", ("John", "Smith Jr.")),
        ("Martin Luther King III: Supervision.", ("Martin Luther", "King III")),
        ("Robert Downey Sr: Formal analysis.", ("Robert", "Downey Sr")),
        ("Ana de la Cruz Jr.: Methodology.", ("Ana", "de la Cruz Jr.")),
        # A two-token name is never read as name plus suffix.
        ("Kim II: Data curation.", ("Kim", "II")),
        ("Ana de la Cruz: Methodology.", ("Ana", "de la Cruz")),
    ],
)
def test_a_suffix_stays_with_the_family_name(line, name):
    assert credit_statement_authors(_statement(line)) == [name]


@pytest.mark.parametrize(
    ("page", "byline", "confirmed"),
    [
        (3, "Nia Jones Bo Yang\nKay Lee Sam Reed", True),
        (3, "Nia Jones Bo Yang Kay Lee Sam Reed Anil Rao", False),
        (3, "Nia Jones Bo Yang Kay Lee", False),
        (4, "Nia Jones Bo Yang Kay Lee Sam Reed", False),
    ],
)
@pytest.mark.parametrize("names", ("Sam Reed and Kay Lee", "Sam Reed, Kay Lee"))
def test_shared_credit_roles_require_the_complete_front_byline_in_print(
    page, byline, confirmed, names
):
    contents = _statement(
        "Nia Jones: Conceptualization.",
        "Bo Yang: Methodology.",
        f"{names}: Supervision.",
    )
    contents.region_summaries = [
        RegionSummary(3, 0, "doc_title", None, content="A study of tides"),
        RegionSummary(page, 1, "text", None, content=byline),
    ]
    expected = [("Nia", "Jones"), ("Bo", "Yang")]
    if confirmed:
        expected += [("Kay", "Lee"), ("Sam", "Reed")]
    assert credit_statement_authors(contents) == expected


@pytest.mark.parametrize("conflict", (None, "order", "missing", "extra", "address", "organization"))
def test_only_split_a_merged_tag_when_all_the_same_people_are_credited_in_order(conflict):
    authors = [
        PaperAuthor(author_id=i, given=given, family=family, affiliation="University of Tides")
        for i, (given, family) in enumerate(
            [("Nia", "Jones"), ("Bo Yang Kay", "Lee"), ("Anil", "Rao")], start=1
        )
    ]
    authors[1].corresponding = True
    authors[1].email = "contact@example.org"
    names = ["Nia Jones", "Bo Yang", "Kay Lee", "Anil Rao"]
    if conflict == "order":
        names[1:3] = reversed(names[1:3])
    if conflict == "missing":
        names.pop()
    if conflict == "extra":
        names.append("Sam Reed")
    if conflict == "address":
        authors[-1].affiliation = "University of Rivers"
    if conflict == "organization":
        authors[1].role = ["organization"]
    contents = _statement(*(f"{name}: Methodology." for name in names))
    result = _split_credited_names(authors, contents)
    assert [a.author_id for a in authors] == [1, 2, 3]
    if conflict:
        assert not result
        return
    assert [a.author_id for a in result] == [1, 2, 3, 4]
    assert [f"{a.given} {a.family}" for a in result] == names
    assert {a.affiliation for a in result} == {"University of Tides"}
    assert not any(a.email or a.corresponding for a in result)
