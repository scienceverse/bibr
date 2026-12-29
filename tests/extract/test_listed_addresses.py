"""Which address a paper prints for which author, also where it spells nobody.

All names, addresses and institutions below are invented.
"""

import time

import pytest

from bibr.extract.author_email_harvester import AuthorEmailHarvester
from bibr.extract.listed_addresses import listed_addresses
from bibr.models import PaperAuthor
from bibr.paper_contents import PaperContents, PaperSentence

KELL, MOSS, ORR = ("Ada", "Kell"), ("Bo", "Moss"), ("Cleo", "Orr")


def _authors(*names):
    return [
        PaperAuthor(author_id=n, given=given, family=family, affiliation="")
        for n, (given, family) in enumerate(names, start=1)
    ]


def _rows(*texts, sections=None):
    return [
        PaperSentence(text_id=n, text=text, paragraph_id=n, section_id=section, page_number=1)
        for n, (text, section) in enumerate(
            zip(texts, sections or [1] * len(texts), strict=True), start=1
        )
    ]


def _listed(rows, authors):
    return {c.author.family: c.email for c in listed_addresses(rows, authors, range(len(rows)))}


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # One address shows that the row is a list, so the other one belongs to the name before it.
        (
            ["Ada Kell, West Institute (kell@x.org); Bo Moss, East College (sepa45@y.org)"],
            {"Kell": "kell@x.org", "Moss": "sepa45@y.org"},
        ),
        (
            ["Contacts: Ada Kell, sepa45@x.org, West Institute; Bo Moss, moss@y.org, Oslo"],
            {"Kell": "sepa45@x.org", "Moss": "moss@y.org"},
        ),
        # Each address in the row below its name.
        (
            ["Ada Kell, West Institute. Email:", "kell@x.org", "Bo Moss, Oslo. Email:", "s4@y.org"],
            {"Kell": "kell@x.org", "Moss": "s4@y.org"},
        ),
        # The second address can be that of either name before it.
        (["Ada Kell (kell@x.org); Bo Moss, Cleo Orr (sepa45@y.org)"], {}),
        # Both can: only the ones that spell their author are sure.
        (
            ["Ada Kell, Bo Moss (moss@x.org); Cleo Orr, Oslo (orr@y.org)"],
            {"Moss": "moss@x.org", "Orr": "orr@y.org"},
        ),
        # The addresses stand above their names, or behind all of them.
        (["kell@x.org", "Ada Kell", "moss@y.org", "Bo Moss", "s4@z.org", "Cleo Orr"], {}),
        (["Ada Kell, Bo Moss, Cleo Orr", "s4@x.org", "s5@y.org", "s6@z.org"], {}),
        # None of the addresses spells its author, or one is the journal's.
        (["Ada Kell (s4@x.org); Bo Moss (s5@y.org)"], {}),
        (["Ada Kell (kell@x.org); Bo Moss, Editorial Office (office@tides.org)"], {}),
    ],
)
def test_an_address_behind_a_name(rows, expected):
    assert _listed(_rows(*rows), _authors(KELL, MOSS, ORR)) == expected


def test_a_list_with_a_label_can_stand_outside_the_front_matter():
    note = "Authors’ Contact Information: Ada Kell, kell@x.org, West Institute, Oslo;"
    rows = _rows("ADA KELL and BO MOSS", note, "Bo Moss, tides7@y.org, East College.")
    authors = _authors(("ADA", "KELL"), ("BO", "MOSS"))
    contacts = listed_addresses(rows, authors, [0])
    assert [c.email for c in contacts] == ["kell@x.org", "tides7@y.org"]
    rows[1].text = note.removeprefix("Authors’ Contact Information: ")
    assert listed_addresses(rows, authors, [0]) == []


def test_a_contact_line_ends_the_list():
    rows = _rows("Ada Kell, West Institute (kell@x.org); Bo Moss", "Correspondence: s4@y.org")
    assert _listed(rows, _authors(KELL, MOSS)) == {}


@pytest.mark.parametrize("last", ["2 East College, Bergen; s4@y.org", "² s4@y.org; ORCID: 0000"])
def test_an_address_behind_a_number(last):
    authors = _authors(KELL, MOSS, ORR)
    byline = "Ada Kell1,*, Bo Moss2 and Cleo Orr3"
    rows = _rows(byline, "1 West Institute, Oslo; kell@x.org", last, sections=[1, 2, 3])
    assert _listed(rows, authors) == {"Kell": "kell@x.org", "Moss": "s4@y.org"}
    # Two authors with that number: it can be the address of either.
    rows = _rows(byline.replace("Orr3", "Orr2,3"), *(r.text for r in rows[1:]), sections=[1, 2, 3])
    assert _listed(rows, authors) == {}


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("A. K.: s4@x.org; B.M.: s5@y.org, CO: orr@z.org", ("s4@x.org", "s5@y.org", "orr@z.org")),
        # Nobody's initials, and an address that spells somebody else.
        ("Z. Z.: s4@x.org; B.M.: orr@y.org", ()),
    ],
)
def test_an_address_behind_initials(row, expected):
    found = _listed(_rows(row), _authors(KELL, MOSS, ORR))
    assert tuple(found.values()) == expected


def test_initials_that_fit_two_authors_are_nobodys():
    authors = _authors(("Jo", "Hill"), ("Jan", "Hahn"), KELL)
    assert _listed(_rows("J. H.: s4@x.org; A. K.: s5@y.org"), authors) == {"Kell": "s5@y.org"}


def _harvested(rows, authors):
    contents = PaperContents(sentences=rows, sections=[], tables=[], links=[], sections_text={})
    AuthorEmailHarvester(contents).harvest(authors)
    return [(a.email, bool(a.corresponding)) for a in authors]


def test_the_list_outranks_a_wrong_owner():
    authors = _authors(KELL, MOSS, ORR)
    authors[2].email = "kell@x.org"  # what a model has read
    rows = _rows(
        "Ada Kell, Bo Moss and Cleo Orr",
        "Ada Kell, West Institute (kell@x.org); Bo Moss, East College (sepa45@y.org)",
    )
    emails = [email for email, _ in _harvested(rows, authors)]
    assert emails == ["kell@x.org", "sepa45@y.org", None]


def test_the_contact_block_outranks_the_list():
    authors = _authors(KELL, MOSS)
    rows = _rows(
        "Ada Kell and Bo Moss",
        "Ada Kell, West Institute (kell@x.org); Bo Moss, East College (sepa45@y.org)",
        "Corresponding author: Bo Moss, moss@home.org",
    )
    assert _harvested(rows, authors) == [("kell@x.org", False), ("moss@home.org", True)]


@pytest.mark.parametrize(
    "text",
    [
        "A.A." * 2000 + ": s4@x.org",
        "AA: " * 8000 + "s4@x.org",
        "Ada Kell" + "1, " * 8000 + "x",
        "Ada Kell, West (kell@x.org); " * 2000,
    ],
)
def test_a_long_row_takes_no_long_time(text):
    start = time.perf_counter()
    listed_addresses(_rows(text, "1 s4@x.org"), _authors(KELL, MOSS), range(2))
    assert time.perf_counter() - start < 5
