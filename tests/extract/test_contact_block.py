"""Whom a paper names for correspondence: the block that prints names beside addresses.

All names, addresses and institutions below are invented.
"""

import time

import pytest

from bibr.extract.author_email_harvester import AuthorEmailHarvester
from bibr.extract.contact_block import printed_contacts
from bibr.models import PaperAuthor
from bibr.paper_contents import PaperContents, PaperSentence


def _authors(*names):
    return [
        PaperAuthor(author_id=n, given=given, family=family, affiliation="")
        for n, (given, family) in enumerate(names, start=1)
    ]


def _rows(*texts, section_id=1):
    return [
        PaperSentence(
            text_id=n,
            text=text,
            paragraph_id=n,
            section_id=section_id,
            page_number=1,
        )
        for n, text in enumerate(texts, start=1)
    ]


KELL, MOSS, ORR = ("Ada", "Kell"), ("Bo", "Moss"), ("Cleo", "Orr")


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # The addresses spell somebody else, or nobody.
        (
            ["*CORRESPONDENCE Ada Kell, orr77@x.org Bo Moss, akell@y.org"],
            {"Kell": "orr77@x.org", "Moss": "akell@y.org"},
        ),
        (
            ["Corresponding authors", "Ada Kell, blue@x.org", "Bo Moss, green@x.org"],
            {"Kell": "blue@x.org", "Moss": "green@x.org"},
        ),
        # The second entry in a row of its own, or with its address below it.
        (
            ["Correspondence Ada Kell. Email: a@x.org", "Bo Moss. Email: b@x.org"],
            {"Kell": "a@x.org", "Moss": "b@x.org"},
        ),
        (
            [
                "Address for Correspondence: Ada Kell, PhD Email: a@x.org",
                "Bo Moss, PhD",
                "Harbour Institute, 3 Quay Road, Oslo",
                "Email: b@x.org",
                "Received 3 May 2026",
            ],
            {"Kell": "a@x.org", "Moss": "b@x.org"},
        ),
        # Names first and then their addresses, in another order.
        (
            ["Correspondence: Ada Kell; Bo Moss, Harbour Institute, Email moss@x.org; kell@x.org"],
            {"Kell": "kell@x.org", "Moss": "moss@x.org"},
        ),
        (
            ["Correspondence: Ada Kell; Bo Moss, Harbour Institute, Email blue@x.org; green@x.org"],
            {"Kell": "blue@x.org", "Moss": "green@x.org"},
        ),
        # Two addresses of one author, one address cut by the end of the line, none at all.
        (["Correspondence: Ada Kell (a@x.org; ada.kell@y.org)"], {"Kell": "a@x.org"}),
        (["Correspondence to Dr Ada Kell; ada.\r\nkell@x.org"], {"Kell": "ada.kell@x.org"}),
        (["Correspondence to: Prof. Dr. Ada Kell, Harbour Institute, Oslo."], {"Kell": None}),
        # Initials, a middle name, and the family name first.
        (["*Correspondence: A. Kell, blue@x.org"], {"Kell": "blue@x.org"}),
        (["CONTACT Ada B. Kell blue@x.org Harbour Institute, Oslo"], {"Kell": "blue@x.org"}),
        (["Corresponding author: Kell Ada, blue@x.org"], {"Kell": "blue@x.org"}),
        # The one with the star, not the others with an address.
        (["* Ada Kell blue@x.org", "Bo Moss green@x.org"], {"Kell": "blue@x.org"}),
        (
            ["1To whom correspondence may be addressed.", "Email: adakell@x.org."],
            {"Kell": "adakell@x.org"},
        ),
    ],
)
def test_the_block_says_who_and_which_address(rows, expected):
    contacts = printed_contacts(_rows(*rows), _authors(KELL, MOSS, ORR))
    assert {c.author.family: c.email for c in contacts} == expected


@pytest.mark.parametrize(
    "rows",
    [
        # Prose, an equal contribution, an office, and a list of all addresses without a label.
        ["Correspondence between A. Kell and B. Moss was high."],
        ["* Ada Kell and Bo Moss contributed equally to this work."],
        ["Correspondence concerning this issue should go to the office, office@x.org."],
        ["Ada Kell a@x.org", "Bo Moss b@x.org"],
        ["Correspondence", "The letters of the two authors were kept in a box in Oslo."],
        # One of the two addresses spells nobody: which one is whose stays open.
        ["*Correspondence: kell@x.org, blue@x.org"],
        # The address of a coauthor behind a starred name: two people, one name left out.
        ["* Ada Kell kell@x.org; moss@x.org"],
        # The marks of three footnotes.
        ["Ada Kell* Bo Moss† Cleo Orr", "* blue@x.org", "† green@x.org"],
        # Names do not reach over a comma: no "Ada Moss", no "Kell Bo".
        ["Correspondence: Ada Reed, Jo Moss, Lou Kell, Bo Reed, blue@x.org"],
    ],
)
def test_no_contact_where_none_is_named(rows):
    assert printed_contacts(_rows(*rows), _authors(KELL, MOSS, ORR)) == []


@pytest.mark.parametrize(
    ("byline", "note", "expected"),
    [
        (
            "Ada Kell1,3, Bo Moss2✉ and Cleo Orr 1,2✉",
            "3These authors contributed equally: Ada Kell. ✉email: blue@x.org; green@x.org",
            {"Moss": "blue@x.org", "Orr": "green@x.org"},
        ),
        (
            "Ada Kell 1*, Bo Moss 2 and Cleo Orr a,b,*",
            "*Corresponding author. Email: orr@x.org (C.O.); kell@x.org (A.K.)",
            {"Kell": "kell@x.org", "Orr": "orr@x.org"},
        ),
        ("Ada Kell1, *Bo Moss2, Cleo Orr1", "* blue@x.org", {}),
        ("Ada Kell1*, Bo Moss2*", "* blue@x.org", {}),
        ("Ada Kell1*, Bo Moss2", "* adamoss@x.org", {"Kell": "adamoss@x.org"}),
    ],
)
def test_addresses_without_a_name_go_with_the_mark_of_the_byline(byline, note, expected):
    authors = _authors(KELL, MOSS, ORR)
    for rows, headings in ((_rows(byline, note), []), (_rows(note), ["Methods", byline])):
        contacts = printed_contacts(rows, authors, headings)
        assert {c.author.family: c.email for c in contacts} == expected


def test_initials_that_fit_two_authors_name_nobody():
    authors = _authors(("Jing", "Wang"), ("Jun", "Wang"), MOSS)
    assert printed_contacts(_rows("Correspondence: J. Wang, blue@x.org"), authors) == []
    (contact,) = printed_contacts(_rows("Correspondence: Jun Wang, blue@x.org"), authors)
    assert (contact.author.given, contact.email) == ("Jun", "blue@x.org")


def test_an_author_with_one_name():
    authors = _authors(("", "Suharto"), KELL)
    rows = _rows("Correspondence: Suharto, blue@x.org; Ada Kell, green@x.org")
    assert [c.email for c in printed_contacts(rows, authors)] == ["blue@x.org", "green@x.org"]


def test_a_long_row_of_broken_addresses_is_read_at_once():
    row = "✉ " + "a@b.cc-dd-ee-" * 4000 + "!x"
    start = time.perf_counter()
    printed_contacts(_rows("Ada Kell✉, Bo Moss", row), _authors(KELL, MOSS))
    assert time.perf_counter() - start < 2


def test_the_only_author_owns_the_marked_address():
    (contact,) = printed_contacts(_rows("* d20261646@x.org"), _authors(KELL))
    assert (contact.author.family, contact.email) == ("Kell", "d20261646@x.org")


def _harvested(rows, authors):
    contents = PaperContents(sentences=rows, sections=[], tables=[], links=[], sections_text={})
    AuthorEmailHarvester(contents).harvest(authors)
    return [(a.family, a.email, a.corresponding) for a in authors]


def test_the_block_outranks_an_address_that_spells_a_coauthor():
    authors = _authors(KELL, MOSS, ORR)
    authors[2].email, authors[2].corresponding = "orr77@x.org", True  # what its letters suggest
    rows = _rows("Ada Kell, Bo Moss and Cleo Orr", "*CORRESPONDENCE Ada Kell, orr77@x.org")
    assert _harvested(rows, authors) == [
        ("Kell", "orr77@x.org", True),
        ("Moss", None, False),
        ("Orr", None, False),
    ]


def test_the_addresses_of_coauthors_stay_and_say_nothing_about_correspondence():
    authors = _authors(KELL, MOSS)
    rows = _rows("* Ada Kell blue@x.org", "Bo Moss moss@x.org")
    assert _harvested(rows, authors) == [
        ("Kell", "blue@x.org", True),
        ("Moss", "moss@x.org", False),
    ]
