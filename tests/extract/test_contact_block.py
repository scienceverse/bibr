"""Whom a paper names for correspondence: the block that prints names beside addresses.

All names, addresses and institutions below are invented.
"""

import time

import pytest

from bibr.extract.author_email_harvester import AuthorEmailHarvester
from bibr.extract.contact_block import late_byline, late_contacts, printed_contacts
from bibr.models import PaperAuthor
from bibr.paper_contents import CanonicalSection, PaperContents, PaperSection, PaperSentence


def _authors(*names):
    return [
        PaperAuthor(author_id=n, given=given, family=family, affiliation="")
        for n, (given, family) in enumerate(names, start=1)
    ]


def _rows(*texts, section_id=1, page=1, start=1):
    return [
        PaperSentence(
            text_id=n,
            text=text,
            paragraph_id=n,
            section_id=section_id,
            page_number=page,
        )
        for n, text in enumerate(texts, start=start)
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


@pytest.mark.parametrize(
    "rows",
    [
        ("Ada Kell✉, Bo Moss", "✉ " + "a@b.cc-dd-ee-" * 4000 + "!x"),
        ("Ada Kell " + "1" * 27 + " and Bo Moss*", "* blue@x.org"),
    ],
)
def test_a_long_row_takes_no_long_time(rows):
    start = time.perf_counter()
    printed_contacts(_rows(*rows), _authors(KELL, MOSS))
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


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (
            ["Address for correspondence: Ada Kell, Hill College, Leeds, UK; email: blue@x.org"],
            {"Kell": "blue@x.org"},
        ),
        # With a middle name the byline leaves out, and no comma behind the name.
        (
            ["Address for corresponding author: Ada Jane Kell Hill College; email: blue@x.org"],
            {"Kell": "blue@x.org"},
        ),
        # Two people, two addresses of one, the address of a coauthor, an office's.
        (
            ["Correspondence: Ada Kell, Leeds; email: blue@x.org; or Bo Moss, Oslo; green@x.org"],
            {"Kell": "blue@x.org", "Moss": "green@x.org"},
        ),
        (["Correspondence: Ada Kell; email: blue@x.org or green@x.org"], {"Kell": "blue@x.org"}),
        (["Correspondence: Ada Kell; email: moss@x.org"], {"Kell": "moss@x.org"}),
        (["Correspondence: Ada Kell; email: editorial office blue@x.org"], {"Kell": None}),
        (
            ["Correspondence: Ada Kell, Bo Moss, Leeds; email: blue@x.org"],
            {"Kell": None, "Moss": None},
        ),
        # The address in a row of its own, with a hyphen that does not break.
        (
            ["Address for correspondence:\r\nDr. Ada Kell,\nHill College", "E\u2011mail: b@x.org"],
            {"Kell": "b@x.org"},
        ),
        (["Correspondência: Ada Kell • Rua Azul, 7\r\nE-mail: b@x.org"], {"Kell": "b@x.org"}),
        (["Correspondance : Ada Kell, b@x.org"], {"Kell": "b@x.org"}),
        # A rubric, initials that can be somebody else's, prose, a list of all authors.
        (["Correspondence", "Ada Kell thanks the editor.", "Write to letters@x.org"], {}),
        (["Correspondence: A. Kell, blue@x.org"], {}),
        (["Correspondence between Ada Kell and Bo Moss was high."], {}),
        (["* Corresponding author. E-mail addresses: a@x.org (A. Kell), b@x.org (B. Moss)"], {}),
        (["12. Kell A, Moss B. A study of tides. 2024. kell@x.org"], {}),
    ],
)
def test_a_labelled_row_behind_the_text_names_the_contact(rows, expected):
    paper = [*_rows("A Study", "Ada Kell, Bo Moss, Cleo Orr"), *_rows(*rows, page=6, start=3)]
    contacts = late_contacts(paper, _authors(KELL, MOSS, ORR), {0, 1})
    assert {c.author.family: c.email for c in contacts} == expected


def test_a_row_outside_the_front_matter_of_the_opening_page_can_be_another_papers():
    paper = _rows("A Study", "Ada Kell, Bo Moss", "Correspondence: Ada Kell, blue@x.org")
    assert late_contacts(paper, _authors(KELL, MOSS), {0, 1}) == []


def test_a_name_that_is_an_initial_in_the_byline_is_full():
    paper = [
        *_rows("A Study", "M. Fay Rabe, Bo Moss"),
        *_rows("Address for correspondence: M. Fay Rabe; email: blue@x.org", page=4, start=3),
    ]
    (contact,) = late_contacts(paper, _authors(("M. Fay", "Rabe"), MOSS), {0, 1})
    assert (contact.author.family, contact.email) == ("Rabe", "blue@x.org")


_LETTER = [
    "To the Editor: the tides are high.",
    "1. Reed J. Tides. 2024.",
    # The layer of text glues the key of the affiliation to the name.
    "Ada Kella,*, Bo Mossb",
    "a Hill College, Leeds, UK",
    "b Bay Institute, Bergen, Norway",
    "* Corresponding author at: Hill College, Leeds, UK.",
    "E-mail addresses: blue@x.org (A. Kell), green@\r\ny.org (B. Moss).",
]


def _paper(front, later, *, later_type="references", header=""):
    """What the harvester gets: the rows of the front page, and those behind them."""
    sections = [
        PaperSection(1, "A Study of Tides", 1, None, CanonicalSection.TITLE),
        PaperSection(2, header, 1, None, CanonicalSection(later_type)),
    ]
    rows = [*_rows(*front), *_rows(*later, section_id=2, page=2, start=len(front) + 1)]
    paper = PaperContents(rows, sections, [], [], {})
    return PaperContents(rows[: len(front)], sections[:1], [], [], {}), paper


def test_a_letter_prints_its_authors_behind_the_text():
    authors = _authors(KELL, MOSS)
    scoped, paper = _paper(["A Study of Tides"], _LETTER)
    AuthorEmailHarvester(scoped, document=paper).harvest(authors)
    assert [(a.email, a.corresponding) for a in authors] == [
        ("blue@x.org", True),
        ("green@y.org", False),
    ]


def test_a_paper_with_its_authors_in_front_has_no_late_byline():
    rows = [*_rows("A Study", "Ada Kell, Bo Moss"), *_rows(*_LETTER, page=2, start=3)]
    authors = _authors(KELL, MOSS)
    assert not late_byline(rows, authors, {0, 1})
    assert not late_byline(rows[2:4], authors, {0})  # nobody is named at all
    # The list of addresses is read on its own.
    assert sorted(late_byline([rows[0], *rows[2:]], authors, {0})) == [3, 4, 5, 6]


@pytest.mark.parametrize(
    ("rows", "email"),
    [
        (["Ada Kell1,*, Bo Moss2", "Email: akelly7@x.org"], "akelly7@x.org"),
        # JACC sets the star in front of the name and of the postal address.
        (
            ["Bo Moss, MD\r\n*Ada Kell, MD", "*Hill College\r\nLeeds, UK\r\nE-mail: blue@x.org"],
            "blue@x.org",
        ),
        # The star means something else, or the address can be another's.
        (["Ada Kell*, Bo Moss", "* These authors contributed equally.", "blue@x.org"], None),
        (["Ada Kell*, Bo Moss", "Email: blue@x.org, green@x.org"], None),
        (["Ada Kell*, Bo Moss", "Email: moss@x.org"], None),
        (["Ada Kell*, Bo Moss", "Email: office@x.org"], None),
        (["Ada Kell*, Bo Moss*", "Email: blue@x.org"], None),
    ],
)
def test_the_only_star_and_the_only_address_belong_together(rows, email):
    contacts = printed_contacts(_rows("A Study", *rows), _authors(KELL, MOSS))
    assert [(c.author.family, c.email) for c in contacts] == ([("Kell", email)] if email else [])


def test_a_heading_can_hold_the_contact():
    authors = _authors(KELL, MOSS)
    scoped, paper = _paper(["Ada Kell, Bo Moss"], ["Received 4 May 2026"], later_type="unknown")
    paper.sections[1].header = "Correspondence to Professor Bo Moss; green@x.org"
    scoped.sections.append(paper.sections[1])
    AuthorEmailHarvester(scoped, document=paper).harvest(authors)
    assert [(a.email, a.corresponding) for a in authors] == [(None, False), ("green@x.org", True)]


@pytest.mark.parametrize(
    ("row", "email"),
    [
        ("Correspondence to Dr Cleo Orr; cleo.\r\norr@x.org", "cleo.orr@x.org"),
        ("Correspondence to Dr Cleo J. Orr; CleoJane.\r\norr@x.org", "CleoJane.orr@x.org"),
        # The name ends with the full stop of its sentence.
        ("Corresponding author: Cleo Orr. corr7@x.org", "corr7@x.org"),
        ("Corresponding author: Cleo Orr.\r\ncorr7@x.org", "corr7@x.org"),
    ],
)
def test_the_line_above_can_hold_the_start_of_the_address(row, email):
    contacts = printed_contacts(_rows(row), _authors(KELL, ORR))
    assert [(c.author.family, c.email) for c in contacts] == [("Orr", email)]
