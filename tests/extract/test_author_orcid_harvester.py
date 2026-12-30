"""Unit tests for ISO 7064 ORCID checksum validation and AuthorOrcidHarvester."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from bibr.extract.author_orcid_harvester import (
    AuthorOrcidHarvester,
    collect_printed_orcid_lines,
)
from bibr.models import canonicalize_orcid, is_valid_orcid_checksum
from bibr.paper import PaperAuthor
from bibr.paper_contents import CanonicalSection, PaperSection, PaperSentence


def _make_contents(
    sections_spec: list[tuple[CanonicalSection, str, list[str]]],
    *,
    pdf_uri_links: list[dict] | None = None,
    ref_page_lines: list[dict] | None = None,
):
    sections: list[PaperSection] = []
    sentences: list[PaperSentence] = []
    tid = 1
    for sid, (stype, header, texts) in enumerate(sections_spec, start=1):
        sections.append(
            PaperSection(
                section_id=sid,
                header=header,
                level=1,
                parent_section_id=None,
                section_type=stype,
            )
        )
        for txt in texts:
            sentences.append(
                PaperSentence(
                    text_id=tid,
                    text=txt,
                    section_id=sid,
                    paragraph_id=tid,
                    page_number=1,
                )
            )
            tid += 1
    return SimpleNamespace(
        sections=sections,
        sentences=sentences,
        pdf_uri_links=pdf_uri_links or [],
        ref_page_lines=ref_page_lines or [],
    )


def _author(aid: int, given: str, family: str, *, orcid: str | None = None) -> PaperAuthor:
    return PaperAuthor(author_id=aid, given=given, family=family, affiliation="", orcid=orcid)


# ---------------------------------------------------------------------------
# ISO 7064 MOD 11-2 checksum validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("orcid", "expected"),
    [
        ("0000-0002-1825-0097", True),  # canonical ORCID example
        ("0000-0000-1234-5058", True),
        ("0000-0000-1234-002X", True),  # valid X check digit
        ("https://orcid.org/0000-0000-1234-002x", True),  # lowercase x normalized
        ("0000-0001-2345-6780", False),  # invalid check digit
        ("0000-0002-1825-0098", False),  # wrong final digit
        ("not-an-orcid", False),
        (None, False),
    ],
)
def test_is_valid_orcid_checksum(orcid, expected):
    assert is_valid_orcid_checksum(orcid) is expected


def test_canonicalize_orcid_stays_format_only_for_synthetic_ids():
    # Existing tests rely on canonicalize_orcid accepting synthetic 16-digit IDs.
    assert (
        canonicalize_orcid("https://orcid.org/0000-0001-2345-6780")
        == "https://orcid.org/0000-0001-2345-6780"
    )
    assert is_valid_orcid_checksum("0000-0001-2345-6780") is False


# ---------------------------------------------------------------------------
# Printed-text harvesting
# ---------------------------------------------------------------------------


def test_harvests_wrapped_back_matter_orcids_and_disambiguates_shared_surnames():
    contents = _make_contents(
        [
            (CanonicalSection.TITLE, "Title", ["Study of Health"]),
            (
                CanonicalSection.FOOTNOTE,
                "ORCID",
                [
                    "Omar Darvish http://orcid.org/0000-0000-\n1234-1014",
                    "Farah Darvish http://orcid.org/0000-0000-\n1234-002X",
                    "Takeshi Nakamura https://orcid.org/0000-0000-1234-2025",
                ],
            ),
        ]
    )
    authors = [
        _author(1, "Omar", "Darvish"),
        _author(2, "Farah", "Darvish"),
        _author(3, "Takeshi", "Nakamura"),
    ]

    attached = AuthorOrcidHarvester(contents).harvest(authors)

    assert attached == 3
    assert [a.orcid for a in authors] == [
        "https://orcid.org/0000-0000-1234-1014",
        "https://orcid.org/0000-0000-1234-002X",
        "https://orcid.org/0000-0000-1234-2025",
    ]


def test_harvests_initials_prefixed_orcids_royal_society_layout():
    contents = _make_contents(
        [
            (
                CanonicalSection.TITLE,
                "Title",
                [
                    "Alisa Viitanen, Aada Ståhl, Milla K. Salonen, Océane Liehrmann",
                    "ORCID: MKS, 0000-0002-1825-0097; OL, 0000-0000-1234-5058",
                ],
            ),
        ]
    )
    authors = [
        _author(1, "Alisa", "Viitanen"),
        _author(2, "Aada", "Ståhl"),
        _author(3, "Milla K.", "Salonen"),
        _author(4, "Océane", "Liehrmann"),
    ]

    attached = AuthorOrcidHarvester(contents).harvest(authors)

    assert attached == 2
    assert [a.orcid for a in authors] == [
        None,
        None,
        "https://orcid.org/0000-0002-1825-0097",
        "https://orcid.org/0000-0000-1234-5058",
    ]


def test_harvests_orcid_when_author_name_is_on_preceding_line():
    contents = _make_contents(
        [
            (
                CanonicalSection.UNKNOWN,
                "Author ORCIDs",
                [
                    "Jane Doe",
                    "https://orcid.org/0000-0002-1825-0097",
                    "John Smith",
                    "https://orcid.org/0000-0000-1234-5058",
                ],
            )
        ]
    )
    authors = [_author(1, "Jane", "Doe"), _author(2, "John", "Smith")]

    assert AuthorOrcidHarvester(contents).harvest(authors) == 2
    assert [a.orcid for a in authors] == [
        "https://orcid.org/0000-0002-1825-0097",
        "https://orcid.org/0000-0000-1234-5058",
    ]


def test_many_labels_before_an_orcid_are_read_at_once():
    line = f"Jane Doe {'ORCID iD ' * 24}page https://orcid.org/0000-0002-1825-0097"
    contents = _make_contents([(CanonicalSection.UNKNOWN, "Author ORCIDs", [line])])
    authors = [_author(1, "Jane", "Doe")]
    start = time.process_time()

    assert AuthorOrcidHarvester(contents).harvest(authors) == 1
    assert time.process_time() - start < 1


def test_skips_reference_sections_editorial_lines_and_invalid_checksums():
    contents = _make_contents(
        [
            (
                CanonicalSection.UNKNOWN,
                "Front",
                [
                    "Edited by: Jane Doe, https://orcid.org/0000-0002-1825-0097",
                    "Reviewed by: John Smith, https://orcid.org/0000-0000-1234-5058",
                    "Jane Doe https://orcid.org/0000-0001-2345-6780",  # invalid checksum
                ],
            ),
            (
                CanonicalSection.REFERENCES,
                "References",
                ["Jane Doe (2025). Dataset. https://orcid.org/0000-0000-1234-002X"],
            ),
        ]
    )
    authors = [_author(1, "Jane", "Doe"), _author(2, "John", "Smith")]

    assert AuthorOrcidHarvester(contents).harvest(authors) == 0
    assert [a.orcid for a in authors] == [None, None]


def test_never_overwrites_existing_orcid_or_duplicates_id():
    contents = _make_contents(
        [
            (
                CanonicalSection.UNKNOWN,
                "ORCID",
                [
                    "Jane Doe https://orcid.org/0000-0002-1825-0097",
                    "John Smith https://orcid.org/0000-0002-1825-0097",
                ],
            )
        ]
    )
    authors = [
        _author(1, "Jane", "Doe", orcid="https://orcid.org/0000-0000-1234-002X"),
        _author(2, "John", "Smith"),
    ]

    # Jane keeps her existing ORCID; John can receive the unclaimed printed ORCID.
    assert AuthorOrcidHarvester(contents).harvest(authors) == 1
    assert authors[0].orcid == "https://orcid.org/0000-0000-1234-002X"
    assert authors[1].orcid == "https://orcid.org/0000-0002-1825-0097"


# ---------------------------------------------------------------------------
# PDF URI-link annotation harvesting
# ---------------------------------------------------------------------------


def test_harvests_from_pdf_uri_links_across_multi_author_line_and_merges_split_rects():
    # Multi-author byline on page 1:
    # "Alice Vance [icon1], Bob Mercer [icon2]"
    # Nature Communications often splits a single ORCID icon into several tiny rects.
    page_lines = [
        {
            "page": 1,
            "bbox": [100.0, 200.0, 700.0, 220.0],
            "text": "Alice Vance , Bob Mercer ",
        }
    ]
    uri_links = [
        # Two split rects for Alice's icon around x=380
        {
            "page": 1,
            "bbox": [375.0, 200.0, 385.0, 218.0],
            "uri": "https://orcid.org/0000-0002-1825-0097",
        },
        {
            "page": 1,
            "bbox": [384.0, 200.0, 392.0, 218.0],
            "uri": "https://orcid.org/0000-0002-1825-0097",
        },
        # Bob's icon at right end of line
        {
            "page": 1,
            "bbox": [690.0, 200.0, 705.0, 218.0],
            "uri": "http://orcid.org/0000-0000-1234-5058",
        },
    ]
    contents = _make_contents([], pdf_uri_links=uri_links, ref_page_lines=page_lines)
    authors = [_author(1, "Alice", "Vance"), _author(2, "Bob", "Mercer")]

    assert AuthorOrcidHarvester(contents).harvest(authors) == 2
    assert [a.orcid for a in authors] == [
        "https://orcid.org/0000-0002-1825-0097",
        "https://orcid.org/0000-0000-1234-5058",
    ]


@pytest.mark.parametrize(
    ("name", "given", "family"),
    [
        ("AnneSmith", "Anne", "Smith"),
        ("Tara AnneSmith-Lane", "Tara Anne", "Smith-Lane"),
        ("Kai vonWest", "Kai", "von West"),
    ],
)
def test_uri_link_matches_the_complete_nearest_name_even_if_a_space_was_lost(name, given, family):
    contents = _make_contents(
        [],
        pdf_uri_links=[
            {
                "page": 1,
                "bbox": [252.0, 318.0, 265.0, 333.0],
                "uri": "https://orcid.org/0000-0002-1825-0097",
            }
        ],
        ref_page_lines=[
            {"page": 1, "bbox": [50.0, 318.0, 250.0, 333.0], "text": f"Bo Reed, {name}"},
        ],
    )
    authors = [_author(1, "Bo", "Reed"), _author(2, given, family)]
    assert AuthorOrcidHarvester(contents).harvest(authors) == 1
    assert authors[0].orcid is None
    assert authors[1].orcid == "https://orcid.org/0000-0002-1825-0097"


IDS = ("0000-0002-1825-0097", "0000-0000-1234-5058", "0000-0000-1234-002X")


def _line(text, y, x0=50.0, x1=450.0):
    return {"page": 1, "bbox": [x0, y, x1, y + 15.0], "text": text}


def _link(orcid, y, x0, x1):
    return {"page": 1, "bbox": [x0, y, x1, y + 15.0], "uri": f"https://orcid.org/{orcid}"}


def _owners(names, lines, links):
    authors = [_author(n, given, family) for n, (given, family) in enumerate(names, start=1)]
    AuthorOrcidHarvester(_make_contents([], pdf_uri_links=links, ref_page_lines=lines)).harvest(
        authors
    )
    return {a.family: a.orcid.rsplit("/", 1)[-1] for a in authors if a.orcid}


def test_icons_can_stand_in_front_of_the_names():
    names = [("Bo", "Reed"), ("Ada", "Vance"), ("Cy", "Mercer")]
    lines = [
        _line("Bo Reed,1", 100.0, x0=70.0, x1=130.0),
        # An icon between the second and the third name.
        _line("Ada Vance,2", 120.0, x0=70.0, x1=150.0),
        _line("Cy Mercer,2 and others", 120.0, x0=170.0, x1=320.0),
    ]
    links = [_link(IDS[0], 100.0, 52.0, 66.0), _link(IDS[1], 120.0, 153.0, 167.0)]
    assert _owners(names, lines, links) == {"Reed": IDS[0], "Mercer": IDS[1]}
    # No icon opens a line with a name: they stand behind the names.
    assert _owners(names, lines, links[1:]) == {"Vance": IDS[1]}


def test_the_place_of_the_first_icon_can_fall_into_the_first_name():
    # The icons widen the line, so the text before the first one ends in "Bea (Beatrix)".
    names = [("Bea (Beatrix)", "Do"), ("Yu", "Fell"), ("Cy", "Mercer")]
    line = _line("Bea (Beatrix) Do1 Yu Fell1 Cy Mercer2", 100.0)
    links = [
        _link(orcid, 100.0, x, x + 14.0)
        for orcid, x in zip(IDS, (186.0, 274.0, 378.0), strict=True)
    ]
    assert _owners(names, [line], links) == {"Do": IDS[0], "Fell": IDS[1], "Mercer": IDS[2]}
    # The first name is not the one that a link further right seems to stand in.
    assert _owners(names[1:], [line], links[:1]) == {}


def test_a_link_can_cover_the_name_itself():
    names = [("Ada", "Vance"), ("Bo", "Reed"), ("Cy", "Mercer")]
    text = "Ada Vance1, Bo Reed2, Cy Mercer1"
    unit = 400.0 / len(text)
    links = [
        _link(orcid, 100.0, 50.0 + unit * text.index(name), 50.0 + unit * text.index(name) + 90.0)
        for orcid, name in zip(IDS, ("Ada Vance", "Bo Reed", "Cy Mercer"), strict=True)
    ]
    owners = {"Vance": IDS[0], "Reed": IDS[1], "Mercer": IDS[2]}
    assert _owners(names, [_line(text, 100.0)], links) == owners


def test_the_given_name_before_belongs_to_the_other_author_with_that_surname():
    names = [("Dora", "Vance"), ("Mei-Lin", "Vance")]
    lines = [_line("Dora Vance1,2, Mei-Lin Vance", 100.0, x1=300.0)]
    assert _owners(names, lines, [_link(IDS[0], 100.0, 302.0, 315.0)]) == {"Vance": IDS[0]}
    authors = [_author(n, given, family) for n, (given, family) in enumerate(names)]
    contents = _make_contents(
        [], pdf_uri_links=[_link(IDS[0], 100.0, 302.0, 315.0)], ref_page_lines=lines
    )
    AuthorOrcidHarvester(contents).harvest(authors)
    assert [bool(a.orcid) for a in authors] == [False, True]


def test_the_icon_of_somebody_who_is_missing_in_the_list_is_nobodys():
    names = [("Bo", "Reed"), ("Ada", "Vance")]
    line = _line("Bo Reed, MD, Ada Vance, MD, PhD", 100.0, x1=300.0)
    link = _link(IDS[0], 100.0, 302.0, 315.0)
    assert _owners(names, [line], [link]) == {"Vance": IDS[0]}
    line = _line("Bo Reed, MD, Ada Vance, MD and Cy kumar Mercer, MD", 100.0, x1=300.0)
    assert _owners(names, [line], [link]) == {}


@pytest.mark.parametrize(
    "text",
    [
        "Bo Reed,1 Ada Vancea,b,1",
        "Bo Reedb and Ada Vancea",
        "BoReeda and AdaVanceb,1",
        "Bo Reed,1 A. Vanceb",
    ],
)
def test_affiliation_letters_can_be_stuck_to_a_name(text):
    names = [("Bo", "Reed"), ("Ada", "Vance")]
    link = _link(IDS[0], 100.0, 302.0, 315.0)
    assert _owners(names, [_line(text, 100.0, x1=300.0)], [link]) == {"Vance": IDS[0]}


def test_an_accent_can_be_a_character_of_its_own():
    names = [("Gökçe Pi̇şi̇ren", "Altinçeli̇k"), ("Melda", "Di̇bek")]
    line = _line("Gökçe Pi̇şi̇ren Altinçeli̇k1 and Melda Di̇bek1*", 100.0, x1=300.0)
    owners = _owners(names, [line], [_link(IDS[1], 100.0, 302.0, 315.0)])
    assert owners == {"Di̇bek": IDS[1]}


def test_a_longer_surname_is_not_a_surname_with_an_affiliation_letter():
    names = [("Bo", "Reed"), ("Ada", "Vance")]
    link = _link(IDS[0], 100.0, 302.0, 315.0)
    # Neither the given name nor the word fits.
    for text in ("Cleo Vancea", "Ada Vancely", "Ada VanceA"):
        assert _owners(names, [_line(text, 100.0, x1=300.0)], [link]) == {}


def _owners_in_text(names, texts, *, tables=(), affiliations=(), addresses=()):
    authors = [_author(n, given, family) for n, (given, family) in enumerate(names, start=1)]
    for author, affiliation in zip(authors, affiliations, strict=False):
        author.affiliation = affiliation
    for author, address in zip(authors, addresses, strict=False):
        author.email = address
    contents = _make_contents([(CanonicalSection.ENDNOTE, "Author Information", list(texts))])
    contents.tables = [SimpleNamespace(contents=rows, tbl_html=str(rows)) for rows in tables]
    AuthorOrcidHarvester(contents).harvest(authors)
    return {a.family: a.orcid.rsplit("/", 1)[-1] for a in authors if a.orcid}


def test_an_entry_that_opens_with_a_name_is_read_as_a_whole():
    names = [("Ada", "Vance"), ("Bo", "Reed"), ("Cy", "Mercer")]
    texts = [
        f"Ada Vance, MD, MPH: Resident, Physical Medicine &\nRehabilitation, Mercer Lab; "
        f"ORCID: https://orcid.org/{IDS[0]}",
        "Cy Mercer − Department of Sensors and\nMeasurement, University of Reed,\n"
        f"30167 Reed; orcid.org/{IDS[1]}",
    ]
    assert _owners_in_text(names, texts) == {"Vance": IDS[0], "Mercer": IDS[1]}


def test_a_line_can_break_between_the_second_name_and_its_id():
    names = [("Ada", "Vance"), ("Bo", "Reed")]
    text = f"Ada Vance https://orcid.org/{IDS[0]}; Bo Reed\nhttps://orcid.org/{IDS[1]}"
    assert _owners_in_text(names, [text]) == {"Vance": IDS[0], "Reed": IDS[1]}


def test_two_entries_can_stand_in_one_text():
    names = [("Ada", "Vance"), ("", "MercèDeumal")]
    text = (
        "Ada Vance − Department of Physics,\nUniversity of Reed, Spain\n"
        f"MercèDeumal − Department of\nPhysics; orcid.org/{IDS[0]}"
    )
    assert _owners_in_text(names, [text]) == {"MercèDeumal": IDS[0]}


def test_an_id_behind_a_numbered_affiliation_belongs_to_the_one_author_who_has_it():
    """No name stands beside these iDs, and the line above the first ends with Penn's."""
    names = [("Ada", "Kell"), ("Bo", "Moss"), ("Cy", "Orr"), ("Di", "Penn")]
    places = ["Department of Physics, Norland University", "Reed Clinic for Children"]
    places += ["Institute of Marine Research"] * 2
    texts = [
        "Ada Kell,1 Bo Moss,2 Cy Orr,3 and Di Penn3",
        f"1 {places[0]};\nORCID: https://orcid.org/{IDS[0]}",
        f"2 {places[1]}; ORCID:\nhttps://orcid.org/{IDS[1]}\n3 {places[2]}; ORCID: {IDS[2]}",
    ]
    owners = _owners_in_text(names, texts, affiliations=places)
    assert owners == {"Kell": IDS[0], "Moss": IDS[1]}


def test_names_and_ids_in_two_columns_go_together_in_their_order():
    names = [("Ada", "Kell"), ("Bo", "Moss"), ("Cy", "Orr")]
    texts = [f"Ada Kell: https://orcid.org/{IDS[0]}", "Ada Kell:", "Bo Moss:\r\nCy Orr:"]
    texts += [f"https://orcid.org/{IDS[1]}", f"https://orcid.org/{IDS[2]}"]
    assert _owners_in_text(names, texts) == dict(zip(["Kell", "Moss", "Orr"], IDS, strict=True))


def test_a_column_of_more_names_than_ids_names_no_owner():
    names = [("Ada", "Kell"), ("Bo", "Moss"), ("Cy", "Orr")]
    texts = ["Ada Kell\nBo Moss\nCy Orr", f"https://orcid.org/{IDS[0]}\nhttps://orcid.org/{IDS[1]}"]
    assert _owners_in_text(names, texts) == {}


def test_the_address_in_front_of_an_id_tells_whose_it_is():
    names = [("Ada", "van der Kell"), ("Bo", "van Moss")]
    texts = [
        f"Ada van der Kell1, 2 & Bo van Moss1 ada.vanderkell@norland.example Orcid: {IDS[0]}",
        f"bo.vanmoss@norland.example Orcid: {IDS[1]}",
    ]
    addresses = ["ada.vanderkell@norland.example", "bo.vanmoss@norland.example"]
    owners = _owners_in_text(names, texts, addresses=addresses)
    assert owners == {"van der Kell": IDS[0], "van Moss": IDS[1]}


def test_an_entry_with_several_authors_is_not_the_first_ones():
    names = [("Ada", "Vance"), ("Bo", "Reed"), ("Li", "Wei")]
    texts = [f"Ada Vance and Bo Reed https://orcid.org/{IDS[0]}"]
    assert _owners_in_text(names, texts) == {"Reed": IDS[0]}
    # Somebody else, whose name only starts like an author's.
    texts = [f"Li Weiming: Resident, General Hospital; https://orcid.org/{IDS[1]}"]
    assert _owners_in_text(names, texts) == {}


def test_a_list_of_names_and_ids_can_have_become_a_table():
    names = [("Ada", "Vance"), ("Bo", "Reed")]
    rows = [
        ["Ada Vance", f"https://orcid.org/{IDS[0]}"],
        ["Bo Reed", f"https://orcid.org/{IDS[1]}"],
    ]
    assert _owners_in_text(names, ["Nothing here."], tables=[rows]) == {
        "Vance": IDS[0],
        "Reed": IDS[1],
    }


def test_a_thousand_authors_with_icons_take_no_long_time():
    names = [(f"{chr(65 + n % 26)}.", f"Name{chr(97 + n % 26)}{'xyz'[n % 3] * (n // 26)}")
             for n in range(2000)]  # fmt: skip
    lines, links = [], []
    for n, (given, family) in enumerate(names):
        lines.append(_line(f"{given} {family}", 20.0 * n, x1=300.0))
        links.append(_link(IDS[n % 3], 20.0 * n, 302.0, 315.0))
    start = time.perf_counter()
    _owners(names, lines, links)
    assert time.perf_counter() - start < 10


def test_a_joined_name_must_not_ambiguously_identify_two_people():
    from bibr.extract.author_orcid_harvester import _match_author_in_context

    authors = [_author(1, "Anne", "Smith"), _author(2, "", "AnneSmith")]
    assert _match_author_in_context("AnneSmith", authors) is None
    assert _match_author_in_context("AnneSmyth", authors) is None


def test_uri_link_harvester_skips_editorial_sidebar_links():
    page_lines = [
        {"page": 1, "bbox": [50.0, 300.0, 250.0, 315.0], "text": "EDITED BY"},
        {"page": 1, "bbox": [50.0, 318.0, 250.0, 333.0], "text": "Alice Vance"},
    ]
    uri_links = [
        {
            "page": 1,
            "bbox": [252.0, 318.0, 265.0, 333.0],
            "uri": "https://orcid.org/0000-0002-1825-0097",
        }
    ]
    contents = _make_contents([], pdf_uri_links=uri_links, ref_page_lines=page_lines)
    authors = [_author(1, "Alice", "Vance")]

    assert AuthorOrcidHarvester(contents).harvest(authors) == 0
    assert authors[0].orcid is None


# ---------------------------------------------------------------------------
# collect_printed_orcid_lines
# ---------------------------------------------------------------------------


def test_collect_printed_orcid_lines_excludes_references_and_already_seen():
    contents = _make_contents(
        [
            (
                CanonicalSection.UNKNOWN,
                "ORCID",
                [
                    "Jane Doe",
                    "https://orcid.org/0000-0002-1825-0097",
                    "John Smith https://orcid.org/0000-0000-1234-5058",
                ],
            ),
            (
                CanonicalSection.REFERENCES,
                "References",
                ["Cited Author https://orcid.org/0000-0000-1234-002X"],
            ),
        ]
    )
    lines = collect_printed_orcid_lines(
        contents,
        already="John Smith 0000-0000-1234-5058",
    )

    assert lines == ["Jane Doe https://orcid.org/0000-0002-1825-0097"]


def test_unmatched_named_orcid_line_does_not_steal_previous_author():
    # If an author (Andrea M. Petersen) was omitted from the extracted author list,
    # her printed ORCID line must NOT walk up two lines and attach to Walter Schenk.
    contents = _make_contents(
        [
            (
                CanonicalSection.UNKNOWN,
                "Author Affiliations",
                [
                    "Walter Schenk Institute of Psychology",
                    "Ingo Kraus orcid.org/0000-0000-1234-3036 Institute of Psychology",
                    "Andrea M. Petersen orcid.org/0000-0000-1234-4047 Institute of Psychology",
                ],
            )
        ]
    )
    authors = [
        _author(1, "Walter", "Schenk"),
        _author(2, "Ingo", "Kraus"),
    ]

    assert AuthorOrcidHarvester(contents).harvest(authors) == 1
    assert authors[0].orcid is None
    assert authors[1].orcid == "https://orcid.org/0000-0000-1234-3036"
