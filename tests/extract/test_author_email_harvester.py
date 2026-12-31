"""AuthorEmailHarvester — corresponding-author email enrichment tests."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from bibr.models import PaperAuthor


def _make_contents_with_text(text_lines: list[str]):
    """Build a stub PaperContents-like object exposing sections and sentences as the harvester needs."""
    sentences = [
        SimpleNamespace(text=t, section_id=0, text_id=i, page_number=1)
        for i, t in enumerate(text_lines)
    ]
    sections = [SimpleNamespace(section_id=0, section_type="abstract", header="")]
    df = pd.DataFrame(
        [
            {"text_id": i, "text": t, "page_number": 1, "section_id": 0}
            for i, t in enumerate(text_lines)
        ]
    )
    return SimpleNamespace(
        sentences=sentences,
        sections=sections,
        sentences_df=df,
        detected_headers=[],
        detected_footers=[],
    )


def test_harvest_corresponding_email_from_explicit_anchor():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Title here",
            "Jane Doe, John Smith",
            "Department of X, University of Y",
            "Corresponding author: jane.doe@university.edu",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X"),
        PaperAuthor(author_id=2, given="John", family="Smith", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    jane = next(a for a in authors if a.family == "Doe")
    assert jane.email == "jane.doe@university.edu"
    assert jane.corresponding is True
    john = next(a for a in authors if a.family == "Smith")
    assert john.corresponding is False


def test_demote_when_all_authors_marked_corresponding():
    """When LLM marks every author corresponding (3+), demote all so the harvester
    can re-promote the anchored one."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(["text"])
    authors = [
        PaperAuthor(author_id=1, given="A", family="One", affiliation="x", corresponding=True),
        PaperAuthor(author_id=2, given="B", family="Two", affiliation="x", corresponding=True),
        PaperAuthor(author_id=3, given="C", family="Three", affiliation="x", corresponding=True),
    ]
    AuthorEmailHarvester(contents).demote_implausible_flags(authors)
    assert all(a.corresponding is False for a in authors)


def test_demote_preserves_single_corresponding_flag():
    """A single corresponding author is plausible — leave it alone."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(["text"])
    authors = [
        PaperAuthor(author_id=1, given="A", family="One", affiliation="x", corresponding=True),
        PaperAuthor(author_id=2, given="B", family="Two", affiliation="x"),
    ]
    AuthorEmailHarvester(contents).demote_implausible_flags(authors)
    assert authors[0].corresponding is True


def test_no_anchor_no_email_assignment():
    """When no 'Corresponding author:' anchor is present, the email is still
    assignable to the matching author (closest-distance rule), but
    corresponding=True is NOT promoted without an anchor (multi-author paper —
    a sole author with an email IS promoted, see the single-author tests)."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "One sentence first.",
            "Author One discussed the topic.",
            "Random sentence containing one@bar.edu but no anchor.",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="A", family="One", affiliation="x"),
        PaperAuthor(author_id=2, given="B", family="Two", affiliation="x"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)
    # Email may or may not be assigned depending on family-window match, but
    # corresponding flag must NOT be promoted without a marker.
    assert authors[0].corresponding is False
    assert authors[1].corresponding is False


def test_correspondence_line_email_excludes_byline_emails_in_window():
    """MDPI layout: every author's email sits in the affiliation block, with the
    '* Correspondence: <email>' line inside the same ±3-sentence window. Only the
    email named ON the marker sentence may be promoted — window proximity must
    not promote the rest (judged: 207607601421051739369458, 6 wrong flags)."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Rehabilitation Program Outcomes.",
            "Maria K. Stone Smith, Rosa Carter, Mark Landis and Hanna Clark",
            "Department of Rehabilitation Studies, Example City, USA;"
            " mkstonesmith@uni-a.edu (M.K.S.S.); mark.landis@agency-b.gov (M.L.);"
            " hclark2@students.uni-c.edu (H.C.)",
            "* Correspondence: rcarter@agency-b.gov",
        ]
    )
    authors = [
        PaperAuthor(
            author_id=1,
            given="Maria K.",
            family="Stone Smith",
            affiliation="x",
            email="mkstonesmith@uni-a.edu",
        ),
        PaperAuthor(
            author_id=2,
            given="Rosa",
            family="Carter",
            affiliation="x",
            email="rcarter@agency-b.gov",
        ),
        PaperAuthor(
            author_id=3,
            given="Mark",
            family="Landis",
            affiliation="x",
            email="mark.landis@agency-b.gov",
        ),
        PaperAuthor(
            author_id=4,
            given="Hanna",
            family="Clark",
            affiliation="x",
            email="hclark2@students.uni-c.edu",
        ),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    flags = {a.family: a.corresponding for a in authors}
    assert flags == {
        "Stone Smith": False,
        "Carter": True,
        "Landis": False,
        "Clark": False,
    }


def test_correspondence_line_with_two_emails_promotes_both():
    """Co-corresponding authors listed on the marker sentence are both promoted."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Byline emails: a.alpha@x.edu (A.A.); b.beta@y.edu (B.B.); c.gamma@z.edu (C.G.)",
            "* Correspondence: a.alpha@x.edu or b.beta@y.edu",
        ]
    )
    authors = [
        PaperAuthor(
            author_id=1, given="Ann", family="Alpha", affiliation="x", email="a.alpha@x.edu"
        ),
        PaperAuthor(author_id=2, given="Bo", family="Beta", affiliation="x", email="b.beta@y.edu"),
        PaperAuthor(
            author_id=3, given="Cy", family="Gamma", affiliation="x", email="c.gamma@z.edu"
        ),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert [a.corresponding for a in authors] == [True, True, False]


def test_marker_without_email_still_falls_back_to_window():
    """Psych-journal layout: 'Corresponding Author:' names the author, the email
    sits in an adjacent sentence. No email shares the marker sentence, so window
    proximity must keep working."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Corresponding Author: Jane Doe, Department of X",
            "E-mail: jane.doe@university.edu",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X"),
        PaperAuthor(author_id=2, given="John", family="Smith", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    jane = next(a for a in authors if a.family == "Doe")
    assert jane.email == "jane.doe@university.edu"
    assert jane.corresponding is True
    assert next(a for a in authors if a.family == "Smith").corresponding is False


def test_single_author_with_email_is_corresponding():
    """A sole author with a contact email is the de-facto corresponding author,
    marker or not (judged: ja.2013-10 envelope glyph, ja.2018-43 byline email)."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Trade Policy Reform.",
            "Arun Prasad — ap99@uni-d.edu",
        ]
    )
    authors = [
        PaperAuthor(
            author_id=1,
            given="Arun",
            family="Prasad",
            affiliation="Example University",
            email="ap99@uni-d.edu",
        )
    ]
    AuthorEmailHarvester(contents).harvest(authors)
    assert authors[0].corresponding is True


def test_single_author_without_email_stays_unflagged():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(["A paper with no contact details at all."])
    authors = [PaperAuthor(author_id=1, given="A", family="One", affiliation="x")]
    AuthorEmailHarvester(contents).harvest(authors)
    assert authors[0].corresponding is False


def test_unrelated_earlier_email_does_not_block_real_one():
    """extract-metadata-8: an editorial-office address printed before the
    corresponding author's own marker-anchored address must not be handed to
    them (by surname-window proximity), blocking the real one."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Jane Doe and John Roe",
            "Department of X",
            "Editorial office: editor@appliedthings.org",
            "Filler sentence one.",
            "Filler sentence two.",
            "Corresponding author: Jane Doe, jane.doe@uni.edu",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X", corresponding=True),
        PaperAuthor(author_id=2, given="John", family="Roe", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    jane = next(a for a in authors if a.family == "Doe")
    assert jane.email == "jane.doe@uni.edu"
    assert jane.corresponding is True
    assert next(a for a in authors if a.family == "Roe").email in (None, "")


def test_elimination_fallback_needs_marker_or_name_match():
    """extract-metadata-8: with no surname near any email (wide gap), the pure
    elimination fallback must not hand an unrelated address to the single
    corresponding author."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Editorial office: editor@appliedthings.org",
            "Filler one.",
            "Filler two.",
            "Filler three.",
            "Filler four.",
            "Filler five.",
            "Filler six.",
            "Jane Doe and John Roe",
            "Filler seven.",
            "Filler eight.",
            "Filler nine.",
            "Filler ten.",
            "Corresponding author: Jane Doe, jane.doe@uni.edu",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X", corresponding=True),
        PaperAuthor(author_id=2, given="John", family="Roe", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    jane = next(a for a in authors if a.family == "Doe")
    assert jane.email == "jane.doe@uni.edu"
    assert next(a for a in authors if a.family == "Roe").email in (None, "")


def test_fallback_with_marker_assigns_real_correspondence_address():
    """The elimination fallback is for genuine correspondence footers: a
    'Corresponding author' line plus an 'E-mail:' line, far from every
    surname, still reaches the single corresponding author."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Jane Doe and John Roe",
            "Filler one.",
            "Filler two.",
            "Filler three.",
            "Filler four.",
            "Corresponding author: Jane Doe.",
            "E-mail: jane.doe@uni.edu.",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X", corresponding=True),
        PaperAuthor(author_id=2, given="John", family="Roe", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert next(a for a in authors if a.family == "Doe").email == "jane.doe@uni.edu"
    assert next(a for a in authors if a.family == "Roe").email in (None, "")


def test_mdpi_correspondence_line_without_name_skips_affiliation_address():
    """MDPI layout: a co-author's affiliation address sits just above a
    '* Correspondence:' line that names nobody, all far below the byline.
    The strict pairing is exhaustive, so the affiliation address must not go
    to the corresponding author by elimination and block her real address."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Article",
            "Jane Doe 1,* , Ann Kim 2 , Bo Park 3 and John Roe 4",
            "1 School of Public Health, Fudan University, Shanghai 200032, China",
            "2 Department of Economics, Seoul National University, Seoul 08826, Korea",
            "3 Department of Statistics, Yonsei University, Seoul 03722, Korea",
            "4 Institute of Health Policy, Tokyo 113-8654, Japan; jroe77@u-tokyo.ac.jp (J.R.)",
            "* Correspondence: jd2020@fudan.edu.cn; Tel.: +86-21-5423-7000",
            "Received: 23 May 2020; Accepted: 23 July 2020; Published: 28 July 2020",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X", corresponding=True),
        PaperAuthor(author_id=2, given="Ann", family="Kim", affiliation="X"),
        PaperAuthor(author_id=3, given="Bo", family="Park", affiliation="X"),
        PaperAuthor(author_id=4, given="John", family="Roe", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    jane = next(a for a in authors if a.family == "Doe")
    assert jane.email == "jd2020@fudan.edu.cn"
    assert jane.corresponding is True
    assert all(a.email in (None, "") for a in authors if a.family != "Doe")


def test_strict_pairing_blocks_unrelated_earlier_email_in_fallback():
    """Elimination fallback with a strict pairing elsewhere: an editorial
    address printed before the marker line must not go to the single
    corresponding author — even with a correspondence marker in its window —
    because the marker-line pairings are exhaustive."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        ["Jane Doe and John Roe"]
        + [f"Filler {n}." for n in range(6)]
        + ["Editorial office: editor@appliedthings.org", "* Correspondence: jd77@uni.edu"]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X", corresponding=True),
        PaperAuthor(author_id=2, given="John", family="Roe", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    jane = next(a for a in authors if a.family == "Doe")
    assert jane.email == "jd77@uni.edu"
    assert jane.corresponding is True
    assert next(a for a in authors if a.family == "Roe").email in (None, "")


def test_plos_star_email_line_assigns_in_fallback():
    """PLOS '* E-mail:' footnotes carry no correspondence marker, so the
    fallback recognises the starred line itself as one."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        ["Jane Doe and John Roe"] + [f"Filler {n}." for n in range(6)] + ["* E-mail: jd77@uni.edu"]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X", corresponding=True),
        PaperAuthor(author_id=2, given="John", family="Roe", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert next(a for a in authors if a.family == "Doe").email == "jd77@uni.edu"
    assert next(a for a in authors if a.family == "Roe").email in (None, "")


@pytest.mark.parametrize(
    "rows",
    [
        ["Corresponding author: Ana Lindqvist, ana1@gmail.com, alindqvist@uni.edu"],
        ["Corresponding author: Ana Lindqvist, ana1@gmail.com", "E-mail: alindqvist@uni.edu"],
        ["Corresponding author: Ana Lindqvist, ana1@gmail.com; lindqvist.lab@uni.edu"],
    ],
)
def test_the_second_address_of_an_author_goes_to_nobody_else(rows):
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    authors = [
        PaperAuthor(author_id=1, given="Bo", family="Okafor", affiliation="X"),
        PaperAuthor(author_id=2, given="Ana", family="Lindqvist", affiliation="X"),
    ]
    AuthorEmailHarvester(
        _make_contents_with_text(["A title", "Bo Okafor, Ana Lindqvist", *rows])
    ).harvest(authors)

    assert [(a.email, a.corresponding) for a in authors] == [
        (None, False),
        ("ana1@gmail.com", True),
    ]


def test_an_address_with_the_initials_of_another_author_is_theirs():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    authors = [
        PaperAuthor(author_id=1, given="Bo K.", family="Okafor", affiliation="X"),
        PaperAuthor(author_id=2, given="Ana M.", family="Lindqvist", affiliation="X"),
    ]
    AuthorEmailHarvester(
        _make_contents_with_text(
            [
                "A title",
                "Bo K. Okafor, Ana M. Lindqvist",
                "Correspondence: ana1@uni.edu (A.M.L.); lindqvist.lab@uni.edu (B.K.O.)",
            ]
        )
    ).harvest(authors)

    assert [a.email for a in authors] == ["lindqvist.lab@uni.edu", "ana1@uni.edu"]


@pytest.mark.parametrize("short_first", [True, False])
def test_an_address_that_holds_a_short_name_by_chance_is_not_theirs(short_first):
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    addresses = ["tang@inst.example", "tang.suwlin@uni.edu"][:: 1 if short_first else -1]

    authors = [
        PaperAuthor(author_id=1, given="Bohai", family="Lin", affiliation="X"),
        PaperAuthor(author_id=2, given="Suwlin", family="Tang", affiliation="X"),
    ]
    AuthorEmailHarvester(
        _make_contents_with_text(
            [
                "A title",
                "Bohai Lin, Suwlin Tang",
                f"Correspondence: {'; '.join(addresses)}",
            ]
        )
    ).harvest(authors)

    assert [a.email for a in authors] == [None, addresses[0]]


@pytest.mark.parametrize(
    ("given", "family", "address"),
    [
        # They share the family name, or the address holds a short name by chance.
        ("Bo", "Lindqvist", "b.lindqvist@uni.edu"),
        ("Caroline", "Okafor", "caroline@uni.edu"),
        # The address names nobody.
        ("Bo", "Okafor", "xk2041@uni.edu"),
    ],
)
def test_an_address_after_another_author_s_still_goes_to_its_owner(given, family, address):
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    first = "Lindqvist" if family == "Lindqvist" else "Lin"
    authors = [
        PaperAuthor(author_id=1, given="Ana", family=first, affiliation="X"),
        PaperAuthor(author_id=2, given=given, family=family, affiliation="X"),
    ]
    AuthorEmailHarvester(
        _make_contents_with_text(
            [
                "A title",
                f"Ana {first}, {given} {family}",
                f"Corresponding authors: Ana {first}, ana.{first.lower()}@uni.edu; {given} {family}, {address}",
            ]
        )
    ).harvest(authors)

    assert [a.email for a in authors] == [f"ana.{first.lower()}@uni.edu", address]
    assert [a.corresponding for a in authors] == [True, True]


def test_lower_ranked_candidate_with_name_match_wins():
    """When the top-ranked candidate fails the gate, a lower-ranked
    candidate whose local part names them still gets the address — instead
    of the address being dropped (or going to the wrong author)."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        ["Ann Kim and Kouji Yamamoto", "Dept X; koujiy@yokohama-cu.ac.jp"]
    )
    authors = [
        PaperAuthor(author_id=1, given="Ann", family="Kim", affiliation="X"),
        PaperAuthor(author_id=2, given="Kouji", family="Yamamoto", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert next(a for a in authors if a.family == "Yamamoto").email == "koujiy@yokohama-cu.ac.jp"
    assert next(a for a in authors if a.family == "Kim").email in (None, "")


def test_two_letter_family_name_prefix_licenses_address():
    """'lixh@' for Xiaohong Li: a 2-letter family name cannot match by
    containment, but as the address's leading letters it still names her."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Mei Sun 2 , Xiaohong Li 2",
            "2 Center, Fudan; sunmei@f.edu (M.S.); lixh@fudan.edu.cn (X.L.)",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Mei", family="Sun", affiliation="X", email="sunmei@f.edu"),
        PaperAuthor(author_id=2, given="Xiaohong", family="Li", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert next(a for a in authors if a.family == "Li").email == "lixh@fudan.edu.cn"


def test_two_letter_given_token_does_not_license_address():
    """'Yu' in Yu-Zhong Zhang must not hand him the address: only the family
    name gets the 2-letter prefix rule, so a merely nearby opaque address
    stays unassigned."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Yu-Zhong Zhang and Bo Chen",
            "Dept X",
            "Filler one.",
            "Contact yuri@uni.edu for the dataset.",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Yu-Zhong", family="Zhang", affiliation="X"),
        PaperAuthor(author_id=2, given="Bo", family="Chen", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert all(a.email in (None, "") for a in authors)


def test_short_local_part_does_not_license_address():
    """A 2-letter local part ('do@' for Doe) matches by containment, but the
    affinity gate needs 3+ letters — otherwise any initial would license any
    nearby opaque address."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        ["Jane Doe and John Roe", "Dept X", "Contact do@uni.edu for details."]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X"),
        PaperAuthor(author_id=2, given="John", family="Roe", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert all(a.email in (None, "") for a in authors)


def test_strict_paired_opaque_address_assigns_despite_distance():
    """An opaque address printed on a correspondence-marker line is assigned
    to the nearby author even at a distance with no name match — the pairing
    is explicit, not proximity."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(["Jane Doe", "Dept X", "Correspondence: contact7@uni.edu"])
    authors = [PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X")]
    AuthorEmailHarvester(contents).harvest(authors)

    assert authors[0].email == "contact7@uni.edu"
    assert authors[0].corresponding is True


def test_given_name_affinity_assigns_without_marker():
    """A diminutive local part ('bathri' for Bathrinath) licenses the address
    even with no correspondence marker anywhere nearby."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Bathrinath Sankaranarayanan and John Roe",
            "Department of X",
            "Filler sentence one.",
            "Dr. S. Bathrinath can be contacted at bathri@gmail.com for samples.",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Bathrinath", family="Sankaranarayanan", affiliation="X"),
        PaperAuthor(author_id=2, given="John", family="Roe", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert next(a for a in authors if a.family == "Sankaranarayanan").email == "bathri@gmail.com"
    assert next(a for a in authors if a.family == "Roe").email in (None, "")


def test_same_sentence_pairing_still_assigns_opaque_address():
    """An address printed in the same sentence as the surname keeps the
    historical pairing behaviour (no marker, no name match)."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Jane Doe and John Roe",
            "Department of X",
            "Jane Doe, contact@lab.org, provided the samples.",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X"),
        PaperAuthor(author_id=2, given="John", family="Roe", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert next(a for a in authors if a.family == "Doe").email == "contact@lab.org"
    assert next(a for a in authors if a.family == "Doe").corresponding is False


def test_distant_opaque_email_without_marker_is_dropped():
    """Window proximity alone (surname nearby, nothing else) no longer
    licenses an opaque address — it is left unassigned, not misassigned."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Jane Doe and John Roe",
            "Department of X",
            "The reagents came from contact@lab.org in a previous study.",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation="X"),
        PaperAuthor(author_id=2, given="John", family="Roe", affiliation="X"),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert all(a.email in (None, "") for a in authors)


# --- name-paired footnote e-mails ----------------------------------------------------


def _contents_by_section(sections: list[tuple[str, list[str]]]):
    """Stub contents whose sentences are grouped into (section_type, texts) sections."""
    sentences, section_rows = [], []
    for section_id, (section_type, texts) in enumerate(sections):
        section_rows.append(
            SimpleNamespace(section_id=section_id, section_type=section_type, header="")
        )
        for text in texts:
            sentences.append(
                SimpleNamespace(
                    text=text, section_id=section_id, text_id=len(sentences), page_number=1
                )
            )
    return SimpleNamespace(sentences=sentences, sections=section_rows)


def _region_summary(**fields):
    from bibr.paper_contents import RegionSummary

    return RegionSummary(bbox=None, **fields)


def _authors(*names: tuple[str, str]) -> list[PaperAuthor]:
    return [
        PaperAuthor(author_id=i, given=given, family=family, affiliation="")
        for i, (given, family) in enumerate(names, start=1)
    ]


def _harvest(sections, authors, scope: int = 1):
    """Harvest as the extractor does: scoped to the first *scope* sections, whole paper as document.

    The first section stands for the selected front-matter block; footnotes and body
    sections after it are outside the scope, as they are in a real paper.
    """
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    if sections[0][0] != "title":
        sections = [("title", ["A Study of Things"]), *sections]
    document = _contents_by_section(sections)
    scoped = _contents_by_section(sections[:scope])
    AuthorEmailHarvester(scoped, document=document).harvest(authors)
    return authors


def test_elsevier_footnote_single_email_is_attached_and_promoted():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"), ("Omar", "Reyes"))
    _harvest(
        [
            ("title", ["A Study of Things", "Alice Lee, Hui-Kai Tan, Omar Reyes"]),
            (
                "footnote",
                [
                    "* Corresponding author at: Department of Things, Example University.",
                    "E-mail address: hk.tan@example.edu (H.K. Tan).",
                ],
            ),
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, True, False]
    assert authors[1].email == "hk.tan@example.edu"
    assert authors[0].email is None and authors[2].email is None


def test_elsevier_footnote_in_the_same_sentence_as_the_marker():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    _harvest(
        [
            ("title", ["Byline"]),
            (
                "footnote",
                [
                    "* Corresponding author. Example University.\r\nE-mail address: t@example.edu (H. Tan)."
                ],
            ),
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, True]


def test_footnote_label_after_a_telephone_number_on_the_same_line():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    _harvest(
        [
            (
                "footnote",
                [
                    "* Corresponding author. Tel.: +1 555 0100. E-mail address: t@example.edu (H.K. Tan)."
                ],
            ),
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, True]


def test_footnote_with_several_pairs_separated_by_commas_and_semicolons():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"), ("Omar", "Reyes"), ("Mia", "Novak"))
    _harvest(
        [
            ("title", ["Byline"]),
            (
                "footnote",
                [
                    "* Corresponding authors.",
                    "E-mail addresses: lee@example.org (A. Lee), t@example.org (H.K. Tan); "
                    "mnovak@example.org (M. Novak).",
                ],
            ),
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [True, True, False, True]
    assert authors[3].email == "mnovak@example.org"
    assert authors[2].email is None


@pytest.mark.parametrize(
    "printed",
    ["H.-K. Tan", "H.K. Tan", "HK Tan", "H. K. Tan", "H. Tan", "Hui-Kai Tan", "Hui Kai Tan"],
)
def test_footnote_initials_variants_match_the_author(printed):
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    _harvest(
        [
            (
                "footnote",
                ["* Corresponding author.", f"E-mail address: x@example.org ({printed})."],
            ),
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, True]


@pytest.mark.parametrize("printed", ["M. Tan", "H.K. Lim", "Tan"])
def test_footnote_with_conflicting_initials_or_another_surname_attaches_nothing(printed):
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    _harvest(
        [
            ("title", ["A Study of Things"]),
            (
                "footnote",
                ["* Corresponding author.", f"E-mail address: x@example.org ({printed})."],
            ),
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, False]
    assert [a.email for a in authors] == [None, None]


def test_footnote_with_two_authors_named_tan_is_ambiguous_and_fails_closed():
    authors = _authors(("Hui-Kai", "Tan"), ("Hao-Kun", "Tan"), ("Alice", "Lee"))
    _harvest(
        [
            ("footnote", ["* Corresponding author.", "E-mail address: x@example.org (H.K. Tan)."]),
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, False, False]
    assert [a.email for a in authors] == [None, None, None]


def test_footnote_with_two_tans_is_resolved_by_conflicting_initials():
    authors = _authors(("Hui-Kai", "Tan"), ("Mei", "Tan"), ("Alice", "Lee"))
    _harvest(
        [
            ("footnote", ["* Corresponding author.", "E-mail address: x@example.org (H.K. Tan)."]),
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [True, False, False]


def test_footnote_pair_without_a_correspondence_phrase_attaches_but_does_not_flag():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    _harvest(
        [
            (
                "footnote",
                ["1 Present address: Example University.", "E-mail: x@example.org (H.K. Tan)."],
            ),
            ("body", ["The estimate corresponds to the mean."]),
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, False]
    assert [a.email for a in authors] == [None, "x@example.org"]


def test_footnote_pair_does_not_overwrite_or_steal_an_address():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    authors[1].email = "own@example.org"
    authors[0].email = "x@example.org"
    _harvest(
        [
            ("footnote", ["* Corresponding author.", "E-mail address: x@example.org (H.K. Tan)."]),
        ],
        authors,
    )
    assert authors[1].email == "own@example.org"
    assert authors[1].corresponding is False


def test_footnote_pair_marks_an_author_whose_address_the_llm_already_attached():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    authors[1].email = "t@example.org"
    _harvest(
        [
            ("footnote", ["* Corresponding author.", "E-mail address: t@example.org (H.K. Tan)."]),
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, True]


def test_footnote_outside_the_front_matter_scope_is_still_read():
    """The extractor scopes the harvester to the front-matter block; the footnote lives elsewhere."""
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    paper = [
        ("title", ["A Study of Things", "Alice Lee, Hui-Kai Tan"]),
        ("references", ["1. Doe J. A thing. 2020."]),
        ("footnote", ["* Corresponding author.", "E-mail address: t@example.org (H.K. Tan)."]),
    ]
    _harvest(paper, authors)
    assert [a.corresponding for a in authors] == [False, True]
    assert authors[1].email == "t@example.org"


def test_no_footnote_changes_nothing():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    _harvest(
        [("title", ["A Study of Things", "Alice Lee, Hui-Kai Tan"]), ("body", ["Some text."])],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, False]
    assert [a.email for a in authors] == [None, None]


def test_singular_marker_with_several_pairs_attaches_all_and_flags_none():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"), ("Omar", "Reyes"))
    _harvest(
        [
            (
                "footnote",
                [
                    "* Corresponding author at: Department of Things, Example University.",
                    "E-mail addresses: alee@example.org (A. Lee), hktan@example.org (H.-K. Tan), "
                    "oreyes@example.org (O. Reyes).",
                ],
            ),
        ],
        authors,
    )
    assert [a.email for a in authors] == [
        "alee@example.org",
        "hktan@example.org",
        "oreyes@example.org",
    ]
    assert not any(a.corresponding for a in authors)


def test_singular_marker_with_one_pair_flags_that_author():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"), ("Omar", "Reyes"))
    _harvest(
        [
            (
                "footnote",
                ["* Corresponding author.", "E-mail address: hktan@example.org (H.-K. Tan)."],
            )
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, True, False]
    assert authors[1].email == "hktan@example.org"


def test_plural_marker_with_several_pairs_flags_each_paired_author():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"), ("Omar", "Reyes"))
    _harvest(
        [
            (
                "footnote",
                [
                    "* Corresponding authors.",
                    "E-mail addresses: alee@example.org (A. Lee), oreyes@example.org (O. Reyes).",
                ],
            ),
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [True, False, True]


def test_footnote_does_not_add_a_second_flag_next_to_an_llm_flagged_author():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"), ("Omar", "Reyes"))
    authors[0].corresponding = True
    _harvest(
        [
            (
                "footnote",
                ["* Corresponding author.", "E-mail address: hktan@example.org (H.-K. Tan)."],
            )
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [True, False, False]
    assert authors[1].email == "hktan@example.org"  # still attached


def test_footnote_keeps_the_flag_when_the_paired_author_is_the_flagged_one():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    authors[1].corresponding = True
    _harvest(
        [
            (
                "footnote",
                ["* Corresponding author.", "E-mail address: hktan@example.org (H.-K. Tan)."],
            )
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, True]
    assert authors[1].email == "hktan@example.org"


def test_footnote_does_not_add_a_second_flag_next_to_a_marker_sentence_flag():
    """An in-scope "* Correspondence: x@y" line flags its author; the footnote adds nobody."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"), ("Omar", "Reyes"))
    authors[0].email = "alee@example.org"
    sections = [
        ("title", ["A Study of Things", "* Correspondence: alee@example.org"]),
        ("footnote", ["* Corresponding author.", "E-mail address: hktan@example.org (H.-K. Tan)."]),
    ]
    AuthorEmailHarvester(
        _contents_by_section(sections[:1]), document=_contents_by_section(sections)
    ).harvest(authors)
    assert [a.corresponding for a in authors] == [True, False, False]
    assert authors[1].email == "hktan@example.org"


def test_body_prose_with_a_mid_sentence_correspondence_phrase_flags_nobody():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    _harvest(
        [
            (
                "body",
                [
                    "We ran a multiple correspondence analysis and report the first axis "
                    "(e-mail: hk@example.org (H.K. Tan)).",
                ],
            )
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, False]


def test_body_sentence_that_opens_with_correspondence_analysis_flags_nobody():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    _harvest(
        [
            (
                "body",
                [
                    "Correspondence analysis was applied to the table.",
                    "E-mail address: hk@example.org (H.K. Tan).",
                ],
            )
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, False]


@pytest.mark.parametrize(
    ("given", "printed"),
    [
        ("Hendrik Jan", "H. de Vries"),  # lower-case particle is not an initial
        ("Hendrik van", "H.J. de Vries"),  # particle left in the given name
        ("Łukasz", "Ł. de Vries"),  # transliterated letters fold the same on both sides
        ("Søren", "S. de Vries"),
    ],
)
def test_footnote_particles_and_transliterated_letters(given, printed):
    authors = _authors(("Alice", "Lee"), (given, "de Vries"))
    _harvest(
        [("footnote", ["* Corresponding author.", f"E-mail address: x@example.org ({printed})."])],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, True]


def test_footnote_surname_with_a_stroked_letter_folds_to_ascii():
    authors = _authors(("Piotr", "Wałęsa"), ("Alice", "Lee"))
    _harvest(
        [("footnote", ["* Corresponding author.", "E-mail address: p@example.org (P. Walesa)."])],
        authors,
    )
    assert [a.corresponding for a in authors] == [True, False]


def test_footnote_pass_with_many_authors_is_fast():
    import time

    names = [(f"Given{i}", f"Family{i}") for i in range(800)]
    authors = _authors(*names)
    footnote = [
        "* Corresponding author.",
        "E-mail address: x@example.org (G. Family799).",
        *[f"E-mail: u{i}@example.org (G. Nobody{i})." for i in range(200)],
    ]
    started = time.perf_counter()
    _harvest([("title", ["Byline"]), ("footnote", footnote)], authors)
    assert time.perf_counter() - started < 1.0
    assert authors[799].email == "x@example.org"


def test_footnote_address_does_not_displace_a_marker_sentence_address():
    """A phrase-less footnote pair must not take the address an in-scope marker line gives."""
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    _harvest(
        [
            ("title", ["Alice Lee, Hui-Kai Tan", "* Correspondence: hk.tan@uni.example.edu"]),
            (
                "footnote",
                [
                    "E-mail addresses: tan.hk@mail.example.com (H.K. Tan), alee@example.org (A. Lee)."
                ],
            ),
        ],
        authors,
    )
    assert authors[1].email == "hk.tan@uni.example.edu"
    assert [a.corresponding for a in authors] == [False, True]
    assert authors[0].email == "alee@example.org"  # still attached: Lee had no address


def test_in_scope_correspondence_address_that_names_no_one_is_flagged_via_the_footnote_pair():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"), ("Omar", "Reyes"))
    _harvest(
        [
            (
                "title",
                [
                    "Alice Lee, Hui-Kai Tan, Omar Reyes",
                    "First abstract sentence.",
                    "Second abstract sentence.",
                    "Third abstract sentence.",
                    "Fourth abstract sentence.",
                    "Correspondence to: x@example.org",
                ],
            ),
            ("footnote", ["E-mail address: x@example.org (H.K. Tan)."]),
        ],
        authors,
    )
    assert authors[1].email == "x@example.org"
    assert [a.corresponding for a in authors] == [False, True, False]


def test_body_sentence_that_opens_with_correspondence_between_flags_nobody():
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    _harvest(
        [
            (
                "body",
                [
                    "Correspondence between the two raters was high.",
                    "Coding was checked by a second rater (e-mail: hk@example.org (H.K. Tan)).",
                ],
            )
        ],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, False]


@pytest.mark.parametrize(
    "opener",
    [
        "Correspondence: hk@example.org",
        "*Correspondence:",
        "Correspondence to Department of Things.",
        "Correspondence concerning this article should be addressed to the author.",
        "Correspondence should be addressed to Department of Things.",
    ],
)
def test_correspondence_used_as_a_label_still_counts(opener):
    authors = _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"))
    _harvest(
        [("footnote", [opener, "E-mail address: t@example.org (H.K. Tan)."])],
        authors,
    )
    assert [a.corresponding for a in authors] == [False, True]


# --- a bare corresponding marker next to an address ----------------------------------


def _harvest_all(sections, authors):
    """Harvest with every section inside the front-matter scope."""
    return _harvest(sections, authors, scope=len(sections))


def _flags(authors):
    return [a.corresponding for a in authors]


def _trio():
    return _authors(("Alice", "Lee"), ("Hui-Kai", "Tan"), ("Omar", "Reyes"))


_TRIO_BYLINE = "Alice Lee, Hui-Kai Tan, Omar Reyes"


@pytest.mark.parametrize("glyph", ["*", "∗", "⁎", "\\(^{*}\\)"])
@pytest.mark.parametrize("label", ["", "E-mail: ", "Email: ", "E-mail address: "])
def test_bare_glyph_before_an_owned_address_flags_the_owner(glyph, label):
    authors = _trio()
    _harvest([("title", [_TRIO_BYLINE, f"{glyph} {label}hk.tan@example.org"])], authors, scope=1)
    assert authors[1].email == "hk.tan@example.org"
    assert _flags(authors) == [False, True, False]


def test_bare_glyph_without_a_space_and_mid_sentence_still_flags():
    authors = _trio()
    _harvest(
        [
            (
                "title",
                [_TRIO_BYLINE, "\\(^{*}\\)hk.tan@example.org Data availability: all in the paper"],
            )
        ],
        authors,
    )
    assert _flags(authors) == [False, True, False]
    authors = _trio()
    _harvest([("title", [_TRIO_BYLINE, "Received: May 3, 2021 * hk.tan@example.org"])], authors)
    assert _flags(authors) == [False, True, False]


@pytest.mark.parametrize(
    "line",
    [
        "* E-mail: alee@example.org (AL); hk.tan@example.org (HKT)",
        "* alee@example.org (AL); hk.tan@example.org (HKT)",
        "* alee@example.org; hk.tan@example.org",
        "* alee@example.org and hk.tan@example.org",
    ],
)
def test_bare_glyph_list_with_two_addresses_flags_both_owners(line):
    authors = _trio()
    authors[0].email = "alee@example.org"  # attached upstream
    authors[1].email = "hk.tan@example.org"
    _harvest_all([("title", [_TRIO_BYLINE]), ("unknown", [line])], authors)
    assert _flags(authors) == [True, True, False]
    assert [a.email for a in authors] == ["alee@example.org", "hk.tan@example.org", None]


def test_glyph_not_directly_before_an_address_flags_nobody():
    for line in (
        "* These authors contributed equally. E-mail: hk.tan@example.org",
        "* Equal contribution",
        "† hk.tan@example.org",
        "‡ E-mail: hk.tan@example.org",
    ):
        authors = _trio()
        _harvest([("title", [_TRIO_BYLINE, line])], authors)
        assert _flags(authors) == [False, False, False], line


def test_separate_glyph_lines_for_different_owners_are_left_alone():
    authors = _trio()
    _harvest(
        [("title", [_TRIO_BYLINE, "* alee@example.org", "* hk.tan@example.org"])],
        authors,
    )
    assert _flags(authors) == [False, False, False]


def test_bare_glyph_list_naming_every_author_is_not_flagged():
    authors = _trio()
    for author, address in zip(
        authors, ["alee@example.org", "hk.tan@example.org", "oreyes@example.org"], strict=True
    ):
        author.email = address
    _harvest_all(
        [
            ("title", [_TRIO_BYLINE]),
            (
                "unknown",
                ["* alee@example.org (AL); hk.tan@example.org (HKT); oreyes@example.org (OR)"],
            ),
        ],
        authors,
    )
    assert _flags(authors) == [False, False, False]


@pytest.mark.parametrize(
    ("byline", "expected"),
    [
        ("Alice Lee*, Hui-Kai Tan, Omar Reyes", [False, False, False]),
        ("Alice Lee1, Hui-Kai Tan1,*, Omar Reyes2", [False, True, False]),
        ("Alice Lee, Hui-Kai Tan\\(^{1,*}\\), Omar Reyes", [False, True, False]),
        ("Alice Lee, Hui-Kai Tan, Omar Reyes", [False, True, False]),
    ],
)
def test_a_star_after_other_names_in_the_byline_must_agree_with_the_owner(byline, expected):
    authors = _trio()
    _harvest([("title", [byline, "* E-mail: hk.tan@example.org"])], authors)
    assert _flags(authors) == expected


@pytest.mark.parametrize(
    ("byline", "expected"),
    [
        ("Alice Lee, Hui-Kai TanID1  *, Omar Reyes", [False, True, False]),
        ("Alice LeeID1  *, Hui-Kai Tan, Omar Reyes", [False, False, False]),
        ("Alice Lee1\u2021, Hui-Kai Tan2\u00a4  *, Omar Reyes", [False, True, False]),
    ],
)
def test_byline_stars_are_read_through_orcid_badge_text_and_footnote_symbols(byline, expected):
    authors = _trio()
    _harvest([("title", [byline, "* E-mail: hk.tan@example.org"])], authors)
    assert _flags(authors) == expected


def test_byline_guard_only_blocks_an_owner_seen_without_the_star():
    """A name the extraction ran together is not read, so it cannot be blocked by the others'
    stars: every owner whose name is not positively seen unstarred keeps the flag."""
    authors = _trio()
    authors[0].email = "alee@example.org"  # attached upstream
    _harvest(
        [("title", ["AliceLee *, Hui-Kai Tan *, Omar Reyes *", "* E-mail: alee@example.org"])],
        authors,
    )
    assert _flags(authors) == [True, False, False]


def test_byline_guard_ignores_a_surname_shared_by_two_authors():
    authors = _authors(("Alice", "Tan"), ("Hui-Kai", "Tan"), ("Omar", "Reyes"))
    authors[1].email = "hk.tan@example.org"
    _harvest(
        [
            (
                "title",
                ["Alice Tan, Hui-Kai Tan, Omar Reyes*", "* E-mail: hk.tan@example.org"],
            )
        ],
        authors,
    )
    assert _flags(authors) == [False, True, False]


def test_bare_glyph_is_not_added_next_to_a_different_flagged_author():
    authors = _trio()
    authors[0].corresponding = True  # flagged upstream
    _harvest([("title", [_TRIO_BYLINE, "* E-mail: hk.tan@example.org"])], authors)
    assert _flags(authors) == [True, False, False]


def test_bare_glyph_next_to_the_same_flagged_author_changes_nothing():
    authors = _trio()
    authors[1].corresponding = True
    _harvest([("title", [_TRIO_BYLINE, "* E-mail: hk.tan@example.org"])], authors)
    assert _flags(authors) == [False, True, False]


def test_bare_glyph_on_an_unowned_address_flags_nobody():
    authors = _trio()
    _harvest([("title", [_TRIO_BYLINE, "* E-mail: office@example.org"])], authors)
    assert [a.email for a in authors] == [None, None, None]
    assert _flags(authors) == [False, False, False]


def test_bare_glyph_reads_a_later_in_scope_section():
    authors = _trio()
    _harvest_all(
        [("title", [_TRIO_BYLINE]), ("unknown", ["* E-mail: hk.tan@example.org"])], authors
    )
    assert _flags(authors) == [False, True, False]


def _marker_pass(authors, *lines):
    """Run only the marker pass over *lines* (one sentence each), after the other rules."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    document = _contents_by_section([("title", [_TRIO_BYLINE, *lines])])
    AuthorEmailHarvester(document, document=document)._flag_from_marker_glyphs(
        authors, document.sentences
    )
    return authors


def test_star_list_flags_its_owners_and_never_assigns_or_moves_an_address():
    authors = _trio()
    authors[0].email = "alee@example.org"
    authors[1].email = "hk.tan@example.org"
    _marker_pass(
        authors, "* E-mail: alee@example.org (AL); hk.tan@example.org (HKT); office@example.org"
    )
    assert [a.email for a in authors] == ["alee@example.org", "hk.tan@example.org", None]
    assert _flags(authors) == [True, True, False]


def test_star_before_an_address_nobody_holds_does_not_assign_it_even_by_local_part():
    authors = _trio()
    _marker_pass(authors, "* E-mail: oreyes@example.org")
    assert [a.email for a in authors] == [None, None, None]
    assert _flags(authors) == [False, False, False]


def test_a_correspondence_label_without_a_glyph_is_not_read_by_the_marker_pass():
    authors = _trio()
    _marker_pass(authors, "Corresponding author: Example Institute. oreyes@example.org.")
    assert [a.email for a in authors] == [None, None, None]
    assert _flags(authors) == [False, False, False]


def test_star_list_is_added_to_an_owner_who_is_already_flagged():
    authors = _trio()
    authors[0].email = "alee@example.org"
    authors[1].email = "hk.tan@example.org"
    authors[0].corresponding = True  # flagged upstream, and listed too
    _marker_pass(authors, "* E-mail: alee@example.org (AL); hk.tan@example.org (HKT)")
    assert _flags(authors) == [True, True, False]


def test_star_list_is_not_added_when_a_listed_owner_is_not_the_flagged_author():
    authors = _trio()
    authors[0].email = "alee@example.org"
    authors[1].email = "hk.tan@example.org"
    authors[2].corresponding = True  # flagged upstream, not in the list
    _marker_pass(authors, "* E-mail: alee@example.org (AL); hk.tan@example.org (HKT)")
    assert _flags(authors) == [False, False, True]


def test_the_marker_pass_only_sets_flags_in_a_whole_harvest(monkeypatch):
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    sections = [
        ("title", [_TRIO_BYLINE]),
        ("unknown", ["* E-mail: alice.lee@example.org (AL); hk.tan@example.org (HKT)"]),
    ]
    with_pass = _trio()
    _harvest_all(sections, with_pass)
    monkeypatch.setattr(AuthorEmailHarvester, "_flag_from_marker_glyphs", lambda *args: None)
    without_pass = _trio()
    _harvest_all(sections, without_pass)
    assert [a.email for a in with_pass] == [a.email for a in without_pass]
    assert [a.email for a in with_pass] == ["alice.lee@example.org", "hk.tan@example.org", None]
    assert _flags(without_pass) == [False, False, False]
    assert _flags(with_pass) == [True, True, False]


_SERIES_BYLINE = "Alice Lee∗ Hui-Kai Tan† Omar Reyes‡"


def _trio_with_addresses():
    authors = _trio()
    authors[0].email = "alee@example.org"
    authors[1].email = "hk.tan@example.org"
    authors[2].email = "oreyes@example.org"
    return authors


def test_a_star_that_only_starts_a_footnote_symbol_series_is_not_corresponding():
    authors = _trio_with_addresses()
    line = "∗alee@example.org †hk.tan@example.org ‡oreyes@example.org"
    _harvest_all([("title", [_SERIES_BYLINE]), ("unknown", [line])], authors)
    assert _flags(authors) == [False, False, False]


def test_a_footnote_symbol_series_split_over_sentences_is_not_corresponding():
    authors = _trio_with_addresses()
    _harvest_all(
        [
            ("title", [_SERIES_BYLINE]),
            (
                "unknown",
                [
                    "∗alee@example.org",
                    "†hk.tan@example.org",
                    "‡ E-mail: oreyes@example.org",
                ],
            ),
        ],
        authors,
    )
    assert _flags(authors) == [False, False, False]


@pytest.mark.parametrize("symbol", ["†", "‡", "§", "¶", "‖", "\\(^{\\dagger}\\)"])
def test_any_series_symbol_before_another_address_stops_the_star(symbol):
    authors = _trio_with_addresses()
    _marker_pass(authors, f"* alee@example.org {symbol} E-mail: hk.tan@example.org")
    assert _flags(authors) == [False, False, False]


def test_a_star_stays_corresponding_when_a_dagger_does_not_precede_an_address():
    authors = _trio_with_addresses()
    _marker_pass(
        authors,
        "† These authors contributed equally.",
        "* E-mail: alee@example.org",
        "† Current address: Example Institute, 5 Main Street",
    )
    assert _flags(authors) == [True, False, False]


def test_an_envelope_is_still_read_next_to_a_footnote_series():
    authors = _trio_with_addresses()
    _marker_pass(authors, "✉ alee@example.org", "† hk.tan@example.org")
    assert _flags(authors) == [True, False, False]


def test_a_star_is_not_added_to_an_owner_whose_address_names_another_author():
    authors = _trio()
    authors[0].email = "hk.tan@example.org"  # attached to the wrong author upstream
    _marker_pass(authors, "* E-mail: hk.tan@example.org")
    assert _flags(authors) == [False, False, False]


def test_a_star_still_flags_an_owner_whose_address_names_nobody():
    authors = _trio()
    authors[0].email = "corresponding.office@example.org"
    _marker_pass(authors, "* E-mail: corresponding.office@example.org")
    assert _flags(authors) == [True, False, False]


def test_a_list_keeps_the_owner_the_address_fits_and_drops_the_misattached_one():
    authors = _trio()
    authors[0].email = "hk.tan@example.org"  # wrong owner
    authors[2].email = "oreyes@example.org"
    _marker_pass(authors, "* E-mail: hk.tan@example.org; oreyes@example.org")
    assert _flags(authors) == [False, False, True]


@pytest.mark.parametrize(
    "line",
    [
        "* E-mail addresses: alee@example.org (A. Lee), hk.tan@example.org (H.-K. Tan)",
        "* E-mail: alee@example.org (Alice Lee) and hk.tan@example.org (Hui-Kai Tan)",
        "* E-mail: alee@example.org (A. Lee); hk.tan@example.org (H.-K. Tan)",
    ],
)
def test_a_list_cut_short_by_a_parenthetical_that_is_not_initials_flags_nobody(line):
    authors = _trio_with_addresses()
    _harvest_all([("title", [_TRIO_BYLINE]), ("unknown", [line])], authors)
    assert _flags(authors) == [False, False, False]


def test_a_complete_list_followed_by_other_text_without_an_address_still_flags():
    authors = _trio_with_addresses()
    _marker_pass(
        authors, "* E-mail: alee@example.org (AL); hk.tan@example.org (HKT). Funding: none"
    )
    assert _flags(authors) == [True, True, False]


def test_marker_rules_leave_a_paper_without_authors_alone():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    document = _contents_by_section([("title", ["* E-mail: hk.tan@example.org"])])
    AuthorEmailHarvester(document, document=document).harvest([])


def test_taylor_and_francis_uppercase_contact_block_flags_and_backfills_opaque_email():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Global Health Action Study",
            "Jane Doe, Ann Kim and Bo Park",
            "CONTACT Ann Kim ak991@uni.edu Department of Public Health, Stockholm",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation=""),
        PaperAuthor(author_id=2, given="Ann", family="Kim", affiliation=""),
        PaperAuthor(author_id=3, given="Bo", family="Park", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert [a.corresponding for a in authors] == [False, True, False]
    assert authors[1].email == "ak991@uni.edu"


def test_lowercase_prose_contact_does_not_flag_corresponding():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Study of Social Behavior",
            "Jane Doe, Ann Kim and Bo Park",
            "Participants had daily contact with Ann Kim during interviews.",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Jane", family="Doe", affiliation=""),
        PaperAuthor(author_id=2, given="Ann", family="Kim", affiliation=""),
        PaperAuthor(author_id=3, given="Bo", family="Park", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert [a.corresponding for a in authors] == [False, False, False]


def test_nature_communications_back_matter_correspondence_flags_recipients_and_skips_refs():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    doc = _contents_by_section(
        [
            ("title", ["Neural dynamics in perception", "Alice Lee, Hui-Kai Tan, Omar Reyes"]),
            (
                "acknowledgment",
                [
                    "Correspondence and requests for materials should be addressed to "
                    "Hui-Kai Tan or Omar Reyes."
                ],
            ),
            (
                "references",
                ["Correspondence should be addressed to Alice Lee (2020)."],
            ),
        ]
    )
    # Simulate scoped front matter containing only page-1 sentences while document has back matter.
    scoped = _contents_by_section(
        [("title", ["Neural dynamics in perception", "Alice Lee, Hui-Kai Tan, Omar Reyes"])]
    )
    authors = _trio()
    AuthorEmailHarvester(scoped, document=doc).harvest(authors)

    assert _flags(authors) == [False, True, True]


def _late_contacts(authors, lines, *, header="", section_type="endnote", title="Study of tides"):
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    doc = _contents_by_section([("title", [title]), (section_type, lines)])
    doc.sections[1].header = header
    for row in doc.sentences[1:]:
        row.page_number = 8
    scoped = _contents_by_section([("title", [title])])
    AuthorEmailHarvester(scoped, document=doc).harvest(authors)


def test_dotted_recipients_must_each_identify_one_author():
    authors = _authors(("Jia-Hui", "Li"), ("Mei", "Li"), ("Şule", "Yılmaz"))
    _late_contacts(authors, ["Correspondence should be addressed to J.-H.L. or S.Y."])
    assert _flags(authors) == [True, False, True]

    authors = _authors(("Jia-Hui", "Li"), ("Jin", "Liu"), ("Şule", "Yılmaz"))
    _late_contacts(authors, ["Correspondence should be addressed to J.L. or S.Y."])
    assert _flags(authors) == [False, False, False]


def test_degree_is_not_a_dotted_recipient_list():
    authors = _authors(("Min", "Deng"), ("Mina", "Reed"))
    _late_contacts(authors, ["Address correspondence to Mina Reed, M.D., Ph.D."])
    assert _flags(authors) == [False, True]


def test_late_correspondence_header_associates_each_full_name_with_its_own_entry():
    authors = _authors(("Jia-Hui", "Li"), ("Mei", "Li"), ("Márta", "Kovács"))
    _late_contacts(
        authors,
        [
            "Mei Li − Polar Institute, Lagos; E-mail: office@ polar.example",
            "Marta Kovacs − Lunar Institute, Oslo;",
            "Email: mk@lunar.example",
        ],
        header="Corresponding Authors",
    )
    assert _flags(authors) == [False, True, True]
    assert [a.email for a in authors] == [None, "office@polar.example", "mk@lunar.example"]


def test_selected_late_biography_does_not_hide_the_correspondence_section_on_that_page():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    doc = _contents_by_section(
        [
            ("title", [_TRIO_BYLINE, "Correspondence: Alice Lee, wrong@outside.example"]),
            ("footnote", ["Hui-Kai Tan − West College; Email: contact@west.example"]),
            ("footnote", ["Omar Reyes − North University"]),
        ]
    )
    doc.sections[1].header = "Corresponding author"
    doc.sections[2].header = "Authors"
    doc.sentences[2].page_number = doc.sentences[3].page_number = 9
    scoped = SimpleNamespace(sections=doc.sections, sentences=[doc.sentences[0], doc.sentences[3]])
    authors = _trio()
    AuthorEmailHarvester(scoped, document=doc).harvest(authors)
    assert _flags(authors) == [False, True, False]
    assert [a.email for a in authors] == [None, "contact@west.example", None]


def test_merged_correspondence_note_keeps_earlier_addresses_without_promoting_them():
    authors = _trio()
    _harvest(
        [
            (
                "title",
                [
                    _TRIO_BYLINE,
                    "West University; lee@west.org * Correspondence: tan@east.org",
                ],
            ),
        ],
        authors,
    )
    assert [a.email for a in authors] == ["lee@west.org", "tan@east.org", None]
    assert _flags(authors) == [False, True, False]


def test_distinct_labelled_notes_can_share_a_sentence():
    authors = _trio()
    _harvest(
        [("title", [_TRIO_BYLINE, "CONTACT lee@west.org * Correspondence: tan@east.org"])],
        authors,
    )
    assert _flags(authors) == [True, True, False]


@pytest.mark.parametrize(
    "note",
    [
        "* Correspondence: desk@east.org",
        "*CORRESPONDENCE\nHui-Kai Tan\ndesk@east.org †Present address: Alice Lee, West University",
    ],
)
def test_correspondence_star_takes_precedence_over_a_nearby_surname(note):
    authors = _trio()
    authors[1].corresponding = True
    _harvest(
        [("title", ["Alice Lee, Hui-Kai Tan*, Omar Reyes", note])],
        authors,
    )
    assert [a.email for a in authors] == [None, "desk@east.org", None]
    assert _flags(authors) == [False, True, False]


def test_one_unclaimed_address_remains_for_two_starred_recipients():
    authors = _trio()
    authors[2].corresponding = True
    authors[2].email = "oreyes@north.org"
    _harvest(
        [
            (
                "title",
                [
                    "Alice Lee, Hui-Kai Tan*, Omar Reyes*",
                    "* Correspondence: Desk@east.org or oreyes@north.org",
                ],
            ),
        ],
        authors,
    )
    assert [a.email for a in authors] == [None, "Desk@east.org", "oreyes@north.org"]
    assert _flags(authors) == [False, True, True]


@pytest.mark.parametrize(
    "address",
    [
        "desk@east.org (A.L.)",
        "desk@east.org (A. Lee)",
        "alice.lee@west.org",
        "desk@east.org or b@east.org",
    ],
)
def test_star_pairing_rejects_another_named_contact_or_ambiguous_directory(address):
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    authors = _trio()
    authors[1].corresponding = True
    lines = ["Alice Lee, Hui-Kai Tan*, Omar Reyes", "* Correspondence: " + address]
    AuthorEmailHarvester._match_starred_contact(
        authors, _contents_by_section([("title", lines)]).sentences
    )
    assert all(not a.email for a in authors)


@pytest.mark.parametrize("separator", ["\n", None])
def test_single_corresponding_star_distinguishes_named_email_directory(separator):
    authors = _trio()
    lines = [
        "* Corresponding author.",
        "E-mail addresses: opaque@west.org (A. Lee), desk@east.org (H.-K. Tan), "
        "oreyes@north.org (O. Reyes).",
    ]
    if separator:
        lines = [separator.join(lines)]
    _harvest([("title", ["Alice Lee a, Hui-Kai Tan a,b,* and Omar Reyes c", *lines])], authors)
    assert [a.email for a in authors] == ["opaque@west.org", "desk@east.org", "oreyes@north.org"]
    assert _flags(authors) == [False, True, False]


@pytest.mark.parametrize(
    "sentence",
    [
        "English vowels have complex letter-sound correspondences.",
        "Each letter corresponds to one sound.",
        "The scores corresponded to those of the parents.",
    ],
)
def test_the_abstract_adds_no_correspondence_cue(sentence):
    authors = _trio()
    _harvest_all(
        [
            (
                "title",
                [
                    "Alice Lee a*, Hui-Kai Tan b and Omar Reyes c",
                    "* Corresponding author: Alice Lee, Department of Law, West University.",
                    "E-mail addresses: opaque@west.org (A. Lee), desk@east.org (H.-K. Tan), "
                    "oreyes@north.org (O. Reyes).",
                ],
            ),
            ("abstract", [sentence]),
        ],
        authors,
    )
    assert [a.email for a in authors] == ["opaque@west.org", "desk@east.org", "oreyes@north.org"]
    assert _flags(authors) == [True, False, False]


@pytest.mark.parametrize("label", ["Correspondences:", "Correspondences should be sent to"])
def test_a_plural_label_is_a_correspondence_cue(label):
    from bibr.extract.author_email_harvester import has_correspondence_cue

    assert has_correspondence_cue(f"{label} tan@east.org")


@pytest.mark.parametrize(
    "heading",
    ["* Corresponding authors.", "* Corresponding author. ** Corresponding author."],
)
def test_plural_or_repeated_correspondence_cues_cover_multiple_named_addresses(heading):
    authors = _trio()
    _harvest(
        [
            (
                "title",
                [
                    _TRIO_BYLINE,
                    heading + " E-mail addresses: lee@west.org (A. Lee), tan@east.org (H.-K. Tan).",
                ],
            ),
        ],
        authors,
    )
    assert _flags(authors) == [True, True, False]


@pytest.mark.parametrize(
    ("text", "email"),
    [
        ("Dr Hui-Kai Tan, East College; E-mail: hktan@college. edu.", "hktan@college.edu"),
        ("Dr Hui-Kai Tan, East College; E-mail: hktan@college. ac.uk", "hktan@college.ac.uk"),
        ("Hui-Kai Tan, School of Arts. Email: hui. tan@uni.example.", "hui.tan@uni.example"),
    ],
)
def test_late_address_for_correspondence_can_restore_line_wrapped_addresses(text, email):
    authors = _trio()
    _late_contacts(authors, ["ADDRESS FOR CORRESPONDENCE: " + text], section_type="coi")
    assert _flags(authors) == [False, True, False]
    assert authors[1].email == email


@pytest.mark.parametrize(
    ("text", "header", "section_type"),
    [
        ("Alice Lee − West College. Email: contact@college.org", "Authors", "endnote"),
        (
            "Alice Lee − West College. Email: contact@college.org",
            "Corresponding author",
            "references",
        ),
        ("Some correspondence: Alice Lee, Email: contact@college.org", "", "body"),
        ("Address for correspondence: A. Lee, Email: contact@college.org", "", "body"),
    ],
)
def test_late_contact_requires_unambiguous_name_and_address(text, header, section_type):
    authors = _trio()
    _late_contacts(authors, [text], header=header, section_type=section_type)
    assert all(not a.email and not a.corresponding for a in authors)


def test_an_address_that_stops_early_gets_the_end_that_the_page_prints():
    authors = _trio()
    authors[0].email, authors[1].email, authors[2].email = "lee@west-uni", "tan@east", "oreyes@lab"
    rows = ["Email: lee@west-uni. de", "tan@east.org or tan@east.edu", "oreyes@laboratory.org"]
    _harvest([("title", [_TRIO_BYLINE]), ("endnote", rows)], authors)

    # Two printed addresses go on from the second one, none from the third.
    assert [a.email for a in authors] == ["lee@west-uni.de", "tan@east", "oreyes@lab"]


def test_no_space_repair_across_a_title_or_sentence_break():
    from bibr.extract.author_email_harvester import _repair_wrapped_emails

    text = "Email: Dr. lee@uni.fr. in this document, contact J. zhou@uni.org"
    assert _repair_wrapped_emails(text) == text


def test_wrap_repair_keeps_the_complete_local_part_after_initials():
    from bibr.extract.author_email_harvester import _repair_wrapped_emails

    initials = "A.B." * 2000
    text = f"{initials}: a.b+lab@ institute.edu, y-x@lab. ac.uk"
    assert _repair_wrapped_emails(text) == f"{initials}: a.b+lab@institute.edu, y-x@lab.ac.uk"


def test_repairs_soft_hyphen_and_newline_wrapped_emails():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Veterinary Behavior Study",
            "Anna Keller and Yu-Lan Tang",
            "*Correspondence: anna.keller@vet\ufffeexample.de; yltang@uni.edu.\nmo",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Anna", family="Keller", affiliation=""),
        PaperAuthor(author_id=2, given="Yu-Lan", family="Tang", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert [a.email for a in authors] == ["anna.keller@vet-example.de", "yltang@uni.edu.mo"]
    assert [a.corresponding for a in authors] == [True, True]


def test_long_distance_correspondence_matches_trailing_initials_and_opaque_plos_star():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    # More than 3 sentences separate the byline from the correspondence line.
    contents = _make_contents_with_text(
        [
            "Long Affiliation List Study",
            "Quentin Dupont, Jane N. Doe*, Liwei Sun",
            "1 Dept A, City A",
            "2 Dept B, City B",
            "3 Dept C, City C",
            "4 Dept D, City D",
            "5 Dept E, City E",
            "*For correspondence: lab99@example.org (JND)",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Quentin", family="Dupont", affiliation=""),
        PaperAuthor(author_id=2, given="Jane N.", family="Doe", affiliation=""),
        PaperAuthor(author_id=3, given="Liwei", family="Sun", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert authors[1].email == "lab99@example.org"
    assert [a.corresponding for a in authors] == [False, True, False]


def test_byline_star_rescues_bmc_shared_surname_and_ignores_footnote_star_trap():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    # Two authors share surname "Li"; only Yifan Li6* and Fang Jiang1,7* are starred.
    # Also test that a footnote line "*Correspondence:" immediately after
    # "Kramer5,6\n" never treats Kramer as starred, nor flags byline authors
    # appearing before "*Correspondence:" in the same sentence.
    contents = _make_contents_with_text(
        [
            "Population Study",
            "Xinyi Li1, Yifan Li6*, Fang Jiang1,7*, Dana S. Kramer5,6\n*Correspondence:",
            "1 Dept A",
            "2 Dept B",
            "3 Dept C",
            "4 Dept D",
            "*Correspondence: opaque1@med-uni.edu.cn; opaque2@med-uni.edu.cn",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Xinyi", family="Li", affiliation=""),
        PaperAuthor(author_id=2, given="Yifan", family="Li", affiliation=""),
        PaperAuthor(author_id=3, given="Fang", family="Jiang", affiliation=""),
        PaperAuthor(author_id=4, given="Dana S.", family="Kramer", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert [a.corresponding for a in authors] == [False, True, True, False]


def test_plos_opaque_bare_star_email_rescued_via_byline_star():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "PLOS Study",
            "Alice Lee, Liwei Sun*, Omar Reyes",
            "1 Affiliation A",
            "2 Affiliation B",
            "3 Affiliation C",
            "4 Affiliation D",
            "* evergreen88@example.com",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Alice", family="Lee", affiliation=""),
        PaperAuthor(author_id=2, given="Liwei", family="Sun", affiliation=""),
        PaperAuthor(author_id=3, given="Omar", family="Reyes", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert [a.corresponding for a in authors] == [False, True, False]
    assert authors[1].email == "evergreen88@example.com"


def test_space_wrapped_tld_upgrades_truncated_email_without_assigning_to_neighbor():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Psychiatric Study",
            "Xia Li, Yu-Lan Tang, Ming Zhao",
            "Corresponding authors: Ming Zhao and Yu-Lan Tang; Emails: ming.zhao@inst.ac.cn; yltang@uni.edu. mo",
        ]
    )
    # Simulate front_tagger already populating truncated "yltang@uni.edu".
    authors = [
        PaperAuthor(author_id=1, given="Xia", family="Li", affiliation=""),
        PaperAuthor(
            author_id=2,
            given="Yu-Lan",
            family="Tang",
            affiliation="",
            email="yltang@uni.edu",
            corresponding=True,
        ),
        PaperAuthor(
            author_id=3,
            given="Ming",
            family="Zhao",
            affiliation="",
            email="ming.zhao@inst.ac.cn",
            corresponding=True,
        ),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert [a.corresponding for a in authors] == [False, True, True]
    assert authors[0].email is None
    assert authors[1].email == "yltang@uni.edu.mo"


def test_shared_surname_in_correspondence_sentence_does_not_steal_coauthor_opaque_email():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Clinical Study",
            "Zhilan Chen, Junhao Chen, Wenbo Chen, Tianyu Yi",
            "Corresponding authors: Wenbo Chen; Tianyu Yi; Emails: doctorwwenbo@example.com; sunnyriver@example.net",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Zhilan", family="Chen", affiliation=""),
        PaperAuthor(author_id=2, given="Junhao", family="Chen", affiliation=""),
        PaperAuthor(author_id=3, given="Wenbo", family="Chen", affiliation=""),
        PaperAuthor(author_id=4, given="Tianyu", family="Yi", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)

    assert [a.corresponding for a in authors] == [False, False, True, True]
    assert authors[2].email == "doctorwwenbo@example.com"
    assert authors[3].email == "sunnyriver@example.net"


def test_plos_dropped_star_standalone_email_flags_starred_author_unless_equal_contrib():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Clinical Otoscopy Study",
            "Han Liu 1 *, Carl D. Lindqvist1,2, Amy Zamora2",
            "1 Dept A",
            "2 Dept B",
            "3 Dept C",
            "4 Dept D",
            "Han.Liu@examplehealth.org",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Han", family="Liu", affiliation=""),
        PaperAuthor(author_id=2, given="Carl D.", family="Lindqvist", affiliation=""),
        PaperAuthor(author_id=3, given="Amy", family="Zamora", affiliation=""),
    ]
    # Email is matched upstream or by the harvester; the byline star + standalone line flags Han Liu.
    authors[0].email = "Han.Liu@examplehealth.org"
    AuthorEmailHarvester(contents).harvest(authors)
    assert [a.corresponding for a in authors] == [True, False, False]

    # When "*" is explained as equal contribution, must NOT flag.
    contents_eq = _make_contents_with_text(
        [
            "Clinical Otoscopy Study",
            "Han Liu 1 *, Carl D. Lindqvist1,2, Amy Zamora2",
            "* Equal contribution.",
            "Han.Liu@examplehealth.org",
        ]
    )
    authors_eq = [
        PaperAuthor(
            author_id=1,
            given="Han",
            family="Liu",
            affiliation="",
            email="Han.Liu@examplehealth.org",
        ),
        PaperAuthor(author_id=2, given="Carl D.", family="Lindqvist", affiliation=""),
        PaperAuthor(author_id=3, given="Amy", family="Zamora", affiliation=""),
    ]
    AuthorEmailHarvester(contents_eq).harvest(authors_eq)
    assert [a.corresponding for a in authors_eq] == [False, False, False]


def test_multi_author_page1_footnote_directory_without_cue_does_not_flag_all():
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    sections = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2, header=None, section_type=CanonicalSection.FOOTNOTE, page_number=1
        ),
    ]
    sentences = [
        SimpleNamespace(
            text="Multi-author Directory Study", section_id=1, page_number=1, text_id=1
        ),
        SimpleNamespace(
            text="Ada Kell, Bea Moss, Ivo Marn, Tea Roth", section_id=1, page_number=1, text_id=2
        ),
        SimpleNamespace(
            text="Ada Kell akell@uni.edu\nBea Moss bmoss@uni.edu\nIvo Marn imarn@uni.edu\nTea Roth troth@uni.edu",
            section_id=2,
            page_number=1,
            text_id=3,
        ),
    ]
    contents = SimpleNamespace(sections=sections, sentences=sentences)
    doc = SimpleNamespace(sections=sections, sentences=sentences)
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation=""),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation=""),
        PaperAuthor(author_id=3, given="Ivo", family="Marn", affiliation=""),
        PaperAuthor(author_id=4, given="Tea", family="Roth", affiliation=""),
    ]
    AuthorEmailHarvester(contents, document=doc).harvest(authors)
    assert [a.email for a in authors] == [
        "akell@uni.edu",
        "bmoss@uni.edu",
        "imarn@uni.edu",
        "troth@uni.edu",
    ]
    assert [a.corresponding for a in authors] == [False, False, False, False]


def test_multi_author_footnote_directory_does_not_block_back_matter_correspondence():
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    sections = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2, header=None, section_type=CanonicalSection.FOOTNOTE, page_number=1
        ),
        SimpleNamespace(
            section_id=3,
            header="Additional information",
            section_type=CanonicalSection.ENDNOTE,
            page_number=8,
        ),
    ]
    front_sents = [
        SimpleNamespace(text="Nature-style Study", section_id=1, page_number=1, text_id=1),
        SimpleNamespace(
            text="Ada Kell akell@uni.edu\nBea Moss bmoss@uni.edu\nIvo Marn imarn@uni.edu\nTea Roth troth@uni.edu",
            section_id=2,
            page_number=1,
            text_id=2,
        ),
    ]
    all_sents = front_sents + [
        SimpleNamespace(
            text="Correspondence and requests for materials should be addressed to Ada Kell.",
            section_id=3,
            page_number=8,
            text_id=3,
        )
    ]
    contents = SimpleNamespace(sections=sections[:2], sentences=front_sents)
    doc = SimpleNamespace(sections=sections, sentences=all_sents)
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation="", email="akell@uni.edu"),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation="", email="bmoss@uni.edu"),
        PaperAuthor(author_id=3, given="Ivo", family="Marn", affiliation="", email="imarn@uni.edu"),
        PaperAuthor(author_id=4, given="Tea", family="Roth", affiliation="", email="troth@uni.edu"),
    ]
    AuthorEmailHarvester(contents, document=doc).harvest(authors)
    assert [a.corresponding for a in authors] == [True, False, False, False]


def test_marvosym_b_envelope_in_footnote_flags_only_matching_author():
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    sections = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2, header=None, section_type=CanonicalSection.FOOTNOTE, page_number=1
        ),
    ]
    sentences = [
        SimpleNamespace(text="Ecological Model", section_id=1, page_number=1, text_id=1),
        SimpleNamespace(
            text="B Alexandru Hening ahening@tamu.edu\nDylan J. Baker dbaker@tamu.edu\nBea Moss bmoss@tamu.edu",
            section_id=2,
            page_number=1,
            text_id=2,
        ),
    ]
    contents = SimpleNamespace(sections=sections, sentences=sentences)
    doc = SimpleNamespace(sections=sections, sentences=sentences)
    authors = [
        PaperAuthor(author_id=1, given="Alexandru", family="Hening", affiliation=""),
        PaperAuthor(author_id=2, given="Dylan J.", family="Baker", affiliation=""),
        PaperAuthor(author_id=3, given="Bea", family="Moss", affiliation=""),
    ]
    AuthorEmailHarvester(contents, document=doc).harvest(authors)
    assert [a.corresponding for a in authors] == [True, False, False]


def test_single_author_with_correspondence_cue_attaches_opaque_email_and_flags():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Solo Author Paper",
            "Jennifer Randall",
            "Correspondence\nJennifer Randall, School of Education, University of Michigan.\nEmail: jennrand@umich.edu",
        ]
    )
    authors = [PaperAuthor(author_id=1, given="Jennifer", family="Randall", affiliation="")]
    AuthorEmailHarvester(contents).harvest(authors)
    assert authors[0].corresponding is True
    assert authors[0].email == "jennrand@umich.edu"

    contents_no_email = _make_contents_with_text(
        [
            "Solo Author Cue Without Email",
            "Keith W. Condon",
            "Corresponding Author: Keith W. Condon, Indiana University School of Medicine.",
        ]
    )
    authors_no_email = [PaperAuthor(author_id=1, given="Keith W.", family="Condon", affiliation="")]
    AuthorEmailHarvester(contents_no_email).harvest(authors_no_email)
    assert authors_no_email[0].corresponding is True


def test_plural_corresponding_authors_multi_sentence_block():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Imaging Study",
            "Sarah E. Bohndiek, Ivo Marn, Rita Horvath",
            "Corresponding authors:\nSarah E. Bohndiek, Dept of Physics, Cambridge, UK. Email: seb53@cam.ac.uk",
            "Rita Horvath, Dept of Clinical Neurosciences, Cambridge, UK. Email: rh732@medschl.cam.ac.uk",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Sarah E.", family="Bohndiek", affiliation=""),
        PaperAuthor(author_id=2, given="Ivo", family="Marn", affiliation=""),
        PaperAuthor(author_id=3, given="Rita", family="Horvath", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)
    assert [a.corresponding for a in authors] == [True, False, True]
    assert authors[0].email == "seb53@cam.ac.uk"
    assert authors[2].email == "rh732@medschl.cam.ac.uk"


def test_late_starred_author_under_authors_and_affiliations_and_multi_entry_correspondence():
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    # Case 1: Springer late "Authors and Affiliations" section with "* Name\nemail"
    sections_sp = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2,
            header="Authors and Affiliations",
            section_type=CanonicalSection.ENDNOTE,
            page_number=10,
        ),
    ]
    front_sp = [SimpleNamespace(text="Pharmacy Practice", section_id=1, page_number=1, text_id=1)]
    doc_sp = front_sp + [
        SimpleNamespace(
            text="* Henrik Cam\nhenrik.cam@uu.se", section_id=2, page_number=10, text_id=2
        ),
        SimpleNamespace(text="Anna Lind\nanna.lind@uu.se", section_id=2, page_number=10, text_id=3),
        SimpleNamespace(
            text="Omar Reyes\nomar.reyes@uu.se", section_id=2, page_number=10, text_id=4
        ),
    ]
    authors_sp = [
        PaperAuthor(author_id=1, given="Henrik", family="Cam", affiliation=""),
        PaperAuthor(author_id=2, given="Anna", family="Lind", affiliation=""),
        PaperAuthor(author_id=3, given="Omar", family="Reyes", affiliation=""),
    ]
    AuthorEmailHarvester(
        SimpleNamespace(sections=[sections_sp[0]], sentences=front_sp),
        document=SimpleNamespace(sections=sections_sp, sentences=doc_sp),
    ).harvest(authors_sp)
    assert [a.corresponding for a in authors_sp] == [True, False, False]
    assert authors_sp[0].email == "henrik.cam@uu.se"

    # Case 2: Late multi-sentence "Correspondence to:" block + shared authorship note
    sections_el = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2, header=None, section_type=CanonicalSection.FOOTNOTE, page_number=8
        ),
    ]
    front_el = [SimpleNamespace(text="Clinical Case", section_id=1, page_number=1, text_id=1)]
    doc_el = front_el + [
        SimpleNamespace(
            text="Qianjin Lu and Yonghong Lu share corresponding authorship.",
            section_id=2,
            page_number=8,
            text_id=2,
        ),
        SimpleNamespace(
            text="Correspondence to: Qianjin Lu, MD, Department of Dermatology, Changsha.",
            section_id=2,
            page_number=8,
            text_id=3,
        ),
        SimpleNamespace(text="Changsha, China.", section_id=2, page_number=8, text_id=4),
        SimpleNamespace(text="E-mail: qianlu5860@163.com", section_id=2, page_number=8, text_id=5),
        SimpleNamespace(
            text="Yonghong Lu, MD, Department of Dermatology, Changsha.",
            section_id=2,
            page_number=8,
            text_id=6,
        ),
        SimpleNamespace(text="E-mail: 121749034@qq.com", section_id=2, page_number=8, text_id=7),
    ]
    authors_el = [
        PaperAuthor(author_id=1, given="Qianjin", family="Lu", affiliation=""),
        PaperAuthor(author_id=2, given="Yonghong", family="Lu", affiliation=""),
        PaperAuthor(author_id=3, given="Wei", family="Zhang", affiliation=""),
    ]
    AuthorEmailHarvester(
        SimpleNamespace(sections=[sections_el[0]], sentences=front_el),
        document=SimpleNamespace(sections=sections_el, sentences=doc_el),
    ).harvest(authors_el)
    assert [a.corresponding for a in authors_el] == [True, True, False]
    assert authors_el[0].email == "qianlu5860@163.com"
    assert authors_el[1].email == "121749034@qq.com"

    # Case 3: Plural correspondence footnote with section_id=None and un-scoped trailing entry
    sec_none = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        )
    ]
    lead_corr = SimpleNamespace(
        text="Corresponding authors: Sarah E. Bohndiek, Cancer Research UK Institute, Cambridge. Email: seb53@cam.ac.uk",
        section_id=None,
        page_number=1,
        text_id=2,
    )
    front_none = [
        SimpleNamespace(text="Imaging", section_id=1, page_number=1, text_id=1),
        lead_corr,
    ]
    doc_none = front_none + [
        SimpleNamespace(
            text="Rita Horvath, Department of Clinical Neurosciences, Cambridge. Email: rh732@medschl.cam.ac.uk",
            section_id=None,
            page_number=1,
            text_id=3,
        ),
    ]
    authors_none = [
        PaperAuthor(author_id=1, given="Ivo", family="Marn", affiliation=""),
        PaperAuthor(author_id=2, given="Sarah E.", family="Bohndiek", affiliation=""),
        PaperAuthor(author_id=3, given="Rita", family="Horvath", affiliation=""),
    ]
    AuthorEmailHarvester(
        SimpleNamespace(sections=sec_none, sentences=front_none),
        document=SimpleNamespace(sections=sec_none, sentences=doc_none),
    ).harvest(authors_none)
    assert [a.corresponding for a in authors_none] == [False, True, True]
    assert authors_none[2].email == "rh732@medschl.cam.ac.uk"

    # Case 4: Springer late "Authors and Affiliations" starred byline line + standalone email line
    doc_sp_byline = front_sp + [
        SimpleNamespace(
            text="Henrik Cam*1 · Anna Lind1 · Omar Reyes2",
            section_id=2,
            page_number=10,
            text_id=2,
        ),
        SimpleNamespace(text="henrik.cam@uu.se", section_id=2, page_number=10, text_id=3),
    ]
    authors_sp2 = [
        PaperAuthor(author_id=1, given="Henrik", family="Cam", affiliation=""),
        PaperAuthor(author_id=2, given="Anna", family="Lind", affiliation=""),
        PaperAuthor(author_id=3, given="Omar", family="Reyes", affiliation=""),
    ]
    AuthorEmailHarvester(
        SimpleNamespace(sections=[sections_sp[0]], sentences=front_sp),
        document=SimpleNamespace(sections=sections_sp, sentences=doc_sp_byline),
    ).harvest(authors_sp2)
    assert [a.corresponding for a in authors_sp2] == [True, False, False]
    assert authors_sp2[0].email == "henrik.cam@uu.se"


def test_marvosym_b_envelope_also_flags_author_whose_given_name_starts_with_b():
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    sections = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2, header=None, section_type=CanonicalSection.FOOTNOTE, page_number=1
        ),
    ]
    sentences = [
        SimpleNamespace(text="Study Title", section_id=1, page_number=1, text_id=1),
        SimpleNamespace(
            text="B Brian Smith bsmith@uni.edu\nAlex Chen achen@uni.edu",
            section_id=2,
            page_number=1,
            text_id=2,
        ),
    ]
    authors = [
        PaperAuthor(author_id=1, given="Brian", family="Smith", affiliation=""),
        PaperAuthor(author_id=2, given="Alex", family="Chen", affiliation=""),
    ]
    AuthorEmailHarvester(
        SimpleNamespace(sections=sections, sentences=sentences),
        document=SimpleNamespace(sections=sections, sentences=sentences),
    ).harvest(authors)
    assert [a.corresponding for a in authors] == [True, False]


def test_unselected_front_page_authors_section_starred_email_does_not_leak():
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    sections = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2,
            header="Authors and Affiliations",
            section_type=CanonicalSection.ENDNOTE,
            page_number=1,
        ),
    ]
    front = [SimpleNamespace(text="Selected Title", section_id=1, page_number=1, text_id=1)]
    unselected = [
        SimpleNamespace(text="Brian Smith*1", section_id=2, page_number=1, text_id=2),
        SimpleNamespace(text="bsmith@outside.example", section_id=2, page_number=1, text_id=3),
    ]
    authors = [PaperAuthor(author_id=1, given="Brian", family="Smith", affiliation="")]
    AuthorEmailHarvester(
        SimpleNamespace(sections=[sections[0]], sentences=front),
        document=SimpleNamespace(sections=sections, sentences=front + unselected),
    ).harvest(authors)
    assert authors[0].email is None
    assert authors[0].corresponding is False


def test_front_page_lookahead_does_not_cross_into_unselected_email_line():
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    sections = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2, header=None, section_type=CanonicalSection.FOOTNOTE, page_number=1
        ),
    ]
    front = [
        SimpleNamespace(text="Study Title", section_id=1, page_number=1, text_id=1),
        SimpleNamespace(
            text="Corresponding author: Ada Kell", section_id=2, page_number=1, text_id=2
        ),
    ]
    unselected = [
        SimpleNamespace(
            text="Email: office@outside.example", section_id=2, page_number=1, text_id=3
        ),
    ]
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation=""),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation=""),
    ]
    AuthorEmailHarvester(
        SimpleNamespace(sections=sections, sentences=front),
        document=SimpleNamespace(sections=sections, sentences=front + unselected),
    ).harvest(authors)
    assert authors[0].email is None


def test_consecutive_explicit_correspondence_cues_in_same_section_each_parse_cleanly():
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    sections = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2,
            header="Correspondence",
            section_type=CanonicalSection.ENDNOTE,
            page_number=6,
        ),
    ]
    front = [SimpleNamespace(text="Study Title", section_id=1, page_number=1, text_id=1)]
    back = [
        SimpleNamespace(
            text="Corresponding author: Ada Kell, West University. Email: akell@u.edu",
            section_id=2,
            page_number=6,
            text_id=2,
        ),
        SimpleNamespace(
            text="Corresponding author: Omar Reyes, East College. Email: oreyes@u.edu",
            section_id=2,
            page_number=6,
            text_id=3,
        ),
    ]
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation=""),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation=""),
        PaperAuthor(author_id=3, given="Omar", family="Reyes", affiliation=""),
    ]
    AuthorEmailHarvester(
        SimpleNamespace(sections=[sections[0]], sentences=front),
        document=SimpleNamespace(sections=sections, sentences=front + back),
    ).harvest(authors)
    assert [a.corresponding for a in authors] == [True, False, True]
    assert [a.email for a in authors] == ["akell@u.edu", None, "oreyes@u.edu"]


def test_singular_correspondence_prefix_does_not_bypass_front_page_scope():
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    sections = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2, header=None, section_type=CanonicalSection.FOOTNOTE, page_number=1
        ),
    ]
    front = [
        SimpleNamespace(text="Study Title", section_id=1, page_number=1, text_id=1),
        SimpleNamespace(text="Correspondence: Ada Kell", section_id=2, page_number=1, text_id=2),
    ]
    unselected = [
        SimpleNamespace(
            text="Email: office@outside.example", section_id=2, page_number=1, text_id=3
        ),
    ]
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation=""),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation=""),
    ]
    AuthorEmailHarvester(
        SimpleNamespace(sections=sections, sentences=front),
        document=SimpleNamespace(sections=sections, sentences=front + unselected),
    ).harvest(authors)
    assert authors[0].email is None


def test_failed_lookahead_does_not_skip_subsequent_valid_correspondence_line():
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    sections = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2,
            header="Corresponding author",
            section_type=CanonicalSection.ENDNOTE,
            page_number=6,
        ),
    ]
    front = [SimpleNamespace(text="Study Title", section_id=1, page_number=1, text_id=1)]
    back = [
        SimpleNamespace(
            text="Please direct all questions to:",
            section_id=2,
            page_number=6,
            text_id=2,
        ),
        SimpleNamespace(
            text="Ada Kell, West College. Email: akell@u.edu",
            section_id=2,
            page_number=6,
            text_id=3,
        ),
    ]
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation=""),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation=""),
    ]
    AuthorEmailHarvester(
        SimpleNamespace(sections=[sections[0]], sentences=front),
        document=SimpleNamespace(sections=sections, sentences=front + back),
    ).harvest(authors)
    assert authors[0].email == "akell@u.edu"
    assert [a.corresponding for a in authors] == [True, False]


def test_bare_correspondence_block_stops_at_unrelated_funding_sentence():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Study Title",
            "Ada Kell, Bea Moss",
            "Correspondence:",
            "Ada Kell, Email: akell@u.edu",
            "Funding: Bea Moss was supported by an NIH grant.",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation=""),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)
    assert [a.corresponding for a in authors] == [True, False]


def test_named_plural_correspondence_without_email_stops_at_funding_declaration():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Study Title",
            "Ada Kell, Bea Moss, Rita Smith",
            "Corresponding authors: Ada Kell and Rita Smith",
            "Funding: Bea Moss was supported by an NIH grant.",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation=""),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation=""),
        PaperAuthor(author_id=3, given="Rita", family="Smith", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)
    assert [a.corresponding for a in authors] == [True, False, True]


def test_plural_correspondence_alternating_name_and_standalone_email_lines():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Study Title",
            "Ada Kell, Bea Moss, Ivo Marn",
            "Corresponding authors:",
            "Ada Kell",
            "x123@u.edu",
            "Bea Moss",
            "z432@u.edu",
        ]
    )
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation=""),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation=""),
        PaperAuthor(author_id=3, given="Ivo", family="Marn", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)
    assert [a.corresponding for a in authors] == [True, True, False]
    assert [a.email for a in authors] == ["x123@u.edu", "z432@u.edu", None]


def test_fresh_explicit_cue_after_plural_heading_still_enforces_front_page_scope():
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    sections = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2, header=None, section_type=CanonicalSection.FOOTNOTE, page_number=1
        ),
    ]
    front = [
        SimpleNamespace(text="Study Title", section_id=1, page_number=1, text_id=1),
        SimpleNamespace(text="For correspondence:", section_id=2, page_number=1, text_id=2),
    ]
    unselected = [
        SimpleNamespace(
            text="Correspondence: Ada Kell, Email: outside@other.edu",
            section_id=2,
            page_number=1,
            text_id=3,
        ),
    ]
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation=""),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation=""),
    ]
    AuthorEmailHarvester(
        SimpleNamespace(sections=sections, sentences=front),
        document=SimpleNamespace(sections=sections, sentences=front + unselected),
    ).harvest(authors)
    assert authors[0].email is None
    assert authors[0].corresponding is False


def _paper_with_an_address_behind_every_affiliation(
    byline, *notes, later=(), footers=(), header="", mails="abc", count=4
):
    """A byline whose affiliations are footnotes with an address each, as chemistry journals do.

    ``notes`` follow on the first page under ``header`` and ``later`` on the last one;
    ``footers`` are lines the parser took for page footers.
    """
    footnotes = [
        ("a", "West College. E-mail: ada.kell@west.edu"),
        ("b", "East College. E-mail: bea.moss@east.edu"),
        ("c", "South College. E-mail: ivo.marn@south.edu"),
        ("d", "Hill College."),
    ]
    blocks = [("title", "", 1, [byline])]
    blocks += [("footnote", "", 1, [f"{key} {text}"]) for key, text in footnotes]
    blocks += [("unknown", header, 1, list(notes)), ("unknown", "", 9, list(later))]
    sections = [
        SimpleNamespace(section_id=i, section_type=kind, header=head, page_number=page)
        for i, (kind, head, page, _) in enumerate(blocks)
    ]
    lines = [(i, page, text) for i, (_, _, page, texts) in enumerate(blocks) for text in texts]
    sentences = [
        SimpleNamespace(text=text, section_id=i, page_number=page, text_id=n)
        for n, (i, page, text) in enumerate(lines)
    ]
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation=""),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation=""),
        PaperAuthor(author_id=3, given="Ivo", family="Marn", affiliation=""),
        PaperAuthor(author_id=4, given="Tea", family="Roth", affiliation=""),
    ][:count]
    for author, (key, text) in zip(authors, footnotes, strict=False):
        if key in mails:
            author.email = text.split(": ")[1]
    contents = SimpleNamespace(
        sections=sections, sentences=sentences, detected_headers=[], detected_footers=list(footers)
    )
    return contents, authors


@pytest.mark.parametrize(
    ("last", "expected"), [("Tea Roth*d", ["Moss", "Roth"]), ("Tea Roth,d", ["Moss"])]
)
def test_a_byline_star_no_note_explains_marks_the_corresponding_authors(last, expected):
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    # The dagger's note and the star of a later table say nothing about the byline's star.
    contents, authors = _paper_with_an_address_behind_every_affiliation(
        f"Ada Kell,†a Bea Moss *b Ivo Marn,†c and {last}",
        "† These authors contributed equally.",
        later=["* p < .05."],
    )
    AuthorEmailHarvester(contents).harvest(authors)
    assert [a.family for a in authors if a.corresponding] == expected


@pytest.mark.parametrize(
    "paper",
    [
        {"notes": ["* These authors contributed equally."]},
        {"notes": ["* On leave."]},
        {"notes": ["* Author to whom correspondence should be addressed."]},
        {"notes": ["Ada Kell, West College"], "header": "Correspondence"},
        {"later": ["Correspondence and requests for materials should be addressed to A. Kell."]},
        {"later": ["* Deceased 4 May 2026."]},
        {"later": ["Bea Moss and Tea Roth contributed equally to this work."]},
        {"later": ["Bea Moss and Tea Roth share first authorship."]},
        {"footers": ["* On leave."]},
        # Every author has a star, or none of the starred ones an address.
        {"byline": "Ada Kell*a and Bea Moss*b", "count": 2},
        {"mails": "a"},
    ],
)
def test_a_byline_star_is_left_alone_when_it_may_mean_something_else(paper):
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    byline = "Ada Kell,a Bea Moss *b Ivo Marn,c and Tea Roth*d"
    paper = {"byline": byline, "notes": (), **paper}
    contents, authors = _paper_with_an_address_behind_every_affiliation(
        paper.pop("byline"), *paper.pop("notes"), **paper
    )
    assert not AuthorEmailHarvester(contents)._flag_unexplained_stars(authors, contents.sentences)
    assert not any(a.corresponding for a in authors)


def test_a_byline_star_does_not_contradict_an_author_already_flagged():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents, authors = _paper_with_an_address_behind_every_affiliation(
        "Ada Kell,a Bea Moss *b Ivo Marn,c and Tea Roth,d"
    )
    authors[0].corresponding = True
    assert not AuthorEmailHarvester(contents)._flag_unexplained_stars(authors, contents.sentences)
    assert [a.corresponding for a in authors] == [True, False, False, False]


def _flagged_by_the_footnote(*lines, byline="Ada Kell, Bea Moss and Ivo Marn"):
    """Who is corresponding when the first page ends in a footnote with these lines."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(["Study Title", byline])
    contents.sections.append(
        SimpleNamespace(section_id=1, section_type="footnote", header="Footnote 1")
    )
    contents.sentences.extend(
        SimpleNamespace(text=text, section_id=1, text_id=n, page_number=1)
        for n, text in enumerate(lines, start=2)
    )
    authors = [
        PaperAuthor(author_id=1, given="Ada", family="Kell", affiliation=""),
        PaperAuthor(author_id=2, given="Bea", family="Moss", affiliation=""),
        PaperAuthor(author_id=3, given="Ivo", family="Marn", affiliation=""),
    ]
    AuthorEmailHarvester(contents).harvest(authors)
    return [a.family for a in authors if a.corresponding]


@pytest.mark.parametrize(
    "lines",
    [
        ["* Ada Kell \r\nada.kell@west.edu; \r\nakell7@mail.example"],
        ["* Ada Kell", "E-mail: ada.kell@west.edu; akell7@mail.example"],
    ],
)
def test_two_addresses_behind_one_starred_name_mark_that_author(lines):
    assert _flagged_by_the_footnote(*lines) == ["Kell"]
    starred = "Ada Kell*, Bea Moss and Ivo Marn"
    assert _flagged_by_the_footnote(*lines, byline=starred) == ["Kell"]


@pytest.mark.parametrize(
    "lines",
    [
        # Two people, once with both names and once with the second one left out.
        ["* Ada Kell, Bea Moss \r\nada.kell@west.edu; bea.moss@east.edu"],
        ["* Ada Kell \r\nada.kell@west.edu; bea.moss@east.edu"],
        # No star, or a note that says something else about the author.
        ["Ada Kell \r\nada.kell@west.edu; akell7@mail.example"],
        ["* Ada Kell is now at South College \r\nada.kell@west.edu; akell7@mail.example"],
    ],
)
def test_two_addresses_in_a_footnote_mark_nobody_unless_it_is_one_starred_name(lines):
    assert _flagged_by_the_footnote(*lines) == []


@pytest.mark.parametrize(
    ("header", "rows"),
    [
        # A label with nothing behind it, as a row and as the heading of the block.
        ("", ["Correspondence", "Ada Kell, West College, Leeds, UK.", "Email: tides7@west.edu"]),
        (
            "Correspondence",
            [
                "A. Kell, West College, Leeds, UK",
                "Tel: 5255 E-mail: tides7@west.edu (Received May 4)",
            ],
        ),
        # Two departments and their postal address take more than a line or two.
        (
            "",
            [
                "Corresponding author:",
                "Ada Kell, MD, Department of Example Medicine, "
                + "West College Hospital, " * 12
                + "UK.",
                "Email: tides7@west.edu",
            ],
        ),
        (
            "",
            ["Corresponding author: Ada Kell", "Department of Tides", "Hill College, Leeds"]
            + ["tides7@west.edu"],
        ),
        # Each line of the postal address is a row, as in the journals of JMIR.
        (
            "Corresponding Author:",
            [
                "Ada Kell, PhD",
                "Department of Tides",
                "Hill College",
                "19 Bay Street, West Riding",
                "Leeds LS2 9JT",
                "United Kingdom",
                "Phone: 44 113 496 0000",
                "Email: tides7@west.edu",
            ],
        ),
        # The heading holds the name. The citation below it repeats the surname.
        (
            "CORRESPONDING AUTHOR: Dr Ada Kell",
            ["West College, Leeds, UK tides7@west.edu", "Kell, A. (2026). A study of tides."],
        ),
    ],
)
def test_the_name_below_a_correspondence_label_owns_the_address_after_it(header, rows):
    authors = _authors(("Bea", "Moss"), ("Ada", "Kell"), ("Ivo", "Marn"))
    _late_contacts(authors, rows, header=header)
    assert [a.email for a in authors] == [None, "tides7@west.edu", None]
    assert _flags(authors) == [False, True, False]


@pytest.mark.parametrize(
    ("header", "rows"),
    [
        # A letters column under the rubric "Correspondence", and prose about something else.
        ("Correspondence", ["Ada Kell thanks the editor.", "Write to letters@journal.example"]),
        ("", ["Correspondence", "The items were rated twice.", "Write to letters@journal.example"]),
        # Two addresses, an address that spells a co-author, initials that fit two authors.
        ("Correspondence", ["Ada Kell, West College, a1@west.edu; b2@west.edu"]),
        ("Correspondence", ["Ada Kell, West College, bea.moss@west.edu"]),
        ("Correspondence", ["J. Roth, West College, tides7@west.edu"]),
        # One address for two names, one of the journal's office and two of its editors.
        ("Correspondence", ["Ada Kell, Bea Moss, West College, tides7@west.edu"]),
        ("Correspondence", ["Ada Kell, West College", "Email: office@tides.example"]),
        ("", ["Corresponding author: Ada Kell", "Editor: Jon Frey, Lake University, jf@x.example"]),
        ("", ["Corresponding author: Ada Kell", "Edited by Jon Frey, Lake University, jf@x.org"]),
        # The next statement has an address of its own.
        ("", ["Corresponding author: Ada Kell", "Data requests: tides7@west.edu"]),
        ("Correspondence", ["Ada Kell, West College", "Data availability", "tides7@west.edu"]),
        ("Correspondence", ["Ada Kell", "Hill College", "Data availability", "tides7@west.edu"]),
        ("", ["Corresponding author: Ada Kell", "Reviewed by J. Frey, Hill College, jf@x.org"]),
        # Three rows of something else stand between the label and the entry.
        ("Correspondence", [*["It is about the tides."] * 3, "Ada Kell, Hill College, t7@x.org"]),
        # The address stands too far below the label.
        ("Correspondence", ["Ada Kell", *["Hill College, Leeds"] * 11, "tides7@west.edu"]),
    ],
)
def test_a_correspondence_label_without_one_name_and_one_address_attaches_nothing(header, rows):
    authors = _authors(("Bea", "Moss"), ("Ada", "Kell"), ("Jo", "Roth"), ("Jan", "Roth"))
    _late_contacts(authors, rows, header=header)
    assert not any(a.email for a in authors)


def test_an_address_that_spells_the_name_below_a_label_needs_no_contact_details():
    authors = _authors(("Bea", "Moss"), ("Ada", "Kell"))
    _late_contacts(authors, ["Corresponding author:", "Ada Kell", "Room 7", "a.kell@west.edu"])
    assert [a.email for a in authors] == [None, "a.kell@west.edu"]


@pytest.mark.parametrize("header", ["Correspondence", ""])
def test_a_correspondence_label_introduces_every_contact_below_it(header):
    entries = ["Ada Kell, West College, Leeds, UK", "Email: tides7@west.edu"]
    entries += ["Ivo Marn, Hill College, York, UK. Email: moon3@hill.edu"]
    rows = entries if header else ["Correspondence:", *entries]
    authors = _authors(("Ada", "Kell"), ("Bea", "Moss"), ("Ivo", "Marn"))
    _late_contacts(authors, rows, header=header)
    assert [a.email for a in authors] == ["tides7@west.edu", None, "moon3@hill.edu"]
    assert _flags(authors) == [True, False, True]


def test_a_correspondence_label_with_a_name_introduces_only_that_contact():
    rows = ["West College, Leeds, UK. Email: tides7@west.edu"]
    rows += ["Ivo Marn, Hill College, York, UK. Email: moon3@hill.edu"]
    authors = _authors(("Ada", "Kell"), ("Bea", "Moss"), ("Ivo", "Marn"))
    _late_contacts(authors, rows, header="CORRESPONDING AUTHOR: Ada Kell")
    assert [a.email for a in authors] == ["tides7@west.edu", None, None]
    assert _flags(authors) == [True, False, False]


@pytest.mark.parametrize(
    ("notes", "email"),
    [
        (["Ada Kell, West College, Leeds, UK", "Email: tides7@west.edu"], "tides7@west.edu"),
        (["2 The items are listed in Table 1.", "Email: tides7@west.edu"], None),
    ],
)
def test_a_correspondence_label_that_is_a_note_of_its_own_goes_on_in_the_next_notes(notes, email):
    """The middle note has no address and no cue, so it is outside the scoped rows."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    front = ("title", ["A Study", "Ada Kell and Bea Moss"])
    paper = _contents_by_section(
        [front, *(("footnote", [note]) for note in ["Corresponding author:", *notes])]
    )
    scoped = SimpleNamespace(
        sentences=[s for s in paper.sentences if s.text != notes[0]], sections=paper.sections
    )
    authors = _authors(("Ada", "Kell"), ("Bea", "Moss"))
    AuthorEmailHarvester(scoped, document=paper).harvest(authors)
    assert [a.email for a in authors] == [email, None]
    assert _flags(authors) == [email is not None, False]


@pytest.mark.parametrize(
    ("kind", "page", "flagged"), [("footnote", 1, True), ("footnote", 3, False), ("text", 1, False)]
)
def test_the_contacts_of_a_label_end_with_the_notes_of_its_page(kind, page, flagged):
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    label = [("footnote", ["Correspondence:"]), ("footnote", ["Ada Kell, West College, ak@x.org"])]
    paper = _contents_by_section([*label, (kind, ["Bea Moss, Hill College, bm@x.org"])])
    paper.sentences[2].page_number = page
    authors = _authors(("Ada", "Kell"), ("Bea", "Moss"), ("Ivo", "Marn"))
    AuthorEmailHarvester(_contents_by_section(label), document=paper).harvest(authors)
    assert _flags(authors) == [True, flagged, False]


def test_a_label_of_another_item_on_the_opening_page_introduces_nobody():
    authors = _authors(("Ada", "Kell"), ("Bea", "Moss"))
    _harvest(
        [("title", ["A Study"]), ("text", ["Correspondence:", "A. Kell, tides7@x.org"])], authors
    )
    assert not any(a.email for a in authors)


def test_a_list_of_names_with_addresses_gives_each_author_their_own_and_flags_nobody():
    """Springer lists every author on the last page; the first one's row was split in two."""
    authors = _authors(("Ada", "Kell"), ("Bea J.", "Moss"), ("Ivo", "Marn"), ("Tea", "Roth"))
    _late_contacts(
        authors,
        [
            "Ada Kell",
            "tides7@west.edu",
            "Bea J. Moss, E-mail: moon3@east.example",
            # Another person's address, and a row that says more than the name.
            "Ivo Marn bea.moss@east.example",
            "Tea Roth is at North College, north9@north.example",
        ],
        header="Authors and Affiliations",
        title="Study of tides by Ada Kell, Bea J. Moss, Ivo Marn and Tea Roth",
    )
    assert [a.email for a in authors] == ["tides7@west.edu", "moon3@east.example", None, None]
    assert not any(_flags(authors))


@pytest.mark.parametrize(
    "rows",
    [
        ["tides7@west.edu", "Ada Kell", "moon3@east.edu", "Bea Moss"],  # each above its name
        ["Ada Kell", "editorial.office@tides.example"],
        ["Ada Kell tides7@west.edu; moon3@east.edu"],
    ],
)
def test_an_address_below_a_name_can_be_somebody_elses(rows):
    authors = _authors(("Ada", "Kell"), ("Bea", "Moss"), ("Ivo", "Marn"))
    _late_contacts(authors, rows)
    assert not any(a.email for a in authors)


@pytest.mark.parametrize(
    ("first", "second", "row"),
    [(("Ada", "Kell"), ("Ada", "Kell"), "Ada Kell"), (("", "Kell"), ("Bea", "Moss"), "Kell")],
)
def test_an_address_below_a_name_needs_one_author_with_that_full_name(first, second, row):
    authors = _authors(first, second)
    _late_contacts(authors, [row, "tides7@west.edu"])
    assert not any(a.email for a in authors)


def test_a_name_at_the_end_of_a_section_does_not_own_an_address_in_the_next():
    authors = _authors(("Ada", "Kell"), ("Bea", "Moss"))
    title = ("title", ["A Study", "Ada Kell and Bea Moss"])
    _harvest([title, ("text", ["Ada Kell"]), ("text", ["tides7@west.edu"])], authors, scope=3)
    assert authors[0].email is None


def test_a_name_with_an_address_in_the_references_is_no_contact():
    authors = _authors(("Ada", "Kell"), ("Bea", "Moss"))
    _late_contacts(authors, ["Ada Kell", "tides7@west.edu"], section_type="references")
    assert not any(a.email for a in authors)


@pytest.mark.parametrize(
    ("rows", "email"),
    [
        (["1 West College, Leeds, UK", "ak7@mail.example"], "ak7@mail.example"),
        (["1 West College, Leeds, UK", "ada.k@mail.example"], "ada.k@mail.example"),
        (["1 West College, Leeds, UK", "reprints@tides.example"], None),
        (["Write to ak7@mail.example for the data."], None),
        (["ak7@mail.example", "zz@other.example"], None),
        # It spells nobody, but stands close below the name.
        (["Independent Researcher, Tide Project", "tides7@mail.example"], "tides7@mail.example"),
        ([*(f"Line {n} of a summary" for n in "abcd"), "tides7@mail.example"], None),
        (["Mail: tides7@mail.example, Phone: +49 000, ORCID 0000-0001"], "tides7@mail.example"),
    ],
)
def test_the_only_address_on_a_row_of_its_own_is_the_sole_authors(rows, email):
    [author] = authors = _authors(("Ada", "Kell"))
    front = ("title", ["A Study of Tides", "Ada Kell1", *rows])
    _harvest([front], authors)
    assert author.email == email
    # It fills a gap only, and with two authors it can be the other one's.
    author.email = "kell@west.edu"
    _harvest([front], authors)
    assert author.email == "kell@west.edu"
    authors = _authors(("Ada", "Kell"), ("Abe", "Kram"))
    _harvest([front], authors)
    assert not any(a.email for a in authors)


@pytest.mark.parametrize(
    ("affiliations", "address", "theirs"),
    [
        (("Hill College, Leeds", "Bay Institute, Bergen"), "bm7@mail.example", True),
        (("Hill College, Leeds", "Bay Institute, Bergen"), "info@mail.example", False),
        # Two authors work there: the address has to spell one of them only.
        (("Bay Institute, Bergen", "Bay Institute, Bergen"), "bm7@mail.example", True),
        (("Bay Institute, Bergen", "Bay Institute, Bergen"), "kellmoss@mail.example", False),
        # One author's affiliation is unknown; two addresses.
        (("", "Bay Institute, Bergen"), "bm7@mail.example", False),
        (("Hill College, Leeds", "Bay Institute, Bergen"), "bm7@mail.example; a@x.org", False),
        (("Hill College, Leeds", "Bay Institute"), "bm7@mail.example", False),  # the row says more
    ],
)
def test_an_address_behind_the_affiliation_of_one_author_is_theirs(affiliations, address, theirs):
    """RSC prints "b Institute, City. E-mail: ..." under the byline."""
    authors = _authors(("Ada", "Kell"), ("Bea", "Moss"))
    for author, affiliation in zip(authors, affiliations, strict=True):
        author.affiliation = affiliation
    row = "b\r\nBay Institute, \r\nBergen. E-mail: " + address.replace("@", "@\r\n", 1)
    _harvest([("title", ["A Study", "Ada Kell,a Bea Moss b"]), ("title", [row])], authors, scope=2)
    assert [a.email for a in authors] == [None, address if theirs else None]
    assert not any(_flags(authors))


@pytest.mark.parametrize("marked", [(0,), (0, 2), ()])
def test_a_drawn_envelope_names_the_corresponding_authors_of_an_address_list(marked):
    """Springer prints every author's address on page 1 and an envelope beside some of them."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    # The first address is the end of the second one, and a line break runs through it.
    rows = ["Ada Kell\r\nak@east.\r\nedu", "Bea Moss\r\nbeaak@east.edu", "Ivo Marn\r\nim@x.org"]
    contents = _contents_by_section([("title", ["A Study"]), *(("footnote", [r]) for r in rows)])
    contents.region_summaries = [
        _region_summary(page=1, index=n, label="footnote", content=rows[n], envelope=n in marked)
        for n in range(3)
    ]
    authors = _authors(("Ada", "Kell"), ("Bea", "Moss"), ("Ivo", "Marn"))
    AuthorEmailHarvester(contents).harvest(authors)
    assert [a.email for a in authors] == ["ak@east.edu", "beaak@east.edu", "im@x.org"]
    assert _flags(authors) == [n in marked for n in range(3)]


def test_a_drawn_envelope_counts_in_the_author_list_on_the_last_page():
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    rows = ["Ada Kell\r\ntides7@west.edu", "Bea Moss\r\nbea.moss@east.edu"]
    paper = _contents_by_section(
        [("title", ["A Study", "Ada Kell and Bea Moss"]), ("endnote", rows)]
    )
    for row in paper.sentences[2:]:
        row.page_number = 9
    paper.region_summaries = [
        _region_summary(page=9, index=0, label="text", content=rows[0], envelope=True),
        _region_summary(page=9, index=1, label="text", content=rows[1]),
    ]
    authors = _authors(("Ada", "Kell"), ("Bea", "Moss"))
    scoped = _contents_by_section([("title", ["A Study", "Ada Kell and Bea Moss"])])
    AuthorEmailHarvester(scoped, document=paper).harvest(authors)
    assert [a.email for a in authors] == ["tides7@west.edu", "bea.moss@east.edu"]
    assert _flags(authors) == [True, False]


def test_an_empty_email_from_the_language_model_is_exported_as_null():
    from bibr.export.json_export import _export_author
    from bibr.extract.core_metadata import CoreMetadataExtractor
    from bibr.schemas import AuthorLLM

    authors = CoreMetadataExtractor._convert_llm_authors(
        [
            AuthorLLM(given="Jane", family="Doe", email=None),
            AuthorLLM(given="John", family="Roe", email=""),
        ]
    )

    assert [_export_author(author).email for author in authors] == [None, None]


def test_a_long_list_of_addresses_does_not_part_the_byline_from_its_contact_line():
    """The star in the byline decides whose address it is, not the letters it starts with.

    Every address is a row of its own; counted row by row, the byline is out of sight of the
    contact line, and "quiet" went to the one author whose family name opens it.
    """
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Xia Song1, Lu Sun 1 *, Huafeng Qu2, Jing Jin3, Lulu Feng4",
            "1 West University, Perth, Australia,",
            "2 East Institute, Oslo, Norway,",
            "3 North College, York, United Kingdom,",
            "4 South Hospital, Porto, Portugal",
            "* quiet.life@mail.org",
        ]
    )
    for sentence in contents.sentences:
        sentence.paragraph_id = 1
    authors = _authors(("Xia", "Song"), ("Lu", "Sun"), ("Huafeng", "Qu"), ("Jing", "Jin"))
    AuthorEmailHarvester(contents).harvest(authors)

    assert [(a.family, a.email) for a in authors if a.email] == [("Sun", "quiet.life@mail.org")]
    assert [a.family for a in authors if a.corresponding] == ["Sun"]


@pytest.mark.parametrize("pre_addressed", [False, True])
@pytest.mark.parametrize("second_first", [False, True])
def test_second_address_with_wrapped_tld_behind_address_list_does_not_migrate_to_substring_surname(
    pre_addressed, second_first
):
    """Combined title-page-rows + second-email-address invariant.

    When a multi-row affiliation list separates the byline from a correspondence line
    containing a wrapped TLD, ``long.chunlin@west.ac.uk`` identifies already-addressed
    Chunlin Long and must never migrate to unassigned co-author Wei Lin (whose surname
    is a 3-letter substring of ``chunlin``).
    """
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    pair = ["long@east.org", "long.chunlin@west. ac.uk"]
    if second_first:
        pair.reverse()
    contents = _make_contents_with_text(
        [
            "Ethnobotany Study",
            "Chunlin Long1*, Wei Lin2",
            "1 West University, Kunming, China,",
            "2 East Institute, Beijing, China,",
            "3 North College, Shanghai, China,",
            "4 South Lab, Guangzhou, China",
            f"* Correspondence: {'; '.join(pair)}",
        ]
    )
    for sentence in contents.sentences[2:6]:
        sentence.paragraph_id = 2
    authors = _authors(("Chunlin", "Long"), ("Wei", "Lin"))
    if pre_addressed:
        authors[0].email = "long@east.org"
        authors[0].corresponding = True

    AuthorEmailHarvester(contents).harvest(authors)

    expected_long = (
        "long@east.org" if (pre_addressed or not second_first) else "long.chunlin@west.ac.uk"
    )
    assert [(a.family, a.email, a.corresponding) for a in authors] == [
        ("Long", expected_long, True),
        ("Lin", None, False),
    ]


def test_complete_short_addresses_blocks_unselected_front_record_and_references():
    """Address completion must not read unselected front-page records or references."""
    from types import SimpleNamespace

    from bibr.extract.author_email_harvester import AuthorEmailHarvester
    from bibr.paper_contents import CanonicalSection

    sections = [
        SimpleNamespace(
            section_id=1, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=2, header=None, section_type=CanonicalSection.TITLE, page_number=1
        ),
        SimpleNamespace(
            section_id=3, header=None, section_type=CanonicalSection.FOOTNOTE, page_number=1
        ),
        SimpleNamespace(
            section_id=4,
            header="References",
            section_type=CanonicalSection.REFERENCES,
            page_number=2,
        ),
    ]
    scoped_sents = [
        SimpleNamespace(text="Selected Study", section_id=1, page_number=1, text_id=1),
        SimpleNamespace(text="Alice Lee, Bob Tan", section_id=1, page_number=1, text_id=2),
    ]
    unselected_sents = [
        SimpleNamespace(text="Neighbouring Article", section_id=2, page_number=1, text_id=3),
        SimpleNamespace(text="Email: lee@west-uni.de", section_id=3, page_number=1, text_id=4),
        SimpleNamespace(
            text="Tan B. Contact: tan@east.org", section_id=4, page_number=2, text_id=5
        ),
    ]
    authors = _authors(("Alice", "Lee"), ("Bob", "Tan"))
    authors[0].email = "lee@west-uni"
    authors[1].email = "tan@east"

    AuthorEmailHarvester(
        SimpleNamespace(sections=[sections[0]], sentences=scoped_sents),
        document=SimpleNamespace(sections=sections, sentences=scoped_sents + unselected_sents),
    ).harvest(authors)

    assert [a.email for a in authors] == ["lee@west-uni", "tan@east"]


def test_complete_short_addresses_rechecks_ownership_and_preserves_distinct_addresses():
    """Completed addresses must pass _attach_email() and never duplicate another author's email."""
    from bibr.extract.author_email_harvester import AuthorEmailHarvester

    contents = _make_contents_with_text(
        [
            "Distinct Email Study",
            "Alice Lee, Bob Lee, Omar Reyes",
            "Correspondence: lee@west-uni.de; omar.reyes@lab.org",
        ]
    )
    authors = _authors(("Alice", "Lee"), ("Bob", "Lee"), ("Omar", "Reyes"))
    authors[0].email = "lee@west-uni"
    authors[1].email = "lee@west-uni.de"  # already claimed by Bob Lee
    authors[2].email = "omar.reyes@lab"

    AuthorEmailHarvester(contents).harvest(authors)

    # Alice must not steal/duplicate Bob's already-owned email; Omar completes cleanly.
    assert authors[0].email == "lee@west-uni"
    assert authors[1].email == "lee@west-uni.de"
    assert authors[2].email == "omar.reyes@lab.org"
