"""Bylines in which the affiliation key does not immediately follow a surname."""

from __future__ import annotations

import pytest

from bibr.extract.front_role import build_front_regions
from bibr.front_tagger.assemble import _repeated_keyed_byline, assemble
from bibr.front_tagger.contract import build_tagger_input

from .helpers import label, regions, tagger_input


def _read(byline, *affiliations):
    inp = tagger_input(("doc_title", "A study of tides"), ("text", byline), *affiliations)
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AFFILIATION", "West University"),
        ("AFFILIATION", "East University"),
    )
    return assemble(inp, tags, [1.0] * len(tags), rules=True)


def test_credentials_separate_the_surname_from_the_letter_keys():
    got = _read(
        "Lena Silva, MD, PhD,b and Omar Morn, MSc, MDa,b",
        ("text", "a West University"),
        ("text", "b East University"),
    )
    assert [(a.family, a.affiliation) for a in got.byline.authors] == [
        ("Silva", "East University"),
        ("Morn", "West University; East University"),
    ]


@pytest.mark.parametrize(
    ("styled", "family", "address"),
    [
        ("Lena Morna,<sup>b</sup> and Omar Morn,a", "Morna", "East University"),
        ("Lena Morn<sup>a,b</sup> and Omar Morn,a", "Morn", "West University; East University"),
        ("Lena Morna,<sup>b</sup> and Other Morn,a", "Morn", "West University; East University"),
        (None, "Morn", "West University; East University"),
    ],
)
def test_raised_letter_keeps_the_surname_intact_only_with_matching_print(styled, family, address):
    rows = [
        {"label": "text", "content": "Lena Morna,b\r\nand Omar Morn,a"},
        {"label": "text", "content": "a West University"},
        {"label": "text", "content": "b East University"},
    ]
    plain = build_tagger_input(build_front_regions([rows]))
    rows[0]["_styled"] = styled
    inp = build_tagger_input(build_front_regions([rows]))
    assert (inp.text, inp.words, inp.features) == (plain.text, plain.words, plain.features)
    tags = label(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morna"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AFFILIATION", "West University"),
        ("AFFILIATION", "East University"),
    )
    first = assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors[0]
    assert (first.family, first.affiliation) == (family, address)


@pytest.mark.parametrize("raised", [True, False])
def test_raised_address_key_can_follow_an_untagged_tail(raised):
    inp = build_tagger_input(
        build_front_regions(
            [
                [
                    {"label": "text", "content": "Lena Silva,a and Omar Morn,b"},
                    {"label": "text", "content": "a West University"},
                    {
                        "label": "text",
                        "content": "London b\nEast University",
                        "_styled": "London <sup>b</sup> East University" if raised else None,
                    },
                ]
            ]
        )
    )
    tags = label(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AFFILIATION", "West University"),
        ("AFFILIATION", "East University"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == (
        ["West University", "East University"] if raised else ["", ""]
    )


def test_untagged_department_word_carries_the_key_and_remains_in_the_address():
    got = _read(
        "Lena Silva, a and Omar Morn, b",
        ("text", "aDepartment West University"),
        ("text", "bInstitute East University"),
    )
    assert [a.affiliation for a in got.byline.authors] == [
        "Department West University",
        "Institute East University",
    ]
    assert got.unattached_affiliations == []


def test_postnominals_can_carry_numeric_keys():
    got = _read(
        "Lena Silva, MD, FACS2, Omar Morn, MS, FRCS1",
        ("text", "1. West University"),
        ("text", "2. East University"),
    )
    assert [a.affiliation for a in got.byline.authors] == ["East University", "West University"]


@pytest.mark.parametrize("separator", [".", ";"])
def test_untagged_punctuation_can_end_an_address_before_the_next_key(separator):
    got = _read(
        "Lena Silva2), Omar Morn1)",
        ("footnote", f"1) West University{separator} 2) East University"),
    )
    assert [a.affiliation for a in got.byline.authors] == ["East University", "West University"]


def test_untagged_prose_between_addresses_does_not_confirm_a_key():
    got = _read(
        "Lena Silva2), Omar Morn1)",
        ("footnote", "1) West University. Award no. 2) East University"),
    )
    assert not any(a.affiliation for a in got.byline.authors)


def test_credentials_without_keys_and_free_prose_do_not_assign_affiliations():
    got = _read(
        "Lena Silva, MSc, Omar Morn, Professor at a college",
        ("text", "a West University"),
        ("text", "c East University"),
    )
    assert [(a.family, a.affiliation) for a in got.byline.authors] == [
        ("Silva", ""),
        ("Morn", ""),
    ]


@pytest.mark.parametrize(
    ("address", "expected"),
    [("noorkhan@example.org", "noorkhan@example.org"), ("minakhan@example.org", None)],
)
def test_contact_name_outranks_a_surname_but_cannot_claim_another_full_name(address, expected):
    inp = tagger_input(
        ("text", f"Corresponding author\nNoor Khan Ahmed,\n{address}"),
        ("text", "Noor Khan Ahmed, Mina Khan"),
    )
    tags = label(
        inp,
        ("EMAIL", address),
        ("GIVEN", "Noor Khan"),
        ("FAMILY", "Ahmed"),
        ("GIVEN", "Mina"),
        ("FAMILY", "Khan"),
    )
    authors = assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors
    assert [(a.corresponding, a.email) for a in authors] == [
        (True, expected),
        (False, None),
    ]


def test_one_region_can_hold_both_an_affiliation_and_a_correspondence_note():
    inp = tagger_input(
        ("text", "Nadia Vega, Taro Mori"),
        ("text", "West University; vega@example.org * Correspondence: mori@example.org"),
    )
    tags = label(
        inp,
        ("GIVEN", "Nadia"),
        ("FAMILY", "Vega"),
        ("GIVEN", "Taro"),
        ("FAMILY", "Mori"),
        ("AFFILIATION", "West University"),
        ("EMAIL", "vega@example.org"),
        ("EMAIL", "mori@example.org"),
    )
    authors = assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors
    assert [(a.corresponding, a.email) for a in authors] == [
        (False, "vega@example.org"),
        (True, "mori@example.org"),
    ]


@pytest.mark.parametrize("initials", ["(N.V.)", "(N.V"])
def test_email_initials_do_not_make_a_shared_institution_ambiguous(initials):
    inp = tagger_input(
        ("text", "Nadia Vega, Taro Mori"),
        ("text", f"West University; vega@example.org {initials}"),
    )
    tags = label(
        inp,
        ("GIVEN", "Nadia"),
        ("FAMILY", "Vega"),
        ("GIVEN", "Taro"),
        ("FAMILY", "Mori"),
        ("AFFILIATION", "West University"),
        ("EMAIL", "vega@example.org"),
        ("AFFILIATION", initials),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == ["West University"] * 2
    tags = ["O" if tag.endswith("EMAIL") else tag for tag in tags]
    without_email = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert not any(a.affiliation for a in without_email.byline.authors)


def test_single_corresponding_symbol_precedes_a_directory_of_named_addresses():
    inp = tagger_input(
        ("text", "Nadia Vega*, Taro Mori"),
        (
            "text",
            "* Corresponding author. E-mail addresses: vega@example.org (N. Vega), "
            "mori@example.org (T. Mori).",
        ),
    )
    tags = label(
        inp,
        ("GIVEN", "Nadia"),
        ("FAMILY", "Vega"),
        ("AUTHOR_MARK", "*"),
        ("GIVEN", "Taro"),
        ("FAMILY", "Mori"),
        ("EMAIL", "vega@example.org"),
        ("EMAIL", "mori@example.org"),
    )
    authors = assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors
    assert [(a.corresponding, a.email) for a in authors] == [
        (True, "vega@example.org"),
        (False, "mori@example.org"),
    ]


@pytest.mark.parametrize(
    ("marks", "first"),
    [
        ("1 2 1", "West University"),
        ("1 2\r\n1", "West University"),
        ("1, 2 2\r\n1", "West University; East University"),
    ],
)
def test_detached_superscripts_are_read_in_byline_order(marks, first):
    inp = tagger_input(
        ("text", f"Lena Silva , Omar Morn , Kai Reed\r\n{marks}"),
        ("text", "1. West University 2. East University"),
    )
    tags = label(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("GIVEN", "Kai"),
        ("FAMILY", "Reed"),
        ("AUTHOR_MARK", " ".join(marks.split())),
        ("AFFILIATION", "West University"),
        ("AFFILIATION", "East University"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == [
        first,
        "East University",
        "West University",
    ]
    assert got.unattached_affiliations == []


@pytest.mark.parametrize(
    "byline",
    [
        "Lena Silva, Omar Morn 1 2",
        "Lena Silva, Omar Morn\n1 2 1",
        "Lena Silva, Omar Morn\n1 3",
        "Lena Silva1, Omar Morn\n1 2",
        "Lena Silva, Omar Morn\n1, 2",
        "Lena Silva, Omar Morn\n1, 2\n3",
        "Lena Silva, Omar Morn 1\n2",
    ],
)
def test_do_not_guess_a_detached_sequence_from_ambiguous_evidence(byline):
    got = _read(byline, ("text", "1. West University"), ("text", "2. East University"))
    assert [a.affiliation for a in got.byline.authors] != ["West University", "East University"]


def _cover_and_byline(second):
    cover = "Lena Silva, Omar Morn, and Ana Maria ´ Rosa Reed"
    inp = build_tagger_input(
        regions(("text", cover))
        + regions(("text", second), ("footnote", "1 West University, 2 East University"), page=1)
    )
    tags = label(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AFFILIATION", "Ana Maria ´ Rosa Reed"),
        ("AUTHOR_MARK", "1"),
        ("AUTHOR_MARK", "2" if "2" in second else "1"),
        ("AFFILIATION", "West University"),
        ("AFF_MARK", "2"),
        ("AFFILIATION", "East University"),
    )
    tags[next(i for i, word in enumerate(inp.words) if word.region == 2)] = "B-AFF_MARK"
    return inp, tags


@pytest.mark.parametrize("accent", ["´", "¨", "ˇ"])
def test_keyed_byline_on_the_article_repeats_the_entire_cover_byline(accent):
    inp, tags = _cover_and_byline(f"Lena Silva1, Omar Morn2, and Ana Maria {accent} Rosa Reed1,2")
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [(a.given, a.family, a.affiliation) for a in got.byline.authors] == [
        ("Lena", "Silva", "West University"),
        ("Omar", "Morn", "East University"),
        ("Ana Maria Rosa", "Reed", "West University; East University"),
    ]
    assert got.unattached_affiliations == []


@pytest.mark.parametrize(
    "second",
    [
        "Lena Silva1, Omar Morn2, and Ada Maria Rosa Reed1,2",
        "Lena Silva1, Omar Morn2, and Ana Maria Rosa Reed3",
        "Lena Silva1, Omar Morn2, and Ana Maria Rosa Reed",
        "Lena Silva1, Omar Morn1, and Ana Maria Rosa Reed1",
        "Lena Silva1, Omar Morn2, and Ana Maria / Rosa Reed1",
        "Lena Silva1, Omar Morn2, and Ana Maria Rosa Reed ´ 1",
    ],
)
def test_unconfirmed_or_incompletely_numbered_second_byline_does_not_replace_the_cover(second):
    inp, tags = _cover_and_byline(second)
    assert _repeated_keyed_byline(inp, tags) == tags


@pytest.mark.parametrize(
    ("note", "confirmed"),
    [
        ("3Lead contact", True),
        ("3 These authors contributed equally", True),
        ("3 Another University", False),
        ("4 Corresponding author", False),
    ],
)
def test_repeated_byline_requires_an_explanation_for_additional_markers(note, confirmed):
    inp = build_tagger_input(
        regions(("text", "Nadia Vega, Taro Mori, Ana Reed"))
        + regions(
            ("text", "Nadia Vega,1,3 Taro Mori,2 and Ana Reed1,2"),
            ("text", "1West University"),
            ("text", "2East University"),
            ("text", note),
            page=1,
        )
    )
    tags = label(
        inp,
        ("GIVEN", "Nadia"),
        ("FAMILY", "Vega"),
        ("GIVEN", "Taro"),
        ("FAMILY", "Mori"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Reed"),
        ("AFFILIATION", "West University"),
        ("AFFILIATION", "East University"),
    )
    for i, word in enumerate(inp.words):
        if word.region in (2, 3) and word.text.isdigit():
            tags[i] = "B-AFF_MARK"
    if not confirmed:
        assert _repeated_keyed_byline(inp, tags) == tags
        return
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [(a.family, a.affiliation) for a in got.byline.authors] == [
        ("Vega", "West University"),
        ("Mori", "East University"),
        ("Reed", "West University; East University"),
    ]


def test_near_duplicate_affiliations_with_postal_code_broadcast_single_address():
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Lena Silva, Omar Morn"),
        ("text", "Department of Medicine, North Hospital, Bristol, BS10 5NB, UK"),
        ("text", "Department of Medicine, North Hospital, Bristol, UK"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AFFILIATION", "Department of Medicine, North Hospital, Bristol, BS10 5NB, UK"),
        ("AFFILIATION", "Department of Medicine, North Hospital, Bristol, UK"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert all(
        a.affiliation == got.byline.authors[0].affiliation and a.affiliation
        for a in got.byline.authors
    )
    assert "North Hospital" in got.byline.authors[0].affiliation


def test_inline_numbered_and_symbol_role_affiliations_split_and_clean():
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Lena Silva1, Omar Morn2,3"),
        ("text", "1West University, 2North Hospital, 3East College"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "2"),
        ("AUTHOR_MARK", "3"),
        ("AFFILIATION", "1West University, 2North Hospital, 3East College"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [(a.family, a.affiliation) for a in got.byline.authors] == [
        ("Silva", "West University"),
        ("Morn", "North Hospital; East College"),
    ]

    inp_roles = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Lena Silva*, Omar Morn†"),
        ("text", "*Senior Lecturer, †Research Assistant, West University, York, UK"),
    )
    tags_roles = label(
        inp_roles,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AFFILIATION", "*Senior Lecturer, †Research Assistant, West University, York, UK"),
    )
    got_roles = assemble(inp_roles, tags_roles, [1.0] * len(tags_roles), rules=True)
    assert [a.affiliation for a in got_roles.byline.authors] == [
        "West University, York, UK",
        "West University, York, UK",
    ]


def test_backward_key_expansion_and_glued_digit_ranges():
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Lena Silva1, Omar Morn2"),
        ("text", "1, 2 West University, York"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "2"),
        ("AFFILIATION", "West University, York"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == [
        "West University, York",
        "West University, York",
    ]

    inp2 = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Lena Silva1, Omar Morn2"),
        ("text", "1-2Widyatama University, Bandung"),
    )
    tags2 = label(
        inp2,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "2"),
        ("AFFILIATION", "1-2Widyatama University, Bandung"),
    )
    got2 = assemble(inp2, tags2, [1.0] * len(tags2), rules=True)
    assert [a.affiliation for a in got2.byline.authors] == [
        "Widyatama University, Bandung",
        "Widyatama University, Bandung",
    ]


def test_shared_email_directory_with_3_plus_authors_does_not_flag_all():
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Ada Kell, Bea Moss, Ivo Marn, Tea Roth"),
        ("text", "Author information: akell@u.edu, bmoss@u.edu, imarn@u.edu, troth@u.edu"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
        ("EMAIL", "akell@u.edu"),
        ("EMAIL", "bmoss@u.edu"),
        ("EMAIL", "imarn@u.edu"),
        ("EMAIL", "troth@u.edu"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert not all(a.corresponding for a in got.byline.authors)


def test_sole_author_with_correspondence_cue_flagged_corresponding():
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Jennifer Randall"),
        ("text", "Corresponding author: Department of Education, University of Michigan"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Jennifer"),
        ("FAMILY", "Randall"),
        ("AFFILIATION", "Department of Education, University of Michigan"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert len(got.byline.authors) == 1
    assert got.byline.authors[0].corresponding is True


def test_plural_corresponding_authors_flag_following_region_entries():
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Ada Kell, Bea Moss, Ivo Marn, Tea Roth"),
        ("text", "Corresponding authors: Ada Kell, West University. Email: akell@u.edu"),
        ("text", "Bea Moss, East College. Email: bmoss@u.edu"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
        ("EMAIL", "akell@u.edu"),
        ("EMAIL", "bmoss@u.edu"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.corresponding for a in got.byline.authors] == [True, True, False, False]


def test_uncued_lowercase_prefix_word_like_escience_is_not_stripped_as_key():
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Ada Kell, Bea Moss"),
        ("text", "eScience Institute, University of Washington, Seattle, USA"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("AFFILIATION", "eScience Institute, University of Washington, Seattle, USA"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == [
        "eScience Institute, University of Washington, Seattle, USA",
        "eScience Institute, University of Washington, Seattle, USA",
    ]


def test_two_author_star_correspondence_disambiguates_when_both_emails_printed():
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Ada Kell*, Bea Moss"),
        ("text", "*Correspondence: akell@u.edu; Bea Moss: bmoss@u.edu"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("AUTHOR_MARK", "*"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("EMAIL", "akell@u.edu"),
        ("EMAIL", "bmoss@u.edu"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.corresponding for a in got.byline.authors] == [True, False]


def test_keyed_near_duplicate_affiliations_resolve_keys_before_dedup():
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Ada Kell 1, Bea Moss 2, Ivo Marn 3"),
        ("text", "1 West University, 12345 York"),
        ("text", "2 West University, York"),
        ("text", "3 East College, Leeds"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
        ("AFFILIATION", "West University, 12345 York"),
        ("AFFILIATION", "West University, York"),
        ("AFFILIATION", "East College, Leeds"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [(a.family, a.affiliation) for a in got.byline.authors] == [
        ("Kell", "West University, 12345 York"),
        ("Moss", "West University, York"),
        ("Marn", "East College, Leeds"),
    ]


def test_unmarked_street_number_range_is_not_stripped_as_affiliation_keys():
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Ada Kell, Bea Moss"),
        ("text", "12-14 High Street, West University, Oxford, UK"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("AFFILIATION", "12-14 High Street, West University, Oxford, UK"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == [
        "12-14 High Street, West University, Oxford, UK",
        "12-14 High Street, West University, Oxford, UK",
    ]


def test_superscript_byline_marks_confirm_leading_digit_range_affiliation():
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", "Lena Silva¹, Omar Morn², Bea Moss³"),
        ("text", "1-2 West University, York"),
        ("text", "3 East College, Leeds"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("AFFILIATION", "1-2 West University, York"),
        ("AFFILIATION", "3 East College, Leeds"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [(a.family, a.affiliation) for a in got.byline.authors] == [
        ("Silva", "West University, York"),
        ("Morn", "West University, York"),
        ("Moss", "East College, Leeds"),
    ]
