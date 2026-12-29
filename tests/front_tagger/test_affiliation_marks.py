"""Bylines in which the affiliation key does not immediately follow a surname."""

from __future__ import annotations

import re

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


_COLLEGES = {"a": "West College", "b": "East College", "c": "South College", "e": "Hill College"}


def _raised(styled, *families, print_styles=True, tag_keys=False):
    """[(family, affiliation)] of a byline whose marks ``styled`` raises.

    No key is tagged; with ``tag_keys`` those in front of the addresses are.
    """
    rows = [
        {"label": "text", "content": styled.replace("<sup>", "").replace("</sup>", "")},
        *[{"label": "text", "content": f"{key} {name}"} for key, name in _COLLEGES.items()],
    ]
    if print_styles:
        rows[0]["_styled"] = styled
    inp = build_tagger_input(build_front_regions([rows]))
    names = [span for f in families for span in (("GIVEN", "Lena"), ("FAMILY", f))]
    tags = label(inp, *names, *[("AFFILIATION", name) for name in _COLLEGES.values()])
    for i, word in enumerate(inp.words):
        if tag_keys and word.text in _COLLEGES and tags[i + 1] == "B-AFFILIATION":
            tags[i] = "B-AFF_MARK"
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    return [(a.family, a.affiliation) for a in got.byline.authors]


def test_raised_keys_are_read_behind_a_symbol_and_as_a_run():
    # "Silva" and "Morne" end in a letter that is a key too, but theirs is not raised.
    styled = (
        "Lena Silva,†<sup>b</sup> Lena Morne,<sup>bc</sup> Lena Roth,†<sup>a</sup>\r\n"
        "Lena Marn *<sup>e</sup> and Lena Kell*<sup>c</sup>, Lena Tana<sup>†b</sup>"
    )
    families = ["Silva", "Morne", "Roth", "Marn", "Kell", "Tana"]
    assert _raised(styled, *families) == [
        ("Silva", "East College"),
        ("Morne", "East College; South College"),
        ("Roth", "West College"),
        ("Marn", "Hill College"),
        ("Kell", "South College"),
        ("Tana", "East College"),
    ]
    # Without the print nothing tells the run "bc" from a word.
    assert not any(";" in address for _, address in _raised(styled, *families, print_styles=False))


def test_a_raised_key_in_superscript_characters_is_read_as_before():
    styled = "Lena Silva,<sup>ᵇ</sup> Lena Marn,<sup>ᶜ</sup>"
    assert _raised(styled, "Silva", "Marn") == [
        ("Silva", "East College"),
        ("Marn", "South College"),
    ]


@pytest.mark.parametrize("printed", ["<sup>aa</sup>", "be<sup>c</sup>", "bc"])
def test_a_run_of_keys_is_raised_and_has_no_letter_twice(printed):
    # Long lists go on after "z" with "aa", which is not affiliation a.
    styled = f"Lena Roth,{printed} Lena Marn,<sup>c</sup>"
    assert _raised(styled, "Roth", "Marn")[0] == ("Roth", "")


def test_a_raised_key_glued_to_the_surname_before_a_second_one_still_comes_off():
    styled = "Lena Roth<sup>a,</sup> <sup>b</sup>, Lena Marn<sup>c,</sup> <sup>e</sup>"
    assert _raised(styled, "Rotha", "Marnc") == [
        ("Roth", "West College; East College"),
        ("Marn", "South College; Hill College"),
    ]


def test_a_raised_letter_is_a_key_even_when_no_affiliation_has_it():
    # OCR lost the "g" in front of the address; the name still ends before it.
    styled = "Lena Roth<sup>g</sup>, Lena Marn<sup>a,g</sup>, Lena Tana<sup>b</sup>"
    families = ["Rothg", "Marna", "Tanab"]
    assert _raised(styled, *families, tag_keys=True) == [
        ("Roth", ""),
        ("Marn", "West College"),
        ("Tana", "East College"),
    ]
    flat = _raised(styled, *families, print_styles=False, tag_keys=True)
    assert flat[0] == ("Rothg", "")


def test_a_key_in_a_superscript_character_comes_off_the_surname():
    byline = "Lena Rothᵃ,ᵇ, Lena Marnᶜ, Lena Silvaª, Lena Tanaᵍ"
    families = ["Rothᵃ", "Marnᶜ", "Silvaª", "Tanaᵍ"]
    assert _raised(byline, *families, print_styles=False, tag_keys=True) == [
        ("Roth", "West College; East College"),
        ("Marn", "South College"),
        ("Silva", "West College"),
        ("Tana", ""),
    ]


def test_a_connective_behind_a_star_is_no_key_unless_raised():
    styled = "Lena Silva,<sup>a</sup> Lena Morn,<sup>b</sup> Lena Roth<sup>c</sup>* e Lena Marn<sup>a</sup>"
    assert _raised(styled, "Silva", "Morn", "Rothc", "Marna") == [
        ("Silva", "West College"),
        ("Morn", "East College"),
        ("Roth", "South College"),
        ("Marn", "West College"),
    ]


def test_the_raised_print_of_a_long_byline_is_read_once(monkeypatch):
    from bibr.utils import inline_markup

    parsed = []
    parse = inline_markup.parse
    monkeypatch.setattr(inline_markup, "parse", lambda text: parsed.append(text) or parse(text))
    styled = ", ".join(["Lena Morn *<sup>a</sup>", "Lena Silva,<sup>bc</sup>"] * 20)
    got = _raised(styled, *["Morn", "Silva"] * 20)
    assert got == [("Morn", "West College"), ("Silva", "East College; South College")] * 20
    assert parsed == [styled]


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


@pytest.mark.parametrize("degree", ["FRCSEd", "FRCPath", "MRCPsych", "FRCPEdin", "DrPH"])
@pytest.mark.parametrize(("first", "second"), [("1", "2"), ("a", "b")])
def test_a_degree_in_mixed_case_stands_between_a_name_and_its_keys(degree, first, second):
    got = _read(
        f"Lena Silva, {degree}{second}, Omar Morn, MD, {degree}{first},{second}",
        ("text", f"{first} West University"),
        ("text", f"{second} East University"),
    )
    assert [(a.family, a.affiliation) for a in got.byline.authors] == [
        ("Silva", "East University"),
        ("Morn", "West University; East University"),
    ]


@pytest.mark.parametrize("surname", ["McDonald", "DeWitt", "MacRae", "DSouza", "MRCook"])
def test_a_surname_in_mixed_case_is_no_degree(surname):
    # The tags left an author out: the "1" is theirs, not Silva's.
    got = _read(
        f"Lena Silva, {surname}1, Omar Morn2",
        ("text", "1 West University"),
        ("text", "2 East University"),
    )
    assert [(a.family, a.affiliation) for a in got.byline.authors] == [("Silva", ""), ("Morn", "")]


def _coded(byline, *names):
    inp = tagger_input(
        ("doc_title", "A study of tides"),
        ("text", byline),
        ("text", "1 West University"),
        ("text", "2 East University"),
    )
    tags = label(
        inp,
        ("TITLE", "A study of tides"),
        *names,
        ("AFF_MARK", "1"),
        ("AFFILIATION", "West University"),
        ("AFFILIATION", "East University"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    return [(a.given, a.family, a.affiliation) for a in got.byline.authors]


@pytest.mark.parametrize("keys", [[("AUTHOR_MARK", "1,2")], []])
def test_a_contribution_code_and_the_keys_stand_before_the_name(keys):
    # The tagger read the lone "A" as a name.
    got = _coded(
        "BCE 1 Lena Silva\r\nA 1,2 Omar Morn\r\nEF 2 Tea Roth",
        *[("GIVEN", "Lena"), ("FAMILY", "Silva"), ("GIVEN", "A"), *keys],
        *[("GIVEN", "Omar"), ("FAMILY", "Morn"), ("GIVEN", "Tea"), ("FAMILY", "Roth")],
    )
    assert got == [
        ("Lena", "Silva", "West University"),
        ("Omar", "Morn", "West University; East University"),
        ("Tea", "Roth", "East University"),
    ]


@pytest.mark.parametrize(
    ("byline", "first", "second"),
    [
        ("A Silva 1\r\nB Morn 2", "A", "B"),  # initials
        ("Lena Silva A 1\r\nOmar Morn B 2", "Lena", "Omar"),  # the code follows the name
    ],
)
def test_a_capital_that_is_no_contribution_code_before_a_name_stays(byline, first, second):
    got = _coded(
        byline,
        *[("GIVEN", first), ("FAMILY", "Silva"), ("AUTHOR_MARK", "1")],
        *[("GIVEN", second), ("FAMILY", "Morn"), ("AUTHOR_MARK", "2")],
    )
    assert got == [(first, "Silva", "West University"), (second, "Morn", "East University")]


@pytest.mark.parametrize(
    "byline",
    [
        "Kell A1, Silva\r\nD1, Morn E2, Roth\r\nC1, Tana B2",
        "Kell A1 Silva\r\nD1 Morn E2 Roth\r\nC1 Tana B2",
        "Kell\r\nA1, Silva\r\nD1, Morn\r\nE2, Roth\r\nC1, Tana\r\nB2",
        # One line alone reads "D1 Morn".
        "Kell A1 Silva\r\nD1 Morn\r\nE2 Roth C1 Tana B2",
    ],
)
def test_an_initial_that_opens_a_line_is_no_contribution_code(byline):
    names = ["Kell A 1", "Silva D 1", "Morn E 2", "Roth C 1", "Tana B 2"]
    fields = ("FAMILY", "GIVEN", "AUTHOR_MARK")
    got = _coded(
        byline, *[pair for name in names for pair in zip(fields, name.split(), strict=True)]
    )
    place = {"1": "West University", "2": "East University"}
    assert got == [(g, f, place[key]) for f, g, key in map(str.split, names)]


def test_title_lines_that_look_coded_keep_their_first_words():
    title = "GABA 1 receptors in the tide and\r\nGABA 2 receptors in the moon"
    inp = tagger_input(("doc_title", title), ("text", "Lena Silva"))
    printed = " ".join(title.split())
    tags = label(inp, ("TITLE", printed), ("GIVEN", "Lena"), ("FAMILY", "Silva"))
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert got.title_keywords.title == printed


def test_a_surname_before_a_comma_is_no_contribution_code():
    got = _coded(
        "ABE, Lena 1\r\nGABE, Omar 2",
        *[("FAMILY", "ABE"), ("GIVEN", "Lena"), ("AUTHOR_MARK", "1")],
        *[("FAMILY", "GABE"), ("GIVEN", "Omar"), ("AUTHOR_MARK", "2")],
    )
    assert got == [("Lena", "ABE", "West University"), ("Omar", "GABE", "East University")]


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


@pytest.mark.parametrize(
    "byline",
    [
        ["Lena Silva (Tide Nation),2 and Omar Morn (Harbour Nation)1"],
        # The brackets end in the next text box.
        ["Lena Silva (Tide Nation),2 and Omar Morn (Harbour", "Nation),1"],
        ["Lena Silva (ORCID) 2, Omar Morn (ORCID) 1"],
        # The brackets hold the key itself.
        ["Lena Silva (2), Omar Morn (1)"],
    ],
)
def test_a_key_behind_words_in_brackets_is_the_authors(byline):
    rows = [*byline[1:], "1 West University", "2 East University"]
    got = _read(byline[0], *(("text", row) for row in rows))
    assert [(a.family, a.affiliation) for a in got.byline.authors] == [
        ("Silva", "East University"),
        ("Morn", "West University"),
    ]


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


@pytest.mark.parametrize("initials", ["(N.V.)", "(N.V", "(N.-A.V.)", "(N.A.-V", "or"])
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


def _corresponding(byline, *notes):
    """The family names flagged; a "*" may follow a name of the byline."""
    inp = tagger_input(
        ("doc_title", "A study of tides"), ("text", byline), *[("footnote", n) for n in notes]
    )
    spans = [("TITLE", "A study of tides")]
    for name in byline.split(", "):
        given, family = name.rstrip("*").rsplit(" ", 1)
        spans += [("GIVEN", given), ("FAMILY", family)]
        if name.endswith("*"):
            spans.append(("AUTHOR_MARK", "*"))
    tags = label(inp, *spans)
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    return [a.family for a in got.byline.authors if a.corresponding]


def test_a_star_before_author_to_whom_keys_the_corresponding_author():
    byline = "Ada Kell, Bea Moss*, Ivo Marn"
    note = "* Author to whom any correspondence should be addressed."
    assert _corresponding(byline, note) == ["Moss"]


@pytest.mark.parametrize("end", ["", "."])
def test_the_star_of_an_equal_contribution_note_is_not_the_next_lines_cue(end):
    note = f"* These authors contributed equally{end}\r\nCorrespondence: Ivo Marn, West University"
    assert _corresponding("Ada Kell*, Bea Moss*, Ivo Marn", note) == ["Marn"]


def test_a_surname_of_two_letters_is_read_in_the_correspondence_note():
    byline = "Ada Li, Bea Moss, Ivo Le, Tea Roth"
    note = "Correspondence: Ivo Le (office@u.edu) Ada Li (desk@u.edu)"
    assert _corresponding(byline, note) == ["Li", "Le"]
    # The letters of "Ada Li" are in "Canada Limited", the words are not.
    assert _corresponding(byline, "Correspondence: Tides of Canada Limited (office@u.edu)") == []


@pytest.mark.parametrize(
    ("cue", "entry", "flagged"),
    [
        ("Corresponding author:", "Bea Moss, West University, York", ["Moss"]),
        ("Correspondence", "B. Moss, West University, York", ["Moss"]),
        ("Correspondence", "B. C. Moss, West University, York", ["Moss"]),
        ("* Corresponding author", "Prof. Dr. Bea Moss\r\nWest University, York", ["Moss"]),
        # Two authors are "A. Kell".
        ("Correspondence", "A. Kell, West University, York", []),
        # The name does not open the entry.
        ("Correspondence", "Office of Bea Moss, West University, York", []),
        # The cue has an address of its own.
        ("Correspondence to the Institute of Law", "Bea Moss, West University, York", []),
    ],
)
def test_a_cue_alone_in_its_region_heads_the_name_in_the_next(cue, entry, flagged):
    byline = "Ada Kell, Anna Kell, Bea Cara Moss, Ivo Marn"
    assert _corresponding(byline, cue, entry) == flagged


def test_the_label_of_a_letter_over_its_byline_is_no_correspondence_cue():
    inp = tagger_input(
        ("text", "CORRESPONDENCE"), ("text", "Ada Kell, Bea Moss"), ("doc_title", "Tides, again")
    )
    names = [("GIVEN", "Ada"), ("FAMILY", "Kell"), ("GIVEN", "Bea"), ("FAMILY", "Moss")]
    tags = label(inp, *names, ("TITLE", "Tides, again"))
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.corresponding for a in got.byline.authors] == [False, False]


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


_JOINED = "Departments of ¹Medicine and ⁴Surgery, West University, ⁵Heart Center, York"


@pytest.mark.parametrize(
    ("print_styles", "addresses"),
    [
        (True, ["Medicine; Heart Center, York", "Surgery, West University"]),
        # Without the raised print only a number behind a comma opens an address.
        (False, ["Heart Center, York", ""]),
    ],
)
def test_an_address_with_raised_keys_in_it_is_cut_at_them(print_styles, addresses):
    plain = _JOINED.translate(str.maketrans("¹⁴⁵", "145"))
    rows = [
        {"label": "text", "content": "Lena Silva1,5, Omar Morn4"},
        {"label": "text", "content": plain},
    ]
    if print_styles:
        rows[0]["_styled"] = "Lena Silva<sup>1,5</sup>, Omar Morn<sup>4</sup>"
        rows[1]["_styled"] = re.sub(r"(?<=\s)([145])", r"<sup>\1</sup>", plain)
    inp = build_tagger_input(build_front_regions([rows]))
    tags = label(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("AUTHOR_MARK", "1,5"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "4"),
        ("AFFILIATION", plain),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == addresses


def test_the_parts_of_an_address_cut_at_a_raised_key_have_no_line_breaks():
    # A box for every printed line.
    plain = str.maketrans("¹²", "12")
    styled = str.maketrans({"¹": "<sup>1</sup>", "²": "<sup>2</sup>"})
    rows = [
        {"label": "text", "content": s.translate(plain), "_styled": s.translate(styled)}
        for s in ("Lena Silva¹, Omar Morn²", "¹West", "University ²East", "College")
    ]
    inp = build_tagger_input(build_front_regions([rows]))
    tags = label(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "2"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "West\nUniversity 2East\nCollege"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == ["West University", "East College"]


@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize(
    ("byline", "address", "linked"),
    [
        ("Lena Silva1, Omar Morn2", "1,2 Department of Ships, West University", (1, 1)),
        # The numbers stand in front of the names. Read as usual, "2" is the first author's.
        ("1Lena Silva & 2 Prof. Omar Morn", "1,2 Department of Ships, West University", (1, 1)),
        ("1Lena Silva, 2Omar Morn", "2 Department of Ships, West University", (0, 1)),
        ("Lena Silva2, 1Omar Morn", "2 Department of Ships, West University", (1, 0)),
    ],
)
def test_the_numbers_of_an_address_link_its_authors(byline, address, linked, tagged):
    """The tagger can read "1,2 Department" as the address, or mark the numbers as keys."""
    rows = [
        {
            "label": "text",
            "content": text,
            "_styled": re.sub(r"([12](?:,[12])?)", r"<sup>\1</sup>", text),
        }
        for text in (byline, address)
    ]
    inp = build_tagger_input(build_front_regions([rows]))
    keys, _, name = address.partition(" ")
    fields = {"Lena": "GIVEN", "Omar": "GIVEN", "Silva": "FAMILY", "Morn": "FAMILY"}
    names = re.findall(r"Lena|Silva|Omar|Morn|(?<!^)\d", byline)
    tags = label(
        inp,
        *((fields.get(word, "AUTHOR_MARK"), word) for word in names),
        *([("AFF_MARK", keys), ("AFFILIATION", name)] if tagged else [("AFFILIATION", address)]),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == [name if one else "" for one in linked]


@pytest.mark.parametrize("raised", [True, False])
def test_a_raised_key_in_front_of_the_name_in_a_note_keys_the_address_behind_it(raised):
    """ "¹Lena Silva (lena@west.edu), Department of Soils": the name stands between the two."""
    notes = [
        "1Lena Silva (lena@west.edu), Department of Soils, West University",
        "2 Department of Ships, East University",
    ]
    rows = [{"label": "text", "content": "Lena Silva1, Omar Morn2"}]
    rows += [{"label": "footnote", "content": note} for note in notes]
    if raised:
        rows[0]["_styled"] = "Lena Silva<sup>1</sup>, Omar Morn<sup>2</sup>"
        for row, note in zip(rows[1:], notes, strict=True):
            row["_styled"] = f"<sup>{note[0]}</sup>{note[1:]}"
    inp = build_tagger_input(build_front_regions([rows]))
    tags = label(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "2"),
        ("AFFILIATION", "Department of Soils, West University"),
        ("AFF_MARK", "2"),
        ("AFFILIATION", "Department of Ships, East University"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == [
        "Department of Soils, West University" if raised else "",
        "Department of Ships, East University",
    ]


_THREE_ADDRESSES = [
    "1 Department of Soils, West University",
    "2 Department of Ships, East University",
    "3 Department of Trees, North University",
]


def _link_byline(byline: str, *notes: str, marked: str = ""):
    """The authors of a byline over three numbered addresses. ``marked``: signs with a tag."""
    rows = [
        {"label": "text", "content": text, "_styled": re.sub(r"(\d)", r"<sup>\1</sup>", text)}
        for text in (byline, *_THREE_ADDRESSES, *notes)
    ]
    inp = build_tagger_input(build_front_regions([rows]))
    fields = dict.fromkeys(("Lena", "Omar", "Bea"), "GIVEN")
    fields |= dict.fromkeys(("Silva", "Morn", "Tilman"), "FAMILY")
    # The tagger leaves a number at the start of the line untagged.
    found = re.findall(rf"{'|'.join(fields)}|(?<!^)\d|[{re.escape(marked or ' ')}]", byline)
    spans = [(fields.get(word, "AUTHOR_MARK"), word) for word in found if word != " "]
    for address in _THREE_ADDRESSES:
        spans += [("AFF_MARK", address[0]), ("AFFILIATION", address[2:])]
    tags = label(inp, *spans)
    return assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors


@pytest.mark.parametrize(
    ("byline", "linked"),
    [
        # Numbers in front of the names, with a sign, a bracket or a title between.
        ("1*Lena Silva, 2Omar Morn, 3Bea Tilman", (0, 1, 2)),
        ("1)Lena Silva, 2)Omar Morn, 3)Bea Tilman", (0, 1, 2)),
        ("1 Prof. (Dr.) Lena Silva, 2 Er. Omar Morn, 3 Smt. Bea Tilman", (0, 1, 2)),
        # One number for two names: whose is whose is not clear, so nobody gets an address.
        ("1Lena Silva, Omar Morn, 2Bea Tilman", (None, None, None)),
        # A number that ends the title or counts the line stands in front of the first name.
        ("2 Lena Silva,1 Omar Morn,2 Bea Tilman,3", (0, 1, 2)),
        ("2 Lena Silva1, Omar Morn2, Bea Tilman*,3", (0, 1, 2)),
        ("2 Lena Silva,1Omar Morn,2Bea Tilman, PhD, M.Sc.,3", (0, 1, 2)),
        ("2 Lena Silva,1 Omar Morn,2 Bea Tilman", (0, 1, None)),
    ],
)
def test_numbers_in_front_of_the_names_and_behind_them(byline, linked):
    addresses = [address[2:] for address in _THREE_ADDRESSES]
    assert [author.affiliation for author in _link_byline(byline)] == [
        "" if index is None else addresses[index] for index in linked
    ]


@pytest.mark.parametrize("end", [". ", ", ", "; ", "\n", ", PhD\n", " "])
def test_numbers_in_front_of_the_names_with_the_addresses_in_the_same_block(end):
    """ "¹Lena Silva, ²Omar Morn, ³Bea Tilman. ¹Department of ...": the last "1" is the address's."""
    addresses = [address[2:] for address in _THREE_ADDRESSES]
    text = "1Lena Silva, 2Omar Morn, 3Bea Tilman" + end
    text += " ".join(f"{number}{address}" for number, address in enumerate(addresses, start=1))
    row = {
        "label": "text",
        "content": text,
        "_styled": re.sub(r"(\d)", r"<sup>\1</sup>", text),
    }
    inp = build_tagger_input(build_front_regions([[row]]))
    names = [("GIVEN", "Lena"), ("FAMILY", "Silva"), ("GIVEN", "Omar"), ("FAMILY", "Morn")]
    names += [("GIVEN", "Bea"), ("FAMILY", "Tilman")]
    tags = label(inp, *names, *(("AFFILIATION", address) for address in addresses))
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [author.affiliation for author in got.byline.authors] == addresses


def test_a_sign_in_front_of_a_name_is_not_the_mark_of_the_name_before():
    authors = _link_byline(
        "1Lena Silva, 2*Omar Morn, 3Bea Tilman", "*Corresponding author", marked="*"
    )
    assert [author.corresponding for author in authors] == [False, True, False]


@pytest.mark.parametrize(
    "note",
    [
        "1 Equal contribution. 2 Correspondence: Department of Ships, East University",
        "1 Joint work. *Corresponding author at: Department of Ships, East University",
        "1 These authors contributed equally. Correspondence: Department of Ships, East University",
    ],
)
def test_the_second_note_of_a_footnote_does_not_key_its_address_for_the_first(note):
    """ "¹Equal contribution. ²Correspondence: Department of Ships": the address is the second's."""
    rows = [
        {"label": "text", "content": "Lena Silvaa,1, Omar Mornb,1", "_styled": None},
        {"label": "text", "content": "a Department of Soils, West University"},
        {"label": "text", "content": "b Department of Trees, North University"},
        {"label": "footnote", "content": note, "_styled": re.sub(r"(\d)", r"<sup>\1</sup>", note)},
    ]
    rows[0]["_styled"] = "Lena Silva<sup>a,1</sup>, Omar Morn<sup>b,1</sup>"
    inp = build_tagger_input(build_front_regions([rows]))
    tags = label(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Silvaa"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Mornb"),
        ("AUTHOR_MARK", "1"),
        ("AFF_MARK", "a"),
        ("AFFILIATION", "Department of Soils, West University"),
        ("AFF_MARK", "b"),
        ("AFFILIATION", "Department of Trees, North University"),
        ("AFFILIATION", "Department of Ships, East University"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [author.affiliation for author in got.byline.authors] == [
        "Department of Soils, West University",
        "Department of Trees, North University",
    ]


def _addresses(byline, *rows, spans):
    """The addresses of a byline whose words are tagged as given, with the front-matter rules."""
    inp = tagger_input(("text", byline), *(("text", row) for row in rows))
    tags = label(inp, *spans)
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    return {a.family: a.affiliation for a in got.byline.authors}, got


_LENA = (("GIVEN", "Lena"), ("FAMILY", "Silva"))
_OMAR = (("GIVEN", "Omar"), ("FAMILY", "Morn"))
_BEA = (("GIVEN", "Bea"), ("FAMILY", "Till"))


@pytest.mark.parametrize("closer", [":", " :", ".", ")"])
def test_a_colon_closes_the_key_of_an_address(closer):
    got, _ = _addresses(
        "Lena Silva1 & Omar Morn2",
        f"1{closer} West University",
        f"2{closer} East University",
        spans=(
            *_LENA,
            ("AUTHOR_MARK", "1"),
            *_OMAR,
            ("AUTHOR_MARK", "2"),
            ("AFFILIATION", "West University"),
            ("AFFILIATION", "East University"),
        ),
    )
    assert got == {"Silva": "West University", "Morn": "East University"}


@pytest.mark.parametrize(
    ("byline", "both"),
    [
        ("Lena Silva, Ph.D.1,2, Omar Morn, M.S.2", True),
        ("Lena Silva, M.D., Ph.D.,1,2, Omar Morn, Pharm.D 2", True),
        ("Lena Silva, Ph. D.1,2, Omar Morn, M.S.2", False),  # the space leaves two words
        ("Lena Silva, West.Hall.1,2, Omar Morn, M.S.2", False),  # no degree
    ],
)
def test_keys_are_read_behind_a_degree_with_full_stops(byline, both):
    got, _ = _addresses(
        byline,
        "1. West University",
        "2. East University",
        spans=(
            *_LENA,
            *_OMAR,
            ("AFFILIATION", "West University"),
            ("AFFILIATION", "East University"),
        ),
    )
    if both:
        assert got == {"Silva": "West University; East University", "Morn": "East University"}
    else:
        assert not got["Silva"]


@pytest.mark.parametrize(
    "degree",
    ["BHSc", "MHSc", "BASc", "MASc", "BEng", "MEng", "DEng", "BEd", "MRes", "DClinPsy", "MD."],
)
def test_keys_are_read_behind_a_degree_in_mixed_case_or_with_a_full_stop(degree):
    got, _ = _addresses(
        f"Lena Silva, {degree}1,2, Omar Morn, {degree}2",
        "1. West University",
        "2. East University",
        spans=(
            *_LENA,
            *_OMAR,
            ("AFFILIATION", "West University"),
            ("AFFILIATION", "East University"),
        ),
    )
    assert got == {"Silva": "West University; East University", "Morn": "East University"}


@pytest.mark.parametrize(
    ("second", "tagged"),
    [
        ("bDepartment of Arts, East University", "of Arts, East University"),
        ("bIRCCS Ospedale Est, Rome", "Ospedale Est, Rome"),
    ],
)
def test_a_key_on_the_first_word_is_read_right_behind_another_address(second, tagged):
    first = "Department of Law, West University"
    got, _ = _addresses(
        "Lena Silvaa, Omar Mornb",
        f"a {first} {second}",
        spans=(
            ("GIVEN", "Lena"),
            ("FAMILY", "Silvaa"),
            ("GIVEN", "Omar"),
            ("FAMILY", "Mornb"),
            ("AFFILIATION", first),
            ("AFFILIATION", tagged),
        ),
    )
    assert got == {"Silva": first, "Morn": second[1:]}


_KEYED_BY_LETTER = (("AFFILIATION", "West University"), ("AFFILIATION", "East University"))


@pytest.mark.parametrize(
    ("byline", "keys", "expected"),
    [
        ("Lena Silva, BHSca, Omar Morn, MD, MEngb", "ab", ("West University", "East University")),
        # "MSc" is a degree, unless its "c" is the only key of an address and of an author.
        ("Lena Silva, BSa, Omar Morn, MSc", "ac", ("West University", "East University")),
        ("Lena Silva, BSa,c, Omar Morn, MSc", "ac", ("West University; East University", "")),
        ("Lena Silva, BS, Omar Morn, MSc", "ac", ("", "")),
        ("Lena Silva, BSa, Omar Morn, MSc", "ab", ("West University", "")),
    ],
)
def test_a_letter_key_on_a_degree_is_read_where_nothing_else_explains_it(byline, keys, expected):
    got, _ = _addresses(
        byline,
        f"{keys[0]} West University",
        f"{keys[1]} East University",
        spans=(
            *_LENA,
            *_OMAR,
            ("AFF_MARK", keys[0]),
            _KEYED_BY_LETTER[0],
            ("AFF_MARK", keys[1]),
            _KEYED_BY_LETTER[1],
        ),
    )
    assert (got["Silva"], got["Morn"]) == expected


@pytest.mark.parametrize(
    ("byline", "names", "keys"),
    [
        # Omar Morn has no key either.
        ("Bea Till, BSa, Lena Silva, MSc, Omar Morn, BS", (*_BEA, *_LENA, *_OMAR), "ac"),
        # The address behind "d" is nobody's as well.
        ("Bea Till, BSa, Omar Morn, BSa, Lena Silva, MSc", (*_BEA, *_OMAR, *_LENA), "acd"),
    ],
)
def test_a_letter_on_a_degree_is_no_key_where_more_than_one_is_missing(byline, names, keys):
    universities = ("West University", "East University", "North University")
    listed = [*zip(keys, universities, strict=False)]
    spans = [span for key, text in listed for span in (("AFF_MARK", key), ("AFFILIATION", text))]
    got, _ = _addresses(byline, *(f"{key} {text}" for key, text in listed), spans=(*names, *spans))
    assert (got["Silva"], got["Till"]) == ("", "West University")


@pytest.mark.parametrize(
    ("note", "shared"),
    [
        ("Department of Law, West University, 1 Kelp Road, Perth, Australia", True),
        ("Department of Arts, East University, 1 Kelp Road, Perth, Australia", False),
    ],
)
def test_an_address_repeated_for_the_corresponding_author_does_not_unlink_the_others(note, shared):
    address = "Department of Law, West University, Perth, Australia"
    got, front = _addresses(
        "Lena Silva and Omar Morn",
        address,
        f"Correspondence to: Dr Omar Morn, {note}",
        spans=(*_LENA, *_OMAR, ("AFFILIATION", address), ("AFFILIATION", note)),
    )
    assert got == dict.fromkeys(("Silva", "Morn"), address if shared else "")
    assert front.unattached_affiliations == ([] if shared else [address, note])


def test_addresses_are_linked_to_the_names_in_front_of_them():
    rows = [
        ("Lena Silva, Omar Morn,", "Department of Law, West University"),
        ("Bea Till and Omar Morn,", "Department of Arts, East University"),
    ]
    contact = "Department of Law, West University, 1 Kelp Road"
    got, front = _addresses(
        "Lena Silva, Omar Morn, Bea Till",
        *(f"{names} {address}" for names, address in rows),
        f"Corresponding author: Lena Silva, MD, {contact}",
        spans=(
            *_LENA,
            *_OMAR,
            *_BEA,
            *(("AFFILIATION", address) for _, address in rows),
            ("AFFILIATION", contact),
        ),
    )
    law, arts = (address for _, address in rows)
    assert got == {"Silva": law, "Morn": f"{law}; {arts}", "Till": arts}
    assert not front.unattached_affiliations and "affiliations_unlinked" not in front.problems


def test_a_list_of_names_and_addresses_is_read_whole():
    # The tagger left rows out, and read the names in the list of ORCIDs as authors.
    law, sand, arts, tides = (
        "Department of Law, West University, No. 37 Kelp Road, Perth, Australia",
        "School of Sand, North University, Leeds, UK",
        "Department of Arts, East University, Oslo, Norway",
        "Institute of Tides, Bergen, Norway",
    )
    got, front = _addresses(
        "Lena Silva, Cy Moe, Omar Morn, Bea Till",
        f"Lena Silva, {law}",
        f"Cy Moe, {sand} cy@north.uk",
        f"Omar Morn, {arts}",
        "Omar Morn, who heads the Hospital of Tides, drew the maps",
        "Omar Morn, PhD, School of Maps, North University",
        "Omar Morn, Drawing of all maps",
        "Omar Morn, Cy Moe, School of Kelp, North University",
        f"Bea Till, {tides}",
        "ORCID number: Lena Silva 0009-0004-4038-9580",
        spans=(
            *_LENA,
            ("GIVEN", "Cy"),
            ("FAMILY", "Moe"),
            *_OMAR,
            *_BEA,
            ("AFFILIATION", law),
            ("AFFILIATION", sand),
            ("EMAIL", "cy@north.uk"),
            ("AFFILIATION", tides),
            *_LENA,
        ),
    )
    kelp = "School of Kelp, North University"
    assert got == {
        "Silva": law,
        "Moe": f"{sand}; {kelp}",
        "Morn": f"{arts}; {kelp}",
        "Till": tides,
    }
    assert not front.unattached_affiliations and "affiliations_unlinked" not in front.problems


@pytest.mark.parametrize(
    "street",
    ["No. 37 Kelp Road", "NO. 37Kelp Road", "Nr. 37 Kelp Road", "8200 Aarhus N"],
)
def test_a_number_opens_an_address_behind_a_full_stop_but_not_behind_no(street):
    law, arts = f"Law School, West University, {street}", "East University, Oslo"
    got, front = _addresses(
        "Lena Silva1, Omar Morn2",
        f"1 {law}. 2 {arts}",
        spans=(
            *_LENA,
            ("AUTHOR_MARK", "1"),
            *_OMAR,
            ("AUTHOR_MARK", "2"),
            ("AFF_MARK", "1"),
            ("AFFILIATION", f"{law}. 2 {arts}"),
        ),
    )
    assert got == {"Silva": law, "Morn": arts} and not front.unattached_affiliations


@pytest.mark.parametrize(
    ("first", "second", "linked"),
    [
        ("Lena Silva,", "Omar Morn,", True),
        ("Lena Silva,", "Omar Morn, Professor,", False),  # what stands there is no list of names
        ("Lena Silva,", "", False),  # whose the second address is, nothing says
        ("Lena Silva,", "Lena Silva,", None),  # one author is named twice, one not at all
    ],
)
def test_names_in_front_of_an_address_must_be_names_of_the_byline(first, second, linked):
    got, front = _addresses(
        "Lena Silva, Omar Morn",
        f"{first} West University",
        f"{second} East University".strip(),
        spans=(
            *_LENA,
            *_OMAR,
            ("AFFILIATION", "West University"),
            ("AFFILIATION", "East University"),
        ),
    )
    if linked is None:
        assert got == {"Silva": "West University; East University", "Morn": ""}
    else:
        assert [*got.values()] == (["West University", "East University"] if linked else ["", ""])
    assert ("affiliations_unlinked" in front.problems) is (not linked)


@pytest.mark.parametrize(
    ("byline", "first", "second", "linked"),
    [
        ("Lena Silva, Omar Q Morn", "Lena K Silva,", "Omar Morn,", True),
        # Which Omar Morn?
        ("Lena Silva, Omar Q Morn, Omar R Morn", "Lena Silva,", "Omar Morn,", False),
        ("Lena Silva, Omar Morn, Omar Q Morn", "Lena Silva,", "Omar Morn,", True),
        # "Professor" is not the author who has one name only.
        ("Lena Silva, Omar", "Lena Silva,", "Omar, Professor,", False),
    ],
)
def test_a_name_in_front_of_an_address_can_have_a_middle_name_more_or_less(
    byline, first, second, linked
):
    names = [name.rpartition(" ") for name in byline.split(", ")]
    spans = [
        (f, t) for given, _, family in names for f, t in (("GIVEN", given), ("FAMILY", family))
    ]
    got, front = _addresses(
        byline,
        f"{first} West University",
        f"{second} East University",
        spans=(
            *((field, text) for field, text in spans if text),
            ("AFFILIATION", "West University"),
            ("AFFILIATION", "East University"),
        ),
    )
    assert got["Silva"] == ("West University" if linked else "")
    assert ("East University" in [a.affiliation for a in front.byline.authors]) is linked


def test_names_and_addresses_can_share_a_row():
    row = "Lena Silva, West University lena@west.edu Omar Morn, East University"
    got, _ = _addresses(
        "Lena Silva, Omar Morn",
        row,
        spans=(
            *_LENA,
            *_OMAR,
            ("AFFILIATION", "West University"),
            ("EMAIL", "lena@west.edu"),
            ("AFFILIATION", "East University"),
        ),
    )
    assert got == {"Silva": "West University", "Morn": "East University"}


def test_one_address_with_a_name_in_front_is_shared_by_an_author_below_it():
    spans = (*_LENA, ("AFFILIATION", "West University"), *_OMAR)
    got, _ = _addresses("Lena Silva, West University", "Omar Morn", spans=spans)
    assert got == {"Silva": "West University", "Morn": "West University"}


_LAW, _ARTS, _SAND = (
    "Department of Law, West University, Perth",
    "Department of Arts, East University, Oslo",
    "School of Sand, North University, Leeds",
)
_CY, _DAN = (("GIVEN", "Cy"), ("FAMILY", "Moe")), (("GIVEN", "Dan"), ("FAMILY", "Roe"))


@pytest.mark.parametrize(
    ("named", "second_page", "expected", "left"),
    [
        # The addresses of all others stand in a list below the names.
        (
            "Dr Bea Till",
            (("Bea Till, Cy Moe", (*_BEA, *_CY)), (_ARTS, ()), (_SAND, ())),
            {"Silva": "", "Morn": "", "Till": _LAW, "Moe": ""},
            [_ARTS, _SAND],
        ),
        # They stand below the names they belong to: not to those above the note.
        (
            "Dr Bea Till",
            (("Bea Till, Cy Moe", (*_BEA, *_CY)), (_ARTS, ()), ("Dan Roe", _DAN), (_SAND, ())),
            {"Silva": "", "Morn": "", "Till": _LAW, "Moe": _ARTS, "Roe": _SAND},
            [],
        ),
        # The note names an author of page 1, and of two names one stands beside the address.
        ("Lena Silva", (("Cy Moe", _CY),), {"Silva": _LAW, "Morn": "", "Moe": ""}, []),
        ("Lena Silva or Cy Moe", (("Cy Moe", _CY),), {"Silva": "", "Morn": "", "Moe": _LAW}, []),
        ("Dr L Silva", (("Cy Moe", _CY),), {"Silva": _LAW, "Morn": "", "Moe": ""}, []),
        ("Dr L A Silva", (("Cy Moe", _CY),), {"Silva": _LAW, "Morn": "", "Moe": ""}, []),
        (
            "Cy Moeller",
            (("Cy Moe, Cy Moeller", (*_CY, ("GIVEN", "Cy"), ("FAMILY", "Moeller"))),),
            {"Silva": "", "Morn": "", "Moe": "", "Moeller": _LAW},
            [],
        ),
    ],
)
def test_the_address_of_a_note_within_the_byline_is_not_that_of_the_names_above_it(
    named, second_page, expected, left
):
    inp = build_tagger_input(
        [
            *regions(
                ("text", "Lena Silva, Omar Morn,"), ("text", f"Correspondence to: {named}, {_LAW}")
            ),
            *regions(*(("text", text) for text, _ in second_page), page=1),
        ]
    )
    below = [span for text, spans in second_page for span in spans or [("AFFILIATION", text)]]
    tags = label(inp, *_LENA, *_OMAR, ("AFFILIATION", _LAW), *below)
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert {a.family: a.affiliation for a in got.byline.authors} == expected
    assert got.unattached_affiliations == left


def test_a_note_that_can_mean_two_authors_gives_neither_of_them_an_address_of_their_own():
    inp = build_tagger_input(
        [
            *regions(
                ("text", "Bea Till, Omar Morn,"), ("text", f"Correspondence: Dr Morn, {_LAW}")
            ),
            *regions(("text", "Cy Morn"), ("text", _SAND), page=1),
        ]
    )
    second = (("GIVEN", "Cy"), ("FAMILY", "Morn"), ("AFFILIATION", _SAND))
    tags = label(inp, *_BEA, *_OMAR, ("AFFILIATION", _LAW), *second)
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == [_LAW, _LAW, _SAND]


def test_the_address_below_a_name_stays_when_a_note_gives_another():
    inp = build_tagger_input(
        [
            *regions(
                *(("text", text) for text in ("Lena Silva", _SAND, "Omar Morn", _ARTS)),
                ("text", f"Correspondence to: Lena Silva, {_LAW}"),
            ),
            *regions(("text", "Cy Moe"), ("text", _SAND), page=1),
        ]
    )
    page_1 = (*_LENA, ("AFFILIATION", _SAND), *_OMAR, ("AFFILIATION", _ARTS), ("AFFILIATION", _LAW))
    tags = label(inp, *page_1, *_CY, ("AFFILIATION", _SAND))
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    addresses = {a.family: a.affiliation for a in got.byline.authors}
    assert addresses == {"Silva": _SAND, "Morn": _ARTS, "Moe": _SAND}


@pytest.mark.parametrize("mark", ["Corresponding author,", "(Corresponding author) lena@west.edu"])
def test_an_address_behind_a_mark_without_a_name_is_that_of_the_name_above(mark):
    rows = (_SAND, "Lena Silva", f"{mark} {_LAW}", "Omar Morn", _ARTS)
    spans = (
        *(*_BEA, ("AFFILIATION", _SAND)),
        *(*_LENA, ("AFFILIATION", _LAW)),
        *(*_OMAR, ("AFFILIATION", _ARTS)),
    )
    got, _ = _addresses("Bea Till", *rows, spans=spans)
    assert got == {"Till": _SAND, "Silva": _LAW, "Morn": _ARTS}


def test_the_address_behind_such_a_mark_stays_where_another_author_has_a_part_of_it():
    got, _ = _addresses(
        f"Lena Silva (corresponding author), {_LAW}",
        "Omar Morn, West University, Perth",
        spans=(
            *_LENA,
            ("AFFILIATION", _LAW),
            *_OMAR,
            ("AFFILIATION", "West University, Perth"),
        ),
    )
    assert got == {"Silva": _LAW, "Morn": "West University, Perth"}


def test_the_last_name_of_a_byline_can_stand_in_the_box_of_its_only_address():
    spans = (*_BEA, *_LENA, *_OMAR, ("AFFILIATION", _LAW))
    got, _ = _addresses("Bea Till, Lena Silva,", f"Omar Morn, {_LAW}", spans=spans)
    assert got == {"Till": _LAW, "Silva": _LAW, "Morn": _LAW}


@pytest.mark.parametrize(
    ("address", "shared"),
    [
        # A piece of a list that says whose each address is.
        (
            "Department of Law (L Silva PhD, O Morn), School of Music (O Morn), West University",
            False,
        ),
        ("Department of Law (B. Till, O. Mórn), West University", False),
        ("Department of Law (Perth), West University", True),
        ("Department of Law (Silvaplana), West University", True),
    ],
)
def test_an_address_that_names_authors_in_brackets_is_not_everybodys(address, shared):
    spans = (*_LENA, *_OMAR, ("AFFILIATION", address))
    got, front = _addresses("Lena Silva, Omar Morn", address, spans=spans)
    assert got == dict.fromkeys(("Silva", "Morn"), address if shared else "")
    assert ("affiliations_unlinked" in front.problems) is not shared
    assert front.unattached_affiliations == ([] if shared else [address])


def test_a_byline_that_marks_its_corresponding_author_is_no_note():
    got, _ = _addresses(
        "Bea Till, Lena Silva (corresponding author), West University",
        "Omar Morn, East University",
        spans=(
            *_BEA,
            *_LENA,
            ("AFFILIATION", "West University"),
            *_OMAR,
            ("AFFILIATION", "East University"),
        ),
    )
    west = "West University"
    assert got == {"Till": west, "Silva": west, "Morn": "East University"}
