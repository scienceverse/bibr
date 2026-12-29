"""Byline readings under ``rules``: names the tagger left out, and names that are no author's."""

from __future__ import annotations

import pytest

from bibr.front_tagger.assemble import assemble
from bibr.front_tagger.contract import build_tagger_input

from .helpers import label, regions, tagger_input

_TITLE = "Tidal patterns of the northern shelf"


def _names(inp, tags, *, rules=True):
    got = assemble(inp, tags, [1.0] * len(tags), rules=rules)
    return [(a.given, a.family) for a in got.byline.authors]


# The paper's own citation.


def test_names_in_the_papers_own_citation_are_no_byline():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Orla Venn1"),
        (
            "text",
            "Citation: Venn, O. (2021). Tidal patterns of the northern shelf. Shelf Letters, 4(2)",
        ),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "O."),
    )
    assert _names(inp, tags, rules=False) == [("Orla", "Venn"), ("O.", "")]
    assert _names(inp, tags) == [("Orla", "Venn")]


def test_a_label_that_names_the_paper_drops_the_citations_names_alone():
    inp = tagger_input(
        ("doc_title", _TITLE),
        (
            "text",
            "To cite this article: Venn, O., & Brask, T. (2021). Tidal patterns. Shelf Letters",
        ),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("FAMILY", "Venn"),
        ("GIVEN", "O."),
        ("FAMILY", "Brask"),
        ("GIVEN", "T."),
    )
    assert _names(inp, tags) == []


def test_a_label_alone_in_its_region_makes_the_next_region_the_citation():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Full citation:"),
        ("text", "Venn, O. (2021). Tidal patterns of the northern shelf. Shelf Letters"),
    )
    tags = label(inp, ("TITLE", _TITLE), ("FAMILY", "Venn"), ("GIVEN", "O."))
    assert _names(inp, tags) == []


def test_a_plain_citation_label_with_no_other_byline_keeps_its_names():
    # "Citation:" may introduce any work's citation; with no byline anywhere
    # else the names stay.
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Citation: Venn, O. (2021). Tidal patterns of the northern shelf"),
    )
    tags = label(inp, ("TITLE", _TITLE), ("FAMILY", "Venn"), ("GIVEN", "O."))
    assert _names(inp, tags) == [("O.", "Venn")]


# Names inside an affiliation.


def test_a_name_an_institution_is_named_after_is_no_author():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell"),
        ("text", "Faculty of Law, Ivo Marn Vela University, Norland"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("AFFILIATION", "Faculty of Law,"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
        ("AFFILIATION", "Vela University, Norland"),
    )
    assert _names(inp, tags, rules=False) == [("Ada", "Kell"), ("Ivo", "Marn")]
    assert _names(inp, tags) == [("Ada", "Kell")]


def test_a_name_opening_its_line_before_a_post_and_a_department_stays():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell Assistant Professor Department of Law"),
        ("text", "Ivo Marn Professor Department of History"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("AFFILIATION", "Department of Law"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
        ("AFFILIATION", "Department of History"),
    )
    assert _names(inp, tags) == [("Ada", "Kell"), ("Ivo", "Marn")]


def test_a_name_after_its_key_or_title_at_the_line_start_stays():
    for lead, tagged in (("2 ", ("AUTHOR_MARK", "2")), ("Dr. ", None)):
        inp = tagger_input(
            ("doc_title", _TITLE),
            ("text", "1 Ada Kell Department of Law"),
            ("text", f"{lead}Ivo Marn Department of History"),
        )
        tags = label(
            inp,
            ("TITLE", _TITLE),
            ("AUTHOR_MARK", "1"),
            ("GIVEN", "Ada"),
            ("FAMILY", "Kell"),
            ("AFFILIATION", "Department of Law"),
            *([tagged] if tagged else []),
            ("GIVEN", "Ivo"),
            ("FAMILY", "Marn"),
            ("AFFILIATION", "Department of History"),
        )
        assert _names(inp, tags) == [("Ada", "Kell"), ("Ivo", "Marn")], lead


def test_a_place_between_an_institution_and_its_country_is_no_author():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell Norland University, Vela Dora, Vietnam"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("AFFILIATION", "Norland University,"),
        ("GIVEN", "Vela"),
        ("FAMILY", "Dora"),
    )
    assert _names(inp, tags, rules=False) == [("Ada", "Kell"), ("Vela", "Dora")]
    assert _names(inp, tags) == [("Ada", "Kell")]


def test_names_in_a_list_are_never_read_as_part_of_an_affiliation():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell, Ivo Marn Vela University, Norland"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
        ("AFFILIATION", "Vela University, Norland"),
    )
    assert _names(inp, tags) == [("Ada", "Kell"), ("Ivo", "Marn")]


# Names the tagger left out.


def test_the_last_name_of_a_keyed_list_is_read_whatever_its_case():
    inp = tagger_input(("doc_title", _TITLE), ("text", "Ada Kell1, Bea Moss2, and ivo marn3"))
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("AUTHOR_MARK", "2"),
        ("AUTHOR_MARK", "3"),
    )
    assert _names(inp, tags, rules=False) == [("Ada", "Kell"), ("Bea", "Moss")]
    assert _names(inp, tags) == [("Ada", "Kell"), ("Bea", "Moss"), ("ivo", "marn")]


def test_no_last_name_is_read_when_an_author_of_the_list_shows_no_key():
    inp = tagger_input(("doc_title", _TITLE), ("text", "Ada Kell, Bea Moss2, and ivo3"))
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("AUTHOR_MARK", "2"),
        ("AUTHOR_MARK", "3"),
    )
    assert _names(inp, tags) == [("Ada", "Kell"), ("Bea", "Moss")]


def test_a_name_its_address_spells_is_read():
    inp = tagger_input(
        ("doc_title", _TITLE),
        (
            "text",
            "Ada Kell is at Norland University, Ivo Marn studies with Bea Moss. ivo.marn@vela.example",
        ),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("EMAIL", "ivo.marn@vela.example"),
    )
    assert _names(inp, tags, rules=False) == [("Ada", "Kell"), ("Bea", "Moss")]
    assert _names(inp, tags) == [("Ada", "Kell"), ("Ivo", "Marn"), ("Bea", "Moss")]


def test_an_authors_name_printed_again_by_its_address_is_not_read_twice():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell and Bea Moss"),
        ("text", "Correspondence: Ada Kell, ada.kell@norland.example"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("EMAIL", "ada.kell@norland.example"),
    )
    assert _names(inp, tags) == [("Ada", "Kell"), ("Bea", "Moss")]


def _role_address_names(note, address):
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell1, Bea Moss2"),
        ("text", "1 Norland University, Vela"),
        ("footnote", note),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("AUTHOR_MARK", "2"),
        ("EMAIL", address),
    )
    return _names(inp, tags)


def test_a_label_its_address_spells_is_no_name():
    # "Norland Lab:" labels the address it spells, as a name never is.
    assert _role_address_names(
        "Norland Lab: norland.lab@shelf.example", "norland.lab@shelf.example"
    ) == [("Ada", "Kell"), ("Bea", "Moss")]


def test_a_role_its_address_spells_is_no_name():
    assert _role_address_names(
        "Write to the Editorial Office at editorial.office@shelf.example",
        "editorial.office@shelf.example",
    ) == [("Ada", "Kell"), ("Bea", "Moss")]
    assert _role_address_names(
        "Data Availability data.availability@shelf.example", "data.availability@shelf.example"
    ) == [("Ada", "Kell"), ("Bea", "Moss")]


def test_a_given_name_cut_off_by_a_region_break_is_read():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell1, Ivo"),
        ("text", "Marn2, and Bea Moss3"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("AUTHOR_MARK", "1"),
        ("FAMILY", "Marn"),
        ("AUTHOR_MARK", "2"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("AUTHOR_MARK", "3"),
    )
    assert _names(inp, tags, rules=False) == [("Ada", "Kell"), ("", "Marn"), ("Bea", "Moss")]
    assert _names(inp, tags) == [("Ada", "Kell"), ("Ivo", "Marn"), ("Bea", "Moss")]


def test_a_surname_in_capitals_tagged_alone_stays_the_surname():
    inp = tagger_input(("doc_title", _TITLE), ("text", "KOVAR Tilen"), ("text", "Ada Kell"))
    tags = label(inp, ("TITLE", _TITLE), ("FAMILY", "KOVAR"), ("GIVEN", "Ada"), ("FAMILY", "Kell"))
    assert _names(inp, tags) == [("Tilen", "KOVAR"), ("Ada", "Kell")]


def test_a_name_all_in_capitals_reads_as_before():
    inp = tagger_input(("doc_title", _TITLE), ("text", "KOVAR TILEN"), ("text", "Ada Kell"))
    tags = label(inp, ("TITLE", _TITLE), ("FAMILY", "KOVAR"), ("GIVEN", "Ada"), ("FAMILY", "Kell"))
    assert _names(inp, tags) == [("KOVAR", "TILEN"), ("Ada", "Kell")]


def test_an_initial_tagged_alone_stays_the_given_name():
    # An initial is in capitals too, but it is no surname: the word after it is.
    for line, initial in (("J. Vossel", "J."), ("JV Vossel", "JV"), ("J.R. Vossel", "J.R.")):
        inp = tagger_input(("doc_title", _TITLE), ("text", line), ("text", "Norland University"))
        tags = label(
            inp, ("TITLE", _TITLE), ("FAMILY", initial), ("AFFILIATION", "Norland University")
        )
        assert _names(inp, tags) == [(initial, "Vossel")], line


# Grouping.


def test_a_family_comma_given_item_in_a_given_first_byline_is_one_author():
    inp = tagger_input(("doc_title", _TITLE), ("text", "Ada Kell & Moss, Bea T."))
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("FAMILY", "Moss"),
        ("GIVEN", "Bea T"),
    )
    assert _names(inp, tags, rules=False) == [("Ada", "Kell"), ("", "Moss"), ("Bea T", "")]
    assert _names(inp, tags) == [("Ada", "Kell"), ("Bea T", "Moss")]


def test_a_given_name_with_an_untagged_name_after_it_opens_its_own_item():
    inp = tagger_input(("doc_title", _TITLE), ("text", "Ada Kell, Moss, Bea Toller"))
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("FAMILY", "Moss"),
        ("GIVEN", "Bea"),
    )
    assert _names(inp, tags) == [("Ada", "Kell"), ("", "Moss"), ("Bea", "Toller")]


def _list_names(line, *spans):
    inp = tagger_input(("doc_title", _TITLE), ("text", line))
    return _names(inp, label(inp, ("TITLE", _TITLE), *spans))


_TWO_AUTHORS = (("GIVEN", "Ada"), ("FAMILY", "Kell"), ("GIVEN", "Bea"), ("FAMILY", "Moss"))


def test_two_one_name_authors_ending_the_list_stay_two():
    # "Orvan, Telis": a lone full word after a one-name author is the next
    # one-name author, not the given name of an inverted item.
    assert _list_names(
        "Ada Kell, Bea Moss, Orvan, Telis",
        *_TWO_AUTHORS,
        ("FAMILY", "Orvan"),
        ("GIVEN", "Telis"),
    ) == [("Ada", "Kell"), ("Bea", "Moss"), ("", "Orvan"), ("Telis", "")]


def test_an_inverted_item_with_initials_is_read_at_the_end_of_the_list():
    assert _list_names(
        "Ada Kell, Bea Moss, Orvan, T.", *_TWO_AUTHORS, ("FAMILY", "Orvan"), ("GIVEN", "T.")
    ) == [("Ada", "Kell"), ("Bea", "Moss"), ("T.", "Orvan")]


def test_an_inverted_item_with_a_full_given_name_is_read_beside_one_with_initials():
    # The byline prints "Roth, T." the other way round: "Orvan, Telis" may be too.
    assert _list_names(
        "Roth, T., Ada Kell, Bea Moss, Orvan, Telis",
        ("FAMILY", "Roth"),
        ("GIVEN", "T."),
        *_TWO_AUTHORS,
        ("FAMILY", "Orvan"),
        ("GIVEN", "Telis"),
    ) == [("T.", "Roth"), ("Ada", "Kell"), ("Bea", "Moss"), ("Telis", "Orvan")]


def test_a_name_of_a_list_tagged_an_affiliation_is_read_as_a_name():
    inp = tagger_input(
        ("doc_title", _TITLE), ("text", "Ada Kell, Bea Moss, Ivo Marn, and Tea Roth")
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("AFFILIATION", "Ivo Marn"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
    )
    assert _names(inp, tags, rules=False) == [("Ada", "Kell"), ("Bea", "Moss"), ("Tea", "Roth")]
    assert _names(inp, tags) == [
        ("Ada", "Kell"),
        ("Bea", "Moss"),
        ("Ivo", "Marn"),
        ("Tea", "Roth"),
    ]


def test_an_affiliation_between_authors_stays_when_the_list_prints_others():
    inp = tagger_input(
        ("doc_title", _TITLE), ("text", "Ada Kell Norland, Bea Moss, Ivo Marn, and Tea Roth")
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("AFFILIATION", "Ivo Marn"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
    )
    assert _names(inp, tags) == [("Ada", "Kell"), ("Bea", "Moss"), ("Tea", "Roth")]


def test_a_place_between_two_authors_stays_an_affiliation():
    # "Name, Place" items: a country is no name, and with two authors there is
    # no other gap to show the list prints no affiliation.
    for line, place, last in (
        ("Ada Kell, New Zealand, and Bea Moss, Norland", "New Zealand", "Norland"),
        ("Ada Kell, Vela Dora, Bea Moss, Norland", "Vela Dora", "Norland"),
    ):
        inp = tagger_input(("doc_title", _TITLE), ("text", line))
        tags = label(
            inp,
            ("TITLE", _TITLE),
            ("GIVEN", "Ada"),
            ("FAMILY", "Kell"),
            ("AFFILIATION", place),
            ("GIVEN", "Bea"),
            ("FAMILY", "Moss"),
            ("AFFILIATION", last),
        )
        assert _names(inp, tags) == [("Ada", "Kell"), ("Bea", "Moss")], line


def test_a_country_between_authors_of_a_list_stays_an_affiliation():
    inp = tagger_input(
        ("doc_title", _TITLE), ("text", "Ada Kell, Bea Moss, Sri Lanka, and Tea Roth")
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("AFFILIATION", "Sri Lanka"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
    )
    assert _names(inp, tags) == [("Ada", "Kell"), ("Bea", "Moss"), ("Tea", "Roth")]


def test_a_name_line_inside_an_affiliation_printed_around_it_is_an_author():
    inp = tagger_input(
        ("doc_title", _TITLE),
        (
            "text",
            "Ada Kell\nFaculty of Law, Norland University\nIvo Marn\nFaculty of Law, Norland University",
        ),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        (
            "AFFILIATION",
            "Faculty of Law, Norland University Ivo Marn Faculty of Law, Norland University",
        ),
    )
    assert _names(inp, tags, rules=False) == [("Ada", "Kell")]
    assert _names(inp, tags) == [("Ada", "Kell"), ("Ivo", "Marn")]


def test_a_name_line_between_two_different_affiliations_stays_in_them():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell\nFaculty of Law, Norland University\nIvo Marn\nVela College"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("AFFILIATION", "Faculty of Law, Norland University Ivo Marn Vela College"),
    )
    assert _names(inp, tags) == [("Ada", "Kell")]


_ABSTRACT = (
    "We measured tides at forty stations along the northern shelf over three winters and "
    "compared them with the model run for the same period. The model kept the phase of "
    "the main tide within ten minutes at most stations but missed the surge on the two "
    "nights of the largest storms, when the measured water stood half a metre higher."
)


def test_a_note_after_the_abstract_names_no_authors_beside_the_byline():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell and Bea Moss"),
        ("abstract", _ABSTRACT),
        ("text", "Ada Kell is Professor of Law and holds the Ivo Marn Chair of Tides."),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("ABSTRACT", _ABSTRACT),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
    )
    assert ("Ivo", "Marn") in _names(inp, tags, rules=False)
    assert _names(inp, tags) == [("Ada", "Kell"), ("Bea", "Moss"), ("Ada", "Kell")]


def test_names_after_the_abstract_stay_when_they_repeat_no_author():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell and Bea Moss"),
        ("abstract", _ABSTRACT),
        ("text", "Ivo Marn and Tea Roth"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
        ("ABSTRACT", _ABSTRACT),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
    )
    assert _names(inp, tags) == [("Ada", "Kell"), ("Bea", "Moss"), ("Ivo", "Marn"), ("Tea", "Roth")]


def test_authors_never_merge_across_ampersand_mark_or_dot_separator():
    # "1Oluyombo Olawale F. & 2Adeyemo, Felicia S."
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "1 Oluyombo Olawale F. & 2 Adeyemo, Felicia S."),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Oluyombo Olawale F."),
        ("AUTHOR_MARK", "2"),
        ("FAMILY", "Adeyemo"),
        ("GIVEN", "Felicia S."),
    )
    assert _names(inp, tags) == [("Olawale F.", "Oluyombo"), ("Felicia S.", "Adeyemo")]

    # Korean middle-dot separator (U+22C5) must split two authors rather than merging
    inp_ko = tagger_input(("doc_title", _TITLE), ("text", "박정식⋅임형호"))
    tags_ko = label(inp_ko, ("TITLE", _TITLE), ("GIVEN", "박정식"), ("FAMILY", "임형호"))
    assert _names(inp_ko, tags_ko) == [("박정식", ""), ("", "임형호")]


def test_single_letter_middle_initial_family_merges_into_given():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Amy Hunter, Angus I. G. Ramsay, Naomi J. Fulop"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Amy"),
        ("FAMILY", "Hunter"),
        ("GIVEN", "Angus"),
        ("FAMILY", "I."),
        ("GIVEN", "G."),
        ("FAMILY", "Ramsay"),
        ("GIVEN", "Naomi J."),
        ("FAMILY", "Fulop"),
    )
    assert _names(inp, tags) == [
        ("Amy", "Hunter"),
        ("Angus I. G.", "Ramsay"),
        ("Naomi J.", "Fulop"),
    ]


def test_affiliation_head_bleeding_onto_byline_end_is_trimmed():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Getaye Gizaw Chala Gelana Oda"),
        ("text", "Bultum University"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Getaye Gizaw"),
        ("FAMILY", "Chala"),
        ("GIVEN", "Gelana Oda"),
        ("AFFILIATION", "Bultum University"),
    )
    assert _names(inp, tags) == [("Getaye", "Gizaw"), ("Chala", "Gelana")]

    # Same bleed when the PDF keeps the newline inside one region and tags "Oda" as B-FAMILY.
    inp2 = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Getaye Gizaw Chala Gelana\nOda Bultum University"),
    )
    tags2 = label(
        inp2,
        ("TITLE", _TITLE),
        ("GIVEN", "Getaye Gizaw Chala Gelana"),
        ("FAMILY", "Oda"),
        ("AFFILIATION", "Bultum University"),
    )
    assert _names(inp2, tags2) == [("Getaye", "Gizaw"), ("Chala", "Gelana")]


def test_empty_authors_recover_collective_spaced_caps_and_above_title_honorifics():
    # Collective author directly under doc_title even when tagger missed TITLE itself
    inp1 = tagger_input(
        ("doc_title", _TITLE),
        ("text", "BASE Medicine Task Force"),
        ("abstract", _ABSTRACT),
    )
    tags1 = label(inp1, ("ABSTRACT", _ABSTRACT))
    assert _names(inp1, tags1) == [("", "BASE Medicine Task Force")]

    # Letter-spaced ALL-CAPS author directly under title
    inp2 = tagger_input(
        ("doc_title", _TITLE),
        ("text", "JAN K O U M A R"),
        ("abstract", _ABSTRACT),
    )
    tags2 = label(inp2, ("TITLE", _TITLE), ("ABSTRACT", _ABSTRACT))
    assert _names(inp2, tags2) == [("JAN", "KOUMAR")]

    # Honorific-prefixed authors printed ABOVE the title
    inp3 = tagger_input(
        ("text", "dr Bartosz Straszak, prof. UV\nStowarzyszenie Taktyków Kryminalistyki"),
        ("text", "dr Paweł Łabuz\nPaństwowa Akademia Nauk Stosowanych"),
        ("doc_title", _TITLE),
        ("abstract", _ABSTRACT),
    )
    tags3 = label(inp3, ("TITLE", _TITLE), ("ABSTRACT", _ABSTRACT))
    assert _names(inp3, tags3) == [("Bartosz", "Straszak"), ("Paweł", "Łabuz")]


@pytest.mark.parametrize(
    ("line", "names"),
    [
        ("I-SPY2 Trial Investigators", [("", "I-SPY2 Trial Investigators")]),
        ("Study Group 2", []),
        # The second line of the title.
        ("A Phase-2 Study", []),
        ("Phase-2 Study", []),
        ("A Pilot Study", []),
    ],
)
def test_a_group_author_may_have_a_number_in_its_trials_name(line, names):
    inp = tagger_input(("doc_title", _TITLE), ("text", line), ("abstract", _ABSTRACT))
    assert _names(inp, label(inp, ("TITLE", _TITLE), ("ABSTRACT", _ABSTRACT))) == names


@pytest.mark.parametrize(
    ("byline", "ivo"),
    [
        ("Orla Venn a,b, Tilde Brask a,*, Ivo Marn c and Bea van Roth b", "Ivo"),
        ("Orla Venn 1,2, Tilde Brask 1, Ivo J. Marn 3, Bea van Roth 2", "Ivo J."),
        ("Orla Venn, Tilde Brask, Ivo J. Marn, Bea van Roth", "Ivo J."),
    ],
)
def test_a_list_of_names_read_as_an_address_is_the_byline(byline, ivo):
    inp = tagger_input(
        ("doc_title", _TITLE), ("text", byline), ("text", "a Institute of Tides, Bergen")
    )
    tags = label(
        inp, ("TITLE", _TITLE), ("AFFILIATION", byline), ("AFFILIATION", "Institute of Tides")
    )
    assert _names(inp, tags) == [
        ("Orla", "Venn"),
        ("Tilde", "Brask"),
        (ivo, "Marn"),
        ("Bea", "van Roth"),
    ]
    assert _names(inp, tags, rules=False) == []


@pytest.mark.parametrize(
    "address",
    [
        "Orla Venn Institute, Tilde Brask, Ivo Marn",  # an institution
        "New York, New Jersey, United States",  # a country
        "Port Blair, South Andaman",  # two items only
        "New York, San Francisco, Los Angeles",  # cities only
        "Port Blair, South Andaman, 744101 India",  # more than names
    ],
)
def test_an_address_is_no_list_of_names(address):
    inp = tagger_input(("doc_title", _TITLE), ("text", address), ("abstract", _ABSTRACT))
    tags = label(inp, ("TITLE", _TITLE), ("AFFILIATION", address), ("ABSTRACT", _ABSTRACT))
    assert _names(inp, tags) == []


def test_credit_statement_role_surname_and_clipped_duplicate_author_guards():
    # 1. CRediT authorship contribution line on page 2 must not be read as a byline
    inp1 = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Dalia Zayed: Writing – review & editing, Data curation."),
    )
    tags1 = label(inp1, ("TITLE", _TITLE), ("GIVEN", "Dalia"), ("FAMILY", "Zayed"))
    assert _names(inp1, tags1) == []

    # 2. Merged author + academic role line ("Estudiante") reattaches compound surname
    inp2 = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Camila V. Bordón Gabriele Estudiante del Profesorado en Filosofía"),
    )
    tags2 = label(
        inp2,
        ("TITLE", _TITLE),
        ("GIVEN", "Camila V."),
        ("FAMILY", "Bordón"),
        ("GIVEN", "Gabriele"),
        ("FAMILY", "Estudiante"),
    )
    assert _names(inp2, tags2) == [("Camila V.", "Bordón Gabriele")]

    # 3. Clipped single-token duplicate ("HendWibowo") replaced in-place by full author
    inp3 = tagger_input(
        ("doc_title", _TITLE),
        ("text", "HendWibowo dan Habib Adjie"),
        ("text", "Hendy Wibowo"),
    )
    tags3 = label(
        inp3,
        ("TITLE", _TITLE),
        ("GIVEN", "HendWibowo"),
        ("GIVEN", "Habib"),
        ("FAMILY", "Adjie"),
        ("GIVEN", "Hendy"),
        ("FAMILY", "Wibowo"),
    )
    assert _names(inp3, tags3) == [("Hendy", "Wibowo"), ("Habib", "Adjie")]


# Author cards stacked down a preprint cover.


def _card_stack():
    return tagger_input(
        ("doc_title", _TITLE),
        ("text", "Orla Venn ( orla@norland.example )\nNorland Tide Office"),
        ("text", "Ivo Marn\nNorland Tide Office"),
        ("text", "Bea Moss Dahl\nHarbour Survey Bureau, Inc."),
        ("text", "Tea Roth\nNorland Tide Office"),
        ("text", "Research Article"),
    )


def test_author_cards_skipped_between_two_cards_are_read():
    inp = _card_stack()
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("EMAIL", "orla@norland.example"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
    )
    assert _names(inp, tags, rules=False) == [("Orla", "Venn"), ("Tea", "Roth")]
    assert _names(inp, tags) == [
        ("Orla", "Venn"),
        ("Ivo", "Marn"),
        ("Bea Moss", "Dahl"),
        ("Tea", "Roth"),
    ]


def test_a_name_alone_in_its_region_above_an_affiliation_is_a_card():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Orla Venn"),
        ("text", "Norland Tide Office"),
        ("text", "Ivo Marn"),
        ("text", "Harbour Survey Bureau"),
        ("text", "Tea Roth\nNorland Tide Office"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("AFFILIATION", "Norland Tide Office"),
        ("AFFILIATION", "Harbour Survey Bureau"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
    )
    assert _names(inp, tags) == [("Orla", "Venn"), ("Ivo", "Marn"), ("Tea", "Roth")]


def test_a_two_word_heading_between_cards_is_no_author():
    # The lines under it are prose: no affiliation, no institution, nothing a
    # card prints under its name.
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Orla Venn\nNorland Tide Office"),
        ("text", "Plain Summary\nTides move sand along the shelf."),
        ("text", "Tea Roth\nNorland Tide Office"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
    )
    assert _names(inp, tags) == [("Orla", "Venn"), ("Tea", "Roth")]


def test_a_card_after_other_text_between_the_cards_is_not_read():
    # An abstract between the two tagged names: the byline is no stack of cards.
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Orla Venn\nNorland Tide Office"),
        ("text", "Ivo Marn\nNorland Tide Office"),
        ("abstract", "Tides move sand along the northern shelf in two seasons of the year."),
        ("text", "Tea Roth\nNorland Tide Office"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("ABSTRACT", "Tides move sand along the northern shelf in two seasons of the year."),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
    )
    assert _names(inp, tags) == [("Orla", "Venn"), ("Tea", "Roth")]


def test_names_in_a_separated_list_are_no_cards():
    # Two tagged names share a region: the rule for cards does not apply, and
    # the untagged line under them is left to the list rules.
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Orla Venn, Tea Roth"),
        ("text", "Ivo Marn\nNorland Tide Office"),
        ("text", "Bea Moss\nNorland Tide Office"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
    )
    assert ("Ivo", "Marn") not in _names(inp, tags)


def test_a_card_after_the_last_one_read_needs_the_line_a_read_card_prints():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Orla Venn\nNorland Tide Office\norla@norland.example"),
        ("text", "Tea Roth\nNorland Tide Office\ntea@norland.example"),
        ("text", "Risna\nNorland Tide Office\nrisna@norland.example"),
        ("text", "Bea Moss\nHarbour Survey Bureau"),
        ("text", "Received: 4 May 2021"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("EMAIL", "orla@norland.example"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
        ("EMAIL", "tea@norland.example"),
        ("EMAIL", "risna@norland.example"),
    )
    # The mononym's card repeats the read cards' line; the card after it prints
    # another institution, which after the last read card is not sign enough.
    assert _names(inp, tags) == [("Orla", "Venn"), ("Tea", "Roth"), ("", "Risna")]


def test_one_word_between_cards_over_another_line_is_no_author():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Orla Venn\nNorland University"),
        ("text", "Norland\nHarbour Institute of Tides"),
        ("text", "Tea Roth\nNorland University"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("AFFILIATION", "Norland University"),
        ("AFFILIATION", "Harbour Institute of Tides"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
        ("AFFILIATION", "Norland University"),
    )
    assert _names(inp, tags) == [("Orla", "Venn"), ("Tea", "Roth")]


def test_separatorless_all_caps_byline_splits_merged_tokens():
    # Mode A: leading O token absorbed into over-long GIVEN before FAMILY.
    inp_a = tagger_input(
        ("doc_title", _TITLE),
        ("text", "LI ZHENG ZHENTAO ZUO"),
    )
    tags_a = label(
        inp_a,
        ("TITLE", _TITLE),
        ("GIVEN", "ZHENG ZHENTAO"),
        ("FAMILY", "ZUO"),
    )
    assert _names(inp_a, tags_a) == [("LI", "ZHENG"), ("ZHENTAO", "ZUO")]

    # Mode B: multi-pair all-caps run with over-long GIVEN + trailing O words.
    inp_b = tagger_input(
        ("doc_title", _TITLE),
        ("text", "JINTAO SONG LI ZHENG ZHENTAO ZUO TIANGANG ZHOU YAN ZHUO"),
    )
    tags_b = label(
        inp_b,
        ("TITLE", _TITLE),
        ("GIVEN", "JINTAO SONG LI"),
        ("FAMILY", "ZHENG"),
        ("GIVEN", "ZHENTAO"),
        ("FAMILY", "ZUO"),
        ("GIVEN", "TIANGANG"),
        ("FAMILY", "ZHOU"),
    )
    assert _names(inp_b, tags_b) == [
        ("JINTAO", "SONG"),
        ("LI", "ZHENG"),
        ("ZHENTAO", "ZUO"),
        ("TIANGANG", "ZHOU"),
        ("YAN", "ZHUO"),
    ]

    # Single 4-token author without O keeps compound given/family intact.
    inp_c = tagger_input(
        ("doc_title", _TITLE),
        ("text", "JOSE MARIA GARCIA LOPEZ"),
    )
    tags_c = label(
        inp_c,
        ("TITLE", _TITLE),
        ("GIVEN", "JOSE MARIA"),
        ("FAMILY", "GARCIA LOPEZ"),
    )
    assert _names(inp_c, tags_c) == [("JOSE MARIA", "GARCIA LOPEZ")]

    # Mode B >=6-token multi-author all-caps with 3-word GIVEN + FAMILY merged.
    inp_d = tagger_input(
        ("doc_title", _TITLE),
        ("text", "JINTAO SONG LI ZHENG ZHENTAO ZUO"),
    )
    tags_d = label(
        inp_d,
        ("TITLE", _TITLE),
        ("GIVEN", "JINTAO SONG LI"),
        ("FAMILY", "ZHENG"),
        ("GIVEN", "ZHENTAO"),
        ("FAMILY", "ZUO"),
    )
    assert _names(inp_d, tags_d) == [("JINTAO", "SONG"), ("LI", "ZHENG"), ("ZHENTAO", "ZUO")]

    # Mode B 4-token all-caps: 1 tagged pair + 2 trailing O tokens.
    inp_e = tagger_input(
        ("doc_title", _TITLE),
        ("text", "TIANGANG ZHOU YAN ZHUO"),
    )
    tags_e = label(
        inp_e,
        ("TITLE", _TITLE),
        ("GIVEN", "TIANGANG"),
        ("FAMILY", "ZHOU"),
    )
    assert _names(inp_e, tags_e) == [("TIANGANG", "ZHOU"), ("YAN", "ZHUO")]

    # 4-token all-caps single author (B-GIVEN I-GIVEN I-GIVEN B-FAMILY, no O tokens) stays whole.
    inp_f = tagger_input(
        ("doc_title", _TITLE),
        ("text", "SVEIN ÅGE KJØS JOHNSEN"),
    )
    tags_f = label(
        inp_f,
        ("TITLE", _TITLE),
        ("GIVEN", "SVEIN ÅGE KJØS"),
        ("FAMILY", "JOHNSEN"),
    )
    assert _names(inp_f, tags_f) == [("SVEIN ÅGE KJØS", "JOHNSEN")]

    # All-O capitalized banner line without any name tags is never split into fake authors.
    inp_g = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell, Bea Moss"),
        ("text", "ALL RIGHTS RESERVED WORLDWIDE"),
    )
    tags_g = label(
        inp_g,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("GIVEN", "Bea"),
        ("FAMILY", "Moss"),
    )
    assert _names(inp_g, tags_g) == [("Ada", "Kell"), ("Bea", "Moss")]

    # Multi-author line with complete (GIVEN<=2, FAMILY<=2) compound name stays intact.
    inp_h = tagger_input(
        ("doc_title", _TITLE),
        ("text", "JOSE MARIA GARCIA LOPEZ LENA SILVA"),
    )
    tags_h = label(
        inp_h,
        ("TITLE", _TITLE),
        ("GIVEN", "JOSE MARIA"),
        ("FAMILY", "GARCIA LOPEZ"),
        ("GIVEN", "LENA"),
        ("FAMILY", "SILVA"),
    )
    assert _names(inp_h, tags_h) == [("JOSE MARIA", "GARCIA LOPEZ"), ("LENA", "SILVA")]


def test_a_name_with_a_non_breaking_hyphen_is_one_name():
    inp = tagger_input(
        ("doc_title", "Long\u2011term tides"),
        ("text", "Orla Venn\u2011Dray1 · Bo\u2011Ake Marn1"),
    )
    tags = label(
        inp,
        ("TITLE", "Long\u2011term tides"),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn\u2011Dray"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Bo\u2011Ake"),
        ("FAMILY", "Marn"),
        ("AUTHOR_MARK", "1"),
    )
    assert _names(inp, tags) == [("Orla", "Venn\u2011Dray"), ("Bo\u2011Ake", "Marn")]


# Names the tagger left out of a numbered list, or in front of a key.


@pytest.mark.parametrize("read_as", ["Reed Tide Institute", "Tea Roth Reed Tide Institute"])
def test_a_name_left_out_of_a_numbered_list_of_authors_is_read(read_as):
    # Left without a label, or read as the first line of the affiliation below it.
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "1. Orla Venn\nNorland Tide Office"),
        ("text", "2. Ivo Marn*\nHarbour Survey Bureau"),
        ("text", "3. Tea Roth\nReed Tide Institute"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("AFFILIATION", "Norland Tide Office"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
        ("AUTHOR_MARK", "*"),
        ("AFFILIATION", "Harbour Survey Bureau"),
        ("AFFILIATION", read_as),
    )
    authors = assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors
    assert [a.family for a in authors] == ["Venn", "Marn", "Roth"]
    assert authors[-1].affiliation == "Reed Tide Institute"


def test_a_raised_number_opens_no_item_of_a_list_of_authors():
    # "²".isdigit() holds, but int("²") fails.
    inp = tagger_input(("doc_title", _TITLE), ("text", "1. Orla Venn"), ("text", "². Tea Roth"))
    tags = label(inp, ("TITLE", _TITLE), ("GIVEN", "Orla"), ("FAMILY", "Venn"))
    assert _names(inp, tags) == [("Orla", "Venn")]


def test_one_author_in_a_numbered_list_does_not_make_the_others_authors():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "1. Orla Venn"),
        ("text", "2. Tide Tables"),
        ("text", "3. Shelf Maps"),
    )
    tags = label(inp, ("TITLE", _TITLE), ("GIVEN", "Orla"), ("FAMILY", "Venn"))
    assert _names(inp, tags) == [("Orla", "Venn")]


@pytest.mark.parametrize(("key", "read"), [("2", True), ("*", False)])
def test_a_name_alone_in_front_of_an_authors_key_is_read(key, read):
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", f"Orla Venn1\n1Norland Tide Office\nTea Roth{key}\n2Harbour Survey Bureau"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("AUTHOR_MARK", "1"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "Norland Tide Office"),
        ("AUTHOR_MARK", key),
        ("AFF_MARK", "2"),
        ("AFFILIATION", "Harbour Survey Bureau"),
    )
    # Only a key that an affiliation has too shows that an author stands before it.
    assert _names(inp, tags) == [("Orla", "Venn"), ("Tea", "Roth")][: 1 + read]


# One author per line, the institution behind the name.

_PEOPLE = {
    "Orla Venn": "Norland University",
    "Ivo Marn": "Department of Tides, Harbour Institute",
    "Tea Roth": "Reed College",
    "Kai Lund": "Weir University",
}


def _read_people(form: str, *read: str, people=_PEOPLE) -> list[tuple[str, str]]:
    rows = "\n".join(form.format(name, place) for name, place in people.items())
    inp = tagger_input(("doc_title", _TITLE), ("text", rows))
    names = [pair for name in read for pair in zip(("GIVEN", "FAMILY"), name.split(), strict=True)]
    tags = label(inp, ("TITLE", _TITLE), *names)
    authors = assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors
    return [(f"{a.given} {a.family}", a.affiliation) for a in authors]


@pytest.mark.parametrize("form", ["{}, {}", "{} ({})", "{}†\n, {}", "{}*\n({})"])
def test_a_list_with_an_author_and_an_institution_per_line_is_read_whole(form):
    assert _read_people(form, "Orla Venn", "Ivo Marn", "Kai Lund") == list(_PEOPLE.items())


def test_an_institution_can_go_on_below_its_line():
    people = {**_PEOPLE, "Ivo Marn": "Department of Tides,\nHarbour Institute"}
    read = _read_people("{}, {}", "Orla Venn", "Ivo Marn", "Kai Lund", people=people)
    assert read == list(_PEOPLE.items())


@pytest.mark.parametrize("subject", ["Adolescent Psychiatry", "Harbour Medicine", "Tidal Ecology"])
@pytest.mark.parametrize("before", ["Reed Clinic for Child and", "Reed Clinic Norland"])
def test_an_address_that_goes_on_in_the_next_line_names_no_author(before, subject):
    place = f"Weir University, Norland; {before}\n{subject}, Reed College, Norland"
    people = {**_PEOPLE, "Kai Lund": place}
    read = _read_people("{}, {}", "Orla Venn", "Ivo Marn", "Kai Lund", people=people)
    assert [name for name, _ in read] == list(_PEOPLE)
    assert read[-1] == ("Kai Lund", "Weir University, Norland")


def test_an_untagged_address_is_read_to_the_end_of_its_box():
    place = "Harbour Institute, Weir\nUniversity, Bank of the\nRiver, Norland"
    people = {**_PEOPLE, "Kai Lund": place}
    read = _read_people("{}, {}", "Orla Venn", "Ivo Marn", "Kai Lund", people=people)
    assert read[-1] == ("Kai Lund", place.replace("\n", " "))
    # A sentence below the list is no address.
    people["Kai Lund"] = (
        "Harbour Institute\nWe counted the reeds along the quiet rivers of the plain."
    )
    read = _read_people("{}, {}", "Orla Venn", "Ivo Marn", "Kai Lund", people=people)
    assert read[-1] == ("Kai Lund", "Harbour Institute")


def test_a_broken_letter_does_not_part_an_address():
    people = {**_PEOPLE, "Kai Lund": "School of Popula;on Health, Cur;n University"}
    read = _read_people("{}, {}", "Orla Venn", "Ivo Marn", "Kai Lund", people=people)
    assert read[-1] == ("Kai Lund", people["Kai Lund"])


def test_an_author_read_as_the_affiliation_above_is_read():
    rows = "\n".join(f"{name}\n({place})" for name, place in _PEOPLE.items())
    inp = tagger_input(("doc_title", _TITLE), ("text", rows))
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
        ("AFFILIATION", "Reed College) Kai Lund (Weir University"),
    )
    authors = assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors
    assert [(f"{a.given} {a.family}", a.affiliation) for a in authors] == list(_PEOPLE.items())


def test_two_authors_in_a_list_of_people_do_not_make_the_others_authors():
    # "Reviewed by: Tea Roth, Reed College": the lines of a journal's reviewers look the same.
    assert [name for name, _ in _read_people("{}, {}", "Orla Venn", "Ivo Marn")] == [
        "Orla Venn",
        "Ivo Marn",
    ]


def test_words_in_brackets_behind_a_name_are_no_author():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Orla Venn (Tide Nation),1 Ivo Marn (Harbour Nation),1 and Tea Roth1"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Orla"),
        ("FAMILY", "Venn"),
        ("GIVEN", "Tide"),
        ("FAMILY", "Nation"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
        ("GIVEN", "Tea"),
        ("FAMILY", "Roth"),
    )
    # The tagger read the first pair of brackets as an author and the second as nothing.
    assert _names(inp, tags) == [("Orla", "Venn"), ("Ivo", "Marn"), ("Tea", "Roth")]


# A byline stacked one name per region, with a label between or below the names.


_APA = (
    "To cite this article: Venn, O.{} (2021). Tidal patterns of the northern shelf. Shelf Letters"
)


def _stacked(*regions, title=_TITLE, cite=None):
    """The names read from a stack under the title; the tagger found "ORLA VENN" alone."""
    rows = [("doc_title", title), ("text", "ORLA VENN"), *(("text", r) for r in regions)]
    rows += [("paragraph_title", "ABSTRACT"), ("text", "Tides were read at nine sites.")]
    rows += [("text", text) for text in ([cite] if isinstance(cite, str) else cite or ())]
    inp = tagger_input(*rows)
    tags = label(
        inp,
        ("TITLE", title),
        ("GIVEN", "ORLA"),
        ("FAMILY", "VENN"),
        ("ABSTRACT", "Tides were read at nine sites."),
    )
    return _names(inp, tags)


def test_a_stacked_label_the_papers_own_citation_does_not_name_is_no_author():
    assert _stacked("EYE OPENER", cite=_APA.format("")) == [("ORLA", "VENN")]
    # The label alone in its region, and a Vancouver citation after it.
    vancouver = "Venn O. Tidal patterns of the northern shelf. Shelf Letters. 2021;4(2):1-9."
    assert _stacked("METHODS NOTE", cite=("TO CITE THIS ARTICLE:", vancouver)) == [("ORLA", "VENN")]


def test_a_stacked_label_that_shares_a_word_with_the_title_is_no_author():
    title = "Methods and a note on tides"
    cite = "To cite this article: Venn, O. (2021). Methods and a note on tides. Shelf Letters"
    assert _stacked("METHODS NOTE", title=title, cite=cite) == [("ORLA", "VENN")]


def test_a_skipped_author_the_papers_own_citation_names_is_read_past_a_label():
    both = [("ORLA", "VENN"), ("BO ÅGE", "MARN-ØST")]
    cite = _APA.format(", & Marn-Øst, B. Å.")
    assert _stacked("BO ÅGE MARN-ØST", cite=cite) == both
    assert _stacked("EYE OPENER", "BO ÅGE MARN-ØST", cite=cite) == both
    # The citation stands in a narrow column.
    assert _stacked("BO ÅGE MARN-ØST", cite=cite.replace("Marn-", "Marn-\r\n")) == both


def test_a_skipped_stacked_author_is_read_when_no_citation_can_tell():
    both = [("ORLA", "VENN"), ("BO", "MARN")]
    assert _stacked("RESEARCH ARTICLE", "BO MARN") == both
    # A list cut short, and another work's citation.
    assert _stacked("BO MARN", cite=_APA.format(", et al.")) == both
    assert _stacked("BO MARN", cite="Citation: Kell, A. (2019). Dunes. Shelf Letters") == both


def test_how_to_cite_fixes_compound_surname_boundary():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Rodrigo Moisés de Almeida Leite"),
        ("text", "Corresponding author: rodrigoleite@uni.edu"),
        (
            "text",
            "How to cite this article: Moisés de Almeida Leite R, "
            "Tidal patterns of the northern shelf. Cureus 18(1): e121115.",
        ),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Rodrigo Moisés de Almeida"),
        ("FAMILY", "Leite"),
        ("EMAIL", "rodrigoleite@uni.edu"),
    )
    assert _names(inp, tags) == [("Rodrigo", "Moisés de Almeida Leite")]


def test_email_local_part_fixes_compound_surname_boundary():
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Conor Sinclair Smith"),
        ("text", "Corresponding author: conorsmith@uvic.ca"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Conor"),
        ("FAMILY", "Sinclair Smith"),
        ("EMAIL", "conorsmith@uvic.ca"),
    )
    assert _names(inp, tags) == [("Conor Sinclair", "Smith")]

    # Multi-word given name whose first letter+middle initial match does NOT shift boundary.
    inp2 = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Jane Mary Doe"),
        ("text", "Corresponding author: jmdoe@uni.edu"),
    )
    tags2 = label(
        inp2,
        ("TITLE", _TITLE),
        ("GIVEN", "Jane Mary"),
        ("FAMILY", "Doe"),
        ("EMAIL", "jmdoe@uni.edu"),
    )
    assert _names(inp2, tags2) == [("Jane Mary", "Doe")]


def test_cyrillic_coauthor_recovers_untagged_first_cyrillic_affiliation():
    # Single untagged Cyrillic affiliation is recognized in untagged_affiliations.
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Иванов И. И., Петров П. П."),
        ("text", "ФГБОУ ВО Кубанский государственный медицинский университет, Краснодар, Россия"),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("FAMILY", "Иванов"),
        ("GIVEN", "И. И."),
        ("FAMILY", "Петров"),
        ("GIVEN", "П. П."),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert len(got.byline.authors) == 2
    assert got.untagged_affiliations == [
        "ФГБОУ ВО Кубанский государственный медицинский университет, Краснодар, Россия"
    ]

    # When the first author's Cyrillic affiliation is untagged and the second's is tagged,
    # both authors receive their respective affiliations in order.
    inp2 = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Иванов И. И."),
        ("text", "ФГБОУ ВО Кубанский государственный медицинский университет, Краснодар, Россия"),
        ("text", "Петров П. П."),
        ("text", "Уральский государственный педагогический университет, Екатеринбург, Россия"),
    )
    tags2 = label(
        inp2,
        ("TITLE", _TITLE),
        ("FAMILY", "Иванов"),
        ("GIVEN", "И. И."),
        ("FAMILY", "Петров"),
        ("GIVEN", "П. П."),
        (
            "AFFILIATION",
            "Уральский государственный педагогический университет, Екатеринбург, Россия",
        ),
    )
    got2 = assemble(inp2, tags2, [1.0] * len(tags2), rules=True)
    assert [a.affiliation for a in got2.byline.authors] == [
        "ФГБОУ ВО Кубанский государственный медицинский университет, Краснодар, Россия",
        "Уральский государственный педагогический университет, Екатеринбург, Россия",
    ]


def test_an_untagged_address_ends_at_the_contact_data_in_its_box():
    first, second = "Department of Sand, Norland University", "Department of Tides, Lake University"
    inp = tagger_input(
        ("doc_title", _TITLE),
        ("text", "Ada Kell"),
        ("text", f"{first} ada@norland.example; a.kell@mail.example"),
        ("text", "Ivo Marn"),
        ("text", second),
    )
    tags = label(
        inp,
        ("TITLE", _TITLE),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("EMAIL", "ada@norland.example"),
        ("EMAIL", "a.kell@mail.example"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "Marn"),
        ("AFFILIATION", second),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == [first, second]


# A byline that goes on elsewhere, or that the tagger read as an address.


@pytest.mark.parametrize(
    ("last_line", "below", "top", "added"),
    [
        # One name per line, and only notes and the running head in between.
        ("Tea Roth,", "*Contributed equally", ["Ivo Marn,", "Elise De Vos†"], 2),
        ("Tea Roth,", "*Contributed equally", ["Ivo Marn, Elise De Vos†"], 2),
        # The names have come to an end.
        ("Tea Roth,", "*Contributed equally", ["Ivo Marn", "Elise De Vos"], 1),
        ("Tea Roth", "*Contributed equally", ["Ivo Marn,", "Elise De Vos"], 0),
        ("Tea Roth, Lake University,", "*Contributed equally", ["Harbour Survey Bureau"], 0),
        # The top of page 2 is no list of names.
        ("Tea Roth,", "*Contributed equally", ["Ivo Marn and the tides", "Elise De Vos"], 0),
        ("Tea Roth,", "*Contributed equally", ["Ivo Marn Elise De Vos Jo Kell"], 0),
        ("Tea Roth,", "*Contributed equally", ["Key Points", "Tides move sand."], 0),
        ("Tea Roth,", "*Contributed equally", ["Key Points,", "Ivo Marn"], 0),
        ("Tea Roth,", "*Contributed equally", ["Warm Tides, Cold Tides, Wet Sand"], 0),
        # A study group is no person, also where a note names it again.
        ("Tea Roth,", "*Contributed equally", ["Ivo Marn, Norland Tide Network†"], 0),
        ("Tea Roth,", "*Contributed equally", ["Ivo Marn,", "Norland Tide Office Network†"], 1),
        ("Tea Roth,", "*Contributed equally", ["Graphical Abstract", "Abstract"], 0),
    ],
)
def test_a_byline_goes_on_at_the_top_of_the_next_page(last_line, below, top, added):
    front = [("doc_title", _TITLE), ("text", "Orla Venn,"), ("text", last_line)]
    after = [("header", "Venn et al."), *(("text", row) for row in top)]
    after.append(("text", "Norland Tide Office, Bergen (O Venn PhD, T Roth MD, I Marn MSc)"))
    inp = build_tagger_input([*regions(*front, ("footnote", below)), *regions(*after, page=1)])
    names = [("Orla", "Venn"), ("Tea", "Roth"), ("Ivo", "Marn"), ("Elise", "De Vos")]
    spans = (("GIVEN", "Orla"), ("FAMILY", "Venn"), ("GIVEN", "Tea"), ("FAMILY", "Roth"))
    assert _names(inp, label(inp, ("TITLE", _TITLE), *spans)) == names[: 2 + added]


@pytest.mark.parametrize("below", ["Tides move sand.", "Norland Shelf, Baltic Shelf"])
def test_text_below_the_byline_ends_it(below):
    front = [("doc_title", _TITLE), ("text", "Orla Venn, Tea Roth,"), ("text", below)]
    after = regions(("text", "Ivo Marn, Elise De Vos"), page=1)
    inp = build_tagger_input([*regions(*front), *after])
    spans = (("GIVEN", "Orla"), ("FAMILY", "Venn"), ("GIVEN", "Tea"), ("FAMILY", "Roth"))
    assert _names(inp, label(inp, ("TITLE", _TITLE), *spans)) == [("Orla", "Venn"), ("Tea", "Roth")]


def test_an_address_at_the_top_of_the_next_page_is_no_name():
    inp = build_tagger_input(
        [
            *regions(("doc_title", _TITLE), ("text", "Orla Venn,")),
            *regions(("text", "Norland Tide Office"), page=1),
        ]
    )
    spans = (("GIVEN", "Orla"), ("FAMILY", "Venn"), ("AFFILIATION", "Norland Tide Office"))
    assert _names(inp, label(inp, ("TITLE", _TITLE), *spans)) == [("Orla", "Venn")]


@pytest.mark.parametrize("between", [", ", "\n"])
def test_an_address_beside_a_name_and_again_below_it_is_no_name(between):
    office = "Norland Tide Office"
    rows = [f"Orla Venn{between}{office}", f"{office}, Bergen", f"{office}, Department of Sand"]
    inp = tagger_input(("doc_title", _TITLE), *(("text", row) for row in rows))
    spans = (("GIVEN", "Orla"), ("FAMILY", "Venn"), ("AFFILIATION", office))
    assert _names(inp, label(inp, ("TITLE", _TITLE), *spans)) == [("Orla", "Venn")]


@pytest.mark.parametrize("listed", [True, False])
def test_last_names_of_a_byline_read_as_an_address_are_names_where_a_list_repeats_them(listed):
    tail = "Ivo Marn, Tea Roth"
    addresses = ["Lake University, Bergen", "Institute of Sand, Oslo"]
    names = ("Orla Venn", "Ivo Marn", "Tea Roth") if listed else ()
    rows = [f"{n}, {a}" for n, a in zip(names, [*addresses, addresses[1]], strict=False)]
    rows = rows or addresses
    inp = tagger_input(
        ("doc_title", _TITLE), ("text", f"Orla Venn, {tail}"), *(("text", row) for row in rows)
    )
    spans = (("GIVEN", "Orla"), ("FAMILY", "Venn"), ("AFFILIATION", tail))
    tags = label(inp, ("TITLE", _TITLE), *spans, *(("AFFILIATION", text) for text in addresses))
    others = [("Ivo", "Marn"), ("Tea", "Roth")] if listed else []
    assert _names(inp, tags) == [("Orla", "Venn"), *others]


@pytest.mark.parametrize(
    ("printed", "given", "family"),
    [
        ("Elise De Vos", "Elise", "De Vos"),
        ("Marco Di Leo", "Marco", "Di Leo"),
        ("Ana Dos Reis", "Ana", "Dos Reis"),
        ("Pia Del Monte", "Pia", "Del Monte"),
        ("Kai Von Berg", "Kai", "Von Berg"),
        ("Minh Van Le", "Minh Van", "Le"),
    ],
)
def test_a_particle_in_capitals_opens_a_family_name(printed, given, family):
    inp = tagger_input(("doc_title", _TITLE), ("text", f"Orla Venn, {printed}, Tea Roth"))
    spans = (("GIVEN", "Orla"), ("FAMILY", "Venn"), ("GIVEN", "Tea"), ("FAMILY", "Roth"))
    names = [("Orla", "Venn"), (given, family), ("Tea", "Roth")]
    assert _names(inp, label(inp, ("TITLE", _TITLE), *spans)) == names
