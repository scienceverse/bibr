from __future__ import annotations

import pytest

from bibr.front_tagger.assemble import assemble
from bibr.front_tagger.contract import build_tagger_input

from .helpers import label, regions, tagger_input


def _ones(inp):
    return [1.0] * len(inp.words)


def _page():
    return tagger_input(
        ("header", "HANDEDNESS IN CHINESE SAMPLES 1"),
        ("doc_title", "Running Head: HANDEDNESS Prevalence and Heritability of Handedness"),
        ("text", "Thais de Oliveira1,2, Mary Jones2* and Li Wei3"),
        ("text", "1 Universidade de São Paulo, Brazil"),
        ("text", "2 University of Twente"),
        ("text", "3 Peking University"),
        ("text", "* Corresponding author: mary.jones@utwente.nl"),
        ("abstract", "Abstract"),
        (
            "abstract",
            "We studied handedness in 400 families from three countries over two decades. Left handedness was more common in sons than in daughters, ran in families, and was rarer among older participants. Twin pairs agreed more often than siblings. It is heritable.",
        ),
        ("text", "Keywords: handedness; heritability"),
        ("footer", "Laterality 2021, Vol. 26(3) 65-74 © The Author(s) 2021"),
    )


def _tags(inp):
    return label(
        inp,
        ("FURNITURE", "HANDEDNESS IN CHINESE SAMPLES 1"),
        ("FURNITURE", "Running Head: HANDEDNESS"),
        ("TITLE", "Prevalence and Heritability of Handedness"),
        ("GIVEN", "Thais"),
        ("FAMILY", "de Oliveira"),
        ("AUTHOR_MARK", "1,2"),
        ("GIVEN", "Mary"),
        ("FAMILY", "Jones"),
        ("AUTHOR_MARK", "2*"),
        ("GIVEN", "Li"),
        ("FAMILY", "Wei"),
        ("AUTHOR_MARK", "3"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "Universidade de São Paulo, Brazil"),
        ("AFF_MARK", "2"),
        ("AFFILIATION", "University of Twente"),
        ("AFF_MARK", "3"),
        ("AFFILIATION", "Peking University"),
        ("EMAIL", "mary.jones@utwente.nl"),
        (
            "ABSTRACT",
            "We studied handedness in 400 families from three countries over two decades. Left handedness was more common in sons than in daughters, ran in families, and was rarer among older participants. Twin pairs agreed more often than siblings. It is heritable.",
        ),
        ("KEYWORD", "handedness"),
        ("KEYWORD", "heritability"),
        ("JOURNAL", "Laterality"),
        ("VOLUME", "26"),
        ("ISSUE", "3"),
        ("PAGES", "65-74"),
    )


def test_full_page_reads_back_as_printed():
    inp = _page()
    got = assemble(inp, _tags(inp), _ones(inp))
    tk = got.title_keywords
    assert tk.title == "Prevalence and Heritability of Handedness"
    assert (
        tk.abstract
        == "We studied handedness in 400 families from three countries over two decades. Left handedness was more common in sons than in daughters, ran in families, and was rarer among older participants. Twin pairs agreed more often than siblings. It is heritable."
    )
    assert tk.keywords == ["handedness", "heritability"]
    assert (tk.journal, tk.volume, tk.issue) == ("Laterality", "26", "3")
    assert (tk.first_page, tk.last_page) == ("65", "74")
    names = [(a.given, a.family) for a in got.byline.authors]
    assert names == [("Thais", "de Oliveira"), ("Mary", "Jones"), ("Li", "Wei")]
    affs = [a.affiliation for a in got.byline.authors]
    assert affs == [
        "Universidade de São Paulo, Brazil; University of Twente",
        "University of Twente",
        "Peking University",
    ]
    jones = got.byline.authors[1]
    assert jones.email == "mary.jones@utwente.nl"
    assert jones.corresponding is True
    assert not got.byline.authors[0].corresponding
    assert got.problems == []
    assert got.accepted(0.9)


def test_family_first_bylines_pair_up():
    inp = tagger_input(("doc_title", "A title here"), ("text", "Smith J, Jones KL"))
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("FAMILY", "Smith"),
        ("GIVEN", "J"),
        ("FAMILY", "Jones"),
        ("GIVEN", "KL"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert [(a.given, a.family) for a in got.byline.authors] == [("J", "Smith"), ("KL", "Jones")]
    # One unmarked affiliation-free byline: nothing to link, nothing wrong.
    assert got.byline_reasons(0.9) == []


def test_low_confidence_edge_word_holds_the_title_back():
    inp = _page()
    tags = _tags(inp)
    conf = _ones(inp)
    # The word right before the title (the running head's last word) is unsure.
    title_start = next(i for i, t in enumerate(tags) if t == "B-TITLE")
    conf[title_start - 1] = 0.6
    got = assemble(inp, tags, conf)
    assert got.confidence["title"] == 0.6
    assert not got.accepted(0.9)
    assert "low_confidence_title" in got.rejection_reasons(0.9)


def test_unresolved_affiliation_mark_falls_back():
    inp = tagger_input(("doc_title", "Title words"), ("text", "Ann Lee1 and Bo Kim2"))
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Kim"),
        ("AUTHOR_MARK", "2"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    # No affiliation list was read at all: nothing to resolve the keys against.
    assert got.byline_reasons(0.9) == []
    inp2 = tagger_input(
        ("doc_title", "Title words"), ("text", "Ann Lee1 and Bo Kim2"), ("text", "1 Univ A")
    )
    tags2 = label(
        inp2,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Kim"),
        ("AUTHOR_MARK", "2"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "Univ A"),
    )
    got2 = assemble(inp2, tags2, [1.0] * len(tags2))
    assert "affiliation_mark_unresolved" in got2.problems
    assert not got2.accepted(0.5)


def test_mark_ranges_expand():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ann Lee1–3"),
        ("text", "1 Univ A"),
        ("text", "2 Univ B"),
        ("text", "3 Univ C"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("AUTHOR_MARK", "1–3"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "Univ A"),
        ("AFF_MARK", "2"),
        ("AFFILIATION", "Univ B"),
        ("AFF_MARK", "3"),
        ("AFFILIATION", "Univ C"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert got.byline.authors[0].affiliation == "Univ A; Univ B; Univ C"


def test_unmarked_affiliations_link_by_position():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ann Lee"),
        ("text", "Univ A"),
        ("text", "Bo Kim"),
        ("text", "Univ B"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("AFFILIATION", "Univ A"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Kim"),
        ("AFFILIATION", "Univ B"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert [a.affiliation for a in got.byline.authors] == ["Univ A", "Univ B"]
    assert got.byline_reasons(0.9) == []


def _interleaved_byline(affiliations, *, rules, untagged=None):
    rows = [("doc_title", "A study of tides")]
    fields = [("TITLE", "A study of tides")]
    names = [("Ann", "Lee"), ("Bo", "Kim"), ("Elena", "Garcia")]
    for (given, family), affiliation in zip(names, affiliations, strict=True):
        rows.extend([("text", f"{given} {family}"), ("text", affiliation)])
        fields.extend([("GIVEN", given), ("FAMILY", family)])
        if family != untagged:
            fields.append(("AFFILIATION", affiliation))
    inp = tagger_input(*rows)
    return assemble(inp, label(inp, *fields), _ones(inp), rules=rules)


@pytest.mark.parametrize("rules", [False, True])
@pytest.mark.parametrize(
    "affiliations",
    [
        ["West University", "West University", "East University"],
        ["West University", "East University", "West University"],
        ["West University", "East University", "East University"],
    ],
)
def test_repeated_affiliations_keep_their_positions(affiliations, rules):
    got = _interleaved_byline(affiliations, rules=rules)
    assert [(a.family, a.affiliation) for a in got.byline.authors] == list(
        zip(["Lee", "Kim", "Garcia"], affiliations, strict=True)
    )
    assert got.byline_reasons(0.9) == []
    assert got.unattached_affiliations == []


@pytest.mark.parametrize("untagged", [None, "Kim"])
def test_rules_reuse_the_first_spelling_at_each_occurrence(untagged):
    west = "West University, 12345 York"
    got = _interleaved_byline(
        [west, "West University, York", "East University"], rules=True, untagged=untagged
    )
    assert [a.affiliation for a in got.byline.authors] == [west, west, "East University"]
    assert got.byline_reasons(0.9) == (["untagged_byline_word"] if untagged else [])
    assert got.unattached_affiliations == []


@pytest.mark.parametrize("rules", [False, True])
def test_repeated_shared_affiliation_after_the_byline_remains_unambiguous(rules):
    inp = tagger_input(
        ("text", "Ann Lee, Bo Kim"),
        ("text", "West University"),
        ("text", "West University"),
    )
    tags = label(
        inp,
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Kim"),
        ("AFFILIATION", "West University"),
        ("AFFILIATION", "West University"),
    )
    got = assemble(inp, tags, _ones(inp), rules=rules)
    assert [a.affiliation for a in got.byline.authors] == ["West University"] * 2
    assert got.byline_reasons(0.9) == []


@pytest.mark.parametrize("rules", [False, True])
def test_affiliation_marks_outrank_the_order_of_repeated_institutions(rules):
    inp = tagger_input(
        ("text", "Ann Lee3, Bo Kim1, Elena Garcia2"),
        ("text", "1 West University"),
        ("text", "2 West University"),
        ("text", "3 East University"),
    )
    tags = label(
        inp,
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("AUTHOR_MARK", "3"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Kim"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Elena"),
        ("FAMILY", "Garcia"),
        ("AUTHOR_MARK", "2"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "West University"),
        ("AFF_MARK", "2"),
        ("AFFILIATION", "West University"),
        ("AFF_MARK", "3"),
        ("AFFILIATION", "East University"),
    )
    got = assemble(inp, tags, _ones(inp), rules=rules)
    assert [a.affiliation for a in got.byline.authors] == [
        "East University",
        "West University",
        "West University",
    ]
    assert got.byline_reasons(0.9) == []


def test_unmarked_affiliations_after_the_byline_are_ambiguous():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ann Lee, Bo Kim"),
        ("text", "Univ A"),
        ("text", "Univ B"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Kim"),
        ("AFFILIATION", "Univ A"),
        ("AFFILIATION", "Univ B"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert "affiliations_unlinked" in got.problems


def test_affiliations_no_author_carries_are_returned_in_print_order():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ann Lee, Bo Kim"),
        ("text", "Univ A"),
        ("text", "Univ B"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Kim"),
        ("AFFILIATION", "Univ A"),
        ("AFFILIATION", "Univ B"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert [a.affiliation for a in got.byline.authors] == ["", ""]
    assert got.unattached_affiliations == ["Univ A", "Univ B"]
    rows = got.affiliation_rows()
    assert [(r.text, r.author_ids, r.institution) for r in rows] == [
        ("Univ A", [], None),
        ("Univ B", [], None),
    ]


def test_an_affiliation_whose_mark_no_author_prints_is_returned():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ann Lee1, Bo Kim1"),
        ("text", "1 Univ A"),
        ("text", "2 Univ B"),
        ("text", "Univ C"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Kim"),
        ("AUTHOR_MARK", "1"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "Univ A"),
        ("AFF_MARK", "2"),
        ("AFFILIATION", "Univ B"),
        ("AFFILIATION", "Univ C"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert [a.affiliation for a in got.byline.authors] == ["Univ A", "Univ A"]
    assert got.unattached_affiliations == ["Univ B", "Univ C"]


def test_a_second_unmarked_affiliation_after_an_author_is_returned():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ann Lee"),
        ("text", "Univ A"),
        ("text", "Univ B"),
        ("text", "Bo Kim"),
        ("text", "Univ C"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("AFFILIATION", "Univ A"),
        ("AFFILIATION", "Univ B"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Kim"),
        ("AFFILIATION", "Univ C"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert [a.affiliation for a in got.byline.authors] == ["Univ A", "Univ C"]
    assert got.unattached_affiliations == ["Univ B"]


def test_nothing_is_returned_when_every_affiliation_is_linked():
    inp = _page()
    got = assemble(inp, _tags(inp), _ones(inp))
    assert got.unattached_affiliations == []
    assert got.untagged_affiliations == []
    assert got.affiliation_rows() == []


def test_initials_tagged_as_an_affiliation_are_not_returned():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ann Lee, Bo Kim"),
        ("text", "Univ A"),
        ("text", "Univ B"),
        ("text", "(J.P.)"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Kim"),
        ("AFFILIATION", "Univ A"),
        ("AFFILIATION", "Univ B"),
        ("AFFILIATION", "(J.P.)"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert got.unattached_affiliations == ["Univ A", "Univ B"]


def test_affiliation_rows_merge_variants_and_can_leave_untagged_text_out():
    from bibr.front_tagger.assemble import TaggedFrontMatter

    got = TaggedFrontMatter(
        title_keywords=None,
        byline=None,
        unattached_affiliations=["Université de Lyon, France", "Univ A"],
        untagged_affiliations=["UNIVERSITE DE LYON FRANCE.", "Univ B"],
    )
    assert [r.text for r in got.affiliation_rows()] == [
        "Université de Lyon, France",
        "Univ A",
        "Univ B",
    ]
    assert [r.text for r in got.affiliation_rows(untagged=False)] == [
        "Université de Lyon, France",
        "Univ A",
    ]


def test_an_institution_run_after_a_family_name_is_read_when_no_author_has_one():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ann Lee University of Michigan, USA; email: ann@umich.example"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("EMAIL", "ann@umich.example"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert got.untagged_affiliations == ["University of Michigan, USA"]
    assert got.unattached_affiliations == []
    # Without rules the text stays unread.
    assert assemble(inp, tags, [1.0] * len(tags)).untagged_affiliations == []
    assert [r.text for r in got.affiliation_rows()] == ["University of Michigan, USA"]
    assert got.affiliation_rows(untagged=False) == []


def test_an_untagged_institution_line_is_read_before_the_abstract_only():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ann Lee, Bo Kim"),
        ("text", "Department of Physics, Univ of Oslo"),
        ("text", "Received 3 May 2020, accepted at University of Bergen"),
        ("text", "Correspondence to the Institute of Law"),
        ("abstract", "A short abstract."),
        ("text", "School of Law, Univ X"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Kim"),
        ("ABSTRACT", "A short abstract."),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    # The notes open as notes, and the line past the abstract is not front matter.
    assert got.untagged_affiliations == ["Department of Physics, Univ of Oslo"]
    assert assemble(inp, tags, [1.0] * len(tags)).untagged_affiliations == []


def test_untagged_institutions_are_not_read_where_an_author_has_an_affiliation():
    inp = _page()
    tags = _tags(inp)
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert got.byline.authors[0].affiliation
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ann Lee1"),
        ("text", "1 Univ A"),
        ("text", "School of Law, Univ X"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("AUTHOR_MARK", "1"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "Univ A"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.affiliation for a in got.byline.authors] == ["Univ A"]
    assert got.untagged_affiliations == []


def _abstract_around(field, text):
    inp = tagger_input(
        ("doc_title", "Title of the paper"),
        ("abstract", "We studied the hand in families."),
        ("text", text),
        ("abstract", "Left handedness ran in families."),
    )
    tags = label(
        inp,
        ("TITLE", "Title of the paper"),
        ("ABSTRACT", "We studied the hand in families."),
        (field, text),
        ("ABSTRACT", "Left handedness ran in families."),
    )
    return inp, tags


@pytest.mark.parametrize(
    ("field", "text"),
    [
        ("EMAIL", "a.ruiz@example.org"),
        ("DATE", "12 March 2021"),
        ("VOLUME", "26"),
        ("AFFILIATION", "University of Twente"),
        ("LICENSE", "CC BY 4.0"),
    ],
)
def test_rules_join_an_abstract_across_what_floats_into_it(field, text):
    inp, tags = _abstract_around(field, text)
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert (
        got.title_keywords.abstract
        == "We studied the hand in families. Left handedness ran in families."
    )
    # Without the rules the first run alone stands, as the LLM covers the rest.
    got = assemble(inp, tags, [1.0] * len(tags))
    assert got.title_keywords.abstract == "We studied the hand in families."


@pytest.mark.parametrize(
    ("field", "text"),
    [("KEYWORD", "handedness"), ("GIVEN", "Ana"), ("FAMILY", "Ruiz"), ("TITLE", "Second title")],
)
def test_rules_keep_an_abstract_apart_at_what_ends_it(field, text):
    inp, tags = _abstract_around(field, text)
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert got.title_keywords.abstract == "We studied the hand in families."


def test_rules_keep_a_parallel_abstract_apart_at_its_heading():
    inp = tagger_input(
        ("doc_title", "Título en español"),
        ("abstract", "Resumen"),
        ("abstract", "Estudiamos la mano en familias."),
        ("abstract", "Abstract"),
        ("abstract", "We studied the hand in families."),
    )
    tags = label(
        inp,
        ("TITLE", "Título en español"),
        ("ABSTRACT", "Estudiamos la mano en familias."),
        ("ABSTRACT", "We studied the hand in families."),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert got.title_keywords.abstract == "Estudiamos la mano en familias."


def test_parallel_abstracts_and_titles_keep_the_first_printed():
    inp = tagger_input(
        ("doc_title", "Título en español"),
        ("doc_title", "Title in English"),
        ("text", "Ana Ruiz"),
        ("abstract", "Resumen"),
        ("abstract", "Estudiamos la mano en familias."),
        ("abstract", "Abstract"),
        ("abstract", "We studied the hand in families."),
    )
    tags = label(
        inp,
        ("TITLE", "Título en español"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Ruiz"),
        ("ABSTRACT", "Estudiamos la mano en familias."),
        ("ABSTRACT", "We studied the hand in families."),
    )
    # A translated title is not the paper's title: the projection leaves it
    # untagged, so the model learns to tag the printed-first version only.
    got = assemble(inp, tags, [1.0] * len(tags))
    assert got.title_keywords.title == "Título en español"
    assert got.title_keywords.abstract == "Estudiamos la mano en familias."


def test_title_split_across_regions_and_subtitle():
    inp = tagger_input(
        ("doc_title", "Hand preference in"),
        ("doc_title", "Chinese families"),
        ("paragraph_title", "A twin study"),
        ("text", "Ann Lee"),
    )
    tags = label(
        inp,
        ("TITLE", "Hand preference in"),
        ("TITLE", "Chinese families"),
        ("SUBTITLE", "A twin study"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
    )
    tags[[w.text for w in inp.words].index("Chinese")] = "B-TITLE"
    got = assemble(inp, tags, [1.0] * len(tags))
    assert got.title_keywords.title == "Hand preference in Chinese families: A twin study"


def test_no_title_or_authors_is_a_problem():
    inp = tagger_input(("text", "Some body text only"))
    got = assemble(inp, ["O"] * len(inp.words), [1.0] * len(inp.words))
    assert got.problems == ["no_title", "no_abstract", "no_authors"]
    assert not got.title_keywords.title
    assert got.byline.authors == []


def test_orcid_and_license_normalised():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ann Lee https://orcid.org/0000-0002-1825-009x"),
        ("footer", "This is an open access article under the CC BY 4.0 license"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("ORCID", "https://orcid.org/0000-0002-1825-009x"),
        ("LICENSE", "CC BY 4.0 license"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert got.byline.authors[0].orcid == "0000-0002-1825-009X"
    assert got.title_keywords.license == "CC BY 4.0"


def test_a_list_of_orcids_below_the_byline_does_not_start_with_the_last_author():
    ids = [f"https://orcid.org/0000-0002-1825-009{n}" for n in range(3)]
    people = ["Ada Kell", "Bo Moss", "Cleo Orr"]
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ada Kell, Bo Moss and Cleo Orr"),
        *(("text", f"{name}, {orcid}") for name, orcid in zip(people, ids, strict=True)),
    )
    names = [
        span for name in people for span in zip(("GIVEN", "FAMILY"), name.split(), strict=True)
    ]
    tags = label(inp, ("TITLE", "Title words"), *names, *(("ORCID", orcid) for orcid in ids))
    authors = assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors
    # The others are left to the harvester, which reads the name in front of each iD.
    assert [a.orcid for a in authors] == [None, None, "0000-0002-1825-0092"]


def test_an_orcid_behind_an_address_belongs_to_whom_the_address_names():
    lines = {
        "ada.vanderkell@norland.example": "0000-0002-1825-0090",
        "bo.vanmoss@norland.example": "0000-0002-1825-0091",
    }
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ada van der Kell and Bo van Moss"),
        ("text", " ".join(f"{address} Orcid: {orcid}" for address, orcid in lines.items())),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ada"),
        ("FAMILY", "van der Kell"),
        ("GIVEN", "Bo"),
        ("FAMILY", "van Moss"),
        *(part for line in lines.items() for part in zip(("EMAIL", "ORCID"), line, strict=True)),
    )
    authors = assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors
    # The first iD stands behind the last author, but Kell's address is in front of it.
    assert [a.orcid for a in authors] == [None, "0000-0002-1825-0091"]


def test_superscript_keys_symbol_runs_and_orcid_icons():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ana Neri-Suárez²,* Bo HeID**"),
        ("text", "2 Univ B"),
        ("text", "* Corresponding author"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Neri-Suárez"),
        ("AUTHOR_MARK", "²,*"),
        ("GIVEN", "Bo"),
        ("FAMILY", "HeID"),
        ("AUTHOR_MARK", "**"),
        ("AFF_MARK", "2"),
        ("AFFILIATION", "Univ B"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    first, second = got.byline.authors
    assert (first.family, first.affiliation, first.corresponding) == ("Neri-Suárez", "Univ B", True)
    # "**" is one key with no affiliation behind it: a symbol, not a lost list.
    assert (second.family, second.corresponding) == ("He", False)
    assert got.byline_reasons(0.9) == []


def test_letter_keys_glued_to_family_names():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Juan Vegaa, Ana Mallenb,c"),
        ("text", "a Univ A"),
        ("text", "b Univ B"),
        ("text", "c Univ C"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Juan"),
        ("FAMILY", "Vegaa"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Mallenb"),
        ("AUTHOR_MARK", "c"),
        ("AFF_MARK", "a"),
        ("AFFILIATION", "Univ A"),
        ("AFF_MARK", "b"),
        ("AFFILIATION", "Univ B"),
        ("AFF_MARK", "c"),
        ("AFFILIATION", "Univ C"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    rows = [(a.family, a.affiliation) for a in got.byline.authors]
    # "Mallenb" carries a mark of its own, so its last letter stays: the rule
    # only splits an unmarked name.
    assert rows == [("Vega", "Univ A"), ("Mallenb", "Univ C")]


@pytest.mark.parametrize(
    ("rules", "expected"),
    [
        (True, [("Rios", "Univ A; Univ B"), ("Costa", "Univ A"), ("Wangd", "")]),
        # Without rules only the last letter of a run goes.
        (False, [("Riosa", "Univ B"), ("Costa", "Univ A"), ("Wangd", "")]),
    ],
)
def test_a_run_of_letter_keys_glued_to_a_family_name_is_split_off(rules, expected):
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Juan Riosab, Ana Costaa, Bo Wangd"),
        ("text", "a Univ A"),
        ("text", "b Univ B"),
        ("text", "c Univ C"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Juan"),
        ("FAMILY", "Riosab"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Costaa"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Wangd"),
        ("AFF_MARK", "a"),
        ("AFFILIATION", "Univ A"),
        ("AFF_MARK", "b"),
        ("AFFILIATION", "Univ B"),
        ("AFF_MARK", "c"),
        ("AFFILIATION", "Univ C"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=rules)
    rows = [(a.family, a.affiliation) for a in got.byline.authors]
    # Both keys of "ab" go and link; a doubled "aa" is the name's own "a" and
    # one key; "d" keys nothing printed, so it stays on the name.
    assert rows == expected


@pytest.mark.parametrize(
    ("rules", "families"),
    [(True, ["Vega", "Mallen"]), (False, ["Vegaa", "Mallen"])],
)
def test_letter_keys_the_tagger_did_not_mark_still_unglue_names(rules, families):
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Juan Vegaa, Ana Mallenb"),
        ("text", "a Univ A"),
        ("text", "b Univ B"),
    )
    # The "a" opening the first affiliation line is in no field.
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Juan"),
        ("FAMILY", "Vegaa"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Mallenb"),
        ("AFFILIATION", "Univ A"),
        ("AFF_MARK", "b"),
        ("AFFILIATION", "Univ B"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=rules)
    assert [a.family for a in got.byline.authors] == families


@pytest.mark.parametrize(
    ("rules", "families"),
    [(True, ["Vega", "Mallen"]), (False, ["Vegaa", "Mallenb"])],
)
def test_a_letter_key_glued_to_an_affiliation_line_unglues_names(rules, families):
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Juan Vegaa, Ana Mallenb"),
        ("text", "aComputational Science, Univ A"),
        ("text", "bPhysics, Univ B"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Juan"),
        ("FAMILY", "Vegaa"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Mallenb"),
        ("AFFILIATION", "aComputational Science, Univ A"),
        ("AFFILIATION", "bPhysics, Univ B"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=rules)
    # Each line opens with a key glued to its first word, and no mark was tagged.
    assert [a.family for a in got.byline.authors] == families


def test_digit_keyed_names_keep_their_last_letter():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Li Costa, Juan Vega1"),
        ("text", "1 Univ A"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Li"),
        ("FAMILY", "Costa"),
        ("GIVEN", "Juan"),
        ("FAMILY", "Vega"),
        ("AUTHOR_MARK", "1"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "Univ A"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert [a.family for a in got.byline.authors] == ["Costa", "Vega"]


def test_a_missing_or_clipped_abstract_holds_back_only_the_title_call():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ana Lima"),
        ("abstract", "We studied handedness."),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Lima"),
        ("ABSTRACT", "We studied handedness."),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert got.title_reasons(0.9) == ["short_abstract"]
    assert got.byline_reasons(0.9) == []
    untagged = [t if t != "B-ABSTRACT" and t != "I-ABSTRACT" else "O" for t in tags]
    assert assemble(inp, untagged, [1.0] * len(tags)).title_reasons(0.9) == ["no_abstract"]


def test_bylines_with_a_half_name_or_a_dropped_name_go_to_the_llm():
    inp = tagger_input(("doc_title", "Title words"), ("text", "Nour S., Ana Lima and Bo Chen"))
    half = label(
        inp, ("TITLE", "Title words"), ("GIVEN", "Nour S."), ("GIVEN", "Ana"), ("FAMILY", "Lima")
    )
    reasons = assemble(inp, half, [1.0] * len(half)).byline_reasons(0.9)
    assert "incomplete_author_name" in reasons
    # "Ana" is printed between named authors but tagged as nothing.
    dropped = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Nour S."),
        ("FAMILY", "Lima"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Chen"),
    )
    assert "untagged_byline_word" in assemble(inp, dropped, [1.0] * len(dropped)).byline_reasons(
        0.9
    )


def test_a_group_author_needs_no_given_name():
    inp = tagger_input(
        ("doc_title", "Title words"), ("text", "Ana Lima and the ATLAS Collaboration")
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Lima"),
        ("FAMILY", "ATLAS Collaboration"),
    )
    assert assemble(inp, tags, [1.0] * len(tags)).byline_reasons(0.9) == []


def test_a_publisher_logo_tagged_as_a_name_is_no_author():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "DE GRUYTER OPEN"),
        ("text", "ANA LIMA, Univ A"),
        ("text", "Bo Springer, Elsevier"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "DE GRUYTER"),
        ("FAMILY", "OPEN"),
        ("GIVEN", "ANA"),
        ("FAMILY", "LIMA"),
        ("AFFILIATION", "Univ A"),
        ("GIVEN", "Bo"),
        ("FAMILY", "Springer"),
        ("FAMILY", "Elsevier"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    # The logo goes whole; a person named like a publisher stays.
    assert [(a.given, a.family) for a in got.byline.authors] == [
        ("ANA", "LIMA"),
        ("Bo", "Springer"),
    ]
    assert got.byline_reasons(0.9) == []


def test_without_rules_a_publisher_logo_tagged_as_a_name_stays_an_author():
    inp = tagger_input(("doc_title", "Title words"), ("text", "DE GRUYTER OPEN, ANA LIMA"))
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "DE GRUYTER"),
        ("FAMILY", "OPEN"),
        ("GIVEN", "ANA"),
        ("FAMILY", "LIMA"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert [(a.given, a.family) for a in got.byline.authors] == [
        ("DE GRUYTER", "OPEN"),
        ("ANA", "LIMA"),
    ]


def test_a_byline_of_only_a_publisher_logo_has_no_authors():
    inp = tagger_input(("doc_title", "Title words"), ("text", "Elsevier"))
    tags = label(inp, ("TITLE", "Title words"), ("FAMILY", "Elsevier"))
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert got.byline.authors == []
    assert "no_authors" in got.problems


def test_roman_numeral_keys_glued_to_family_names():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "RITA LIMAII, JOSE GANDHI"),
        ("text", "I Univ A"),
        ("text", "II Univ B"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "RITA"),
        ("FAMILY", "LIMAII"),
        ("GIVEN", "JOSE"),
        ("FAMILY", "GANDHI"),
        ("AFF_MARK", "I"),
        ("AFFILIATION", "Univ A"),
        ("AFF_MARK", "II"),
        ("AFFILIATION", "Univ B"),
    )
    rows = [
        (a.family, a.affiliation) for a in assemble(inp, tags, [1.0] * len(tags)).byline.authors
    ]
    # A single capital "I" is no glued key on an all-capitals name.
    assert rows == [("LIMA", "Univ B"), ("GANDHI", "")]


def _with_rules(inp, *fields):
    tags = label(inp, ("TITLE", "Title words"), *fields)
    return assemble(inp, tags, _ones(inp), rules=True)


def _family_names(got):
    return [a.family for a in got.byline.authors]


def test_keys_run_through_an_affiliation_block_read_as_one():
    # The model tagged one affiliation and left the keys inside the block.
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morna, Omar Tessb, Ines Quilc"),
        ("text", "a Univ A, Norland bDept B, Norland c College C, Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morna"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tessb"),
        ("GIVEN", "Ines"),
        ("FAMILY", "Quilc"),
        ("AFFILIATION", "Univ A, Norland"),
    )
    assert _family_names(got) == ["Morn", "Tess", "Quil"]


def test_a_key_chain_may_skip_a_damaged_key_and_still_counts_it():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morna, Omar Tessb, Ines Quilc"),
        ("text", "a Univ A, Nb Dept B, Norland c College C, Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morna"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tessb"),
        ("GIVEN", "Ines"),
        ("FAMILY", "Quilc"),
        ("AFFILIATION", "Univ A"),
    )
    assert _family_names(got) == ["Morn", "Tess", "Quil"]


def test_keys_glued_to_a_word_with_an_accent_are_keys():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morna, Omar Tessb"),
        ("text", "aUniversité de Norland"),
        ("text", "bÉcole de Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morna"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tessb"),
        ("AFFILIATION", "de Norland"),
    )
    assert _family_names(got) == ["Morn", "Tess"]


def test_a_mark_glued_to_an_affiliation_keys_it_by_its_letter():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morna"),
        ("text", "aUniversità di Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morna"),
        ("AFF_MARK", "aUniversità"),
        ("AFFILIATION", "di Norland"),
    )
    assert got.byline.authors[0].family == "Morn"
    assert got.byline.authors[0].affiliation == "Università di Norland"
    assert "affiliation_mark_unresolved" not in got.problems


def test_a_letter_key_that_stands_apart_keys_the_address_behind_it():
    # The "b" ends its line, and the model read it as a part of the address on the next one.
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morna, Omar Tessb, Ines Quilc"),
        ("text", "aUniv A, Norland; b Faculty B, Norland; cCollege C, Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morna"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tessb"),
        ("GIVEN", "Ines"),
        ("FAMILY", "Quilc"),
        ("AFF_MARK", "aUniv"),
        ("AFFILIATION", "A, Norland"),
        ("AFFILIATION", "b Faculty B, Norland"),
        ("AFF_MARK", "cCollege"),
        ("AFFILIATION", "C, Norland"),
    )
    assert [(a.family, a.affiliation) for a in got.byline.authors] == [
        ("Morn", "Univ A, Norland"),
        ("Tess", "Faculty B, Norland"),
        ("Quil", "College C, Norland"),
    ]


def test_a_letter_no_author_carries_stays_a_part_of_the_address():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morn"),
        ("text", "e Ventures Lab, Norland"),
    )
    got = _with_rules(
        inp, ("GIVEN", "Lena"), ("FAMILY", "Morn"), ("AFFILIATION", "e Ventures Lab, Norland")
    )
    assert got.byline.authors[0].affiliation == "e Ventures Lab, Norland"


def test_a_key_line_opens_after_a_footnote_symbol():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morna*, Omar Tessb"),
        ("footnote", " a Department of Forestry, Norland University"),
        ("footnote", "b Naval Command, Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morna"),
        ("AUTHOR_MARK", "*"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tessb"),
        ("AFFILIATION", "Naval Command, Norland"),
    )
    assert _family_names(got) == ["Morn", "Tess"]


@pytest.mark.parametrize(("mark", "family"), [("*", "Morn"), ("1", "Morna")])
def test_a_symbol_leaves_a_glued_key_but_a_digit_shows_how_the_paper_keys(mark, family):
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", f"Lena Morna {mark}"),
        ("text", "a Univ A"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morna"),
        ("AUTHOR_MARK", mark),
        ("AFFILIATION", "Univ A"),
    )
    assert _family_names(got) == [family]


@pytest.mark.parametrize(
    ("byline", "family"),
    [
        # The key is printed apart, so the "a" is the name's own.
        ("Lena Silva a, Omar Tess b", "Silva"),
        ("Lena Silva, a, Omar Tess, b", "Silva"),
        ("Lena Silva ᵇ, Omar Tess b", "Silva"),
        # A run of marks after a space holds the author's letter keys.
        ("Lena Silva *,b, Omar Tess b", "Silva"),
        # A symbol alone after the space says nothing about a letter.
        ("Lena Morna *, Omar Tess b", "Morn"),
        # A higher letter after the comma is the rest of a list with its first glued on.
        ("Lena Morna, b, Omar Tess", "Morn"),
    ],
)
def test_keys_printed_after_a_name_decide_whether_its_last_letter_is_a_key(byline, family):
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", byline),
        ("text", "a Univ A"),
        ("text", "b Univ B"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", byline.split()[1].rstrip(",")),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tess"),
        ("AFFILIATION", "Univ A"),
        ("AFFILIATION", "Univ B"),
    )
    assert _family_names(got)[0] == family


def test_a_lower_letter_comes_off_a_run_only_if_the_byline_has_not_shown_it():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Moreab, Omar Moreirab, Ines Fordd, Kim Holtsonh"),
        ("text", "a Univ A"),
        ("text", "b Univ B"),
        ("text", "c Univ C"),
        ("text", "d Univ D"),
        ("text", "e Univ E"),
        ("text", "f Univ F"),
        ("text", "g Univ G"),
        ("text", "h Univ H"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Moreab"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Moreirab"),
        ("GIVEN", "Ines"),
        ("FAMILY", "Fordd"),
        ("GIVEN", "Kim"),
        ("FAMILY", "Holtsonh"),
        ("AFF_MARK", "a"),
        ("AFFILIATION", "Univ A"),
        ("AFF_MARK", "b"),
        ("AFFILIATION", "Univ B"),
        ("AFF_MARK", "c"),
        ("AFFILIATION", "Univ C"),
        ("AFF_MARK", "d"),
        ("AFFILIATION", "Univ D"),
        ("AFF_MARK", "e"),
        ("AFFILIATION", "Univ E"),
        ("AFF_MARK", "f"),
        ("AFFILIATION", "Univ F"),
        ("AFF_MARK", "g"),
        ("AFFILIATION", "Univ G"),
        ("AFF_MARK", "h"),
        ("AFFILIATION", "Univ H"),
    )
    # "Moreab" opens the byline, so its "a" has to be a key. By "Moreirab" the "a"
    # has been shown, so it stays; "Holtsonh" keeps its "d" after "Fordd" showed it.
    assert _family_names(got) == ["More", "Moreira", "Ford", "Holtson"]


def test_a_byline_with_a_bare_key_shows_that_key_for_later_runs():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morna, d, Kim Holtsonh"),
        (
            "text",
            "a Univ A, Norland b Univ B c Univ C d Univ D e Univ E f Univ F g Univ G h Univ H",
        ),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morna"),
        ("GIVEN", "Kim"),
        ("FAMILY", "Holtsonh"),
        ("AFFILIATION", "Univ A, Norland"),
    )
    assert _family_names(got) == ["Morn", "Holtson"]


def test_a_capital_key_the_byline_prints_alone_splits_only_after_a_small_letter():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Cora Venn, A Ivo TessA and Ana COSTAA"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Cora"),
        ("FAMILY", "Venn"),
        ("GIVEN", "Ivo"),
        ("FAMILY", "TessA"),
        ("GIVEN", "Ana"),
        ("FAMILY", "COSTAA"),
    )
    assert _family_names(got) == ["Venn", "Tess", "COSTAA"]


def test_letters_in_prose_are_no_key_chain():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Silva, Omar Bacab"),
        ("text", "a Bayesian view and b Spline view of the same data"),
        ("text", "Univ A"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Bacab"),
        ("AFFILIATION", "Univ A"),
    )
    assert _family_names(got) == ["Silva", "Bacab"]


def test_a_letter_no_line_keys_stays_on_the_name():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Silva, Omar Bacab"),
        ("text", "a Univ A"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Silva"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Bacab"),
        ("AFFILIATION", "Univ A"),
    )
    # One keyed line is no chain, so "b" keys nothing here.
    assert _family_names(got)[1] == "Bacab"


def test_an_all_capitals_name_keeps_a_final_numeral_key_of_one():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "RITA LIMAII, JOSE GANDHI"),
        ("text", "I Univ A"),
        ("text", "II Univ B"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "RITA"),
        ("FAMILY", "LIMAII"),
        ("GIVEN", "JOSE"),
        ("FAMILY", "GANDHI"),
        ("AFF_MARK", "I"),
        ("AFFILIATION", "Univ A"),
        ("AFF_MARK", "II"),
        ("AFFILIATION", "Univ B"),
    )
    assert _family_names(got) == ["LIMA", "GANDHI"]


def test_a_loose_email_goes_to_the_longer_of_two_names_it_holds():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Berg, Omar Steinberg"),
        ("text", "Univ A"),
        ("text", "Contact: omsteinberg@example.org"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Berg"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Steinberg"),
        ("AFFILIATION", "Univ A"),
        ("EMAIL", "omsteinberg@example.org"),
    )
    assert [a.email for a in got.byline.authors] == [None, "omsteinberg@example.org"]


def test_the_second_email_of_an_author_is_not_a_shorter_name_s():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Bohai Lin, Suwlin Tang"),
        ("text", "Univ A"),
        ("text", "* Correspondence: tang@inst.example; tang.suwlin@example.org"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Bohai"),
        ("FAMILY", "Lin"),
        ("GIVEN", "Suwlin"),
        ("FAMILY", "Tang"),
        ("AFFILIATION", "Univ A"),
        ("EMAIL", "tang@inst.example"),
        ("EMAIL", "tang.suwlin@example.org"),
    )
    assert [a.email for a in got.byline.authors] == [None, "tang@inst.example"]


def _title_reasons(title_region: str, title: str) -> list[str]:
    inp = tagger_input(("doc_title", title_region), ("text", "Ana Lima"))
    tags = label(inp, ("TITLE", title), ("GIVEN", "Ana"), ("FAMILY", "Lima"))
    got = assemble(inp, tags, [1.0] * len(tags))
    return [p for p in got.problems if p not in ("no_abstract", "short_abstract")]


def test_titles_a_text_layer_garbled_go_to_the_llm():
    glued = "Predictors of Social AnxietyinCollegeStudents"
    assert _title_reasons(glued, glued) == ["glued_title_words"]
    doubled = "Tools for Role-modeling and Teaching Critical Thinking modeling and Teaching Critical Thinking"
    assert _title_reasons(doubled, doubled) == ["repeated_title_words"]
    # A drop-capped first word left out of the title span.
    assert _title_reasons("Wine Tasting in the Lab", "Tasting in the Lab") == [
        "untagged_title_edge"
    ]
    # Case changes in names and acronyms are no glued words, and a rubric
    # left out of the title is no dropped word.
    for plain in ("McDonald Farms and CoViD-19", "A ConvNeXt-ViT for the Long Run"):
        assert _title_reasons(plain, plain) == []
    assert _title_reasons("Original Article Tasting in the Lab", "Tasting in the Lab") == []
    assert _title_reasons("ARTICLE Tasting in the Lab", "Tasting in the Lab") == []


def test_a_drop_cap_in_a_region_of_its_own_is_part_of_the_title():
    for lead, title in (("Wine", "Tasting in the Lab"), ("W", "ine Tasting in the Lab")):
        inp = tagger_input(("doc_title", lead), ("doc_title", title), ("text", "Ana Lima"))
        tags = label(inp, ("TITLE", title), ("GIVEN", "Ana"), ("FAMILY", "Lima"))
        assert "untagged_title_edge" in assemble(inp, tags, [1.0] * len(tags)).problems


def test_a_lone_furniture_word_before_the_title_is_a_cut_first_word():
    inp = tagger_input(("doc_title", "Wine Quality and Type Prediction"), ("text", "Ana Lima"))
    tags = label(
        inp,
        ("FURNITURE", "Wine"),
        ("TITLE", "Quality and Type Prediction"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Lima"),
    )
    assert "untagged_title_edge" in assemble(inp, tags, [1.0] * len(tags)).problems
    inp = tagger_input(("doc_title", "Original Article Quality and Type"), ("text", "Ana Lima"))
    tags = label(
        inp,
        ("FURNITURE", "Original Article"),
        ("TITLE", "Quality and Type"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Lima"),
    )
    assert "untagged_title_edge" not in assemble(inp, tags, [1.0] * len(tags)).problems
    inp = tagger_input(("header", "Cell"), ("doc_title", "Quality and Type"), ("text", "Ana Lima"))
    tags = label(
        inp,
        ("FURNITURE", "Cell"),
        ("TITLE", "Quality and Type"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Lima"),
    )
    assert "untagged_title_edge" not in assemble(inp, tags, [1.0] * len(tags)).problems


def test_parallel_keyword_lists_keep_the_first_printed():
    inp = tagger_input(
        ("doc_title", "Título en español"),
        ("text", "Ana Ruiz"),
        ("text", "Palabras clave: mano; familia"),
        ("text", "Keywords: hand; family"),
    )
    tags = label(
        inp,
        ("TITLE", "Título en español"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Ruiz"),
        ("KEYWORD", "mano"),
        ("KEYWORD", "familia"),
        ("KEYWORD", "hand"),
        ("KEYWORD", "family"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert got.title_keywords.keywords == ["mano", "familia"]


@pytest.mark.parametrize(
    ("rules", "keywords"),
    [
        (
            True,
            [
                "grade point average (GPA)",
                "Zimbabwe (code: Q1, Q2)",
                "model (A (B))",
                "pain",
            ],
        ),
        (
            False,
            ["grade point average (GPA", "Zimbabwe (code: Q1, Q2", "model (A (B", "pain"],
        ),
    ],
)
def test_a_keyword_is_closed_over_the_parenthesis_the_tagger_left_outside(rules, keywords):
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ana Lima"),
        (
            "text",
            "Keywords: grade point average (GPA); Zimbabwe (code: Q1, Q2); model (A (B)); pain",
        ),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Lima"),
        ("KEYWORD", "grade point average (GPA"),
        ("KEYWORD", "Zimbabwe (code: Q1, Q2"),
        ("KEYWORD", "model (A (B"),
        ("KEYWORD", "pain"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=rules)
    assert got.title_keywords.keywords == keywords


def test_a_keyword_is_not_closed_over_a_parenthesis_that_is_not_directly_after_it():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ana Lima"),
        ("text", "Keywords: stress (acute pain); cell (s"),
        ("text", ") note"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Lima"),
        ("KEYWORD", "stress (acute"),
        ("KEYWORD", "cell (s"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    # A word, or another region, lies between the span and the ")".
    assert got.title_keywords.keywords == ["stress (acute", "cell (s"]


def test_a_one_name_author_in_a_given_first_byline_keeps_alone():
    inp = tagger_input(
        ("doc_title", "Pengaruh pembelajaran daring"),
        ("text", "Suprihatin, Siti Nuraini Purnamawati, Budi Santoso"),
    )
    tags = label(
        inp,
        ("TITLE", "Pengaruh pembelajaran daring"),
        ("FAMILY", "Suprihatin"),
        ("GIVEN", "Siti Nuraini"),
        ("FAMILY", "Purnamawati"),
        ("GIVEN", "Budi"),
        ("FAMILY", "Santoso"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    names = [(a.given, a.family) for a in got.byline.authors]
    assert names == [("", "Suprihatin"), ("Siti Nuraini", "Purnamawati"), ("Budi", "Santoso")]


def test_a_family_first_byline_still_pairs_initials():
    inp = tagger_input(("doc_title", "A title"), ("text", "Smith J, Jones M"))
    tags = label(
        inp,
        ("TITLE", "A title"),
        ("FAMILY", "Smith"),
        ("GIVEN", "J"),
        ("FAMILY", "Jones"),
        ("GIVEN", "M"),
    )
    got = assemble(inp, tags, [1.0] * len(tags))
    assert [(a.family, a.given) for a in got.byline.authors] == [("Smith", "J"), ("Jones", "M")]


def _keyed_page(title_row, byline, *rows, spans):
    inp = tagger_input(title_row, ("text", byline), *rows)
    return inp, label(inp, *spans)


_VEGA_MALLEN = [("GIVEN", "Juan"), ("FAMILY", "Vegaa"), ("GIVEN", "Ana"), ("FAMILY", "Mallenb")]


def test_a_title_word_with_a_letter_and_a_capital_keys_no_affiliation():
    inp, tags = _keyed_page(
        ("doc_title", "Effects of eHealth on Depression in Adults"),
        "Anna Moore, Ben Clarke",
        spans=[
            ("TITLE", "Effects of eHealth on Depression in Adults"),
            ("GIVEN", "Anna"),
            ("FAMILY", "Moore"),
            ("GIVEN", "Ben"),
            ("FAMILY", "Clarke"),
        ],
    )
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert [a.family for a in got.byline.authors] == ["Moore", "Clarke"]


def test_a_running_head_with_a_letter_and_a_capital_keys_no_affiliation():
    inp = tagger_input(
        ("header", "eLife 2020;9:e12345"),
        ("doc_title", "Prevalence of handedness"),
        ("text", "Anna Moore, Ben Clarke"),
    )
    tags = label(
        inp,
        ("TITLE", "Prevalence of handedness"),
        ("GIVEN", "Anna"),
        ("FAMILY", "Moore"),
        ("GIVEN", "Ben"),
        ("FAMILY", "Clarke"),
    )
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert [a.family for a in got.byline.authors] == ["Moore", "Clarke"]


def test_a_title_word_beside_a_marked_author_leaves_the_next_name_whole():
    inp = tagger_input(
        ("doc_title", "Reading an eBook in Class"),
        ("text", "Anna Moore1 and Lee Blake"),
        ("text", "1 University of Twente"),
    )
    tags = label(
        inp,
        ("TITLE", "Reading an eBook in Class"),
        ("GIVEN", "Anna"),
        ("FAMILY", "Moore"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Lee"),
        ("FAMILY", "Blake"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "University of Twente"),
    )
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert [a.family for a in got.byline.authors] == ["Moore", "Blake"]
    assert "affiliation_mark_unresolved" not in got.problems


def test_a_word_inside_an_affiliation_keys_no_affiliation():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Anna Moore, Ben Clarke"),
        ("footnote", "1 Centre for eHealth Research, University of Twente"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Anna"),
        ("FAMILY", "Moore"),
        ("GIVEN", "Ben"),
        ("FAMILY", "Clarke"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "Centre for eHealth Research, University of Twente"),
    )
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert [a.family for a in got.byline.authors] == ["Moore", "Clarke"]


def test_a_key_glued_to_one_line_that_reads_as_an_affiliation_unglues_names():
    inp, tags = _keyed_page(
        ("doc_title", "Title words"),
        "Juan Vegaa, Ana Mallen",
        ("text", "aDepartment of Physics, Univ A"),
        spans=[
            ("TITLE", "Title words"),
            ("GIVEN", "Juan"),
            ("FAMILY", "Vegaa"),
            ("GIVEN", "Ana"),
            ("FAMILY", "Mallen"),
        ],
    )
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert [a.family for a in got.byline.authors] == ["Vega", "Mallen"]


def test_a_key_glued_to_the_head_of_an_affiliation_after_a_name_unglues_names():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Juan Vegaa aDepartment of Physics, Univ A"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Juan"),
        ("FAMILY", "Vegaa"),
    )
    got = assemble(inp, tags, _ones(inp), rules=True)
    # The word is untagged, just after the name, and the line goes on as an institution.
    assert [a.family for a in got.byline.authors] == ["Vega"]


def test_two_keyed_lines_with_distinct_letters_key_names_whatever_they_say():
    inp, tags = _keyed_page(
        ("doc_title", "Title words"),
        "Juan Vegaa, Ana Mallenb",
        ("text", "aAdvanced Modeling Group"),
        ("text", "bQuantum Systems Team"),
        spans=[("TITLE", "Title words"), *_VEGA_MALLEN],
    )
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert [a.family for a in got.byline.authors] == ["Vega", "Mallen"]


def test_one_keyed_line_that_names_no_institution_keys_nothing():
    inp, tags = _keyed_page(
        ("doc_title", "Title words"),
        "Juan Vegaa, Ana Mallenb",
        ("text", "aAdvanced Modeling Group"),
        spans=[("TITLE", "Title words"), *_VEGA_MALLEN],
    )
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert [a.family for a in got.byline.authors] == ["Vegaa", "Mallenb"]


_BYLINE = [("GIVEN", "Anna"), ("FAMILY", "Smith")]


def _untagged(*rows, spans=()):
    """The institution text read from the print, with the byline "Anna Smith" tagged."""
    inp = tagger_input(("doc_title", "Prevalence of handedness"), *rows)
    tags = label(inp, ("TITLE", "Prevalence of handedness"), *spans)
    return assemble(inp, tags, _ones(inp), rules=True).untagged_affiliations


@pytest.mark.parametrize(
    "line",
    [
        "Journal of Medical Internet Research",
        "Academy of Management Journal",
        "BMC Medical Education (2020) 20:123",
        "Downloaded from https://academic.oup.com by University of Liverpool on 3 March 2020",
        "Access provided by University of Michigan Library",
        "Funded by the National Science Foundation grant 12345",
        "Supported by the Wellcome Trust Foundation",
        "2020 Elsevier Ltd. All rights reserved.",
        "Wiley Periodicals, Inc.",
        "Send reprint requests to Jane Doe, Department of Psychology, Yale",
        "Jane Doe is a professor at the University of Michigan.",
        "Cite this article as: Smith A. Medical care in Spain. Hosp Med 2020.",
        "123 Hospital Road, Springfield, IL 62704, USA",
    ],
)
def test_a_line_that_is_no_affiliation_is_not_read_as_one(line):
    rows = [("text", "Anna Smith"), ("text", line), ("abstract", "Abstract")]
    assert _untagged(*rows, spans=[*_BYLINE]) == []


@pytest.mark.parametrize(
    "line",
    ["Department of Psychology, Yale University", "Professor of Medical Education, Univ of Oslo"],
)
def test_a_line_that_names_an_institution_is_read(line):
    rows = [("text", "Anna Smith"), ("text", line), ("abstract", "Abstract")]
    assert _untagged(*rows, spans=[*_BYLINE]) == [line]


@pytest.mark.parametrize(
    "run",
    [
        "Professor of Medical Education",
        "and the Medical Research Council Trial Group",
        "A Study of Medical Students in Spain",
        "Received 3 March from the College of Medicine",
    ],
)
def test_a_run_after_a_name_that_is_no_affiliation_is_not_read_as_one(run):
    rows = [("text", f"Anna Smith {run}"), ("abstract", "Abstract")]
    assert _untagged(*rows, spans=[*_BYLINE]) == []


def test_a_run_after_a_name_that_names_an_institution_is_read():
    rows = [("text", "Anna Smith University of Michigan"), ("abstract", "Abstract")]
    assert _untagged(*rows, spans=[*_BYLINE]) == ["University of Michigan"]


def test_text_after_the_first_heading_of_the_body_is_not_read():
    rows = [
        ("text", "Anna Smith"),
        ("paragraph_title", "1. Introduction"),
        ("text", "University of Michigan Medical School"),
    ]
    assert _untagged(*rows, spans=[*_BYLINE]) == []
    # The same text before any heading is read.
    rows = [("text", "Anna Smith"), ("text", "University of Michigan Medical School")]
    assert _untagged(*rows, spans=[*_BYLINE]) == ["University of Michigan Medical School"]


def test_a_sentence_of_the_paper_is_not_read_when_no_abstract_was_tagged():
    rows = [
        ("text", "Anna Smith"),
        ("text", "We recruited students at the University of Michigan and a medical school."),
    ]
    assert _untagged(*rows, spans=[*_BYLINE]) == []


def test_affiliations_on_the_second_page_after_a_cover_sheet_are_read():
    pages = regions(("doc_title", "Prevalence of handedness"), ("text", "Cover sheet"), page=0)
    pages += regions(
        ("text", "Anna Smith"), ("text", "Department of Psychology, Yale University"), page=1
    )
    inp = build_tagger_input(pages)
    tags = label(inp, ("TITLE", "Prevalence of handedness"), *_BYLINE)
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert got.untagged_affiliations == ["Department of Psychology, Yale University"]


def test_a_run_of_keys_leaves_a_family_name_four_letters():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Ali Sarab, Juan Riosab"),
        ("text", "a Univ A"),
        ("text", "b Univ B"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Ali"),
        ("FAMILY", "Sarab"),
        ("GIVEN", "Juan"),
        ("FAMILY", "Riosab"),
        ("AFF_MARK", "a"),
        ("AFFILIATION", "Univ A"),
        ("AFF_MARK", "b"),
        ("AFFILIATION", "Univ B"),
    )
    got = assemble(inp, tags, _ones(inp), rules=True)
    rows = [(a.family, a.affiliation) for a in got.byline.authors]
    # "Sarab" would be "Sar" keyed "a" and "b"; only the "b" goes, as for a single key.
    assert rows == [("Sara", "Univ B"), ("Rios", "Univ A; Univ B")]


def _names(inp, tags, *, rules=True):
    got = assemble(inp, tags, [1.0] * len(tags), rules=rules)
    return [(a.given, a.family) for a in got.byline.authors]


def test_rules_read_the_rest_of_a_name_and_a_last_author_from_print():
    inp = tagger_input(
        ("doc_title", "A title here"),
        (
            "text",
            "Keri A. Pekaar, Marise Ph. Born, and Dimitri van der Linden "
            "Online First Publication, October 4",
        ),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Keri A."),
        ("FAMILY", "Pekaar"),
        ("GIVEN", "Marise Ph."),
    )
    assert _names(inp, tags, rules=False) == [("Keri A.", "Pekaar"), ("Marise Ph.", "")]
    assert _names(inp, tags) == [
        ("Keri A.", "Pekaar"),
        ("Marise Ph.", "Born"),
        ("Dimitri", "van der Linden"),
    ]


def test_rules_read_given_names_before_a_family_name_over_tight_hyphens():
    inp = tagger_input(
        ("doc_title", "A title here"),
        ("text", "Haangik Park1, Myeong\u2010Ha Hwang1, Prof. Mark Shrime2"),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Haangik"),
        ("FAMILY", "Park"),
        ("FAMILY", "Hwang"),
        ("FAMILY", "Shrime"),
    )
    assert _names(inp, tags) == [
        ("Haangik", "Park"),
        ("Myeong\u2010Ha", "Hwang"),
        ("Mark", "Shrime"),
    ]


def test_rules_stop_a_surname_at_an_institution():
    inp = tagger_input(
        ("doc_title", "A title here"),
        ("text", "Nguyen Van Hiep Thu Dau Mot University, Vietnam"),
        ("text", "Maria Department of Physics"),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Nguyen Van"),
        ("GIVEN", "Maria"),
    )
    assert _names(inp, tags) == [("Nguyen Van", "Hiep"), ("Maria", "")]


def test_rules_keep_an_all_capitals_title_out_of_a_given_name():
    inp = tagger_input(
        ("doc_title", "A title here"),
        ("text", "LONELINESS Yeon Ji Ryou, Natasha Peterson"),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("FAMILY", "Ryou"),
        ("GIVEN", "Natasha"),
        ("FAMILY", "Peterson"),
    )
    assert _names(inp, tags) == [("Yeon Ji", "Ryou"), ("Natasha", "Peterson")]


def test_rules_read_a_whole_name_skipped_between_two_authors():
    inp = tagger_input(
        ("doc_title", "A title here"),
        ("text", "Ibrahima DIALLO, MD"),
        ("text", "Fatoumata B. Y BAH, MD"),
        ("text", "Alhassane CONDE, MD"),
        ("text", "Etienne MILLIMOUNOU"),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Ibrahima"),
        ("FAMILY", "DIALLO"),
        ("GIVEN", "Fatoumata B. Y"),
        ("GIVEN", "Etienne"),
        ("FAMILY", "MILLIMOUNOU"),
    )
    assert _names(inp, tags) == [
        ("Ibrahima", "DIALLO"),
        ("Fatoumata B. Y", "BAH"),
        ("Alhassane", "CONDE"),
        ("Etienne", "MILLIMOUNOU"),
    ]


def test_rules_read_no_name_out_of_an_affiliation_or_prose_between_authors():
    for between in ("Stanford Medical School", "is a student at Erasmus"):
        inp = tagger_input(
            ("doc_title", "A title here"),
            ("text", f"Esther Kuis {between} Anne Goossensen"),
        )
        tags = label(
            inp,
            ("TITLE", "A title here"),
            ("GIVEN", "Esther"),
            ("FAMILY", "Kuis"),
            ("GIVEN", "Anne"),
            ("FAMILY", "Goossensen"),
        )
        assert _names(inp, tags) == [("Esther", "Kuis"), ("Anne", "Goossensen")]


def test_rules_read_a_byline_under_the_title_tagged_as_furniture():
    inp = tagger_input(
        ("doc_title", "A title here"),
        ("text", "CHANGZHENG QU, ZHIZHANG WANG, AND WEIFENG WO"),
        ("abstract", "Abstract. In this paper we study a flow."),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("FURNITURE", "CHANGZHENG QU, ZHIZHANG WANG, AND WEIFENG WO"),
    )
    assert _names(inp, tags, rules=False) == []
    assert _names(inp, tags) == [
        ("CHANGZHENG", "QU"),
        ("ZHIZHANG", "WANG"),
        ("WEIFENG", "WO"),
    ]


def test_rules_read_no_byline_from_one_label_or_a_sentence_under_the_title():
    for under in ("Research Article", "We study a flow, and the results follow"):
        inp = tagger_input(("doc_title", "A title here"), ("text", under))
        tags = label(inp, ("TITLE", "A title here"))
        assert _names(inp, tags) == []


def test_rules_cut_titles_and_list_words_from_a_name_part():
    inp = tagger_input(
        ("doc_title", "A title here"),
        ("text", "Olukunle, O. F.* and Sanusi, A. I."),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("FAMILY", "Olukunle"),
        ("GIVEN", "O. F.* and"),
        ("FAMILY", "Sanusi"),
        ("GIVEN", "A. I."),
    )
    assert _names(inp, tags) == [("O. F.", "Olukunle"), ("A. I.", "Sanusi")]
    inp = tagger_input(("doc_title", "A title here"), ("text", "Dr. Sania Bashir"))
    tags = label(inp, ("TITLE", "A title here"), ("GIVEN", "Dr. Sania"), ("FAMILY", "Bashir"))
    assert _names(inp, tags) == [("Sania", "Bashir")]


def test_rules_read_no_name_out_of_a_membership_between_authors():
    inp = tagger_input(
        ("doc_title", "A title here"),
        ("text", "GUOYING ZHAO Fellow IEEE XIAOBAI LI Senior Member IEEE YANTE WU"),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "GUOYING"),
        ("FAMILY", "ZHAO"),
        ("GIVEN", "XIAOBAI"),
        ("FAMILY", "LI"),
        ("GIVEN", "YANTE"),
        ("FAMILY", "WU"),
    )
    assert _names(inp, tags) == [("GUOYING", "ZHAO"), ("XIAOBAI", "LI"), ("YANTE", "WU")]


def test_rules_read_no_name_out_of_a_degree_and_cut_it_from_a_family_name():
    inp = tagger_input(
        ("doc_title", "A title here"),
        ("text", "Carol Hughes Helen French PG Dip Therapeutic Counselling Wayne Hawkins"),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Carol"),
        ("FAMILY", "Hughes"),
        ("GIVEN", "Helen"),
        ("FAMILY", "French PG"),
        ("GIVEN", "Wayne"),
        ("FAMILY", "Hawkins"),
    )
    assert _names(inp, tags) == [("Carol", "Hughes"), ("Helen", "French"), ("Wayne", "Hawkins")]


def test_rules_keep_a_family_name_that_reads_as_a_title_or_a_credential():
    inp = tagger_input(
        ("doc_title", "A title here"),
        ("text", "Jennifer Senior, Anna Miss, Dip Das"),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Jennifer"),
        ("FAMILY", "Senior"),
        ("GIVEN", "Anna"),
        ("FAMILY", "Miss"),
        ("GIVEN", "Dip"),
        ("FAMILY", "Das"),
    )
    assert _names(inp, tags) == [("Jennifer", "Senior"), ("Anna", "Miss"), ("Dip", "Das")]


def test_rules_stop_at_labels_and_at_the_region_after_a_connective():
    inp = tagger_input(
        ("doc_title", "A title here"),
        ("text", "Mary Jones, Tom Hardy and"),
        ("text", "Open Access"),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Mary"),
        ("FAMILY", "Jones"),
        ("GIVEN", "Tom"),
        ("FAMILY", "Hardy"),
    )
    assert _names(inp, tags) == [("Mary", "Jones"), ("Tom", "Hardy")]

    inp = tagger_input(
        ("doc_title", "A title here"),
        ("text", "Mary Jones, Tom Hardy and Received January 2020"),
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Mary"),
        ("FAMILY", "Jones"),
        ("GIVEN", "Tom"),
        ("FAMILY", "Hardy"),
    )
    assert _names(inp, tags) == [("Mary", "Jones"), ("Tom", "Hardy")]


def test_rules_read_no_byline_from_labels_under_the_title():
    inp = tagger_input(("doc_title", "A title here"), ("text", "Open Access, Peer Reviewed"))
    tags = label(inp, ("TITLE", "A title here"))
    assert _names(inp, tags) == []


def test_rules_leave_an_initial_tagged_as_something_else_where_it_is():
    inp = tagger_input(("doc_title", "A title here"), ("text", "Tom Smith A. Jones"))
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Tom"),
        ("FAMILY", "Smith"),
        ("AUTHOR_MARK", "A"),
        ("FAMILY", "Jones"),
    )
    got = _names(inp, tags)
    assert ("Tom", "Smith") in got
    assert all("A" not in given.split() for given, _family in got)


def test_rules_complete_no_publisher_name():
    inp = tagger_input(("doc_title", "A title here"), ("text", "Mary Jones, Reed Elsevier"))
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Mary"),
        ("FAMILY", "Jones"),
        ("FAMILY", "Elsevier"),
    )
    assert _names(inp, tags) == [("Mary", "Jones")]


def test_rules_read_a_whole_name_between_authors_past_their_marks():
    inp = tagger_input(
        ("doc_title", "A title here"), ("text", "Mary Jones 1 , Li Wei 2 , Tom Hardy 3")
    )
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Mary"),
        ("FAMILY", "Jones"),
        ("AUTHOR_MARK", "1"),
        ("AUTHOR_MARK", "2"),
        ("GIVEN", "Tom"),
        ("FAMILY", "Hardy"),
        ("AUTHOR_MARK", "3"),
    )
    assert _names(inp, tags) == [("Mary", "Jones"), ("Li", "Wei"), ("Tom", "Hardy")]


def test_rules_join_a_name_part_tagged_in_two():
    inp = tagger_input(("doc_title", "A title here"), ("text", "Alberto Lombo Montañés"))
    tags = label(
        inp,
        ("TITLE", "A title here"),
        ("GIVEN", "Alberto"),
        ("FAMILY", "Lombo"),
        ("FAMILY", "Montañés"),
    )
    assert _names(inp, tags, rules=False) == [("Alberto", "Lombo"), ("", "Montañés")]
    assert _names(inp, tags) == [("Alberto", "Lombo Montañés")]


# ── Affiliation keys the tagger read past ─────────────────────────────────


def _linked(got):
    return [(a.family, a.affiliation) for a in got.byline.authors]


def test_keys_in_front_of_affiliations_link_them_when_left_untagged():
    """Elsevier style: the authors' keys are tagged, and of the affiliation
    lines only "b" has its key tagged. "a" and "c" were exported with no author."""
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morn a,b,∗, Omar Tess b,c"),
        ("text", "a Department of Forestry, Norland University"),
        ("text", "b Naval Command, Norland"),
        ("text", "c Institute of Tides, Southport"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "a,b,∗"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tess"),
        ("AUTHOR_MARK", "b,c"),
        ("AFFILIATION", "Department of Forestry, Norland University"),
        ("AFF_MARK", "b"),
        ("AFFILIATION", "Naval Command, Norland"),
        ("AFFILIATION", "Institute of Tides, Southport"),
    )
    assert _linked(got) == [
        ("Morn", "Department of Forestry, Norland University; Naval Command, Norland"),
        ("Tess", "Naval Command, Norland; Institute of Tides, Southport"),
    ]
    assert got.unattached_affiliations == []
    assert "affiliation_mark_unresolved" not in got.problems


def test_keys_after_a_name_are_read_when_no_key_was_tagged():
    """Names and affiliations tagged, no key anywhere: "Morna,b,c" is "Morn"
    keyed a, b and c. The affiliations were all exported with no author."""
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morna,b,c and Omar Tessa,d,∗"),
        ("text", "a Department of Forestry, Norland University"),
        ("text", "b Naval Command, Norland"),
        ("text", "c Institute of Tides, Southport"),
        ("text", "d School of Maps, Norland University"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morna"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tessa"),
        ("AFFILIATION", "Department of Forestry, Norland University"),
        ("AFFILIATION", "Naval Command, Norland"),
        ("AFFILIATION", "Institute of Tides, Southport"),
        ("AFFILIATION", "School of Maps, Norland University"),
    )
    assert _linked(got) == [
        (
            "Morn",
            "Department of Forestry, Norland University; Naval Command, Norland; "
            "Institute of Tides, Southport",
        ),
        ("Tess", "Department of Forestry, Norland University; School of Maps, Norland University"),
    ]
    assert "affiliations_unlinked" not in got.problems


def test_a_key_before_the_next_name_is_read_after_a_comma():
    """ASM style: "Wehr, a Lotte Berth, b, c Pat Bill": the key follows a comma
    and runs into the next name."""
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Matt Wehr , a Lotte Berth , b , c Pat Bill"),
        ("text", "a University of Norland, Institute of Tides"),
        ("text", "b Université de Southport"),
        ("text", "c Naval Command, Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Matt"),
        ("FAMILY", "Wehr"),
        ("GIVEN", "Lotte"),
        ("FAMILY", "Berth"),
        ("GIVEN", "Pat"),
        ("FAMILY", "Bill"),
        ("AFF_MARK", "a"),
        ("AFFILIATION", "University of Norland, Institute of Tides"),
        ("AFF_MARK", "b"),
        ("AFFILIATION", "Université de Southport"),
        ("AFFILIATION", "Naval Command, Norland"),
    )
    assert _linked(got) == [
        ("Wehr", "University of Norland, Institute of Tides"),
        ("Berth", "Université de Southport; Naval Command, Norland"),
        ("Bill", ""),
    ]


def test_a_connective_letter_between_two_names_is_no_key():
    """Czech "a" and Portuguese "e" join two names; alone between them they key nothing."""
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Jana Morn a Omar Tess"),
        ("text", "a Department of Forestry, Norland University"),
        ("text", "b Naval Command, Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Jana"),
        ("FAMILY", "Morn"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tess"),
        ("AFFILIATION", "Department of Forestry, Norland University"),
        ("AFFILIATION", "Naval Command, Norland"),
    )
    assert _linked(got) == [("Morn", ""), ("Tess", "")]
    assert "affiliations_unlinked" in got.problems


def test_degrees_after_a_name_leave_its_keys_unread():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morn BA , b and Omar Tess MSc , a"),
        ("text", "a Department of Forestry, Norland University"),
        ("text", "b Naval Command, Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morn"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tess"),
        ("AFFILIATION", "Department of Forestry, Norland University"),
        ("AFFILIATION", "Naval Command, Norland"),
    )
    assert _linked(got) == [("Morn", ""), ("Tess", "")]


def test_one_keyed_affiliation_still_goes_to_authors_who_show_no_key():
    """With no tagged key, a printed key links only when every author carries
    one. Here one author shows none, so the single affiliation is everyone's,
    as before."""
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morn 1 , ∗ and Omar Tess"),
        ("text", "1 Department of Forestry, Norland University"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tess"),
        ("AFFILIATION", "Department of Forestry, Norland University"),
    )
    assert _linked(got) == [
        ("Morn", "Department of Forestry, Norland University"),
        ("Tess", "Department of Forestry, Norland University"),
    ]


def test_keys_link_the_authors_who_show_one_when_all_affiliations_follow_the_byline():
    """The position of the affiliations says nothing here, and two printed keys do.
    One author without a key had left all of them without an affiliation."""
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morn, MDa, Omar Tess, MBBSb, Ida Roth, Post, Ole Vang, Medical Studentc"),
        ("text", "a Department of Forestry, Norland University"),
        ("text", "b Naval Command, Norland"),
        ("text", "c Institute of Tides, Southport"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morn"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tess"),
        ("GIVEN", "Ida"),
        ("FAMILY", "Roth"),
        ("GIVEN", "Ole"),
        ("FAMILY", "Vang"),
        ("AFFILIATION", "Department of Forestry, Norland University"),
        ("AFFILIATION", "Naval Command, Norland"),
        ("AFFILIATION", "Institute of Tides, Southport"),
    )
    assert _linked(got) == [
        ("Morn", "Department of Forestry, Norland University"),
        ("Tess", "Naval Command, Norland"),
        ("Roth", ""),
        ("Vang", "Institute of Tides, Southport"),
    ]
    assert got.unattached_affiliations == got.untagged_affiliations == []


@pytest.mark.parametrize(
    ("note", "tagged"),
    [
        ("Edited by Ada Kell, West University, Westport; received June 15", "West University"),
        ("Edited by Ada Kell, West University, Westport; received June 15", None),
        ("Reviewed by:\nAda Kell,\nWest University, Westport", "West University"),
        ("Academic Editor: Ada Kell, West University, Westport", None),
    ],
)
def test_the_address_of_an_editor_or_a_reviewer_is_no_affiliation(note, tagged):
    inp = tagger_input(
        ("doc_title", "Title words"), ("text", "Lena Morn and Omar Tess"), ("text", note)
    )
    spans = [("GIVEN", "Lena"), ("FAMILY", "Morn"), ("GIVEN", "Omar"), ("FAMILY", "Tess")]
    got = _with_rules(inp, *spans, *([("AFFILIATION", tagged)] if tagged else []))
    assert _linked(got) == [("Morn", ""), ("Tess", "")]
    assert got.unattached_affiliations == got.untagged_affiliations == []


def test_a_post_without_an_institution_is_no_affiliation():
    inp = tagger_input(("doc_title", "Title words"), ("text", "Lena Morn, Medical Student"))
    got = _with_rules(inp, ("GIVEN", "Lena"), ("FAMILY", "Morn"))
    assert got.untagged_affiliations == []


@pytest.mark.parametrize(
    ("region", "tagged", "journal", "published"),
    [
        (("footer", "WR 2026 Vol. 123 No. 49 e2621"), None, "WR", None),
        (("header", "WEST REVIEW\n2026, VOL. 18, NO. 1, 2769"), None, "WEST REVIEW", None),
        (("text", "WR 2026 Vol. 123 No. 49 e2621"), None, None, None),
        (("header", "Marine Review July–August 2026, Vol. 3"), None, "Marine Review", None),
        (("header", "eWest 2026 Vol. 3"), None, "eWest", None),
        (("header", "December 2026, Vol. 3"), None, None, None),
        (("header", "Kell et al. 2026 Vol. 123"), None, None, None),
        (("header", "West Review (2027) 59:5"), "West Review", "West Review", "2027"),
        (("header", "West Review (2027) 59(2):5-9"), "West Review", "West Review", "2027"),
        (("text", "Moss B. West Review (2019) 59:5"), None, None, None),
        (("header", "Science A d va nce s | Re s e ar ch"), "Science", "Science Advances", None),
        (("header", "Science | Research Article"), "Science", "Science", None),
        (("header", "Science 12 May"), "Science", "Science", None),
    ],
)
def test_rules_read_the_journal_and_its_year_from_the_head_or_foot_of_the_page(
    region, tagged, journal, published
):
    inp = tagger_input(("doc_title", "Title words"), ("text", "Lena Morn"), region)
    got = _with_rules(inp, *([("JOURNAL", tagged)] if tagged else [])).title_keywords
    assert (got.journal, got.published) == (journal, published)


def test_a_tagged_date_outranks_the_year_at_the_head_of_the_page():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("header", "West Review (2027) 59:5"),
        ("text", "Published online: 2026-12-18"),
    )
    got = _with_rules(inp, ("JOURNAL", "West Review"), ("DATE", "2026-12-18"))
    assert got.title_keywords.published == "2026-12-18"


def test_printed_keys_are_not_read_without_the_rules():
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morn a , Omar Tess b"),
        ("text", "a Department of Forestry, Norland University"),
        ("text", "b Naval Command, Norland"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words"),
        ("GIVEN", "Lena"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "a"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tess"),
        ("AUTHOR_MARK", "b"),
        ("AFFILIATION", "Department of Forestry, Norland University"),
        ("AFFILIATION", "Naval Command, Norland"),
    )
    assert _linked(assemble(inp, tags, _ones(inp), rules=False)) == [("Morn", ""), ("Tess", "")]
    assert _linked(assemble(inp, tags, _ones(inp), rules=True)) == [
        ("Morn", "Department of Forestry, Norland University"),
        ("Tess", "Naval Command, Norland"),
    ]


@pytest.mark.parametrize("closer", [".", ")", "−", "–"])
def test_a_key_closed_by_a_mark_links_its_affiliation(closer):
    """ "1. Institute", "1) Institute" and "1−Institute": the mark after the number is
    no part of the key, and the affiliation still follows it directly."""
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morn 1, Omar Tess 2"),
        ("text", f"1{closer} Department of Forestry, Norland University"),
        ("text", f"2{closer} Naval Command, Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tess"),
        ("AUTHOR_MARK", "2"),
        ("AFFILIATION", "Department of Forestry, Norland University"),
        ("AFFILIATION", "Naval Command, Norland"),
    )
    assert _linked(got) == [
        ("Morn", "Department of Forestry, Norland University"),
        ("Tess", "Naval Command, Norland"),
    ]


def test_a_key_after_the_affiliation_before_it_links_the_next_one():
    """Affiliations printed on one line: "a Univ A, Norland b Naval Command"."""
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morn a, Omar Tess b"),
        ("text", "a Department of Forestry, Norland University b Naval Command, Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "a"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tess"),
        ("AUTHOR_MARK", "b"),
        ("AFF_MARK", "a"),
        ("AFFILIATION", "Department of Forestry, Norland University"),
        ("AFFILIATION", "Naval Command, Norland"),
    )
    assert _linked(got) == [
        ("Morn", "Department of Forestry, Norland University"),
        ("Tess", "Naval Command, Norland"),
    ]


def test_a_number_inside_untagged_prose_keys_nothing():
    """ "Received 2 Department ..." : the number follows an untagged word and
    does not open the line, so the affiliation stays unmarked."""
    inp = tagger_input(
        ("doc_title", "Title words"),
        ("text", "Lena Morn 1, Omar Tess 2"),
        ("text", "1 Department of Forestry, Norland University"),
        ("text", "Sent from room 2 Naval Command, Norland"),
    )
    got = _with_rules(
        inp,
        ("GIVEN", "Lena"),
        ("FAMILY", "Morn"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Omar"),
        ("FAMILY", "Tess"),
        ("AUTHOR_MARK", "2"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "Department of Forestry, Norland University"),
        ("AFFILIATION", "Naval Command, Norland"),
    )
    assert _linked(got) == [("Morn", "Department of Forestry, Norland University"), ("Tess", "")]
    assert got.unattached_affiliations == ["Naval Command, Norland"]


def _given_family(got):
    return [(a.given, a.family) for a in got.byline.authors]


def test_a_byline_with_one_whole_name_per_line_reads_one_author_per_line():
    # The tagger sees the region with its line breaks as spaces and cuts the
    # first name short; each printed line is one author.
    inp = tagger_input(
        ("doc_title", "Title words here"),
        ("text", "Nikolai Haahjem Eftedal\nThomas Haarklau Kleppestø"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words here"),
        ("GIVEN", "Nikolai"),
        ("FAMILY", "Haahjem"),
        ("GIVEN", "Eftedal Thomas Haarklau"),
        ("FAMILY", "Kleppestø"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [("Nikolai Haahjem", "Eftedal"), ("Thomas Haarklau", "Kleppestø")]
    # Without rules the tagger's reading stands.
    assert _given_family(assemble(inp, tags, [1.0] * len(tags))) == [
        ("Nikolai", "Haahjem"),
        ("Eftedal Thomas Haarklau", "Kleppestø"),
    ]


def test_the_last_author_on_a_line_takes_the_name_words_left_on_it():
    inp = tagger_input(
        ("doc_title", "Title words here"),
        ("text", "Ann Lee\nSuhaila Saleem Kareem\nCollege of Medicine, Baghdad"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words here"),
        ("GIVEN", "Ann"),
        ("FAMILY", "Lee"),
        ("GIVEN", "Suhaila"),
        ("FAMILY", "Saleem"),
        ("AFFILIATION", "Kareem College of Medicine, Baghdad"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [("Ann", "Lee"), ("Suhaila", "Saleem Kareem")]


def test_an_author_tagged_with_one_part_takes_the_rest_of_its_line():
    inp = tagger_input(
        ("doc_title", "Title words here"),
        ("text", "Imamul Arifin S,Sy.\nAgung Nugraha Nursya’bana"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words here"),
        ("FAMILY", "Imamul"),
        ("GIVEN", "Agung"),
        ("FAMILY", "Nugraha"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [("Imamul", "Arifin"), ("Agung", "Nugraha Nursya’bana")]


def test_parenthetical_nickname_closure_and_backward_absorption():
    inp = tagger_input(
        ("doc_title", "Title words here"),
        ("text", "Zhiying (Bella) Ren and Xiaohan (Hannah) Guo"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words here"),
        ("GIVEN", "Zhiying (Bella"),
        ("FAMILY", "Ren"),
        ("FAMILY", "Guo"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [("Zhiying (Bella)", "Ren"), ("Xiaohan (Hannah)", "Guo")]


def test_generational_suffixes_attach_without_absorbing_job_titles():
    inp = tagger_input(
        ("doc_title", "Title words here"),
        (
            "text",
            "Charles B. Simone II 1, Márcio Tasinafo Júnior 2, "
            "Ada Kell Junior Scientist, Department of Biology",
        ),
    )
    tags = label(
        inp,
        ("TITLE", "Title words here"),
        ("GIVEN", "Charles B."),
        ("FAMILY", "Simone"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Márcio"),
        ("FAMILY", "Tasinafo"),
        ("AUTHOR_MARK", "2"),
        ("GIVEN", "Ada"),
        ("FAMILY", "Kell"),
        ("AFFILIATION", "Department of Biology"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [
        ("Charles B.", "Simone II"),
        ("Márcio", "Tasinafo Júnior"),
        ("Ada", "Kell"),
    ]


def test_names_before_in_region_recovers_leading_authors_but_skips_repeated_byline():
    # Primary byline with untagged leading authors -> recovered.
    inp = tagger_input(
        ("doc_title", "Title words here"),
        ("text", "Lucas Woodley*, Xavier Roberts-Gaal*, Rachel Calcott*, and Fiery Cushman"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words here"),
        ("GIVEN", "Rachel"),
        ("FAMILY", "Calcott"),
        ("GIVEN", "Fiery"),
        ("FAMILY", "Cushman"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [
        ("Lucas", "Woodley"),
        ("Xavier", "Roberts-Gaal"),
        ("Rachel", "Calcott"),
        ("Fiery", "Cushman"),
    ]

    # Secondary/repeated byline with glued affiliation mark -> skipped so no duplicate.
    inp_dup = tagger_input(
        ("text", "Title words Gunnar P. Epping, Jerome R. Busemeyer"),
        ("text", "Highlights page summary text separating cover from title page."),
        ("text", "Gunnar P. Eppinga,1, Jerome R. Busemeyer a,1"),
    )
    tags_dup = label(
        inp_dup,
        ("TITLE", "Title words"),
        ("GIVEN", "Gunnar P."),
        ("FAMILY", "Epping"),
        ("GIVEN", "Jerome R."),
        ("FAMILY", "Busemeyer"),
    )
    # Tag Jerome R. Busemeyer in region 2 too so region 2 mirrors a repeated byline.
    for idx, w in enumerate(inp_dup.words):
        if w.region == 2 and w.text == "Jerome":
            tags_dup[idx] = "B-GIVEN"
            tags_dup[idx + 1] = "I-GIVEN"
            tags_dup[idx + 2] = "I-GIVEN"
            tags_dup[idx + 3] = "B-FAMILY"
            break
    got_dup = assemble(inp_dup, tags_dup, [1.0] * len(tags_dup), rules=True)
    assert ("Gunnar P.", "Eppinga") not in _given_family(got_dup)
    assert ("Gunnar P.", "Epping") in _given_family(got_dup)


def test_names_between_recovers_two_consecutive_untagged_authors_with_particles():
    inp = tagger_input(
        ("doc_title", "Title words here"),
        ("text", "Harriet Yates 1 , Bob van Tiel 1 , Peter de Swart 2 , and Corien Bary 1"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words here"),
        ("FAMILY", "Yates"),
        ("AUTHOR_MARK", "1"),
        ("AUTHOR_MARK", "1"),
        ("AUTHOR_MARK", "2"),
        ("GIVEN", "Corien"),
        ("FAMILY", "Bary"),
        ("AUTHOR_MARK", "1"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [
        ("Harriet", "Yates"),
        ("Bob", "van Tiel"),
        ("Peter", "de Swart"),
        ("Corien", "Bary"),
    ]


def test_byline_under_title_skips_copyright_sidebar_to_recover_author_list():
    inp = tagger_input(
        ("doc_title", "Agreement Marking May Facilitate Noun Class Learning"),
        ("text", "Copyright: © 2026 Shira Tal, Kenny Smith, and Jennifer Culbertson."),
        ("text", "Shira Tal , Kenny Smith , and Jennifer Culbertson"),
        ("text", "Centre for Language Evolution, University of Edinburgh"),
    )
    tags = label(
        inp,
        ("TITLE", "Agreement Marking May Facilitate Noun Class Learning"),
        ("AFFILIATION", "Centre for Language Evolution, University of Edinburgh"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [
        ("Shira", "Tal"),
        ("Kenny", "Smith"),
        ("Jennifer", "Culbertson"),
    ]


def test_eponym_institution_opening_line_in_author_block_is_dropped():
    inp = tagger_input(
        ("doc_title", "Title words here"),
        (
            "text",
            "John B. Holbein\nAssociate Professor\n"
            "Frank Batten School of Leadership and Public Policy",
        ),
    )
    tags = label(
        inp,
        ("TITLE", "Title words here"),
        ("GIVEN", "John B."),
        ("FAMILY", "Holbein"),
        ("GIVEN", "Frank"),
        ("FAMILY", "Batten"),
        ("AFFILIATION", "School of Leadership and Public Policy"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [("John B.", "Holbein")]


def test_post_abstract_epigraph_and_research_assistance_strangers_are_dropped():
    inp = tagger_input(
        ("doc_title", "Title words here"),
        ("text", "Anastasia Malyshevskaya, Martin H. Fischer"),
        ("abstract", "The processing of temporal concepts is intertwined with spatial cognition."),
        ("text", "Edith Pearlman (Pearlman, 2011)"),
        ("text", "Marcin Stawarz provided research assistance."),
    )
    tags = label(
        inp,
        ("TITLE", "Title words here"),
        ("GIVEN", "Anastasia"),
        ("FAMILY", "Malyshevskaya"),
        ("GIVEN", "Martin H."),
        ("FAMILY", "Fischer"),
        ("ABSTRACT", "The processing of temporal concepts is intertwined with spatial cognition."),
        ("GIVEN", "Edith"),
        ("FAMILY", "Pearlman"),
        ("GIVEN", "Marcin"),
        ("FAMILY", "Stawarz"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [("Anastasia", "Malyshevskaya"), ("Martin H.", "Fischer")]


def test_title_bleed_orphan_surname_dropped_when_complete_authors_exist():
    inp = tagger_input(
        ("doc_title", "Analysis of Public Policy Adi"),
        ("text", "Budi Santoso, Siti Rahma"),
    )
    tags = label(
        inp,
        ("TITLE", "Analysis of Public Policy"),
        ("FAMILY", "Adi"),
        ("GIVEN", "Budi"),
        ("FAMILY", "Santoso"),
        ("GIVEN", "Siti"),
        ("FAMILY", "Rahma"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [("Budi", "Santoso"), ("Siti", "Rahma")]


def test_names_between_does_not_tag_institution_ending_with_school():
    inp = tagger_input(
        ("doc_title", "Title words here"),
        ("text", "Osher Nikapros, Harel Bnei Akiva School, Eva Gladky"),
    )
    tags = label(
        inp,
        ("TITLE", "Title words here"),
        ("GIVEN", "Osher"),
        ("FAMILY", "Nikapros"),
        ("GIVEN", "Eva"),
        ("FAMILY", "Gladky"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [("Osher", "Nikapros"), ("Eva", "Gladky")]


def test_envelope_mark_flags_corresponding_author_like_asterisk():
    inp = tagger_input(
        ("doc_title", "Title words here"),
        ("text", "Ana Silva1✉, Rui Costa2†"),
        ("text", "1 Univ A"),
        ("text", "2 Univ B"),
        ("text", "✉ Corresponding author: Univ A. † Equal contribution."),
    )
    tags = label(
        inp,
        ("TITLE", "Title words here"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Silva"),
        ("AUTHOR_MARK", "1✉"),
        ("GIVEN", "Rui"),
        ("FAMILY", "Costa"),
        ("AUTHOR_MARK", "2†"),
        ("AFF_MARK", "1"),
        ("AFFILIATION", "Univ A"),
        ("AFF_MARK", "2"),
        ("AFFILIATION", "Univ B"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert [a.corresponding for a in got.byline.authors] == [True, False]
    assert [a.affiliation for a in got.byline.authors] == ["Univ A", "Univ B"]


def test_elife_assessment_is_dropped_and_real_abstract_recovered():
    assessment = (
        "The study presents important findings from a rich EEG-fMRI dataset "
        "collected during nocturnal naps using solid methods."
    )
    real_abstract = (
        "Sleep rhythms coordinate hippocampal-neocortical communication during "
        "memory consolidation across human brain-wide networks."
    )
    inp = tagger_input(
        ("doc_title", "Human brain-wide activation of sleep rhythms"),
        ("text", "Haiteng Wang, Yunzhe Liu"),
        ("paragraph_title", "eLife Assessment"),
        ("text", assessment),
        ("paragraph_title", "Abstract"),
        ("abstract", real_abstract),
        ("paragraph_title", "Introduction"),
        ("text", "Introductory background sentence."),
    )
    # Even when the tagger tags only the eLife Assessment box as ABSTRACT,
    # the real Abstract section right below is recovered.
    tags = label(
        inp,
        ("TITLE", "Human brain-wide activation of sleep rhythms"),
        ("GIVEN", "Haiteng"),
        ("FAMILY", "Wang"),
        ("GIVEN", "Yunzhe"),
        ("FAMILY", "Liu"),
        ("ABSTRACT", assessment),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert got.title_keywords is not None
    assert got.title_keywords.abstract == real_abstract


def test_second_version_start_splits_bilingual_japanese_and_english_title():
    jp = "ジベレリン散布による露地栽培‘カラマンダリン’の果皮障害軽減の検証"
    en = "Verification of Rind Blemish Reduction in Field-grown Kara Mandarin"
    inp = tagger_input(("doc_title", jp), ("doc_title", en))
    tags = label(inp, ("TITLE", jp), ("TITLE", en))
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert got.title_keywords is not None
    assert got.title_keywords.title == jp


def test_trim_title_tail_drops_conference_research_category_region():
    title = "Examining the role of physician areas of practice on the gender pay gap"
    tail = "Priority 1 (Research Category)\nEconomic or policy analysis"
    inp = tagger_input(("text", title), ("text", tail), ("text", "Fanor Balderrama"))
    tags = label(
        inp,
        ("TITLE", title),
        ("TITLE", "Priority 1 (Research Category) Economic or policy analysis"),
        ("GIVEN", "Fanor"),
        ("FAMILY", "Balderrama"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert got.title_keywords is not None
    assert got.title_keywords.title == title


def test_trim_title_tail_and_recover_japanese_presenter_author():
    head = "孤独を抱いて眠れるか"
    block = "孤独感と睡眠の質との関連\n○芝崎良典 1\n（1 東大阪大学）\nキーワード：孤独・睡眠"
    inp = tagger_input(("doc_title", head), ("text", block))
    tags = label(
        inp,
        ("TITLE", head),
        ("TITLE", "孤独感と睡眠の質との関連 ○芝崎良典 1 （1 東大阪大学） キーワード：孤独・睡眠"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert got.title_keywords is not None
    assert got.title_keywords.title == "孤独を抱いて眠れるか 孤独感と睡眠の質との関連"
    assert _given_family(got) == [("良典", "芝崎")]


def test_overlap_title_region_authors_dropped_to_preserve_printed_order():
    inp = tagger_input(
        ("doc_title", "PERJANJIAN KEMITRAAN\nHendWibowo1\ndan Habib Adjie2"),
        ("text", "Hendy Wibowo1\ndan Habib Adjie2"),
    )
    tags = label(
        inp,
        ("TITLE", "PERJANJIAN KEMITRAAN"),
        ("FAMILY", "HendWibowo"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Habib"),
        ("FAMILY", "Adjie"),
        ("AUTHOR_MARK", "2"),
        ("GIVEN", "Hendy"),
        ("FAMILY", "Wibowo"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Habib"),
        ("FAMILY", "Adjie"),
        ("AUTHOR_MARK", "2"),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [("Hendy", "Wibowo"), ("Habib", "Adjie")]


@pytest.mark.parametrize("above", [False, True])
def test_complete_cyrillic_byline_overrides_a_wrong_abstract_tag(above):
    title = "Оценка качества воды в горных реках"
    authors = "Иванов В.А.¹,²,\nПетрова М.И.²"
    abstract = "В работе изучены пробы воды."
    pair = [("doc_title", title), ("text", authors)]
    spans = [("TITLE", title), ("ABSTRACT", authors.replace("\n", " "))]
    if above:
        pair.reverse()
        spans.reverse()
    inp = tagger_input(*pair, ("abstract", abstract))
    tags = label(inp, *spans, ("ABSTRACT", abstract))
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert _given_family(got) == [("В.А.", "Иванов"), ("М.И.", "Петрова")]
    assert got.title_keywords.abstract == abstract


def test_untagged_layout_title_needs_an_entire_byline():
    title = "Оценка качества воды в горных реках"
    authors = "А.Б. Соколов1, Н.В. Орлова2"
    for row in (authors, authors + " и другие исследования"):
        inp = tagger_input(("doc_title", title), ("text", row))
        tags = label(inp, ("AFFILIATION", row))
        got = assemble(inp, tags, _ones(inp), rules=True)
        if row == authors:
            assert _given_family(got) == [("А.Б.", "Соколов"), ("Н.В.", "Орлова")]
            assert got.title_keywords.title == title
        else:
            assert not _given_family(got)
            assert not got.title_keywords.title


def test_repeated_footer_is_not_a_second_cyrillic_byline():
    title = "Эффективность методов изучения осадков"
    inp = tagger_input(
        ("doc_title", title),
        ("text", "А.Б. Соколов1,2"),
        ("text", "Н.В. Орлова2"),
        ("footer", "А.Б. Соколов, Н.В. Орлова"),
    )
    tags = label(
        inp,
        ("TITLE", title),
        ("GIVEN", "А.Б."),
        ("FAMILY", "Соколов"),
        ("AUTHOR_MARK", "1,2"),
        ("GIVEN", "Н.В."),
        ("FAMILY", "Орлова"),
        ("AUTHOR_MARK", "2"),
        ("GIVEN", "А.Б."),
        ("FAMILY", "Соколов"),
        ("GIVEN", "Н.В."),
        ("FAMILY", "Орлова"),
    )
    assert _given_family(assemble(inp, tags, _ones(inp), rules=True)) == [
        ("А.Б.", "Соколов"),
        ("Н.В.", "Орлова"),
    ]


def test_spaced_japanese_byline_and_mixed_script_names_need_keys():
    title = "日本語の文章の読みやすさについて"
    for row in ("山下　花子†・Brown Alice‡", "山下　花子・Brown Alice", "山下花子†・田中太郎‡"):
        inp = tagger_input(("doc_title", title), ("text", row))
        tags = label(inp, ("TITLE", title), ("ABSTRACT", row))
        got = assemble(inp, tags, _ones(inp), rules=True)
        expected = [("花子", "山下"), ("Alice", "Brown")] if "花子†・Brown" in row else []
        assert _given_family(got) == expected


@pytest.mark.parametrize(
    ("translated", "reverse"),
    [("Alice Brown‡", True), ("Alice Brown†", False), ("Carol Brown‡", False)],
)
def test_reverse_a_tagged_latin_name_only_if_the_parallel_byline_confirms_it(translated, reverse):
    title = "文章の長さと読みやすさの関係"
    inp = tagger_input(
        ("doc_title", title),
        ("text", "山下　花子†・Brown Alice‡"),
        ("abstract", "本文の読みやすさを調べた。"),
        ("doc_title", "The Relationship Between Text Length and Readability"),
        ("text", f"Hana Yamashita† and {translated}"),
    )
    tags = label(
        inp,
        ("TITLE", title),
        ("FAMILY", "山下"),
        ("GIVEN", "花子"),
        ("AUTHOR_MARK", "†"),
        ("GIVEN", "Brown"),
        ("FAMILY", "Alice"),
        ("AUTHOR_MARK", "‡"),
    )
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert _given_family(got) == [
        ("花子", "山下"),
        ("Alice", "Brown") if reverse else ("Brown", "Alice"),
    ]


@pytest.mark.parametrize("key", ["††", "‡"])
def test_first_byline_replaces_the_transliteration_only_with_matching_keys(key):
    title = "文章の長さと読みやすさの関係"
    translation = "The Relationship Between Text Length and Readability"
    inp = tagger_input(
        ("doc_title", title),
        ("text", "山下　花子†・田中　太郎††"),
        ("abstract", "本文の読みやすさを調べた。"),
        ("doc_title", translation),
        ("text", f"Hana Yamashita† and Taro Tanaka{key}"),
    )
    tags = label(
        inp,
        ("TITLE", title),
        ("TITLE", translation),
        ("GIVEN", "Hana"),
        ("FAMILY", "Yamashita"),
        ("AUTHOR_MARK", "†"),
        ("GIVEN", "Taro"),
        ("FAMILY", "Tanaka"),
        ("AUTHOR_MARK", key),
    )
    got = assemble(inp, tags, _ones(inp), rules=True)
    assert _given_family(got) == (
        [("花子", "山下"), ("太郎", "田中")]
        if key == "††"
        else [("Hana", "Yamashita"), ("Taro", "Tanaka")]
    )


def test_byline_under_title_recovers_cyrillic_initial_authors_across_blocks():
    inp = tagger_input(
        ("doc_title", "АКТУАЛЬНЫЕ СМЫСЛОВЫЕ СОСТОЯНИЯ ПЕДАГОГОВ"),
        ("text", "Н. О. Садовникова"),
        ("text", "Российский государственный университет"),
        ("text", "E-mail: nosadovnikova@gmail.com"),
        ("text", "А. М. Мирзаахмедов"),
        ("text", "Наманганский институт"),
        ("abstract", "Аннотация текста статьи."),
    )
    tags = label(
        inp,
        ("TITLE", "АКТУАЛЬНЫЕ СМЫСЛОВЫЕ СОСТОЯНИЯ ПЕДАГОГОВ"),
        ("EMAIL", "nosadovnikova@gmail.com"),
        ("AFFILIATION", "Наманганский институт"),
        ("ABSTRACT", "Аннотация текста статьи."),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [("Н. О.", "Садовникова"), ("А. М.", "Мирзаахмедов")]
    assert got.byline is not None
    assert got.byline.authors[0].email == "nosadovnikova@gmail.com"


def test_byline_under_title_recovers_cyrillic_author_above_doi_line():
    inp = tagger_input(
        ("doc_title", "КРИЗИС ГЛОБАЛЬНОЙ ГЕГЕМОНИИ"),
        ("text", "В.В. Шишков\nDOI 10.24833/2071-8160-2017-1-52-36-56"),
        ("text", "Российская академия народного хозяйства"),
        ("abstract", "В статье анализируется политика."),
    )
    tags = label(
        inp,
        ("TITLE", "КРИЗИС ГЛОБАЛЬНОЙ ГЕГЕМОНИИ"),
        ("DOI", "10.24833/2071-8160-2017-1-52-36-56"),
        ("AFFILIATION", "Российская академия народного хозяйства"),
        ("ABSTRACT", "В статье анализируется политика."),
    )
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    assert _given_family(got) == [("В.В.", "Шишков")]
    assert got.byline is not None
    assert got.byline.authors[0].affiliation == "Российская академия народного хозяйства"
