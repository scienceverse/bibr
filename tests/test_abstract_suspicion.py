"""What makes bibr doubt an abstract. Each wrong one is of a kind found in published papers."""

import pytest

from bibr.validation import abstract_suspicion_reasons

ABSTRACT = (
    "We asked 40 people how they sleep. Half of them slept badly in the week before an exam. "
    "Sleep was better in the group that had read a book in the evening."
)
BODY = "The people lived in three towns and were between 20 and 30 years old. " * 30


def _reasons(abstract, paper=None, **options):
    """Of a paper that prints the abstract, unless another text is given."""
    paper = f"{abstract} {BODY}" if paper is None else paper
    return abstract_suspicion_reasons(abstract, paper, **options)


@pytest.mark.parametrize(
    "abstract",
    [
        ABSTRACT,
        f"{ABSTRACT} (Funded by the town.)",
        f'{ABSTRACT} They called it "a good night."',
        f"{ABSTRACT} Registration: https://osf.io/abcde",
        f"{ABSTRACT} Trial registration: ISRCTN12345678",
        f"{ABSTRACT} Contact: name@university.edu",
        f"{ABSTRACT} The keywords of the interviews were sorted by hand.",
        f"{ABSTRACT} 我们询问了四十个人。",
    ],
)
def test_a_whole_abstract_raises_nothing(abstract):
    assert _reasons(abstract) == ()


@pytest.mark.parametrize(
    "tail",
    [
        "Keywords: sleep; exams.",
        "Key words – sleep, exams.",
        "Index Terms—sleep, exams.",
        "Palabras clave: sueño.",
        "Mots-clés : sommeil.",
        "Academic Editor: A. Person.",
        "Received: 8 November 2026.",
        "Use, distribution and reproduction in any medium is allowed.",
        "See the Supplementary Material.",
        "Correspondence: A. Person, Town.",
        "The authors can be reached at name@university.edu.",
    ],
)
def test_text_that_stands_beside_an_abstract_is_named(tail):
    assert _reasons(f"{ABSTRACT} {tail}") == ("other_text",)


@pytest.mark.parametrize(
    "tail", ["Sleep was also better in", "We conclude that,", "This shows (", "sleep, exam stress"]
)
def test_an_abstract_that_stops_inside_a_sentence_is_named(tail):
    assert _reasons(f"{ABSTRACT} {tail}") == ("no_sentence_end",)


def test_words_the_paper_does_not_print_are_named():
    paper = f"{ABSTRACT} {BODY}"
    invented = "The lakes froze in winter, and the fish moved to deeper water for three months."
    assert _reasons(invented, paper) == ("ungrounded",)
    assert _reasons(f"{ABSTRACT} {invented}", paper) == ("ungrounded",)
    assert _reasons(invented, paper, is_in_paper_text=False) == ()


def test_an_abstract_in_a_box_of_a_word_file_is_printed():
    """Its box is in none of the paper's sentences, but on the first page."""
    assert _reasons(ABSTRACT, BODY) == ("ungrounded",)
    assert _reasons(ABSTRACT, BODY, opening_text=f"Sleep and exams\n{ABSTRACT}\nKeywords") == ()


def test_line_breaks_and_a_changed_word_do_not_count_as_other_words():
    abstract = f"{ABSTRACT} {BODY[:280].rstrip()}"
    printed = abstract.replace("evening", "even-\ning").replace("40 people", "40  people")
    assert _reasons(abstract, f"{printed} {BODY}") == ()
    assert _reasons(abstract.replace("book", "novel"), f"{printed} {BODY}") == ()


def test_the_length_of_an_abstract_is_measured_against_the_paper():
    assert _reasons(ABSTRACT, ABSTRACT * 4) == ("non_reference_share_gt_20pct",)
    assert _reasons("A" * 3999 + ".", "A" * 25000) == ()
    assert _reasons("A" * 4000 + ".", "A" * 25000) == ("length_gt_4000",)


@pytest.mark.parametrize("abstract", ["", "  \n"])
def test_no_abstract_and_no_text_raise_nothing(abstract):
    assert _reasons(abstract) == ()
    assert _reasons(ABSTRACT, "") == ()
