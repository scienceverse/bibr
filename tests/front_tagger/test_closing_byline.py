"""Authors that a letter prints behind its text: the rows, and their reading."""

from __future__ import annotations

from dataclasses import replace

import pytest

from bibr.front_tagger.closing_byline import (
    closing_bylines,
    names_all,
    names_each,
    opening_rows,
    printed_in,
)
from bibr.front_tagger.runtime import tag_front_matter
from bibr.schemas import AuthorLLM

from .helpers import label, regions

TITLE = "Quiet rivers of the plain"
BODY = "Dear Editor, the reeds along the quiet rivers grew taller this year. " * 8
ADDRESS = "Department of Geography, University of the Plain, Lowtown"


def _letter(*rows, body=BODY, page=1):
    """A title page with the text of a letter, then *rows* at its end or on a later page."""
    front = [("doc_title", TITLE), ("text", body)]
    rows = [row if isinstance(row, tuple) else ("text", row) for row in rows]
    return regions(*front, *rows) if page == 0 else regions(*front) + regions(*rows, page=page)


def _names(*rows, **kwargs):
    return [found.names for found in closing_bylines(_letter(*rows, **kwargs))]


@pytest.mark.parametrize(
    ("row", "names"),
    [
        ("Ana Ruiz1, Zoe Lin2,∗", ("Ana Ruiz", "Zoe Lin")),
        ("Ana Ruiz, MD, PhD, and Zoe M. Lin, M.P.H.", ("Ana Ruiz", "Zoe M. Lin")),
        ("Ana Ruiz MD PhD a, Zoe van der Lin MSc b", ("Ana Ruiz", "Zoe van der Lin")),
        ("Ana Ruiza,b; Zoe Linb", ("Ana Ruiza", "Zoe Linb")),
        ("Ana M. Ruiz DHSca, Zoe Lin MSb", ("Ana M. Ruiz", "Zoe Lin")),
        ("ANA MARIA RUIZ, ZOE DE LIN MD PHD", ("ANA MARIA RUIZ", "ZOE DE LIN")),
        ("Ana Maria McNally and Zoe Lin", ("Ana Maria McNally", "Zoe Lin")),
        ("Prof. Ana Ruiz & Dr. Zoë O'Lin-Mayer", ("Ana Ruiz", "Zoë O'Lin-Mayer")),
        ("Ana Ruiz, Zoe Lin, on behalf of the River Group", ("Ana Ruiz", "Zoe Lin")),
        (f"Ana Ruiz, Zoe Lin 1 {ADDRESS}", ("Ana Ruiz", "Zoe Lin")),
    ],
)
def test_a_row_of_names_behind_the_text_is_an_author_list(row, names):
    assert _names(row) == [names]


@pytest.mark.parametrize(
    "row",
    [
        "We thank Ana Ruiz and Zoe Lin for their help.",
        "Ana Ruiz and Zoe Lin counted the reeds.",
        "Ruiz, Lin and others found more reeds.",
        "Received 3 May 2026, accepted 4 June 2026",
        "Cells with NPM1c, Runx1 and Flt3 grew",
        f"1 {ADDRESS}",
        "ana@example.org, zoe@example.org",
        "Conflict of Interest: None",
        "",
    ],
)
def test_other_rows_behind_the_text_are_no_author_list(row):
    assert _names(row, f"1 {ADDRESS}") == []


def test_an_author_list_takes_the_rows_below_it():
    rows = ["Ana Ruiz1", "Zoe Lin2", f"1 {ADDRESS}", "2 Institute of Reeds", "ana@example.org"]
    (found, *_), page = list(closing_bylines(_letter(*rows))), _letter(*rows)[2:]
    assert found.names == ("Ana Ruiz", "Zoe Lin")
    assert list(found.regions) == page

    # Its end: a heading, or the page after the next.
    regions_ = _letter(*rows[:3], ("paragraph_title", "References"), "Ana Ruiz, Reeds. 2020")
    assert len(next(closing_bylines(regions_)).regions) == 3
    regions_ = _letter(*rows[:3]) + regions(("text", "Another letter"), page=3)
    assert len(next(closing_bylines(regions_)).regions) == 3


def test_addresses_at_the_foot_of_the_page_belong_to_the_names():
    rows = ["Ana Ruiz1", ("footer", f"1\r\n{ADDRESS}"), ("footer", "4 River Letters 25")]
    (found, *_), page = list(closing_bylines(_letter(*rows))), _letter(*rows)[2:]
    assert found.names == ("Ana Ruiz",)
    assert list(found.regions) == page[:2]

    # What stands at the foot of a page is no text in front of the names.
    assert _names(*rows, body="Dear Editor, the reeds grew taller. " * 4) == []


@pytest.mark.parametrize("page", [0, 1])
def test_one_name_alone_needs_an_address(page):
    assert _names("Ana Ruiz", ADDRESS, page=page) == [("Ana Ruiz",)]
    assert _names(f"— Ana Ruiz * {ADDRESS}", page=page) == [("Ana Ruiz",)]
    assert _names("Ana Ruiz", "ana@example.org", page=page) == [("Ana Ruiz",)]
    assert _names("Ana Ruiz", "Lowtown, New Zealand", page=page) == [("Ana Ruiz",)]
    assert _names("Ana Ruiz", page=page) == []
    assert _names("Ana Ruiz", "The reeds.", "The river.", ADDRESS, page=page) == []
    assert _names("Ana Ruiz, Zoe Lin", page=page) == [("Ana Ruiz", "Zoe Lin")]


def test_the_last_line_of_an_address_names_nobody():
    rows = ["Ana Ruiz, Zoe Lin", "Department of Geography", "Los Angeles, CA, USA"]
    assert _names(*rows)[0] == ("Ana Ruiz", "Zoe Lin")
    assert _names(*rows, "Bo Yang")[0] == ("Ana Ruiz", "Zoe Lin", "Bo Yang")
    assert _names("Ana Ruiz, New Zealand", ADDRESS) == []


def test_the_last_name_can_share_its_row_with_the_addresses():
    rows = ["Ana Ruiza , Zoe Linb ,", f"Bo Yangb,* a {ADDRESS}, China b Institute of Reeds"]
    assert _names(*rows)[0] == ("Ana Ruiza", "Zoe Linb", "Bo Yangb")


def test_a_note_below_the_names_is_nobody():
    rows = ["Ana Ruiz, Zoe Lin", ADDRESS, "Competing Interests", "None declared."]
    assert _names(*rows) == [("Ana Ruiz", "Zoe Lin")]


@pytest.mark.parametrize(
    "heading",
    ["Reply", "In reply", "Authors' reply", "The authors respond:", "Reply from the authors"]
    + ["Response to the letter by Lin", "Another title"],
)
def test_the_rows_end_where_another_paper_begins(heading):
    label_ = "doc_title" if heading == "Another title" else "paragraph_title"
    other = ((label_, heading), BODY, "Bo Yang, Ida Holm", f"1 {ADDRESS}")
    assert _names("The reeds.", *other) == []
    assert _names("Ana Ruiz, Zoe Lin", ADDRESS, *other) == [("Ana Ruiz", "Zoe Lin")]
    # The own heading of an answer is no end.
    assert _names(body=BODY) == []
    assert _names("Response to rain", "Ana Ruiz, Zoe Lin") == [("Ana Ruiz", "Zoe Lin")]


def test_the_editors_of_the_journal_are_no_authors():
    board = [("paragraph_title", "Editorial Board"), "Bo Yang, Ida Holm", ADDRESS]
    assert _names(*board) == []
    rows = [*board, ("paragraph_title", "Final remarks"), "The reeds.", "Ana Ruiz, Zoe Lin"]
    assert _names(*rows) == [("Ana Ruiz", "Zoe Lin")]


def test_the_end_of_the_paper_before_this_one_is_left_out():
    front = regions(("text", BODY), ("text", "Bo Yang, Ida Holm"), ("doc_title", TITLE))
    letter = front + regions(("text", BODY), ("text", "Ana Ruiz, Zoe Lin"), page=1)
    names = [found.names for found in closing_bylines(letter, title=TITLE.upper())]
    assert names == [("Ana Ruiz", "Zoe Lin")]


def test_names_need_the_text_in_front_of_them():
    # An ordinary byline: the text follows.
    page = regions(("doc_title", TITLE), ("text", "Ana Ruiz, Zoe Lin"), ("text", BODY))
    assert list(closing_bylines(page)) == []
    # A long sidebar in front of it changes nothing, nor do headings and references.
    page = regions(("text", BODY), ("text", "Ana Ruiz, Zoe Lin"), *[("text", BODY)] * 3)
    assert list(closing_bylines(page)) == []
    page = regions(("doc_title", BODY), ("reference", BODY), ("text", "Ana Ruiz, Zoe Lin"))
    assert list(closing_bylines(page)) == []
    assert _names("Ana Ruiz, Zoe Lin", body="Dear Editor, the reeds grew.") == []


def _authors(*names):
    return [AuthorLLM(given=given, family=family) for given, family in names]


def test_authors_are_compared_by_their_whole_names():
    printed = ("Ana Ruiza", "Zoë M. Lin")
    both = _authors(("Ana", "Ruiz"), ("Zoe M.", "Lin"))
    assert names_all(printed, both)
    assert not names_all(printed, both[::-1])
    assert not names_all(printed, both[:1])
    assert not names_all(printed, _authors(("Ana", "Ruiz"), ("Zoe", "Lindgren")))
    assert not names_all(("Ana Ruizinger", "Zoë M. Lin"), both)
    assert names_each(printed, both[1:])
    assert names_each(printed, [])
    assert not names_each(printed, _authors(("Bo", "Yang")))
    page = regions(("text", "Copyright 2026 Ruiz et al."), ("text", "Edited by Zoë M. Lin"))
    assert printed_in(page, both)
    assert not printed_in(page, both[:1])


def test_the_rows_behind_a_short_text_are_no_part_of_the_title_page():
    letter = _letter("Ana Ruiz wrote the letter.", "Ana Ruiz, Zoe Lin", page=0)
    assert opening_rows(letter) == letter[:2]
    long = letter + regions(("text", BODY * 3), page=1)
    assert opening_rows(long) == letter
    # The next paper on the page stands behind the text as well.
    both = _letter("Ana Ruiz, Zoe Lin", ("doc_title", "Another title"), "Bo Yang", page=0)
    assert opening_rows(both) == both[:2]
    # The end of another paper above the title is no text of this one.
    names = [("doc_title", TITLE), ("text", "Ana Ruiz, Zoe Lin"), ("text", BODY)]
    page = regions(("text", BODY), ("text", "Bo Yang"), *names)
    assert opening_rows(page, title=TITLE) == page


class _LetterTagger:
    """Reads *spans* where the title stands right above them, and *first* on the title page.

    ``closing`` keeps the text of each window of the first kind.
    """

    def __init__(self, *spans, first=()):
        self.spans, self.first = spans, first
        self.closing: list[str] = []

    def tag(self, inp):
        spans = ()
        if inp.text.startswith(TITLE):
            if "Dear Editor" not in inp.text:
                self.closing.append(inp.text)
            spans = self.first if "Dear Editor" in inp.text else self.spans
            spans = [("TITLE", TITLE), *spans]
        tags = label(inp, *spans)
        return tags, [0.8] * len(tags)


BYLINE = (("GIVEN", "Ana"), ("FAMILY", "Ruiz"), ("GIVEN", "Zoe"), ("FAMILY", "Lin"))
ROWS = ("Ana Ruiz, Zoe Lin", ADDRESS, "ana@example.org")


def test_a_letter_gets_the_authors_printed_behind_its_text():
    tagger = _LetterTagger(*BYLINE, ("AFFILIATION", ADDRESS))
    got = tag_front_matter(tagger, _letter(*ROWS), rules=True)
    assert got.title_keywords.title == TITLE
    assert [(a.given, a.family) for a in got.byline.authors] == [("Ana", "Ruiz"), ("Zoe", "Lin")]
    assert ADDRESS in [row.text for row in got.affiliation_rows()] + [
        author.affiliation for author in got.byline.authors
    ]
    assert got.closing_text == "\n".join(ROWS)
    assert "no_authors" not in got.problems
    assert got.confidence["authors"] == pytest.approx(0.8)
    assert tagger.closing == ["\n".join((TITLE, *ROWS))]


def test_a_town_below_the_address_is_no_author_when_the_tagger_reads_an_address():
    rows = ("Ana Ruiz, Zoe Lin", "Department of Geography", "New Lowtown")
    (found, *_) = closing_bylines(_letter(*rows))
    assert found.names == ("Ana Ruiz", "Zoe Lin", "New Lowtown")
    assert found.names_without([2]) == ("Ana Ruiz", "Zoe Lin")

    town = [("AFFILIATION", row) for row in rows[1:]]
    got = tag_front_matter(_LetterTagger(*BYLINE, *town), _letter(*rows), rules=True)
    assert [a.family for a in got.byline.authors] == ["Ruiz", "Lin"]
    # Left alone by the tagger, it can be a person whom it overlooked.
    got = tag_front_matter(_LetterTagger(*BYLINE, town[0]), _letter(*rows), rules=True)
    assert not got.byline.authors


def test_the_closing_rows_are_read_only_with_the_rules():
    tagger = _LetterTagger(*BYLINE)
    got = tag_front_matter(tagger, _letter(*ROWS))
    assert not got.byline.authors
    assert not got.closing_text
    assert not tagger.closing


@pytest.mark.parametrize(
    "spans",
    [
        # Names that only the rules would add below a title count for nothing.
        (),
        BYLINE[:2],
        BYLINE[2:],
        # A person too many.
        (*BYLINE, ("GIVEN", "Low"), ("FAMILY", "town")),
        (*BYLINE[:2], ("GIVEN", "Department"), ("FAMILY", "Geography")),
    ],
)
def test_an_answer_that_names_other_people_than_the_rows_does_not_count(spans):
    got = tag_front_matter(_LetterTagger(*spans), _letter(*ROWS), rules=True)
    assert not got.byline.authors
    assert not got.closing_text


def test_authors_on_the_title_page_stay():
    letter = _letter(*ROWS)
    letter[1] = replace(letter[1], text=f"Bo Yang\n{BODY}")
    tagger = _LetterTagger(*BYLINE, first=(("GIVEN", "Bo"), ("FAMILY", "Yang")))
    got = tag_front_matter(tagger, letter, rules=True)
    assert [a.family for a in got.byline.authors] == ["Yang"]
    assert not tagger.closing


@pytest.mark.parametrize(
    ("first", "families"),
    [
        # A list of ORCID iDs behind the text, or who wrote what.
        ("Zoe Lin", ["Ruiz", "Lin"]),
        # Somebody whom the closing rows do not name.
        ("Bo Yang", ["Yang"]),
    ],
)
@pytest.mark.parametrize("page", [0, 1])
def test_authors_read_behind_the_text_give_way_to_rows_that_name_them_all(first, families, page):
    given, family = first.split()
    letter = _letter(f"ORCID iD: {first}", *ROWS, page=page)
    tagger = _LetterTagger(*BYLINE, first=(("GIVEN", given), ("FAMILY", family)))
    got = tag_front_matter(tagger, letter, rules=True)
    assert [a.family for a in got.byline.authors] == families
    assert bool(got.closing_text) is (len(families) == 2)


def test_a_failed_reading_of_the_closing_rows_keeps_the_first():
    class Fails(_LetterTagger):
        def tag(self, inp):
            tagged = super().tag(inp)
            if self.closing:
                raise RuntimeError("no memory")
            return tagged

    got = tag_front_matter(Fails(*BYLINE), _letter(*ROWS), rules=True)
    assert got.title_keywords.title == TITLE
    assert not got.byline.authors


def test_a_volume_of_papers_is_not_read_block_by_block():
    rows = ["Ana Ruiz, Zoe Lin", ("paragraph_title", "Another letter"), BODY] * 60
    tagger = _LetterTagger()
    got = tag_front_matter(tagger, _letter(*rows), rules=True)
    assert len(tagger.closing) == 20
    assert not got.byline.authors
