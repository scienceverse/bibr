"""The later-window readings of ``tag_front_matter`` with ``rules``: a fragment of an
abstract, an abstract cut by the end of its window, and a title read in part."""

from __future__ import annotations

from dataclasses import replace

import pytest

from bibr.front_tagger.runtime import tag_front_matter

from .helpers import label, regions

TITLE = "Quiet rivers of the plain"
LONG = (
    "We counted the reeds along the quiet rivers of the plain over nine summers and found "
    "that the reeds grew taller where the water ran slowly and the banks were soft and that "
    "they thinned where the water ran fast."
)
FRAGMENT = "The reeds grew taller."
CUT = "We counted the reeds along the quiet rivers of the plain over nine summers and found"
REST = "that the reeds grew taller where the water ran slowly."


class _WindowTagger:
    """Tags the phrases given for the page a window starts on, each at its confidence."""

    def __init__(self, by_page: dict[int, list[tuple[str, str, float]]]):
        self.by_page = by_page
        self.windows: list[int] = []

    def tag(self, inp):
        page = inp.regions[0].page
        self.windows.append(page)
        spans = self.by_page.get(page, [])
        tags = label(inp, *[(f, p) for f, p, _ in spans]) if spans else ["O"] * len(inp.words)
        conf = [1.0] * len(tags)
        cursor = 0
        for _, phrase, p in spans:
            start = inp.text.index(phrase, cursor)
            cursor = start + len(phrase)
            for i, word in enumerate(inp.words):
                if word.start >= start and word.end <= cursor:
                    conf[i] = p
        return tags, conf


def _front(*rows, page=0):
    return regions(*rows, page=page)


def _disclosure_paper():
    title = "Counting reeds along the quiet rivers of the plain"
    rows = _front(("text", f"Disclosures of competing interests\n{title}"))
    rows += _front(
        ("doc_title", title),
        ("text", "Consulting: River Board"),
        ("text", "Research funding: National Society"),
        page=1,
    )
    rows += _front(
        ("text", "Ana Ruiz and Zoe Lin"),
        ("text", "1Department of Geography"),
        ("text", "2Department of Biology"),
        ("paragraph_title", "Abstract"),
        ("abstract", LONG),
        page=2,
    )
    tagger = _WindowTagger(
        {
            1: [
                ("TITLE", title, 1.0),
                ("GIVEN", "Ana", 1.0),
                ("FAMILY", "Ruiz", 1.0),
                ("GIVEN", "Zoe", 1.0),
                ("FAMILY", "Lin", 1.0),
                ("ABSTRACT", LONG, 1.0),
            ],
        }
    )
    return rows, tagger


def test_title_interrupting_a_disclosure_statement_is_read_with_the_following_byline():
    rows, tagger = _disclosure_paper()
    got = tag_front_matter(tagger, rows, rules=True)
    assert got.disclosure_cover
    assert got.title_keywords.title == rows[1].text
    assert [a.family for a in got.byline.authors] == ["Ruiz", "Lin"]
    assert got.title_keywords.abstract == LONG
    assert tagger.windows == [1]


@pytest.mark.parametrize(
    ("index", "changes"),
    [
        (0, {"text": "Disclosures of competing interests\nAn entirely different title"}),
        (0, {"label": "doc_title"}),
        (2, {"label": "abstract"}),
        (3, {"text": "Background and methods"}),
        (6, {"text": "No institution"}),
    ],
)
def test_incomplete_or_conflicting_disclosure_evidence_keeps_the_first_window(index, changes):
    rows, tagger = _disclosure_paper()
    rows[index] = replace(rows[index], **changes)
    got = tag_front_matter(tagger, rows, rules=True)
    assert not got.disclosure_cover
    assert tagger.windows[0] == 0


def test_no_disclosure_retry_without_rules_or_when_the_later_byline_is_absent():
    rows, tagger = _disclosure_paper()
    assert not tag_front_matter(tagger, rows).disclosure_cover
    assert tagger.windows[0] == 0
    rows, tagger = _disclosure_paper()
    rows[4] = replace(rows[4], text="Supplementary material")
    tagger.by_page[1] = [tagger.by_page[1][0], tagger.by_page[1][-1]]
    assert not tag_front_matter(tagger, rows, rules=True).disclosure_cover
    assert tagger.windows[:2] == [1, 0]


# --- a short abstract the tagger is unsure of


def _fragment_paper():
    rows = _front(("doc_title", TITLE), ("text", "Ana Ruiz"), ("abstract", FRAGMENT))
    rows += _front(("text", "Author note and contact details"), page=1)
    rows += _front(("text", "Ana Ruiz"), ("text", "Abstract"), ("abstract", LONG), page=2)
    return rows


def _fragment_tagger(fragment_confidence: float, later: str = LONG):
    head = [("TITLE", TITLE, 1.0), ("GIVEN", "Ana", 1.0), ("FAMILY", "Ruiz", 1.0)]
    return _WindowTagger(
        {
            0: [*head, ("ABSTRACT", FRAGMENT, fragment_confidence)],
            1: [("ABSTRACT", later, 1.0)],
            2: [("ABSTRACT", later, 1.0)],
        }
    )


def test_an_unsure_short_abstract_is_looked_for_in_a_later_window():
    tagger = _fragment_tagger(0.5)
    got = tag_front_matter(tagger, _fragment_paper(), rules=True, min_confidence=0.9)
    assert got.title_keywords.abstract == LONG
    assert "short_abstract" not in got.problems
    assert got.confidence["abstract"] == 1.0
    assert got.title_keywords.title == TITLE
    assert tagger.windows == [0, 1]


@pytest.mark.parametrize(
    ("confidence", "rules", "min_confidence"),
    [(1.0, True, 0.9), (0.5, True, None), (0.5, False, 0.9)],
    ids=["sure", "no-bar", "no-rules"],
)
def test_a_short_abstract_stays_when_sure_or_without_the_rules(confidence, rules, min_confidence):
    tagger = _fragment_tagger(confidence)
    got = tag_front_matter(tagger, _fragment_paper(), rules=rules, min_confidence=min_confidence)
    assert got.title_keywords.abstract == FRAGMENT
    assert "short_abstract" in got.problems
    assert tagger.windows == [0]


def test_a_later_fragment_does_not_replace_the_first():
    tagger = _fragment_tagger(0.5, later="Reeds were counted.")
    rows = _fragment_paper()
    rows[-1] = replace(rows[-1], text="Reeds were counted.")
    got = tag_front_matter(tagger, rows, rules=True, min_confidence=0.9)
    assert got.title_keywords.abstract == FRAGMENT
    assert "short_abstract" in got.problems


# --- an abstract cut by the end of its window


def _cut_paper(*, next_page: bool = True):
    rows = _front(("doc_title", TITLE), ("text", "Ana Ruiz"), ("text", "Opening words"))
    rows += _front(("abstract", CUT), ("footer", "Reed Review 4"), page=1)
    if next_page:
        rows += _front(("abstract", REST), ("text", "The next section of the paper"), page=2)
    return rows


def _cut_tagger(later: list[tuple[str, str, float]]):
    head = [("TITLE", TITLE, 1.0), ("GIVEN", "Ana", 1.0), ("FAMILY", "Ruiz", 1.0)]
    return _WindowTagger({0: [*head, ("ABSTRACT", CUT, 1.0)], 1: later})


def test_an_abstract_cut_by_the_end_of_its_window_is_read_on():
    tagger = _cut_tagger([("ABSTRACT", CUT, 1.0), ("ABSTRACT", REST, 1.0)])
    got = tag_front_matter(tagger, _cut_paper(), rules=True)
    assert got.title_keywords.abstract == f"{CUT} {REST}"
    assert tagger.windows == [0, 1]
    assert got.abstract_runs_on is None


def test_a_label_in_front_of_the_abstract_read_on_does_not_hide_it():
    rows = _cut_paper()
    rows[3] = replace(rows[3], text=f"Background {CUT}")
    tagger = _cut_tagger([("ABSTRACT", f"Background {CUT}", 1.0), ("ABSTRACT", REST, 1.0)])
    got = tag_front_matter(tagger, rows, rules=True)
    assert got.title_keywords.abstract == f"Background {CUT} {REST}"


def test_another_abstract_in_the_next_window_does_not_replace_the_cut_one():
    tagger = _cut_tagger([("ABSTRACT", REST, 1.0)])
    got = tag_front_matter(tagger, _cut_paper(), rules=True)
    assert got.title_keywords.abstract == CUT
    assert tagger.windows == [0, 1]


def test_a_cut_abstract_is_not_read_on_without_a_next_page_or_without_the_rules():
    tagger = _cut_tagger([("ABSTRACT", CUT, 1.0), ("ABSTRACT", REST, 1.0)])
    got = tag_front_matter(tagger, _cut_paper(next_page=False), rules=True)
    assert got.title_keywords.abstract == CUT
    assert got.abstract_runs_on == 1
    got = tag_front_matter(tagger, _cut_paper(), rules=False)
    assert got.title_keywords.abstract == CUT
    assert tagger.windows == [0, 0]


@pytest.mark.parametrize("label", ["image", "table"])
def test_a_cut_abstract_is_not_tagged_again_when_the_next_page_holds_no_text(label):
    # The page after the abstract's is a figure: the window from the abstract's
    # page would read the first window's text again.
    rows = _front(("doc_title", TITLE), ("text", "Ana Ruiz"), ("abstract", CUT))
    rows += _front((label, "Figure 1"), page=1)
    rows += _front(("abstract", REST), page=2)
    tagger = _WindowTagger(
        {
            0: [
                ("TITLE", TITLE, 1.0),
                ("GIVEN", "Ana", 1.0),
                ("FAMILY", "Ruiz", 1.0),
                ("ABSTRACT", CUT, 1.0),
            ]
        }
    )
    got = tag_front_matter(tagger, rows, rules=True)
    assert got.title_keywords.abstract == CUT
    assert tagger.windows == [0]


# --- an abstract with a page of its own

STATEMENT = (
    "The river board gave its permission for the count and no reed was cut for it and the "
    "authors have no other interest in the rivers of the plain to declare here."
)


def _manuscript(*, heading: str = "Abstract", page: int = 2, first: tuple[str, str] | None = None):
    """A title page, notes on the pages after it, and the abstract on a page of its own."""
    rows = _front(("doc_title", TITLE), ("text", "Ana Ruiz"), *([first] if first else []))
    for n in range(1, page):
        rows += _front(("text", STATEMENT if n == 1 else f"Highlights, part {n}"), page=n)
    rows += _front(
        ("header", "REEDS"),
        ("number", "3"),
        ("paragraph_title", heading),
        ("text", LONG),
        ("text", "Keywords: reeds, rivers"),
        page=page,
    )
    return rows


def _manuscript_tagger(*, page: int = 2, first: str | None = STATEMENT):
    head = [("TITLE", TITLE, 1.0), ("GIVEN", "Ana", 1.0), ("FAMILY", "Ruiz", 1.0)]
    own = [("ABSTRACT", LONG, 1.0), ("KEYWORD", "reeds", 1.0), ("KEYWORD", "rivers", 1.0)]
    return _WindowTagger({0: [*head, *([("ABSTRACT", first, 1.0)] if first else [])], page: own})


@pytest.mark.parametrize("heading", ["Abstract", "ABSTRACT", "Abstract\r\n49", "Öz", "Kivonat"])
def test_a_statement_before_the_abstracts_own_page_is_not_the_abstract(heading):
    tagger = _manuscript_tagger()
    got = tag_front_matter(tagger, _manuscript(heading=heading), rules=True)
    assert got.title_keywords.abstract == LONG
    assert got.title_keywords.keywords == ["reeds", "rivers"]
    assert got.title_keywords.title == TITLE
    assert tagger.windows == [0, 2]
    # Without the rules the first window's answer stays.
    got = tag_front_matter(_manuscript_tagger(), _manuscript(heading=heading))
    assert got.title_keywords.abstract == STATEMENT


def test_an_abstract_far_behind_the_title_page_is_found_by_its_heading():
    tagger = _manuscript_tagger(page=4, first=None)
    got = tag_front_matter(tagger, _manuscript(page=4), rules=True)
    assert got.title_keywords.abstract == LONG
    assert "no_abstract" not in got.problems
    assert tagger.windows == [0, 4]


def test_a_word_count_of_the_abstract_is_no_heading_above_it():
    rows = _manuscript(first=("text", "Abstract: 250 words. Main text: 4,000 words."))
    got = tag_front_matter(_manuscript_tagger(), rows, rules=True)
    assert got.title_keywords.abstract == LONG


@pytest.mark.parametrize("heading", ["Summary", "5. Summary", "2.4 Summary", "Zusammenfassung"])
def test_a_summary_that_opens_a_later_page_is_not_the_abstract(heading):
    # The conclusion of a paper, or of a part of it, whose abstract has no heading.
    tagger = _manuscript_tagger()
    got = tag_front_matter(tagger, _manuscript(heading=heading), rules=True)
    assert got.title_keywords.abstract == STATEMENT
    assert tagger.windows == [0]


@pytest.mark.parametrize(
    "first",
    [
        ("paragraph_title", "Resumen"),
        ("text", "Summary. The reeds"),
        ("text", "Abstract:\nReeds"),
        ("text", f"Abstract {STATEMENT}"),
        ("paragraph_title", "A B S T R A C T"),
        ("paragraph_title", "Összefoglalás"),
        ("paragraph_title", "Öz"),
        ("paragraph_title", "Tóm tắt"),
        ("text", f"Tóm tắt: {STATEMENT}"),
        ("text", "摘要："),
        ("text", "【摘要】"),
    ],
)
def test_an_abstract_under_a_heading_of_its_own_stays(first):
    # The paper's own abstract comes first; the later page prints it in another language.
    tagger = _manuscript_tagger()
    got = tag_front_matter(tagger, _manuscript(first=first), rules=True)
    assert got.title_keywords.abstract == STATEMENT
    assert tagger.windows == [0]


def test_the_end_of_a_word_count_above_a_statement_is_no_heading():
    rows = _manuscript(first=("text", "250 words in the abstract"))
    got = tag_front_matter(_manuscript_tagger(), rows, rules=True)
    assert got.title_keywords.abstract == LONG


def test_an_abstract_is_still_read_on_when_the_page_of_its_own_yields_none():
    rows = _front(("doc_title", TITLE), ("text", "Ana Ruiz"))
    rows += _front(("text", CUT), page=1) + _front(("text", REST), page=2)
    rows += _front(("paragraph_title", "Abstract"), ("text", "Nothing more to say."), page=3)
    tagger = _cut_tagger([("ABSTRACT", CUT, 1.0), ("ABSTRACT", REST, 1.0)])
    got = tag_front_matter(tagger, rows, rules=True)
    assert tagger.windows == [0, 3, 1]
    assert got.title_keywords.abstract == f"{CUT} {REST}"


def test_a_heading_further_down_a_page_does_not_move_the_abstract():
    rows = _manuscript()
    rows[3] = replace(rows[3], label="text", text="A paragraph of the introduction")
    tagger = _manuscript_tagger()
    got = tag_front_matter(tagger, rows, rules=True)
    assert got.title_keywords.abstract == STATEMENT
    assert tagger.windows == [0]


# --- a title read in part on the first pages


def _reprinted_title_paper(reprint: str):
    rows = _front(("doc_title", "Field notes:"), ("doc_title", TITLE), ("text", "Ana Ruiz"))
    rows += _front(("text", "Author note and contact details"), page=1)
    rows += _front(("doc_title", reprint), ("abstract", LONG), page=2)
    return rows


def _title_tagger(reprint: str):
    head = [("FURNITURE", "Field notes:", 1.0), ("TITLE", TITLE, 1.0)]
    return _WindowTagger(
        {
            0: [*head, ("GIVEN", "Ana", 1.0), ("FAMILY", "Ruiz", 1.0)],
            1: [("TITLE", reprint, 1.0), ("ABSTRACT", LONG, 1.0)],
        }
    )


def test_a_later_window_extends_a_title_the_first_pages_print_whole():
    reprint = f"Field notes: {TITLE}"
    got = tag_front_matter(_title_tagger(reprint), _reprinted_title_paper(reprint), rules=True)
    assert got.title_keywords.abstract == LONG
    assert got.title_keywords.title == reprint
    got = tag_front_matter(_title_tagger(reprint), _reprinted_title_paper(reprint))
    assert got.title_keywords.title == TITLE


@pytest.mark.parametrize(
    "reprint",
    [f"Delta notes: {TITLE}", "Quiet rivers", f"{TITLE} revisited"],
    ids=["not-printed-first", "shorter", "not-next-to-it"],
)
def test_a_later_title_the_first_pages_do_not_print_whole_is_not_taken(reprint):
    got = tag_front_matter(_title_tagger(reprint), _reprinted_title_paper(reprint), rules=True)
    assert got.title_keywords.title == TITLE


def test_a_later_title_printed_elsewhere_on_the_shared_page_is_not_taken():
    # Page 1, read by both windows, prints a heading holding the title's words.
    heading = f"Comment on {TITLE} by A. Ruiz"
    rows = _front(("doc_title", TITLE), ("text", "Ana Ruiz"), ("text", "Cover note"))
    rows += _front(("paragraph_title", heading), ("text", "Funding and thanks"), page=1)
    rows += _front(("abstract", LONG), page=2)
    tagger = _WindowTagger(
        {
            0: [("TITLE", TITLE, 1.0), ("GIVEN", "Ana", 1.0), ("FAMILY", "Ruiz", 1.0)],
            1: [("TITLE", heading, 1.0), ("ABSTRACT", LONG, 1.0)],
        }
    )
    got = tag_front_matter(tagger, rows, rules=True)
    assert got.title_keywords.abstract == LONG
    assert got.title_keywords.title == TITLE
