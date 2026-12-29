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
    rows += _front(
        ("paragraph_title", "Summary"), ("abstract", CUT), ("footer", "Reed Review 4"), page=1
    )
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
    rows[4] = replace(rows[4], text=f"Background {CUT}")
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


# --- an abstract on the last page of its window that is read in part

WHOLE = "We counted the reeds along the quiet rivers of the plain over nine summers."
# The sentence the page breaks off in; the tagger leaves it out where it sees no more of it.
BEGUN = "The reeds grew taller where the water ran slowly and"
ENDED = "the banks were soft, and they thinned where it ran fast."


def _last_page_paper(
    behind: tuple[str, str] | None = None, *, page: int = 1, tail: str = "", ended: str = ENDED
):
    """The abstract, ``tail`` in its box and the box ``behind`` it, before a page break."""
    rows = _front(("doc_title", TITLE), ("text", "Ana Ruiz"))
    rows += _front(("text", "Contact: Ana Ruiz, River Board"), page=page)
    rows += _front(("abstract", f"{WHOLE} {tail}"), *([behind] if behind else []), page=page)
    rows += _front(("footer", "Reed Review 4"), page=page)
    rows += _front(("text", ended), ("text", "The next section of the paper"), page=page + 1)
    return rows


def _last_page_tagger(*later: str):
    head = [("TITLE", TITLE, 1.0), ("GIVEN", "Ana", 1.0), ("FAMILY", "Ruiz", 1.0)]
    return _WindowTagger(
        {0: [*head, ("ABSTRACT", WHOLE, 1.0)], 1: [("ABSTRACT", text, 1.0) for text in later]}
    )


@pytest.mark.parametrize("own_box", [False, True], ids=["same-box", "own-box"])
def test_an_abstract_with_text_left_out_behind_it_is_read_on(own_box):
    paper = _last_page_paper(("text", BEGUN)) if own_box else _last_page_paper(tail=BEGUN)
    tagger = _last_page_tagger(WHOLE, BEGUN, ENDED)
    got = tag_front_matter(tagger, paper, rules=True)
    assert got.title_keywords.abstract == f"{WHOLE} {BEGUN} {ENDED}"
    assert got.title_keywords.title == TITLE
    assert tagger.windows == [0, 1]


@pytest.mark.parametrize(
    ("behind", "tail"),
    [
        (None, ""),
        (None, "Keywords: reeds, rivers"),
        (("text", "Key words: reeds, rivers"), ""),
        (("text", "Palabras clave: juncos, ríos"), ""),
        (("text", "Słowa kluczowe: trzciny, rzeki"), ""),
        (("paragraph_title", "Significance Statement"), ""),
    ],
    ids=[
        "nothing",
        "keywords-in-the-box",
        "keywords",
        "palabras-clave",
        "słowa-kluczowe",
        "heading",
    ],
)
def test_an_abstract_with_nothing_left_out_behind_it_is_not_read_again(behind, tail):
    tagger = _last_page_tagger(WHOLE, ENDED)
    got = tag_front_matter(tagger, _last_page_paper(behind, tail=tail), rules=True)
    assert got.title_keywords.abstract == WHOLE
    assert tagger.windows == [0]


def test_an_abstract_read_again_is_kept_when_the_longer_one_closes_no_sentence():
    # A running head or the keywords, taken with it from the pages that follow.
    tagger = _last_page_tagger(WHOLE, "RIVERS AND REEDS")
    paper = _last_page_paper(("text", "RIVERS AND REEDS"), ended="Reeds line many rivers.")
    got = tag_front_matter(tagger, paper, rules=True)
    assert got.title_keywords.abstract == WHOLE
    assert tagger.windows == [0, 1]


def test_an_abstract_before_the_last_page_of_its_window_is_not_read_again():
    tagger = _last_page_tagger(WHOLE, BEGUN, ENDED)
    got = tag_front_matter(tagger, _last_page_paper(page=0, tail=BEGUN), rules=True)
    assert got.title_keywords.abstract == WHOLE
    assert tagger.windows == [0]


def test_an_abstract_that_started_a_page_earlier_is_not_read_again():
    # The window from its last page would not hold its first words.
    rows = _front(("doc_title", TITLE), ("text", "Ana Ruiz"), ("abstract", CUT))
    rows += _front(("abstract", REST), ("text", BEGUN), page=1)
    rows += _front(("text", "The next section of the paper"), page=2)
    tagger = _WindowTagger(
        {0: [("TITLE", TITLE, 1.0), ("ABSTRACT", CUT, 1.0), ("ABSTRACT", REST, 1.0)]}
    )
    got = tag_front_matter(tagger, rows, rules=True)
    assert got.title_keywords.abstract == f"{CUT} {REST}"
    assert tagger.windows == [0]


def test_an_abstract_read_in_part_stays_without_the_rules():
    tagger = _last_page_tagger(WHOLE, BEGUN, ENDED)
    got = tag_front_matter(tagger, _last_page_paper(tail=BEGUN), rules=False)
    assert got.title_keywords.abstract == WHOLE
    assert tagger.windows == [0]


# --- an abstract with a page of its own

STATEMENT = (
    "The river board gave its permission for the count and no reed was cut for it and the "
    "authors have no other interest in the rivers of the plain to declare here."
)


def _manuscript(*, heading: str = "Abstract", page: int = 2, first: tuple[str, str] | None = None):
    """A title page, notes on the pages after it, and the abstract on a page of its own."""
    head = [("doc_title", TITLE), ("text", "Ana Ruiz"), *([first] if first else [])]
    rows = _front(*head, ("text", STATEMENT))
    for n in range(1, page):
        rows += _front(("text", f"Highlights, part {n}"), page=n)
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


# Six long paragraphs, as a page of a paper's text has them.
TEXT = [("text", f"Part {n}. {STATEMENT} {STATEMENT}") for n in range(6)]


def _late_abstract(*rows, before=TEXT, after=(), tagger=None, rules=True):
    """What is read of a text on page 3 that the tagger takes for an abstract."""
    paper = _front(("doc_title", TITLE), ("text", "Ana Ruiz"))
    paper += _front(*before, page=1)
    paper += _front(*(rows or [("text", LONG)]), ("text", "Keywords: reeds, rivers"), page=2)
    paper += _front(*after, page=3)
    tagger = tagger or _manuscript_tagger(first=None)
    return tag_front_matter(tagger, paper, rules=rules).title_keywords.abstract


def test_an_abstract_without_a_heading_does_not_come_behind_the_text():
    tagger = _manuscript_tagger(first=None)
    assert _late_abstract(tagger=tagger) is None
    assert 2 not in tagger.windows
    assert _late_abstract(before=[("abstract", text) for _, text in TEXT]) is None
    assert _late_abstract(rules=False) == LONG


@pytest.mark.parametrize(
    "before",
    [
        [],
        TEXT[:3],
        # Notes of the title page.
        [("footnote", text) for _, text in TEXT],
        # Lines, not paragraphs.
        [("text", "Ana Ruiz, River Institute, Hollin, 12 Reed Lane")] * 60,
    ],
)
def test_an_abstract_without_a_heading_can_come_behind_notes(before):
    assert _late_abstract(before=before, after=TEXT) == LONG


def test_long_lists_of_names_and_addresses_are_not_the_text():
    names = "Ana Ruiz, Ivo Holt, " * 10
    address = "River Institute, 12 Reed Lane, Hollin, " * 10
    rows = [("text", names), ("text", address)] * 8
    tagger = _WindowTagger(
        {
            0: [
                ("TITLE", TITLE, 1.0),
                *[
                    *[("GIVEN", "Ivo", 1.0), ("FAMILY", "Holt", 1.0)] * 10,
                    *[("AFFILIATION", "River Institute", 1.0)] * 10,
                ]
                * 8,
            ],
            2: [("ABSTRACT", LONG, 1.0)],
        }
    )
    assert _late_abstract(before=rows, tagger=tagger) == LONG


@pytest.mark.parametrize(
    "above",
    [
        *("Abstract", "A B S T R A C T", "Öz", "Tóm tắt"),
        *(TITLE.upper(), f"{TITLE}1", f"{TITLE}: a count over nine summers", "Quiet rivers of the"),
        # With the number of its line.
        *("12 Abstract", "Öz\n12"),
    ],
)
def test_a_heading_or_the_title_starts_the_paper_anew(above):
    assert _late_abstract(("text", above), ("text", LONG)) == LONG
    assert _late_abstract(("header", TITLE), ("text", LONG)) is None


@pytest.mark.parametrize(
    "above",
    [
        "Quiet",
        "Herons of the plain",
        "Rivers of the plain",
        f"Vale N, Holt I (2020) {TITLE}. Reeds 4",
    ],
)
def test_words_of_the_title_or_a_reference_are_not_the_title(above):
    assert _late_abstract(("text", above), ("text", LONG)) is None


def test_the_text_below_an_abstract_does_not_hide_it():
    abstract = f"Background: {LONG}"
    rows = _front(("doc_title", TITLE), ("text", "Ana Ruiz"))
    rows += _front(("text", abstract), *TEXT, page=1)
    tagger = _WindowTagger({0: [("TITLE", TITLE, 1.0)], 1: [("ABSTRACT", abstract, 1.0)]})
    assert tag_front_matter(tagger, rows, rules=True).title_keywords.abstract == abstract


def test_a_heading_in_front_of_the_text_starts_the_paper_anew():
    assert _late_abstract(("text", f"Öz: {LONG}")) == LONG


def test_an_abstract_far_behind_the_title_page_is_found_by_its_heading():
    tagger = _manuscript_tagger(page=4, first=None)
    got = tag_front_matter(tagger, _manuscript(page=4), rules=True)
    assert got.title_keywords.abstract == LONG
    assert "no_abstract" not in got.problems
    assert not got.prints_no_abstract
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
    first = f"Background: {CUT}"
    rows += _front(("text", first), page=1) + _front(("text", REST), page=2)
    rows += _front(("paragraph_title", "Abstract"), ("text", "Nothing more to say."), page=3)
    head = [("TITLE", TITLE, 1.0), ("GIVEN", "Ana", 1.0), ("FAMILY", "Ruiz", 1.0)]
    part = ("ABSTRACT", first, 1.0)
    tagger = _WindowTagger({0: [*head, part], 1: [part, ("ABSTRACT", REST, 1.0)]})
    got = tag_front_matter(tagger, rows, rules=True)
    assert tagger.windows == [0, 3, 1]
    assert got.title_keywords.abstract == f"{first} {REST}"


def test_a_heading_further_down_a_page_does_not_move_the_abstract():
    rows = _manuscript()
    rows[4] = replace(rows[4], label="text", text="A paragraph of the introduction")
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
    rows += _front(("paragraph_title", "Summary"), ("abstract", LONG), page=2)
    tagger = _WindowTagger(
        {
            0: [("TITLE", TITLE, 1.0), ("GIVEN", "Ana", 1.0), ("FAMILY", "Ruiz", 1.0)],
            1: [("TITLE", heading, 1.0), ("ABSTRACT", LONG, 1.0)],
        }
    )
    got = tag_front_matter(tagger, rows, rules=True)
    assert got.title_keywords.abstract == LONG
    assert got.title_keywords.title == TITLE
