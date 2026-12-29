"""Article boundaries on scanned pages (issue #146)."""

from dataclasses import replace

import pytest

from bibr.ocr.types import OcrRegionResult
from bibr.scan.articles import (
    describe,
    is_reference_heading,
    split_articles,
    split_digital_pages,
)
from bibr.scan.page_kind import PageKind

SCAN = PageKind.SCAN
DIGITAL = PageKind.BORN_DIGITAL


def _r(label, content="", bbox=None):
    return OcrRegionResult(
        index=0, native_label=label, label=label, content=content, bbox_2d=bbox or [0, 0, 1, 1]
    )


def _pages(*pages):
    out = []
    for page in pages:
        regions = list(page)
        for i, region in enumerate(regions):
            region.index = i
        out.append(regions)
    return out


def _contents(pages):
    return [[r.content for r in page] for page in pages]


def test_born_digital_paper_is_never_split():
    pages = _pages(
        [_r("reference", "1. Old ref."), _r("doc_title", "A Paper About Things")],
        [_r("text", "Body."), _r("reference", "2. Ref.")],
        [_r("doc_title", "The Next Article Title")],
    )
    split = split_articles(pages, {0: DIGITAL, 1: DIGITAL, 2: DIGITAL})
    assert not split.changed
    assert _contents(split.pages) == _contents(pages)


def test_previous_article_tail_with_references_is_dropped():
    pages = _pages(
        [
            _r("header", "J. Physiol. 1962"),
            _r("text", "...and so we conclude."),
            _r("paragraph_title", "REFERENCES"),
            _r("reference", "Smith, A. (1950). J. Physiol. 3, 1-10."),
            _r("doc_title", "The Action Potential of the Squid Axon"),
            _r("text", "Our own introduction."),
        ],
        [_r("text", "Methods."), _r("reference", "Jones, B. (1955).")],
    )
    split = split_articles(pages, {0: SCAN, 1: SCAN})
    assert _contents(split.pages)[0] == [
        "J. Physiol. 1962",
        "The Action Potential of the Squid Axon",
        "Our own introduction.",
    ]
    assert [r.index for r in split.pages[0]] == [0, 1, 2]
    assert {d.reason for d in split.dropped} == {"previous_article"}
    assert split.title_page == 0


def test_text_before_title_without_references_is_kept():
    pages = _pages(
        [_r("text", "Journal of Things, Vol. 3"), _r("doc_title", "A Paper About Things")],
        [_r("text", "Body.")],
    )
    split = split_articles(pages, {0: SCAN, 1: SCAN})
    assert not split.changed


def test_floats_above_the_title_are_dropped():
    pages = _pages(
        [
            _r("image", "", [100, 50, 900, 300]),
            _r("figure_title", "Fig. 4. From the previous article.", [100, 310, 900, 330]),
            _r("doc_title", "A Paper About Things", [100, 400, 900, 440]),
            _r("image", "", [100, 600, 900, 800]),
        ],
    )
    split = split_articles(pages, {0: SCAN})
    assert [r.native_label for r in split.pages[0]] == ["doc_title", "image"]
    assert {d.reason for d in split.dropped} == {"float_above_title"}


def test_next_article_after_references_is_dropped():
    pages = _pages(
        [_r("doc_title", "A Paper About Things"), _r("text", "Body.")],
        [
            _r("paragraph_title", "References"),
            _r("reference", "1. A ref."),
            _r("doc_title", "Another Unrelated Article"),
            _r("text", "Its byline and abstract."),
            _r("footer", "Page 2"),
        ],
        [_r("text", "More of the next article."), _r("reference", "1. Its ref.")],
    )
    split = split_articles(pages, {0: SCAN, 1: SCAN, 2: SCAN})
    assert _contents(split.pages) == [
        ["A Paper About Things", "Body."],
        ["References", "1. A ref.", "Page 2"],
        [],
    ]
    assert split.next_article_at == (1, 2)
    assert {d.reason for d in split.dropped} == {"next_article"}


def test_doc_title_before_references_does_not_split():
    # A mislabelled section heading in the body: the paper's references are
    # not printed yet, so it cannot be the next article.
    pages = _pages(
        [_r("doc_title", "A Paper About Things"), _r("text", "Body.")],
        [_r("doc_title", "Experimental Procedures"), _r("text", "Methods.")],
        [_r("reference", "1. A ref.")],
    )
    split = split_articles(pages, {0: SCAN, 1: SCAN, 2: SCAN})
    assert not split.changed


def test_appendix_after_references_is_not_a_new_article():
    pages = _pages(
        [_r("doc_title", "A Paper About Things"), _r("reference", "1. A ref.")],
        [_r("doc_title", "Appendix A. Derivations"), _r("text", "Math.")],
    )
    split = split_articles(pages, {0: SCAN, 1: SCAN})
    assert not split.changed


def test_reply_in_a_discussion_item_is_not_a_new_article():
    pages = _pages(
        [_r("doc_title", "A Paper About Things"), _r("reference", "1. A ref.")],
        [_r("doc_title", "Reply to the Discussants"), _r("reference", "1. Reply ref.")],
    )
    for title in (
        "Reply to the Discussants",
        "Author's Reply",
        "Response to Smith",
        "Remarks on Comments of Prof. Flohn",
    ):
        pages[1][0].content = title
        assert not split_articles(pages, {0: SCAN, 1: SCAN}).changed, title


def test_born_digital_cover_sheet_before_a_scan():
    # A repository cover sheet repeats the title; the paper starts on the scan.
    pages = _pages(
        [_r("doc_title", "A Paper About Things"), _r("text", "Downloaded from a repository.")],
        [
            _r("text", "...end of the previous paper."),
            _r("reference", "Old, A. (1950)."),
            _r("doc_title", "A Paper About Things"),
            _r("text", "Introduction."),
        ],
        [_r("reference", "1. Our ref.")],
    )
    split = split_articles(pages, {0: DIGITAL, 1: SCAN, 2: SCAN})
    assert _contents(split.pages) == [
        ["A Paper About Things", "Downloaded from a repository."],
        ["A Paper About Things", "Introduction."],
        ["1. Our ref."],
    ]


def test_no_title_on_the_first_scanned_pages_leaves_the_paper_alone():
    pages = _pages(
        [_r("text", "Body.")],
        [_r("reference", "1. Ref.")],
        [_r("doc_title", "Another Article Entirely")],
    )
    split = split_articles(pages, {0: SCAN, 1: SCAN, 2: SCAN})
    assert not split.changed


def test_reference_headings_in_other_languages():
    for heading in ("Références", "BIBLIOGRAFÍA", "Literaturverzeichnis", "Список литературы"):
        assert is_reference_heading(heading), heading
    assert not is_reference_heading("Results")


def test_describe_names_reasons_and_pages():
    pages = _pages(
        [_r("doc_title", "A Paper About Things"), _r("reference", "1. A ref.")],
        [_r("doc_title", "Another Unrelated Article"), _r("text", "x")],
    )
    split = split_articles(pages, {0: SCAN, 1: SCAN})
    assert describe(split) == (
        "Dropped 2 regions of neighbouring articles from scanned pages: the next article (pages 2)"
    )


# --- born-digital PDFs that a journal cut from whole pages of its issue ---

_OWN = [
    _r("doc_title", "Fever after a Walk in the Wet Meadow"),
    _r("text", "Ada Quill, Bo Tern, Cem Ruff"),
    _r("text", "We report three patients."),
]
_TAIL = [
    _r("text", "and the larvae were gone after a week."),
    _r("reference_content", "1. Moss A. Larvae. J Bog. 2019;1:2-3."),
    _r("reference_content", "2. Fern B. Bogs. J Bog. 2020;2:4-5."),
    _r("text", "Address for correspondence: Dee Moss, Institute of Bogs"),
]
_LIST = [
    _r("paragraph_title", "References"),
    _r("reference_content", "1. Reed C. Meadows. J Bog. 2021;3:6-7."),
]
_NEXT = [
    _r("doc_title", "Rash after Eating Raw Sorrel"),
    _r("text", "Eli Wren, Fay Stork"),
    _r("text", "Raw sorrel can cause a rash."),
]


def _digital(*pages):
    return _pages(*([replace(region) for region in page] for page in pages))


def test_the_end_of_the_article_before_is_dropped_from_a_digital_paper():
    head, foot = _r("header", "RESEARCH LETTERS"), _r("footer", "J Bog, Vol. 7")
    pages = _digital([head, *_TAIL, *_OWN, foot], [_r("text", "Methods."), *_LIST])

    split = split_digital_pages(pages)

    assert _contents(split.pages)[0] == [r.content for r in (head, *_OWN, foot)]
    assert [r.index for r in split.pages[0]] == [0, 1, 2, 3, 4]
    assert split.pages[1] == pages[1]
    assert {d.reason for d in split.dropped} == {"previous_article"}
    assert describe(split, "") == (
        "Dropped 4 regions of neighbouring articles: the previous article's tail (pages 1)"
    )


def test_the_start_of_the_next_article_is_dropped_from_a_digital_paper():
    foot = _r("footer", "J Bog, Vol. 7")
    pages = _digital(_OWN, [_r("text", "Methods."), *_LIST, *_NEXT, foot])

    split = split_digital_pages(pages)

    assert split.pages[0] == pages[0]
    assert _contents(split.pages)[1] == ["Methods.", *(r.content for r in (*_LIST, foot))]
    assert {d.reason for d in split.dropped} == {"next_article"}


def test_both_neighbours_of_a_short_letter_are_dropped():
    split = split_digital_pages(_digital([*_TAIL, *_OWN], [*_LIST, *_NEXT]))
    assert _contents(split.pages) == [[r.content for r in _OWN], [r.content for r in _LIST]]


@pytest.mark.parametrize(
    "page",
    [
        [*_TAIL, *_OWN, *_LIST, *_NEXT],
        # Which of two whole letters is the paper?
        [*_OWN, *_LIST, *_NEXT, *_LIST],
        [_r("doc_title", "RESEARCH LETTERS"), *_TAIL, *_OWN, *_LIST],
    ],
)
def test_a_file_of_one_page_is_left_alone(page):
    assert not split_digital_pages(_digital(page)).changed


def test_a_page_head_that_was_taken_for_a_title_goes_with_the_article_before():
    head = _r("doc_title", "RESEARCH LETTERS")
    split = split_digital_pages(_digital([head, *_TAIL, *_OWN], _LIST))
    assert _contents(split.pages)[0] == [r.content for r in _OWN]


def test_the_name_of_a_section_over_the_next_title_goes_too():
    page = [*_LIST, _r("paragraph_title", "COMMENT LETTERS"), *_NEXT]
    split = split_digital_pages(_digital(_OWN, page))
    assert _contents(split.pages)[1] == [r.content for r in _LIST]


@pytest.mark.parametrize(
    "authors",
    [
        "Eli Wren, Fay Stork",
        "Eli Wren and Fay Stork",
        "Eli J. Wren,1,2 Fay Stork-Lark,1* Jo van der Tern2",
        "Eli Wren a, Fay Stork b",
        "ELI WREN; FAY STORK",
        "Eli Wren, MD, PhD",
    ],
)
def test_a_title_over_its_authors_starts_another_article(authors):
    page = [*_LIST, _NEXT[0], _r("text", authors), _NEXT[2]]
    split = split_digital_pages(_digital(_OWN, page))
    assert _contents(split.pages)[1] == [r.content for r in _LIST]


@pytest.mark.parametrize(
    "line",
    [
        "The first letter went to all head teachers.",
        "Raw sorrel, sea kale and rock samphire",
        "Abstract",
        "Eli Wren",
        "Age, Gender, Income",
        "Blood Pressure, Age, Gender",
        "MD, PhD",
        "Editors: Eli Wren, Fay Stork",
        "DURATION OF THE FEVER, WARDS OF THE CLINIC",
        "Wren E. Sorrel. Lancaster, Fen Press",
        "Institute of Bogs, Fen School",
        "Fen School Institute Number Six West, Muddle Reed",
        "",
    ],
)
def test_a_title_over_other_text_is_a_part_of_the_paper(line):
    later = [_r("doc_title", "Letters Sent to the Head Teachers"), _r("text", line)]
    assert not split_digital_pages(_digital(_OWN, [*_LIST, *later])).changed


def test_a_title_over_other_text_starts_an_article_if_affiliations_follow():
    page = [*_LIST, _NEXT[0], _r("text", "Eli Wren, for the Sorrel Group"), *_PLAIN_NEXT[2:]]
    split = split_digital_pages(_digital(_OWN, page))
    assert _contents(split.pages)[1] == [r.content for r in _LIST]


def test_affiliations_far_below_a_title_say_nothing():
    lines = ["Sent by post", "in the spring", "to 40 schools.", _AFFILIATIONS]
    later = [_r("doc_title", "Forms used in the interviews"), *(_r("text", x) for x in lines)]
    assert not split_digital_pages(_digital(_OWN, [*_LIST, *later])).changed


def test_one_author_under_a_plain_heading_is_enough_with_affiliations():
    page = [*_LIST, _PLAIN_NEXT[0], _r("text", "Eli Wren"), *_PLAIN_NEXT[2:]]
    split = split_digital_pages(_digital(_OWN, page))
    assert _contents(split.pages)[1] == [r.content for r in _LIST]


@pytest.mark.parametrize(
    "title",
    [
        "EID Podcast\nLife in the Fen",
        "The Public Health Image Library",
        "Sorrel: etymologia revisited",
    ],
)
def test_a_filler_is_known_by_its_name(title):
    page = [*_LIST, _r("doc_title", title), _r("text", "Listen to our talk about fens.")]
    split = split_digital_pages(_digital(_OWN, page))
    assert _contents(split.pages)[1] == [r.content for r in _LIST]


@pytest.mark.parametrize(
    "later",
    [
        _r("doc_title", "All episodes of the EID podcast that we heard"),
        _r("text", "We thank the makers of etymologia for the word."),
    ],
)
def test_other_text_about_a_filler_stays(later):
    page = [*_LIST, later, _r("text", "It was fun.")]
    assert not split_digital_pages(_digital(_OWN, page)).changed


@pytest.mark.parametrize(
    "entry",
    ["2. Sedge D. Ponds. J Bog. 2022;4:8-9.", "12. Sedge D. Ponds.", "Sedge D. (2022). Ponds."],
)
def test_a_notice_within_the_reference_list_ends_nothing(entry):
    page = [*_LIST, *_NEXT, _r("reference_content", entry)]
    assert not split_digital_pages(_digital(_OWN, page)).changed


@pytest.mark.parametrize(
    "first",
    [
        _r("reference_content", "1. Sedge D. Ponds."),
        _r("reference_content", "[1] Sedge D. Ponds."),
        _r("reference_content", "1 Sedge D. Ponds."),
        _r("paragraph_title", "References"),
    ],
)
def test_a_next_article_can_have_references_of_its_own(first):
    page = [*_LIST, *_NEXT, first, _r("reference_content", "2. Reed C. Lakes.")]
    split = split_digital_pages(_digital(_OWN, page))
    assert _contents(split.pages)[1] == [r.content for r in _LIST]


def test_an_article_on_a_page_of_its_own_stays():
    # Nobody cuts a PDF like that. It is a comment that belongs to the paper.
    assert not split_digital_pages(_digital(_OWN, _LIST, _NEXT)).changed


def test_a_page_foot_between_a_title_and_its_authors_is_passed_over():
    page = [*_LIST, _NEXT[0], _r("footer", "J Bog, Vol. 7"), *_NEXT[1:]]
    split = split_digital_pages(_digital(_OWN, page))
    assert _contents(split.pages)[1] == [*(r.content for r in _LIST), "J Bog, Vol. 7"]


def test_pages_with_nothing_but_pictures_are_the_papers_own():
    pages = _digital(_OWN, [*_LIST, *_NEXT], [_r("header", "J Bog"), _r("image")])
    assert not split_digital_pages(pages).changed
    empty = _digital(_OWN, [*_LIST, *_NEXT], [_r("header", "J Bog"), _r("footer", "3")], [])
    assert split_digital_pages(empty).changed


_PLAIN_NEXT = [
    _r("paragraph_title", "Rash after Eating Raw Sorrel"),
    _r("text", "Eli Wren, Fay Stork"),
    _r(
        "text",
        "Author affiliations: Institute of Bogs, Muddle (E. Wren); Fen School, Reed (F. Stork)",
    ),
    _r("text", "Raw sorrel can cause a rash."),
]


def test_a_plain_heading_over_authors_with_affiliations_is_a_title():
    own = [
        _r("paragraph_title", "Fever after a Walk in the Wet Meadow"),
        _r("text", "Ada Quill, Bo Tern"),
        _r("text", "Authors’ affiliations: Institute of Bogs, Muddle"),
    ]
    split = split_digital_pages(_digital([*_TAIL, *own], [*_LIST, *_PLAIN_NEXT]))
    assert _contents(split.pages) == [[r.content for r in own], [r.content for r in _LIST]]


def test_the_authors_under_a_plain_heading_can_fill_two_regions():
    page = [*_LIST, *_PLAIN_NEXT[:2], _r("text", "Gil Finch"), *_PLAIN_NEXT[2:]]
    split = split_digital_pages(_digital(_OWN, page))
    assert _contents(split.pages)[1] == [r.content for r in _LIST]


_AFFILIATIONS = "Author affiliations: Institute of Bogs, Muddle (A. Quill)"


@pytest.mark.parametrize(
    "lines",
    [
        ["Eli Wren, Fay Stork", "Raw sorrel can cause a rash."],
        ["Eli Wren, Fay Stork", "Affiliations: see below"],
        # The paper's own end matter.
        ["Accepted for publication: May 5, 2026.", _AFFILIATIONS],
        ["The authors thank the shepherds", "of the meadow", "for their time.", _AFFILIATIONS],
    ],
)
def test_a_plain_heading_over_other_text_is_a_part_of_the_paper(lines):
    later = [_r("paragraph_title", "Article information"), *(_r("text", line) for line in lines)]
    assert not split_digital_pages(_digital(_OWN, [*_LIST, *later])).changed


def _at(region, *box):
    return replace(region, bbox_2d=list(box))


def _last_page_with_a_picture(reference_box, picture_box, title_box):
    return [
        _at(_r("footer", "J Bog, Vol. 7"), 100, 950, 900, 970),
        _at(_LIST[1], *reference_box),
        _at(_r("image"), *picture_box),
        _at(_r("vision_footnote", "First printed in 2006"), *picture_box),
        _at(_r("doc_title", "etymologia revisited Sorrel"), *title_box),
        _at(_r("text", "Sorrel comes from an old word for sour."), 400, 560, 900, 800),
    ]


def test_the_picture_of_a_filler_goes_with_it():
    page = _last_page_with_a_picture(
        (100, 100, 480, 400), (100, 560, 380, 900), (400, 500, 900, 550)
    )
    assert _contents(split_digital_pages(_digital(_OWN, page)).pages)[1] == [
        "J Bog, Vol. 7",
        _LIST[1].content,
    ]


@pytest.mark.parametrize(
    ("reference_box", "picture_box"),
    [
        # In the column beside the next article, under the references.
        ((100, 100, 480, 500), (100, 520, 480, 900)),
        # Over the next title.
        ((100, 100, 480, 200), (100, 210, 900, 480)),
    ],
)
def test_the_last_picture_of_the_paper_stays(reference_box, picture_box):
    title_box = (520, 100, 900, 150) if picture_box[3] == 900 else (520, 500, 900, 550)
    page = _last_page_with_a_picture(reference_box, picture_box, title_box)
    assert _contents(split_digital_pages(_digital(_OWN, page)).pages)[1] == [
        "J Bog, Vol. 7",
        _LIST[1].content,
        "",
        "First printed in 2006",
    ]


def test_references_of_the_article_before_do_not_make_the_paper_the_next_one():
    # The paper's own title follows them.
    split = split_digital_pages(_digital([*_TAIL, *_OWN], [_r("text", "Methods.")]))
    assert _contents(split.pages) == [[r.content for r in _OWN], ["Methods."]]


@pytest.mark.parametrize(
    "above",
    [
        [_r("text", "A long note on how the journal reviews its papers.")],
        # "Cite this article as" in the side column.
        [_r("reference_content", "Quill A, Tern B, Ruff C. Fever. J Bog. 2026;7:1-2.")],
    ],
)
def test_other_text_above_the_title_of_a_digital_paper_stays(above):
    pages = _digital([*above, *_OWN], _LIST)
    assert not split_digital_pages(pages).changed


@pytest.mark.parametrize(
    "pages",
    [
        # A box of the paper before its references, and a supplement behind them.
        [_OWN, [_r("doc_title", "Research in context"), *_LIST]],
        [_OWN, [*_LIST, _r("doc_title", "Forms used in the interviews")], [_r("text", "Form 1")]],
        [_OWN, [*_LIST, _r("doc_title", "Appendix A: all questions")]],
        [_OWN, [*_LIST, _r("doc_title", "2416 S7. Supplementary figure of the meadow")]],
        # Page heads: over a page of references, and over their next column.
        [_OWN, _LIST, [_r("doc_title", "GENERAL MANAGEMENT"), _r("text", "42."), *_LIST]],
        [
            _OWN,
            _LIST,
            [_r("header", "3"), _r("doc_title", "GENERAL MANAGEMENT"), _r("text", "Declarations")],
        ],
        [_OWN, [*_LIST, _r("doc_title", "JOURNAL OF BOGS"), _TAIL[2]]],
        # No reference list: nothing says that the paper has ended.
        [_OWN, [_r("text", "Discussion."), *_NEXT]],
    ],
)
def test_a_later_title_in_a_digital_paper_stays(pages):
    assert not split_digital_pages(_digital(*pages)).changed


@pytest.mark.parametrize(
    "again",
    [
        [_r("doc_title", "Fever after a walk in the\nwet meadow")],
        # Over the names of its reviewers.
        [
            _r("doc_title", "Fever after a walk in the\nwet meadow"),
            _r("text", "Eli Wren, Fay Stork"),
        ],
        [_r("doc_title", "Лихорадка после прогулки по лугу"), _r("text", "А. Квилл, Б. Терн")],
        [
            _r("doc_title", "Fieber nach einem Gang durch die Wiese"),
            _r("text", "A. Quill, B. Tern"),
        ],
        [
            _r("doc_title", "Fieber nach einem Gang durch die Wiese"),
            _r("text", "Zusammenfassung"),
            _r("text", "Wir berichten über drei Kranke."),
        ],
    ],
)
@pytest.mark.parametrize(
    "opening",
    [
        _OWN,
        # A second title between the first and the authors, and a page head as the title.
        [_OWN[0], _r("doc_title", "Three patients of one summer"), *_OWN[1:]],
        [_r("doc_title", "ORIGINAL ARTICLE"), _r("text", "Received in May"), *_OWN],
    ],
)
def test_the_papers_own_title_behind_its_references_stays(opening, again):
    # Printed once more to cite it, or for its abstract in another language.
    assert not split_digital_pages(_digital(opening, [*_LIST, *again])).changed


def test_a_next_article_by_one_of_the_authors_is_still_another_one():
    again = [_NEXT[0], _r("text", "Ada Quill, Fay Stork"), _NEXT[2]]
    split = split_digital_pages(_digital(_OWN, [*_LIST, *again]))
    assert _contents(split.pages)[1] == [r.content for r in _LIST]


def test_references_of_the_article_before_do_not_end_the_paper():
    # The letter has none of its own, so nothing says where it ends.
    end = [_r("text", "They are well."), *_NEXT]
    split = split_digital_pages(_digital([*_TAIL, *_OWN], end))
    assert _contents(split.pages) == [[r.content for r in _OWN], [r.content for r in end]]


def test_a_next_article_is_dropped_when_the_first_page_has_no_title():
    split = split_digital_pages(_digital([_r("text", "To the Editor:")], [*_LIST, *_NEXT]))
    assert _contents(split.pages)[1] == [r.content for r in _LIST]


@pytest.mark.parametrize("scanned", [{0}, {1}, {0, 1}])
def test_scanned_pages_are_left_to_the_step_for_scans(scanned):
    pages = _digital([*_TAIL, *_OWN], [*_LIST, *_NEXT])
    split = split_digital_pages(pages, scanned)
    assert [len(page) for page in split.pages] == [
        7 if 0 in scanned else 3,
        5 if 1 in scanned else 2,
    ]


def test_a_digital_file_without_text_is_unchanged():
    assert not split_digital_pages([]).changed
    assert not split_digital_pages(_digital([_r("image")], [])).changed


def test_previous_article_section_heading_mislabeled_doc_title_does_not_drop_real_article():
    pages = _pages(
        [
            _r("header", "J. Physiol. 1962"),
            _r("doc_title", "Concluding Remarks"),
            _r("text", "...and so the previous study ends."),
            _r("paragraph_title", "References"),
            _r("reference", "Old, A. (1950). J. Physiol. 3, 1-10."),
            _r("doc_title", "The Action Potential of the Squid Axon"),
            _r("text", "Our own introduction."),
        ],
        [
            _r("text", "Methods and results."),
            _r("paragraph_title", "References"),
            _r("reference", "Jones, B. (1955)."),
        ],
    )
    split = split_articles(pages, {0: SCAN, 1: SCAN})
    assert _contents(split.pages) == [
        ["J. Physiol. 1962", "The Action Potential of the Squid Axon", "Our own introduction."],
        ["Methods and results.", "References", "Jones, B. (1955)."],
    ]
    assert {d.reason for d in split.dropped} == {"previous_article"}
    assert split.title_page == 0
    assert split.next_article_at is None


def test_arbitrary_previous_article_page0_doc_title_does_not_drop_real_article():
    # Even a non-section subheading of the previous article mislabeled doc_title on page 0
    # must be treated as previous_article tail, NOT drop the real paper as next_article!
    pages = _pages(
        [
            _r("doc_title", "Binding Kinetics Under Thermal Stress"),
            _r("text", "...thermal stress reduced affinity."),
            _r("paragraph_title", "References"),
            _r("reference", "Old, A. (1950). Prev Ref."),
            _r("doc_title", "The Action Potential of the Squid Axon"),
            _r("text", "Our own introduction."),
        ],
        [_r("text", "Methods and results.")],
        [
            _r("paragraph_title", "References"),
            _r("reference", "Jones, B. (1955). Our Ref."),
            _r("doc_title", "Another Unrelated Next Article"),
            _r("text", "Next article body."),
        ],
    )
    split = split_articles(pages, {0: SCAN, 1: SCAN, 2: SCAN})
    assert _contents(split.pages) == [
        ["The Action Potential of the Squid Axon", "Our own introduction."],
        ["Methods and results."],
        ["References", "Jones, B. (1955). Our Ref."],
    ]
    assert {d.reason for d in split.dropped} == {"previous_article", "next_article"}
    assert split.title_page == 0
    assert split.next_article_at == (2, 2)


def test_previous_article_page0_tail_spilling_into_page1_real_title_is_preserved():
    pages = _pages(
        [
            _r("text", "...end of the previous article."),
            _r("doc_title", "Binding Kinetics Under Thermal Stress"),
            _r("reference", "Old, A. (1950). Prev Ref."),
        ],
        [
            _r("doc_title", "The Action Potential of the Squid Axon"),
            _r("text", "Our own introduction."),
        ],
        [
            _r("text", "Our results."),
            _r("reference", "Jones, B. (1955). Our Ref."),
        ],
    )
    split = split_articles(pages, {0: SCAN, 1: SCAN, 2: SCAN})
    assert _contents(split.pages) == [
        [],
        ["The Action Potential of the Squid Axon", "Our own introduction."],
        ["Our results.", "Jones, B. (1955). Our Ref."],
    ]
    assert {d.reason for d in split.dropped} == {"previous_article"}
    assert split.title_page == 1
