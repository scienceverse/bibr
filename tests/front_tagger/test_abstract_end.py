"""Reading an abstract on to where the page ends it: past a box, a column or a page break."""

from __future__ import annotations

from dataclasses import replace

import pytest

from bibr.front_tagger.assemble import assemble
from bibr.front_tagger.contract import build_tagger_input

from .helpers import label, regions

TITLE = "Quiet rivers of the plain"
OPENING = (
    "We counted the reeds along the quiet rivers of the plain over nine summers and found "
    "that the reeds grew taller where the water ran slowly"
)
REST = "and the banks were soft, and that they thinned where the water ran fast."
WHOLE = "We counted the reeds along the quiet rivers of the plain over nine summers."
BODY = "Reeds line the rivers of the plain, and nobody had counted them before this study."
PORTUGUESE = (
    "Contamos os juncos ao longo dos rios da planície durante nove verões e verificamos que os "
    "juncos cresciam mais onde a água corria devagar"
)
INTRODUCTION = [("paragraph_title", "1. Introduction"), ("text", BODY, 0.24, 0.85)]
BOX = [
    ("paragraph_title", "STRENGTHS AND LIMITATIONS OF THIS STUDY", 0.61, 0.92),
    ("text", "⇒ The reeds were counted by hand in every summer of the study.", 0.61, 0.92),
]


def _page(page, *rows):
    """Regions down one page: ``(label, text)``, with the column's edges where they matter."""
    return [
        replace(region, x0=row[2], x1=row[3]) if len(row) > 2 else region
        for region, row in zip(regions(*(row[:2] for row in rows), page=page), rows, strict=True)
    ]


def _abstract(first, second=(), *spans, full=False):
    """The abstract read from two pages; the last box of a ``full`` one ends at its foot."""
    rows = [*_page(0, *first), *_page(1, *second)]
    if full:
        rows[len(first) - 1] = replace(rows[len(first) - 1], y1=0.92)
    inp = build_tagger_input(rows)
    tags = label(inp, *spans)
    got = assemble(inp, tags, [1.0] * len(tags), rules=True).title_keywords.abstract
    return " ".join(got.split())


def _titled(*spans):
    return ("TITLE", TITLE), *spans


def test_an_abstract_goes_on_at_the_top_of_the_next_page():
    first = [
        ("doc_title", TITLE),
        ("abstract", OPENING, 0.17, 0.82),
        ("footnote", "*Correspondence: Nora Vale, Reed Institute, York."),
    ]
    second = [("header", "Vale et al."), ("text", REST, 0.17, 0.82), *INTRODUCTION]
    assert _abstract(first, second, *_titled(("ABSTRACT", OPENING))) == f"{OPENING} {REST}"


def test_a_sidebar_beside_the_rest_is_no_part_of_it():
    first = [
        ("text", "Data availability: Some or all", 0.05, 0.3),
        ("doc_title", TITLE, 0.32, 0.94),
        ("abstract", OPENING, 0.32, 0.94),
    ]
    second = [
        ("text", "of the data used in this study can be had from the authors.", 0.05, 0.3),
        ("text", REST, 0.32, 0.94),
        *INTRODUCTION,
    ]
    assert _abstract(first, second, *_titled(("ABSTRACT", OPENING))) == f"{OPENING} {REST}"


def test_an_abstract_in_the_right_column_goes_on_in_the_left_one_of_the_next_page():
    first = [
        ("doc_title", TITLE),
        ("paragraph_title", "Abstract", 0.52, 0.6),
        ("abstract", OPENING, 0.52, 0.92),
    ]
    second = [
        ("text", REST, 0.08, 0.48),
        ("paragraph_title", "1. Introduction", 0.08, 0.2),
        ("text", BODY, 0.08, 0.48),
    ]
    spans = _titled(("ABSTRACT", OPENING))
    assert _abstract(first, second, *spans) == f"{OPENING} {REST}"
    # On its own page, the left column is beside it.
    assert _abstract(first + second, [], *spans) == OPENING


@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize("on_next_page", [True, False])
def test_an_abstract_goes_on_behind_a_box(on_next_page, tagged):
    last = "Conclusions Slow water makes tall reeds, and soft banks keep them standing."
    first = [("doc_title", TITLE), ("abstract", OPENING, 0.24, 0.57), *BOX]
    rest = [("text", REST, 0.61, 0.91), ("text", last, 0.61, 0.91), *INTRODUCTION]
    spans = [("ABSTRACT", OPENING)]
    if tagged:
        spans += [("ABSTRACT", text) for _, text, *_ in [*BOX, *rest[:2]]]
    pages = (first, rest) if on_next_page else (first + rest, [])
    assert _abstract(*pages, *_titled(*spans)) == f"{OPENING} {REST} {last}"


def test_the_names_between_two_halves_of_an_abstract_do_not_end_it():
    # The first half stands beside a picture above the title in the order of the page.
    rows = [
        ("abstract", OPENING, 0.08, 0.61),
        ("doc_title", TITLE),
        ("text", "Nora Vale and Ivo Holt"),
        ("paragraph_title", "ACCESS"),
        ("abstract", REST, 0.08, 0.92),
        *INTRODUCTION,
    ]
    names = [("GIVEN", "Nora"), ("FAMILY", "Vale"), ("GIVEN", "Ivo"), ("FAMILY", "Holt")]
    spans = [("ABSTRACT", OPENING), ("TITLE", TITLE), *names, ("ABSTRACT", REST)]
    assert _abstract(rows, [], *spans) == f"{OPENING} {REST}"


@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize("start", [OPENING, WHOLE])
def test_what_stands_under_abstract_continued_belongs_to_it(start, tagged):
    conclusion = "CONCLUSIONS AND RELEVANCE In this study of reeds, slow water made them tall."
    rest = REST if start is OPENING else conclusion
    trial = "TRIAL REGISTRATION Norland Register Identifier: NR0001"
    journal = "Reed Journal Open. 2026;9(12):e26. doi:10.1000/reed.26"
    first = [
        ("doc_title", TITLE),
        ("paragraph_title", "Abstract"),
        ("text", start, 0.07, 0.65),
        ("text", "(continued)", 0.59, 0.65),
        ("paragraph_title", "Key Points", 0.69, 0.76),
        ("text", "Question Do reeds grow taller where the water runs slowly?", 0.69, 0.91),
    ]
    second = [
        ("header", "Reed Journal Open"),
        ("paragraph_title", "Abstract (continued)", 0.07, 0.17),
        ("text", rest, 0.07, 0.63),
        ("text", trial, 0.07, 0.44),
        ("text", journal, 0.07, 0.5),
        ("paragraph_title", "Introduction", 0.07, 0.18),
        ("text", BODY, 0.07, 0.64),
    ]
    spans = [("ABSTRACT", start)]
    if tagged:
        spans += [("ABSTRACT", "(continued)"), ("ABSTRACT", rest)]
    spans += [("JOURNAL", "Reed Journal Open."), ("DOI", "10.1000/reed.26")]
    assert _abstract(first, second, *_titled(*spans)) == f"{start} {rest} {trial}"


def test_the_text_above_the_first_heading_of_the_next_page_still_belongs_to_it():
    further = "Further counts may show whether the herons follow the reeds in dry summers."
    first = [("doc_title", TITLE, 0.32, 0.94), ("text", WHOLE, 0.32, 0.94)]
    second = [
        ("text", "Funding: The Reed Fund paid for this study and had no part in it.", 0.05, 0.3),
        ("text", further, 0.32, 0.92),
        ("paragraph_title", "Author summary", 0.34, 0.49),
        ("text", BODY, 0.33, 0.92),
    ]
    spans = _titled(("ABSTRACT", WHOLE))
    assert _abstract(first, second, *spans, full=True) == f"{WHOLE} {further}"
    # Where the page has room left, the abstract is finished.
    assert _abstract(first, second, *spans) == WHOLE


@pytest.mark.parametrize("word", ["mRNA", "The"])
def test_a_sentence_that_opens_behind_an_abstract_does_not_go_on_with_it(word):
    first = [
        ("doc_title", TITLE),
        ("abstract", OPENING),
        ("text", f"{word} of the reeds was read."),
    ]
    assert _abstract(first, [], *_titled(("ABSTRACT", OPENING))) == OPENING


def test_a_drop_cap_on_the_next_page_ends_it():
    first = _page(0, ("doc_title", TITLE), ("abstract", WHOLE, 0.17, 0.82))
    second = _page(1, ("text", BODY, 0.17, 0.82), ("paragraph_title", "Introduction"))
    for styled, read in ((None, f"{WHOLE} {BODY}"), (f"R<sup>eeds</sup>{BODY[5:]}", WHOLE)):
        rows = [first[0], replace(first[1], y1=0.92), replace(second[0], styled=styled), second[1]]
        inp = build_tagger_input(rows)
        tags = label(inp, *_titled(("ABSTRACT", WHOLE)))
        got = assemble(inp, tags, [1.0] * len(tags), rules=True).title_keywords.abstract
        assert got == read


def test_a_text_that_goes_on_box_after_box_is_read_on_for_a_dozen():
    parts = [f"and in river {n} the reeds grew" for n in range(40)]
    first = [("doc_title", TITLE), ("abstract", OPENING), *(("text", part) for part in parts)]
    got = _abstract(first, [], *_titled(("ABSTRACT", OPENING)))
    assert got == " ".join([OPENING, *parts[:12]])


@pytest.mark.parametrize(
    ("rows", "keywords"),
    [
        # The first language, with the second one behind it.
        ([("text", f"Abstract: {WHOLE} {BODY}"), *INTRODUCTION], PORTUGUESE),
        ([("text", "keywords: reeds, rivers, herons"), *INTRODUCTION], OPENING),
    ],
)
def test_what_was_cut_off_is_not_read_on_again(rows, keywords):
    first = [("doc_title", TITLE), ("paragraph_title", "Abstract"), ("text", keywords)]
    tagged = [text.removeprefix("Abstract: ") for _, text, *_ in rows[:1]]
    spans = [("ABSTRACT", keywords), *(("ABSTRACT", text) for text in tagged)]
    assert _abstract(first, rows, *_titled(*spans), full=True) == keywords


def test_the_headed_parts_of_an_abstract_go_on_to_the_introduction():
    meaning = "This study will show which rivers need softer banks before the next dry summer."
    first = [
        ("doc_title", TITLE, 0.32, 0.94),
        ("paragraph_title", "Methods", 0.32, 0.4),
        ("text", WHOLE, 0.32, 0.94),
    ]
    second = [
        ("paragraph_title", "Discussion", 0.32, 0.43),
        ("text", meaning, 0.32, 0.92),
        ("paragraph_title", "Trial registration", 0.32, 0.47),
        ("text", "Norland Trial Register (NR0001).", 0.32, 0.71),
        ("paragraph_title", "Introduction", 0.32, 0.43),
        ("text", BODY, 0.32, 0.94),
    ]
    spans = _titled(("ABSTRACT", "Methods"), ("ABSTRACT", WHOLE))
    assert _abstract(first, second, *spans, full=True) == (
        f"Methods {WHOLE} Discussion {meaning} Trial registration Norland Trial Register (NR0001)."
    )


@pytest.mark.parametrize(
    ("start", "second"),
    [
        # The paper's text begins without a heading.
        (OPENING, [("text", BODY, 0.17, 0.82), ("text", REST, 0.17, 0.82)]),
        (WHOLE, [("text", BODY, 0.17, 0.82), ("paragraph_title", "Methods")]),
        # A list of keywords.
        (
            OPENING,
            [("paragraph_title", "Keywords"), ("text", "reeds, rivers, herons, banks, stems")],
        ),
        # The box goes on, not the abstract.
        (
            OPENING,
            [
                *BOX[:1],
                ("text", "⇒ The reeds were counted by hand in all the", 0.61, 0.92),
                ("text", "summers of the study, and the herons were counted as well.", 0.61, 0.92),
            ],
        ),
        # A section behind the box.
        (WHOLE, [*BOX, ("paragraph_title", "Methods"), ("text", f"Conclusions: {BODY}")]),
        # The end of a summary for the public.
        (
            WHOLE,
            [
                ("paragraph_title", "Plain Language Summary"),
                ("text", "Reeds are plants that grow at the banks of rivers."),
                ("text", "Conclusion: Leave the reeds alone."),
                *INTRODUCTION,
            ],
        ),
        # The first section can have another name.
        (WHOLE, [("text", BODY, 0.17, 0.82), ("paragraph_title", "Background"), ("text", REST)]),
        # A sentence that opens with the name of such a part.
        (WHOLE, [("text", "Interpretation of the reeds depends on the river.", 0.17, 0.82)]),
        (WHOLE, [("text", "Keywords: reeds, rivers, herons, banks, stems, water"), *INTRODUCTION]),
        (WHOLE, [("paragraph_title", "Highlights"), ("text", BODY), *INTRODUCTION]),
        (WHOLE, [("figure_title", "Figure 1. The reeds of the plain."), *INTRODUCTION]),
        (
            OPENING,
            [("figure_title", "the reeds of the plain in the last nine summers."), *INTRODUCTION],
        ),
    ],
)
@pytest.mark.parametrize("full", [True, False])
def test_other_text_behind_an_abstract_is_no_part_of_it(start, second, full):
    first = [("doc_title", TITLE), ("abstract", start, 0.17, 0.82)]
    assert _abstract(first, second, *_titled(("ABSTRACT", start)), full=full) == start


@pytest.mark.parametrize("start", [OPENING, WHOLE])
def test_what_the_tagger_read_as_something_else_is_no_part_of_it(start):
    keywords = "reeds, rivers, herons, banks, stems, water, plains, summers"
    first = [("doc_title", TITLE), ("abstract", start, 0.17, 0.82)]
    second = [("text", keywords, 0.17, 0.82), *INTRODUCTION]
    spans = _titled(("ABSTRACT", start), ("KEYWORD", keywords))
    assert _abstract(first, second, *spans, full=True) == start


def test_an_abstract_that_ends_inside_its_box_is_not_read_on():
    first = [
        ("doc_title", TITLE),
        ("abstract", f"{OPENING} See the supplement for more", 0.17, 0.82),
    ]
    second = [("text", REST, 0.17, 0.82), *INTRODUCTION]
    assert _abstract(first, second, *_titled(("ABSTRACT", OPENING))) == OPENING
