"""Which of the tagged runs is the abstract, and papers that print none."""

from __future__ import annotations

import re
import time
from dataclasses import replace

import pytest

from bibr.front_tagger.abstract_choice import _KIND_RE, in_order
from bibr.front_tagger.assemble import assemble
from bibr.front_tagger.contract import build_tagger_input

from .helpers import label, regions

TITLE = "Quiet rivers of the plain"
NAMES = "Nora Vale and Ivo Holt"
BYLINE = [("GIVEN", "Nora"), ("FAMILY", "Vale"), ("GIVEN", "Ivo"), ("FAMILY", "Holt")]
BODY = (
    "We counted the reeds along the quiet rivers of the plain over nine summers and found "
    "that they grew taller where the water ran slowly and the banks were soft."
)
OTHER = (
    "The herons of the plain nest where the reeds are tallest and leave when the water rises "
    "in spring, so their number tells how the reeds have fared."
)
HEAD = [("doc_title", TITLE), ("text", NAMES)]


def _page(*rows, page=0):
    """Regions down one page: ``(label, text)`` or ``(label, text, {field: value})``.

    ``<sup>`` in a text raises what it holds.
    """
    placed = regions(*((name, re.sub(r"</?sup>", "", text)) for name, text, *_ in rows), page=page)
    return [
        replace(region, styled=row[1] if "<sup>" in row[1] else None, **dict(*row[2:]))
        for region, row in zip(placed, rows, strict=True)
    ]


def _abstract(rows, *spans):
    inp = build_tagger_input(rows)
    tags = label(inp, *spans)
    got = assemble(inp, tags, [1.0] * len(tags), rules=True)
    text = got.title_keywords.abstract
    assert ("no_abstract" in got.problems) == (text is None)
    return text


def _read(*rows, tagged=(BODY,)):
    """The abstract of a page that opens with the title and the names."""
    return _abstract(
        _page(*HEAD, *rows), ("TITLE", TITLE), *BYLINE, *(("ABSTRACT", text) for text in tagged)
    )


# --- papers that print none


@pytest.mark.parametrize(
    "text",
    [
        f"To the Editor: {BODY}",
        f"We read with great interest what our colleagues wrote about the reeds. {BODY}",
        f"We thank our colleagues for their letter. {BODY}",
        f"In this issue of the journal, our colleagues count the herons. {BODY}",
        f"Editorial on the count of the reeds by Vale et al. {BODY}",
        " ".join([BODY] * 16),
    ],
)
def test_the_opening_of_a_letter_is_no_abstract(text):
    assert _read(("text", text), tagged=(text,)) is None


def test_a_text_that_opens_in_the_middle_of_a_sentence_is_no_abstract():
    text = f"where the banks are soft. {BODY}"
    assert _read(("text", "Reed Review 12"), ("text", text), tagged=(text,)) is None
    # Right under the names the first word can be a name.
    text = f"van Reed counters help. {BODY}"
    assert _read(("text", text), tagged=(text,)) == text


@pytest.mark.parametrize(
    ("text", "tagged", "rules", "none"),
    [
        (f"To the Editor: {BODY}", True, True, True),
        (BODY, True, True, False),
        # Without the rules an LLM looks for the abstract too.
        (BODY, False, False, False),
    ],
)
def test_the_answer_tells_that_the_paper_prints_none(text, tagged, rules, none):
    inp = build_tagger_input(_page(*HEAD, ("text", text)))
    tags = label(inp, ("TITLE", TITLE), *BYLINE, *([("ABSTRACT", text)] if tagged else []))
    assert assemble(inp, tags, [1.0] * len(tags), rules=rules).prints_no_abstract is none


@pytest.mark.parametrize(
    "text",
    [
        "Reeds line the rivers.<sup>1,2</sup> Herons nest in them<sup>3</sup> every spring. ",
        "Vale et al. counted the reeds [1], and Holt et al. the herons [2, 3]. ",
        "The reeds were 67 [58–75] and 71 [61–80] inches tall. ",
        "Ethical leadership is good for employees. ",
        "mRNA of the reeds was read. ",
    ],
)
def test_an_abstract_without_heading_can_open_and_cite_as_it_likes(text):
    plain = re.sub("<.*?>", "", text) + BODY
    assert _read(("text", text + BODY), tagged=(plain,)) == plain


@pytest.mark.parametrize(
    "above",
    [
        ("text", "To the Editor,"),
        ("text", "Comment on Vale et al., page 12"),
        ("text", "See the related article on page 12"),
        ("paragraph_title", "Introduction"),
        ("text", "1. Introduction"),
        ("text", "1. Introducción"),
        ("text", "Введение"),
        # The text goes on in the same column and print.
        ("text", OTHER, {"font_size": 9.0}),
    ],
)
def test_what_stands_above_can_tell_that_it_is_the_text(above):
    assert _read(above, ("text", BODY, {"font_size": 9.0})) is None


@pytest.mark.parametrize("label", ["header", "text", "paragraph_title"])
@pytest.mark.parametrize(
    "kind",
    [
        "EDITORIAL",
        "Guest Editorials",
        "Editorial Comment",
        "Invited Commentary",
        "Commentary",
        "Commentaries",
        "Letter to the Editor",
        "LETTERS TO EDITOR",
        "Open Access Editorial",
        "COMMENTARY OPEN ACCESS",
        "| Botany | Commentary",
        "■ EDITORIAL",
        "Editorial | Reeds and Rivers",
        "Article Type: Letter to the Editor",
        "Open Access | Clinical | Commentary | Botany",
        "TYPE General Commentary\nPUBLISHED 4 July 2031\nDOI 10.1234/reeds.2031.12",
        "Clinical commentary",
        "ARTICLE COMMENTARY",
        "Minieditorial",
        "Short Editorial",
        "Overview Editorials",
        "LETTER TO THE EDITOR: RESPONSE",
    ],
)
def test_an_editorial_or_a_letter_has_an_abstract_only_under_a_heading(kind, label):
    def read(*rows):
        rows = _page((label, kind), *HEAD, *rows)
        return _abstract(rows, ("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY))

    assert read(("text", BODY)) is None
    assert read(("paragraph_title", "Abstract"), ("text", BODY)) == BODY


@pytest.mark.parametrize("kind", ["Letter to the Editor", "Editorial"])
def test_the_kind_of_a_paper_can_stand_between_its_title_and_the_names(kind):
    rows = _page(HEAD[0], ("text", kind), HEAD[1], ("text", BODY))
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY)) is None
    # The names can stand at the end.
    rows = _page(HEAD[0], ("text", BODY), ("text", kind), HEAD[1])
    assert _abstract(rows, ("TITLE", TITLE), ("ABSTRACT", BODY), *BYLINE) == BODY


@pytest.mark.parametrize("line", ["article type " * 24, "|" * 6000, "clinical|" * 3000])
def test_a_long_line_is_quickly_told_from_a_kind(line):
    start = time.process_time()
    assert not _KIND_RE.fullmatch(f"{line}x")
    assert time.process_time() - start < 1


def _read_commentary(*rows):
    rows = _page(("header", "COMMENTARY"), *HEAD, *rows)
    return _abstract(rows, ("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY))


@pytest.mark.parametrize("heading", ["1. Introduction", "1 | INTRODUCTION", "I. Introduction"])
def test_a_commentary_can_have_an_abstract_above_its_introduction(heading):
    assert _read_commentary(("text", BODY), ("text", heading), ("text", OTHER)) == BODY


@pytest.mark.parametrize(
    ("print_of_it", "print_of_the_text", "read"),
    [(True, False, BODY), (True, True, None), (False, False, None), (None, None, None)],
)
def test_a_commentary_can_have_an_abstract_in_bold_print(print_of_it, print_of_the_text, read):
    rows = [
        ("text", BODY, {"font_bold": print_of_it}),
        ("text", "Keywords: reeds, rivers", {"font_bold": False}),
        ("paragraph_title", "The count of the reeds", {"font_bold": True}),
        ("text", OTHER, {"font_bold": print_of_the_text}),
    ]
    assert _read_commentary(*rows) == read


LEFT, RIGHT = {"x0": 0.1, "x1": 0.48}, {"x0": 0.52, "x1": 0.9}


@pytest.mark.parametrize(
    ("box", "read"),
    [({"x0": 0.15, "x1": 0.7}, BODY), ({"x0": 0.3, "x1": 0.9}, BODY), (LEFT, None), (RIGHT, None)],
)
def test_a_commentary_can_have_an_abstract_in_a_box_of_its_own_width(box, read):
    assert _read_commentary(("text", BODY, box), ("text", OTHER, LEFT)) == read
    note = ("text", f"How to cite: {OTHER}", {"x1": 0.3})
    assert _read_commentary(note, ("text", BODY, box), ("text", OTHER, LEFT)) == read
    # An address is no text, and neither is a line or the caption of a figure.
    address = (
        "Institute of Reeds, 4 River Lane, Quiet Town in the Plain, 1234 AB, Reedland, Europe, "
    )
    address += "and House of Herons, 12 Bank Street, Old Harbour on the Lake, 5678 CD, Heronland"
    rows = [
        ("text", BODY, box),
        ("text", address),
        ("text", "Two years later"),
        ("figure_title", f"Figure 1. {OTHER}"),
        ("text", OTHER, LEFT),
    ]
    rows = _page(("header", "COMMENTARY"), *HEAD, *rows)
    spans = [("ABSTRACT", BODY), ("AFFILIATION", address)]
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, *spans) == read


def test_a_letter_of_one_paragraph_is_no_abstract():
    # A single line below it is narrower.
    line = "The authors declare that they have no share in any firm that deals in reeds."
    assert _read_commentary(("text", BODY), ("text", line, LEFT)) is None
    # And the next page can be set in other columns.
    rows = _page(("header", "COMMENTARY"), *HEAD, ("text", BODY)) + _page(
        ("text", OTHER, LEFT), page=1
    )
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY)) is None


@pytest.mark.parametrize(("line", "read"), [("Keywords: reeds, herons", BODY), ("Reeds", None)])
def test_a_commentary_can_have_its_text_on_the_page_after_its_abstract(line, read):
    rows = _page(("header", "COMMENTARY"), *HEAD, ("text", BODY), ("text", line)) + _page(
        ("text", OTHER, LEFT), page=1
    )
    spans = [("ABSTRACT", BODY), ("KEYWORD", "reeds")] if read else [("ABSTRACT", BODY)]
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, *spans) == read


def test_the_keywords_of_the_next_paper_say_nothing_about_a_letter():
    letter = [("header", "COMMENTARY"), *HEAD, ("text", BODY)]
    words = ("text", "Keywords: reeds, herons")
    spans = [("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY), ("KEYWORD", "reeds")]
    assert _abstract(_page(*letter) + _page(words, ("text", OTHER), page=1), *spans) is None
    assert _abstract(_page(*letter, ("doc_title", "Herons in winter"), words), *spans) is None


@pytest.mark.parametrize(
    "opening",
    ["In this issue of the journal,", "In the accompanying article by Vale and Holt,"],
)
def test_an_abstract_can_name_the_issue_in_a_box_of_its_own_width(opening):
    text = f"{opening} our colleagues count the herons. {BODY}"
    assert _read(("text", text), ("text", OTHER, LEFT), tagged=(text,)) == text
    assert _read(("text", text, RIGHT), ("text", OTHER, LEFT), tagged=(text,)) is None


def test_one_of_two_papers_can_name_the_other_in_its_abstract():
    text = f"In the accompanying article (Vale and Holt, 2020), we counted the herons. {BODY}"
    assert _read(("text", text, LEFT), ("text", OTHER, LEFT), tagged=(text,)) == text


@pytest.mark.parametrize("below", [[], [("text", OTHER, LEFT)]])
def test_a_commentary_that_is_all_text_has_no_abstract(below):
    end = "What to do: keep the reeds."
    rows = [("text", BODY, LEFT), ("text", end, {"x0": 0.55, "x1": 0.87}), *below]
    rows = _page(("header", "COMMENTARY"), *HEAD, *rows)
    spans = [("ABSTRACT", BODY), ("ABSTRACT", end)]
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, *spans) is None


@pytest.mark.parametrize("heading", ["COMMENTARY", "Introduction"])
def test_an_abstract_ends_where_the_text_has_a_heading(heading):
    text = f"DESIGN: {BODY}"
    rows = [("text", text), ("text", heading), ("text", OTHER)]
    assert _read(*rows, tagged=(text, OTHER)) == text


@pytest.mark.parametrize(
    ("second", "below", "read"),
    [
        (LEFT, RIGHT, BODY),
        # As narrow as no column of the text, or nearly as wide as the first part.
        (LEFT, {}, f"{BODY} {OTHER}"),
        ({"x1": 0.7}, {"x1": 0.7}, f"{BODY} {OTHER}"),
    ],
)
def test_an_abstract_ends_where_the_columns_of_the_text_begin(second, below, read):
    rows = [("text", BODY), ("text", OTHER, second), ("text", f"The text goes on. {OTHER}", below)]
    assert _read(*rows, tagged=(BODY, OTHER)) == read
    # Under its heading, an abstract can also be narrow beside a picture.
    assert _read(("text", "Abstract"), *rows, tagged=(BODY, OTHER)) == f"{BODY} {OTHER}"


LONG = f"{OTHER} " * 11


@pytest.mark.parametrize(
    ("between", "read"),
    [
        (("text", LONG), BODY),
        # A part that the tagger missed, a caption or a list of names is not the text.
        (("text", f"{OTHER} {OTHER}"), f"{BODY} {OTHER}"),
        (("figure_title", LONG), f"{BODY} {OTHER}"),
        (("text", f"Institute of Reeds. {LONG}"), f"{BODY} {OTHER}"),
    ],
)
def test_an_abstract_ends_before_a_long_text_that_the_tagger_left_out(between, read):
    spans = [("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY), ("AFFILIATION", "Institute of Reeds")]
    spans = [span for span in spans if span[0] != "AFFILIATION" or span[1] in between[1]]
    end = f"Herons count. {OTHER}"
    rows = [("text", BODY), between, ("text", end)]
    read = read.replace(OTHER, end)
    assert _abstract(_page(*HEAD, *rows), *spans, ("ABSTRACT", end)) == read
    # Under its heading, an abstract can have a long part that the tagger missed.
    rows = _page(*HEAD, ("text", "Abstract"), *rows)
    assert _abstract(rows, *spans, ("ABSTRACT", end)) == f"{BODY} {end}"


def test_an_abstract_goes_on_in_a_narrow_line_and_on_the_next_page():
    line = "These are the tallest reeds of the plain."
    rows = [("text", BODY), ("text", line, LEFT), ("text", OTHER, RIGHT)]
    assert _read(*rows, tagged=(BODY, line)) == f"{BODY} {line}"
    rows = _page(*HEAD, ("text", BODY)) + _page(
        ("text", OTHER, LEFT), ("text", BODY, RIGHT), page=1
    )
    spans = [("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY), ("ABSTRACT", OTHER)]
    assert _abstract(rows, *spans) == f"{BODY} {OTHER}"


def test_an_abstract_goes_on_under_the_heading_of_a_part():
    rows = [("text", BODY), ("text", "Results"), ("text", OTHER)]
    assert _read(*rows, tagged=(BODY, OTHER)) == f"{BODY} {OTHER}"


@pytest.mark.parametrize(
    "kind",
    ["Perspective", "Research Letters", "Comment", "Editorial Board", "Commentary on reeds"],
)
def test_other_kinds_of_papers_can_have_an_abstract_without_a_heading(kind):
    rows = _page(("header", kind), *HEAD, ("text", BODY))
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY)) == BODY


def test_a_link_to_an_editorial_does_not_hide_the_abstract():
    link = ("text", "+ Invited Commentary")
    assert _read(link, ("text", BODY)) == BODY
    # Not every paper prints its names there.
    rows = _page(HEAD[0], link, ("text", BODY))
    assert _abstract(rows, ("TITLE", TITLE), ("ABSTRACT", BODY)) == BODY


def test_a_commentary_can_have_an_abstract_with_labelled_parts():
    text = f"Background: {BODY}"
    rows = _page(("header", "Commentary"), *HEAD, ("text", text))
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, ("ABSTRACT", text)) == text


def test_an_editorial_can_have_no_other_title():
    rows = _page(("doc_title", "Editorial"), ("text", NAMES), ("text", BODY))
    assert _abstract(rows, ("TITLE", "Editorial"), *BYLINE, ("ABSTRACT", BODY)) is None


def test_an_editorial_is_one_when_the_tagger_misses_the_title():
    rows = _page(("header", "Reed Review"), ("header", "Editorial"), *HEAD, ("text", BODY))
    assert _abstract(rows, *BYLINE, ("ABSTRACT", BODY)) is None
    # Or when the page prints neither the title nor the names.
    assert _abstract(rows[:2] + rows[4:], ("ABSTRACT", BODY)) is None


@pytest.mark.parametrize("heading", ["Abstract thinking in herons", "Abstract word count: 248"])
def test_a_line_that_only_opens_with_the_word_abstract_is_no_heading(heading):
    text = f"To the Editor: {BODY}"
    assert _read(("paragraph_title", heading), ("text", text), tagged=(text,)) is None


def test_the_page_of_a_comment_on_the_paper_is_no_letter_head():
    assert _read(("text", "Editorial on page 12"), ("text", BODY)) == BODY
    assert _read(("text", "Editorial on pp. 12-14"), ("text", BODY)) == BODY


def test_a_title_that_names_another_article_is_no_letter_head():
    title = "Comment on “The Quiet Rivers” by Vale et al."
    rows = _page(("doc_title", title), ("text", NAMES), ("text", BODY))
    assert _abstract(rows, ("TITLE", title), *BYLINE, ("ABSTRACT", BODY)) == BODY


def test_text_that_goes_on_below_in_the_same_print_is_no_abstract():
    size = {"font_size": 9.0}
    assert _read(("text", BODY, size), ("text", OTHER, size)) is None
    assert _read(("text", BODY, size), ("footer", "Reed Review"), ("text", OTHER, size)) is None
    # A page read by OCR does not tell the print.
    assert _read(("text", BODY), ("text", OTHER)) == BODY


@pytest.mark.parametrize("below", [OTHER, "Key words: reeds, rivers, plains, herons, slow water"])
def test_what_stands_above_the_introduction_belongs_to_the_abstract(below):
    size = {"font_size": 9.0}
    rows = [("text", BODY, size), ("text", below, size)]
    assert _read(*rows, ("paragraph_title", "1. Introduction"), ("text", OTHER)) == BODY


def test_the_text_of_the_next_page_does_not_tell_what_an_abstract_is():
    size = {"font_size": 9.0}
    rows = _page(*HEAD, ("text", BODY, size)) + _page(("text", OTHER, size), page=1)
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY)) == BODY


def test_a_version_in_another_language_is_not_the_text():
    size = {"font_size": 9.0}
    rows = [("text", BODY, size), ("text", SPANISH, size)]
    assert _read(*rows, tagged=(BODY, SPANISH)) == BODY


def test_a_narrower_box_beside_the_abstract_is_not_the_text():
    size = {"font_size": 9.0}
    rows = [("text", OTHER, {**size, "x0": 0.55}), ("text", BODY, size)]
    assert _read(*rows) == BODY
    # A large initial makes the first box of a text a little narrower.
    rows = [("text", BODY, {**size, "x0": 0.14}), ("text", OTHER, size)]
    assert _read(*rows) is None


@pytest.mark.parametrize(
    "opening", ["To the Editor:", "Comment on: Vale N, Holt I.", "We read", "In this issue,"]
)
def test_the_first_words_of_a_letter_can_be_left_out_by_the_tagger(opening):
    assert _read(("text", f"{opening} {BODY}"), tagged=(BODY,)) is None


def test_a_link_in_the_box_of_an_abstract_with_labelled_parts_does_not_hide_it():
    text = f"Background: {BODY}"
    assert _read(("text", f"See related article, p 12\n{text}"), tagged=(text,)) == text


def test_a_head_the_tagger_left_out_does_not_hide_the_abstract():
    start = BODY.index("counted")
    text = f"Reed survey 4. {BODY}"
    assert _read(("text", text), tagged=(BODY[start:],)) == BODY[start:]


@pytest.mark.parametrize(
    "below",
    [
        ("text", OTHER, {"font_size": 9.0}),
        ("text", OTHER, {"font_size": 8.0, "x1": 0.92}),
        ("text", OTHER, {"font_size": 8.0, "font_bold": True}),
        ("text", f"Keywords: {OTHER}"),
        ("text", f"Plain Language Summary: {OTHER}"),
        ("paragraph_title", "Introduction"),
    ],
)
def test_an_abstract_is_set_apart_from_the_text(below):
    assert _read(("text", BODY, {"font_size": 8.0}), below) == BODY


@pytest.mark.parametrize(
    "heading",
    [
        "Abstract",
        "A B S T R A C T",
        "a b s t r a c t",
        "S U M M A R Y",
        "Summary",
        "Öz",
        "Annotatsiya.",
        "Összefoglalás:",
        "【摘要】",
        "Executive Summary",
        "Structured abstract",
        "Synopsis",
        "Précis",
        # One heading for the versions in two languages.
        "Résumés",
        "ABSTRACTS",
        "Resúmenes",
        "Resumos",
        "Riassunti",
        "Zusammenfassungen",
    ],
)
def test_a_heading_settles_the_question(heading):
    text = f"In this issue, Vale et al. and Holt et al. count the reeds [1, 2]. {BODY}"
    assert _read(("paragraph_title", heading), ("text", text), tagged=(text,)) == text


@pytest.mark.parametrize(
    ("heading", "read"),
    [("ésumé", BODY), ("bstract", BODY), ("UMMARY", BODY), ("ntroduction", None)],
)
def test_a_heading_can_lack_its_first_letter(heading, read):
    # A journal prints the "R" of "Résumé" in a circle, as an ornament beside the heading.
    assert _read(("paragraph_title", heading), ("text", BODY)) == read


def test_the_first_of_two_versions_is_read_when_its_heading_lacks_the_first_letter():
    rows = [("paragraph_title", "ésumé"), ("text", OTHER), ("paragraph_title", "Abstract")]
    assert _read(*rows, ("text", BODY), tagged=(OTHER, BODY)) == OTHER


@pytest.mark.parametrize("heading", ["Abstract:", "ABSTRACT", "Öz:", "Synopsis."])
def test_a_heading_in_the_box_of_the_text_settles_it_as_well(heading):
    text = f"In this issue, Vale et al. and Holt et al. count the reeds. {BODY}"
    assert _read(("text", f"{heading} {text}"), tagged=(text,)) == text


@pytest.mark.parametrize("heading", ["Abstract:", "ABSTRACT"])
def test_a_marked_or_capital_heading_settles_it_whatever_follows(heading):
    size = {"font_size": 9.0}
    text = f"pH and reeds go together. {BODY}"
    rows = [("text", f"{heading} {text}", size), ("text", OTHER, size)]
    assert _read(*rows, tagged=(text,)) == text


def test_an_abstract_on_the_first_page_needs_no_title():
    rows = [("text", "Reed Review 12"), ("text", BODY), ("text", OTHER)]
    assert _abstract(_page(*rows), ("ABSTRACT", BODY)) == BODY


def test_the_heading_above_an_abstract_can_be_its_first_label_or_the_names():
    assert _read(("paragraph_title", "Objective"), ("text", BODY)) == BODY
    rows = _page(("doc_title", TITLE), ("paragraph_title", NAMES), ("text", BODY))
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY)) == BODY


def test_a_long_abstract_with_labelled_parts_is_one():
    text = f"Background: {' '.join([BODY] * 16)}"
    assert _read(("text", text), tagged=(text,)) == text


# --- the wrong run first


CHINESE = (
    "我们在九个夏天里数了平原上静静流淌的河边的芦苇，发现水流缓慢、河岸松软的地方芦苇长得更高。"
)
RUSSIAN = (
    "Мы считали тростник вдоль тихих рек равнины в течение девяти лет и обнаружили, что он "
    "растёт выше там, где вода течёт медленно, а берега мягкие."
)
SPANISH = (
    "Contamos los juncos de los ríos tranquilos de la llanura durante nueve veranos y "
    "encontramos que los juncos crecían más altos donde el agua corría despacio."
)


@pytest.mark.parametrize("heading", ["Author Note", "About the Authors", "Funding"])
def test_a_text_under_another_heading_makes_room_for_the_abstract(heading):
    rows = _page(*HEAD) + _page(
        ("paragraph_title", heading),
        ("text", OTHER),
        ("paragraph_title", "Abstract"),
        ("text", BODY),
        page=1,
    )
    spans = [("ABSTRACT", OTHER), ("ABSTRACT", BODY)]
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, *spans) == BODY


def test_the_end_of_the_article_before_is_not_the_abstract():
    rows = _page(("paragraph_title", "About the Author"), ("text", OTHER), *HEAD, ("text", BODY))
    spans = [("ABSTRACT", OTHER), ("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY)]
    assert _abstract(rows, *spans) == BODY


def test_a_summary_box_in_front_of_the_abstract():
    known = f"What is already known on this topic? {OTHER}"
    rows = [("paragraph_title", "Summary"), ("text", known)]
    rows += [("paragraph_title", "Abstract"), ("text", BODY)]
    assert _read(*rows, tagged=(known, BODY)) == BODY


def test_an_abstract_under_its_heading_is_found_behind_the_opening_of_a_text():
    teaser = f"In this issue, our colleagues count the reeds. {OTHER}"
    headed = [("paragraph_title", "Abstract"), ("text", BODY)]
    spans = [("ABSTRACT", teaser), ("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY)]
    assert _abstract(_page(("text", teaser), *HEAD, *headed), *spans) == BODY
    # Without the heading, the second run is the text as well.
    assert _abstract(_page(("text", teaser), *HEAD, *headed[1:]), *spans) is None


@pytest.mark.parametrize(
    ("first", "second", "read"),
    [
        # A piece of a table in front of the abstract.
        (["", OTHER], ["Abstract", BODY], BODY),
        # Two versions: the one printed first.
        (["Resumen", SPANISH], ["Abstract", BODY], SPANISH),
        (["", BODY], ["Resumen", SPANISH], BODY),
        (["", BODY], ["Summary", OTHER], BODY),
    ],
)
def test_the_text_under_the_heading_abstract_is_read_first(first, second, read):
    rows = [
        row
        for heading, text in (first, second)
        for row in ([("paragraph_title", heading)] if heading else []) + [("text", text)]
    ]
    assert _read(*rows, tagged=(first[1], second[1])) == read


@pytest.mark.parametrize("text", [SPANISH, RUSSIAN, CHINESE])
@pytest.mark.parametrize("heading", [None, "Samandrag"])
def test_a_version_printed_first_stays_the_first_without_a_heading_that_is_known(heading, text):
    rows = [("text", text), ("paragraph_title", "Abstract"), ("text", BODY)]
    rows = [("text", heading), *rows] if heading else rows
    assert _read(*rows, tagged=(text, BODY)) == text


@pytest.mark.parametrize(
    ("title", "read"),
    [("Herons of the plain in spring", OTHER), (TITLE.upper(), BODY), (f"{TITLE}: a count", BODY)],
)
def test_the_abstract_of_the_next_paper_is_not_read_first(title, read):
    rows = [("text", OTHER), ("doc_title", title), ("text", "Abstract"), ("text", BODY)]
    assert _read(*rows, tagged=(OTHER, BODY)) == read
    # Above the title, the first text can be anything.
    rows = _page(rows[0], ("doc_title", title), ("text", NAMES), *rows[2:])
    assert _abstract(rows, ("ABSTRACT", OTHER), *BYLINE, ("ABSTRACT", BODY)) == BODY


@pytest.mark.parametrize("heading", ["Resumen", "Resumen:"])
def test_a_version_printed_first_stays_the_first_when_its_heading_is_tagged_as_well(heading):
    rows = [("text", heading), ("text", SPANISH), ("text", "Abstract"), ("text", BODY)]
    assert _read(*rows, tagged=(f"{heading}\n{SPANISH}", BODY)) == SPANISH
    rows[:2] = [("text", f"{heading} {SPANISH}")]
    assert _read(*rows, tagged=(SPANISH, BODY)) == SPANISH


@pytest.mark.parametrize("heading", ["Abstract", "ABSTRACT:", "Abstract\n12", "12 Abstract"])
def test_the_heading_abstract_can_carry_a_mark_or_the_number_of_its_line(heading):
    rows = [("text", OTHER), ("paragraph_title", heading), ("text", BODY)]
    assert _read(*rows, tagged=(OTHER, BODY)) == BODY


def test_of_many_stray_runs_the_longest_are_looked_at_in_the_order_of_the_page():
    inp = build_tagger_input(_page(*(("text", f"Nora Vale of York {n}") for n in range(40))))
    first = [next(i for i, w in enumerate(inp.words) if w.region == n) for n in range(40)]
    runs = [[i, i + 1] if n % 4 == 3 else [i] for n, i in enumerate(first)]
    tags = label(inp)
    looked_at = in_order(inp, tags, runs)
    assert len(looked_at) == 20
    assert looked_at == sorted(looked_at)
    assert all(run in looked_at for run in runs if len(run) == 2)
    # A few runs are all looked at.
    assert in_order(inp, tags, runs[:12]) == runs[:12]


def test_a_running_head_is_not_the_abstract():
    head = "Electronic supplementary material: The online version holds more counts of the reeds."
    rows = _page(("header", head), *HEAD, ("text", BODY))
    assert (
        _abstract(rows, ("ABSTRACT", head), ("TITLE", TITLE), *BYLINE, ("ABSTRACT", BODY)) == BODY
    )


def test_a_notice_about_continuing_education_is_not_the_abstract():
    notice = (
        "In support of improving patient care, this activity has been planned and implemented by "
        "the Reed Institute."
    )
    credit = "The Reed Institute designates this activity for one credit."
    rows = _page(*HEAD, ("text", notice), ("text", credit))
    rows += _page(("text", BODY, {"x0": 0.12}), ("text", OTHER), page=1)
    spans = [("ABSTRACT", text) for text in (notice, credit, BODY)]
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, *spans) == BODY


@pytest.mark.parametrize(
    "note",
    [
        "Word count (all text but the tables): 4260",
        "Highlights We counted the reeds for nine summers.",
        "Data availability: The counts of the reeds can be had from the authors.",
        "Ethics approval and consent statement: No bird was harmed for the counts.",
        "Authors’ contributions: Nora Vale counted the reeds and Ivo Holt the herons.",
        "This is a preprint of a chapter on the reeds of the plain.",
        "This manuscript has not yet been peer-reviewed. Please ask before you cite it.",
        "Dies ist eine Preprint-Version des Manuskripts. Der Inhalt kann sich noch ändern.",
        "Este es un preprint. El texto puede cambiar.",
        "Este é um manuscrito em revisão.",
    ],
)
def test_a_note_is_no_abstract(note):
    assert _read(("text", note), tagged=(note,)) is None


@pytest.mark.parametrize(
    "above",
    [
        ["This is a preprint of a chapter on the reeds of the plain."],
        ["Word count: 4260", "This manuscript is under review."],
        ["Highlights", "- Reeds grow where the water runs slowly.", "• Herons nest in them."],
    ],
    ids=["note", "two-notes", "highlights"],
)
def test_a_note_above_the_abstract_does_not_hide_it(above):
    boxes = [("text", text) for text in above]
    assert _read(*boxes, ("text", BODY), tagged=(*above, BODY)) == BODY
    # Also when the abstract has the next page to itself.
    rows = _page(*HEAD, *boxes) + _page(("text", BODY), page=1)
    spans = [("ABSTRACT", text) for text in (*above, BODY)]
    assert _abstract(rows, ("TITLE", TITLE), *BYLINE, *spans) == BODY


def test_a_text_behind_a_statement_of_the_title_page_is_no_abstract():
    above = "Funding: The River Board paid for the count of the reeds."
    behind = "Consent statement: Everyone who counted the reeds for us agreed to be named here."
    rows = [("text", above), ("text", behind)]
    assert _read(*rows, tagged=(above, behind)) is None


@pytest.mark.parametrize("opening", ["This manuscript describes", "This preprint is about"])
def test_an_abstract_can_speak_of_the_manuscript(opening):
    text = f"{opening} the reeds of the plain. {BODY}"
    assert _read(("text", text), tagged=(text,)) == text


@pytest.mark.parametrize(
    "heading",
    [
        "Public Significance Statement:",
        "Statement of Relevance",
        "Translational Abstract",
        "General Scientific Summary",
        "Educational Impact and Implications Statement",
    ],
)
def test_a_statement_for_the_public_is_not_part_of_the_abstract(heading):
    rows = [("paragraph_title", "Abstract"), ("abstract", BODY), ("abstract", heading)]
    assert _read(*rows, ("abstract", OTHER), tagged=(BODY, heading, OTHER)) == BODY


def test_the_last_part_of_an_abstract_can_name_its_relevance():
    part = f"Clinical relevance: {OTHER}"
    rows = [("paragraph_title", "Abstract"), ("abstract", BODY), ("abstract", part)]
    assert _read(*rows, tagged=(BODY, part)) == f"{BODY} {part}"


@pytest.mark.parametrize(
    ("rows", "text"),
    [
        # Under the title, printed again, or under the names and their address.
        ([("doc_title", TITLE), ("text", BODY)], BODY),
        ([("text", NAMES), ("text", BODY)], BODY),
        ([("text", f"Background. {BODY}"), ("text", OTHER)], f"Background. {BODY}"),
        # On a page of its own, with lines and keywords.
        ([("text", "Reed survey 4"), ("text", BODY)], BODY),
        ([("text", BODY), ("text", f"Key words: {', '.join(OTHER.split())}")], BODY),
        # The text of the paper.
        ([("text", BODY), ("text", OTHER)], None),
        ([("text", OTHER), ("text", BODY)], None),
    ],
)
def test_an_abstract_without_heading_on_a_later_page(rows, text):
    again = {TITLE: [("TITLE", TITLE)], NAMES: BYLINE}
    spans = [span for _, printed, *_ in rows for span in again.get(printed, [])]
    pages = _page(HEAD[0], ("text", OTHER), HEAD[1]) + _page(*rows, page=1)
    tagged = next(printed for _, printed, *_ in rows if BODY in printed)
    got = _abstract(pages, ("TITLE", TITLE), *BYLINE, *spans, ("ABSTRACT", tagged))
    assert got == text


def test_an_abstract_can_open_with_a_drop_cap_itself():
    rows = _page(*HEAD, ("paragraph_title", "Abstract"), ("text", f"W<sup>e</sup>{BODY[2:]}"))
    spans = [("TITLE", TITLE), *BYLINE, ("ABSTRACT", "Abstract"), ("ABSTRACT", BODY)]
    assert _abstract(rows, *spans) == BODY


def test_a_drop_cap_opens_the_text():
    text = f"S<sup>ince</sup> the first count, the reeds have grown. {OTHER}"
    plain = re.sub("<.*?>", "", text)
    rows = [("text", BODY, {"x0": 0.12, "x1": 0.88}), ("text", text)]
    assert _read(*rows, tagged=(BODY, plain)) == BODY
    assert _read(("text", text), tagged=(plain,)) == plain
