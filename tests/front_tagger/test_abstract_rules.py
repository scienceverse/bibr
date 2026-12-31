"""The standard-mode readings (``rules``) of the abstract and the title's first region."""

from __future__ import annotations

from dataclasses import replace

import pytest

from bibr.front_tagger.assemble import assemble
from bibr.front_tagger.contract import build_tagger_input

from .helpers import label, regions, tagger_input

TITLE = ("doc_title", "Quiet rivers of the plain")
BODY = (
    "We counted the reeds along the quiet rivers of the plain over nine summers and found "
    "that the reeds grew taller where the water ran slowly and the banks were soft and that "
    "they thinned where the water ran fast"
)
SECOND = "The herons followed the reeds and nested where the reeds were tallest"
SPANISH = (
    "Contamos los juncos de los ríos tranquilos de la llanura durante nueve veranos y "
    "encontramos que los juncos crecían más altos donde el agua corría despacio y las "
    "orillas eran blandas"
)


def _ones(inp):
    return [1.0] * len(inp.words)


def _read(inp, tags, conf=None, *, rules=True):
    return assemble(inp, tags, conf or _ones(inp), rules=rules)


def _abstract(inp, tags, conf=None, *, rules=True):
    return _read(inp, tags, conf, rules=rules).title_keywords.abstract


def _titled(inp, *spans):
    return label(inp, ("TITLE", TITLE[1]), *spans)


# --- what each author did, printed behind the names


def test_what_the_authors_did_is_no_abstract():
    inp = tagger_input(
        TITLE,
        ("text", "Nora Vale a,* [Original draft], Ivo Holt b [Methodology]"),
        ("text", "a Reed Institute, York, UK"),
        ("text", "b Heron University, Leeds, UK"),
        ("paragraph_title", "Abstract"),
        ("text", BODY),
    )
    names = [("GIVEN", "Nora"), ("FAMILY", "Vale"), ("ABSTRACT", "a,* [Original draft")]
    names += [("GIVEN", "Ivo"), ("FAMILY", "Holt"), ("ABSTRACT", "[Methodology]")]
    places = [("AFF_MARK", "a"), ("AFFILIATION", "Reed Institute, York, UK")]
    places += [("AFF_MARK", "b"), ("AFFILIATION", "Heron University, Leeds, UK")]
    tags = _titled(inp, *names, *places, ("ABSTRACT", BODY))

    read = _read(inp, tags)

    assert read.title_keywords.abstract == BODY
    assert [(author.family, author.affiliation) for author in read.byline.authors] == [
        ("Vale", "Reed Institute, York, UK"),
        ("Holt", "Heron University, Leeds, UK"),
    ]
    assert "Original draft" in _abstract(inp, tags, rules=False)


@pytest.mark.parametrize("last", [SECOND, None])
def test_an_abstract_behind_the_names_in_one_region_is_read(last):
    rows = [("text", f"Nora Vale, Ivo Holt {BODY}")] + ([("text", last)] if last else [])
    inp = tagger_input(TITLE, *rows)
    names = [("GIVEN", "Nora"), ("FAMILY", "Vale"), ("GIVEN", "Ivo"), ("FAMILY", "Holt")]
    tags = _titled(inp, *names, ("ABSTRACT", BODY), *([("ABSTRACT", last)] if last else []))
    if not last:
        # A word of the only abstract that is tagged as a name does not hide it.
        tags[-3] = "B-FAMILY"
    assert _abstract(inp, tags).startswith(BODY[:150])


def test_words_tagged_as_names_inside_an_abstract_do_not_hide_it():
    inp = tagger_input(TITLE, ("abstract", BODY), ("abstract", SECOND))
    tags = _titled(inp, ("ABSTRACT", BODY), ("ABSTRACT", SECOND))
    first = tags.index("B-ABSTRACT")
    tags[first + 20] = tags[first + 30] = "B-FAMILY"
    assert _abstract(inp, tags).startswith(BODY[:60])


# --- the closing marks the tagger left out


def test_the_closing_full_stop_the_tagger_left_out_is_read():
    inp = tagger_input(TITLE, ("abstract", f"{BODY}."))
    tags = _titled(inp, ("ABSTRACT", BODY))
    assert _abstract(inp, tags) == f"{BODY}."
    assert _abstract(inp, tags, rules=False) == BODY


def test_a_full_stop_between_two_runs_is_read():
    inp = tagger_input(TITLE, ("abstract", f"{BODY}. {SECOND}?"))
    tags = _titled(inp, ("ABSTRACT", BODY), ("ABSTRACT", SECOND))
    assert _abstract(inp, tags) == f"{BODY}. {SECOND}?"


@pytest.mark.parametrize(
    ("behind", "read"),
    [
        *((f"{marks} Reed survey 4", marks) for marks in (").", "”.", "%.", "+).")),
        ("])", "])"),
        ("’ Reed survey 4", "’"),
        # What opens the next text is no closing mark.
        (" ‘Reed survey’ 4", ""),
    ],
)
def test_the_marks_that_close_the_last_word_are_read(behind, read):
    inp = tagger_input(TITLE, ("abstract", f"{BODY}{behind}"))
    tags = _titled(inp, ("ABSTRACT", BODY))
    assert _abstract(inp, tags) == f"{BODY}{read}"


@pytest.mark.parametrize(
    "left_out,read", [(". Slow", True), (", pro-", True), (" (see the notes of the survey", False)]
)
def test_the_last_words_of_a_box_are_read_when_the_abstract_goes_on(left_out, read):
    inp = tagger_input(TITLE, ("abstract", f"{BODY}{left_out}"), ("abstract", f"{SECOND}."))
    tags = _titled(inp, ("ABSTRACT", BODY), ("ABSTRACT", SECOND))
    assert _abstract(inp, tags) == f"{BODY}{left_out if read else ''} {SECOND}."


def test_the_last_words_of_a_box_are_not_read_when_they_are_something_else():
    notice = " © 2020 Vale"
    inp = tagger_input(TITLE, ("abstract", f"{BODY}.{notice}"), ("abstract", f"{SECOND}."))
    spans = [("ABSTRACT", f"{BODY}."), ("LICENSE", notice.strip()), ("ABSTRACT", f"{SECOND}.")]
    assert _abstract(inp, _titled(inp, *spans)) == f"{BODY}. {SECOND}."


def test_a_mark_in_the_next_region_or_tagged_otherwise_is_not_read():
    inp = tagger_input(TITLE, ("abstract", BODY), ("text", ". Reed survey 4"))
    tags = _titled(inp, ("ABSTRACT", BODY))
    assert _abstract(inp, tags) == BODY
    inp = tagger_input(TITLE, ("abstract", f"{BODY}."))
    tags = _titled(inp, ("ABSTRACT", BODY), ("FURNITURE", "."))
    assert _abstract(inp, tags) == BODY


# --- companion summaries


def test_a_companion_summary_before_the_abstract_is_dropped():
    inp = tagger_input(
        TITLE,
        ("abstract", f"Simple Summary: {SECOND}."),
        ("abstract", f"Abstract: {BODY}."),
    )
    tags = _titled(
        inp, ("ABSTRACT", f"Simple Summary: {SECOND}."), ("ABSTRACT", f"Abstract: {BODY}.")
    )
    assert _abstract(inp, tags) == f"{BODY}."
    assert _abstract(inp, tags, rules=False).startswith("Simple Summary")


def test_a_companion_summary_after_the_abstract_is_dropped_up_to_the_next_abstract_label():
    inp = tagger_input(
        TITLE,
        ("abstract", f"{BODY}."),
        ("abstract", f"Plain language summary {SECOND}."),
        ("abstract", "The reeds are counted every summer."),
    )
    tags = _titled(
        inp,
        ("ABSTRACT", f"{BODY}."),
        ("ABSTRACT", f"Plain language summary {SECOND}."),
        ("ABSTRACT", "The reeds are counted every summer."),
    )
    assert _abstract(inp, tags) == f"{BODY}."


@pytest.mark.parametrize(
    ("rows", "found"),
    [
        # A note of the page stands between the heading and the text; keywords end it.
        ([("footnote", "This article is free."), ("text", BODY)], BODY),
        ([("abstract", BODY), ("paragraph_title", "Keywords"), ("text", "reeds; herons")], BODY),
        ([("text", BODY), ("text", "Keywords: reeds; herons")], BODY),
        # Too short for an abstract, and a page foot.
        ([("text", "We counted the reeds.")], None),
        ([("footer", BODY)], None),
    ],
)
def test_an_untagged_abstract_in_front_of_its_companion_is_read(rows, found):
    summary = [("paragraph_title", "Plain Language Summary"), ("text", f"{SECOND}.")]
    inp = tagger_input(TITLE, ("paragraph_title", "Abstract"), *rows, *summary)
    tags = _titled(inp, ("ABSTRACT", SECOND))
    assert _abstract(inp, tags) == (found or f"{SECOND}.")


def test_a_companion_without_an_abstract_in_front_of_it_stays():
    inp = tagger_input(TITLE, ("text", BODY), ("heading", "Highlights"), ("text", f"{SECOND}."))
    tags = _titled(inp, ("ABSTRACT", SECOND))
    assert _abstract(inp, tags) == f"{SECOND}."


def test_the_heading_of_a_companion_summary_counts_when_untagged():
    inp = tagger_input(TITLE, ("abstract", f"{BODY}."), ("abstract", f"Highlights {SECOND}."))
    tags = _titled(inp, ("ABSTRACT", f"{BODY}."), ("ABSTRACT", f"{SECOND}."))
    assert _abstract(inp, tags) == f"{BODY}."


@pytest.mark.parametrize(("layout", "dropped"), [("paragraph_title", True), ("text", False)])
def test_a_box_heading_opens_a_companion_only_as_a_heading_region(layout, dropped):
    inp = tagger_input(
        TITLE, ("abstract", f"{BODY}."), (layout, "Key messages"), ("abstract", f"{SECOND}.")
    )
    tags = _titled(
        inp, ("ABSTRACT", f"{BODY}."), ("ABSTRACT", "Key messages"), ("ABSTRACT", f"{SECOND}.")
    )
    expected = f"{BODY}." if dropped else f"{BODY}. Key messages {SECOND}."
    assert _abstract(inp, tags) == expected


@pytest.mark.parametrize(
    "heading",
    [
        "Take-home messages",
        "Strengths and limitations of this study",
        "Significance",
        "PAPER CONTEXT",
    ],
)
def test_a_separate_untagged_box_heading_delimits_the_abstract(heading):
    inp = tagger_input(
        TITLE, ("abstract", f"{BODY}."), ("paragraph_title", heading), ("text", f"{SECOND}.")
    )
    tags = _titled(inp, ("ABSTRACT", f"{BODY}."), ("ABSTRACT", f"{SECOND}."))
    assert _abstract(inp, tags) == f"{BODY}."


@pytest.mark.parametrize(
    ("box", "rest", "dropped"),
    [
        ("Key Points\nQuestion Do the reeds grow?", f"Findings {SECOND}.", True),
        ("Key Points\nQuestion Do the reeds grow?", f"Relevance statement {SECOND}.", True),
        # The box floats beside an abstract that goes on.
        ("Key Points\nQuestion Do the reeds grow?", f"{SECOND}.", False),
        ("Correspondence: Ada Kell", f"Findings {SECOND}.", False),
    ],
)
def test_the_rest_of_a_key_points_box_on_the_next_page_is_no_abstract(box, rest, dropped):
    inp = tagger_input(TITLE, ("abstract", f"{BODY}."), ("text", box), ("text", rest))
    tags = _titled(inp, ("ABSTRACT", f"{BODY}."), ("ABSTRACT", rest))
    assert _abstract(inp, tags) == (f"{BODY}." if dropped else f"{BODY}. {rest}")


@pytest.mark.parametrize("heading", ["Take-home messages", "Significance", "Key points"])
def test_an_inline_heading_inside_a_structured_abstract_is_retained(heading):
    closing = f"{heading}: {SECOND}."
    inp = tagger_input(TITLE, ("abstract", f"{BODY}."), ("abstract", closing))
    tags = _titled(inp, ("ABSTRACT", f"{BODY}."), ("ABSTRACT", closing))
    assert _abstract(inp, tags) == f"{BODY}. {closing}"


@pytest.mark.parametrize("box", [f"Highlights • {SECOND}.", f"HIGHLIGHTS: {SECOND}."])
def test_a_companion_heading_followed_by_a_mark_counts(box):
    inp = tagger_input(TITLE, ("abstract", f"{BODY}."), ("abstract", box))
    tags = _titled(inp, ("ABSTRACT", f"{BODY}."), ("ABSTRACT", box))
    assert _abstract(inp, tags) == f"{BODY}."


def test_a_region_going_on_with_the_verb_highlights_is_no_companion():
    # The abstract runs on into the next region in mid-sentence.
    first = "We counted the reeds along the quiet rivers of the plain. This study"
    rest = "highlights the need to keep the banks of slow rivers soft and wet."
    inp = tagger_input(TITLE, ("abstract", first), ("abstract", rest))
    tags = _titled(inp, ("ABSTRACT", first), ("ABSTRACT", rest))
    assert _abstract(inp, tags) == f"{first} {rest}"


def test_a_summary_alone_is_kept():
    inp = tagger_input(TITLE, ("abstract", f"Lay summary {BODY}."))
    tags = _titled(inp, ("ABSTRACT", f"Lay summary {BODY}."))
    assert _abstract(inp, tags) == f"Lay summary {BODY}."


# --- heading words between two runs


@pytest.mark.parametrize("heading", ["Sommario", "Streszczenie", "Özet", "Abstrak"])
def test_a_heading_word_the_rules_added_splits_runs_only_with_the_rules(heading):
    first = "Bu tarama ovanın sakin nehirleri boyunca sazları dokuz yaz saydı."
    inp = tagger_input(TITLE, ("abstract", first), ("text", heading), ("abstract", f"{BODY}."))
    tags = _titled(inp, ("ABSTRACT", first), ("ABSTRACT", f"{BODY}."))
    assert _abstract(inp, tags, rules=False) == f"{first} {BODY}."
    assert _abstract(inp, tags) == first


# --- the head of the region the tagger cut off


def _cut_head(layout="abstract", start_confidence=0.3, before=None, *, cut="We ", head="Purpose"):
    rows = [TITLE, *([("abstract", f"{before}.")] if before else []), (layout, f"{head} {BODY}.")]
    inp = tagger_input(*rows)
    spans = [("ABSTRACT", f"{before}.")] if before else []
    tags = _titled(inp, *spans, ("ABSTRACT", BODY[len(cut) :]))
    conf = _ones(inp)
    conf[[i for i, t in enumerate(tags) if t == "B-ABSTRACT"][-1]] = start_confidence
    return inp, tags, conf


def test_an_untagged_head_of_an_abstract_region_is_read():
    inp, tags, conf = _cut_head()
    assert _abstract(inp, tags, conf) == f"Purpose {BODY}."
    assert _abstract(inp, tags, conf, rules=False) == BODY[len("We ") :]


@pytest.mark.parametrize(
    ("layout", "start_confidence"), [("text", 0.3), ("abstract", 0.8)], ids=["text", "sure"]
)
def test_a_head_is_not_read_outside_an_abstract_region_or_after_a_sure_start(
    layout, start_confidence
):
    inp, tags, conf = _cut_head(layout, start_confidence, cut="", head="Survey")
    assert _abstract(inp, tags, conf) == f"{BODY}."


@pytest.mark.parametrize("layout", ["text", "abstract"])
def test_the_first_words_of_an_abstract_that_opens_mid_sentence_are_read(layout):
    printed = f"Low-frequency reed beds (LFRB) are common there. {BODY}."
    inp = tagger_input(TITLE, (layout, printed))
    tags = _titled(inp, ("ABSTRACT", printed[printed.index("are") :]))
    assert _abstract(inp, tags) == printed
    assert _abstract(inp, tags, rules=False) == printed[printed.index("are") :]


@pytest.mark.parametrize(
    ("head", "start"),
    [("Reed bunting (", "RB) is a bird of the banks"), ("IMPORTANCE ", "Reeds grow")],
)
def test_the_first_words_that_a_bracket_or_a_label_ties_to_the_abstract_are_read(head, start):
    printed = f"{head}{start} along the rivers. {BODY}."
    inp = tagger_input(TITLE, ("text", printed))
    assert _abstract(inp, _titled(inp, ("ABSTRACT", printed[len(head) :]))) == printed


@pytest.mark.parametrize("gap", ["water", "ran"])
def test_a_word_left_out_near_the_end_of_a_box_is_read_once(gap):
    inp = tagger_input(TITLE, ("abstract", BODY), ("abstract", SECOND))
    tags = _titled(inp, ("ABSTRACT", BODY), ("ABSTRACT", SECOND))
    tags[max(i for i, w in enumerate(inp.words) if (w.region, w.text) == (1, gap))] = "O"
    assert _abstract(inp, tags) == f"{BODY} {SECOND}"


def test_the_bracket_that_opens_the_next_box_of_an_abstract_is_read():
    rest = "nine in all) and found that they grew."
    inp = tagger_input(TITLE, ("abstract", BODY), ("abstract", f"({rest}"))
    tags = _titled(inp, ("ABSTRACT", BODY), ("ABSTRACT", rest))
    assert _abstract(inp, tags) == f"{BODY} ({rest}"


def test_a_note_in_front_of_the_abstract_in_its_box_is_not_read():
    note = "Correspondence to Nora Vale (Reed Institute, York. Published by the River Trust. "
    inp = tagger_input(TITLE, ("paragraph_title", "Abstract"), ("abstract", f"{note}{BODY}."))
    assert _abstract(inp, _titled(inp, ("ABSTRACT", f"{BODY}."))) == f"{BODY}."


@pytest.mark.parametrize("head", ["Reed survey 4. ", "Reeds of the plain " * 4, "eLife "])
def test_an_opening_that_is_no_part_of_the_first_sentence_is_not_read(head):
    start = "eReeds" if head == "eLife " else "counted"
    body = f"{start} along the rivers grew taller. {BODY}."
    rows = [("text", head.strip()), ("text", body)] if head == "eLife " else [("text", head + body)]
    inp = tagger_input(TITLE, *rows)
    assert _abstract(inp, _titled(inp, ("ABSTRACT", body))) == body


def test_a_head_that_repeats_the_abstract_is_a_second_print_and_not_read():
    # A doubled text layer prints the end of the first region again.
    before = "The reeds bent low under the heavy rains of the last summer"
    inp = tagger_input(
        TITLE,
        ("abstract", f"{before}."),
        ("abstract", f"bent low under the heavy rains of the last summer. {SECOND}."),
    )
    tags = _titled(inp, ("ABSTRACT", f"{before}."), ("ABSTRACT", SECOND))
    conf = _ones(inp)
    conf[[i for i, t in enumerate(tags) if t == "B-ABSTRACT"][-1]] = 0.3
    assert _abstract(inp, tags, conf) == f"{before}. {SECOND}."


def test_a_head_holding_a_labelled_version_is_not_read():
    # One region prints both versions; the tagger read the English one only.
    inp = tagger_input(TITLE, ("abstract", f"Resumen: {SPANISH}. Abstract: {BODY}."))
    tags = _titled(inp, ("ABSTRACT", BODY))
    conf = _ones(inp)
    conf[tags.index("B-ABSTRACT")] = 0.3
    assert _abstract(inp, tags, conf) == f"{BODY}."


HIGHLIGHTS = "The reeds grow tallest where the water runs slowly."


@pytest.mark.parametrize(
    "below",
    [
        ("text", "Keywords: reeds; quiet rivers; herons"),
        ("text", "KEYWORDS reeds, quiet rivers, herons"),
        ("text", "Academic Editor: Ada Reed Received: 3 May 2026 Published: 9 June 2026"),
    ],
)
def test_the_abstract_after_skipped_highlights_ends_with_its_own_text(below):
    # MDPI prints the keywords, the editor and the dates under the abstract, with no heading.
    inp = tagger_input(
        TITLE,
        ("paragraph_title", "Highlights"),
        ("text", HIGHLIGHTS),
        ("paragraph_title", "Abstract"),
        ("abstract", f"{BODY}."),
        below,
        ("paragraph_title", "1. Introduction"),
    )
    tags = _titled(inp, ("ABSTRACT", HIGHLIGHTS), ("ABSTRACT", f"{BODY}."))
    assert _abstract(inp, tags) == f"{BODY}."


@pytest.mark.parametrize("last", [f"{BODY}.", None])
def test_keywords_can_stand_between_the_heading_and_the_abstract(last):
    # Elsevier prints them in the column beside the abstract.
    rows = [("abstract", last)] if last else [("text", f"{SECOND}.")]
    inp = tagger_input(
        TITLE,
        ("paragraph_title", "Highlights"),
        ("text", HIGHLIGHTS),
        ("paragraph_title", "ABSTRACT"),
        ("text", "Keywords: reeds; quiet rivers; herons"),
        *rows,
        ("paragraph_title", "1. Introduction"),
    )
    tags = _titled(inp, ("ABSTRACT", HIGHLIGHTS), *([("ABSTRACT", last)] if last else []))
    assert _abstract(inp, tags) == last


def test_an_abstract_after_skipped_highlights_goes_on_past_a_line_of_the_sidebar():
    inp = tagger_input(
        TITLE,
        ("paragraph_title", "Highlights"),
        ("text", HIGHLIGHTS),
        ("paragraph_title", "Abstract"),
        ("abstract", f"{BODY}."),
        ("text", "Academic Editor: Ada Reed"),
        ("text", f"{SECOND}."),
        ("paragraph_title", "1. Introduction"),
    )
    tags = _titled(
        inp, ("ABSTRACT", HIGHLIGHTS), ("ABSTRACT", f"{BODY}."), ("ABSTRACT", f"{SECOND}.")
    )
    assert _abstract(inp, tags) == f"{BODY}. {SECOND}."


# --- an abstract set in two columns above the text

FIRST_HALF = "We counted the reeds along the quiet rivers of the plain over nine"
SECOND_HALF = "summers and found that they grew taller where the water ran slowly."
OPENING = "Reeds are tall plants of the river banks that many herons nest in."


def _two_columns(second_label="abstract", *, first=FIRST_HALF, bottom=0.5, more=()):
    """The halves of an abstract over the two columns of the introduction."""
    boxes = [
        ("doc_title", TITLE[1], (0.1, 0.1, 0.9, 0.2)),
        ("abstract", first, (0.1, 0.38, 0.5, 0.5)),
        ("text", OPENING, (0.1, 0.52, 0.5, 0.8)),
        (second_label, SECOND_HALF, (0.51, 0.381, 0.9, bottom)),
        *more,
        ("text", "The plain is wide.", (0.51, 0.52, 0.9, 0.8)),
    ]
    rows = regions(*((label_, text) for label_, text, *_ in boxes))
    return build_tagger_input(
        [
            replace(row, x0=x0, y0=y0, x1=x1, y1=y1, page=page[0] if page else row.page)
            for row, (_, _, (x0, y0, x1, y1), *page) in zip(rows, boxes, strict=True)
        ]
    )


@pytest.mark.parametrize("second_label", ["abstract", "text"])
@pytest.mark.parametrize(
    "tagged", [(FIRST_HALF,), (FIRST_HALF, SECOND_HALF), (FIRST_HALF, OPENING, SECOND_HALF)]
)
def test_both_halves_of_an_abstract_in_two_columns_are_read(second_label, tagged):
    inp = _two_columns(second_label)
    tags = _titled(inp, *(("ABSTRACT", text) for text in tagged))
    assert _abstract(inp, tags) == f"{FIRST_HALF} {SECOND_HALF}"


@pytest.mark.parametrize(("kind", "tagged"), [("text", True), ("abstract", False)])
def test_the_second_half_of_an_abstract_can_have_several_paragraphs(kind, tagged):
    results, ending = "Results: the reeds grew.", "Conclusions: slow water helps them."
    inp = _two_columns(
        bottom=0.41,
        more=[
            (kind, results, (0.51, 0.42, 0.9, 0.44)),
            # The column can be the longer one of the two.
            ("abstract", ending, (0.51, 0.45, 0.9, 0.51)),
        ],
    )
    later = (("ABSTRACT", results), ("ABSTRACT", ending)) if tagged else ()
    tags = _titled(inp, ("ABSTRACT", FIRST_HALF), ("ABSTRACT", SECOND_HALF), *later)
    assert _abstract(inp, tags) == f"{FIRST_HALF} {SECOND_HALF} {results} {ending}"


@pytest.mark.parametrize(
    ("others", "tagged"),
    [
        # Over the first half, on the next page, and lower than the first half.
        ([("text", "Received: 3 May 2026", (0.1, 0.3, 0.5, 0.32))], True),
        ([("text", "Herons nest in them.", (0.51, 0.1, 0.9, 0.3), 1)], True),
        ([("text", "Herons nest in them.", (0.51, 0.46, 0.9, 0.6))], True),
        # Something else, and what stands below another heading.
        ([("text", "Received: 3 May 2026", (0.51, 0.46, 0.9, 0.48))], False),
        (
            [
                ("paragraph_title", "Contents", (0.51, 0.46, 0.9, 0.47)),
                ("text", "1. Reeds and rivers.", (0.51, 0.475, 0.9, 0.49)),
            ],
            True,
        ),
    ],
)
def test_only_paragraphs_right_under_the_second_half_go_on_with_it(others, tagged):
    inp = _two_columns(bottom=0.45, more=others)
    later = [("ABSTRACT", others[-1][1])] if tagged else []
    tags = _titled(inp, ("ABSTRACT", FIRST_HALF), ("ABSTRACT", SECOND_HALF), *later)
    assert _abstract(inp, tags) == f"{FIRST_HALF} {SECOND_HALF}"


def test_the_column_beside_an_abstract_is_no_half_of_it():
    # A paragraph of another height, and a box beside an abstract that is complete.
    inp = _two_columns("text", bottom=0.7)
    assert _abstract(inp, _titled(inp, ("ABSTRACT", FIRST_HALF))) == FIRST_HALF
    inp = _two_columns(first=f"{FIRST_HALF} summers.")
    tags = _titled(inp, ("ABSTRACT", f"{FIRST_HALF} summers."))
    assert _abstract(inp, tags) == f"{FIRST_HALF} summers."


# --- the line of the keywords


@pytest.mark.parametrize(
    "rows",
    [
        [("paragraph_title", "Keywords"), ("text", "reeds; quiet rivers; herons")],
        [("text", "KEYWORDS"), ("text", "reeds, quiet rivers, herons")],
        [("text", "KEYWORDS reeds, quiet rivers, herons")],
        [("text", "Key words: reeds, quiet rivers, herons")],
        [("text", "Palabras clave: juncos, ríos tranquilos, garzas")],
    ],
)
def test_an_abstract_read_on_through_the_keywords_ends_at_their_line(rows):
    inp = tagger_input(TITLE, ("abstract", f"{BODY}."), *rows)
    tags = _titled(inp, ("ABSTRACT", f"{BODY}."), *(("ABSTRACT", text) for _, text in rows))
    assert _abstract(inp, tags) == f"{BODY}."


def test_a_paragraph_about_key_words_does_not_end_the_abstract():
    tail = "Key words in the field notes were counted by hand."
    inp = tagger_input(TITLE, ("abstract", f"{BODY}."), ("abstract", tail))
    tags = _titled(inp, ("ABSTRACT", f"{BODY}."), ("ABSTRACT", tail))
    assert _abstract(inp, tags) == f"{BODY}. {tail}"


# --- a version in another language


def test_the_title_of_a_translation_goes_with_it():
    # Eight words that don't tell their language.
    title = "Juncos altos, garzas grises, llanura ancha, orillas blandas"
    inp = tagger_input(
        TITLE, ("abstract", f"{BODY}."), ("paragraph_title", title), ("text", f"{SPANISH}.")
    )
    tags = _titled(inp, ("ABSTRACT", f"{BODY}."), ("ABSTRACT", title), ("ABSTRACT", f"{SPANISH}."))
    assert _abstract(inp, tags) == f"{BODY}."


def test_a_second_language_version_in_the_next_region_ends_the_abstract():
    inp = tagger_input(TITLE, ("abstract", f"{BODY}."), ("abstract", f"{SPANISH}."))
    tags = _titled(inp, ("ABSTRACT", f"{BODY}."), ("ABSTRACT", f"{SPANISH}."))
    assert _abstract(inp, tags) == f"{BODY}."
    assert _abstract(inp, tags, rules=False) == f"{BODY}. {SPANISH}."


def test_a_short_region_in_another_language_does_not_end_the_abstract():
    tail = "Los juncos de la llanura y los ríos."
    inp = tagger_input(TITLE, ("abstract", f"{BODY}."), ("abstract", tail))
    tags = _titled(inp, ("ABSTRACT", f"{BODY}."), ("ABSTRACT", tail))
    assert _abstract(inp, tags) == f"{BODY}. {tail}"


def test_a_passage_in_another_language_after_a_long_abstract_does_not_end_it():
    # The abstract's last region quotes a survey item; no second version starts.
    quote = (
        "Most answered the item «¿Con qué frecuencia visita usted los ríos de la llanura "
        "durante el verano y por qué?» with por la pesca."
    )
    rows = [("abstract", f"{BODY}. {SECOND}."), ("abstract", f"{BODY}."), ("abstract", quote)]
    inp = tagger_input(TITLE, *rows)
    tags = _titled(inp, *[("ABSTRACT", text) for _, text in rows])
    assert _abstract(inp, tags) == f"{BODY}. {SECOND}. {BODY}. {quote}"


def test_a_passage_quoted_in_another_language_does_not_end_an_abstract_of_its_length():
    first = (
        "We asked nine hundred people of the plain how often they visit its quiet rivers "
        "and why, and set their answers beside the reed counts of nine summers."
    )
    quote = (
        "Most answered the item «¿Con qué frecuencia visita usted los ríos de la llanura "
        "durante el verano y por qué?» with en el verano, por la pesca y por los juncos."
    )
    inp = tagger_input(TITLE, ("abstract", first), ("abstract", quote))
    tags = _titled(inp, ("ABSTRACT", first), ("ABSTRACT", quote))
    assert _abstract(inp, tags) == f"{first} {quote}"


def test_a_labelled_version_in_another_language_ends_the_abstract_whatever_its_length():
    short = SPANISH[: SPANISH.index(" donde")]  # a third of the English text
    rows = [
        ("abstract", f"{BODY}. {SECOND}."),
        ("abstract", f"{BODY}."),
        ("abstract", f"Resumen: {short}."),
    ]
    inp = tagger_input(TITLE, *rows)
    tags = _titled(inp, *[("ABSTRACT", text) for _, text in rows])
    assert _abstract(inp, tags) == f"{BODY}. {SECOND}. {BODY}."


def test_a_second_script_ends_the_abstract():
    cyrillic = (
        "Мы считали тростник вдоль тихих рек равнины девять лет и нашли что тростник рос "
        "выше там где вода текла медленно"
    )
    inp = tagger_input(TITLE, ("abstract", f"{BODY}."), ("abstract", f"{cyrillic}."))
    tags = _titled(inp, ("ABSTRACT", f"{BODY}."), ("ABSTRACT", f"{cyrillic}."))
    assert _abstract(inp, tags) == f"{BODY}."


# --- a leading abstract label


@pytest.mark.parametrize(
    ("printed", "read"),
    [
        (f"Abstract: {BODY}.", f"{BODY}."),
        (f"SUMMARY {BODY}.", f"{BODY}."),
        (f"Resumo. {BODY}.", f"{BODY}."),
        (f"Abstract—{BODY}.", f"{BODY}."),
        (f"Abstract Background {BODY}.", f"Background {BODY}."),
        (f"Summary statistics of {BODY}.", f"Summary statistics of {BODY}."),
    ],
)
def test_a_leading_abstract_label_is_dropped(printed, read):
    inp = tagger_input(TITLE, ("abstract", printed))
    tags = _titled(inp, ("ABSTRACT", printed))
    assert _abstract(inp, tags) == read
    assert _abstract(inp, tags, rules=False) == printed


@pytest.mark.parametrize(
    "printed", ["【摘要】 {}", "[摘 要] {}", "［摘\u3000要］{}", "摘要】 {}", "[Abstract] {}"]
)
def test_a_leading_abstract_label_in_brackets_is_dropped(printed):
    # As Chinese journals print it: two characters, often spaced to the width of three.
    text = "目的 研究河岸芦苇的生长。方法 九年间每月测量一次。结果 水流越慢，芦苇越高。"
    inp = tagger_input(TITLE, ("abstract", printed.format(text)))
    tags = _titled(inp, ("ABSTRACT", printed.format(text)))
    assert _abstract(inp, tags) == text


def test_a_term_opening_the_abstract_under_its_heading_is_kept():
    # The heading is printed above; "Abstract Reed Graphs" is the abstract's subject.
    text = f"Abstract Reed Graphs (ARG) are a way to count reeds. {BODY}."
    inp = tagger_input(TITLE, ("paragraph_title", "Abstract"), ("abstract", text))
    tags = _titled(inp, ("ABSTRACT", text))
    assert _abstract(inp, tags) == text
    # Punctuated, it is the label.
    inp = tagger_input(TITLE, ("paragraph_title", "Abstract"), ("abstract", f"Abstract: {BODY}."))
    tags = _titled(inp, ("ABSTRACT", f"Abstract: {BODY}."))
    assert _abstract(inp, tags) == f"{BODY}."


def test_an_abstract_of_only_its_label_is_no_abstract():
    inp = tagger_input(TITLE, ("abstract", "Abstract:"))
    tags = _titled(inp, ("ABSTRACT", "Abstract:"))
    got = _read(inp, tags)
    assert got.title_keywords.abstract is None
    assert "no_abstract" in got.problems


# --- a region the layout calls an abstract, with no abstract tagged

LONG = f"{BODY} and {SECOND.lower()}."  # 40 words and more


@pytest.mark.parametrize(
    "rows",
    [
        [("abstract", f"Abstract {LONG}")],
        [("abstract", f"Özet: {LONG}")],
        [("paragraph_title", "Streszczenie"), ("abstract", LONG)],
        [("abstract", LONG), ("text", "Keywords: reeds; rivers")],
    ],
    ids=["headed", "headed-colon", "after-heading", "before-keywords"],
)
def test_an_untagged_layout_abstract_is_read_when_it_reads_as_one(rows):
    inp = tagger_input(TITLE, *rows)
    got = _read(inp, label(inp, ("TITLE", TITLE[1])))
    assert got.title_keywords.abstract == LONG
    assert "no_abstract" not in got.problems
    assert got.confidence["abstract"] == 0.0  # no tag vouches for it
    assert _read(inp, label(inp, ("TITLE", TITLE[1])), rules=False).title_keywords.abstract is None


@pytest.mark.parametrize(
    "rows",
    [
        [("abstract", LONG)],  # nothing says it is an abstract
        [("abstract", f"Abstract {SECOND}.")],  # too short for one
        [("text", f"Abstract {LONG}")],  # not an abstract region
    ],
    ids=["no-cue", "short", "text-region"],
)
def test_a_layout_abstract_needs_a_cue_and_an_abstracts_length(rows):
    inp = tagger_input(TITLE, *rows)
    got = _read(inp, label(inp, ("TITLE", TITLE[1])))
    assert got.title_keywords.abstract is None


def test_a_layout_abstract_carrying_another_field_is_not_read():
    inp = tagger_input(TITLE, ("abstract", f"Abstract {LONG}"))
    tags = label(inp, ("TITLE", TITLE[1]), ("AFFILIATION", "quiet rivers of the plain"))
    assert _read(inp, tags).title_keywords.abstract is None


# --- where the abstract runs off the input


def _column_break(first, second, *, margin="", shifted=False, heading=True):
    rows = regions(TITLE, ("abstract", f"{BODY}."), ("text", first))
    rows[-1] = replace(rows[-1], x0=0.32, x1=0.92, y0=0.78, y1=0.86)
    if margin:
        (side,) = regions(("text", margin), page=1)
        rows.append(replace(side, x0=0.05, x1=0.28, y0=0.08, y1=0.2))
    front, head = regions(("text", second), ("paragraph_title", "Methods"), page=1)
    rows.append(replace(front, x0=0.1 if shifted else 0.32, x1=0.92, y0=0.1, y1=0.2))
    if heading:
        rows.append(replace(head, y0=0.23, y1=0.25))
    return build_tagger_input(rows)


@pytest.mark.parametrize(
    "margin,shifted,drop",
    [
        ("Data availability statement: Records can be requested.", False, True),
        ("Data availability statement: Records can be requested.", True, False),
        ("The river branches into two tributaries.", False, False),
    ],
)
def test_a_statement_sidebar_between_tagged_column_halves(margin, shifted, drop):
    first, second = "We followed", "the river to its source."
    inp = _column_break(first, second, margin=margin, shifted=shifted)
    tags = _titled(inp, *(("ABSTRACT", part) for part in (f"{BODY}.", first, margin, second)))
    assert _abstract(inp, tags) == (
        f"{BODY}. {first} {second}" if drop else f"{BODY}. {first} {margin} {second}"
    )


@pytest.mark.parametrize(
    "case", ["continued", "plain", "other_field", "shifted", "no_heading", "reprinted", "summary"]
)
def test_a_bulleted_abstract_needs_a_matching_bullet_and_a_body_boundary(case):
    first = "- Vegetation was denser near the bank."
    second = f"{SECOND}." if case == "plain" else f"- {SECOND}."
    if case == "reprinted":
        second = first
    inp = _column_break(first, second, shifted=case == "shifted", heading=case != "no_heading")
    if case == "summary":
        rows = list(inp.regions)
        side = replace(rows[-2], label="paragraph_title", x0=0.05, x1=0.28, text="Highlights")
        rows.insert(-2, side)
        inp = build_tagger_input(rows)
    spans = [("ABSTRACT", f"{BODY}."), ("ABSTRACT", first)]
    if case == "other_field":
        spans.append(("KEYWORD", SECOND))
    tags = _titled(inp, *spans)
    expected = f"{BODY}. {first}"
    assert _abstract(inp, tags) == (f"{expected} {second}" if case == "continued" else expected)


def _two_pages(last: str, *after: tuple[str, str]):
    rows = regions(TITLE, ("text", "Opening words of the paper"), page=0)
    rows += regions(("paragraph_title", "Abstract"), ("abstract", last), *after, page=1)
    return build_tagger_input(rows)


def test_an_abstract_cut_by_the_end_of_the_input_names_its_page():
    inp = _two_pages(BODY, ("footer", "Reed Review 4"))
    tags = label(inp, ("TITLE", TITLE[1]), ("ABSTRACT", BODY))
    assert _read(inp, tags).abstract_runs_on == 1
    assert _read(inp, tags, rules=False).abstract_runs_on is None


@pytest.mark.parametrize("mark", [",", ";", "(", "–"])
def test_an_untagged_mark_at_the_page_break_does_not_end_the_abstract(mark):
    """The page breaks behind a comma that the tagger left out."""
    inp = _two_pages(f"{BODY} {mark}", ("footer", "Reed Review 4"))
    tags = label(inp, ("TITLE", TITLE[1]), ("ABSTRACT", BODY))
    assert _read(inp, tags).abstract_runs_on == 1


@pytest.mark.parametrize(
    "parts",
    [
        f"Background: {BODY}. Methods: {BODY}.",
        f"OBJECTIVE: {BODY}. DESIGN, SETTING, AND PARTICIPANTS: {BODY}.",
        f"Purpose: {BODY}. Methods: {BODY}. Results: {BODY}.",
        f"Introduction {BODY}.",
        f"Background {BODY}. Methods {BODY}.",
    ],
)
def test_an_abstract_in_parts_without_its_last_one_goes_on(parts):
    """The page ends with a whole sentence, and "Results:" opens the next one."""
    inp = _two_pages(parts, ("footer", "Reed Review 4"))
    tags = label(inp, ("TITLE", TITLE[1]), ("ABSTRACT", parts))
    assert _read(inp, tags).abstract_runs_on == 1


@pytest.mark.parametrize(
    "parts",
    [
        f"Background: {BODY}. Methods: {BODY}. Results: {BODY}. Conclusions: {BODY}.",
        f"IMPORTANCE: {BODY}. FINDINGS: {BODY}. CONCLUSIONS AND RELEVANCE: {BODY}.",
        f"Methods: {BODY}. Findings: {BODY}. Interpretation: {BODY}. Funding: None.",
        f"Aims: {BODY}. Results: {BODY}. Clinical implications: {BODY}.",
        f"{BODY}. The methods are these: {BODY}.",
        f"Background {BODY}. Methods {BODY}. Conclusions {BODY}.",
        f"{BODY}. Results like these are rare.",
    ],
)
def test_an_abstract_with_its_last_part_is_whole(parts):
    inp = _two_pages(parts, ("footer", "Reed Review 4"))
    tags = label(inp, ("TITLE", TITLE[1]), ("ABSTRACT", parts))
    assert _read(inp, tags).abstract_runs_on is None


@pytest.mark.parametrize(
    ("last", "after"),
    [
        (f"{BODY}.", ("footer", "Reed Review 4")),  # its last sentence is closed
        (f"{BODY} .", ("footer", "Reed Review 4")),  # by a full stop the tagger left out
        (f"{BODY} Keywords", ("footer", "Reed Review 4")),  # something else follows it
        (BODY, ("text", "The next section of the paper")),  # the paper goes on
    ],
)
def test_an_abstract_that_ends_on_the_page_does_not_run_off(last, after):
    inp = _two_pages(last, after)
    tags = label(inp, ("TITLE", TITLE[1]), ("ABSTRACT", BODY))
    assert _read(inp, tags).abstract_runs_on is None


def test_an_abstract_before_the_last_page_does_not_run_off():
    rows = regions(TITLE, ("abstract", BODY), page=0)
    rows += regions(("text", "Opening words of the paper"), page=1)
    inp = build_tagger_input(rows)
    tags = label(inp, ("TITLE", TITLE[1]), ("ABSTRACT", BODY))
    assert _read(inp, tags).abstract_runs_on is None


# --- labels above the title


@pytest.mark.parametrize(
    "head",
    ["Running head: QUIET RIVERS", "Chapter 3", "Part II", "* * *"],
)
def test_a_label_region_run_into_the_title_is_dropped(head):
    inp = tagger_input(("text", head), TITLE)
    tags = label(inp, ("TITLE", head), ("TITLE", TITLE[1]))
    got = _read(inp, tags)
    assert got.title_keywords.title == TITLE[1]
    assert _read(inp, tags, rules=False).title_keywords.title == f"{head} {TITLE[1]}"


def test_the_short_title_of_a_running_head_is_dropped_when_its_label_is_left_out():
    inp = tagger_input(("header", "Running head: QUIET RIVERS"), TITLE)
    tags = label(inp, ("TITLE", "QUIET RIVERS"), ("TITLE", TITLE[1]))
    assert _read(inp, tags).title_keywords.title == TITLE[1]


def test_a_title_that_starts_below_a_running_head_in_the_same_box_stays_whole():
    inp = tagger_input(
        ("doc_title", "Running head: QUIET RIVERS\nGrowth of reeds in"), ("doc_title", "the plain")
    )
    tags = label(inp, ("TITLE", "Growth of reeds in"), ("TITLE", "the plain"))
    assert _read(inp, tags).title_keywords.title == "Growth of reeds in the plain"


@pytest.mark.parametrize(
    ("rubric", "tagged"),
    [("Research article | Field notes", "Research"), ("DELTA NOTES | FIELD NOTES", "DELTA NOTES")],
    ids=["rubric-word", "capitals"],
)
def test_a_rubric_the_tagger_stopped_the_title_in_is_dropped(rubric, tagged):
    inp = tagger_input(("text", rubric), TITLE)
    tags = label(inp, ("TITLE", tagged), ("TITLE", TITLE[1]))
    assert _read(inp, tags).title_keywords.title == TITLE[1]


@pytest.mark.parametrize(
    ("first", "tagged"),
    [
        ("Growth of reeds in the quiet rivers of the plain", "Growth of reeds in the quiet rivers"),
        ("GROWTH OF REEDS IN THE QUIET RIVERS OF THE PLAIN", "GROWTH OF REEDS IN THE QUIET RIVERS"),
        ("A review of reed growth in the plain", "A review of reed growth"),
    ],
    ids=["plain", "capitals", "rubric-word"],
)
def test_a_title_line_whose_end_the_tagger_missed_is_no_rubric(first, tagged):
    inp = tagger_input(("doc_title", first), ("doc_title", "over nine summers"))
    tags = label(inp, ("TITLE", tagged), ("TITLE", "over nine summers"))
    assert _read(inp, tags).title_keywords.title == f"{tagged} over nine summers"


@pytest.mark.parametrize(
    ("first_row", "tagged"),
    [
        ("Field notes", "Field"),  # one untagged word: the title's own line may go on
        ("Quiet rivers of", "Quiet rivers of"),  # a title printed over two regions
    ],
)
def test_a_title_over_two_regions_keeps_its_first_line(first_row, tagged):
    inp = tagger_input(("doc_title", first_row), ("doc_title", "the plain"))
    tags = label(inp, ("TITLE", tagged), ("TITLE", "the plain"))
    assert _read(inp, tags).title_keywords.title == f"{tagged} the plain"


def test_a_title_continued_on_an_inside_tag_keeps_its_first_line():
    inp = tagger_input(("doc_title", "Quiet rivers of the"), ("doc_title", "wide plain"))
    tags = label(inp, ("TITLE", "Quiet rivers"), ("TITLE", "wide plain"))
    tags[tags.index("B-TITLE", 2)] = "I-TITLE"
    assert _read(inp, tags).title_keywords.title == "Quiet rivers wide plain"
