"""The title as printed: without a running head or a label, and with its first words."""

from __future__ import annotations

import time
from dataclasses import replace

import pytest

from bibr.front_tagger.assemble import assemble
from bibr.front_tagger.contract import build_tagger_input

from .helpers import label, regions, tagger_input

TITLE = "Growth of the Reeds along Quiet Rivers"
SUBTITLE = "A Study of Nine Summers"


def _title(inp, tags, conf=None, *, rules=True):
    got = assemble(inp, tags, conf or [1.0] * len(inp.words), rules=rules)
    return got.title_keywords.title


def _boxes(*rows, tagged=None):
    """The title read from boxes that are tagged as one, but for a label in ``tagged``."""
    inp = tagger_input(*rows)
    spans = tagged or [" ".join(text.split()) for _, text in rows]
    return _title(inp, label(inp, *(("TITLE", span) for span in spans)))


# --- a running head above the title


@pytest.mark.parametrize("head", ["Reeds along Quiet Rivers", "REEDS ALONG QUIET RIVERS 1"])
def test_a_running_head_that_shortens_the_title_is_dropped(head):
    inp = tagger_input(("header", head), ("text", TITLE))
    tags = label(inp, ("TITLE", head), ("TITLE", TITLE))
    assert _title(inp, tags) == TITLE
    assert _title(inp, tags, rules=False) == f"{head} {TITLE}"


def _over_two_pages(first, other, *, lower=0.0, kind="header"):
    rows = regions(("header", first), ("doc_title", TITLE), page=0)
    rows += regions((kind, other), ("text", "Reeds grow tall."), page=1)
    rows[2] = replace(rows[2], y0=rows[2].y0 + lower)
    inp = build_tagger_input(rows)
    return _title(inp, label(inp, ("TITLE", first), ("TITLE", TITLE)))


def test_a_running_head_with_other_words_is_known_by_the_next_page():
    assert _over_two_pages("Counting plants 1", "Counting plants 2") == TITLE


@pytest.mark.parametrize(
    ("first", "other", "lower", "kind"),
    [
        ("Counting plants", "Reed Review 12", 0.0, "header"),  # another running head
        ("Counting plants", "Counting plants", 0.1, "header"),  # it comes back further down
        ("Counting plants", "Counting plants", 0.0, "doc_title"),  # the title on every page
        ("Counting plants in 1998", "12", 0.0, "header"),
        ("Rivers:", "Reed Review 12", 0.0, "header"),  # one word of the title
        ("The end of the", "Reed Review 12", 0.0, "header"),  # its small words
        ("Reeds along Quiet Rivers:", "Reeds along Quiet Rivers:", 0.0, "header"),
        ("Growth of the many plants along", "Reed Review 12", 0.0, "header"),
    ],
)
def test_a_first_line_the_layout_calls_a_header_stays(first, other, lower, kind):
    assert _over_two_pages(first, other, lower=lower, kind=kind) == f"{first} {TITLE}"


def test_of_two_headers_neither_is_known_to_be_the_running_head():
    assert _boxes(("header", TITLE), ("header", "Reeds along Quiet Rivers")).startswith(TITLE)


def test_a_running_head_over_two_lines_is_dropped():
    head = "Running head: REEDS ALONG THE\nWIDE WATERS"
    tagged = ["REEDS ALONG THE WIDE WATERS", TITLE]
    assert _boxes(("doc_title", head), ("doc_title", TITLE), tagged=tagged) == TITLE


@pytest.mark.parametrize(
    ("head", "title", "tagged"),
    [
        ("REED GROWTH", TITLE.upper(), "TITLE"),
        ("REED GROWTH", TITLE.upper(), "BOX"),
        # The line of the label is the longest: its break says nothing.
        ("REEDS AND HERONS OF THE WIDE PLAIN", TITLE.upper(), "TITLE"),
        ("REEDS AND HERONS OF THE WIDE PLAIN", TITLE, "BOX"),
    ],
)
def test_a_title_below_a_running_head_in_its_box_stays(head, title, tagged):
    boxes = ("doc_title", f"Running head: {head}\n{title}"), ("doc_title", SUBTITLE)
    first = title if tagged == "TITLE" else f"{head} {title}"
    assert _boxes(*boxes, tagged=[first, SUBTITLE]) == f"{first} {SUBTITLE}"


def test_a_title_in_capitals_below_a_running_head_can_go_on_in_the_next_box():
    box = "Running head: REEDS AND HERONS OF THE PLAIN\nGROWTH OF THE REEDS ALONG"
    tagged = ["REEDS AND HERONS OF THE PLAIN GROWTH OF THE REEDS ALONG", "QUIET RIVERS"]
    got = _boxes(("doc_title", box), ("doc_title", "QUIET RIVERS"), tagged=tagged)
    assert got.endswith("GROWTH OF THE REEDS ALONG QUIET RIVERS")


def test_a_running_head_in_the_title_s_own_box_is_dropped():
    box = f"GROWTH OF REEDS ALONG QUIET RIVERS\n{TITLE}:\n{SUBTITLE}"
    assert _boxes(("doc_title", box)) == f"{TITLE}: {SUBTITLE}"


@pytest.mark.parametrize(
    "box",
    [
        "THE QUIET RIVER PROJECT\nDesign of a long study of reeds",
        "COUNTING THE REEDS AND HERONS:\nCounting Reeds and Herons in Nine Summers",
        "COUNTING THE REEDS IN SUMMER\nA Scale for Counting the Reeds in Summer",
        "REEDS OF THE WIDE PLAIN\nReeds and Herons through Nine Summers",
        "THE GROWTH OF THE\nREEDS AND OF THE Phragmites IN THE PLAIN",
    ],
)
def test_a_first_line_in_capitals_can_be_the_title(box):
    # On the next page it is the running head.
    title = " ".join(box.split())
    rows = regions(("doc_title", box), page=0)
    rows += regions(("header", box.splitlines()[0]), ("text", "Reeds grow tall."), page=1)
    inp = build_tagger_input(rows)
    assert _title(inp, label(inp, ("TITLE", title))) == title


# --- a label in front of the title


@pytest.mark.parametrize(
    "name",
    ["Title:", "TITLE :", "Full title:", "Title of  the  paper:  ", "Titel:", "Título:"],
)
def test_a_label_that_names_the_title_is_dropped(name):
    inp = tagger_input(("doc_title", f"{name} {TITLE}"))
    assert _title(inp, label(inp, ("TITLE", f"{name} {TITLE}"))) == TITLE


@pytest.mark.parametrize("name", ["Research report:", "Title IX:", "Titles and reeds:"])
def test_a_label_that_belongs_to_the_title_stays(name):
    assert _boxes(("doc_title", f"{name} {TITLE}")) == f"{name} {TITLE}"


# --- a title printed twice


@pytest.mark.parametrize(
    ("kind", "above", "tagged"),
    [
        ("text", f"To cite: Vale N, Holt I. {TITLE}. Reed Review.", f"{TITLE}. Reed Review"),
        ("doc_title", f"Title: {TITLE} ANONYMISED FOR REVIEW", None),
    ],
)
def test_a_title_printed_above_itself_is_read_once(kind, above, tagged):
    own = f"Title: {TITLE}"
    assert _boxes((kind, above), ("doc_title", own), tagged=[tagged or above, own]) == TITLE


def test_the_print_with_the_subtitle_stays():
    full = f"{TITLE}: {SUBTITLE}"
    assert _boxes(("doc_title", full), ("doc_title", TITLE)) == full


@pytest.mark.parametrize("kind", ["text", "doc_title"])
def test_a_short_title_below_does_not_take_the_place_of_the_title(kind):
    inp = tagger_input(("doc_title", TITLE), (kind, "Short title: Reeds along Quiet Rivers"))
    tags = label(inp, ("TITLE", TITLE), ("TITLE", "Reeds along Quiet Rivers"))
    assert _title(inp, tags).startswith(TITLE)


def test_a_second_box_in_running_text_does_not_take_the_place_of_the_title():
    assert _boxes(("doc_title", f"On the {TITLE}"), ("text", TITLE)).startswith("On the")


def test_the_last_word_in_a_box_of_its_own_is_no_second_print():
    rows = ("doc_title", "Reeds along Rivers and Herons on"), ("doc_title", "Rivers")
    assert _boxes(*rows) == "Reeds along Rivers and Herons on Rivers"


def _boxed_twice(line, *, inside=True, page=0):
    """The title's box reaches down over the box of ``line``, or stands on another page."""
    rows = regions(("doc_title", TITLE), ("text", line), ("text", "Nora Vale"))
    if inside:
        rows[0] = replace(rows[0], y1=rows[1].y1)
    rows[1:] = [replace(row, page=page) for row in rows[1:]]
    inp = build_tagger_input(rows)
    return _title(inp, label(inp, ("TITLE", TITLE), ("TITLE", line)))


def test_a_line_boxed_twice_is_read_once():
    assert _boxed_twice("Rivers") == TITLE
    assert _boxed_twice("in Summer") == f"{TITLE} in Summer"
    assert _boxed_twice("Rivers", inside=False) == f"{TITLE} Rivers"
    assert _boxed_twice("Rivers", page=1) == f"{TITLE} Rivers"


# --- the first words of the title


def _cut(box, tagged, sure=0.7, kind="doc_title"):
    """The tagger took what stands before ``tagged`` in the box for page furniture."""
    inp = tagger_input((kind, box))
    head = " ".join(box.split()).removesuffix(tagged).strip()
    tags = label(inp, ("FURNITURE", head), ("TITLE", tagged))
    first = tags.index("B-TITLE")
    got = assemble(inp, tags, [sure] * first + [1.0] * (len(tags) - first), rules=True)
    return got.title_keywords.title, got.confidence["title"]


@pytest.mark.parametrize(
    ("box", "tagged"),
    [
        (f"Molecular {TITLE}", TITLE),
        (f"({TITLE})", f"{TITLE})"),
        ("12 Weeks of Counting\nin the Quiet Rivers of the Plain", None),
        # The line is full: "Threats" would not have fitted in.
        ("Emerging Water Plant Virus\nThreats from the Reeds and\nHerons of the Plain", None),
    ],
)
def test_first_words_the_tagger_was_unsure_of_belong_to_the_title(box, tagged):
    whole = " ".join(box.split())
    tagged = tagged or whole.removeprefix("12 ").removeprefix("Emerging Water Plant Virus ")
    assert _cut(box, tagged) == (whole, 0.7)


@pytest.mark.parametrize(
    ("above", "sure"),
    [
        ("Case Study", 0.97),
        ("Review Article ", 0.7),
        ("Open Access ", 0.7),
        ("Chapter 3 ", 0.7),
        ("Title ", 0.7),
        ("FIELD NOTES ", 0.7),
        ("From the Field: ", 0.7),
        ("Running head REEDS ", 0.7),
        ("Received after the end of the last of nine summers ", 0.7),
        ("Reeds along Rivers ", 0.7),
        # The line ends although the title's first word would have fitted in.
        ("Case Study\n", 0.7),
        ("Accepted Manuscript\n", 0.7),
        ("Vale and Holt\n", 0.7),
        ("12\n", 0.7),
    ],
)
def test_a_label_over_the_title_in_its_box_is_not_taken_in(above, sure):
    assert _cut(f"{above} {TITLE}", TITLE, sure)[0] == TITLE


def test_a_line_break_in_a_narrow_box_says_nothing():
    assert _cut("Study Protocol\nReeds and Rivers", "Reeds and Rivers")[0] == "Reeds and Rivers"


def test_only_a_title_box_gives_its_first_words():
    assert _cut(f"Molecular {TITLE}", TITLE, kind="text")[0] == TITLE


def test_first_words_of_another_field_stay_out():
    inp = tagger_input(("doc_title", f"Reeds Today {TITLE}"))
    tags = label(inp, ("JOURNAL", "Reeds Today"), ("TITLE", TITLE))
    assert _title(inp, tags, [0.7] * len(tags)) == TITLE


# --- the number of a footnote


def _styled(text, styled):
    inp = build_tagger_input([replace(regions(("doc_title", text))[0], styled=styled)])
    return _title(inp, label(inp, ("TITLE", text)))


@pytest.mark.parametrize("end", ["Rivers", "2020–2024", "Rivers?"])
def test_the_raised_number_of_a_footnote_is_no_title_text(end):
    title = f"Growth of the Reeds, {end}"
    assert _styled(f"{title}1", f"{title}<sup>1</sup>") == title


def test_the_number_of_a_footnote_can_be_a_character_of_its_own():
    assert _boxes(("doc_title", f"{TITLE}¹")) == TITLE
    assert _boxes(("doc_title", f"{TITLE} ¹")) == TITLE


@pytest.mark.parametrize(
    ("text", "styled"),
    [
        ("Reeds per inch2", "Reeds per inch<sup>2</sup>"),
        ("Reeds and R1", "Reeds and R<sup>1</sup>"),
        ("Reeds at nine mmol−1", "Reeds at nine mmol<sup>−1</sup>"),
        ("Reeds with Iodine131", "Reeds with Iodine<sup>131</sup>"),
        ("Reeds after COVID1", "Reeds after COVID1"),
    ],
)
def test_a_number_that_is_part_of_the_title_stays(text, styled):
    assert _styled(text, styled) == text


def test_a_long_box_is_read_in_linear_time():
    inp = tagger_input(("doc_title", "REEDS AND HERONS\n" + "reeds and herons " * 6000))
    tags = ["B-TITLE"] + ["I-TITLE"] * (len(inp.words) - 1)
    start = time.perf_counter()
    _title(inp, tags)
    assert time.perf_counter() - start < 10
