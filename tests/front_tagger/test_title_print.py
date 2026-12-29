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


def _unlabelled_head(head, other=None, *, kind="text", title=TITLE, apart=0.1):
    """A running head the layout model has no label for, and what page 2 has at its height."""
    rows = regions((kind, head), ("doc_title", title), page=0)
    rows += regions(("paragraph_title", other or "Abstract"), ("text", "Reeds grow."), page=1)
    rows = [
        replace(row, y0=y0, y1=y0 + 0.02)
        for row, y0 in zip(rows, (0.04, 0.06 + apart, 0.04, 0.2), strict=True)
    ]
    inp = build_tagger_input(rows)
    return _title(inp, label(inp, ("TITLE", head), ("TITLE", title)))


@pytest.mark.parametrize(
    ("head", "case"),
    [
        # It shortens the title and comes back.
        ("Reeds along Rivers", {"other": "Reeds along Rivers 2", "apart": 0.02}),
        # In capitals and well above the title, it comes back or shares half of its words.
        ("COUNTING PLANTS", {"other": "COUNTING PLANTS"}),
        ("REEDS AND HERONS ALONG WATER", {"kind": "doc_title"}),
        # The layout model takes only the title for one.
        ("Reeds and Herons along Water.", {}),
    ],
)
def test_a_running_head_is_known_without_its_label(head, case):
    assert _unlabelled_head(head, **case) == TITLE


@pytest.mark.parametrize(
    ("head", "case"),
    [
        ("Counting Plants", {"other": "Counting Plants"}),
        ("Reeds along Rivers:", {"other": "Reeds along Rivers:"}),
        ("COUNTING PLANTS", {}),
        ("COUNTING PLANTS", {"other": "COUNTING PLANTS", "title": TITLE.upper()}),
        ("COUNTING PLANTS", {"other": "COUNTING PLANTS", "apart": 0.02}),  # the first line
        ("REEDS AND HERONS ALONG WATER", {"apart": 0.02}),
        ("Reeds and Herons along Water", {"apart": 0.02}),
        ("Reeds and Herons along Water", {"kind": "doc_title"}),
        ("Reeds in the Plain", {}),
    ],
)
def test_a_first_line_without_a_label_stays(head, case):
    assert _unlabelled_head(head, **case) == f"{head} {case.get('title', TITLE)}"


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


# --- what is printed below the title


@pytest.mark.parametrize(
    "below",
    [
        "Short Title: Reeds along Rivers",
        "Running title: Reeds along Rivers",
        "Short running head: REEDS",
        "Kurztitel: Schilf an Flüssen",
        "Título corto: Los juncos",
        "This paper is under review. The published version may differ",
        "This is a preprint of a chapter in Reeds of the Plain",
        "This is the first draft of the manuscript",
        "--Manuscript Draft--",
    ],
)
def test_a_line_below_that_is_no_title_is_dropped(below):
    assert _boxes(("doc_title", f"{TITLE}\n{below}")) == TITLE
    assert _boxes(("doc_title", TITLE), ("text", below)) == TITLE


@pytest.mark.parametrize(
    "below",
    [
        "Short Title Lists of the Plain",
        "This Is How They Grow",
        "This Paper River: A Study of Nine Summers",
        "Running Waters: A Study of Nine Summers",
        "Manuscript Drafts of Nine Summers",
    ],
)
def test_a_line_below_that_goes_on_with_the_title_stays(below):
    assert _boxes(("doc_title", f"{TITLE}\n{below}")) == f"{TITLE} {below}"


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


def _first_line_boxed_twice(second, *, down=0.0):
    rows = regions(("doc_title", "Quiet Rivers (QR8):"), ("text", second), ("text", "Nora Vale"))
    rows[1] = replace(rows[1], y0=rows[0].y0 + 0.01 + down)
    inp = build_tagger_input(rows)
    return _title(inp, label(inp, ("TITLE", "Quiet Rivers (QR8):"), ("TITLE", second)))


def test_a_first_line_boxed_twice_is_read_once():
    whole = f"Quiet Rivers (QR8): {SUBTITLE}"
    assert _first_line_boxed_twice(whole) == whole
    assert _first_line_boxed_twice(whole, down=0.3) == f"Quiet Rivers (QR8): {whole}"
    assert _first_line_boxed_twice(SUBTITLE) == whole


# --- a title in a citation above


CITED = "Vale, N. (2024). Reeds and Herons through Nine Summers. Reed Review, 12."


def _cited(
    kind="text", own="doc_title", above=CITED, title="Reeds and Herons through Nine Summers"
):
    inp = tagger_input((kind, above), (own, TITLE), ("text", "Nora Vale"))
    tags = label(inp, ("TITLE", title), ("JOURNAL", "Reed Review"), ("TITLE", TITLE))
    return _title(inp, tags)


def test_the_title_in_its_own_box_goes_before_one_that_is_cited():
    assert _cited() == TITLE


def test_a_missed_title_goes_before_one_that_is_cited():
    cited = "Reeds and Herons through Nine Summers"

    def read(kind, own):
        inp = tagger_input(("text", CITED), (kind, own), ("text", "Nora Vale"))
        names = [("GIVEN", "Nora"), ("FAMILY", "Vale")]
        return _title(inp, label(inp, ("FURNITURE", "Vale, N."), ("TITLE", cited), *names))

    # With the words of the cited one, or in a title box.
    assert read("text", cited.upper()) == cited.upper()
    assert read("doc_title", TITLE) == TITLE
    assert read("text", "A Note on the Field") == cited


@pytest.mark.parametrize(
    "case",
    [
        {"kind": "doc_title"},
        {"own": "text"},
        {"above": "Reeds and Herons through Nine Summers. Reed Review, 12 (2024)."},
        {"above": "Article title: Reeds and Herons through Nine Summers. Reed Review, 2024."},
        {"above": "Field notes. Reeds and Herons through Nine Summers. Reed Review, 12."},
    ],
)
def test_the_title_printed_first_stays_when_it_is_not_cited(case):
    assert _cited(**case) == "Reeds and Herons through Nine Summers"


def test_a_subtitle_is_no_version_in_another_language():
    # "Do No" is Portuguese as well.
    rows = ("doc_title", "Watch and Do No Harm:"), ("doc_title", "The reeds along quiet rivers")
    assert _boxes(*rows) == "Watch and Do No Harm: The reeds along quiet rivers"


# --- a title the tagger missed


def _missed(*rows, names="Nora Vale", other=(), conf=0.8, places=None, sizes=None):
    """The title when nothing but the authors (and ``other``) is tagged."""
    boxes = regions(*rows, ("text", names))
    for n, (y0, y1) in (places or {}).items():
        boxes[n] = replace(boxes[n], y0=y0, y1=y1)
    for n, size in (sizes or {}).items():
        boxes[n] = replace(boxes[n], font_size=size)
    inp = build_tagger_input(boxes)
    given, family = names.split()
    tags = label(inp, *other, ("GIVEN", given), ("FAMILY", family))
    return assemble(inp, tags, [conf] * len(tags), rules=True)


def _title_of(*rows, **kwargs):
    return _missed(*rows, **kwargs).title_keywords.title


def test_a_title_the_tagger_missed_is_read_above_the_authors():
    got = _missed(("header", "Reeds"), ("doc_title", TITLE))
    assert got.title_keywords.title == TITLE
    assert got.confidence["title"] == pytest.approx(0.2)
    assert "no_title" in got.problems  # another reader is asked for it all the same


def test_a_missed_title_goes_on_in_the_boxes_below_its_first_line():
    first, last = "Growth of the Reeds along the", "Quiet Rivers"
    assert _title_of(("doc_title", first), ("text", last)) == f"{first} {last}"
    label_above = ("text", "Written by:")
    assert _title_of(("doc_title", first), ("text", last), label_above) == f"{first} {last}"
    # Neither what stands above its first line ...
    assert _title_of(("text", "Reed Review 12"), ("doc_title", TITLE)) == TITLE
    assert _title_of(("text", "Reed Review 12"), ("text", TITLE)) == TITLE
    # ... nor a title box further up or in other letters.
    places = {0: (0.05, 0.08), 1: (0.4, 0.43)}
    assert _title_of(("doc_title", "Reed Review"), ("doc_title", TITLE), places=places) == TITLE
    sizes = {0: 8.0, 1: 14.0}
    assert _title_of(("doc_title", "Reed Review"), ("doc_title", TITLE), sizes=sizes) == TITLE


def test_the_subtitle_of_a_running_head_is_the_title():
    got = _title_of(("header", "REEDS"), ("doc_title", TITLE), other=[("SUBTITLE", TITLE)])
    assert got == TITLE


def test_the_authors_are_those_whose_names_begin_a_box():
    inp = tagger_input(("doc_title", TITLE), ("text", "By Dr. Nora Vale"))
    assert _title(inp, label(inp, ("GIVEN", "Nora"), ("FAMILY", "Vale"))) == TITLE
    sheet = ("text", "Number: 12 Sent in on the first of May by Vale")
    assert _title_of(sheet, ("doc_title", TITLE), other=[("FAMILY", "Vale")]) == TITLE


@pytest.mark.parametrize(
    ("rows", "other"),
    [
        ([("header", TITLE)], []),
        ([("reference_content", f"Vale, N. {TITLE}.")], []),
        ([("text", TITLE)], [("AFFILIATION", TITLE)]),
        ([("text", TITLE), ("text", "The reeds of the plain, says Vale")], [("FAMILY", "Vale")]),
        ([("doc_title", "Original Research Article")], []),
        ([("doc_title", "Reed Review")], []),
        ([("text", "Reeds grow tall in the plain. " * 10)], []),
        ([], []),
    ],
)
def test_what_is_no_title_above_the_authors_is_not_read_as_one(rows, other):
    assert not _title_of(*rows, other=other)


def _without_title_page(heading, *, kind="paragraph_title", first="Abstract", names=False):
    rows = regions(
        ("header", "REEDS 1"), ("paragraph_title", first), ("abstract", "Reeds."), page=0
    )
    text = "Reeds grow tall in the plain, said Vale"
    rows += regions(("header", "REEDS 2"), (kind, heading), ("text", text), page=1)
    inp = build_tagger_input(rows)
    return _title(inp, label(inp, ("ABSTRACT", "Reeds."), *([("FAMILY", "Vale")] if names else [])))


def test_a_manuscript_without_a_title_page_has_its_title_over_the_text():
    assert _without_title_page(TITLE) == TITLE


@pytest.mark.parametrize(
    "case",
    [
        {"heading": "Background and Theory of Reeds"[:21]},
        {"heading": "1. The Growth of Reeds along Rivers"},
        {"heading": TITLE, "kind": "text"},
        {"heading": TITLE, "first": "Growth"},
        {"heading": TITLE, "names": True},
    ],
)
def test_another_heading_over_the_text_is_no_title(case):
    assert not _without_title_page(**case)


# --- the first and last words of the title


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


def test_a_first_word_the_tagger_was_unsure_of_brings_the_others():
    inp = tagger_input(("doc_title", f"Counting Reeds {TITLE}"))
    tags = label(inp, ("FURNITURE", "Counting Reeds"), ("TITLE", TITLE))
    sure = [0.95, 0.85] + [1.0] * (len(tags) - 2)
    assert _title(inp, tags, sure) == f"Counting Reeds {TITLE}"


@pytest.mark.parametrize(
    ("box", "whole"),
    [
        (f"{TITLE} (QR8)\nNora Vale", f"{TITLE} (QR8)"),
        (f"{TITLE} “QR8”\nNora Vale", f"{TITLE} “QR8”"),
        (f"{TITLE})\nNora Vale", TITLE),
    ],
)
def test_the_bracket_that_ends_the_title_belongs_to_it(box, whole):
    inp = tagger_input(("text", box))
    tagged = whole.rstrip(")”")
    assert (
        _title(inp, label(inp, ("TITLE", tagged), ("GIVEN", "Nora"), ("FAMILY", "Vale"))) == whole
    )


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
