"""Author lists as manuscripts print them: "Family, Initials", one card per author, one box per line."""

from __future__ import annotations

from dataclasses import replace

import pytest

from bibr.front_tagger.assemble import assemble
from bibr.front_tagger.byline_boxes import with_byline_joined

from .helpers import label, regions, tagger_input

_TITLE = "Tidal patterns of the northern shelf"
_LIST = "Reed, A. 1, Heron, B. C. 2, & Marn, D. 1"
_ITEMS = [
    ("FAMILY", "Reed"),
    ("GIVEN", "A."),
    ("AUTHOR_MARK", "1"),
    ("FAMILY", "Heron"),
    ("GIVEN", "B. C."),
    ("AUTHOR_MARK", "2"),
    ("FAMILY", "Marn"),
    ("GIVEN", "D."),
    ("AUTHOR_MARK", "1"),
]


def _authors(rows, spans):
    inp = tagger_input(("doc_title", _TITLE), *rows)
    tags = label(inp, ("TITLE", _TITLE), *spans)
    return assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors


def _names(rows, spans):
    return [(a.given, a.family) for a in _authors(rows, spans)]


# "Family, Initials".
def test_a_full_name_further_down_does_not_split_a_list_of_family_names_and_initials():
    contact = "Correspondence: Orla Venn, Norland University"
    spans = [*_ITEMS, ("GIVEN", "Orla"), ("FAMILY", "Venn")]
    assert _names([("text", _LIST), ("text", contact)], spans) == [
        ("A.", "Reed"),
        ("B. C.", "Heron"),
        ("D.", "Marn"),
        ("Orla", "Venn"),
    ]


def test_the_same_people_with_their_full_names_below_the_list_are_no_further_authors():
    rows = [
        ("text", _LIST),
        ("text", "Bea C. Heron, Norland University, bea@norland.example"),
        ("text", "Correspondence: Dee Marn, Department of Sand, Lake University"),
    ]
    below = [
        ("GIVEN", "Bea C."),
        ("FAMILY", "Heron"),
        ("AFFILIATION", "Norland University"),
        ("EMAIL", "bea@norland.example"),
        ("GIVEN", "Dee"),
        ("FAMILY", "Marn"),
        ("AFFILIATION", "Department of Sand, Lake University"),
    ]
    authors = _authors(rows, [*_ITEMS, *below])
    assert [(a.given, a.family) for a in authors] == [
        ("A.", "Reed"),
        ("Bea C.", "Heron"),
        ("Dee", "Marn"),
    ]
    assert authors[1].email == "bea@norland.example"
    assert authors[1].affiliation == "Norland University"
    assert authors[2].affiliation == "Department of Sand, Lake University"


def test_two_people_with_the_same_family_name_and_initial_stay_as_they_are_printed():
    line = "Reed, A., Reed, A. B., Marn, D."
    items = [("FAMILY", "Reed"), ("GIVEN", "A."), ("FAMILY", "Reed"), ("GIVEN", "A. B.")]
    items += [("FAMILY", "Marn"), ("GIVEN", "D.")]
    rows = [("text", line), ("text", "Correspondence: Ada Reed")]
    assert _names(rows, [*items, ("GIVEN", "Ada"), ("FAMILY", "Reed")]) == [
        ("A.", "Reed"),
        ("A. B.", "Reed"),
        ("D.", "Marn"),
        ("Ada", "Reed"),
    ]


@pytest.mark.parametrize("left_out", ["Reed", "Heron"])
def test_a_family_name_left_out_of_a_list_of_family_names_and_initials_is_read(left_out):
    line = "Reed, A., Heron, B. C., Marn, D., Venn, O."
    items = [("FAMILY", "Reed"), ("GIVEN", "A."), ("FAMILY", "Heron"), ("GIVEN", "B. C.")]
    items += [("FAMILY", "Marn"), ("GIVEN", "D."), ("FAMILY", "Venn"), ("GIVEN", "O.")]
    assert _names([("text", line)], [item for item in items if item[1] != left_out]) == [
        ("A.", "Reed"),
        ("B. C.", "Heron"),
        ("D.", "Marn"),
        ("O.", "Venn"),
    ]


def test_the_rest_of_a_family_name_left_out_stays_with_it():
    rows = [("text", "Reed III, A., Heron, B. C., Marn, D.")]
    spans = [("FAMILY", "Reed"), ("GIVEN", "A."), ("FAMILY", "Heron"), ("GIVEN", "B. C.")]
    spans += [("FAMILY", "Marn"), ("GIVEN", "D.")]
    assert [family for _, family in _names(rows, spans)] == ["Reed III", "Heron", "Marn"]


def test_a_small_letter_behind_an_initial_is_the_mark_of_an_address():
    rows = [("text", "De Venn, K. a, Marn, I. b"), ("text", "a Norland University")]
    spans = [("FAMILY", "De Venn"), ("GIVEN", "K. a"), ("FAMILY", "Marn"), ("GIVEN", "I. b")]
    spans += [("AFF_MARK", "a"), ("AFFILIATION", "Norland University")]
    authors = _authors(rows, spans)
    assert [(a.given, a.family) for a in authors] == [("K.", "De Venn"), ("I.", "Marn")]
    assert authors[0].affiliation == "Norland University"


def test_given_names_first_with_a_one_name_author_stay_apart():
    line = "Ada Reed, Suprihatin, Siti Nuraini"
    spans = [("GIVEN", "Ada"), ("FAMILY", "Reed"), ("FAMILY", "Suprihatin")]
    spans += [("GIVEN", "Siti"), ("FAMILY", "Nuraini")]
    assert _names([("text", line)], spans) == [
        ("Ada", "Reed"),
        ("", "Suprihatin"),
        ("Siti", "Nuraini"),
    ]


# One card per author.
_CARDS = [
    "Ada Kell\nORCID: 0000-0001-0000-0001\nDepartment of Sand, Norland University",
    "#Ivo Marn\nDepartment of Tides, Norland University\nivo@norland.example",
]
_CONTACTS = [("ORCID", "0000-0001-0000-0001"), ("EMAIL", "ivo@norland.example")]


def test_cards_with_contact_data_are_authors_when_the_tagger_read_no_name():
    authors = _authors([("text", card) for card in _CARDS], _CONTACTS)
    assert [(a.given, a.family) for a in authors] == [("Ada", "Kell"), ("Ivo", "Marn")]
    assert authors[1].affiliation == "Department of Tides, Norland University"
    assert authors[1].email == "ivo@norland.example"


def test_one_card_alone_is_no_author():
    rows = [("text", "Orla Venn"), ("text", _CARDS[1])]
    spans = [("GIVEN", "Orla"), ("FAMILY", "Venn")]
    assert _names(rows, [*spans, _CONTACTS[1]]) == [("Orla", "Venn")]


def test_contact_cards_below_a_line_of_authors_are_no_further_authors():
    rows = [("text", "Orla Venn, Tea Roth"), *(("text", card) for card in _CARDS)]
    spans = [("GIVEN", "Orla"), ("FAMILY", "Venn"), ("GIVEN", "Tea"), ("FAMILY", "Roth")]
    assert _names(rows, [*spans, *_CONTACTS]) == [("Orla", "Venn"), ("Tea", "Roth")]


def test_contact_cards_of_authors_read_above_name_nobody_new():
    rows = [("text", "Ada Kell"), ("text", "Ivo Marn"), *(("text", card) for card in _CARDS)]
    spans = [("GIVEN", "Ada"), ("FAMILY", "Kell"), ("GIVEN", "Ivo"), ("FAMILY", "Marn")]
    assert _names(rows, [*spans, *_CONTACTS]) == [("Ada", "Kell"), ("Ivo", "Marn")]


def test_a_contact_card_with_a_shorter_name_of_an_author_above_names_nobody_new():
    rows = [("text", "Ada W. Kell"), ("text", "Ivo Marn"), *(("text", card) for card in _CARDS)]
    rows[-1] = ("text", _CARDS[1].replace("Ivo Marn", "Tea Roth"))
    spans = [("GIVEN", "Ada W."), ("FAMILY", "Kell"), ("GIVEN", "Ivo"), ("FAMILY", "Marn")]
    assert _names(rows, [*spans, *_CONTACTS]) == [("Ada W.", "Kell"), ("Ivo", "Marn")]


@pytest.mark.parametrize(
    "head", ["Contact and data", "Norland University", "Ada Kell and Bea Moss"]
)
def test_a_first_line_that_is_no_single_name_makes_no_card(head):
    rows = [("text", f"{head}\n{card.partition(chr(10))[2]}") for card in _CARDS]
    assert _names(rows, _CONTACTS) == []


# One box per printed line.
def _lines(*styled: str, gap: float = 0.018, label: str = "text", x0s=()):
    plain = [s.replace("<sup>", "").replace("</sup>", "").replace("&amp;", "&") for s in styled]
    rows, top = [], 0.2
    for i, (region, line) in enumerate(
        zip(regions(*((label, text) for text in plain)), styled, strict=True)
    ):
        x0 = x0s[i] if x0s else 0.1
        rows.append(replace(region, styled=line, x0=x0, x1=1 - x0, y0=top, y1=top + 0.014))
        top += 0.014 + gap
    return rows


_FIRST = "Ada Kell<sup>a,b</sup>, Ivo Marn<sup>c</sup>, Patricia van"


def test_an_author_list_with_a_box_for_every_line_is_one_region():
    last = "Moss<sup>c</sup>, &amp; Bea Heron<sup>a</sup>"
    middle = "Venn<sup>c,d</sup>, Dee De Roth<sup>b</sup>, Cy"
    (joined,) = with_byline_joined(_lines(_FIRST, middle, last))
    assert joined.text.splitlines() == [
        "Ada Kella,b, Ivo Marnc, Patricia van",
        "Vennc,d, Dee De Rothb, Cy",
        "Mossc, & Bea Herona",
    ]
    assert joined.styled == "\n".join([_FIRST, middle, last])
    assert (joined.index, joined.y0) == (0, 0.2)
    assert joined.y1 == pytest.approx(0.278)


def test_a_centred_author_list_is_joined_too():
    lines = _lines(_FIRST, "Venn<sup>c</sup>", x0s=(0.1, 0.4))
    assert len(with_byline_joined(lines)) == 1


@pytest.mark.parametrize(
    "below",
    [
        "<sup>a</sup>Department of Sand, Norland University",
        "<sup>*</sup>Ada Kell and Ivo Marn share first authorship.",
        "<sup>1</sup>Norland Research, <sup>2</sup>Openmarsh, <sup>3</sup>Kivmere",
        "Patricia van Venn",
        "Venn<sup>c</sup> (0000-0001-0000-0001)",
        "Tides move sand<sup>3</sup>, as Kell<sup>4</sup> found.",
    ],
)
def test_a_line_that_is_no_list_of_names_is_not_joined(below):
    assert len(with_byline_joined(_lines(_FIRST, below))) == 2


def test_names_in_boxes_of_their_own_are_not_joined():
    assert len(with_byline_joined(_lines("Ada Kell<sup>a</sup>", "Ivo Marn<sup>b</sup>"))) == 2


@pytest.mark.parametrize(
    "layout", [{"gap": 0.06}, {"label": "paragraph_title"}, {"x0s": (0.1, 0.3, 0.1)}]
)
def test_boxes_that_do_not_follow_each_other_as_lines_are_not_joined(layout):
    x0s = layout.pop("x0s", ())
    lines = _lines(_FIRST, "Venn<sup>c</sup>, Dee Roth<sup>b</sup>", x0s=x0s[:2], **layout)
    if x0s:
        lines[1] = replace(lines[1], x1=0.95)
    assert len(with_byline_joined(lines)) == 2


def test_only_the_first_page_is_joined():
    lines = [replace(r, page=1) for r in _lines(_FIRST, "Venn<sup>c</sup>, Dee Roth<sup>b</sup>")]
    assert len(with_byline_joined(lines)) == 2
    assert len(with_byline_joined(lines, first_page_index=1)) == 1


def test_pages_without_text_have_no_authors():
    # The first pages of some manuscripts are pictures.
    inp = tagger_input(("doc_title", ""), ("text", ""))
    assert not inp.words
    result = assemble(inp, [], [], rules=True)
    assert "no_authors" in result.problems
    assert not (result.byline and result.byline.authors)


def test_unclosed_parenthetical_nickname_tagged_family_recovers_given_and_surname():
    line = "Hang (Heather) Do1 Yujie Fu1"
    spans = [
        ("FAMILY", "Hang (Heather"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Yujie"),
        ("FAMILY", "Fu"),
        ("AUTHOR_MARK", "1"),
    ]
    assert _names([("text", line)], spans) == [
        ("Hang (Heather)", "Do"),
        ("Yujie", "Fu"),
    ]


def test_single_letter_middle_initial_merged_into_family_moves_to_given():
    line = (
        "Morena Raiola1, Jorge N Domínguez2, John F. Kennedy3, Sean O'Brien4, "
        "Sean O Brien5, Maria D Angelo6, João E Silva7, John D. Rockefeller8"
    )
    spans = [
        ("GIVEN", "Morena"),
        ("FAMILY", "Raiola"),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Jorge"),
        ("FAMILY", "N Domínguez"),
        ("AUTHOR_MARK", "2"),
        ("GIVEN", "John"),
        ("FAMILY", "F. Kennedy"),
        ("AUTHOR_MARK", "3"),
        ("GIVEN", "Sean"),
        ("FAMILY", "O'Brien"),
        ("AUTHOR_MARK", "4"),
        ("GIVEN", "Sean"),
        ("FAMILY", "O Brien"),
        ("AUTHOR_MARK", "5"),
        ("GIVEN", "Maria"),
        ("FAMILY", "D Angelo"),
        ("AUTHOR_MARK", "6"),
        ("GIVEN", "João"),
        ("FAMILY", "E Silva"),
        ("AUTHOR_MARK", "7"),
        ("GIVEN", "John"),
        ("FAMILY", "D. Rockefeller"),
        ("AUTHOR_MARK", "8"),
    ]
    assert _names([("text", line)], spans) == [
        ("Morena", "Raiola"),
        ("Jorge N", "Domínguez"),
        ("John F.", "Kennedy"),
        ("Sean", "O'Brien"),
        ("Sean", "O Brien"),
        ("Maria", "D Angelo"),
        ("João", "E Silva"),
        ("John D.", "Rockefeller"),
    ]


@pytest.mark.parametrize(
    ("given", "family", "expected"),
    [
        *(("Ann", f"D{sign}Doe", ("Ann", f"D{sign}Doe")) for sign in "'’‘´`′-‐‑"),
        ("Ann", "O´Doe", ("Ann", "O´Doe")),
        ("Ann", "Ó Doe", ("Ann", "Ó Doe")),
        ("Ann", "O Doe", ("Ann", "O Doe")),
        ("Ann", "O. Doe", ("Ann O.", "Doe")),
        ("Ann", "D Doe", ("Ann D", "Doe")),
        ("Ann", "D Orange", ("Ann", "D Orange")),
        ("Ann", "E Doe", ("Ann E", "Doe")),
        ("Ann", "E Sousa", ("Ann", "E Sousa")),
    ],
)
def test_a_letter_of_the_surname_is_no_middle_initial(given, family, expected):
    line = f"{given} {family}1, Mary Roe2"
    spans = [
        ("GIVEN", given),
        ("FAMILY", family),
        ("AUTHOR_MARK", "1"),
        ("GIVEN", "Mary"),
        ("FAMILY", "Roe"),
        ("AUTHOR_MARK", "2"),
    ]
    assert _names([("text", line)], spans) == [expected, ("Mary", "Roe")]


def test_inverted_split_byline_with_interleaved_sidebar_joins_top_to_bottom():
    # Nature Communications layout where reading order emits the lower line of
    # the right-column byline before the sidebar and the upper lines of the byline.
    lower = replace(
        regions(("text", "Graham J. Hutchings 3 & Marc Pera-Titus 1"))[0],
        index=7,
        styled="Graham J. Hutchings <sup>3</sup> &amp; Marc Pera-Titus <sup>1</sup>",
        x0=0.359,
        x1=0.713,
        y0=0.251,
        y1=0.268,
    )
    sidebar = replace(
        regions(("text", "Check for updates"))[0],
        index=9,
        styled="Check for updates",
        x0=0.064,
        x1=0.345,
        y0=0.294,
        y1=0.313,
    )
    upper = replace(
        regions(("text", "Kang Wang1, Vivekananda Sinha1, Richard J. Lewis 3,"))[0],
        index=10,
        styled=(
            "Kang Wang<sup>1</sup>, Vivekananda Sinha<sup>1</sup>, Richard J. Lewis <sup>3</sup>,"
        ),
        x0=0.361,
        x1=0.898,
        y0=0.219,
        y1=0.261,
    )
    joined = with_byline_joined([lower, sidebar, upper])
    assert len(joined) == 2
    assert joined[0].text.splitlines() == [
        "Kang Wang1, Vivekananda Sinha1, Richard J. Lewis 3,",
        "Graham J. Hutchings 3 & Marc Pera-Titus 1",
    ]
    assert joined[1].text == "Check for updates"
