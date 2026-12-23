"""Surnames that an LLM ends in the wrong place, where a raised key follows them."""

from __future__ import annotations

import pytest

from bibr.extract.printed_names import printed_rows, restore_printed_surnames
from bibr.paper import PaperAuthor
from bibr.paper_contents import PaperSentence
from bibr.utils.inline_markup import plain_text


def _row(markup: str, *, from_ocr: bool = False, text_id: int = 1) -> PaperSentence:
    styled = markup if "<" in markup else None
    return PaperSentence(text_id, plain_text(markup), 1, 1, styled_source=styled, from_ocr=from_ocr)


def _restored(given: str, family: str, *rows: PaperSentence, role: list[str] | None = None) -> str:
    author = PaperAuthor(author_id=1, given=given, family=family, affiliation="", role=role or [])
    changed = restore_printed_surnames([author], printed_rows(rows))
    assert changed == ([author] if author.family != family else [])
    return author.family


@pytest.mark.parametrize(
    ("given", "read", "printed", "row"),
    [
        # A key kept as the end of the name.
        (
            "Bea",
            "Omera",
            "Omer",
            "Ada Kell<sup>b</sup>, Bea Omer<sup>a</sup> and Cem Roe<sup>b</sup>",
        ),
        ("Bea", "Marshallde", "Marshall", "Ada Kell<sup>c</sup>, Bea Marshall<sup>d,e</sup>"),
        ("Bea", "Marshalld,e", "Marshall", "Ada Kell <sup>c</sup> , Bea Marshall<sup>d,e</sup>"),
        ("Jan", "van der Berga", "van der Berg", "Jan van der Berg<sup>a,*</sup>"),
        ("Bea C.", "Omera", "Omer", "Bea C. Omer<sup>a</sup>"),
        ("Bea", "Legrosa", "Legros", "Bea Legrosᵃ, Cem Roeᵇ"),
        # A letter of the name taken for a key.
        ("Bea", "Madalis", "Madaliso", "Bea Madaliso<sup>d</sup>, Cem Roe<sup>d</sup>"),
        ("Bea", "Afsharzad", "Afsharzada", "Bea Afsharzada<sup>1*</sup>, Cem Roe<sup>2</sup>"),
        ("Bea", "Mphande-Nyasu", "Mphande-Nyasulu", "Bea Mphande-Nyasulu<sup>e</sup>"),
        ("BEA", "MADALIS", "MADALISO", "BEA MADALISO<sup>d</sup>"),
        ("Bea", "Madalis", "Madaliso", "BEA MADALISO<sup>d</sup>"),
        ("Bea", "Müllerov", "Müllerová", "Bea Müllerová<sup>1</sup>"),
    ],
)
def test_the_surname_ends_where_its_raised_key_begins(given, read, printed, row):
    assert _restored(given, read, _row(row)) == printed


@pytest.mark.parametrize(
    ("given", "family", "row"),
    [
        ("Bea", "Omer", "Bea Omer<sup>a</sup>"),
        # Nothing tells a key from a letter of the name here.
        ("Bea", "Kell", "Bea Kella, Cem Marnb"),
        ("Bea", "Kell", "Bea Kella, Cem Marn<sup>b</sup>"),
        # Another name, or another ending than the key.
        ("Bea", "Omar", "Bea Omer<sup>a</sup>"),
        ("Bea", "Omane", "Bea Oman<sup>1</sup>"),
        ("Bea", "Berg", "Bea Bergström<sup>1</sup>"),
        ("Bea", "Li", "Bea Lin<sup>1</sup>"),
        ("Bea", "Omera", "Cem Omer<sup>a</sup>"),
        # A raised letter inside a name, and an accent that is set as a glyph of its own.
        ("Bea", "McDonald", "Bea M<sup>c</sup>Donald<sup>1</sup>"),
        ("Bea", "Szabó", "Bea Szab<sup>´</sup>o<sup>1</sup>"),
        # The name before ends at its key or its comma.
        ("Bea", "Roea", "Bea<sup>b</sup> Roe<sup>a</sup>"),
        ("Bea", "Roea", "Omer Bea, Roe<sup>a</sup>"),
    ],
)
def test_other_surnames_stay(given, family, row):
    assert _restored(given, family, _row(row)) == family


def test_a_surname_that_the_paper_prints_stays():
    rows = _row("Bea Berg<sup>a</sup>, Cem Roe<sup>b</sup>"), _row("Bea Berga wrote.", text_id=2)
    assert _restored("Bea", "Berga", *rows) == "Berga"


def test_a_scan_can_have_a_key_that_ocr_did_not_read_as_raised():
    # Printed: Goldstein with a raised "f,g".
    row = "Bea Goldsteinf<sup>g</sup>, Cem Roe<sup>a</sup>"
    assert _restored("Bea", "Goldstein", _row(row, from_ocr=True)) == "Goldstein"
    # An "o" is no key among "a" to "d".
    row = "Bea Madaliso<sup>d</sup>, Cem Roe<sup>a</sup>"
    assert _restored("Bea", "Madalis", _row(row, from_ocr=True)) == "Madaliso"


def test_a_group_is_no_surname():
    row = _row("The Tide Group<sup>a</sup>")
    assert _restored("The Tide", "Groupa", row, role=["organization"]) == "Groupa"


def test_the_sentences_of_one_paragraph_are_one_row():
    markup = "Bea Omer<sup>a</sup>. Cem Roe<sup>b</sup>."
    sentences = [
        PaperSentence(1, "Bea Omera.", 1, 1, styled_source=markup),
        PaperSentence(2, "Cem Roeb.", 1, 1, styled_source=markup),
    ]
    (row,) = printed_rows(sentences)
    assert row.names.split() == ["Bea", "Omer", ".", "Cem", "Roe", "."]
    assert row.keys == ("a", "b")
