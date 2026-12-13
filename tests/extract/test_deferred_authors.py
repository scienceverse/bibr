"""Unit tests for deferred end-of-paper author list recovery (Nature Portfolio)."""

from __future__ import annotations

from types import SimpleNamespace

from bibr.extract.deferred_authors import (
    _parse_keyed_author_block,
    extract_deferred_authors,
    has_deferred_author_notice,
)


def _contents(regions: list[tuple[int, str, str]]) -> SimpleNamespace:
    return SimpleNamespace(
        region_summaries=[
            SimpleNamespace(page=p, label=lbl, content=txt) for p, lbl, txt in regions
        ],
        sentences=[],
    )


def test_recovers_consortium_authors_after_copyright_and_before_affiliations():
    block = (
        "© The Author(s) 2024 Peter B. Pearman 1,2,3,61 , "
        "Olivier Broennimann 4,5,61, Johan van den Hoogen 6 , "
        "Charles B. Simone II 7 , Tsipe Aavik 8 & Michael Bruford 9,10\n"
        "1 Department of Plant Biology, University of the Basque Country, Spain."
    )
    contents = _contents(
        [
            (
                1,
                "text",
                "A list of authors and their affiliations appears at the end of the paper.",
            ),
            (10, "text", block),
        ]
    )
    assert has_deferred_author_notice(contents)
    authors = extract_deferred_authors(contents)
    assert [(a.given, a.family) for a in authors] == [
        ("Peter B.", "Pearman"),
        ("Olivier", "Broennimann"),
        ("Johan", "van den Hoogen"),
        ("Charles B.", "Simone II"),
        ("Tsipe", "Aavik"),
        ("Michael", "Bruford"),
    ]


def test_recovers_two_author_deferred_block():
    contents = _contents(
        [
            (
                1,
                "text",
                "A full list of authors and their affiliations appears at the end of the paper.",
            ),
            (12, "text", "Rémi Tournebize\u2009 1,2,3 & Lounès Chikhi\u2009 2,3,4"),
        ]
    )
    authors = extract_deferred_authors(contents)
    assert [(a.given, a.family) for a in authors] == [
        ("Rémi", "Tournebize"),
        ("Lounès", "Chikhi"),
    ]


def test_does_not_fire_without_opening_deferred_notice():
    contents = _contents(
        [
            (1, "text", "Ordinary article front matter without any deferral notice."),
            (10, "text", "Rémi Tournebize 1,2 & Lounès Chikhi 2,3"),
        ]
    )
    assert not has_deferred_author_notice(contents)
    assert extract_deferred_authors(contents) == []


def test_rejects_prose_and_unkeyed_two_item_phrases():
    assert _parse_keyed_author_block("Results 1, Methods 2") == []
    assert _parse_keyed_author_block("Alice Smith, Bob Jones") == []
