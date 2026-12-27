"""Raised affiliation letters set apart from the names and addresses they stand at."""

from __future__ import annotations

import time
from dataclasses import replace

import pytest

from bibr.front_tagger.raised_marks import with_marks_apart
from bibr.front_tagger.runtime import tag_front_matter

from .helpers import label, regions


def _region(text: str, styled: str | None):
    return replace(regions(("text", text))[0], styled=styled)


def _read(text: str, styled: str | None) -> str:
    return with_marks_apart([_region(text, styled)])[0].text


@pytest.mark.parametrize(
    ("text", "styled", "read"),
    [
        (
            "Ada Reeda,b,*\r\n, Ben Heronc",
            "Ada Reed<sup>a,b,*</sup>\n, Ben Heron<sup>c</sup>",
            "Ada Reed a,b,*\r\n, Ben Heron c",
        ),
        (
            "Ada Reeda,1, Ben Heronb",
            "Ada Reed<sup>a,1</sup>, Ben Heron<sup>b</sup>",
            "Ada Reed a,1, Ben Heron b",
        ),
        ("Ada Reed, PhDa", "<b>Ada Reed, PhD</b><sup>a</sup>", "Ada Reed, PhD a"),
        (
            "aDepartment of Rivers, bInstitute of Reeds",
            "<sup>a</sup>Department of Rivers, <sup>b</sup>Institute of Reeds",
            "a Department of Rivers, b Institute of Reeds",
        ),
        ("aaDepartment of Rivers", "<sup>aa</sup>Department of Rivers", "aa Department of Rivers"),
        # A surname in capitals that could be a number, and the fifth mark of the byline.
        (
            "Ada REEDa, Wei LIe",
            "Ada REED<sup>a</sup>, Wei LI<sup>e</sup>",
            "Ada REED a, Wei LI e",
        ),
        ("Wei LIf", "Wei LI<sup>f</sup>", "Wei LI f"),
        ("Ada Reede", "Ada Reed<sup>e</sup>", "Ada Reed e"),
    ],
)
def test_the_letters_stand_apart(text, styled, read):
    assert _read(text, styled) == read


@pytest.mark.parametrize(
    ("text", "styled"),
    [
        # Digits and signs are words of their own for the tagger.
        ("Ada Reed1,2", "Ada Reed<sup>1,2</sup>"),
        # The end of an abbreviation.
        ("Mlle Reed", "M<sup>lle</sup> Reed"),
        # A space is printed.
        ("Ada Reed a, Ben Heron b", "Ada Reed <sup>a</sup>, Ben Heron <sup>b</sup>"),
        ("au XIXe siècle et au XXe", "au XIX<sup>e</sup> siècle et au XX<sup>e</sup>"),
        # The letter goes on as a word, or stands behind a small one.
        ("Reedaway", "Reed<sup>a</sup>way"),
        ("the river xa", "the river x<sup>a</sup>"),
        # The styled text is not that of the region.
        ("Ada Reeda", "Ada Heron<sup>a</sup>"),
        ("Ada Reeda", None),
    ],
)
def test_other_text_stays(text, styled):
    assert _read(text, styled) == text


def test_a_letter_in_a_title_stays_at_its_word():
    title = replace(
        regions(("doc_title", "REEDm in rivers"))[0], styled="REED<sup>m</sup> in rivers"
    )
    assert with_marks_apart([title])[0].text == "REEDm in rivers"


def test_a_long_list_of_names_is_read_quickly():
    names = 5000
    start = time.perf_counter()
    read = _read("Ada Reeda, " * names, "Ada Reed<sup>a</sup>, " * names)
    assert time.perf_counter() - start < 5
    assert read == "Ada Reed a, " * names


class _Tagger:
    """Labels the names and their marks where they are words of their own."""

    def tag(self, inp):
        self.words = [word.text for word in inp.words]
        spans = [("TITLE", "Quiet rivers of the plain")]
        if "Reed" in self.words:
            spans += [("GIVEN", "Ada"), ("FAMILY", "Reed"), ("AUTHOR_MARK", "a")]
        tags = label(inp, *spans)
        return tags, [1.0] * len(tags)


@pytest.mark.parametrize(("rules", "families"), [(True, ["Reed"]), (False, [])])
def test_the_tagger_reads_the_names_without_their_letters(rules, families):
    title = regions(("doc_title", "Quiet rivers of the plain"))[0]
    byline = replace(_region("Ada Reeda", "Ada Reed<sup>a</sup>"), index=1, y0=0.6, y1=0.7)
    tagger = _Tagger()
    got = tag_front_matter(tagger, [title, byline], rules=rules)
    assert [author.family for author in got.byline.authors] == families
    assert ("Reeda" in tagger.words) is not rules
