"""Set raised affiliation letters apart from the names and addresses they stand at.

Author manuscripts print them without a space. The text layer of
"Yinge Qian<sup>a</sup>, Lisa Croen<sup>a,b</sup>" reads "Yinge Qiana, Lisa
Croena,b", and that of "<sup>a</sup>Division of Research" reads "aDivision of
Research". The tagger splits digits and signs from a word but not a letter. It
then takes "Qiana" for the name, or the whole byline for an address.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from bibr.extract.front_role_features import FrontRegion
from bibr.utils.inline_markup import SUP, parse

# The marks behind a name: "a", "a,b", "a,*", "a,1". Two letters without a comma
# can be the end of an ordinal or an abbreviation ("Mlle").
_NAME_MARKS_RE = re.compile(r"[a-z](?:[\s,]+(?:[a-z]|\d{1,2})|[\s,]*[*∗†‡§¶#])*[\s,]*")
_NAME_END_RE = re.compile(r"[^\W\d_]*[A-Z\u00c0-\u00de][^\W\d_]+$")
# A longer word is no name; this also keeps the search short in a long text.
_MAX_NAME_CHARS = 60
# "au XIXe siècle": the end of a French ordinal, not the fifth mark of a byline.
_ROMAN_RE = re.compile(r"\b[IVXLC]+$")
_EARLIER_MARK_RE = re.compile(r"\b[a-d]\b")
# The mark in front of an address: "a", or "aa" after the 26th.
_ADDRESS_MARK_RE = re.compile(r"[a-z]{1,2}")


def _parted(styled: str) -> tuple[str, set[int]]:
    """The styled text without its spaces, and the places in it that need one."""
    plain, styles = parse(styled)
    places: set[int] = set()
    ordinals: set[int] = set()
    lettered = False
    compact = at = 0
    while at < len(plain):
        if not styles[at] & SUP:
            compact += not plain[at].isspace()
            at += 1
            continue
        end = at
        while end < len(plain) and styles[end] & SUP:
            end += 1
        marks, after = plain[at:end], plain[end : end + 1]
        before = plain[max(0, at - _MAX_NAME_CHARS) : at]
        lettered = lettered or _EARLIER_MARK_RE.search(marks) is not None
        if _NAME_MARKS_RE.fullmatch(marks) and _NAME_END_RE.search(before) and not after.isalnum():
            places.add(compact)
            if marks == "e" and _ROMAN_RE.search(before):
                ordinals.add(compact)
        compact += sum(not ch.isspace() for ch in marks)
        if (
            _ADDRESS_MARK_RE.fullmatch(marks)
            and not before[-1:].strip(" ,;.\t\n\u00a0")
            and after.isupper()
        ):
            places.add(compact)
        at = end
    return "".join(plain.split()), places if lettered else places - ordinals


def with_marks_apart(regions: Sequence[FrontRegion]) -> list[FrontRegion]:
    """The regions, with a space between the raised letters and the words they stand at.

    In a title a raised letter belongs to its word ("KRAS" with a raised "m").
    """
    out: list[FrontRegion] = []
    for region in regions:
        if (
            isinstance(region.styled, str)
            and "<sup>" in region.styled
            and region.text
            and region.label != "doc_title"
        ):
            compact, places = _parted(region.styled)
            if places and compact == "".join(region.text.split()):
                text: list[str] = []
                position = 0
                for ch in region.text:
                    if not ch.isspace():
                        if position in places and text and not text[-1].isspace():
                            text.append(" ")
                        position += 1
                    text.append(ch)
                region = replace(region, text="".join(text))
        out.append(region)
    return out


__all__ = ["with_marks_apart"]
