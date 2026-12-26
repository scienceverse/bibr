"""Put an author list back together whose printed lines stand in boxes of their own.

Layout detection boxes every line of a double-spaced title page by itself. The
tagger then gets "Ada Kell<sup>a</sup>, Ivo Marn<sup>b</sup>, Patricia van" and,
as the next region, "Moss<sup>c</sup>, Bea Heron<sup>a,b</sup>", and takes every
line but the first for an address.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise

from bibr.extract.front_role_features import FrontRegion
from bibr.utils.inline_markup import SUP, parse

_WORD_RE = re.compile(r"[^\W\d_]+(?:['’\-‐‑][^\W\d_]+)*")
_SEPARATOR_RE = re.compile(r"[,;&]|\band\b")
# What may stand between the names of a list, the raised marks aside.
_BETWEEN_NAMES_RE = re.compile(r"[\s,;&.*†‡§¶#]*")

# In the 0..1 page frame. Double spacing leaves about one and a third line heights free.
_MAX_LINE_HEIGHT = 0.03
_MAX_GAP_LINES = 1.7
_ALIGNED_WITHIN = 0.012
# The names of the lines above, each with a mark of its own.
_MIN_MARKS = 2


def _list_line(region: FrontRegion) -> tuple[str, int] | None:
    """The line without its raised marks, and how many there are, when all its words can belong
    to names; ``None`` for any other line."""
    from bibr.front_tagger.assemble import _INSTITUTION_RE, _NAME_PARTICLES, _is_connective

    if region.label != "text" or not isinstance(region.styled, str):
        return None
    plain, styles = parse(region.styled)
    raised = [bool(style & SUP) for style in styles]
    if plain.strip() and raised[len(plain) - len(plain.lstrip())]:
        return None  # a mark in front of the line: an address or a note
    marks = sum(on and not before for before, on in pairwise([False, *raised]))
    line = "".join(" " if on else ch for ch, on in zip(plain, raised, strict=True))
    if (
        not marks
        or _INSTITUTION_RE.search(line)
        or not _BETWEEN_NAMES_RE.fullmatch(_WORD_RE.sub(" ", line))
        or any(
            not word[0].isupper() and word not in _NAME_PARTICLES and not _is_connective(word)
            for word in _WORD_RE.findall(line)
        )
    ):
        return None
    return line, marks


def _goes_on(before: FrontRegion, region: FrontRegion) -> bool:
    """Whether ``region`` prints the next line of the author list in ``before``."""
    height = region.y1 - region.y0
    if (
        before.page != region.page
        or height > _MAX_LINE_HEIGHT
        or not -height / 3 < region.y0 - before.y1 < _MAX_GAP_LINES * height
        or min(
            abs(before.x0 - region.x0),
            abs(before.x0 + before.x1 - region.x0 - region.x1) / 2,
        )
        > _ALIGNED_WITHIN
    ):
        return False
    above = _list_line(before)
    return (
        above is not None
        and above[1] >= _MIN_MARKS
        and _SEPARATOR_RE.search(above[0]) is not None
        and _list_line(region) is not None
    )


def with_byline_joined(
    regions: Sequence[FrontRegion], first_page_index: int = 0
) -> list[FrontRegion]:
    """The regions, with an author list on the first page that is boxed line by line as one."""
    out: list[FrontRegion] = []
    for region in regions:
        before = out[-1] if out else None
        if before is not None and region.page == first_page_index and _goes_on(before, region):
            out[-1] = replace(
                before,
                text=f"{before.text}\n{region.text}",
                styled=f"{before.styled}\n{region.styled}",
                x0=min(before.x0, region.x0),
                x1=max(before.x1, region.x1),
                y1=region.y1,
            )
        else:
            out.append(region)
    return out


__all__ = ["with_byline_joined"]
