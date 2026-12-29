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
        or height <= 0
        or height > _MAX_LINE_HEIGHT
        or region.y0 <= before.y0
        or region.y1 <= before.y1
        or not -0.75 * height < region.y0 - before.y1 < _MAX_GAP_LINES * height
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


def _merge_regions(upper: FrontRegion, lower: FrontRegion) -> FrontRegion:
    return replace(
        upper,
        text=f"{upper.text}\n{lower.text}",
        styled=f"{upper.styled}\n{lower.styled}",
        x0=min(upper.x0, lower.x0),
        x1=max(upper.x1, lower.x1),
        y0=min(upper.y0, lower.y0),
        y1=max(upper.y1, lower.y1),
    )


def _has_column_blocker(
    between: Sequence[FrontRegion], upper: FrontRegion, lower: FrontRegion
) -> bool:
    """Whether any intervening region overlaps horizontally and sits vertically between *upper* and *lower*."""
    col_x0, col_x1 = min(upper.x0, lower.x0), max(upper.x1, lower.x1)
    for other in between:
        if other.page != upper.page or not (other.text or "").strip():
            continue
        if (
            min(other.x1, col_x1) > max(other.x0, col_x0)
            and other.y0 < lower.y1
            and other.y1 > upper.y0
        ):
            return True
    return False


def with_byline_joined(
    regions: Sequence[FrontRegion], first_page_index: int = 0
) -> list[FrontRegion]:
    """The regions, with an author list on the first page that is boxed line by line as one.

    Also rejoins a split byline when layout reading order interleaved a sidebar box
    or emitted the bottom line of the byline ahead of its upper lines.
    """
    out: list[FrontRegion] = []
    for region in regions:
        before = out[-1] if out else None
        if before is not None and region.page == first_page_index and _goes_on(before, region):
            out[-1] = _merge_regions(before, region)
            continue
        if region.page == first_page_index and _list_line(region) is not None:
            merged = False
            for idx in range(len(out) - 1, -1, -1):
                candidate = out[idx]
                if candidate.page != first_page_index:
                    continue
                if _goes_on(candidate, region) and not _has_column_blocker(
                    out[idx + 1 :], candidate, region
                ):
                    out[idx] = _merge_regions(candidate, region)
                    merged = True
                    break
                if _goes_on(region, candidate) and not _has_column_blocker(
                    out[idx + 1 :], region, candidate
                ):
                    # Layout reading order put the lower line (*candidate*) before its
                    # upper byline block (*region*). Merge in physical top-to-bottom order.
                    out[idx] = _merge_regions(region, candidate)
                    merged = True
                    break
            if merged:
                continue
        out.append(region)
    return out


__all__ = ["with_byline_joined"]
