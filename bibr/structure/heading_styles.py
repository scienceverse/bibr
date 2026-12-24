"""Heading levels read from the print.

``assign_hierarchy_from_top_level`` places a heading without a number by its
name and its order, so everything between two part names ends on level 2: the
subsections of a subsection lie beside it, and the parts of a study beside
"Study 1". The page says more. A journal sets every level of heading in a type
of its own, "Methods" in 14 pt bold, "Participants" in 12 pt bold, "Recruitment"
in 12 pt italics, and :func:`nest_by_print` reads the levels from that.

The largest type on the page is not always the top level: titles, banners and
boxes are larger still. The top level is the highest type in which the paper
sets at least two of its parts ("Methods", "Results", "References") or studies
("Study 1", "Study 2"). A paper that numbers its headings says the level itself
and is left alone, and so is one without a type for its parts.
"""

from collections import defaultdict
from collections.abc import Collection, Iterable
from typing import NamedTuple

from bibr.paper_contents import CanonicalSection, PaperSection
from bibr.structure.section_tree import (
    INTERLUDE_TYPES,
    body_section_numbers,
    is_part_heading,
)

_MAX_LEVEL = 6
# Sizes closer than this (in points) are one: 11.96 and 12.0 are the same type
# set by two programs.
_SAME_SIZE = 0.35
# With this many numbered headings the paper states its levels itself.
_NUMBERED_HEADINGS = 3
_FRONT_TYPES = frozenset(
    {CanonicalSection.TITLE, CanonicalSection.ABSTRACT, CanonicalSection.KEYWORDS}
)


class _Style(NamedTuple):
    """A heading's type. Of two styles the greater one is the higher level:
    larger, then heavier, then upright before italics, then capitals."""

    size: float
    weight: int
    upright: bool
    capitals: bool


class _Open(NamedTuple):
    """A heading whose section is still open."""

    section: PaperSection
    style: _Style
    part: CanonicalSection | None


def _is_capitals(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    return len(letters) > 3 and sum(char.isupper() for char in letters) >= 0.9 * len(letters)


def _is_conclusion(sec: PaperSection) -> bool:
    return "conclu" in sec.header.casefold()


def _part(sec: PaperSection) -> CanonicalSection | None:
    """The part of a paper a heading names ("Materials and methods"), if any."""
    if sec.section_type == CanonicalSection.REFERENCES:
        return sec.section_type
    return sec.section_type if is_part_heading(sec.header.partition(":")[0]) else None


def _body(sections: list[PaperSection]) -> list[PaperSection]:
    """The headings from the introduction on; without one, those after the front matter."""
    start = 0
    for index, sec in enumerate(sections):
        if _part(sec) == CanonicalSection.INTRODUCTION:
            start = index
            break
        if index < len(sections) / 2 and sec.section_type in _FRONT_TYPES:
            start = index + 1
    return [sec for sec in sections[start:] if sec.level > 0]


def _numbers_say_levels(headings: list[PaperSection]) -> bool:
    """Whether the section numbers of a paper give the levels of its headings.

    They do not where the parts carry none and the numbers count the headings
    inside each of them: "METHODS", "1. Research design", "2. Participants",
    "RESULTS", "1. General characteristics".
    """
    numbers = body_section_numbers(headings)
    if len(numbers) < _NUMBERED_HEADINGS:
        return False
    parts = [
        sec
        for sec in headings
        if is_part_heading(sec.header) and sec.section_type != CanonicalSection.REFERENCES
    ]
    return (
        len(parts) < 2
        or 2 * sum(sec.section_id in numbers for sec in parts) > len(parts)
        or any(len(path) > 1 for path in numbers.values())
    )


def _one_size(sizes: Iterable[float]) -> dict[float, float]:
    """Each size with the smallest of the sizes that are one with it."""
    merged: dict[float, float] = {}
    smallest = 0.0
    for size in sorted(set(sizes)):
        if size - smallest > _SAME_SIZE:
            smallest = size
        merged[size] = smallest
    return merged


def _styles(headings: list[PaperSection], marker_ids: Collection[int]) -> dict[int, _Style]:
    """The style of each heading that has one, by section id.

    Capitals are a style of their own only where the same type sets part names
    in capitals and other headings in lower case ("METHODS" over
    "Participants", both 10 pt bold). An "ELISA" among them is an acronym.
    """
    size = _one_size(sec.print_style[0] for sec in headings if sec.print_style is not None)
    types = {
        sec.section_id: (size[sec.print_style[0]], *sec.print_style[1:])
        for sec in headings
        if sec.print_style is not None
    }
    styled = [sec for sec in headings if sec.section_id in types]
    capitals = {
        sec.section_id for sec in styled if _is_capitals(sec.header) or sec.section_id in marker_ids
    }
    mixed = {types[sec.section_id] for sec in styled if sec.section_id not in capitals} & {
        types[sec.section_id] for sec in styled if sec.section_id in capitals and _part(sec)
    }
    return {
        sec.section_id: _Style(
            *types[sec.section_id],
            sec.section_id in capitals and types[sec.section_id] in mixed,
        )
        for sec in styled
    }


def nest_by_print(sections: list[PaperSection], marker_ids: Collection[int] = ()) -> None:
    """Give the headings without numbers the level and the parent their type shows.

    ``marker_ids`` are the study headings ("Study 2"). Changes ``sections`` in
    place. Runs after ``assign_hierarchy_from_top_level``, whose level stays for
    a heading without a readable type and for the back matter: what follows the
    discussion is set in many types, and none of them is a level.
    """
    headings = _body(sections)
    if _numbers_say_levels(headings) or any(sec.outline_level_authoritative for sec in headings):
        return
    styles = _styles(headings, marker_ids)
    named: defaultdict[_Style, set[str]] = defaultdict(set)
    for sec in headings:
        style = styles.get(sec.section_id)
        if style is None:
            continue
        part = _part(sec)
        if part is not None:
            named[style].add("conclusion" if _is_conclusion(sec) else part.value)
        elif sec.section_id in marker_ids:
            named[style].add(sec.header)
    top = max((style for style, names in named.items() if len(names) >= 2), default=None)
    if top is None:
        return

    def rank(style: _Style) -> tuple[int, _Style]:
        # A type above the top one counts as such only where it names a part.
        if style > top and named.get(style):
            return 2, style
        return int(style == top), style

    placed: set[int] = set()
    stack: list[_Open] = []
    smallest = top.size
    after_discussion = False
    for sec in headings:
        part = _part(sec)
        style = styles.get(sec.section_id)
        if style is None:
            if part is None:
                continue
            style = top
        if part == CanonicalSection.REFERENCES or (
            after_discussion
            and (
                (sec.section_type in INTERLUDE_TYPES and style != top)
                or (part is None and (style.size < smallest or (sec.level == 1 and style != top)))
            )
        ):
            continue
        smallest = min(smallest, style.size)
        while stack and rank(stack[-1].style) <= rank(style):
            stack.pop()
        if part is not None:
            # One part of a paper is not inside another, whatever the type:
            # only a study holds parts, and a discussion its conclusion.
            for index, holder in enumerate(stack):
                if (
                    holder.part is not None
                    and holder.part != part
                    and not (_is_conclusion(sec) and holder.part == CanonicalSection.DISCUSSION)
                ):
                    style = holder.style
                    del stack[index:]
                    break
        sec.level = min(len(stack) + 1, _MAX_LEVEL)
        sec.parent_section_id = stack[-1].section.section_id if stack else 0
        placed.add(sec.section_id)
        stack.append(_Open(sec, style, part))
        if sec.section_id in marker_ids:
            after_discussion = False
        elif part == CanonicalSection.DISCUSSION and stack[0].section.section_id not in marker_ids:
            after_discussion = True

    # A heading that kept its place stays one level below its parent.
    moved = set(placed)
    by_id = {sec.section_id: sec for sec in sections}
    for sec in sections:
        parent = by_id.get(sec.parent_section_id or 0)
        if sec.section_id not in placed and parent is not None and parent.section_id in moved:
            sec.level = min(parent.level + 1, _MAX_LEVEL)
            moved.add(sec.section_id)
