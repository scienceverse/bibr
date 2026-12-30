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
and is left alone. So are a thesis with its chapters, a paper without a type for
its parts, and one that prints a part and its subsections alike. A manuscript in
APA style sets both in 12 pt bold, but only the part in the middle of the page.
"""

import re
from collections import defaultdict
from collections.abc import Collection, Iterable
from itertools import pairwise
from typing import NamedTuple

from bibr.paper_contents import (
    CanonicalSection,
    PaperSection,
    is_exact_front_matter_furniture,
    is_section_furniture_heading,
)
from bibr.structure.section_classifier import may_be_ai_topic
from bibr.structure.section_tree import (
    _CHAPTER_WORD_RE,
    _GUESSED_TYPE_SOURCES,
    INTERLUDE_TYPES,
    _is_panel_heading,
    body_section_numbers,
    is_part_heading,
)

_MAX_LEVEL = 6
# Sizes closer than this (in points) are one: 11.96 and 12.0 are the same type
# set by two programs.
_SAME_SIZE = 0.35
# With this many numbered headings the paper states its levels itself.
_NUMBERED_HEADINGS = 3
# Where the type of a section comes from its name, not from a model.
_BY_NAME = ("exact_alias", "substring_alias")
# A date of the article, printed at the foot of its first page.
_DATE_LABEL_RE = re.compile(
    r"(?:received|revised|submitted|accepted|published(?: online)?)\s*:", re.IGNORECASE
)
_DIGIT_AT_CAPITAL_RE = re.compile(r"\d[A-Z]|[A-Z]\d")
_FRONT_TYPES = frozenset(
    {CanonicalSection.TITLE, CanonicalSection.ABSTRACT, CanonicalSection.KEYWORDS}
)


class _Style(NamedTuple):
    """A heading's type. Of two styles the greater one is the higher level:
    larger, then heavier, then upright before italics, then capitals, then centred."""

    size: float
    weight: int
    upright: bool
    capitals: bool
    centred: bool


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
        # "Reference standard" can be taken for the reference list by a model, not by its name.
        return sec.section_type if sec.classification_source not in ("model", "llm") else None
    return sec.section_type if is_part_heading(sec.header.partition(":")[0]) else None


def _name(sec: PaperSection, marker_ids: Collection[int]) -> str | None:
    """The name of the part or the study a heading opens, if any."""
    part = _part(sec)
    if part is not None:
        return "conclusion" if _is_conclusion(sec) else part.value
    return sec.header if sec.section_id in marker_ids else None


def _page(sec: PaperSection) -> int | None:
    return sec.provenance[0].page_no if sec.provenance else None


def _next_introduction(
    sections: list[PaperSection], start: int, marker_ids: Collection[int]
) -> int:
    """Where the body begins when the introduction at *start* is the one of the abstract.

    The body has the same heading again, or an "Introduction" where the abstract
    opens with "Background", often in another type: on the same page, on the next one,
    or behind a page with the author summary (PLOS Medicine).
    """
    first = sections[start]
    page = _page(first)
    if page is None or _part(first) != CanonicalSection.INTRODUCTION:
        return start
    pages = range(page, page + 3)
    other = start
    for index, sec in enumerate(sections[start + 1 :], start + 1):
        if sec.section_id in marker_ids:
            break  # a study can have an introduction, too
        if _page(sec) not in pages or _part(sec) != CanonicalSection.INTRODUCTION:
            continue
        if sec.header.casefold() == first.header.casefold():
            return index
        if other == start and "introduction" in sec.header.casefold():
            other = index
    return other


def _body(sections: list[PaperSection], marker_ids: Collection[int]) -> list[PaperSection]:
    """The headings from the introduction on; without one, those after the front matter.

    Behind the abstract, a heading that a model takes for another one ("Can a test
    establish the absence of an effect?") is part of the body.
    """
    start = 0
    has_abstract = False
    for index, sec in enumerate(sections):
        if _part(sec) == CanonicalSection.INTRODUCTION:
            start = index
            break
        guessed = sec.classification_source in _GUESSED_TYPE_SOURCES
        if (
            index < len(sections) / 2
            and sec.section_type in _FRONT_TYPES
            and not (has_abstract and guessed)
        ):
            start = index + 1
        if sec.section_type == CanonicalSection.ABSTRACT and not guessed:
            has_abstract = True
    if start < len(sections):
        start = _next_introduction(sections, start, marker_ids)
    return [sec for sec in sections[start:] if sec.level > 0 and not sec.is_run_in]


def _numbers_say_levels(headings: list[PaperSection]) -> bool:
    """Whether the section numbers of a paper give the levels of its headings.

    They do not where the parts carry none and the numbers count the headings
    inside each of them: "METHODS", "1. Research design", "2. Participants",
    "RESULTS", "1. General characteristics".
    """
    if sum(_CHAPTER_WORD_RE.match(sec.header) is not None for sec in headings) >= 2:
        # A thesis: the rule by name and order reads its chapters.
        return True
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
    "Participants", both 10 pt bold). An "ELISA" among them is an acronym. In the
    same way, centred headings are one where the type centres two part names and
    sets other headings to the left.
    """
    size = _one_size(sec.print_style[0] for sec in headings if sec.print_style is not None)
    types = {
        sec.section_id: (size[sec.print_style[0]], *sec.print_style[1:3])
        for sec in headings
        if sec.print_style is not None
    }
    styled = [sec for sec in headings if sec.section_id in types]
    # One word in capitals under the methods or results that names no part is an
    # acronym ("HADS"). So is one with a digit in it ("2D-HSQC NMR").
    by_id = {sec.section_id: sec for sec in headings}

    def is_acronym(sec: PaperSection) -> bool:
        parent = by_id.get(sec.parent_section_id or 0)
        return (
            (len(sec.header.split()) == 1 or _DIGIT_AT_CAPITAL_RE.search(sec.header) is not None)
            and _part(sec) is None
            and parent is not None
            and _part(parent) in (CanonicalSection.METHODS, CanonicalSection.RESULTS)
        )

    capitals = {
        sec.section_id
        for sec in styled
        if sec.section_id in marker_ids or (_is_capitals(sec.header) and not is_acronym(sec))
    }
    mixed = {types[sec.section_id] for sec in styled if sec.section_id not in capitals} & {
        types[sec.section_id] for sec in styled if sec.section_id in capitals and _part(sec)
    }
    centred = {
        sec.section_id for sec in styled if sec.print_style is not None and sec.print_style[3]
    }
    names: defaultdict[tuple[float, int, bool], set[str]] = defaultdict(set)
    for sec in styled:
        if sec.section_id in centred and (name := _name(sec, marker_ids)):
            names[types[sec.section_id]].add(name)
    both = {types[sec.section_id] for sec in styled if sec.section_id not in centred} & {
        kind for kind, found in names.items() if len(found) >= 2
    }
    if headings and _part(headings[0]) == CanonicalSection.INTRODUCTION:
        # Its heading can be the title of the paper, which fills the line.
        centred.add(headings[0].section_id)
    # So can the title of a study. Two that stand at the left, each over its "Method",
    # hold these parts all the same.
    studies = [
        sec.section_id
        for sec, behind in pairwise(styled)
        if sec.section_id in marker_ids
        and _part(behind) in (CanonicalSection.INTRODUCTION, CanonicalSection.METHODS)
    ]
    centred.update(studies if len(studies) >= 2 else ())
    # Others that fill the line are centred where none stands at the left.
    others = [
        sec for sec in styled if sec.section_id in marker_ids and sec.section_id not in centred
    ]
    if not any(sec.print_style is not None and sec.print_style[3] is False for sec in others):
        centred.update(sec.section_id for sec in others)
    return {
        sec.section_id: _Style(
            *types[sec.section_id],
            sec.section_id in capitals and types[sec.section_id] in mixed,
            sec.section_id in centred and types[sec.section_id] in both,
        )
        for sec in styled
    }


def _one_type_for_two_levels(
    headings: list[PaperSection], styles: dict[int, _Style], top: _Style
) -> bool:
    """Whether the headings below the parts are printed like the parts.

    Some manuscripts set "Method" and "Participants" in 12 pt bold, both at the
    left: the type does not tell the two levels apart.
    """
    by_id = {sec.section_id: sec for sec in headings}
    named = same = other = 0
    # By part: whether its first subsection is set in the type of the parts. The
    # italics of a third level can outnumber the subsections.
    first: dict[int, bool] = {}
    for sec in headings:
        style = styles.get(sec.section_id)
        parent = by_id.get(sec.parent_section_id or 0)
        if (
            style is None
            or parent is None
            or styles.get(parent.section_id) != top
            or _part(parent) not in (CanonicalSection.METHODS, CanonicalSection.RESULTS)
            or _part(sec) is not None
            or sec.section_type in INTERLUDE_TYPES
        ):
            continue
        # "Participants and design" is a name of a subsection of the methods.
        is_name = (
            _part(parent) == sec.section_type == CanonicalSection.METHODS
            and sec.classification_source in _BY_NAME
        )
        if style.capitals != top.capitals and _is_capitals(sec.header):
            # One word in capitals: "PARTICIPANTS" is a heading, "HADS" an acronym.
            if not is_name:
                continue
            style = style._replace(capitals=top.capitals)
        first.setdefault(parent.section_id, style == top)
        same += style == top
        other += style != top
        named += style == top and is_name
    return (
        named >= 2
        or (named == 1 and not other)
        or (same >= 2 and (same > other or all(first.values())))
    )


def _stands_outside(sec: PaperSection, stack: list[_Open]) -> bool:
    """A statement or a box printed beside the text: only the methods hold one."""
    statement = (
        sec.section_type in INTERLUDE_TYPES | {CanonicalSection.FOOTNOTE}
        and sec.section_type != CanonicalSection.ETHICS
        and sec.classification_source == "exact_alias"
    )
    if may_be_ai_topic(sec.header):
        return False
    box = (
        _is_panel_heading(sec.header)
        or is_section_furniture_heading(sec.header)
        or is_exact_front_matter_furniture(sec.header)
        or _DATE_LABEL_RE.match(sec.header) is not None
    )
    return (statement or box) and not any(
        CanonicalSection.METHODS in (open_.part, open_.section.section_type) for open_ in stack
    )


def _names_whole_discussion(sec: PaperSection) -> bool:
    return sec.header.casefold().startswith(("general discussion", "overall discussion"))


def _is_line_of_text(sec: PaperSection) -> bool:
    """The end of a sentence that layout took for a heading ("familiar – she said.")."""
    return sec.header[:1].islower() and sec.header.rstrip().endswith(".")


def nest_by_print(sections: list[PaperSection], marker_ids: Collection[int] = ()) -> set[int]:
    """Give the headings without numbers the level and the parent their type shows.

    ``marker_ids`` are the study headings ("Study 2"). Changes ``sections`` in
    place. Runs after ``assign_hierarchy_from_top_level``, whose level stays for
    a heading without a readable type and for the back matter: what follows the
    discussion is set in many types, and none of them is a level.

    Returns the headings that are printed lower than the parts and lie below none,
    for :func:`nest_below_introduction`.
    """
    lower: set[int] = set()
    headings = _body(sections, marker_ids)
    if _numbers_say_levels(headings) or any(sec.outline_level_authoritative for sec in headings):
        return lower
    styles = _styles(headings, marker_ids)
    named: defaultdict[_Style, set[str]] = defaultdict(set)
    for sec in headings:
        style = styles.get(sec.section_id)
        if style is not None and (name := _name(sec, marker_ids)):
            named[style].add(name)
    top = max((style for style, names in named.items() if len(names) >= 2), default=None)
    if top is None or _one_type_for_two_levels(headings, styles, top):
        return lower

    def rank(style: _Style) -> tuple[int, _Style]:
        # A type above the top one counts as such only where it names a part.
        if style > top and named.get(style):
            return 2, style
        return int(style == top), style

    def is_title_of(appendix: PaperSection | None, sec: PaperSection, style: _Style) -> bool:
        """Printed like the "Appendix 2" right above it, a "Questionnaire" is what that holds."""
        return (
            appendix is not None
            and appendix.section_type == CanonicalSection.APPENDIX
            and appendix.section_id == sec.parent_section_id
            and rank(style) >= rank(styles.get(appendix.section_id, style))
        )

    placed: set[int] = set()
    stack: list[_Open] = []
    smallest = top.size
    after_discussion = after_references = in_supplement = False
    for before, sec in zip([None, *headings], headings, strict=False):
        part = _part(sec)
        style = styles.get(sec.section_id)
        if style is None:
            if _name(sec, marker_ids) is None:
                continue
            style = top
        if part is None and (_is_line_of_text(sec) or is_title_of(before, sec, style)):
            continue
        if part == CanonicalSection.REFERENCES:
            # The reference list ends the body.
            after_discussion = after_references = True
            stack.clear()
            continue
        if style != top and _stands_outside(sec, stack):
            continue
        if _names_whole_discussion(sec):
            stack.clear()
        if sec.section_id in marker_ids:
            # A study: the discussion or the list before it did not end the body.
            after_discussion = False
        if after_references and part is None and style.size > top.size:
            # The title of a supplement, larger than any part of the paper. Its
            # headings lie below it.
            in_supplement = True
            named[style].add(sec.header)
        if (
            after_discussion
            and not in_supplement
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
        if (
            part is None
            and not stack
            and rank(style) < rank(top)
            and sec.section_type not in _FRONT_TYPES
        ):
            lower.add(sec.section_id)
        placed.add(sec.section_id)
        stack.append(_Open(sec, style, part))
        if part == CanonicalSection.DISCUSSION and stack[0].section.section_id not in marker_ids:
            after_discussion = True

    # A heading that kept its place stays one level below its parent.
    by_id = {sec.section_id: sec for sec in sections}
    moved = set(placed)
    for sec in sections:
        parent = by_id.get(sec.parent_section_id or 0)
        if sec.section_id not in placed and parent is not None and parent.section_id in moved:
            sec.level = min(parent.level + 1, _MAX_LEVEL)
            moved.add(sec.section_id)
    return lower


def nest_run_in_labels(sections: list[PaperSection]) -> None:
    """Put each label that starts a paragraph one level below the heading printed before it.

    "Covariates. Because earlier studies ..." under "Measures" is a part of "Measures".
    Such a label is set like the text, so neither its name nor its type shows its level.
    """
    printed: PaperSection | None = None
    for sec in sections:
        if not sec.is_run_in:
            if sec.level > 0 and not sec.header_is_synthetic:
                printed = sec
        elif printed is not None:
            sec.level = min(printed.level + 1, _MAX_LEVEL)
            sec.parent_section_id = printed.section_id


def nest_below_introduction(sections: list[PaperSection], lower: Collection[int]) -> set[int]:
    """Put the first headings of the body below an introduction that prints no heading.

    A manuscript in APA style prints its title again instead of "Introduction". bibr
    adds that section only when the levels are set, so what :func:`nest_by_print` found
    printed lower than the parts (*lower*) stands beside them until then. Returns the
    headings that got a new place.
    """
    introduction: PaperSection | None = None
    moved: dict[int, PaperSection] = {}
    for sec in sections:
        if introduction is None:
            if sec.section_type == CanonicalSection.INTRODUCTION and sec.header_is_synthetic:
                introduction = sec
            continue
        if sec.section_id in lower:
            parent = introduction
        elif sec.parent_section_id in moved:
            parent = moved[sec.parent_section_id]
        else:
            break
        sec.level = min(parent.level + 1, _MAX_LEVEL)
        sec.parent_section_id = parent.section_id
        moved[sec.section_id] = sec
    return set(moved)
