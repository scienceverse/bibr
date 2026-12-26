"""The sentences of the abstract in the section of the abstract.

Some journals print the abstract without a heading: the layout of *Frontiers*
sets it right under the authors. The abstract is read all the same, but its
sentences stay in the section of the title, or only the last of them stand in
an "Abstract" that the parser opened later. A reader that takes the rows of the
abstract's section then misses them. Once the abstract is decided, its words
tell which rows they are.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from bibr.paper_contents import (
    CanonicalSection,
    PaperSection,
    is_foreign_abstract_heading,
)
from bibr.structure.keyword_lists import opens_keywords
from bibr.utils.text import normalize_text

if TYPE_CHECKING:
    from bibr.paper_contents import PaperContents, PaperSentence

logger = logging.getLogger(__name__)

METHOD = "abstract_text"

# Shorter than this it is no abstract, and its words can stand anywhere.
_MIN_LETTERS = 100
# A label printed in one line with the first sentence ("Abstract", "Zusammenfassung").
_MAX_LABEL = 16
# Letters of the first and last words that mark the run where the abstract left a row out.
_EDGE = 40
# The part of the abstract that has to stand in its section in the end.
_MIN_SHARE = 0.8


def _abstract_rows(abstract: str, rows: list[PaperSentence]) -> tuple[int, int, set[int]]:
    """Where the abstract stands in *rows*: its first row, the row after it, and its rows.

    Letters and digits are compared, so spaces, hyphens at the end of a line and
    raised numbers do not matter. Where the abstract left a row out (a label, a
    line of the page between two columns), its first and last words mark the
    run, and of the rows between them those count that stand in it word for
    word. Only whole rows count. No rows when it is not printed in one run.
    """
    from bibr.extract.front_matter import _identity_key

    key = _identity_key(abstract)
    if len(key) < _MIN_LETTERS:
        return 0, 0, set()
    keys = [_identity_key(row.text) for row in rows]
    starts, joined = [], ""
    for row_key in keys:
        starts.append(len(joined))
        joined += row_key
    begin, end = joined.find(key), 0
    if begin >= 0:
        end = begin + len(key)
    else:
        begin = joined.find(key[:_EDGE])
        last = joined.find(key[-_EDGE:], begin) if begin >= 0 else -1
        end = last + _EDGE
        if last < 0 or abs(end - begin - len(key)) > len(key) // 10:
            return 0, 0, set()
    held = {
        index
        for index, (row_key, start) in enumerate(zip(keys, starts, strict=True))
        if row_key
        and max(begin - _MAX_LABEL, 0) <= start < end
        and begin < start + len(row_key) <= end + _MAX_LABEL
        and (row_key in key or start < begin or start + len(row_key) > end)
    }
    return (min(held), max(held) + 1, held) if held else (0, 0, held)


def _has_no_heading(section: PaperSection) -> bool:
    """Whether no heading is printed over the rows of a section that could be the abstract's."""
    if section.section_type == CanonicalSection.TITLE:
        return True
    return section.section_type in (
        None,
        CanonicalSection.UNKNOWN,
        CanonicalSection.INTRODUCTION,
    ) and (section.level <= 0 or section.header_is_synthetic)


def _reads_abstract(section: PaperSection) -> bool:
    """Whether a section without a type is headed "Abstract", in any language."""
    header = section.header or ""
    return section.section_type in (None, CanonicalSection.UNKNOWN) and (
        normalize_text(header).strip(" :") in ("abstract", "summary")
        or is_foreign_abstract_heading(header)
    )


def section_abstract_rows(contents: PaperContents, abstract: str | None) -> int:
    """Put the rows of the decided *abstract* into its section.

    Rows under a printed heading stay there: a journal can print "Introduction"
    over the first part of a structured abstract. Out of an Introduction that
    has no printed heading they move only when more than the abstract's own
    words says where it ends: a part of it stands in its section already, or a
    list of keywords or another section follows. A section headed "Abstract"
    that has no type gets it back. Returns the number of rows that are in a
    section of type abstract now and were not before.
    """
    from bibr.structure.implicit_sections import _insert_after_source, _rebuild_sections_text
    from bibr.structure.page_labels import _dissolve

    sections = {section.section_id: section for section in contents.sections}
    rows = [
        row
        for row in contents.sentences
        if row.section_id in sections and not sections[row.section_id].synthetic_kind
    ]
    first, after, held = _abstract_rows(abstract or "", rows)
    if not held:
        return 0
    run = [(rows[index], sections[rows[index].section_id]) for index in sorted(held)]
    target = next((s for _, s in run if s.section_type == CanonicalSection.ABSTRACT), None)
    ends_there = (
        target is not None
        or after == len(rows)
        or rows[after].section_id != rows[after - 1].section_id
        or opens_keywords(rows[after].text)
    )
    if target is None:
        target = next((s for _, s in run if _reads_abstract(s)), None)
    moved = [
        row
        for row, section in run
        if section is not target
        and _has_no_heading(section)
        and (section.section_type != CanonicalSection.INTRODUCTION or ends_there)
    ]
    placed = {id(row) for row in moved} | {id(row) for row, s in run if s is target}
    letters = [(len(row.text), id(row) in placed) for row, _ in run]
    if sum(n for n, there in letters if there) < _MIN_SHARE * sum(n for n, _ in letters):
        return 0  # Most of it stands under other headings.
    typed = 0
    if target is None:
        if not moved:
            return 0
        target = PaperSection(
            section_id=max(sections) + 1,
            header="Abstract",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.ABSTRACT,
            classification_score=1.0,
            classification_source=METHOD,
            header_is_synthetic=True,
        )
        _insert_after_source(contents.sections, target, rows[first].section_id, set())
    elif target.section_type != CanonicalSection.ABSTRACT:
        target.section_type = CanonicalSection.ABSTRACT
        target.classification_score = 1.0
        target.classification_source = METHOD
        typed = sum(section is target for _, section in run)
    affected = {row.section_id for row in moved} | {target.section_id}
    for row in moved:
        row.section_id = target.section_id
    filled = {row.section_id for row in contents.sentences}
    for section_id in affected - filled:
        if sections[section_id].header_is_synthetic:
            # A heading of bibr's own over nothing.
            _dissolve(contents, sections[section_id], target.section_id)
    if moved or typed:
        _rebuild_sections_text(contents, affected)
        logger.info(
            "The abstract's section: %d rows moved into it, %d had lost its type", len(moved), typed
        )
    return len(moved) + typed
