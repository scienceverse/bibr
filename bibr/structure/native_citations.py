"""Reconcile JATS source positions, printed labels and exported bibliography IDs."""

import re
from collections import Counter
from collections.abc import Callable

from bibr.models import PaperReference
from bibr.paper_contents import CitationCandidate, PaperSentence
from bibr.structure.xref_utils import RANGE_DASHES, expand_int_range


def source_bib_ids(references: list[PaperReference]) -> dict[int, int]:
    """Map original <ref> positions to surviving bibliography rows."""
    return {
        pos: ref.bib_id
        for ref in references
        if (pos := getattr(ref, "_native_position", None)) is not None
    }


def citation_numbers(
    sentences: list[PaperSentence],
    source_ids: dict[int, int],
    read_number: Callable[[str], int | None],
) -> dict[int, int]:
    """Resolve XML labels, then labels printed inside the reference text.

    Count duplicates before excluding lost entries. A restarted list is
    still ambiguous even if only one of its two entries parsed.
    """
    numbers: dict[int, int] = {}
    unlabelled: set[int] = set()
    explicit = False
    for sent in sentences:
        anchor = sent.native_reference
        if anchor is None:
            continue
        if anchor.label:
            explicit = True
            match = re.fullmatch(r"[\[(]?\s*(\d{1,6})\s*[\])]?\.?", anchor.label)
            if match and (number := int(match[1])) > 0:
                numbers[anchor.position] = number
        elif (inline := read_number(sent.text)) is not None and inline > 0:
            numbers[anchor.position] = inline
        else:
            unlabelled.add(anchor.position)
    # A lone number at the start of a title does not establish a scheme.
    if not explicit and len(numbers) <= len(unlabelled):
        return source_ids
    counts = Counter(numbers.values())
    resolved = {
        number: source_ids[pos]
        for pos, number in numbers.items()
        if counts[number] == 1 and pos in source_ids
    }
    for pos in unlabelled:
        if pos not in counts and pos in source_ids:
            resolved[pos] = source_ids[pos]
    return resolved


def range_targets(
    sentences: list[PaperSentence],
    references: list[PaperReference],
    citation_to_bib: dict[int, int],
) -> dict[int, tuple[int, int | None]]:
    """Associate each resolved number with its list, even for nested lists."""
    lists = {
        row.text_id: row.native_reference.list_id if row.native_reference else row.section_id
        for row in sentences
    }
    by_id = {
        ref.bib_id: lists.get(ref.text_id) if ref.text_id is not None else None
        for ref in references
    }
    return {number: (bib_id, by_id[bib_id]) for number, bib_id in citation_to_bib.items()}


_TAGGED_NUMBER_RE = re.compile(r"\D*(\d+)\D*")
_RANGE_RE = re.compile(rf"(?<!\d)(\d{{1,18}})\s*[{RANGE_DASHES}]\s*(\d{{1,18}})(?!\d)")


def range_interiors(
    candidate: CitationCandidate,
    hits: list[tuple[int, int, int]],
    targets: dict[int, tuple[int, int | None]],
) -> tuple[int, ...]:
    """Fill only ranges whose separately tagged ends confirm the numbering."""
    tagged: dict[tuple[int, int], set[int]] = {}
    for start, end, bib_id in hits:
        # Tags may include a bracket or whitespace. A single tag naming
        # multiple numbers cannot confirm either endpoint independently.
        token = _TAGGED_NUMBER_RE.fullmatch(
            candidate.raw, max(0, start - candidate.start), end - candidate.start
        )
        if token:
            tagged.setdefault(token.span(1), set()).add(bib_id)
    remaining = set(candidate.bib_ids) - {bib_id for _, _, bib_id in hits}
    extra_ids = []
    for match in _RANGE_RE.finditer(candidate.raw):
        first, last = int(match[1]), int(match[2])
        if first not in targets or last not in targets:
            continue
        first_id, list_id = targets[first]
        last_id, last_list_id = targets[last]
        if (
            list_id != last_list_id
            or tagged.get(match.span(1)) != {first_id}
            or tagged.get(match.span(2)) != {last_id}
        ):
            continue
        # A group can also contain comma-separated items, other ranges, or
        # holes left by dropped references. Recover only this range's members.
        lo, hi = sorted((first, last))
        for number in expand_int_range(lo, hi)[1:-1]:
            if number in targets:
                bib_id, entry_list_id = targets[number]
                if entry_list_id == list_id and bib_id in remaining:
                    extra_ids.append(bib_id)
    return tuple(dict.fromkeys(extra_ids))
