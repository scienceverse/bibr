"""Half lines at the edges of reference boxes on scanned pages.

A page is rarely scanned quite straight. The box of a reference then reaches into the first line of
the next one, or into the last line of the one before. The OCR model reads that half line, too, and
makes up what it cannot see: "23. Muster O, Halzmann M" above the box with "23. Muster O, Example M.
Boats", or "[Medline: 34702110]" below the one that ends in "[Medline: 34762110]". The made-up DOI
then belonged to the wrong reference. Each line is left to the box that holds all of it.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from itertools import pairwise

# Boxes that share less of their width stand in two columns.
_MIN_SHARED_WIDTH = 0.5
# A line takes 12 to 15 thousandths of the height of a page. Boxes that share more hold whole lines.
_MAX_SHARED_HEIGHT = 20
_MAX_LINE_LENGTH = 300
# How much of a made-up line stands in the line that it was made of, as runs of three characters.
_MIN_ALIKE = 0.3
_MIN_RUN = 3
# "[23] Muster", "23. Muster", "23) Muster", but not "6.5, PMID: 28593249"
_NUMBER_RE = re.compile(r"\W{0,2}(\d{1,3})[.\])]\s")
# No reference starts with "https:", "PMID: 28593249", "[Medline: 34702110]", "boats. 2020", "105, 803"
# or "& Boats", but one may with "van den Muster" or "23 Muster".
_REST_RE = re.compile(
    r"https?:|www\.|doi\b|PMID\b|PMCID\b|PubMed\b|\[(?:doi|medline|pubmed|free|crossref)\b"
    r"|(?-i:(?![a-z]{1,4}\s(?:[a-z]{1,4}\s)?[A-Z])[a-z])|(?!\d{1,3}\s+[^\W\d_])\d|[&;:,.)\]]",
    re.IGNORECASE,
)


def _number(line: str) -> int:
    """The number that a reference opens with, or 0."""
    found = _NUMBER_RE.match(line)
    return int(found[1]) if found else 0


def _share_half_a_line(upper: list[float], lower: list[float]) -> bool:
    """Does the lower box begin a little above the end of the upper one?"""
    width = min(upper[2], lower[2]) - max(upper[0], lower[0])
    return (
        upper[1] < lower[1] < upper[3] < lower[3]
        and upper[3] - lower[1] <= _MAX_SHARED_HEIGHT
        and width >= _MIN_SHARED_WIDTH * min(upper[2] - upper[0], lower[2] - lower[0])
    )


def _is_made_of(line: str, end: str) -> bool:
    """Was *line* read from the last line of the text that ends in *end*?"""
    if len(line) > _MAX_LINE_LENGTH:
        return False
    made, real = (re.sub(r"[\W_]+", "", text).lower() for text in (line, end[-len(line) - 60 :]))
    blocks = SequenceMatcher(None, made, real, autojunk=False).get_matching_blocks()
    alike = sum(block.size for block in blocks if block.size >= _MIN_RUN)
    return alike >= _MIN_ALIKE * len(made)


def drop_half_lines(page_regions: list[dict]) -> None:
    """Take the lines that belong to the box above or below out of each reference box of a page.

    Only for text that the OCR model has read, with one line for each reference.
    """
    boxes = [
        (region, [line.strip() for line in region["content"].splitlines() if line.strip()])
        for region in page_regions
        if region
        and region.get("native_label") == "reference_content"
        and region.get("bbox_2d")
        and region.get("content")
        and not region.get("_native_text_used")
    ]
    for (upper, above), (lower, below) in pairwise(boxes):
        if not above or not below or not _share_half_a_line(upper["bbox_2d"], lower["bbox_2d"]):
            continue
        numbers, following = [_number(line) for line in above], [_number(line) for line in below]
        last, first = max(numbers), following[0]
        if first and first == last:
            # Both hold the same reference, one of them only half a line of it: the one that holds
            # another reference, too, as each reference has a box.
            count = sum(map(bool, numbers))
            if count == 2:
                del above[numbers.index(last) :]
                upper["content"] = "\n".join(above)
            elif count == 1 and any(following[1:]):
                del below[: next(k for k, number in enumerate(following) if k and number)]
                lower["content"] = "\n".join(below)
        elif not first and len(below) > 1 and _is_made_of(below[0], " ".join(above)):
            # Such a line above a reference can only be the end of the one before.
            if following[1] == last + 1 or not following[1] and _REST_RE.match(below[0]):
                del below[0]
                lower["content"] = "\n".join(below)
