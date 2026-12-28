"""Authors whose names only a gap keeps apart on the printed page.

Some journals draw a line between two authors (Wiley's newer layout), others set them in columns.
The text layer holds neither: its row reads "Ada Berg Carl Dahl", and a reader can only guess where
the first name ends. The print shows it, because the gap between two names is several times the
gap between two words.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from statistics import median

# How much wider than a space, and than a capital is high, the gap between two names is.
_SPACES = 3.0
_CAPITALS = 1.5
# Two to five words of letters. A row with a comma, a "|" or a number keeps its names apart itself.
_WORD = r"[^\W\d_](?:[^\W\d_]|[.'’‐‑-])*"
_NAME_RE = re.compile(rf"{_WORD}(?: {_WORD}){{1,4}}")


def rows_with_wide_gaps(
    chars: Iterable[tuple[str, tuple[float, float, float, float]]],
) -> list[tuple[str, ...]]:
    """The page's rows that are names with wide gaps between them, name by name.

    *chars* are the page's characters in reading order with their boxes. Nothing but letters
    counts as a name here, so running heads and other words are among them.
    """

    rows: list[tuple[str, ...]] = []
    words: list[tuple[str, float, float, float]] = []  # text, left, right, height
    text, left, right, height = "", 0.0, 0.0, 0.0
    for char, box in (*chars, ("\n", (0.0, 0.0, 0.0, 0.0))):
        if not char.isspace():
            if not text:
                left, right, height = box[0], box[2], 0.0
            text += char
            right, height = max(right, box[2]), max(height, box[3] - box[1])
            continue
        if text:
            words.append((text, left, right, height))
            text = ""
        if char in "\r\n":
            if groups := _groups(words):
                rows.append(groups)
            words = []
    return rows


def _groups(words: Sequence[tuple[str, float, float, float]]) -> tuple[str, ...] | None:
    if len(words) < 4:
        return None
    gaps = [after[1] - before[2] for before, after in zip(words, words[1:], strict=False)]
    space = median(gap for gap in gaps if gap > 0) if any(gap > 0 for gap in gaps) else 0.0
    wide = max(_SPACES * space, _CAPITALS * median(word[3] for word in words))
    groups: list[list[str]] = [[words[0][0]]]
    for gap, word in zip(gaps, words[1:], strict=True):
        if gap > wide:
            groups.append([])
        groups[-1].append(word[0])
    names = tuple(" ".join(group) for group in groups)
    # A mark behind the last name ("Eva Falk*") parts it from nobody.
    if len(names) < 2 or not all(map(_NAME_RE.fullmatch, (*names[:-1], names[-1].rstrip("*†‡")))):
        return None
    return names


def set_names_apart(text: str, rows: Iterable[Sequence[str]]) -> str:
    """*text* with "|" between the names of each row, as other pages of these journals print it."""

    from bibr.extract.front_matter import _looks_like_person_name_row

    for names in rows:
        if not all(map(_looks_like_person_name_row, names)):
            continue
        printed = r"\s+".join(re.escape(word) for name in names for word in name.split())
        text = re.sub(rf"(?<!\S){printed}(?!\S)", " | ".join(names), text)
    return text
