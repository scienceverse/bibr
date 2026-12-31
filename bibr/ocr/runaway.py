"""Cut an OCR answer that looped until the generation limit.

A vision-language OCR model sometimes stops reading and starts repeating: a
digit inside a DOI (``10.1038/s0000100000000…``), an initial (``M. A. A. A.
A. …``), a few words (``the risk of the risk of …``), over and over until the
request's token budget ends the answer. PaddleOCR-VL-1.8 does this on
reference entries of scanned pages far more often than 1.6 did: 28 text
regions in two runs over 90 scanned papers, against none with 1.6. The loop is
not on the page, and a looped DOI or URL reaches the export as a link nobody
wrote.

``clean_ocr_content`` collapses repeats too, but only in answers of 2,048
characters or more (16 of those 28 were shorter), only for a unit of at least
ten characters repeated ten times, and it keeps one copy of the unit. In the
28 loops the repeated unit was 1 to 28 characters long and was itself made up:
the model had left the page a few characters before it started to repeat. So
this module cuts the whole loop, for an answer the provider stopped at the
limit (``finish_reason == "length"``) whose tail repeats one unit up to its
last character. A loop that ended on its own, or a repeat in the middle of an
answer, is not touched here.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

#: Longest repeating unit searched for, in characters.
MAX_LOOP_UNIT_CHARS = 400

#: Copies of the unit the tail must hold. Real text repeats a unit twice
#: ("had had") or three times (a list); it does not end on four or more
#: copies of one unit after the provider stopped it at the limit.
MIN_LOOP_REPEATS = 4

#: Shortest tail treated as a loop, so that four copies of a one- or
#: two-character unit ("0000", "....") are not one.
MIN_LOOP_CHARS = 40

#: A repeated unit this long that holds whitespace is a sentence or a whole
#: entry read again and again, and its first copy is a reading of the page.
#: Shorter units are fragments the model made up (see the module docstring).
KEEP_FIRST_COPY_MIN_CHARS = 40

#: Numbers in a row that make a counting loop ("[2139] [2140] [2141] …").
MIN_COUNTING_REPEATS = 8

_DIGITS_RE = re.compile(r"\d+")

#: Longest number the counting search parses (Python's ``int()`` refuses >4,300 digits).
_MAX_NUMBER_DIGITS = 18

#: Scripts written without word spaces, and fullwidth punctuation: any of these
#: ends a token the way whitespace does in spaced scripts. Tibetan is excluded
#: intentionally because real OCR loops can drift into Tibetan letters.
_UNSPACED = (
    "\u0e00-\u0eff"  # Thai, Lao
    "\u1000-\u109f\u1780-\u17ff"  # Burmese, Khmer
    "\u2e80-\u30ff\u31a0-\u31bf\u31f0-\u31ff"  # CJK punctuation, kana, bopomofo
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"  # Han
    "\uff01-\uff0f\uff1a-\uff20\uff3b-\uff40\uff5b-\uff9f"  # fullwidth punctuation, kana
)
_TOKEN_END_RE = re.compile(rf"[\s{_UNSPACED}]")
_DANGLING_LABEL_RE = re.compile(r"[\s,;(\[]*\b(?:doi|pmid|pmcid|url)\s*:\Z", re.IGNORECASE)


@dataclass(frozen=True)
class RunawayTrim:
    """What was kept and cut from a looping OCR answer."""

    content: str
    """The answer without the loop."""

    loop_start: int
    """Index in the original answer of the first character of the loop."""

    unit: str
    """The repeated unit (its first copy, for a counting loop)."""

    removed_chars: int
    """Characters of the original answer that were dropped."""


def find_tail_loop(
    text: str,
    *,
    min_repeats: int = MIN_LOOP_REPEATS,
    min_chars: int = MIN_LOOP_CHARS,
) -> tuple[int, int] | None:
    """Find a loop that runs to the end of *text*.

    Returns ``(start, unit_len)``: ``text[start:]`` is copies of
    ``text[start : start + unit_len]``, the last one possibly cut short, and
    no shorter unit explains as long a tail. ``None`` when the tail holds
    fewer than *min_repeats* copies or *min_chars* characters.
    """
    n = len(text)
    if n < min_chars:
        return None
    best: tuple[int, int] | None = None
    for unit_len in range(1, min(MAX_LOOP_UNIT_CHARS, n // min_repeats) + 1):
        if best is not None and unit_len % best[1] == 0:
            # A multiple of a period found is a period of the same tail and
            # never reaches further back.
            continue
        # The tail repeats with this period for as long as each character
        # equals the one a period before it.
        start = n - unit_len
        while start > 0 and text[start - 1] == text[start - 1 + unit_len]:
            start -= 1
        length = n - start
        if length < min_chars or length < min_repeats * unit_len:
            continue
        # Keep the shortest unit unless a longer one reaches further back.
        if best is None or start < best[0]:
            best = (start, unit_len)
    return best


def _find_counting_loop(text: str) -> tuple[int, int] | None:
    """Find a tail that counts upward: ``[2139] [2140] [2141] …``.

    No two units are equal, so the exact search misses it. With every number
    folded to one digit the tail is a plain loop; it is a counting loop when
    each unit holds one number and each number is the one before it plus one.
    Nothing else is accepted: a row of unrelated numbers at the end of a cut
    answer ("0.12 0.15 0.31 …") is data.
    """
    folded: list[str] = []
    origin: list[int] = []
    in_number = False
    for index, ch in enumerate(text):
        if ch.isdecimal():  # matches \d and int(); isdigit() also accepts "²" and "①"
            if in_number:
                continue
            in_number = True
            ch = "0"
        else:
            in_number = False
        folded.append(ch)
        origin.append(index)
    found = find_tail_loop("".join(folded), min_repeats=MIN_COUNTING_REPEATS, min_chars=1)
    if found is None:
        return None
    folded_start, unit_len = found
    if folded[folded_start : folded_start + unit_len].count("0") != 1:
        return None
    start = origin[folded_start]
    matches = list(_DIGITS_RE.finditer(text, start))
    if matches and text[-1].isdecimal():
        # The limit can cut the last number short.
        matches.pop()
    if len(matches) < MIN_COUNTING_REPEATS:
        return None
    # The fold reaches back over any number that sits where the loop's would
    # ("[Medline: 12345] [2100] [2101] …"): count only the run that counts.
    first = len(matches) - 1
    while (
        first > 0
        and len(matches[first].group()) <= _MAX_NUMBER_DIGITS
        and len(matches[first - 1].group()) <= _MAX_NUMBER_DIGITS
        and int(matches[first].group()) == int(matches[first - 1].group()) + 1
    ):
        first -= 1
    if len(matches) - first < MIN_COUNTING_REPEATS:
        return None
    if first > 0:
        start = matches[first - 1].end()
    if len(text) - start < MIN_LOOP_CHARS:
        return None
    return start, origin[folded_start + unit_len] - origin[folded_start]


def trim_runaway_tail(text: str) -> RunawayTrim | None:
    """Cut the loop off an answer the provider stopped at the limit.

    The caller checks ``finish_reason == "length"``; this function only looks
    at the text. What is kept:

    * A loop inside one token (digits of a DOI, ``.org/cosine.org/cosine…``)
      is cut together with the token it grew out of: what is left of that
      token is not a reading of the page, and a half-read DOI is worse than
      none.
    * A loop of short fragments (``. A. A. A.``, ``the risk of the risk of``,
      a counting loop) is cut from its first copy on. A token the loop began
      in is finished (``Salah Elli, M`` + ``. A. A.`` keeps ``M.``), and the
      label of an identifier that went with the loop (``DOI:``) is dropped.
    * A loop of ``KEEP_FIRST_COPY_MIN_CHARS`` or more that holds whitespace
      keeps its first copy.
    """
    found = find_tail_loop(text)
    counting = False
    if found is None:
        found = _find_counting_loop(text)
        counting = True
    if found is None:
        return None
    start, unit_len = found
    unit = text[start : start + unit_len]
    keep_to = start
    if _TOKEN_END_RE.search(unit) is None:
        while keep_to > 0 and not _TOKEN_END_RE.match(text[keep_to - 1]):
            keep_to -= 1
    else:
        if not counting and unit_len >= KEEP_FIRST_COPY_MIN_CHARS:
            keep_to = start + unit_len
        # The loop is found from its first repeated character, which can sit
        # inside a token: finish that token. Not when that would take a whole
        # copy of the unit ("Semantic" + "Object-Based Object-Based …").
        if keep_to > 0 and not _TOKEN_END_RE.match(text[keep_to - 1]):
            token_end = keep_to
            while token_end < len(text) and not _TOKEN_END_RE.match(text[token_end]):
                token_end += 1
            if keep_to > start or token_end - start < len(unit.strip()):
                keep_to = token_end
    # A separator before the loop ("Bakkam K," + " Ria A, Ria A, …") leads
    # nowhere now.
    content = text[:keep_to].rstrip().rstrip(",;").rstrip()
    # So does the label of an identifier the loop took ("DOI: https://doi.org/10…").
    content = _DANGLING_LABEL_RE.sub("", content)
    return RunawayTrim(
        content=content,
        loop_start=start,
        unit=unit,
        removed_chars=len(text) - len(content),
    )


#: Share of the first answer's text before its loop that a second reading must hold.
MIN_REREAD_COVERAGE = 0.6


def reread_holds_first(first: str, second: str) -> bool:
    """Whether *second* still holds most of what *first* had before its loop.

    Compared by three-character pieces without spaces and punctuation, so two
    readings of one page agree in every script (including CJK and Thai). An
    empty or truncated second reading does not replace good first-pass text.
    """
    first_letters = "".join(ch for ch in first.casefold() if ch.isalnum())
    second_letters = "".join(ch for ch in second.casefold() if ch.isalnum())
    if not second_letters:
        return False
    if not first_letters:
        return True
    k = min(3, len(first_letters))
    wanted = Counter(first_letters[i : i + k] for i in range(len(first_letters) - k + 1))
    held = Counter(second_letters[i : i + k] for i in range(max(len(second_letters) - k + 1, 0)))
    return (wanted & held).total() >= MIN_REREAD_COVERAGE * wanted.total()


#: Band of the crop's height, around the middle, where a split row is sought.
SPLIT_BAND = (0.35, 0.65)

#: Crops lower than this (in pixels) are not split: a half would hold a line
#: or two at most.
MIN_SPLIT_HEIGHT = 64


def split_for_reread(image: Any) -> tuple[Any, Any] | None:
    """Cut a region crop into a top and a bottom half for a second reading.

    A looping answer often leaves out most of the region: in reference lists
    the loop can start a few dozen characters in, and everything after it is
    lost. Read again in two halves, the region was recovered far better than
    by a retry with a repetition or frequency penalty (on PaddleOCR-VL-1.8
    reference lists that looped early, 0.86 to 0.88 of the gold text against
    0.08 to 0.18). The cut goes along the row with the least ink in the
    middle third of the crop, the one nearest the middle among equals, so it
    falls between two lines where there is a gap. ``None`` for a crop too low
    to split.
    """
    import numpy as np

    width, height = image.size
    if height < MIN_SPLIT_HEIGHT or width < 1:
        return None
    grey = np.asarray(image.convert("L"), dtype=np.float64)
    ink = (255.0 - grey).sum(axis=1)
    low, high = int(height * SPLIT_BAND[0]), int(height * SPLIT_BAND[1])
    rows = np.arange(low, max(high, low + 1))
    middle = height / 2
    best = min(rows.tolist(), key=lambda row: (ink[row], abs(row - middle)))
    return image.crop((0, 0, width, best)), image.crop((0, best, width, height))
