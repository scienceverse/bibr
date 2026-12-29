"""Printed lines that two boxes of a page both hold.

The layout detector can draw two boxes that overlap by a line or more: the end of one paragraph and
the start of the next, or a single line and the paragraph around it. Both are read in full, so the
line stood twice in the text, often in the middle of a sentence. It is read once, in the box where
it belongs. Two boxes that hold one paragraph between them become one.
"""

from __future__ import annotations

import math
import re
import unicodedata
from functools import cached_property
from itertools import pairwise

from bibr.utils.inline_markup import BOLD, parse, render

# Boxes of one group are compared, and headings with the text around them. A reference list around
# its entries is settled by the OCR stage and the parser.
_GROUPS = {
    "text": "text",
    "content": "text",
    "abstract": "text",
    "paragraph_title": "heading",
    "figure_title": "caption",
    "footnote": "footnote",
    "vision_footnote": "note",
    "reference_content": "entry",
}
_HEADED = {"heading", "text"}
# Equal lines are one print, not two next to each other, where the boxes share this much of the
# height of a letter. Lines that are nearly equal need a full letter: "* Corresponding author."
# and "** Corresponding author." are two.
_MIN_OVERLAP = 0.6
_MIN_OVERLAP_CUT = 1.0
# The edge of a box can cut the first letters of a line off, or its commas and low letters. What
# is left is still this share of the line, and long enough to know it by.
_MIN_CUT_SHARE = 0.7
_MIN_CUT_LETTERS = 12
# Twice as many lines as two boxes were seen to share. Without a limit a page full of nearly equal
# lines takes minutes.
_MAX_SHARED = 20
# Headings whose letters differ by more points than this are two.
_MAX_SIZE_GAP = 0.5

# "as before.", "(Muster, 2020).)", "as before.” (Anna)", "(Muster, 2020)", "as before.12,13"
_END_RE = re.compile(
    r"[.!?。．！？][\"'”’»)\]）］」』]*(?:\s?\([^()]{1,40}\))?$|^[(\[].*[)\]]$"
    r"|[^\W\d_][.!?][\"'”’»]*\d{1,3}(?:[,–-]\d{1,3})*$"
)
# "https://", "doi.org", "10.1000/boats.1", "E-mail:", "anna.muster@example.org"
_LINK_RE = re.compile(
    r"https?:|www\.|doi\b|10\.\d{4}|orcid\b|e-?mail\b|correo\b|[\w.+-]+@[^\s@]+$", re.IGNORECASE
)
# "* Correspondence", "– Boats", "[17] Muster", "［17］ Muster", "5 Institute", "#Institute",
# "(A and B) Boats", "b) boats", "bInstitute", but not "v. 5, p. 12"
_ITEM_RE = re.compile(
    r"[*†‡§¶©•●▪■○]|[∗#]\s?[A-Z][a-z]|[-–—]\s|[(\[（［]?\d{1,3}[)\]）］]?\.?\s*[^\W\d_a-z]"
    r"|\([A-Za-z](?:\s?(?:[,&–-]|and)\s?[A-Za-z])*\)\s*[^\W\d_a-z]"
    r"|(?![npv]\.\s\d)[a-z](?:[.)]\s|[A-Z][a-z])|[b-z]\s[A-Z][a-z]"
)
# "2.3 Boats", "[17] Muster", "17. Muster", but not "17(2), 3–4"
_NUMBERED_RE = re.compile(r"[(\[（［]?\d{1,3}(?:\.\d{1,2})*(?:[.)\]）］]{1,2}\s*|\s+)[^\W\d_a-z]")
# "[18] Example", "18. van den Muster", but not "18(2), 3–4" or "10.1000/boats.1"
_NUMBER_RE = re.compile(r"[(\[（［]?(\d{1,3})(?:[.)\]）］]{1,3}\s*|\s+)(?=[^\W\d]|[\"“‘'«\[*])")
# "Muster, A. B.", "Muster AB, Example C.", "van den Muster A."
_ENTRY_RE = re.compile(
    r"\*?(?:[a-z]{2,3}\s){0,2}[^\W\d_a-z][^\s,]*(?:\s[^\W\d_][^\s,]*){0,2}"
    r"(?:,\s(?:[^\W\d_]\.|[A-Z]{1,3}\b)|\s(?:[^\W\d_]\.|[A-Z]{1,3}(?=[,.]|\s(?:and|et|&|\())))"
)
# "Muster, A. B., & Example, C. (2020)", as in the style of the APA
_APA_RE = re.compile(
    r"\*?(?:[a-z]{2,3}\s){0,2}[^\W\d_a-z][^\s,]*(?:\s[^\W\d_][^\s,]*){0,2},\s[^\W\d_]\."
)
_YEAR_RE = re.compile(r"\((?:19|20)\d\d[a-z]?\b")
# "山田太郎・鈴木花子．2020", "张三，李四（2020）"
_NAMES_YEAR_RE = re.compile(r"[㐀-鿿々][㐀-鿿々・，、,．.\s]{1,60}[（(]?(?:19|20)\d\d")
# "Key words: boats", "Funding:", "摘要：", "【关键词】"
_LABEL_RE = re.compile(
    r"[A-Z][^.:;,?!]{2,40}:(?:\s|$)|[㐀-鿿]{2,4}[：:]|[［【][㐀-鿿\s]{2,8}[］】]"
)
# "Anna B. Muster, PhD*", above "Institute of Lakes"
_NAME_RE = re.compile(
    r"[^\W\d_a-z][\w.’'-]*(?:\s(?:[a-z]{2,3}\s){0,2}[^\W\d_a-z][\w.’'-]*){1,3}"
    r"(?:,\s[A-Z](?=\w*[A-Z])[\w.]*)*[\s\d*†‡§∗,]*$"
)
_PLACE_RE = re.compile(
    r"(?:[\w&’'.-]+\s){0,3}(?:department|institut|universi|school|faculty|college|cent(?:er|re)\b"
    r"|hospital|division|section|laborator|clinic)",
    re.IGNORECASE,
)
# "2.3 Boats: We counted all of the", of which "2.3 Boats:" is a heading
_RUN_IN_RE = re.compile(r"\(?\d+(?:\.\d+)*[.)]?\s[^\W\d_a-z][^:]{2,}:\s+\S")
_COLON_RE = re.compile(r"[:：]\s*(?=\S)")
# "* Correspondence: A. Muster", "Address for correspondence"
_CORRESPONDENCE_RE = re.compile(r"\W*(?:\w+\s\w+\s)?[ck]orrespond", re.IGNORECASE)
# "Figure 2", "Supplementary Table S1"
_CAPTION_RE = re.compile(
    r"(?:(?:supplement\w*|extended data)\s)?(?:fig(?:ure|\.)?|table|box|scheme)\s?"
    r"(?:[A-Z]{0,2}\d+|[IVX]+\b)",
    re.IGNORECASE,
)


class _Box:
    """A text box of the page as the lines printed in it."""

    def __init__(self, region: dict) -> None:
        self.region = region
        self.group = _GROUPS[region["native_label"]]
        self.left, self.top, self.right, self.bottom = region["bbox_2d"]
        size, page = region.get("_font_size"), region.get("_page_h")
        self.letter = size / page * 1000 if size and page else math.inf
        # What a heading is set in, in points.
        self.size = (region.get("_print_style") or [0])[0]
        self.rows = [row for row in region["content"].split("\n") if row.strip()]
        # The lines without their blanks, to compare them.
        self.keys = ["".join(row.split()) for row in self.rows]
        self.changed = False

    @cached_property
    def styled(self) -> list[tuple[str, list[int]]]:
        """The same lines with the style of each character."""
        rows = _styled_rows(self.region.get("_styled") or "")
        if len(rows) == len(self.rows):
            return rows
        return [(row, [0] * len(row)) for row in self.rows]

    def overlap(self, other: _Box) -> tuple[float, float]:
        """How wide and how high the place is that both boxes cover."""
        return (
            min(self.right, other.right) - max(self.left, other.left),
            min(self.bottom, other.bottom) - max(self.top, other.top),
        )

    def holds(self, small: _Box) -> bool:
        """Do all lines of *small* stand in this box, or its only line as a piece of one?"""
        count, keys = len(small.keys), small.keys
        if any(self.keys[k : k + count] == keys for k in range(len(self.keys) - count + 1)):
            return True
        return (
            count == 1
            and len(keys[0]) >= _MIN_CUT_LETTERS
            and not _CAPTION_RE.match(keys[0])
            and any(keys[0] in key for key in self.keys)
        )

    def join(self, below: _Box, count: int) -> None:
        """Take over the lines of the box *below*, of which this one holds the first *count*."""
        self.styled = self.styled + below.styled[count:]
        self.rows, self.keys = self.rows + below.rows[count:], self.keys + below.keys[count:]
        self.changed = True

    def mend(self, at: int, other: _Box, start: int, count: int) -> None:
        """Take each shared line from *other* where the edge of this box cut letters off."""
        for own, theirs in zip(range(at, at + count), range(start, start + count), strict=True):
            if len(other.keys[theirs]) > len(self.keys[own]):
                self.styled[own] = other.styled[theirs]
                self.rows[own], self.keys[own] = other.rows[theirs], other.keys[theirs]
                self.changed = True

    def keep(self, start: int, stop: int) -> None:
        """Leave only these lines in the box."""
        self.styled = self.styled[start:stop]
        self.rows, self.keys = self.rows[start:stop], self.keys[start:stop]
        self.changed = True

    def cut(self, row: int, head: bool) -> None:
        """Leave only what the line says up to its first colon, or only what it says behind it."""
        text, styles = self.styled[row]
        if not _COLON_RE.search(text):
            text, styles = self.rows[row], [0] * len(self.rows[row])
        part = _half(text, head)
        self.styled[row] = (text[part], styles[part])
        self.rows[row] = self.rows[row][_half(self.rows[row], head)]
        self.keys[row] = "".join(self.rows[row].split())
        self.changed = True

    @property
    def area(self) -> float:
        return float((self.right - self.left) * (self.bottom - self.top))

    def cover(self, other: _Box) -> None:
        """Take the place of *other* on the page, too."""
        if self.keys == other.keys and not self.changed and not other.changed:
            # Both hold the same print. The tighter box tells where it stands: the other one can
            # reach up to "Figure 2", so that the title would no longer stand below its label.
            place = min(self, other, key=lambda box: box.area)
            self.left, self.top = place.left, place.top
            self.right, self.bottom = place.right, place.bottom
        else:
            self.left, self.top = min(self.left, other.left), min(self.top, other.top)
            self.right, self.bottom = max(self.right, other.right), max(self.bottom, other.bottom)
        self.region["bbox_2d"] = [self.left, self.top, self.right, self.bottom]

    def write(self) -> None:
        """Put the lines back into the region."""
        self.region["bbox_2d"] = [self.left, self.top, self.right, self.bottom]
        self.region["content"] = "\n".join(self.rows)
        self.region.pop("_styled", None)
        if any(any(own) for _row, own in self.styled):
            self.region["_styled"] = _render_rows(self.styled)


def _half(line: str, head: bool) -> slice:
    """The part of a *line* up to its first colon, or the part behind it."""
    colon = _COLON_RE.search(line)
    if colon is None:
        return slice(None)
    return slice(colon.start() + 1) if head else slice(colon.end(), None)


def _styled_rows(markup: str) -> list[tuple[str, list[int]]]:
    text, styles = parse(markup)
    rows, start = [], 0
    for row in text.split("\n"):
        if row.strip():
            rows.append((row, styles[start : start + len(row)]))
        start += len(row) + 1
    return rows


def _render_rows(rows: list[tuple[str, list[int]]]) -> str:
    styles: list[int] = []
    for _row, own in rows:
        # A style that goes on in the next line is not broken off between them.
        styles += [styles[-1] & own[0], *own] if styles else own
    return render("\n".join(row for row, _styles in rows), styles)


def _is_bold(row: tuple[str, list[int]]) -> bool:
    letters = [style for ch, style in zip(*row, strict=True) if ch.isalpha()]
    return bool(letters) and all(style & BOLD for style in letters)


def _is_mark(line: str) -> bool:
    """Is it only the raised number or letter of a note or an address?"""
    letters = sum(ch.isalpha() for ch in line)
    return letters < 2 and len("".join(line.split())) <= 3 and line[-1].isalnum()


def _ends(line: str) -> bool:
    """Does the *line* end a sentence, a reference or an address?"""
    return _END_RE.search(line) is not None or _LINK_RE.match(line.split()[-1]) is not None


def _width(line: str) -> int:
    """How wide the *line* is, in letters. A Chinese or Japanese character takes the room of two."""
    return len(line) + sum(unicodedata.east_asian_width(ch) in "WF" for ch in line)


def _opens(line: str) -> bool:
    """Does the *line* only announce what is printed below it, as a mark or "Figure 2" does?"""
    label = _CAPTION_RE.match(line)
    return (
        _is_mark(line)
        or label is not None
        and len(line) - label.end() < 3
        or _CORRESPONDENCE_RE.match(line) is not None
        and not _ends(line)
    )


def _lists_references(rows: list[str]) -> bool:
    """Do the lines hold a reference? In many manuscripts text boxes do."""
    return any(
        _APA_RE.match(row.strip()) and _YEAR_RE.search(" ".join(rows[k : k + 3]))
        for k, row in enumerate(rows)
    )


def _break(line: str, below: str, width: int, group: str, bold_changes: bool) -> int:
    """How much speaks for a new paragraph, note or reference between two printed lines.

    0 is neutral. The points follow how often each sign stands between two boxes, and how often
    within one, in the lines of 1,700 papers. *width* is that of a full line. *bold_changes* where
    one of the lines is bold and the other is not.
    """
    if group == "caption":
        return 1 if _CAPTION_RE.match(below) else -1
    # "2.3 Boats: We counted all" is no title but the first line of a text.
    is_title = group == "heading" and not _RUN_IN_RE.match(line)
    if (
        _opens(line)
        or not is_title
        and (_LINK_RE.match(below) or _NAME_RE.match(line) and _PLACE_RE.match(below))
    ):
        return -2
    points, share, ends = -1, _width("".join(line.split())) / width, _ends(line)
    if ends:
        points += 3
    if not ends and line[-1] in ",;(&/-‐–":
        points -= 1
    else:
        points += 3 if share < 0.6 else 2 if share < 0.8 else 0
    if bold_changes:
        points += 2
    if _ITEM_RE.match(below) or _is_mark(below):
        points += 3
    elif _ENTRY_RE.match(below):
        points += 1
    elif group == "entry":
        points -= 0 if ends and _NAMES_YEAR_RE.match(below) else 5
    elif _LABEL_RE.match(below):
        points += 2
    elif below[0].islower() or below[0] in ".,;:)]%(":
        # "Cell culture" and "2.4 RNA extraction" stand above "mRNA levels were", too.
        short = 0.3 if not is_title else 0.8 if _NUMBERED_RE.match(line) else 0.6
        points -= 2 if share < short and not ends else 4
    elif _width(below[0]) > 1 and not ends and not is_title:
        points -= 2  # Chinese and Japanese have no capital letters
    return points


def _number(line: str) -> int:
    """The number that a reference opens with, or 0."""
    found = _NUMBER_RE.match(line.strip())
    return int(found[1]) if found else 0


def _is_cut(part: str, line: str) -> bool:
    """Is *part* the *line* without the letters that the edge of a box cut off?"""
    if len(part) < max(_MIN_CUT_LETTERS, _MIN_CUT_SHARE * len(line)):
        return False
    if _CAPTION_RE.match(part) and not _CAPTION_RE.match(line):
        return False  # "Appendix B Table B1" was read across two lines of a turned page
    rest = iter(line)
    return all(ch in rest for ch in part)


def _shared_count(upper: list[str], lower: list[str], can_be_cut: bool) -> int:
    """How many lines at the end of *upper* open *lower*."""
    for count in range(min(len(upper), len(lower), _MAX_SHARED), 0, -1):
        if all(
            a == b or can_be_cut and (_is_cut(a, b) or _is_cut(b, a))
            for a, b in zip(upper[-count:], lower[:count], strict=True)
        ):
            return count
    return 0


def _breaks(upper: _Box, lower: _Box, count: int) -> dict[int, int]:
    """How clear the break is after each number of the shared lines."""
    widths = sorted(map(_width, upper.keys + lower.keys))
    # Not the longest line: two lines that a hyphen joined are one here.
    width = widths[4 * len(widths) // 5]
    group = "entry" if _lists_references(upper.rows) else upper.group
    rows = [row.strip() for row in upper.rows[-count - 1 :] + lower.rows[count : count + 1]]
    bold = [_is_bold(row) for row in upper.styled[-count - 1 :] + lower.styled[count : count + 1]]
    numbered = group == "entry" and _NUMBERED_RE.match(upper.rows[0].strip())
    breaks = {}
    for at, ((line, line_bold), (below, below_bold)) in enumerate(
        pairwise(zip(rows, bold, strict=True)), 0 if len(upper.rows) > count else 1
    ):
        if numbered:
            # In a numbered list the next reference has the next number.
            above = filter(None, map(_number, upper.rows[: len(upper.rows) - count + at]))
            breaks[at] = 3 if _number(below) - 1 in above else -3
        else:
            breaks[at] = _break(line, below, width, group, line_bold != below_bold)
    return breaks


def _part(upper: _Box, lower: _Box, count: int, kept: int) -> None:
    """Leave the first *kept* of the *count* shared lines to *upper* and the others to *lower*."""
    # Each box ends where its text ends. On a turned page the lines stand side by side.
    edge = lower.top + (upper.bottom - lower.top) * kept / count
    across, down = upper.overlap(lower)
    turned = across < down
    if kept < count:
        upper.keep(0, len(upper.rows) - count + kept)
        upper.bottom = upper.bottom if turned else edge
    if kept:
        lower.keep(kept, len(lower.rows))
        lower.top = lower.top if turned else edge


def _unite(upper: _Box, lower: _Box, count: int) -> _Box:
    """Make one box of two. Returns the one to drop."""
    if len(upper.rows) == count:
        return upper
    if len(lower.rows) > count:
        upper.join(lower, count)
    return lower


def _settle_heading(upper: _Box, lower: _Box, count: int) -> _Box | None:
    """Leave the *count* lines that a heading and a text, or two headings, share to a heading."""
    heading, other = (upper, lower) if upper.group == "heading" else (lower, upper)
    if other.group == "heading" and upper.size:
        # A second heading would start here, and a number of its own says that it does.
        at = 0 if len(upper.rows) > count else count
        numbered = any(_NUMBERED_RE.match(row.strip()) for row in lower.rows[at : at + 1])
        if abs(upper.size - lower.size) <= _MAX_SIZE_GAP and not numbered:
            # "3.2 Boats on the" and "3.2 Boats on the / two lakes"
            return _unite(upper, lower, count)
        if len(upper.rows) > count:
            # "Methods" and "Boats", or "2 Methods" and "2.1 Boats", of which the upper box holds both.
            _part(upper, lower, count, 0)
            return None
    if len(other.rows) == count:
        return other
    kept, line = count if heading is upper else 0, upper.rows[-1].strip()
    # What is bold as a whole, in a text that is not, is a heading. The box of the text tells it.
    is_bold = (
        heading is upper
        and _is_bold(lower.styled[count - 1])
        and not _is_bold(lower.styled[-1])
        and not _opens(line)
    )
    if is_bold or _breaks(upper, lower, count)[kept] >= -1:
        _part(upper, lower, count, kept)
        return None
    if heading is upper and count == 1 and _RUN_IN_RE.match(line):
        upper.cut(-1, head=True)
        lower.cut(0, head=False)
        return None
    # The first line of a paragraph, "* Correspondence" or "Figure 1" is no heading.
    return heading if len(heading.rows) == count else None


def _settle(one: _Box, two: _Box, can_be_cut: bool) -> _Box | None:
    """Leave each line that *one* and *two*, in reading order, share to one of them.

    Returns the box to drop when the other one keeps all it has.
    """
    down = up = 0
    for cut in (False, True) if can_be_cut else (False,):
        # Equal lines count before lines that are only nearly equal.
        if not down and not up:
            down = _shared_count(one.keys, two.keys, cut)
            up = _shared_count(two.keys, one.keys, cut)
    count, in_order = max(down, up), down >= up
    is_heading = "heading" in (one.group, two.group)
    if is_heading and not (count and in_order):
        return None
    if not count:
        if not can_be_cut:
            return None
        return one if two.holds(one) else two if one.holds(two) else None
    upper, lower = (one, two) if in_order else (two, one)
    upper.mend(-count, lower, 0, count)
    lower.mend(0, upper, -count, count)
    if is_heading:
        return _settle_heading(upper, lower, count)
    has_above, has_below = len(upper.rows) > count, len(lower.rows) > count
    if not has_above and not has_below:
        return lower
    if not in_order and not (has_above and has_below):
        return lower if has_above else upper
    breaks = _breaks(upper, lower, count)
    # The upper box keeps the shared lines down to the clearest break.
    kept = max(breaks, key=breaks.__getitem__)
    if breaks[kept] >= 0:
        _part(upper, lower, count, kept)
        return None
    # Without a break the two boxes are one.
    return _unite(upper, lower, count)


def read_shared_lines_once(page_regions: list[dict]) -> None:
    """Leave each printed line of a page to one box where two boxes of a kind both hold it.

    Only for text read from the PDF, where the same line gives the same text.
    """
    boxes = [
        _Box(region)
        for region in page_regions
        if region
        and region.get("_native_text_used")
        and region.get("native_label") in _GROUPS
        and region.get("bbox_2d")
        and (region.get("content") or "").strip()
    ]
    dropped: set[_Box] = set()
    for k, one in enumerate(boxes):
        for two in boxes[k + 1 :]:
            if one in dropped:
                break
            if two in dropped or one.group != two.group and {one.group, two.group} != _HEADED:
                continue
            # How far they lie over each other, in heights of a letter.
            depth = min(one.overlap(two)) / max(one.letter, two.letter)
            if depth < _MIN_OVERLAP:
                continue
            drop = _settle(one, two, depth >= _MIN_OVERLAP_CUT)
            if drop is not None:
                dropped.add(drop)
                (two if drop is one else one).cover(drop)
    for box in boxes:
        if box.changed:
            box.write()
    if dropped:
        gone = {id(box.region) for box in dropped}
        page_regions[:] = [region for region in page_regions if id(region) not in gone]
