"""Reads the title from the words the tagger marked, as the page prints it.

A manuscript prints its running head above the title, or labels the title ("Title: ...").
The tagger runs both into it. It also leaves out the first words of a title at times, or
keeps the number of a footnote.

Where two things stand in one box, the line break can tell them apart: a line of running
text ends where the next word no longer fits, a label ends before that.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import replace

from bibr.front_tagger.assemble import (
    _CHAPTER_LABEL_RE,
    _FURNITURE_LABELS,
    _RUBRIC_WORD_RE,
    _RUNNING_HEAD_RE,
    Span,
    _cut_spans,
    _field,
    _joined,
    _printed,
    _raised,
    _region_runs,
    _region_start,
)
from bibr.front_tagger.contract import FrontRegion, TaggerInput
from bibr.paper_contents import TITLE_NAME_LABELS, is_exact_front_matter_furniture

_LABEL_RE = re.compile(r"\W*(?P<label>[^:：]{1,40}?)\s?[:：]\s*")
# In the 0..1 page frame: a running head stands at the same height on every page.
_SAME_HEIGHT = 0.02
# A running head shares most of its longer words with the title it shortens.
_MIN_LETTERS = 4
_MIN_SHARED_WORDS = 2
_MIN_SHARED = 0.75
# Fewer words are no title that is worth a second print.
_MIN_TITLE_WORDS = 3
# How many first words of a title the tagger can leave out.
_MAX_LOST_WORDS = 5
# The tagger is surer than this of a label above a title ("Case report").
_SURE = 0.9
# In characters: in a narrower box a line break says nothing.
_MIN_LINE = 25
_OPENING_MARKS_RE = re.compile(r"[(\[{“„‘«\"'¿¡]+")
# "R²" ends in a power, "Response¹" and "2020–2024¹" in the mark of the first footnote.
_MIN_STEM = 3
_CLOSING_MARKS = ("?", "!", ".", "”", "’")


def as_printed(
    inp: TaggerInput, tags: Sequence[str], conf: Sequence[float], group: list[Span]
) -> list[Span]:
    """The title's spans without what stands around it, and with the words that are missing."""
    group = _without_line_boxed_twice(inp, _without_running_head(inp, group))
    group = _without_label(inp, _printed_once(inp, group))
    return _without_footnote_mark(inp, _with_first_words(inp, tags, conf, group))


def _without_running_head(inp: TaggerInput, group: list[Span]) -> list[Span]:
    words = _words(group)
    runs = _region_runs(inp, words)
    if len(runs) > 1 and _is_running_head(inp, runs[0], words[len(runs[0]) :]):
        return _cut_spans(group, inp, len(inp.words), start=runs[1][0])
    # In one box with the title: "RIVERS AND REEDS" over "Rivers and Reeds of the Plain".
    head = " ".join(itertools.takewhile(str.isupper, _region(inp, words).text.splitlines()))
    rest = _behind(inp, words, head, _region_start(inp, words[0]))
    if not head or not rest or head.rstrip().endswith((":", "：")):
        return group
    short, title = _long_words(head), _long_words(_printed(inp, rest))
    if short[:1] != title[:1] or not _shares_words(short, title):
        return group
    return _cut_spans(group, inp, len(inp.words), start=rest[0])


def _is_running_head(inp: TaggerInput, first: list[int], rest: list[int]) -> bool:
    """Whether the first box of the title is a running head.

    It says so ("Running head: RIVERS AND / REEDS", over more than one line), or the layout
    model does, and it shortens the title or comes back on another page at the same height.
    """
    region = _region(inp, first)
    if _region(inp, rest).label in _FURNITURE_LABELS:
        return False
    text, title = _printed(inp, first), _printed(inp, rest)
    label = _RUNNING_HEAD_RE.match(region.text)
    if label and text.isupper() and not title.isupper():
        lines = _lines(region)
        is_whole = _compact(region.text[label.end() :]).lstrip(":：") == _compact(text)
        return is_whole and not any(_breaks_early(lines, n) for n in range(len(lines) - 1))
    if region.label not in _FURNITURE_LABELS or text.endswith((":", "：")):
        return False
    name = _names(region.text)
    return _shares_words(_long_words(text), _long_words(title)) or any(
        other.label in _FURNITURE_LABELS
        and other.page != region.page
        and abs(other.y0 - region.y0) < _SAME_HEIGHT
        and name
        and _names(other.text) == name
        for other in inp.regions
    )


def _without_line_boxed_twice(inp: TaggerInput, group: list[Span]) -> list[Span]:
    """The title without its last line, where a box of its own inside the title's repeats it."""
    runs = _region_runs(inp, _words(group))
    if len(runs) < 2:
        return group
    title, line = _region(inp, runs[-2]), _region(inp, runs[-1])
    words, last = _split(_printed(inp, runs[-2])), _split(_printed(inp, runs[-1]))
    inside = title.page == line.page and title.y0 < (line.y0 + line.y1) / 2 < title.y1
    if not inside or not last or len(last) >= len(words) or words[-len(last) :] != last:
        return group
    return _cut_spans(group, inp, runs[-1][0])


def _printed_once(inp: TaggerInput, group: list[Span]) -> list[Span]:
    """The title from its own box, where a citation or a cover line above prints it as well.

    Of two boxes that are both a title, the first one can hold the subtitle.
    """
    words = _words(group)
    runs = _region_runs(inp, words)
    if len(runs) < 2:
        return group
    behind = words[len(runs[0]) :]
    region = _region(inp, behind)
    above, title = (_unlabelled(_printed(inp, part)) for part in (runs[0], behind))
    first, own = _split(above), _split(title)
    if (
        region.label != "doc_title"
        or _RUNNING_HEAD_RE.match(region.text)
        or len(own) < _MIN_TITLE_WORDS
        or not any(first[n : n + len(own)] == own for n in range(len(first)))
    ):
        return group
    more = above[len(title) :] if above.casefold().startswith(title.casefold()) else ""
    if _region(inp, words).label == "doc_title" and _split(more) and not more.isupper():
        return _cut_spans(group, inp, behind[0])
    return _cut_spans(group, inp, len(inp.words), start=behind[0])


def _without_label(inp: TaggerInput, group: list[Span]) -> list[Span]:
    words = _words(group)
    text = _printed(inp, words)
    label = text[: len(text) - len(_unlabelled(text))]
    rest = _behind(inp, words, label, words[0])
    return _cut_spans(group, inp, len(inp.words), start=rest[0]) if label and rest else group


def _with_first_words(
    inp: TaggerInput, tags: Sequence[str], conf: Sequence[float], group: list[Span]
) -> list[Span]:
    """The title with the first words of its box, where the tagger marked only the rest.

    It takes them for page furniture then, without being sure of it.
    """
    first = group[0].words[0]
    head = range(_region_start(inp, first), first)
    region = _region(inp, [first])
    if (
        not head
        or region.label != "doc_title"
        or any(_field(tags[i]) not in (None, "FURNITURE") or conf[i] > _SURE for i in head)
    ):
        return group
    text, title = _printed(inp, head), _joined(group)
    if not _OPENING_MARKS_RE.fullmatch(text) and (
        not 0 < len(_split(text)) <= _MAX_LOST_WORDS
        or not text[-1].isalnum()
        or (text.isupper() and not title.isupper())
        or _is_line_of_its_own(text, region)
        or _is_label(text)
        or _shares_words(_long_words(text), _long_words(title))
    ):
        return group
    words = tuple(head) + group[0].words
    unsure = min(group[0].confidence, *(conf[i] for i in head))
    joined = replace(group[0], words=words, text=_printed(inp, words), confidence=unsure)
    return [joined, *group[1:]]


def _is_label(text: str) -> bool:
    return bool(
        _RUBRIC_WORD_RE.search(text)
        or _RUNNING_HEAD_RE.match(text)
        or _CHAPTER_LABEL_RE.fullmatch(text)
        or text.casefold() in TITLE_NAME_LABELS
        or is_exact_front_matter_furniture(text)
    )


def _is_line_of_its_own(text: str, region: FrontRegion) -> bool:
    """Whether ``text``, which opens the box, ends with a line that had room for more."""
    lines = _lines(region)
    left = len(_compact(text))
    for n, line in enumerate(lines[:-1]):
        left -= len(_compact(line))
        if left <= 0:
            is_narrow = max(len(line) for line in lines) < _MIN_LINE
            return left == 0 and (is_narrow or _breaks_early(lines, n))
    return False


def _without_footnote_mark(inp: TaggerInput, group: list[Span]) -> list[Span]:
    """The title without the raised "1" of a footnote at its end ("..., 2020–2024¹")."""
    last = group[-1].words[-1]
    word, text = inp.words[last], group[-1].text
    before = word.text[:-1]
    if not before and last > group[0].words[0]:
        before = inp.words[last - 1].text
    is_mark = word.text[-1:] in ("1", "¹") and _raised(inp, last)[-1]
    has_stem = len(before) >= _MIN_STEM or before in _CLOSING_MARKS
    if not is_mark or not has_stem or not text.endswith(word.text):
        return group
    return [*group[:-1], replace(group[-1], text=text[:-1].rstrip())]


def _words(group: list[Span]) -> list[int]:
    return [i for span in group for i in span.words]


def _region(inp: TaggerInput, words: Sequence[int]) -> FrontRegion:
    return inp.regions[inp.words[words[0]].region]


def _behind(inp: TaggerInput, words: Sequence[int], head: str, start: int) -> list[int]:
    """The words that stand behind ``head``, the text from word ``start`` on."""
    left = len(_compact(head))
    at = inp.words[start].start
    for n, i in enumerate(words):
        left -= len(_compact(inp.text[at : inp.words[i].start]))
        at = inp.words[i].start
        if left <= 0:
            return list(words[n:])
    return []


def _lines(region: FrontRegion) -> list[str]:
    return [line for line in (" ".join(line.split()) for line in region.text.splitlines()) if line]


def _breaks_early(lines: Sequence[str], n: int) -> bool:
    """Whether line ``n`` ends although the first word of the next one would have fitted in."""
    room = max(len(line) for line in lines) - len(lines[n])
    return len(lines[n + 1].split()[0]) + 1 <= room


def _unlabelled(text: str) -> str:
    """The text without a label that only says that a title follows ("Title: ...")."""
    label = _LABEL_RE.match(text)
    is_name = label and " ".join(label["label"].casefold().split()) in TITLE_NAME_LABELS
    return text[label.end() :] if label and is_name else text


def _compact(text: str) -> str:
    return "".join(text.split())


def _split(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


def _names(text: str) -> list[str]:
    """The words in small letters, without marks and numbers."""
    return [word for word in _split(text) if not word.isdigit()]


def _long_words(text: str) -> list[str]:
    return [word for word in _names(text) if len(word) >= _MIN_LETTERS]


def _shares_words(head: list[str], title: list[str]) -> bool:
    shared = sum(word in title for word in head)
    return shared >= _MIN_SHARED_WORDS and shared >= _MIN_SHARED * len(head)
