"""Chooses which of the runs the tagger marked is the abstract, or none of them.

The tagger marks what reads like an abstract. In front of the real one that can be a
summary box, a notice or a note about the authors, and in a letter or an editorial,
which print none, it is the opening of the text. A heading "Abstract" settles the
question. Without one, what stands around the words tells: an abstract follows the title
and the names or has a page of its own, and it is set apart from the text below it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from bibr.front_tagger.assemble import (
    _ABSTRACT_HEADING_RE,
    _ABSTRACT_LABEL_RE,
    _FURNITURE_LABELS,
    _FURTHER_ABSTRACT_WORDS,
    _KEYWORDS_LINE_RE,
    _PART_LABEL_RE,
    _PART_LABELS,
    _field,
    _opens_companion,
    _printed,
)
from bibr.front_tagger.contract import FrontRegion, TaggerInput

# One of the rarer headings, alone or in front of the text ("Öz", "Tóm tắt: ...").
_FURTHER_LABEL_RE = re.compile(
    rf"\W*(?:{'|'.join(sorted(_FURTHER_ABSTRACT_WORDS))}|executive\s+summary|pr[ée]cis|synopsis|"
    r"(?:structured|extended|short)\s+abstract)\s*(?:[.:：–—】]|$)",
    re.IGNORECASE,
)
# What the words for an abstract begin with.
_INITIALS = "arsz"
# Nothing else, also with the number of its line.
_ABSTRACT_RE = re.compile(r"[\W\d]*abstract[\W\d]*", re.IGNORECASE)
# More words than an abstract without a heading has.
_MAX_WORDS = 450
# More runs than a paper has: three were the most in 1,383 papers.
_MAX_RUNS = 20
# A box with fewer words is a line, not a paragraph, and with more than twice as many it is more
# than one line.
_MIN_PROSE_WORDS = 12
_MORE_THAN_A_LINE = 25
# As many words in long paragraphs are the text of a paper. The notes in front of an abstract
# without a heading had none so long.
_MIN_TEXT_WORDS = 300
_LONG_PARAGRAPH_WORDS = 40
# In the 0..1 page frame: how exactly the boxes of one column are aligned.
_SAME_EDGE = 0.006
_SAME_WIDTH = 0.02
_MUCH_NARROWER = 0.6
_LARGE_INITIAL = 0.1
_SAME_SIZE = 0.05
_INTRODUCTION_RE = re.compile(
    r"[\W\d]*(?:i\W+)?(?:introduction|introducci[óo]n|introdu[çc][ãa]o|introduzione|"
    r"einleitung|einf[üu]hrung|inleiding|wstęp|giriş|kirish|введение|вступ)\W*",
    re.IGNORECASE,
)
# "Background. ...", "Objective: ..."
_LABELLED_RE = re.compile(rf"\W*(?:{_PART_LABELS})\s*[.:–—]", re.IGNORECASE)
_SALUTATION_RE = re.compile(
    r"\W*(?:dear\s+(?:sirs?|editors?|madam)|to\s+the\s+editors?|sirs?|editors?)\s*(?:[,:.;—–-]|$)",
    re.IGNORECASE,
)
_LETTER_RE = re.compile(
    r"\W*(?:(?:we|i)\s+(?:have\s+)?(?:\w+ly\s+)?read\b|we\s+thank\b|we\s+(?:are\s+)?writ|"
    r"we\s+(?:\w+ly\s+)?appreciate)",
    re.IGNORECASE,
)
# An editorial opens like this, and the abstract of one as well.
_ISSUE_RE = re.compile(
    r"\W*in\s+(?:(?:this|the\s+(?:current|present))\s+issue|the\s+accompanying\s+article\s+by)\b",
    re.IGNORECASE,
)
# What a journal prints above a letter or an editorial: "Commentary", "Open Access Editorial",
# "Virology | Commentary", "TYPE General Commentary PUBLISHED 4 July 2031". These seldom have an
# abstract without a heading; "Research letters", "Perspective" and "Comment" often do.
_KIND_RE = re.compile(
    r"(?:[^|]{0,80}\|)*[^\w|]*(?:(?:open\s+access|article|type|clinical|general|guest|"
    r"invited|mini|short|overview)[^\w|]*)*(?:editorials?(?:\s+comment(?:ary)?)?|commentar(?:y|ies)|"
    r"letters?\s+to\s+(?:the\s+)?editors?)\W*"
    r"(?:open\s+access\W*|response\W*|published\b[^|]{0,120}|\|[^|]{0,80})?",
    re.IGNORECASE,
)
# A line that names the article the paper comments on, and not the page of a comment on it.
_ABOUT_RE = re.compile(
    r"\W*(?:(?:editorial|comment(?:ary)?)\s+on\b(?!\s+pp?(?:ages?)?\b)|"
    r"see\s+(?:the\s+)?(?:\w+\s+)?articles?\b)",
    re.IGNORECASE,
)
# The middle of a sentence, and no name such as "mRNA" or "p53".
_SMALL_START_RE = re.compile(r"[a-z]{2,}(?![\w-]*[A-Z\d])")
# Notes of a title page, which can stand right above the abstract, and of the end of a paper.
_TITLE_PAGE_NOTE = (
    r"(?:word\s+counts?\b|this\s+is\s+an?\s+(?:\w+\s+)?(?:pre-?print|manuscript|draft)\b|"
    r"this\s+(?:pre-?print|manuscript|draft)\s+(?:is|has|was)\s+(?:\w+\s+){0,4}?"
    r"(?:pre-?print|draft|under\s+review|submitted|accepted|peer[- ]review)|"
    r"dies\s+ist\s+eine?\s+(?:\w+\s+)?(?:pre-?print|manuskript|entwurf)|"
    r"(?:ceci\s+est|est[ea]\s+(?:es|é))\s+u(?:ne?|na|ma?)\s+(?:\w+\s+)?(?:pre-?print|manus[ck]rit)|"
    r"(?:research\s+)?highlights\b)"
)
_TITLE_PAGE_NOTE_RE = re.compile(rf"\W*{_TITLE_PAGE_NOTE}", re.IGNORECASE)
_NOTE_RE = re.compile(
    rf"\W*(?:{_TITLE_PAGE_NOTE}|(?:acknowledge?ments?|funding|disclosures?|"
    r"conceptuali[sz]ation|correspondence|(?:conflicts?|declarations?)\s+of\s+(?:competing\s+)?interests?|"
    r"competing\s+interests?|data(?:\s+and\s+\w+)?\s+availability(?:\s+statement)?|"
    r"authors?[’']?\s+(?:contributions?|notes?)|ethics?)\s*[:.–—]|"
    r"ethic\w*(?:\s+[\w,]+){1,5}\s*:)",
    re.IGNORECASE,
)
_LIST_ITEM_RE = re.compile(r"\s*[-–•▪●*]\s")
# The statement every notice about continuing education opens with.
_NOTICE_RE = re.compile(r"\W*in\s+support\s+of\s+improving\s+patient\s+care\b", re.IGNORECASE)


def in_order(inp: TaggerInput, tags: Sequence[str], runs: list[list[int]]) -> list[list[int]]:
    """The runs that can be the abstract, the likeliest first.

    The run under the heading "Abstract" comes before others without a heading. A run inside a
    running head and a summary box come last. The notice about continuing education, which can
    fill the first page, is taken off the run it opens, and so is a note of the title page. When
    the tagger left stray words all over a long list of authors, the longest runs are looked at.
    """
    if len(runs) > _MAX_RUNS:
        longest = sorted(range(len(runs)), key=lambda n: len(runs[n]))[-_MAX_RUNS:]
        runs = [runs[n] for n in sorted(longest)]
    runs = [
        _without_note(inp, run)
        for run in (_without_notice(inp, _before_text(inp, tags, run)) for run in runs)
        if run
    ]
    headed = next((n for n, run in enumerate(runs) if has_heading(inp, run)), None)
    if headed and _goes_first(inp, runs[headed], runs[:headed]):
        runs.insert(0, runs.pop(headed))
    return sorted(
        runs,
        key=lambda run: (
            _region(inp, run).label in _FURNITURE_LABELS
            or _opens_companion(_region(inp, run).text.lstrip(), True)
        ),
    )


def _goes_first(inp: TaggerInput, headed: Sequence[int], before: Sequence[Sequence[int]]) -> bool:
    """Whether a run under the heading "Abstract" is read before those above it.

    Those have no heading that is known. One that is told to be in another language is the
    abstract all the same, the version printed first. And the heading can be the next paper's.
    """
    from bibr.extract.front_matter import _dominant_script, language_from_title

    above = _above(inp, headed)
    if above is None or not _ABSTRACT_RE.fullmatch("".join(inp.regions[above].text.split())):
        return False
    for read in (_dominant_script, language_from_title):
        told = read(_printed(inp, headed))
        if told and any(read(_printed(inp, run)) not in (None, told) for run in before):
            return False
    start = inp.words[before[0][0]].region
    own = [region.text for region in inp.regions[:start] if region.label == "doc_title"]
    return not own or all(
        any(_repeats(region.text, title) for title in own)
        for region in inp.regions[start:above]
        if region.label == "doc_title"
    )


def names_abstract(heading: str) -> bool:
    """Whether a heading is that of an abstract, also when it is set "A B S T R A C T".

    A journal can print the first letter as an ornament that is no part of the heading:
    the "R" of "Résumé" in a circle, beside "ésumé".
    """
    closed = "".join(heading.split())
    return bool(
        _opens_with_label(heading)
        or _FURTHER_LABEL_RE.fullmatch(heading.strip())
        or _ABSTRACT_HEADING_RE.match(closed)
        or _ABSTRACT_RE.fullmatch(closed)
        or any(_ABSTRACT_HEADING_RE.match(initial + closed) for initial in _INITIALS)
    )


def _opens_with_label(text: str) -> bool:
    """Whether the text opens with "Abstract" as a label.

    "Abstract thinking in herons" and "Abstract word count: 248" only open with the word.
    """
    label = _ABSTRACT_LABEL_RE.match(text)
    return label is not None and (
        bool(label["mark"]) or label[0].isupper() or not text[label.end() :][:1].islower()
    )


def has_heading(inp: TaggerInput, words: Sequence[int]) -> bool:
    """Whether a heading "Abstract" stands over the words, or opens them."""
    first = inp.words[words[0]].region
    text = inp.regions[first].text
    return bool(_opens_with_label(text) or _FURTHER_LABEL_RE.match(text)) or any(
        names_abstract(inp.regions[k].text) for k in _printed_boxes(inp, range(first - 1, -1, -1))
    )


def comes_too_late(
    later: TaggerInput, inp: TaggerInput, tags: Sequence[str], title: str | None
) -> bool:
    """Whether the pages of ``later`` can hold no abstract, as the text began before them.

    ``inp``, ``tags`` and ``title`` are what was read on the first pages. Long lists of names
    and addresses are no text. An abstract that has a heading can follow long notes, and one
    under the title a cover.
    """
    start = later.regions[0].page
    fields = _fields(inp, tags)
    paragraphs = [
        len(region.text.split())
        for k, region in enumerate(inp.regions)
        if region.page < start
        and region.label in ("text", "abstract")
        and not fields.get(k, set()) & {"GIVEN", "FAMILY", "AFFILIATION"}
    ]
    if sum(n for n in paragraphs if n >= _LONG_PARAGRAPH_WORDS) < _MIN_TEXT_WORDS:
        return False
    return not any(
        names_abstract(text) or _FURTHER_LABEL_RE.match(text) or _repeats(text, title)
        for text in (
            later.regions[k].text for k in _printed_boxes(later, range(len(later.regions)))
        )
    )


def _repeats(text: str, title: str | None) -> bool:
    """Whether a box prints the title again, with a subtitle or a mark, or without them."""
    one, two = (" ".join(re.findall(r"\w+", part.casefold())) for part in (text, title or ""))
    long_enough = min(len(one.split()), len(two.split())) > 2
    return long_enough and (one.startswith(two) or two.startswith(one))


def belongs_elsewhere(inp: TaggerInput, tags: Sequence[str], words: Sequence[int]) -> bool:
    """Whether the words are another part of the paper: a note, or the text of a section.

    On a later page than the title's, an abstract that has no heading stands right under
    the title, the names or an address or has the page to itself, or it opens with the
    label of its first part. A notice can fill the title's page and push it to the next one.
    """
    region = _region(inp, words)
    text = _printed(inp, words)
    if _NOTE_RE.match(text):
        return True
    above = _above(inp, words)
    fields = None if above is None else _fields(inp, tags).get(above)
    if above is not None and inp.regions[above].label == "paragraph_title" and not fields:
        return not _PART_LABEL_RE.fullmatch(inp.regions[above].text.strip())
    title = _first_box(inp, tags, "TITLE")
    # The first page has the title when the tagger did not find it.
    title_page = 0 if title is None else inp.regions[title].page
    if (
        region.page == title_page
        or _LABELLED_RE.match(text)
        or _has_the_page_to_itself(inp, words)
        or any(_NOTICE_RE.match(other.text) for other in inp.regions)
    ):
        return False
    return above is None or inp.regions[above].page != region.page or not fields


def _has_the_page_to_itself(inp: TaggerInput, words: Sequence[int]) -> bool:
    """Whether nothing but lines and keywords stands on the page beside the words."""
    own = {inp.words[i].region for i in words}
    page = _region(inp, words).page
    return not any(
        inp.regions[k].page == page
        and len(inp.regions[k].text.split()) >= _MIN_PROSE_WORDS
        and not _KEYWORDS_LINE_RE.match(inp.regions[k].text)
        for k in _printed_boxes(inp, range(len(inp.regions)))
        if k not in own
    )


def opens_the_text(inp: TaggerInput, tags: Sequence[str], words: Sequence[int]) -> bool:
    """Whether the words are the opening of a paper that prints no abstract."""
    text = _printed(inp, words)
    openings = [text]
    if not _PART_LABEL_RE.match(text):
        if len(text.split()) > _MAX_WORDS or _is_an_editorial(inp, tags, words):
            return True
        # The tagger can leave out the first words of a box.
        openings.append(_region(inp, words).text)
    return (
        any(p.match(t) for p in (_SALUTATION_RE, _LETTER_RE, _ABOUT_RE) for t in openings)
        or (any(map(_ISSUE_RE.match, openings)) and _is_in_a_column(inp, tags, words))
        or _opens_mid_sentence(inp, tags, words)
        or _follows_a_letter_head(inp, tags, words)
        or _stands_in_the_text(inp, tags, words)
    )


def _is_an_editorial(inp: TaggerInput, tags: Sequence[str], words: Sequence[int]) -> bool:
    """Whether the words open the text of what is called an editorial or a letter.

    That stands above the names. Below them, it is a link to another paper. A commentary can
    have an abstract: it stands above "Introduction", is bold where the text is not, or fills a
    box of another width than the text.
    """
    first, last = (inp.words[i].region for i in (words[0], words[-1]))
    head = _first_box(inp, tags, "TITLE"), _first_box(inp, tags, "GIVEN", "FAMILY")
    end = max((k for k in head if k is not None and k < first), default=first)
    text = _text_below(inp, tags, words)
    return (
        any(_KIND_RE.fullmatch(region.text.strip()) for region in inp.regions[: end + 1])
        and not _stands_above_introduction(inp, words)
        and _is_in_a_column(inp, tags, words)
        and not (text is not None and inp.regions[last].font_bold and not text.font_bold)
    )


def _is_in_a_column(inp: TaggerInput, tags: Sequence[str], words: Sequence[int]) -> bool:
    """Whether the words are as wide as the text below them, or end their page without keywords."""
    text = _text_below(inp, tags, words)
    if text is None:
        return not _stands_above_keywords(inp, tags, words)
    own = {inp.words[i].region for i in words}
    return any(_is_as_wide(inp.regions[k], text) for k in own)


def _stands_above_keywords(inp: TaggerInput, tags: Sequence[str], words: Sequence[int]) -> bool:
    last = inp.words[words[-1]].region
    return any(
        inp.regions[k].page == inp.regions[last].page
        and "KEYWORD" in _fields(inp, tags).get(k, set())
        for k in _printed_boxes(inp, range(last + 1, len(inp.regions)))[:1]
    )


def _text_below(inp: TaggerInput, tags: Sequence[str], words: Sequence[int]) -> FrontRegion | None:
    """The first paragraph below the words on their page that the tagger did not mark."""
    last = inp.words[words[-1]].region
    return next(
        (
            inp.regions[k]
            for k, length in _unread_text(inp, tags).items()
            if k > last
            and inp.regions[k].page == inp.regions[last].page
            and length >= _MORE_THAN_A_LINE
        ),
        None,
    )


def _unread_text(inp: TaggerInput, tags: Sequence[str]) -> dict[int, int]:
    """The boxes of text in which the tagger read nothing, with the number of their words."""
    fields = _fields(inp, tags)
    return {
        k: len(region.text.split())
        for k, region in enumerate(inp.regions)
        if k not in fields and region.label in ("text", "abstract")
    }


def _is_as_wide(one: FrontRegion, other: FrontRegion) -> bool:
    return abs((one.x1 - one.x0) - (other.x1 - other.x0)) < _SAME_WIDTH


def _opens_mid_sentence(inp: TaggerInput, tags: Sequence[str], words: Sequence[int]) -> bool:
    """Whether the words open in the middle of a sentence.

    Right under the names, an abstract can open with a small letter ("von Willebrand
    factor").
    """
    return bool(_SMALL_START_RE.match(inp.words[words[0]].text)) and (
        _above(inp, words) not in _fields(inp, tags)
    )


def _follows_a_letter_head(inp: TaggerInput, tags: Sequence[str], words: Sequence[int]) -> bool:
    """Whether "To the Editor" stands above the words, or a line such as "Comment on Vale et al.".

    Such a line can be the title too, of a comment that has an abstract.
    """
    fields = _fields(inp, tags)
    boxes = [
        inp.regions[k].text
        for k in _printed_boxes(inp, range(inp.words[words[0]].region - 1, -1, -1))
        if "TITLE" not in fields.get(k, ())
    ]
    return any(_ABOUT_RE.match(text) for text in boxes) or bool(
        boxes and _SALUTATION_RE.match(boxes[0])
    )


def _stands_in_the_text(inp: TaggerInput, tags: Sequence[str], words: Sequence[int]) -> bool:
    """Whether the words stand under "Introduction", or the text goes on around them.

    An abstract is set apart from the text: in another print, or in a narrower box.
    What the tagger marked as well, such as the keywords or a version in another language,
    is no text, and neither is what stands above the heading "Introduction".
    """
    last = inp.words[words[-1]].region
    above = _above(inp, words)
    below = _printed_boxes(inp, range(last + 1, len(inp.regions)))
    if above is not None and _is_introduction(inp.regions[above]):
        return True
    if _stands_above_introduction(inp, words):
        return False
    fields = _fields(inp, tags)
    return any(
        k is not None and k not in fields and _is_same_print(inp.regions[k], inp.regions[beside])
        for k, beside in ((above, inp.words[words[0]].region), (next(iter(below), None), last))
    )


def _region(inp: TaggerInput, words: Sequence[int]) -> FrontRegion:
    return inp.regions[inp.words[words[0]].region]


def _printed_boxes(inp: TaggerInput, regions: Iterable[int]) -> list[int]:
    """The regions that hold text, without the running heads."""
    return [
        k
        for k in regions
        if inp.regions[k].label not in _FURNITURE_LABELS and inp.regions[k].text.strip()
    ]


def _above(inp: TaggerInput, words: Sequence[int]) -> int | None:
    first = inp.words[words[0]].region
    return next(iter(_printed_boxes(inp, range(first - 1, -1, -1))), None)


def _is_introduction(region: FrontRegion) -> bool:
    return bool(_INTRODUCTION_RE.fullmatch(region.text.strip()))


def _stands_above_introduction(inp: TaggerInput, words: Sequence[int]) -> bool:
    last = inp.words[words[-1]].region
    below = _printed_boxes(inp, range(last + 1, len(inp.regions)))
    return any(_is_introduction(inp.regions[k]) for k in below)


def _before_text(inp: TaggerInput, tags: Sequence[str], words: list[int]) -> list[int]:
    """``words`` up to where the text begins between them.

    It has a heading ("Introduction", "Commentary"), is a long text that the tagger left out, or
    stands in narrow columns below a wide box. Under a heading of its own, an abstract can have a
    long part that the tagger missed, and can get narrow beside a picture.
    """
    headed = has_heading(inp, words)
    text = None if headed else _text_below(inp, tags, words)
    unread = {} if headed else _unread_text(inp, tags)
    top = _region(inp, words)
    for n in range(1, len(words)):
        before, k = inp.words[words[n - 1]].region, inp.words[words[n]].region
        if before == k:
            continue
        box, between = inp.regions[k], range(before + 1, k)
        if (
            any(
                _is_introduction(inp.regions[j]) or _KIND_RE.fullmatch(inp.regions[j].text.strip())
                for j in _printed_boxes(inp, between)
            )
            or sum(unread.get(j, 0) for j in between) >= _MIN_TEXT_WORDS
            or (
                text is not None
                and box.page == top.page
                and _is_as_wide(box, text)
                and box.x1 - box.x0 < _MUCH_NARROWER * (top.x1 - top.x0)
                and len(box.text.split()) >= _MORE_THAN_A_LINE
            )
        ):
            return words[:n]
    return words


def _without_notice(inp: TaggerInput, words: list[int]) -> list[int]:
    if not _NOTICE_RE.match(_region(inp, words).text):
        return words
    page = _region(inp, words).page
    return [i for i in words if inp.regions[inp.words[i].region].page > page]


def _without_note(inp: TaggerInput, words: list[int]) -> list[int]:
    """``words`` from the first box behind a note of the title page and a list of highlights.

    A run of nothing but notes stays as it is, and is told to be no abstract later.
    """
    boxes = list(dict.fromkeys(inp.words[i].region for i in words))
    if not _TITLE_PAGE_NOTE_RE.match(inp.regions[boxes[0]].text):
        return words
    start = next(
        (
            k
            for k in boxes
            if not _TITLE_PAGE_NOTE_RE.match(inp.regions[k].text)
            and not _LIST_ITEM_RE.match(inp.regions[k].text)
        ),
        boxes[0],
    )
    return [i for i in words if inp.words[i].region >= start]


def _fields(inp: TaggerInput, tags: Sequence[str]) -> dict[int, set[str]]:
    """What the tagger read in each box, without the boxes it read nothing in."""
    read: dict[int, set[str]] = {}
    for word, tag in zip(inp.words, tags, strict=True):
        if name := _field(tag):
            read.setdefault(word.region, set()).add(name)
    return read


def _first_box(inp: TaggerInput, tags: Sequence[str], *names: str) -> int | None:
    """The first box in which the tagger read one of the fields."""
    tagged = zip(inp.words, tags, strict=True)
    return next((word.region for word, tag in tagged if _field(tag) in names), None)


def _is_same_print(one: FrontRegion, other: FrontRegion) -> bool:
    """Whether two boxes of a page end at the same edge and have the same print.

    A page read by OCR gives no size, and then the print is not known. The first box of a text
    can be narrower by a large initial.
    """
    return (
        one.page == other.page
        and abs(one.x1 - other.x1) < _SAME_EDGE
        and abs(one.x0 - other.x0) < _LARGE_INITIAL
        and one.font_size is not None
        and other.font_size is not None
        and abs(one.font_size - other.font_size) < _SAME_SIZE
        and one.font_bold == other.font_bold
    )
