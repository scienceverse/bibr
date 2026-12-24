"""A Word file's opening as the page regions the front-matter tagger reads.

A standard run reads the title, authors, affiliations, abstract and keywords
with the front-matter tagger (:mod:`bibr.front_tagger`). Its input is the
layout regions of a paper's first pages: their text, their place on the page,
the size and weight of their type, and the layout model's label. A Word file
has no laid-out page, but it holds what one is made from: paragraphs with a
style, an alignment and a type size, and page breaks.
:meth:`bibr.input.docx_native.DocxParser.front_regions` reads those, and this
module lays them out as a PDF's regions, so the model and the rules that read
a PDF's front matter read a Word file's too.

A place here is an estimate: a row is as tall as its characters need at their
size, and a page ends at a page break or where its rows fill it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from bibr.extract.front_role_features import FrontRegion
from bibr.paper_contents import CANONICAL_SECTION_ALIASES, CanonicalSection
from bibr.utils.inline_markup import SUP, StyledText
from bibr.utils.text import normalize_text

if TYPE_CHECKING:
    from bibr.front_tagger.assemble import TaggedFrontMatter

# A US Letter page in points, and the part of it inside Word's margins.
_PAGE_WIDTH, _PAGE_HEIGHT = 612.0, 792.0
_LEFT, _TOP, _RIGHT, _BOTTOM = 0.12, 0.09, 0.88, 0.91
# In ems: a character's mean width, a line's height, the gap under a paragraph.
_CHAR_WIDTH, _LINE_HEIGHT, _GAP = 0.5, 1.2, 0.5
# How many pages' worth of rows a page can hold where the file says that it starts
# or ends one (the estimate can be off, and the file's word can be old).
_FILE_SLACK = 2.0
# The characters read of a page: more than a page prints in small type. A manuscript
# typed as one paragraph would keep the tagger busy for minutes.
_PAGE_CHARS = 12_000

# A longer row is text, whatever its style and type.
MAX_HEADING_CHARS = 300
# How much of an abstract tells the row it starts in.
_ABSTRACT_START = 40

_SECTION_NAMES = frozenset(
    alias for aliases in CANONICAL_SECTION_ALIASES.values() for alias in aliases
)
# Less the boxes some journals print beside the abstract.
_ABSTRACT_NAMES = frozenset({*CANONICAL_SECTION_ALIASES[CanonicalSection.ABSTRACT], "öz"}) - {
    "statement of relevance",
    "significance statement",
    "research highlights",
}
_KEYWORDS_NAMES = frozenset(CANONICAL_SECTION_ALIASES[CanonicalSection.KEYWORDS])
# A title page can name what it prints: "Title: Memory in toddlers", "Running head: MEMORY".
_TITLE_LABEL_RE = re.compile(
    r"^(?:(?:full|article|manuscript|paper)\s+)?(?:title|titre|titel|titolo|t[ií]tulo)\s*[:：]\s*",
    re.IGNORECASE,
)
_RUNNING_HEAD_RE = re.compile(r"(?:running|short)\s+(?:head|title)\s*[:：]", re.IGNORECASE)
# What ends a section's name run in before its text: "Abstract: We ...", "Keywords – ...".
_RUN_IN_END_RE = re.compile(r"(?<=[^\W\d_])\s*(?:[:：.\n–—]|-\s)")
_BODY_SECTION_NAMES = frozenset(
    alias
    for section in (
        CanonicalSection.INTRODUCTION,
        CanonicalSection.METHODS,
        CanonicalSection.RESULTS,
        CanonicalSection.DISCUSSION,
    )
    for alias in CANONICAL_SECTION_ALIASES[section]
)


def _names_a_body_section(text: str) -> bool:
    """Whether a paragraph is no more than the name of a section of the body, in
    a language the section aliases know ("Introduction", "2. Metode", "Giriş")."""
    name, run_in = _section_name(text)
    return name in _BODY_SECTION_NAMES and not run_in


def _section_name(text: str) -> tuple[str, str]:
    """What a paragraph prints before a colon, a dash or a line break, spelled as
    the section aliases are, and what follows. A line of a table of contents
    ("Abstract 2") names nothing."""
    name, *run_in = _RUN_IN_END_RE.split(text, maxsplit=1)
    name = name.rstrip()
    return "" if name[-1:].isdigit() else normalize_text(name), "".join(run_in).strip()


# A raised letter that is a mark, alone or first of several ("a", "b,*"), not "th".
_RAISED_MARK_RE = re.compile(r"[a-z](?![^\W\d_])")


@dataclass(slots=True)
class OpeningRow:
    """A paragraph, or a part of one, that becomes a region of its own."""

    label: str = "text"
    align: str | None = None
    # Whether it is set in a style for abstracts, as in a file made by Quarto.
    abstract_style: bool = False
    # Whether all of its text is bold, and the characters it prints in each size.
    bold: bool = True
    sizes: Counter[float] = field(default_factory=Counter)
    # The text, a line break in it as "\n", and the same with its formatting.
    parts: list[str] = field(default_factory=list)
    styled: StyledText = field(default_factory=StyledText)
    # Whether the last text added is the mark of an affiliation.
    marked: bool = False

    def add(self, text: str, *, size: float, bold: bool, style: int = 0) -> None:
        mark = bool(style & SUP and _RAISED_MARK_RE.match(text))
        if (mark and self.parts and self.parts[-1][-1:].islower()) or (
            self.marked and text[:1].isupper()
        ):
            # Set against a name or an address, a mark would read as a letter of it.
            self.parts.append(" ")
            self.styled.add(" ", 0)
        self.marked = mark
        self.parts.append(text)
        self.styled.add(text, style)
        if printed := len("".join(text.split())):
            self.sizes[size] += printed
            self.bold = self.bold and bold

    @property
    def text(self) -> str:
        """The row's lines, less a running head: it is set as the title is, and shortens it."""
        lines = (" ".join(line.split()) for line in "".join(self.parts).split("\n"))
        return "\n".join(line for line in lines if line and not _RUNNING_HEAD_RE.match(line))

    @property
    def size(self) -> float:
        """The type size most of the row is printed in."""
        return self.sizes.most_common(1)[0][0]


class OpeningPages:
    """The first pages of a document, filled row by row.

    ``laid_out`` says the file marks where its pages ended when Word last laid
    it out. Its word goes before the estimate of a page's height, and so does a
    page break: an abstract on a page of its own is not cut by the estimate.
    """

    def __init__(self, count: int, *, laid_out: bool) -> None:
        self._count = count
        self._laid_out = self._by_file = laid_out
        self._pages: list[list[tuple[OpeningRow, float]]] = [[]]
        self._filled = 0.0

    @property
    def full(self) -> bool:
        """Whether the pages asked for have been filled."""
        return len(self._pages) > self._count

    def end_page(self, *, by_file: bool = True) -> None:
        """Start a new page, unless the current one is still empty."""
        if self._pages[-1]:
            self._pages.append([])
            self._filled = 0.0
        self._by_file = self._laid_out or by_file

    def add(self, row: OpeningRow) -> None:
        if not row.text:
            return
        height = _height(row)
        if self._filled + height > (_BOTTOM - _TOP) * (_FILE_SLACK if self._by_file else 1.0):
            self.end_page(by_file=False)
        self._pages[-1].append((row, height))
        self._filled += height

    def regions(self) -> list[FrontRegion]:
        """The rows in reading order, each at its place on its page."""
        _label_title([row for row, _ in self._pages[0]])
        _label_abstracts([[row for row, _ in rows] for rows in self._pages])
        out: list[FrontRegion] = []
        for page, rows in enumerate(self._pages[: self._count]):
            # Rows that need more than a page are set closer together.
            scale = min(1.0, (_BOTTOM - _TOP) / max(sum(height for _, height in rows), 1e-9))
            y, room = _TOP, _PAGE_CHARS
            for index, (row, height) in enumerate(rows):
                text = row.text[:room]
                room -= len(text)
                if not text:
                    break
                x0, x1 = _span(row)
                gap = row.size * _GAP / _PAGE_HEIGHT
                out.append(
                    FrontRegion(
                        page=page,
                        index=index,
                        label=row.label,
                        text=text,
                        x0=x0,
                        y0=y,
                        x1=x1,
                        y1=y + (height - gap) * scale,
                        font_size=row.size,
                        font_bold=row.bold,
                        styled=row.styled.markup(),
                    )
                )
                y += height * scale
        return out


def _label_title(rows: Sequence[OpeningRow]) -> None:
    """Label a first page's title by its type, as the layout model does.

    Few manuscripts use Word's Title style. In the others the title is the first
    row in the largest type, with the rows in the same type right below it (its
    second line, its translation), where that type is larger than the text's.
    """

    def is_heading(row: OpeningRow) -> bool:
        return (
            len(row.text) <= MAX_HEADING_CHARS
            and normalize_text(row.text).rstrip(": ") not in _SECTION_NAMES
        )

    sizes: Counter[float] = Counter()
    for row in rows:
        if row.label == "doc_title":
            return
        sizes.update(row.sizes)
    largest = max((row.size for row in rows if is_heading(row)), default=0.0)
    if not sizes or largest <= sizes.most_common(1)[0][0]:
        return
    titled = False
    for row in rows:
        if row.size == largest and is_heading(row):
            row.label = "doc_title"
            titled = True
        elif titled:
            return


def _label_abstracts(pages: Sequence[Sequence[OpeningRow]]) -> None:
    """Label the text of an abstract, as the layout model does.

    It stands under a heading that names it, or has the name run in, and ends at
    the next heading, at the keywords, with its own style or with the page it
    starts on. Below the first section of the body a "Summary" is the paper's
    conclusion.
    """
    open_heading = False
    for rows in pages:
        in_abstract, in_style = open_heading, False
        for row in rows:
            if _names_a_body_section(row.text):
                return
            name, run_in = _section_name(row.text)
            open_heading = name in _ABSTRACT_NAMES and not run_in
            if name in _ABSTRACT_NAMES:
                in_abstract = True
            elif (
                row.label != "text"
                or name in _KEYWORDS_NAMES
                or (in_style and not row.abstract_style)
            ):
                in_abstract = False
            if in_abstract and not open_heading and row.label == "text":
                row.label, in_style = "abstract", row.abstract_style


def _line_width(row: OpeningRow) -> float:
    """The width the row's longest line needs, as a share of the page's."""
    return max(map(len, row.text.split("\n"))) * row.size * _CHAR_WIDTH / _PAGE_WIDTH


def _height(row: OpeningRow) -> float:
    """The row's height with the gap under it, as a share of the page's."""
    width = _RIGHT - _LEFT
    per_char = row.size * _CHAR_WIDTH / _PAGE_WIDTH
    lines = sum(math.ceil(len(line) * per_char / width) for line in row.text.split("\n"))
    return (lines * _LINE_HEIGHT + _GAP) * row.size / _PAGE_HEIGHT


def _span(row: OpeningRow) -> tuple[float, float]:
    """Where the row starts and ends across the page."""
    width = min(_line_width(row), _RIGHT - _LEFT)
    if row.align == "center":
        return 0.5 - width / 2, 0.5 + width / 2
    if row.align in ("right", "end"):
        return _RIGHT - width, _RIGHT
    return _LEFT, _LEFT + width


def _is_named(abstract: str, regions: Sequence[FrontRegion]) -> bool:
    """Whether an abstract starts in a row that is labelled one, or right below its
    heading (a structured one has the name of its first part there)."""
    below_heading = False
    for region in regions:
        name, run_in = _section_name(region.text)
        if below_heading or region.label == "abstract":
            for printed in (region.text, run_in):
                text = " ".join(printed.split())
                if text and (abstract.startswith(text) or abstract[:_ABSTRACT_START] in text):
                    return True
        below_heading = name in _ABSTRACT_NAMES and not run_in
    return False


def checked_front_matter(
    tagged: TaggedFrontMatter, regions: Sequence[FrontRegion], min_confidence: float | None
) -> TaggedFrontMatter:
    """The tagger's answer, held against the file's paragraphs.

    The name of the title ("Title: ...") is cut off it. What stands below an
    abstract, its keywords or the text of the body, is a paragraph of its own, so
    it is cut off too. And a manuscript prints its abstract under a heading, but
    not every Word file is one: the opening of a letter, a questionnaire or a book
    review can pass for an abstract. Where nothing names it and the tagger's
    confidence is below the bar, there is none.
    """
    read = tagged.title_keywords
    if read is None:
        return tagged
    if read.title:
        read = read.model_copy(update={"title": _TITLE_LABEL_RE.sub("", read.title)})
        tagged = replace(tagged, title_keywords=read)
    if not read.abstract:
        return tagged
    unsure = tagged.confidence.get("abstract", 1.0) < (min_confidence or 0.0)
    if unsure and not _is_named(read.abstract, regions):
        return replace(
            tagged,
            title_keywords=read.model_copy(update={"abstract": None}),
            confidence={k: v for k, v in tagged.confidence.items() if k != "abstract"},
            problems=[*(p for p in tagged.problems if p != "short_abstract"), "no_abstract"],
        )
    abstract, above = read.abstract, None
    for region in regions:
        line = " ".join(region.text.split())
        name = _RUN_IN_END_RE.split(line, maxsplit=1)[0]
        below = above == ("abstract", region.page) and region.label == "text"
        if normalize_text(name) in _KEYWORDS_NAMES or (below and not _names_a_body_section(line)):
            start = abstract.rfind(name)
            rest = abstract[start:].rstrip(" .;,")
            if start > 0 and (line.startswith(rest) or rest.startswith(line[:_ABSTRACT_START])):
                abstract = abstract[:start].rstrip()
        above = (region.label, region.page)
    return replace(tagged, title_keywords=read.model_copy(update={"abstract": abstract}))


__all__ = [
    "MAX_HEADING_CHARS",
    "OpeningPages",
    "OpeningRow",
    "checked_front_matter",
]
