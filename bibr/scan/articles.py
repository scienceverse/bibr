"""Article boundaries on scanned pages, and at both ends of a born-digital PDF.

A scanned journal issue is cut into papers at page boundaries, so the first
page of a paper often opens with the end of the previous article (its last
paragraphs, its references, a float) and the last page often closes with the
start of the next one (its title, byline and first paragraphs). Without a
split those regions are parsed as the paper's own, and the neighbours'
references leak into the reference list (issue #146).

The split reads only the layout labels and the OCR text, in reading order:

1. The paper's own title is the first ``doc_title`` on the first two scanned
   pages that have text.
2. A later ``doc_title`` starts the next article only when the paper's own
   references were already printed before it (a ``reference`` region or a
   references heading), it sits on a scanned page, and it is not itself a
   references, appendix or supplement heading. Everything from it on is the
   next article's.
3. What precedes the paper's title is the previous article's tail when it
   holds that article's references; then its body regions are dropped. On the
   title's own page, floats and captions printed above the title are dropped
   whether or not it does, as they belong to the previous article.

Page furniture (headers, footers, page numbers, margin text) is always kept:
the downstream furniture logic already handles it and the running head can
carry the journal name and DOI.

:func:`split_digital_pages` reads born-digital PDFs. It looks at the first and the
last page only and wants more proof.
"""

from __future__ import annotations

import dataclasses
import re
import unicodedata
from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from bibr.ocr.types import OcrRegionResult
from bibr.scan.page_kind import PageKind

# Never dropped: page furniture.
_FURNITURE_LABELS = frozenset(
    {"header", "footer", "number", "aside_text", "header_image", "footer_image", "seal"}
)
# Floats and captions, dropped above the paper's title on its own page.
_FLOAT_LABELS = frozenset({"image", "chart", "table", "figure_title", "algorithm"})
# A picture and what is printed right under it.
_PICTURE_LABELS = _FLOAT_LABELS | {"vision_footnote"}
_REFERENCE_LABELS = frozenset({"reference", "reference_content"})
_HEADING_LABELS = frozenset({"paragraph_title", "doc_title"})

# How many leading pages with text the paper's own title is looked for on: a
# repository cover sheet or the previous article's tail can fill the first.
_TITLE_SEARCH_PAGES = 2
# A doc_title shorter than this (letters and digits) is not trusted as the
# start of another article: OCR fragments and section numbers.
_MIN_TITLE_CHARS = 8
# The tail before the title is dropped only when it holds at least this many
# reference regions, or a references heading.
_MIN_TAIL_REFERENCE_REGIONS = 1
# A born-digital page has to hold more of them: a single one above the title can be
# the "Cite this article as".
_MIN_DIGITAL_TAIL_REFERENCES = 2
# The line below the authors that makes a plain heading over them the title of an article.
_AFFILIATIONS_RE = re.compile(r"\s*authors?['’]? affiliations?\s*:", re.IGNORECASE)
# What journals print in the space a short article leaves: folded titles (see _fold).
_FILLER_RE = re.compile(r"\betymologia\b|^(?:eid podcast|the public health image library)\b")
# What stands between the names in a line of authors, raised numbers and signs too.
_NAME_BREAK_RE = re.compile(r"[,;&·•|/\d*∗†‡§¶]+|\band\b", re.IGNORECASE)
_NAME_PARTICLES = frozenset(
    {"al", "bin", "da", "das", "de", "del", "della", "den", "der", "di", "do", "dos", "du"}
    | {"el", "ibn", "la", "le", "ten", "ter", "van", "von", "y"}
)
# Signs and words of a sentence or a heading, also of one in capital letters.
_NO_AUTHORS_RE = re.compile(
    r"[:?!()]|[^\W\d_]{4,}\.|\b(?:by|for|from|in|of|on|the|to|with)\b", re.IGNORECASE
)
# The first entry of a numbered reference list.
_FIRST_ENTRY_RE = re.compile(r"\s*[\[(]?1\b")
# A float counts as above the title when its bottom edge is no lower than the
# title's top edge plus this slack (0..1000 page units).
_ABOVE_SLACK = 5.0


def _fold(text: str) -> str:
    """Lowercase letters without accents, with runs of other characters as one space."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    letters = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[\W\d_]+", " ", letters).strip()


# Reference-list headings, folded (see _fold). Non-Latin entries keep their script.
_REFERENCE_HEADINGS = frozenset(
    {
        "references",
        "reference",
        "references and notes",
        "notes and references",
        "literature cited",
        "literature",
        "works cited",
        "cited literature",
        "bibliography",
        "bibliographie",
        "bibliografia",
        "referencias",
        "referencias bibliograficas",
        "references bibliographiques",
        "referenzen",
        "literatur",
        "literaturverzeichnis",
        "riferimenti bibliografici",
        "литература",
        "список литературы",
        "参考文献",
    }
)
# Headings that continue the paper after its references: not a new article.
_CONTINUATION_RE = re.compile(
    r"^(?:appendi(?:x|ces)|annex|supplementa(?:ry|l)|supporting information|"
    r"acknowledge?ments?|notes?|figure|fig|table|errat(?:um|a)|corrigend(?:um|a)|"
    r"author information|about the authors?)\b"
)
# Section headings and journal rubric banners that layout can mislabel as
# ``doc_title`` inside a previous article's tail on page 0.
_SECTION_OR_RUBRIC_RE = re.compile(
    r"^(?:introduction|background|methods|materials and methods|"
    r"experimental (?:procedures?|section|methods?)|results(?: and discussion)?|"
    r"general discussion|conclusions?|concluding remarks|general conclusions?|"
    r"summary(?: and conclusions?)?|limitations?|statistical analysis|data analysis|"
    r"funding(?: information)?|financial support|competing interests?|"
    r"conflicts? of interest|declarations?|ethics(?: statement)?|"
    r"data availability|author contributions?|footnotes?|"
    r"original article|research article|research letters?|brief report|"
    r"short communication|case report|review article|letters? to the editor|"
    r"special article|editorial|commentary|perspectives?|correspondence)$"
)
# A discussion item prints its replies after the paper's references: "Reply to
# the discussants", "Remarks on comments of Prof. X", "Author's response".
# Searched anywhere in a short title, since the cue is rarely its first word.
_DISCUSSION_RE = re.compile(
    r"\b(?:reply|replies|response|rejoinder|discussion|remarks on|"
    r"comments? (?:on|of|to|by))\b"
)
_DISCUSSION_MAX_WORDS = 15


def is_reference_heading(text: str) -> bool:
    """Whether a heading reads as a reference-list heading in one of the known languages."""
    return _fold(text) in _REFERENCE_HEADINGS


def _label(region: OcrRegionResult) -> str:
    return region.native_label or region.label


def _is_reference_marker(region: OcrRegionResult) -> bool:
    label = _label(region)
    if label in _REFERENCE_LABELS:
        return bool(region.content.strip())
    return label in _HEADING_LABELS and is_reference_heading(region.content)


def _title_chars(text: str) -> int:
    return sum(ch.isalnum() for ch in text)


def _can_start_article(region: OcrRegionResult) -> bool:
    if _label(region) != "doc_title":
        return False
    text = region.content.strip()
    if _title_chars(text) < _MIN_TITLE_CHARS or is_reference_heading(text):
        return False
    folded = _fold(text)
    if _CONTINUATION_RE.match(folded) or _SECTION_OR_RUBRIC_RE.fullmatch(folded):
        return False
    return not (len(folded.split()) <= _DISCUSSION_MAX_WORDS and _DISCUSSION_RE.search(folded))


def _above(region: OcrRegionResult, title: OcrRegionResult) -> bool:
    if not region.bbox_2d or not title.bbox_2d:
        return False
    return region.bbox_2d[3] <= title.bbox_2d[1] + _ABOVE_SLACK


@dataclass(frozen=True)
class DroppedRegion:
    page: int
    index: int
    label: str
    # previous_article | next_article | float_above_title
    reason: str


@dataclass
class ArticleSplit:
    """The pages with the neighbouring articles' regions removed, and what was removed."""

    pages: list[list[OcrRegionResult]]
    dropped: list[DroppedRegion] = field(default_factory=list)
    # Absolute page of the paper's own title, None when none was found.
    title_page: int | None = None
    # (page, index) of the doc_title that starts the next article, if any.
    next_article_at: tuple[int, int] | None = None

    @property
    def changed(self) -> bool:
        return bool(self.dropped)


def split_articles(
    pages: Sequence[Sequence[OcrRegionResult]],
    kinds: Mapping[int, PageKind],
) -> ArticleSplit:
    """Drop the regions of neighbouring articles from a paper's scanned pages.

    ``pages`` is indexed by absolute page (leading pages outside the
    processed range are empty) and ``kinds`` holds each page's class. Pages
    that are not scans are never split, so a born-digital paper comes back
    unchanged. Kept regions are renumbered so each region's ``index`` is its
    position on its page again.
    """
    unchanged = ArticleSplit(pages=[list(page) for page in pages])
    if not any(kind == PageKind.SCAN for kind in kinds.values()):
        return unchanged

    order = [
        (page_idx, pos, region)
        for page_idx, page in enumerate(pages)
        for pos, region in enumerate(page)
    ]

    # 1. The paper's own title.
    # Only scanned pages are searched: a born-digital cover sheet in front of
    # a scan repeats the title, and starting there would read the previous
    # article's tail on the first scanned page as part of the paper.
    text_pages = [
        i
        for i, page in enumerate(pages)
        if kinds.get(i) == PageKind.SCAN and any(r.content.strip() for r in page)
    ]
    search = set(text_pages[:_TITLE_SEARCH_PAGES])
    first_scan_page = text_pages[0] if text_pages else None
    start = next(
        (
            k
            for k, (page_idx, _, region) in enumerate(order)
            if page_idx in search and _can_start_article(region)
        ),
        None,
    )
    if start is None:
        return unchanged

    def _find_next_article(after: int) -> int:
        seen_references = False
        for k in range(after + 1, len(order)):
            page_idx, _, region = order[k]
            if (
                seen_references
                and kinds.get(page_idx) == PageKind.SCAN
                and _can_start_article(region)
            ):
                return k
            if _is_reference_marker(region):
                seen_references = True
        return len(order)

    def _body_chars(slice_items: Sequence[tuple[int, int, OcrRegionResult]]) -> int:
        return sum(
            len(r.content.strip())
            for _, _, r in slice_items
            if _label(r) not in _FURNITURE_LABELS and not _is_reference_marker(r)
        )

    def _has_body_before_on_first_page(idx: int) -> bool:
        return any(
            p == first_scan_page
            and r.content.strip()
            and _label(r) not in _FURNITURE_LABELS | _FLOAT_LABELS
            for p, _, r in order[:idx]
        )

    def _starts_page_before_refs(idx: int) -> bool:
        target_page = order[idx][0]
        return not any(p == target_page and _is_reference_marker(r) for p, _, r in order[:idx])

    # Guard against a previous-article heading on the first scanned page being
    # mislabeled ``doc_title``: if it is followed by the previous article's
    # references and then the real article's title (which carries the rest of
    # the document), advance ``start`` to the real article instead of dropping
    # the real article as ``next_article``.
    end = _find_next_article(start)
    while end < len(order) and first_scan_page is not None:
        start_page = order[start][0]
        next_page = order[end][0]
        if start_page != first_scan_page or next_page not in search:
            break
        same_first_page = next_page == first_scan_page
        preceded_by_body = _has_body_before_on_first_page(start)
        next_end = _find_next_article(end)
        if same_first_page and (
            len(text_pages) >= 2
            or preceded_by_body
            or _body_chars(order[end:next_end]) > _body_chars(order[start:end])
        ):
            start, end = end, next_end
            continue
        if (
            not same_first_page
            and _starts_page_before_refs(end)
            and (
                preceded_by_body
                or (
                    len(text_pages) >= 3
                    and all(p == first_scan_page for p, _, _ in order[start:end])
                )
            )
        ):
            start, end = end, next_end
            continue
        break

    title_page, _, title = order[start]

    drop: dict[tuple[int, int], str] = {}

    # 2. The next article.
    for page_idx, pos, region in order[end:]:
        if _label(region) not in _FURNITURE_LABELS:
            drop[(page_idx, pos)] = "next_article"

    # 3. The previous article's tail.
    prefix = order[:start]
    tail_references = sum(1 for *_, region in prefix if _is_reference_marker(region))
    tail_is_foreign = tail_references >= _MIN_TAIL_REFERENCE_REGIONS and any(
        kinds.get(page_idx) == PageKind.SCAN for page_idx, _, _ in prefix
    )
    for page_idx, pos, region in prefix:
        label = _label(region)
        if label in _FURNITURE_LABELS:
            continue
        if tail_is_foreign and label != "abstract" and kinds.get(page_idx) == PageKind.SCAN:
            drop[(page_idx, pos)] = "previous_article"
        elif (
            page_idx == title_page
            and kinds.get(page_idx) == PageKind.SCAN
            and label in _FLOAT_LABELS
            and _above(region, title)
        ):
            drop[(page_idx, pos)] = "float_above_title"

    if not drop:
        return ArticleSplit(pages=unchanged.pages, title_page=title_page)

    split = _without(pages, drop)
    split.title_page = title_page
    split.next_article_at = (order[end][0], order[end][2].index) if end < len(order) else None
    return split


def _without(
    pages: Sequence[Sequence[OcrRegionResult]], drop: Mapping[tuple[int, int], str]
) -> ArticleSplit:
    """The pages without the regions in *drop* (page, position -> reason)."""
    kept_pages: list[list[OcrRegionResult]] = []
    dropped: list[DroppedRegion] = []
    for page_idx, page in enumerate(pages):
        kept: list[OcrRegionResult] = []
        for pos, region in enumerate(page):
            reason = drop.get((page_idx, pos))
            if reason is not None:
                dropped.append(DroppedRegion(page_idx, region.index, _label(region), reason))
                continue
            kept.append(region if region.index == len(kept) else _renumber(region, len(kept)))
        kept_pages.append(kept)
    return ArticleSplit(pages=kept_pages, dropped=dropped)


def _authors(text: str) -> int:
    """How many names and degrees *text* holds if it is a line of authors, otherwise 0.

    A name is two to five words with capital letters: "A. Quill", "Jo van der Tern".
    """
    if _NO_AUTHORS_RE.search(text):
        return 0
    names = degrees = 0
    for part in _NAME_BREAK_RE.split(text):
        words = [word for word in part.split() if len(word) > 1 or word.isupper()]
        if not all(word[0].isupper() or word in _NAME_PARTICLES for word in words):
            return 0
        if len(words) == 1 and sum(ch.isupper() for ch in words[0]) > 1:
            degrees += 1
        elif 2 <= len(words) <= 5:
            names += 1
        elif words:
            return 0
    return names + degrees if names else 0


def _names(text: str) -> set[str]:
    """The words of *text* that begin with a capital letter."""
    return {_fold(word) for word in re.findall(r"[^\W\d_]{3,}", text) if word[0].isupper()}


def _is_latin(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    return 2 * sum("LATIN" in unicodedata.name(ch, "") for ch in letters) >= len(letters)


def _is_title_page_again(region: OcrRegionResult, below: str, front: Sequence[str]) -> bool:
    """Whether *region* prints the title of the paper that opens with *front* again: to
    cite it, or in another language, with the same authors *below* it or in another script.
    """
    names, front_text = _names(below), " ".join(front)
    return (
        _fold(region.content) in {_fold(text) for text in front}
        or _is_latin(region.content) != _is_latin(front_text)
        or 2 * len(names & _names(front_text)) > len(names)
    )


def _list_goes_on(regions: Iterable[OcrRegionResult]) -> bool:
    """Whether *regions* go on with a reference list, so a notice stands in its middle."""
    entry = next((region for region in regions if _is_reference_marker(region)), None)
    return (
        entry is not None
        and _label(entry) in _REFERENCE_LABELS
        and _FIRST_ENTRY_RE.match(entry.content) is None
    )


def _next_article_begins(page: Sequence[OcrRegionResult], title: int) -> int:
    """The first region of the article whose title is region *title* of *page*.

    The name of a section of the journal can stand over the title. A filler that runs
    over the whole width below the paper's last lines can have its picture, and the note
    under it, listed before its title.
    """
    boxes = [region.bbox_2d or [0.0] * 4 for region in page]
    top, start = boxes[title][1], title
    while start and _label(page[start - 1]) == "paragraph_title":
        start -= 1
    first = start
    while first and boxes[first - 1][1] >= top and _label(page[first - 1]) in _PICTURE_LABELS:
        first -= 1
    own = (i for i in range(first) if _label(page[i]) not in _FURNITURE_LABELS)
    return first if all(boxes[i][3] <= top + _ABOVE_SLACK for i in own) else start


def split_digital_pages(
    pages: Sequence[Sequence[OcrRegionResult]], scanned: Container[int] = ()
) -> ArticleSplit:
    """Drop what a born-digital PDF prints of the articles before and after its own.

    A journal can cut the PDF of a short article from whole pages of its issue, so only
    the first and the last page can hold another one. The end of the article before
    stands in front of the title and holds references. The next article, or a filler of
    the journal, has a title of its own behind this one's references. What is dropped is
    lost, so a title counts only over its authors or with a filler's name. A file of one
    page is left alone: nothing there tells the paper from its neighbours. Pages in
    ``scanned`` are left to :func:`split_articles`.
    """
    order = [
        (page_idx, pos, region)
        for page_idx, page in enumerate(pages)
        for pos, region in enumerate(page)
        if region.content.strip() and _label(region) not in _FURNITURE_LABELS
    ]
    unchanged = ArticleSplit(pages=[list(page) for page in pages])
    if not order:
        return unchanged
    first = order[0][0]
    last = max(
        page_idx
        for page_idx, page in enumerate(pages)
        if any(_label(region) not in _FURNITURE_LABELS for region in page)
    )
    if first == last:
        return unchanged

    def below(k: int) -> str:
        return order[k + 1][2].content if k + 1 < len(order) else ""

    def starts_article(k: int) -> bool:
        region, authors = order[k][2], _authors(below(k))
        affiliations = any(_AFFILIATIONS_RE.match(item[2].content) for item in order[k + 2 : k + 4])
        if _label(region) == "paragraph_title":  # a plain heading needs both
            return affiliations and authors > 0
        return _can_start_article(region) and (affiliations or authors > 1)

    def is_foreign(k: int) -> bool:
        region = order[k][2]
        if _can_start_article(region) and _FILLER_RE.search(_fold(region.content)):
            return True
        return starts_article(k) and not _is_title_page_again(region, below(k), front)

    front = [region.content for page_idx, _, region in order if page_idx == first]
    start = next((k for k in range(len(front)) if starts_article(k)), None)
    drop: dict[tuple[int, int], str] = {}

    def drop_between(begin: tuple[int, int], end: tuple[int, int], reason: str) -> None:
        for page_idx, page in enumerate(pages):
            for pos, region in enumerate(page):
                if begin <= (page_idx, pos) < end and _label(region) not in _FURNITURE_LABELS:
                    drop[(page_idx, pos)] = reason

    if start is not None and first not in scanned:
        tail = sum(_is_reference_marker(region) for *_, region in order[:start])
        if tail >= _MIN_DIGITAL_TAIL_REFERENCES:
            drop_between((first, 0), order[start][:2], "previous_article")

    seen_references = False
    for k in range(0 if start is None else start + 1, len(order)):
        page_idx, pos, region = order[k]
        if (
            seen_references
            and page_idx == last
            and last not in scanned
            # A page that the next article opens has nothing of the paper and is not in
            # its file. A title at the top is a page head, or the paper goes on.
            and order[k - 1][0] == page_idx
            and is_foreign(k)
            and not _list_goes_on(item[2] for item in order[k + 1 :])
        ):
            begin = _next_article_begins(pages[page_idx], pos)
            drop_between((page_idx, begin), (len(pages), 0), "next_article")
            break
        seen_references = seen_references or _is_reference_marker(region)
    return _without(pages, drop) if drop else unchanged


def _renumber(region: OcrRegionResult, index: int) -> OcrRegionResult:
    return dataclasses.replace(region, index=index)


def describe(split: ArticleSplit, where: str = " from scanned pages") -> str:
    """One sentence naming what the split removed, by reason and page (1-based)."""
    by_reason: dict[str, set[int]] = {}
    for item in split.dropped:
        by_reason.setdefault(item.reason, set()).add(item.page + 1)
    names = {
        "previous_article": "the previous article's tail",
        "next_article": "the next article",
        "float_above_title": "floats above the title",
    }
    parts = [
        f"{names[reason]} (pages {', '.join(str(p) for p in sorted(pages))})"
        for reason, pages in sorted(by_reason.items())
    ]
    return f"Dropped {len(split.dropped)} regions of neighbouring articles{where}: " + "; ".join(
        parts
    )
