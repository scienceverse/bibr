"""Headings that name no section: labels of the page and the authors' names.

The layout model boxes every line set like a heading as one. An article-type
label or a badge over the title ("RESEARCH ARTICLE", "Open Access") then stands
in the section list as an empty section, and an author's name in the byline or
the affiliation list opens a section that takes the text printed after it. Such
a heading becomes a line of text again, and its rows go back to the section
around it. A label is no text of the paper, so it is left out like a running
head. This runs after the metadata is read, which reads the headings as the
layout model gave them.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any

from bibr.paper_contents import (
    CanonicalSection,
    PaperSection,
    PaperSentence,
    is_author_metadata_heading,
    is_exact_front_matter_furniture,
)
from bibr.utils.text import normalize_text

if TYPE_CHECKING:
    from collections.abc import Iterable

    from bibr.paper_contents import PaperContents, PaperFigure, PaperTable, PaperURLLink

logger = logging.getLogger(__name__)

_ORCID_RE = re.compile(r"(?:https?://)?(?:www\.)?orcid\.org/\S+", re.IGNORECASE)
_WORD_RE = re.compile(r"[^\W\d_]+")
# The dates a journal prints after the last section ("Received: 12 May 2026 /
# Accepted: 24 August 2026"), and nothing else in the line.
_DATE = r"(?:\d{1,2}\s+[^\W\d_]{3,9}\.?|[^\W\d_]{3,9}\.?\s+\d{1,2}),?\s+(?:19|20)\d{2}"
_HISTORY_LINE_RE = re.compile(
    rf"(?:(?:received|submitted|revised|accepted)\s*:\s*{_DATE}[\s/|;,.]*)+", re.IGNORECASE
)
# "PART ONE: FOUNDATIONS", "Section B" name a part of the text.
_PART_RE = re.compile(
    r"\s*(?:part|chapter|section|book)\s+(?:\d+|[a-z]|[ivx]+|one|two|three|four|five)\b",
    re.IGNORECASE,
)
# A kind of article is named by its last word: "REGISTERED REPORT", "Methods note".
_ARTICLE_TYPE_RE = re.compile(
    r"\b(?:article|communication|letter|note|paper|protocol|report|research|review)s?\W*$",
    re.IGNORECASE,
)
# A label over the title is short ("APPLIED SCIENCES AND ENGINEERING"). A longer line
# can be the title in another language.
_MAX_LABEL_WORDS = 6
# The sections that can stand between the title and the text.
_FRONT_TYPES = (CanonicalSection.TITLE, CanonicalSection.ABSTRACT, CanonicalSection.KEYWORDS)
# A title that is printed again can differ by a word.
_SAME_TITLE = 0.9
# So many words of a title in a row stand in no other one.
_LONG_TITLE_WORDS = 8
# A heading that shares this much with the title can be the title of an older version.
_LIKE_TITLE = 0.65


def _words(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFKD", _ORCID_RE.sub(" ", text))
    return _WORD_RE.findall("".join(c for c in decomposed if not unicodedata.combining(c)))


def _key(text: str | None) -> list[str]:
    return [word.casefold() for word in _words(text or "")]


def repeats_title(header: str, *titles: str | None) -> bool:
    """Whether a heading prints one of these titles of the paper again."""
    words = _key(header)
    return any(
        SequenceMatcher(None, words, title, autojunk=False).ratio() >= _SAME_TITLE
        for title in map(_key, titles)
        if title
    )


def is_in_title(text: str, title: str | None) -> bool:
    """Whether a title holds this text of many words."""
    words, whole = _key(text), _key(title)
    return len(words) >= _LONG_TITLE_WORDS and any(
        whole[i : i + len(words)] == words for i in range(len(whole) - len(words) + 1)
    )


def is_like_title(header: str, title: str | None) -> bool:
    """Whether a heading of many words shares most of them with the title.

    A heading of the text can do that, too, so the place has to tell them apart.
    """
    words = _key(header)
    shared = SequenceMatcher(None, words, _key(title), autojunk=False).ratio()
    return len(words) >= _LONG_TITLE_WORDS and shared >= _LIKE_TITLE


def is_title_again(header: str, title: str | None) -> bool:
    """Whether a heading is the title once more, also where one of the two has more words.

    The layout model can take the authors for a part of the title, or miss its last line.
    """
    return (
        repeats_title(header, title)
        or is_in_title(header, title)
        or is_in_title(title or "", header)
    )


def _names_only(header: str, authors: list[list[str]]) -> bool:
    """Whether a heading holds full names of the paper's authors and nothing more.

    A degree ("MD", "PhD"), an ORCID link or affiliation marks may follow a name.
    """
    words, key = _words(header), _key(header)
    named: set[int] = set()
    for name in authors:
        for start in range(len(key) - len(name) + 1):
            if key[start : start + len(name)] == name:
                named.update(range(start, start + len(name)))
    return bool(named) and all(
        i in named or word == "and" or (len(word) < 6 and sum(map(str.isupper, word)) > 1)
        for i, word in enumerate(words)
    )


def _is_prose(rows: list[PaperSentence]) -> bool:
    from bibr.structure.implicit_sections import _MIN_INTRO_TAIL_SENTS, _is_intro_prose_sentence

    return sum(_is_intro_prose_sentence(row.text) for row in rows) >= _MIN_INTRO_TAIL_SENTS


def _signs_the_text(
    name: PaperSection,
    sections: list[PaperSection],
    title: PaperSection | None,
    rows_of: dict[int, list[PaperSentence]],
) -> bool:
    """Whether an author's name stands under the text, as at the end of a letter.

    A byline stands before the text. A box or a margin column can be read before
    it, but the abstract or the introduction is still to come then.
    """
    at = sections.index(name)
    above = sections[sections.index(title) + 1 if title is not None else 0 : at]
    text = [
        row
        for section in above
        if section.level > 0 and section.section_type not in _FRONT_TYPES
        for row in rows_of.get(section.section_id, [])
    ]
    # Without a title no section could take the name and its rows, so any text counts.
    return (_is_prose(text) or (title is None and bool(text))) and not any(
        section.section_type in (CanonicalSection.ABSTRACT, CanonicalSection.INTRODUCTION)
        for section in sections[at + 1 :]
    )


def _is_on(section: PaperSection, page: int) -> bool:
    return any(prov.page_no == page for prov in section.provenance)


def _stands_over(section: PaperSection, other: PaperSection | None) -> bool:
    """Whether a heading is printed higher on the same page than another one."""
    if other is None or not section.provenance or not other.provenance:
        return False
    here, there = section.provenance[0], other.provenance[0]
    if here.page_no != there.page_no or here.bbox is None or there.bbox is None:
        return False
    return here.bbox[3] <= there.bbox[1]


def _title_section(
    contents: PaperContents, headings: list[PaperSection], title_key: list[str]
) -> PaperSection | None:
    """The one of these headings that is the title.

    A label right over the title can be typed as the title too, so the type decides last.
    """

    def rank(section: PaperSection) -> int:
        if title_key and _key(section.header) == title_key:
            return 0
        if section.classification_source == "title" or section.header == contents.detected_title:
            return 1
        return 2 if section.section_type == CanonicalSection.TITLE else 3

    best = min(headings, key=rank, default=None)
    return best if best is not None and rank(best) < 3 else None


def _is_front_line(header: str) -> bool:
    """Whether a heading under the title is an article type, a badge, an affiliation or a date.

    Any other one there ("Simple Summary", "Highlights") heads a text of its own, also
    when that text was read as part of the abstract and the heading looks empty.
    """
    from bibr.extract.front_matter import _INSTITUTION_WORD_RE
    from bibr.extract.title_subtitle import _is_date_or_citation
    from bibr.structure.parse_headings import _is_title_kicker

    return bool(
        _is_title_kicker(header)
        or is_exact_front_matter_furniture(header)
        or _ARTICLE_TYPE_RE.search(header)
        or _INSTITUTION_WORD_RE.search(header)
        or _is_date_or_citation(header)
    )


def _front_labels(
    contents: PaperContents,
    title: PaperSection | None,
    headings: list[PaperSection],
    rows_of: dict[int, list[PaperSentence]],
) -> list[PaperSection]:
    """Those of the headings that can be labels of the first page.

    They head no text and are printed over the title, or are front lines before the
    abstract or introduction with nothing else in between. An article type may have
    caught the byline, and can be read after the abstract it stands over.
    """
    from bibr.structure.parse_headings import _is_title_kicker
    from bibr.structure.section_classifier import _classify_lookup
    from bibr.structure.section_tree import infer_level_from_numbering

    known = {
        section.section_id: kind
        for section in headings
        for kind, score in [_classify_lookup(normalize_text(section.header))]
        if score == 1.0
    }
    title_at = headings.index(title) if title is not None else -1
    opening_at, opening = next(
        (
            (at, section)
            for at, section in enumerate(headings)
            if at > title_at
            and known.get(section.section_id)
            in (CanonicalSection.ABSTRACT, CanonicalSection.INTRODUCTION)
        ),
        (title_at, None),
    )
    abstract = (
        opening if opening and known[opening.section_id] == CanonicalSection.ABSTRACT else None
    )
    floats: list[PaperFigure | PaperTable] = [*contents.figures, *contents.tables]
    media = {
        section_id for item in floats for section_id in (item.section_id, item._body_section_id)
    }
    labels: list[PaperSection] = []
    clear = True
    for at in range(len(headings) - 1, -1, -1):
        section = headings[at]
        if section is title:
            continue
        rows = rows_of.get(section.section_id, [])
        empty = not rows and section.section_id not in media
        kicker = _is_title_kicker(section.header)
        bare = empty or (kicker and not _is_prose(rows))
        if _stands_over(section, title):
            label = bare
        elif at < opening_at:
            clear = clear and bare
            label = clear and _is_front_line(section.header)
        else:
            label = kicker and empty and _stands_over(section, abstract)
        if (
            label
            and section.provenance
            and section.section_id not in known
            and not is_author_metadata_heading(section.header)
            and infer_level_from_numbering(section.header) is None
            and not _PART_RE.match(section.header)
        ):
            labels.insert(0, section)
    return labels


def _is_no_text(label: PaperSection, title: PaperSection | None, title_key: list[str]) -> bool:
    """Whether a label only says what kind of article this is, or that it is open access.

    Over the title, a short line in capitals is one too, as journals print their
    sections there ("PLANT SCIENCES"), unless it is a part of the title or the title
    is in capitals as well. Any other line can be a title: the first half of this one,
    or this one in another language. A notice ("Retraction") tells about the paper.
    """
    from bibr.structure.parse_headings import _NOTICE_KICKER_RE, _is_title_kicker

    if _NOTICE_KICKER_RE.search(label.header):
        return False
    if _is_title_kicker(label.header) or is_exact_front_matter_furniture(label.header):
        return True
    return (
        title is not None
        and _stands_over(label, title)
        and label.header.isupper()
        and not title.header.isupper()
        and len(label.header.split()) <= _MAX_LABEL_WORDS
        and f" {' '.join(_key(label.header))} " not in f" {' '.join(title_key)} "
    )


def _print_as_row(contents: PaperContents, section: PaperSection, target_id: int, at: int) -> None:
    """Put a heading back into the text of section ``target_id``.

    Its row stands before the first row of the sections from ``at`` on.
    """
    later = {s.section_id for s in contents.sections[at:] if s.synthetic_kind is None}
    sentences = contents.sentences
    position = next((i for i, s in enumerate(sentences) if s.section_id in later), len(sentences))
    if position < len(sentences):
        paragraph_id = sentences[position].paragraph_id
    else:
        paragraph_id = max((s.paragraph_id for s in sentences), default=0) + 1
    # Paragraph ids follow the reading order, so the later ones move up by one.
    numbered: list[PaperSentence | PaperURLLink] = [*sentences, *contents.links]
    for item in numbered:
        if item.paragraph_id is not None and item.paragraph_id >= paragraph_id:
            item.paragraph_id += 1
    row = PaperSentence(
        text_id=max((s.text_id for s in sentences), default=0) + 1,
        text=section.header,
        section_id=target_id,
        paragraph_id=paragraph_id,
        page_number=section.provenance[0].page_no,
        provenance=section.provenance,
        from_ocr=False,  # a heading's text was repaired when it was parsed
    )
    sentences.insert(position, row)


def _dissolve(contents: PaperContents, section: PaperSection, target_id: int) -> None:
    """Remove a section; what it holds goes to section ``target_id``."""
    old = section.section_id
    held: list[Any] = [
        *contents.sentences,
        *contents.links,
        *contents.region_summaries,
        *contents.figures,
        *contents.tables,
    ]
    for item in held:
        if item.section_id == old:
            item.section_id = target_id
        if getattr(item, "_body_section_id", None) == old:
            item._body_section_id = target_id
    contents.sections.remove(section)
    for other in contents.sections:
        if other.parent_section_id == old:
            other.parent_section_id = section.parent_section_id
            other.level = min(other.level, section.level)


def unsection_page_labels(
    contents: PaperContents, paper_title: str | None, authors: Iterable[tuple[str, str]]
) -> list[str]:
    """Leave out page labels boxed as headings and turn author names back into text.

    Returns the headings. Input without pages has the headings its file declares
    and is left alone.
    """
    from bibr.structure.implicit_sections import (
        _BODY_TYPES,
        _names_introduction,
        _rebuild_sections_text,
    )

    sections = contents.sections
    # A cover sheet can hold headings only, so the rows alone do not tell.
    printed_on = {prov.page_no for section in sections for prov in section.provenance}
    printed_on |= {row.page_number for row in contents.sentences if row.page_number is not None}
    if not printed_on:
        return []
    first_page = min(printed_on)
    section_ids = {section.section_id for section in sections}
    rows_of: dict[int, list[PaperSentence]] = {}
    for row in contents.sentences:
        if row.text.strip():
            rows_of.setdefault(row.section_id, []).append(row)
    names = [_key(f"{given} {family}") for given, family in authors if given and family]
    title_key = _key(paper_title)
    bylines = [
        section
        for section in sections
        if section.level > 0 and section.provenance and _names_only(section.header, names)
    ]
    headings = [s for s in sections if s.level > 0 and s not in bylines]
    # Rows of the first page cannot go to a section that starts on a later one.
    title = _title_section(contents, [s for s in headings if _is_on(s, first_page)], title_key)
    labels = _front_labels(contents, title, headings, rows_of)
    introduced = any(_names_introduction(section.header) for section in headings)
    # What is read before the title goes in front of its rows, so the last one first.
    before = sections.index(title) if title is not None else 0
    in_turn = [*reversed(sections[:before]), *sections[before:]]
    done = []
    for section in [s for s in in_turn if s in labels or s in bylines]:
        at = sections.index(section)
        page = section.provenance[0].page_no
        rows = rows_of.get(section.section_id, [])
        previous = sections[at - 1]
        pages = {prov.page_no for prov in previous.provenance}
        pages |= {
            row.page_number for row in rows_of.get(previous.section_id, []) if row.page_number
        }
        # The byline can stand right over an introduction without a heading.
        opens_text = (
            page == first_page
            and not introduced
            and section.section_type == CanonicalSection.INTRODUCTION
            and _is_prose(rows)
        )
        if section in bylines and not opens_text and _is_prose(rows):
            continue  # The name heads what this author wrote.
        if section in bylines and is_author_metadata_heading(previous.header) and page in pages:
            target_id = previous.section_id
        elif page != first_page or (
            section in bylines
            and not opens_text
            and _signs_the_text(section, sections, title, rows_of)
        ):
            continue
        else:
            target_id = title.section_id if title is not None else 0
            if title is not None:
                # The title's text ends here, or starts for a label printed before it.
                at = min(at, sections.index(title) + 1)
        done.append(section.header)
        if section in bylines or not _is_no_text(section, title, title_key):
            _print_as_row(contents, section, target_id, at)
        if opens_text:
            section.header, section.header_is_synthetic = "Introduction", True
        else:
            _dissolve(contents, section, target_id)
            rows_of.setdefault(target_id, []).extend(rows)
    in_body = False
    for section in [s for s in sections if s.level > 0 and s is not title]:
        if rows_of.get(section.section_id):
            in_body = in_body or section.section_type in _BODY_TYPES
        elif title and not in_body and repeats_title(section.header, paper_title, title.header):
            # The title once more, over the text on a later page.
            _dissolve(contents, section, title.section_id)
            done.append(section.header)
        elif section.provenance and _HISTORY_LINE_RE.fullmatch(section.header):
            _print_as_row(contents, section, 0, sections.index(section))
            _dissolve(contents, section, 0)
            done.append(section.header)
    if done:
        _rebuild_sections_text(contents, section_ids)
        logger.info("Took %d headings that name no section out of the list: %s", len(done), done)
    return done
