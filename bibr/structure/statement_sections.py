"""Sections for statements printed as paragraphs with a run-in label.

Springer, BMC and Nature journals print the declarations after the last body
section as paragraphs that open with a label in bold: "Funding This study was
supported by ...", "Data availability The datasets ...". With no heading of
their own the paragraphs stay in the section before them, a Conclusion or a
"Declarations" container, and a reader that looks a statement up by section
type does not find it there.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import TYPE_CHECKING

from bibr.paper_contents import CanonicalSection, PaperSection
from bibr.structure.section_tree import is_declarations_heading
from bibr.utils import inline_markup

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bibr.paper_contents import PaperContents, PaperSentence

logger = logging.getLogger(__name__)

METHOD = "run_in_label"

_FIELD_SECTIONS: dict[str, CanonicalSection] = {
    "funding_statement": CanonicalSection.FUNDING,
    "coi_statement": CanonicalSection.COI,
    "ethics_statement": CanonicalSection.ETHICS,
    "data_availability": CanonicalSection.OPEN_DATA,
}
# Where end matter without a heading of its own ends up: the last body section,
# a container ("Declarations"), or the section of the statement printed before it.
_SOURCE_TYPES = frozenset(
    {
        CanonicalSection.DISCUSSION,
        CanonicalSection.UNKNOWN,
        CanonicalSection.ENDNOTE,
        CanonicalSection.APPENDIX,
        CanonicalSection.ACKNOWLEDGMENT,
        CanonicalSection.AUTHOR_CONTRIBUTIONS,
        CanonicalSection.FUNDING,
        CanonicalSection.COI,
        CanonicalSection.ETHICS,
        CanonicalSection.OPEN_DATA,
    }
)
# A labelled paragraph with one of these still to come is inside the body: an
# "Ethical considerations." paragraph of a Methods section stays where it is.
_BODY_TYPES = frozenset(
    {CanonicalSection.INTRODUCTION, CanonicalSection.METHODS, CanonicalSection.RESULTS}
)
# Sections of the article's text. A statement printed at the end of one of their
# subsections stands beside them, not in them.
_ARTICLE_TYPES = _BODY_TYPES | {CanonicalSection.DISCUSSION, CanonicalSection.APPENDIX}
_FACE = inline_markup.BOLD | inline_markup.ITALIC


@lru_cache(maxsize=1)
def _label_patterns() -> dict[CanonicalSection, re.Pattern[str]]:
    from bibr.extract.integrity_statements import _SECTION_LABEL_WORDS, _STATEMENT_LABEL_WORDS

    label_words = {_FIELD_SECTIONS[field]: words for field, words in _STATEMENT_LABEL_WORDS.items()}
    return {
        section_type: re.compile(
            rf"^\W*(?P<label>(?:{words})(?:\s+statements?)?)"
            r"(?P<close>\s*[:.—–]|\s+(?=(?-i:[A-Z]))|\s*$)",
            re.IGNORECASE,
        )
        for section_type, words in (label_words | _SECTION_LABEL_WORDS).items()
    }


def statement_label(paragraph: list[PaperSentence]) -> tuple[CanonicalSection, str] | None:
    """The statement a paragraph opens with a label for, and the label as printed.

    The label has to stand apart from the sentence: closed by a colon, a full
    stop or a dash, or set in a face (bold, italic) that ends where it ends.
    "Funding Agencies should ..." in the paragraph's own face is a sentence.
    It can be a row of its own before the sentence.
    """
    first = paragraph[0]
    text = first.text
    for section_type, pattern in _label_patterns().items():
        match = pattern.match(text)
        if match is None:
            continue
        label = " ".join(match.group("label").split())
        if match.group("close").strip():
            return section_type, label
        if not text[match.end() :].strip():
            if len(paragraph) < 2 or paragraph[1].paragraph_id != first.paragraph_id:
                return None  # the paragraph is the label alone: a heading
            text = f"{text.rstrip()} {paragraph[1].text}"
        markup = inline_markup.transfer(text, first.styled_source)
        if markup is None:
            return None
        plain, styles = inline_markup.parse(markup)
        if plain != text:
            return None
        start, end = match.span("label")
        faces = {styles[i] & _FACE for i in range(start, end) if not text[i].isspace()}
        after = next((styles[i] & _FACE for i in range(end, len(text)) if not text[i].isspace()), 0)
        if len(faces) == 1 and 0 not in faces and after not in faces:
            return section_type, label
        return None
    return None


def _labelled(sent: PaperSentence) -> bool:
    """Whether a row opens with the label of a statement or of other end matter."""
    from bibr.extract.integrity_statements import _END_MATTER_LABEL, _STATEMENT_LABEL

    text = " ".join(sent.text.split())
    return bool(_END_MATTER_LABEL.match(text)) or any(
        pattern.match(text) for pattern in _STATEMENT_LABEL.values()
    )


def _continues(previous: PaperSentence, sent: PaperSentence) -> bool:
    """Whether a page or column break cut one paragraph into these two rows' paragraphs."""
    return (
        not previous.text.rstrip().endswith((".", "!", "?"))
        and sent.text.lstrip()[0].islower()
        and not _labelled(sent)
    )


def _paragraphs(sentences: list[PaperSentence]) -> list[list[PaperSentence]]:
    """The rows by paragraph, the parts of one that a page break cut in two together."""
    paragraphs: list[list[PaperSentence]] = []
    for sent in sentences:
        if not sent.text.strip():
            continue
        last = paragraphs[-1][-1] if paragraphs else None
        if (
            last is not None
            and last.section_id == sent.section_id
            and (last.paragraph_id == sent.paragraph_id or _continues(last, sent))
        ):
            paragraphs[-1].append(sent)
        else:
            paragraphs.append([sent])
    return paragraphs


def statement_place(
    source: PaperSection, sections: Mapping[int, PaperSection]
) -> tuple[int, int | None]:
    """Level and parent of a section for a statement printed in ``source``.

    Beside the section it is taken from, with two exceptions. What is printed
    under a heading that groups the statements ("Declarations") is a subsection
    of it, as a statement with a heading of its own is. What closes a subsection
    of a chapter ("Discussion", "Limitations") or of an appendix stands beside
    that chapter or appendix.
    """
    if not is_declarations_heading(source.header or ""):
        while (
            source.parent_section_id is not None
            and (parent := sections.get(source.parent_section_id)) is not None
            and parent.section_type in _ARTICLE_TYPES
        ):
            source = parent
        if source.level > 0:
            return source.level, source.parent_section_id
    return max(source.level, 0) + 1, source.section_id


def section_labelled_statements(contents: PaperContents) -> list[str]:
    """Give an end-matter paragraph that opens with a statement label its section.

    The paragraph moves to a new section typed for the statement and headed by
    the label; its text does not change, so the label stays in the row. Only
    after the last Introduction, Methods or Results row or in the masthead
    ("OPEN ACCESS" over a margin column), and out of a Discussion only from the
    run of labelled paragraphs that closes it. Returns the section types set.
    """
    from bibr.structure.implicit_sections import (
        _insert_after_source,
        _is_masthead_label,
        _rebuild_sections_text,
    )

    sections = {section.section_id: section for section in contents.sections}
    paragraphs = _paragraphs(contents.sentences)

    def type_of(paragraph: list[PaperSentence]) -> CanonicalSection | None:
        section = sections.get(paragraph[0].section_id)
        return section.section_type if section is not None else None

    last_body = max(
        (index for index, paragraph in enumerate(paragraphs) if type_of(paragraph) in _BODY_TYPES),
        default=-1,
    )
    moves: list[tuple[list[PaperSentence], PaperSection, CanonicalSection, str]] = []
    for index, paragraph in enumerate(paragraphs):
        source = sections.get(paragraph[0].section_id)
        if source is None or source.section_type not in _SOURCE_TYPES:
            continue
        if index <= last_body and not _is_masthead_label(source):
            continue
        hit = statement_label(paragraph)
        if hit is None or hit[0] == source.section_type:
            continue
        if source.section_type == CanonicalSection.DISCUSSION and not all(
            _labelled(later[0])
            for later in paragraphs[index + 1 :]
            if later[0].section_id == source.section_id
        ):
            continue
        moves.append((paragraph, source, *hit))

    next_id = max(sections, default=0) + 1
    placed: set[int] = set()
    affected: set[int] = set()
    done: list[str] = []
    for paragraph, source, section_type, label in moves:
        level, parent_section_id = statement_place(source, sections)
        new = PaperSection(
            section_id=next_id,
            header=label,
            level=level,
            parent_section_id=parent_section_id,
            section_type=section_type,
            classification_score=1.0,
            classification_source=METHOD,
            # The label is printed, but inside the paragraph, where it stays.
            header_is_synthetic=True,
        )
        _insert_after_source(contents.sections, new, source.section_id, placed)
        placed.add(next_id)
        for sent in paragraph:
            sent.section_id = next_id
        affected |= {source.section_id, next_id}
        done.append(str(section_type))
        next_id += 1
    if affected:
        _rebuild_sections_text(contents, affected)
        logger.info("Sectioned %d run-in statement paragraphs: %s", len(done), ", ".join(done))
    return done
