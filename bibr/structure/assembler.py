"""Collect paragraph text during parsing and emit sentences after batch segmentation.

Each :class:`DeferredText` carries its own source information and formatting.
The assembler normalizes text, assigns paragraph and sentence IDs and records
the final text ID per entry. Display formulas and reference rows pass through
as atomic entries.

Parser factories build :class:`PaperSentence` objects. PDF attaches page
geometry and detects URLs as it goes. Native readers match captured links
to segmented prose with :class:`bibr.input.sentence_offsets.SentenceIndex`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from itertools import pairwise
from operator import attrgetter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from bibr.paper_contents import PaperSentence, Provenance

from bibr.utils.inline_markup import escape
from bibr.utils.text import normalize_unicode

# A number set directly after a full stop, before a capital or at the end of the text
# ("UK sites.16 Country-specific approval"), or a list of them ("sites.16,18–20", "sites.16 18").
_NUMBER_AFTER_STOP_RE = re.compile(
    r"(?<!\S)(?P<word>\S+?)[.!?][)”\"’]?"
    r"(?P<number>(?P<first>\d{1,3})(?:(?:\s?[,–-]\s?|\s)\d{1,3})*)"
    r"(?:\s+(?=[“\"‘]?[A-ZÀ-ÖØ-Þ])|\s*$)"
)
_SPACE_IN_NUMBER_RE = re.compile(r"\d\s+\d")
# Words whose full stop ends no sentence: shortened ones, initials, and "M.Sc" or "e.g".
_SHORTENED_WORD_RE = re.compile(
    r"\W*(?:(?i:al|approx|cf|co|corp|dr|inc|jr|ltd|sr|vs)|[^\W\d_]|.*[^\W\d_]\..*)"
)
_FONT_TAG_RE = re.compile(r"</?[bi]>")
_RAISED_NUMBER_RE = re.compile(r"<sup>\s*(\d{1,3})")


def _counts_its_items(markup: str) -> bool:
    """Whether a paragraph is a list with raised numbers: "¹ Univ A, Oslo. ² Univ B, Rome.³ Univ C".

    It opens with such a number, and the others count on from there. Each belongs to the
    words behind it, also where no space is printed before it.
    """
    numbers = [int(number) for number in _RAISED_NUMBER_RE.findall(markup)]
    return (
        len(numbers) > 1
        and _RAISED_NUMBER_RE.match(markup.lstrip()) is not None
        and all(after == before + 1 for before, after in pairwise(numbers))
    )


def _break_after_citations(text: str, segments: list[str], styled: str | None) -> list[str]:
    """*segments* of *text*, each sentence with the raised citation number set after it.

    The segmenter reads "sites.16 Country" with no space after the full stop. It then
    finds no break there, or one that gives the number to the next sentence. *styled* is
    *text* with its formatting. Only a raised number is a citation: one on the line belongs
    to the word before it ("SPSS ver.26 Armonk", "Exp.1 Group A").
    """
    if not styled or "<sup>" not in styled:
        return segments
    markup = _FONT_TAG_RE.sub("", styled)
    if _counts_its_items(markup):
        return segments
    numbers = []
    for match in _NUMBER_AFTER_STOP_RE.finditer(text):
        start = match.start("number")
        before = escape(text[max(match.start(), start - 4) : start])
        if _SPACE_IN_NUMBER_RE.search(match["number"]):
            # "in vivo.16 18 It": all of them are raised, or the last one opens the sentence.
            parts = match["number"].split()
            lists = [f"{gap.join(parts)}</sup>" for gap in (" ", "</sup> <sup>")]
        else:
            lists = [match["first"]]
        if not _SHORTENED_WORD_RE.fullmatch(match["word"]) and any(
            f"{before}<sup>{number}" in markup for number in lists
        ):
            numbers.append((start, match.end()))
    if not numbers:
        return segments
    breaks = {len(text)}
    cursor = 0
    for segment in segments:
        cursor = text.find(segment.strip(), cursor)
        if cursor < 0:  # not a piece of the text as it stands
            return segments
        breaks.add(cursor)
        cursor += len(segment.strip())
    for start, end in numbers:
        breaks.difference_update(range(start, end))
        breaks.add(end)
    return [text[start:end] for start, end in pairwise(sorted(breaks))]


# The letter of a figure's panel, which opens a sentence: "(D)", "E.", "b".
_PANEL_LETTER_RE = re.compile(r"\(?[A-Za-z][).,]?")
# The panels behind the number of their figure: "Figures 2" + "A–C show".
_PANELS_RE = re.compile(r"[A-Z](?![\w\s])")
# The next item of a list or line of affiliations: "2. Second", "6 Pukka". No item: "2.0 Facilitators".
_NEXT_ITEM_RE = re.compile(r"\d+(?:[,;–-]\d+)*\.?\)?\s+[A-Z]")
# The number of a note or an address, alone in front of its text: "1" + "Of course, this".
_NOTE_NUMBER_RE = re.compile(r"\d{1,2}")
_WORD_RE = re.compile(r"[^\W_]+")
_LONGEST_WORD = 60


def _inside_word(text: str, at: int, words: Counter[str]) -> bool:
    """Whether *at* lies inside a word or a number of *text*.

    That no space is printed there does not show it. A sentence can open right
    behind a raised citation number ("a poor outcome.14|We hypothesize"), and a
    line can lose its break ("Conceptualisation|PAA: Writing"). Before a capital
    the two parts are one word only when the paper has it elsewhere too
    ("js|Psych"; *words* counts the words of the whole paper).
    """
    before, after = text[at - 1], text[at]
    if not (before.isalnum() and after.isalnum()):
        return False
    if after.isdigit():
        return before.isdigit() or _NEXT_ITEM_RE.match(text, at) is None
    if not after.isupper():
        return True
    if before.isdigit():
        return _PANELS_RE.match(text, at) is not None
    start = end = at
    while start > 0 and at - start < _LONGEST_WORD and text[start - 1].isalnum():
        start -= 1
    while end < len(text) and end - at < _LONGEST_WORD and text[end].isalnum():
        end += 1
    return words[text[start:end].casefold()] > 1


def _mend_cuts(text: str, segments: list[str], words: Counter[str]) -> list[str]:
    """Join what a limit inside a word, behind a panel's letter or a note's number cut apart.

    The sentence model sets such a limit now and then: "Huatuo|GPT-o1 is a model",
    "(D) | Response times by group.", "1|Of course, this is one view."
    """
    mended: list[str] = []
    end = 0
    for segment in filter(None, map(str.strip, segments)):
        start = text.find(segment, end)
        if start < 0:
            mended.append(segment)
            continue
        if mended and (
            (start == end and _inside_word(text, end, words))
            or _PANEL_LETTER_RE.fullmatch(mended[-1])
            or (len(mended) == 1 and _NOTE_NUMBER_RE.fullmatch(mended[0]))
        ):
            mended[-1] += text[end:start] + segment
        else:
            mended.append(segment)
        end = start + len(segment)
    return mended


@dataclass
class DeferredText:
    """One deferred paragraph awaiting sentence segmentation.

    ``provenance`` and ``region_meta`` are optional side-channels used by the
    PDF path (source bboxes + training region metadata); the DOCX path leaves
    them at their empty defaults. Carrying them on the entry keeps them aligned
    with the text by construction — there is no separate parallel array to pad.
    """

    text: str
    page_number: int | None
    section_id: int
    needs_segmentation: bool
    is_formula: bool = False
    provenance: list[Provenance] = field(default_factory=list)
    region_meta: dict | None = None
    # ``(char_offset, page_no)`` marks where each contributing page's text
    # begins within :attr:`text`, ascending by offset. Only populated when a
    # paragraph was joined across a page break; a single-page entry leaves it
    # empty and is described entirely by :attr:`page_number`.
    page_spans: list[tuple[int, int]] = field(default_factory=list)
    # Where the text of each further region begins in :attr:`text`, ascending.
    # Empty for a paragraph that is one region.
    box_starts: list[int] = field(default_factory=list)
    # False only when no OCR output contributed to :attr:`text`; copied onto
    # every sentence split from it (``PaperSentence.from_ocr``).
    from_ocr: bool = True
    # The ``$…$`` spans the parser wrote into :attr:`text` itself; each
    # sentence keeps those it holds (``PaperSentence.inline_math``).
    inline_math: tuple[str, ...] = ()
    # :attr:`text` with its inline formatting, as a styled source
    # (bibr.utils.inline_markup); None when it has none. Native parsers set
    # it; the PDF parser finds it from the provenance instead.
    styled: str | None = None
    formula_label: str | None = None

    def page_for_offset(self, offset: int) -> int | None:
        """Page on which the text at ``offset`` was printed.

        Falls back to :attr:`page_number` when the entry carries no spans,
        which is every single-page entry and every page-less input (DOCX,
        JATS, HTML).
        """
        page = self.page_number
        for span_offset, span_page in self.page_spans:
            if span_offset > offset:
                break
            page = span_page
        return page


class DocumentAssembler:
    """Owns the deferred-text buffer and drives sentence emission.

    Parsers append entries during :meth:`parse`, hand the segmentable texts to
    an external segmenter, then call :meth:`emit` with the resulting segment
    lists to produce :class:`PaperSentence` rows.
    """

    def __init__(self) -> None:
        self.entries: list[DeferredText] = []
        # Last emitted text_id per deferred entry (``None`` when an entry
        # produced no sentence). Rebuilt by :meth:`emit`; initialised empty so
        # footnote resolution that runs without a prior :meth:`emit` (nothing
        # was deferred) still has a list to consult.
        self.last_text_id: list[int | None] = []

    # ------------------------------------------------------------------
    # Buffer building
    # ------------------------------------------------------------------

    def append(
        self,
        text: str,
        page_number: int | None,
        section_id: int,
        needs_segmentation: bool,
        is_formula: bool = False,
        *,
        provenance: list[Provenance] | None = None,
        region_meta: dict | None = None,
        page_spans: list[tuple[int, int]] | None = None,
        from_ocr: bool = True,
        inline_math: tuple[str, ...] = (),
        styled: str | None = None,
        formula_label: str | None = None,
        box_starts: list[int] | None = None,
    ) -> int:
        """Append a deferred entry and return its index in the buffer."""
        return self.insert(
            len(self.entries),
            text,
            page_number,
            section_id,
            needs_segmentation,
            is_formula,
            provenance=provenance,
            region_meta=region_meta,
            page_spans=page_spans,
            from_ocr=from_ocr,
            inline_math=inline_math,
            styled=styled,
            formula_label=formula_label,
            box_starts=box_starts,
        )

    def insert(
        self,
        position: int,
        text: str,
        page_number: int | None,
        section_id: int,
        needs_segmentation: bool,
        is_formula: bool = False,
        *,
        provenance: list[Provenance] | None = None,
        region_meta: dict | None = None,
        page_spans: list[tuple[int, int]] | None = None,
        from_ocr: bool = True,
        inline_math: tuple[str, ...] = (),
        styled: str | None = None,
        formula_label: str | None = None,
        box_starts: list[int] | None = None,
    ) -> int:
        """Insert a deferred entry at *position* and return its index.

        Same normalization as :meth:`append`; used to replay an unowned
        caption where it was printed instead of at the end of the buffer,
        so ``text_id`` order keeps matching reading order. Runs during
        parsing, before :meth:`emit` builds ``last_text_id``.
        """
        normalized = normalize_unicode(text)
        if page_spans and normalized != text:
            # Offsets were measured on the raw text. NFC can change length
            # (e + combining acute → é), so re-measure each boundary.
            page_spans = [
                (len(normalize_unicode(text[:offset])), page) for offset, page in page_spans
            ]
        if box_starts and normalized != text:
            box_starts = [len(normalize_unicode(text[:start])) for start in box_starts]
        position = max(0, min(position, len(self.entries)))
        self.entries.insert(
            position,
            DeferredText(
                text=normalized,
                page_number=page_number,
                section_id=section_id,
                needs_segmentation=needs_segmentation,
                is_formula=is_formula,
                provenance=list(provenance) if provenance else [],
                region_meta=region_meta,
                page_spans=list(page_spans) if page_spans else [],
                box_starts=list(box_starts) if box_starts else [],
                from_ocr=from_ocr,
                inline_math=tuple(normalize_unicode(span) for span in inline_math),
                styled=normalize_unicode(styled) if styled else None,
                formula_label=normalize_unicode(formula_label) if formula_label else None,
            ),
        )
        return position

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[DeferredText]:
        return iter(self.entries)

    @property
    def segmentable_texts(self) -> list[str]:
        """Texts (in order) for entries that need sentence segmentation."""
        return [e.text for e in self.entries if e.needs_segmentation]

    @property
    def segmentable_count(self) -> int:
        """Number of entries that need sentence segmentation."""
        return sum(1 for e in self.entries if e.needs_segmentation)

    # ------------------------------------------------------------------
    # Emission
    # ------------------------------------------------------------------

    def emit(
        self,
        all_segments: list[list[str]],
        *,
        sentence_factory: Callable[[DeferredText, str, int, int], Any],
        sentence_counter: int,
        paragraph_counter: int,
        on_sentence: Callable[[Any], None] | None = None,
        styled_source: Callable[[DeferredText], str | None] = attrgetter("styled"),
    ) -> tuple[list[PaperSentence], int, int]:
        """Turn deferred entries into sentences via *sentence_factory*.

        *all_segments* must have one list per segmentable entry (validated).
        Each segmentable entry consumes the next segment list; non-segmentable
        entries (formulas, reference lines) pass through as a single sentence.

        ``sentence_factory(entry, text, text_id, paragraph_id)`` builds each
        :class:`PaperSentence` (parser-specific fields live there). Every entry
        advances ``paragraph_counter`` — even one that yields no sentence — to
        preserve historical paragraph numbering. ``on_sentence`` runs once per
        emitted sentence when provided. ``styled_source(entry)`` is the entry's text
        with its formatting, which tells raised citation numbers from others.

        Populates :attr:`last_text_id` (one slot per entry). Returns
        ``(sentences, next_sentence_counter, next_paragraph_counter)`` so the
        caller can resume its counters for later content sections.
        """
        if len(all_segments) != self.segmentable_count:
            raise ValueError(
                f"Expected {self.segmentable_count} segment lists, got {len(all_segments)}"
            )

        seg_iter = iter(all_segments)
        words = Counter(
            word.casefold() for entry in self.entries for word in _WORD_RE.findall(entry.text)
        )
        self.last_text_id = []
        sentences: list[PaperSentence] = []

        for entry in self.entries:
            paragraph_counter += 1
            paragraph_id = paragraph_counter
            last_tid: int | None = None

            if entry.needs_segmentation:
                # Walk the joined text so each segment is attributed to the page
                # it was printed on, not the page the paragraph started on.
                cursor = 0
                segments = _break_after_citations(entry.text, next(seg_iter), styled_source(entry))
                for segment in _mend_cuts(entry.text, segments, words):
                    segment_entry = entry
                    if entry.page_spans:
                        found = entry.text.find(segment, cursor)
                        if found >= 0:
                            cursor = found + len(segment)
                        page = entry.page_for_offset(found if found >= 0 else cursor)
                        if page != entry.page_number:
                            segment_entry = replace(entry, page_number=page)
                    sent = sentence_factory(segment_entry, segment, sentence_counter, paragraph_id)
                    sentences.append(sent)
                    if on_sentence is not None:
                        on_sentence(sent)
                    last_tid = sentence_counter
                    sentence_counter += 1
            else:
                sent = sentence_factory(entry, entry.text, sentence_counter, paragraph_id)
                sentences.append(sent)
                if on_sentence is not None:
                    on_sentence(sent)
                last_tid = sentence_counter
                sentence_counter += 1

            self.last_text_id.append(last_tid)

        return sentences, sentence_counter, paragraph_counter

    @staticmethod
    def build_sections_text(sentences: list[PaperSentence]) -> dict[int, str]:
        """Join sentence texts per ``section_id`` into a section-text map."""
        grouped: dict[int, list[str]] = {}
        for sent in sentences:
            grouped.setdefault(sent.section_id, []).append(sent.text)
        return {k: " ".join(v) for k, v in grouped.items()}
