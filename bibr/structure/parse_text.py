"""Body-text / formula / footnote region handlers for :class:`PDFParser`.

:class:`TextHandlersMixin` accumulates body text with cross-page continuity
(carry-over joins, URL-wrap bridges), buffers footnotes for relocation to
footnote sections, and emits display formulas. Shared state
(``self.assembler``, carry-over, counters) lives on :class:`PDFParser` and
is reached through ``self``.
"""

import logging
import re
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING

from bibr.input.consolidate_text import (
    DOI_URL_CONTEXT_RE,
    _dehyphenate_word_linewraps,
    _wrap_joins,
    clean_formula_text,
    clean_text_content,
    strip_affiliation_markers,
)
from bibr.paper_contents import (
    CanonicalSection,
    PaperSection,
    PaperSentence,
    PaperURLLink,
    Provenance,
)
from bibr.structure.assembler import DeferredText
from bibr.structure.reference_boundaries import SUPPORTING_MATERIAL_RE, terminal_reference_header
from bibr.structure.text_repair import bbox_to_tuple
from bibr.structure.xref_utils import URL_RE
from bibr.utils.text import find_text_links, join_link_across_sentences, normalize_text

if TYPE_CHECKING:
    from bibr.utils.link_targets import LinkTargets

logger = logging.getLogger(__name__)

# Trailing closers that can follow sentence-terminal punctuation: a paragraph
# ending in a quotation ("...study.\"") is finished, not continued.
_TRAILING_CLOSERS = "\"'\u201c\u201d\u2018\u2019\u00ab\u00bb"
# A footnote marker after the period ("samples.$^{1}$", "samples.\u00b9") is
# not a sentence continuation either. LaTeX ``$^{...}$``/``^{...}`` tails and
# literal Unicode superscript runs are stripped before the terminal check.
_TRAILING_SUPERSCRIPT_RE = re.compile(
    r"(?:\$\s*\^\s*\{[^}]*\}\s*\$|\^\{[^}]*\}|[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+)\s*$"
)
# Only this many trailing characters are searched for a superscript tail:
# an end-anchored search over the whole string retries from every position
# of a long superscript run and goes quadratic. Real markers ("$^{1,2,3}$")
# are far shorter; a longer tail is simply left in place (not terminal).
_TRAILING_SUPERSCRIPT_WINDOW = 80
# Minimum width (layout space, 0-1000) of the region a carry-over ends in
# for a join across a barrier: body columns are 280+ wide even in
# three-column layouts; narrower rows are sidebar boxes or figure labels.
_BARRIER_MIN_REGION_WIDTH = 200
# A byline-shaped row is short and unterminated ("Jane Doe^{1,2} and John
# Roe^{3}"); body prose usually ends in terminal punctuation. Only rows of
# this shape are stripped on a sliced front page before its first heading.
_BYLINE_SHAPED_MAX_CHARS = 200
# A region ending in one of these after a word may end in a line wrap. The
# text either side the keep-or-join rule reads (its language, the token).
_WRAP_HYPHENS = frozenset("-‐‑")
_WRAP_CONTEXT_CHARS = 200


class TextHandlersMixin:
    """Content, formula, footnote, URL, and continuity handlers for ``PDFParser``."""

    # Section state shared with HeadingHandlersMixin on PDFParser.
    sections: list[PaperSection]
    _current_section_id: int
    _section_counter: int
    _terminal_reference_tail_section_id: int | None

    def _is_byline_zone(self, page_number: int, text: str = "") -> bool:
        """True when affiliation-marker stripping applies to *text*.

        Stripping runs on front-page text before any heading, as it always
        has: on the absolute first page that is the byline zone of a paper
        whose title was not detected. A sliced front page (``pages=5-12``)
        is usually mid-paper prose whose numeric superscripts are citations,
        so there only a short, unterminated, byline-shaped row is stripped.
        Once the title section opens, bylines keep their markers — the
        marker-to-affiliation link feeds author extraction, and citation
        linking already skips the title section.
        """
        if self._current_section_id != 0 or not self._is_front_page(page_number):
            return False
        if page_number == 1:
            return True
        stripped = text.strip()
        return bool(stripped) and (
            len(stripped) <= _BYLINE_SHAPED_MAX_CHARS and not self._has_terminal_punct(stripped)
        )

    def _handle_content(
        self,
        content: str,
        page_number: int,
        bbox: list | None = None,
        region_meta: dict | None = None,
        *,
        from_ocr: bool = True,
    ) -> None:
        """Accumulate body text, handling cross-page continuity.

        ``from_ocr`` is False for a region read from the PDF text layer; it
        rides along to the sentences (``PaperSentence.from_ocr``).
        """
        text = clean_text_content(content.strip())
        if not text:
            return

        # Strip affiliation markers (e.g. "Author ^{1,2}") from pre-section
        # content on the front page (the author byline zone). These are NOT
        # citation superscripts and would otherwise produce spurious bib
        # xrefs.
        if self._is_byline_zone(page_number, text):
            text = strip_affiliation_markers(text)

        self._start_terminal_back_matter(text, page_number, bbox)

        # Detect table/figure captions that OCR labeled as plain content.
        # Route them through the caption handlers so they get attached to
        # their adjacent table/figure rather than appearing as body text.
        if self._TABLE_CAPTION_RE.match(text) or (
            self._UNPUNCTUATED_TABLE_CAPTION_RE.match(text)
            and self._page_has_float_kind(page_number - 1, {"table"})
        ):
            self._handle_table_caption(text, bbox, page_number, from_ocr=from_ocr)
            return
        if self._FIGURE_CAPTION_RE.match(text):
            self._handle_figure_caption(text, bbox, page_number, from_ocr=from_ocr)
            return

        heading = self._promotable_content_heading(text, region_meta)
        if heading is not None:
            # No flush here: _handle_heading flushes only for a real
            # SECTION_HEADING, so a row demoted back to body/caption can
            # still join the carry-over, across a barrier.
            self._mark_carry_over_barrier()
            self._handle_heading("paragraph_title", heading, page_number, bbox, from_ocr=from_ocr)
            return

        if self._stage_pending_table_label_fragment(
            text, bbox, page_number, region_meta=region_meta, from_ocr=from_ocr
        ):
            return

        self._emit_content_without_promotion(
            text,
            page_number,
            bbox,
            region_meta=region_meta,
            from_ocr=from_ocr,
            _already_cleaned=True,
        )

    def _start_terminal_back_matter(
        self,
        text: str,
        page_number: int,
        bbox: list | None,
    ) -> None:
        """Keep terminal notes and their files out of the bibliography."""
        # A printed heading can already have opened the right section, but a
        # reference-labelled file list would restore the bibliography below it.
        if (
            self.sections
            and self.sections[-1].section_id == self._current_section_id
            and SUPPORTING_MATERIAL_RE.match(text)
            and normalize_text(self.sections[-1].header) == "supporting information"
            and any(self._is_reference_list_section(s.section_id) for s in self.sections)
        ):
            self._terminal_reference_tail_section_id = self._current_section_id
            return
        header = terminal_reference_header(text)
        if (
            self._terminal_reference_tail_section_id == self._current_section_id
            and self.sections
            and self.sections[-1].header == "Keywords"
            and re.match(r"^APPENDIX\b", text)
        ):
            # Keyword lists often have no final period. Keep the next
            # appendix notice out of the last keyword.
            header = "Appendix"
        elif not header or not self._is_reference_list_section(self._current_section_id):
            return

        self._flush_carry_over()
        self._section_counter += 1
        self.sections.append(
            PaperSection(
                section_id=self._section_counter,
                header=header,
                level=1,
                parent_section_id=0,
                provenance=[Provenance(page_no=page_number, bbox=bbox_to_tuple(bbox))],
            )
        )
        self._current_section_id = self._section_counter
        self._terminal_reference_tail_section_id = self._current_section_id
        logger.info("Opened %s after References on page %d", header, page_number)

    def _emit_content_without_promotion(
        self,
        content: str,
        page_number: int,
        bbox: list | None = None,
        *,
        region_meta: dict | None = None,
        from_ocr: bool = True,
        _already_cleaned: bool = False,
        _aligned_sidebar: bool = False,
    ) -> None:
        """Emit body text without allowing it to re-enter heading promotion."""
        text = content if _already_cleaned else clean_text_content(content.strip())
        if not text:
            return

        prov = Provenance(page_no=page_number, bbox=bbox_to_tuple(bbox))

        if self._carry_over.text:
            # Check if this continues the previous text (no terminal punct + lowercase start).
            same_page = self._carry_over.last_page == page_number
            same_section = self._carry_over.section_id == self._current_section_id
            links = getattr(self, "_link_targets", None)
            is_link_wrap = self._is_url_wrap_join(
                self._carry_over.text, text
            ) or self._links_span_regions(self._carry_over.text, text, links)
            crosses_barrier_ok = not self._carry_over.barrier or self._can_cross_barrier(
                text, page_number, is_link_wrap=is_link_wrap
            )
            cross_page_continuation = (
                not same_page
                and same_section
                and (
                    is_link_wrap
                    or _aligned_sidebar
                    or self._starts_with_lowercase(text)
                    or self._is_capitalized_cross_page_continuation(self._carry_over.text, text)
                )
                and (is_link_wrap or self._should_join(self._carry_over.text, text))
                and crosses_barrier_ok
            )
            same_page_join = (
                same_page
                and (is_link_wrap or self._should_join(self._carry_over.text, text))
                and crosses_barrier_ok
            )
            if same_page_join or cross_page_continuation:
                prefix, joiner = self._join_parts(self._carry_over.text, text, links)
                tail = text.lstrip() if joiner == "" else text
                if not same_page and isinstance(self._carry_over.page, int):
                    # Record where this page's text starts so the flushed
                    # sentences are attributed to the page they were printed on
                    # rather than to the page the paragraph started on.
                    if not self._carry_over.page_spans:
                        self._carry_over.page_spans.append((0, self._carry_over.page))
                    self._carry_over.page_spans.append((len(prefix) + len(joiner), page_number))
                self._carry_over.text = prefix + joiner + tail
                self._carry_over.provenance.append(prov)
                self._carry_over.from_ocr = self._carry_over.from_ocr or from_ocr
                # Advance the cursor to the page just appended. Left stale, a
                # third region on the *new* page compares against the page the
                # paragraph started on, computes ``same_page=False``, and is
                # then judged by the stricter cross-page rule — so a
                # capitalised continuation of the same sentence is flushed
                # apart mid-sentence. ``page`` itself stays on the start page:
                # it stamps the flushed entry and seeds ``page_spans[0]``.
                self._carry_over.last_page = page_number
                self._carry_over.barrier = False
                return
            else:
                # Flush the carry-over as complete
                self._flush_carry_over()

        # Check if this text block ends without terminal punctuation
        if not self._has_terminal_punct(text):
            self._carry_over.text = text
            self._carry_over.page = page_number
            self._carry_over.last_page = page_number
            self._carry_over.provenance = [prov]
            self._carry_over.section_id = self._current_section_id
            self._carry_over.region_meta = region_meta
            self._carry_over.from_ocr = from_ocr
        else:
            self._emit_sentences(
                text, page_number, [prov], region_meta=region_meta, from_ocr=from_ocr
            )

    def _handle_formula(
        self,
        content: str,
        page_number: int,
        bbox: list | None = None,
        region_meta: dict | None = None,
        *,
        plain_text: bool = False,
    ) -> None:
        """Process formula content and emit as a display-formula sentence.

        ``plain_text`` marks a formula read from the PDF text layer by the
        text-layer backend: it is kept as printed, since the LaTeX cleanup
        below would read its spacing and symbols as OCR damage.
        """
        self._expire_pending_table_label_fragment()
        text = content.strip()
        if not text:
            return

        if plain_text:
            inner = " ".join(text.split())
        else:
            # Wrap in display math temporarily for clean_formula_text, which
            # expects $$ delimiters to detect \text{} wrappers and broken blocks.
            if not text.startswith("$"):
                text = f"$${text}$$"

            # Clean formulas that are actually garbled OCR or \text{} wrappers.
            # clean_formula_text returns None for broken blocks that should be
            # discarded, or unwrapped plain text for \text{} wrappers.
            cleaned = clean_formula_text(text)
            if cleaned is None:
                return

            # If the formula was unwrapped to plain text (no longer a formula),
            # route it through the normal content handler instead.
            if not cleaned.startswith("$"):
                self._handle_content(cleaned, page_number, bbox, region_meta=region_meta)
                return

            # Strip the $$ delimiters — the is_display_formula flag replaces them.
            inner = cleaned
            if inner.startswith("$$") and inner.endswith("$$"):
                inner = inner[2:-2].strip()

        # Flush carry-over before formula
        self._flush_carry_over()

        # Defer formula so it gets a text_id in document order.
        # needs_segmentation=False: emit as-is, skip the segmenter.
        self.assembler.append(
            inner,
            page_number,
            self._current_section_id,
            needs_segmentation=False,
            is_formula=True,
            provenance=[Provenance(page_no=page_number, bbox=bbox_to_tuple(bbox))],
            region_meta=region_meta,
        )

    def _handle_footnote(self, content: str, page_number: int, *, from_ocr: bool = True) -> None:
        """Store a pending footnote for later conversion to section + sentences."""
        self._expire_pending_table_label_fragment()
        text = content.strip()
        if not text:
            return

        self._mark_carry_over_barrier()
        # Do not flush the carry-over here: a footnote at the bottom of page
        # N (or any non-text region) may sit between the two halves of a
        # paragraph that crosses the page break, and flushing would split it
        # in two. The recorded index accounts for the pending entry, which
        # is appended next, so the xref anchor still lands on the paragraph
        # that will be flushed next.
        # Record (text, page, body_section_id, deferred_text_index).
        # The deferred_text_index lets us find the nearest preceding sentence
        # after segmentation populates real text_ids.
        self._footnotes.record(
            text=text,
            page_number=page_number,
            body_section_id=self._current_section_id,
            deferred_text_index=len(self.assembler) + (1 if self._carry_over.has_pending() else 0),
            from_ocr=from_ocr,
        )

    def _emit_sentences(
        self,
        text: str,
        page_number: int,
        provenance: list[Provenance] | None = None,
        region_meta: dict | None = None,
        page_spans: list[tuple[int, int]] | None = None,
        from_ocr: bool = True,
    ) -> None:
        """Store text for later batch segmentation via :meth:`apply_segmentation`."""
        self.assembler.append(
            text,
            page_number,
            self._current_section_id,
            needs_segmentation=True,
            is_formula=False,
            provenance=provenance,
            region_meta=region_meta,
            page_spans=page_spans,
            from_ocr=from_ocr,
        )

    def _detect_urls(self, sent: PaperSentence) -> None:
        """Find the links printed in a sentence and add each as a PaperURLLink.

        In the reference list only a URL with a scheme counts: an entry's bare
        DOI is a field of the reference, not a link the authors put in the text.
        """
        bare = not self._is_reference_list_section(sent.section_id)
        found = find_text_links(sent.text, bare=bare)
        joined_to = 0
        last = getattr(self, "_last_sentence_link", None)
        if last is not None:
            prev, prev_link, prev_url = last
            if (
                bare  # never in a reference list, where entries end in a link
                and prev.section_id == sent.section_id
                and prev.text_id + 1 == sent.text_id
                and (prev.paragraph_id == sent.paragraph_id or prev.page_number != sent.page_number)
            ):
                # A URL the sentence splitter cut where a line wrap broke it, or
                # a page break split the paragraph at it.
                joined = join_link_across_sentences(prev.text, prev_link, sent.text)
                if joined is not None:
                    prev_url.url, joined_to = joined
        self._last_sentence_link = None
        for link in found:
            if link.start < joined_to:
                continue  # part of the URL the previous sentence ends in
            self.links.append(
                PaperURLLink(
                    url=link.url,
                    section_id=sent.section_id,
                    paragraph_id=sent.paragraph_id,
                    text_id=sent.text_id,
                    # None for a URL printed in full; the printed form for a
                    # scheme-less URL or a bare DOI.
                    link_text=link.link_text,
                    completed=link.link_text is not None,
                    start=link.start,
                    end=link.end,
                )
            )
            self._last_sentence_link = (sent, link, self.links[-1])

    def _is_reference_list_section(self, section_id: int) -> bool:
        """Whether *section_id* is a section headed as the reference list."""
        known = self._reference_list_sections.get(section_id)
        if known is not None:
            return known
        from bibr.structure.section_classifier import _classify_lookup

        section = next((sec for sec in self.sections if sec.section_id == section_id), None)
        if section is None:
            # A caption or footnote section, made after the body was parsed.
            return False
        is_reference_list = section.section_type == CanonicalSection.REFERENCES
        if not is_reference_list:
            section_type, _score = _classify_lookup(normalize_text(section.header))
            is_reference_list = section_type == CanonicalSection.REFERENCES
        self._reference_list_sections[section_id] = is_reference_list
        return is_reference_list

    def _can_cross_barrier(
        self, text: str, page_number: int, *, is_link_wrap: bool = False
    ) -> bool:
        """Whether *text* may join a carry-over across a barrier region.

        A figure, footnote or heading-labelled region between the two rows
        used to end the paragraph outright. Joining across one is only
        trusted for a lowercase continuation (front-matter rows and list
        items end unterminated, and what follows the region is usually a new
        block) of body text on the same or the next page (past a full page
        of figures, the first text is often a continued figure legend): not
        after a bare trailing URL (a reference or masthead DOI), and not from
        a narrow region (a sidebar box or text inside a figure, not a body
        column). An explicit wrapped-URL continuation (*is_link_wrap*) may
        cross a barrier on the same or next page even when the wrapped tail
        starts with uppercase, digits, or URL punctuation.
        """
        carry = self._carry_over
        last_page = carry.last_page
        if isinstance(last_page, int) and page_number - last_page > 1:
            return False
        if is_link_wrap:
            return True
        if not self._starts_with_lowercase(text) or self._ends_with_bare_url(carry.text):
            return False
        last_bbox = carry.provenance[-1].bbox if carry.provenance else None
        return last_bbox is None or last_bbox[2] - last_bbox[0] >= _BARRIER_MIN_REGION_WIDTH

    def _mark_carry_over_barrier(self) -> None:
        """Record that a non-text region interrupted the pending carry-over."""
        if self._carry_over.has_pending():
            self._carry_over.barrier = True

    def _flush_carry_over(self) -> None:
        """Emit any accumulated carry-over text as sentences.

        The carry-over may have been captured before a section change.  In
        that case temporarily restore the originating ``_current_section_id``
        around the emission so the deferred entry records the section the
        text actually belongs to (C6).
        """
        if self._carry_over.text.strip():
            origin_section = self._carry_over.section_id
            if origin_section is not None and origin_section != self._current_section_id:
                saved = self._current_section_id
                try:
                    self._current_section_id = origin_section
                    self._emit_sentences(
                        self._carry_over.text,
                        self._carry_over.page or 1,
                        self._carry_over.provenance,
                        region_meta=self._carry_over.region_meta,
                        page_spans=self._carry_over.page_spans,
                        from_ocr=self._carry_over.from_ocr,
                    )
                finally:
                    self._current_section_id = saved
            else:
                self._emit_sentences(
                    self._carry_over.text,
                    self._carry_over.page or 1,
                    self._carry_over.provenance,
                    region_meta=self._carry_over.region_meta,
                    page_spans=self._carry_over.page_spans,
                    from_ocr=self._carry_over.from_ocr,
                )
        self._carry_over.reset()

    @staticmethod
    def _has_terminal_punct(text: str) -> bool:
        """Return True if text ends with sentence-terminal punctuation.

        Trailing closing quotes/brackets and footnote-superscript tails
        (``$^{1}$``, ``¹``) are stripped first: a paragraph ending
        ``...study."`` or ``...samples.¹`` is finished, not continued.
        """
        stripped = text.rstrip()
        if not stripped:
            return True
        core = stripped
        for _ in range(4):
            tail = _TRAILING_SUPERSCRIPT_RE.search(
                core, max(0, len(core) - _TRAILING_SUPERSCRIPT_WINDOW)
            )
            reduced = (core[: tail.start()] if tail else core).rstrip()
            reduced = reduced.rstrip(_TRAILING_CLOSERS)
            if reduced == core:
                break
            core = reduced
        if not core:
            return True
        if core[-1] in ".?:":
            last_token = core.rsplit(None, 1)[-1]
            if TextHandlersMixin._is_incomplete_url_token(last_token):
                return False
        return core[-1] in ".!?:;)]"

    @staticmethod
    def _is_incomplete_url_token(token: str) -> bool:
        """True when *token* ends at an incomplete URL break (``https:``, ``https://blog.``, ``.../download?``)."""
        lower = token.lower()
        if lower.endswith(("http:", "https:", "http:/", "https:/", "http://", "https://")):
            return True
        if not DOI_URL_CONTEXT_RE.search(token):
            return False
        if token[-1] in "-/?&_%":
            return True
        if token[-1] == "=":
            # A query parameter ending on "key=" is incomplete; base64 padding ("id=MTkzOQ==") is not.
            param = token.rsplit("?", 1)[-1].rsplit("&", 1)[-1]
            if param.count("=") == 1:
                return True
        if token[-1] == ".":
            # Host-separator dot before any path "/" (e.g. "https://blog.", "www.example.").
            for prefix in ("https://", "http://", "www."):
                idx = lower.rfind(prefix)
                if idx >= 0 and "/" not in token[idx + len(prefix) :]:
                    return True
        return False

    @staticmethod
    def _ends_with_bare_url(text: str) -> bool:
        """True when the final token is a complete URL/DOI, not a wrap.

        A region ending ``...at https://osf.io/abc12`` ends its paragraph;
        the next region starts a new one. An incomplete URL wrap (``.../Lak-``,
        ``https://blog.``, ``.../download?``) never matches.
        """
        token = text.rstrip().rsplit(None, 1)[-1] if text.strip() else ""
        if not token or TextHandlersMixin._is_incomplete_url_token(token):
            return False
        if URL_RE.fullmatch(token):
            return True
        return bool(DOI_URL_CONTEXT_RE.search(token))

    @staticmethod
    def _should_join(prev_text: str, next_text: str) -> bool:
        """Heuristic: join two text blocks when prev lacks terminal punct.

        Both lowercase continuations (hyphenation) and capitalized
        continuations (cross-column breaks where the next column starts a
        new clause within the same sentence) are valid joins. The caller
        separately applies stricter guards to cross-page joins.
        """
        if not prev_text or not next_text:
            return False
        if TextHandlersMixin._is_url_wrap_join(prev_text, next_text):
            return True
        if TextHandlersMixin._has_terminal_punct(prev_text):
            return False
        # A bare trailing URL/DOI ends the paragraph unless the next region
        # continues in lowercase: without this, the next paragraph (often in
        # the other column) is glued onto the URL.
        if TextHandlersMixin._ends_with_bare_url(prev_text):
            return TextHandlersMixin._starts_with_lowercase(next_text)
        return True

    @staticmethod
    def _starts_with_lowercase(text: str) -> bool:
        """Return whether the first alphabetic character is lowercase.

        This is deliberately stricter than same-page carry-over joining. It
        repairs clear sentence continuations across page boundaries while
        avoiding accidental joins to a new heading or capitalized paragraph.
        """
        return next((char.islower() for char in text if char.isalpha()), False)

    @staticmethod
    def _is_capitalized_cross_page_continuation(prev_text: str, next_text: str) -> bool:
        """Return whether a capitalized next-page opening continues an unfinished clause/quote.

        Guards against merging separate paragraphs (``An intentionally incomplete
        fragment`` / ``A New Paragraph starts here.``) while allowing genuine mid-phrase
        splits such as unclosed quotations or institutional proper-noun phrases
        (``...of Xi'an`` -> ``Jiaotong University School’’...``).
        """
        prev = prev_text.rstrip()
        nxt = next_text.lstrip()
        if not prev or not nxt:
            return False
        if TextHandlersMixin._has_terminal_punct(prev) or TextHandlersMixin._ends_with_bare_url(
            prev
        ):
            return False
        # Never pull in bullets, numbered items, or float/section labels.
        if re.match(
            r"^(?:[►•●▪▸‣\-–*]|\(?\d{1,3}[.)]\s|(?:Figure|Fig|Table|Section|Appendix)\b)",
            nxt,
        ):
            return False
        # 1. Unclosed opening quotation or parenthesis closed before the first sentence end.
        first_clause = re.split(r"[.!?](?:\s|$)", nxt, maxsplit=1)[0]
        if (
            (prev.count("‘‘") > prev.count("’’") and "’’" in first_clause)
            or (prev.count("“") > prev.count("”") and "”" in first_clause)
            or (prev.count("«") > prev.count("»") and "»" in first_clause)
            or (prev.count("(") > prev.count(")") and ")" in first_clause)
        ):
            return True
        # 2. Trailing lowercase connector (preposition/article/conjunction) or
        # ``<prep> <ProperToken>`` continuing into an institutional/proper noun.
        if re.search(
            r"\b(?:of|in|at|by|from|to|for|with|and|or|the|de|da|do|del|der|von|van|des|du|la|le)$",
            prev,
        ):
            return True
        return bool(
            re.search(
                r"\b(?:of|at|in|from|by|the|for)\s+(?:the\s+)?[A-Z][A-Za-z'’\-]{1,30}$",
                prev,
            )
            and re.search(
                r"^(?:[A-Z][A-Za-z'’\-]+\s+){0,3}"
                r"(?:University|School|College|Hospital|Institute|Academy|Center|Centre|"
                r"Department|Committee|Laboratory|Clinic|Foundation|Ministry|"
                r"Association|Society|Organization|Commission|Corporation|Province|"
                r"District|County|Prefecture)\b",
                nxt,
            )
        )

    @staticmethod
    def _links_span_regions(prev_text: str, next_text: str, links: "LinkTargets | None") -> bool:
        """True when a document link target runs straight across the region break."""
        if not links:
            return False
        prev = prev_text.rstrip()
        nxt = next_text.lstrip()
        if not prev or not nxt:
            return False
        before = prev.rsplit(maxsplit=1)[-1]
        after = nxt.split(maxsplit=1)[0]
        rest = nxt[len(after) :]
        ends = not rest or rest[0] in "\r\n"
        if links.spans(before, after, line_ends=ends):
            return True
        return bool(
            before[-1:] in _WRAP_HYPHENS and links.spans(before[:-1], after, line_ends=ends)
        )

    @staticmethod
    def _join_parts(
        prev_text: str, next_text: str, links: "LinkTargets | None" = None
    ) -> tuple[str, str]:
        """The carry-over text and the joiner to put before *next_text*.

        A word hyphenated at the end of a region ("inter-" / "national" across
        a page or column break) is a line wrap like one inside a region, so it
        follows the same keep-or-join rule (``_dehyphenate_word_linewraps``):
        "international", but "well-known". A link that one of the document's
        link targets (*links*) runs on through joins with no space, and a wrap
        hyphen the target does not have is dropped ("github.com/Betha-" /
        "nyL/DeepKoopman").
        """
        prev = prev_text.rstrip()
        nxt = next_text.lstrip()
        if links and prev and nxt:
            before = prev.rsplit(maxsplit=1)[-1]
            after = nxt.split(maxsplit=1)[0]
            rest = nxt[len(after) :]
            ends = not rest or rest[0] in "\r\n"
            if links.spans(before, after, line_ends=ends):
                return prev, ""
            if before[-1:] in _WRAP_HYPHENS and links.spans(before[:-1], after, line_ends=ends):
                return prev[:-1], ""
        if TextHandlersMixin._is_url_wrap_join(prev_text, next_text):
            return prev, ""
        if prev[-1:] in _WRAP_HYPHENS and nxt[:1].isalpha():
            before = " ".join(prev[-_WRAP_CONTEXT_CHARS:].split())
            after = " ".join(nxt[:_WRAP_CONTEXT_CHARS].split())
            resolved = _dehyphenate_word_linewraps(f"{before}\n{after}")
            if resolved == f"{before[:-1]}-{after}":
                return prev, ""
            if resolved == before[:-1] + after:
                return prev[:-1], ""
        return prev_text, " "

    @staticmethod
    def _is_url_wrap_join(prev_text: str, next_text: str) -> bool:
        """True when the region boundary falls inside a wrapped URL/DOI.

        Handles both hyphenated wraps (``…/Lak-`` + ``ens``, ``Lak`` + ``-ens/…``,
        digit-hyphen-digit) and non-hyphen wraps (``…/olapDiagBhvI`` + ``nfo.do``)
        via :func:`~bibr.input.consolidate_text._wrap_joins`. Such joins must not
        insert the space joiner — it would truncate the URL at detection.
        """
        prev = prev_text.rstrip()
        nxt = next_text.lstrip()
        if not prev or not nxt:
            return False
        hyphen_at_prev_end = prev.endswith("-")
        hyphen_at_next_start = nxt.startswith("-") and len(nxt) > 1 and not nxt[1].isspace()
        if hyphen_at_prev_end or hyphen_at_next_start:
            # Hyphen between digits across the boundary is always literal.
            if hyphen_at_prev_end and prev[-2:-1].isdigit() and nxt[:1].isdigit():
                return True
            if hyphen_at_next_start and prev[-1:].isdigit() and nxt[1:2].isdigit():
                return True
            token_start = max(prev.rfind(" "), prev.rfind("\n"), prev.rfind("\t")) + 1
            return bool(DOI_URL_CONTEXT_RE.search(prev[token_start:]))
        left = prev.rsplit(maxsplit=1)[-1]
        parts = nxt.split(maxsplit=2)
        right = parts[0]
        following = parts[1] if len(parts) > 1 else ""
        return _wrap_joins(left, right, following, reference=False)

    @staticmethod
    def _is_bbox_nearby(
        bbox_a: list | None,
        page_a: int | None,
        bbox_b: list | None,
        page_b: int | None,
        max_gap: int = 200,
    ) -> bool:
        """Check if two regions are close enough for caption–element matching.

        Uses ``bbox_2d`` coordinates (normalised 0–1000) from glmocr regions.
        Returns ``True`` when spatial info is missing so the parser falls back
        to sequential order (preserving legacy behaviour). A malformed box
        (fewer than four coordinates, from bad OCR JSON or a corrupted cache)
        counts as missing, as it does for the region's provenance.
        """
        if page_a is None or page_b is None:
            return True  # missing page info → trust sequential order
        if page_a != page_b:
            return False  # different pages → not nearby
        box_a, box_b = bbox_to_tuple(bbox_a), bbox_to_tuple(bbox_b)
        if box_a is None or box_b is None:
            return True  # no bbox info → trust sequential order

        # Vertical gap between the two bboxes (bbox format: [x1, y1, x2, y2])
        a_top, a_bottom = box_a[1], box_a[3]
        b_top, b_bottom = box_b[1], box_b[3]

        if a_bottom <= b_top:
            vertical_gap = b_top - a_bottom
        elif b_bottom <= a_top:
            vertical_gap = a_top - b_bottom
        else:
            vertical_gap = 0  # overlapping vertically

        return bool(vertical_gap <= max_gap)

    @staticmethod
    def _merge_bboxes(a: list | None, b: list | None) -> list | None:
        """Return the bounding box that encloses both *a* and *b*.

        A malformed box counts as missing, as in ``_is_bbox_nearby``.
        """
        box_a, box_b = bbox_to_tuple(a), bbox_to_tuple(b)
        if box_a is None:
            return None if box_b is None else list(box_b)
        if box_b is None:
            return list(box_a)
        return [
            min(box_a[0], box_b[0]),
            min(box_a[1], box_b[1]),
            max(box_a[2], box_b[2]),
            max(box_a[3], box_b[3]),
        ]

    @staticmethod
    def _is_copyright_notice(text: str) -> bool:
        """Return True if text looks like a copyright or permission notice.

        Publisher copyright blurbs sometimes appear as doc_title regions
        before the actual paper title on page 1.  This heuristic catches
        them so they don't get selected as the paper title.
        """
        lower = text.lower()
        # A real title is unlikely to contain these phrases
        _COPYRIGHT_KEYWORDS = (
            "permission to reproduce",
            "copyright",
            "all rights reserved",
            "licensed under",
            "creative commons",
            "hereby grants",
            "open access",
            "attribution is provided",
            "©",  # copyright symbol
        )
        return any(kw in lower for kw in _COPYRIGHT_KEYWORDS)

    _PUBLISHER_NOISE = frozenset(
        {
            "sage",
            "s sage",
            "sage publications",
            "elsevier",
            "springer",
            "wiley",
            "taylor & francis",
            "frontiers",
        }
    )

    @classmethod
    def _is_publisher_noise(cls, text: str) -> bool:
        """Return True if heading text is a known publisher running-head fragment."""
        return text.lower().strip(" .:") in cls._PUBLISHER_NOISE

    def _make_sentence(
        self,
        entry: DeferredText,
        text: str,
        text_id: int,
        paragraph_id: int,
    ) -> PaperSentence:
        """Build a PDF sentence, attaching source provenance, region_meta and
        whether OCR produced any of the text.

        ``is_display_formula`` reflects the entry flag — always ``False`` for
        segmentable body text, so it is safe to apply uniformly.
        """
        return PaperSentence(
            text_id=text_id,
            text=text,
            section_id=entry.section_id,
            paragraph_id=paragraph_id,
            page_number=entry.page_number,
            is_display_formula=entry.is_formula,
            provenance=list(entry.provenance),
            region_meta=entry.region_meta,
            from_ocr=entry.from_ocr,
            styled_source=self._styled_source(entry),
        )

    def _find_nearest_text_id(
        self,
        deferred_idx: int,
        skip_text_ids: AbstractSet[int] = frozenset(),
        page_limit: int | None = None,
    ) -> int:
        """Find the text_id of the last sentence before a given deferred text position.

        text_ids in *skip_text_ids* (display formulas) are passed over in
        favor of the nearest earlier sentence; the nearest skipped one is
        still returned when nothing else precedes the position — closer
        than the document-start fallback.

        With *page_limit* (the footnote's page), an entry joined across a
        page break resolves to its last sentence printed on or before that
        page, not to a sentence that continues on the next one. An entry
        that starts after that page is passed over, and one without a page
        is used only when no entry printed on or before the page precedes
        the position.
        """
        entries = self.assembler.entries
        skipped_fallback: int | None = None
        pageless_fallback: int | None = None
        for i in range(min(max(0, deferred_idx - 1), len(self._deferred_last_text_id) - 1), -1, -1):
            tid = self._deferred_last_text_id[i]
            if tid is None:
                continue
            page = entries[i].page_number if i < len(entries) else None
            if page_limit is not None and page is not None and page > page_limit:
                continue
            if tid in skip_text_ids:
                if skipped_fallback is None:
                    skipped_fallback = tid
                continue
            if page_limit is not None:
                if page is None:
                    if pageless_fallback is None:
                        pageless_fallback = tid
                    continue
                return self._last_text_id_through_page(i, tid, page_limit, skip_text_ids)
            return tid
        if pageless_fallback is not None:
            return pageless_fallback
        if skipped_fallback is not None:
            return skipped_fallback
        # Fallback: first sentence or 1
        fallback = self.sentences[0].text_id if self.sentences else 1
        logger.warning(
            "No preceding sentence found for footnote at deferred_idx=%d, using text_id=%d",
            deferred_idx,
            fallback,
        )
        return fallback

    def _last_text_id_through_page(
        self,
        entry_index: int,
        last_text_id: int,
        page_limit: int,
        skip_text_ids: AbstractSet[int],
    ) -> int:
        """Last text_id of deferred entry *entry_index* printed on or before *page_limit*.

        Only a cross-page entry (one with ``page_spans``) can hold sentences
        on a later page; any other entry resolves to *last_text_id*. Falls
        back to *last_text_id* when no sentence of the entry qualifies.
        """
        entries = self.assembler.entries
        if entry_index >= len(entries) or not entries[entry_index].page_spans:
            return last_text_id
        first_text_id = 1 + next(
            (tid for tid in reversed(self._deferred_last_text_id[:entry_index]) if tid is not None),
            0,
        )
        best: int | None = None
        for sentence in self.sentences:
            if (
                first_text_id <= sentence.text_id <= last_text_id
                and sentence.text_id not in skip_text_ids
                and sentence.page_number is not None
                and sentence.page_number <= page_limit
                and (best is None or sentence.text_id > best)
            ):
                best = sentence.text_id
        return best if best is not None else last_text_id
