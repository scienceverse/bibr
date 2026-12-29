"""PDF-native parser: converts OCR/text-layer region results → PaperContents.

All PDF and layout-segmented inputs are processed through this parser after
text-layer extraction or OCR.

``json_result`` is a sequence of pages, where each page is a sequence of region
dicts or :class:`~bibr.ocr.types.OcrRegionResult` objects::

    [
        [  # page 1
            {"index": 0, "label": "doc_title", "content": "My Paper", "bbox_2d": [...]},
            {"index": 1, "label": "text", "content": "Some text.", "bbox_2d": [...]},
            ...
        ],
        [  # page 2
            ...
        ],
    ]

Labels are mapped to treatments via ``LABEL_TREATMENT`` which determines how
each region is processed (heading, body text, table, formula, figure, etc.).

The per-region treatment handlers live in cohesive mixins:
:class:`~bibr.structure.parse_headings.HeadingHandlersMixin`,
:class:`~bibr.structure.parse_media.MediaHandlersMixin`, and
:class:`~bibr.structure.parse_text.TextHandlersMixin`. ``PDFParser`` coordinates
the ``_process_page`` dispatch, and running-header marking.
"""

import itertools
import logging
import re
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bibr.config import GlobalSettings
    from bibr.input.pdf_outline import OutlineItem
    from bibr.utils.link_targets import LinkTargets

from bibr.input.consolidate_text import (
    clean_text_content,
    fix_ocr_artifacts,
    strip_affiliation_markers,
)
from bibr.ocr.markup_styles import styled_from_ocr
from bibr.ocr.ref_patterns import (
    alnum_key,
    alnum_text_covered,
    covered_without_edge_fragments,
)
from bibr.ocr.types import OcrRegionResult
from bibr.paper_contents import (
    CANONICAL_SECTION_ALIASES,
    FRONT_MATTER_MASTHEAD_RE,
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
    PaperURLLink,
    PaperXref,
    Provenance,
    RegionSummary,
    is_cover_sheet_label,
    is_exact_front_matter_furniture,
)
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.structure.assembler import DocumentAssembler
from bibr.structure.box_rows import end_rows_with_boxes
from bibr.structure.caption_continuations import (
    find_caption_continuations,
    is_bare_figure_label,
    is_caption_permalink,
    is_paragraph_of_figure,
    stands_directly_under,
)
from bibr.structure.caption_matcher import box_gap
from bibr.structure.float_labels import OTHER_FLOAT_CAPTION_RE, opening_label
from bibr.structure.floats_normalize import (
    merge_figure_panels_with_remap,
    merge_table_continuations_with_remap,
    remap_caption_receipt,
)
from bibr.structure.footnote_buffer import marks_an_author, printed_marker
from bibr.structure.page_break_captions import find_page_break_captions
from bibr.structure.parse_headings import (
    _FRONT_ABSTRACT_HEADING_ALIASES,
    HeadingHandlersMixin,
    _hint_alias_key,
    has_reference_signal,
    is_short_declaration_answer,
)
from bibr.structure.parse_media import (
    declaration_box_rows,
    table_grid,
    table_html_without_last_rows,
    table_note_rows,
)
from bibr.structure.pdf_anchors import keep_link_labels_together
from bibr.structure.peer_reviews import parse_peer_reviews, starts_peer_reviews
from bibr.structure.reference_boundaries import (
    SUPPORTING_MATERIAL_RE,
    bibliographic_entries,
    reference_footnotes,
)
from bibr.structure.section_tree import _is_panel_heading
from bibr.structure.text_repair import (
    bbox_to_tuple,
    is_turned,
    strip_markdown_emphasis,
)
from bibr.structure.xref_utils import URL_RE, detect_caption_xrefs, detect_xrefs
from bibr.utils.inline_markup import join_styled
from bibr.utils.text import (
    OCR_CORRUPTION_MIN_CHARS,
    find_text_links,
    normalize_text,
    ocr_corruption_count,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Label → treatment mapping
# ---------------------------------------------------------------------------
# Each glmocr region label is mapped to one of the treatment categories below.
# Treatment determines how the region content is turned into PaperContents.

LABEL_TREATMENT: dict[str, str] = {
    # headings → PaperSection
    "doc_title": "heading",
    "paragraph_title": "heading",
    # body text → PaperSentence
    "text": "content",
    "content": "content",
    "vertical_text": "content",
    "seal": "content",
    "algorithm": "content",
    # section hints → implicit section + body text
    "abstract": "section_hint",
    "reference": "section_hint",
    "reference_content": "section_hint",
    # footnotes → deferred footnote sections
    "footnote": "footnote",
    "vision_footnote": "footnote",
    # tables → PaperTable (markdown → DataFrame)
    "table": "table",
    # formulas → wrap in $$...$$ and treat as body text
    "display_formula": "formula",
    "inline_formula": "formula",
    "formula": "formula",
    "formula_number": "content",
    # figures → PaperFigure
    "chart": "figure",
    "image": "figure",
    # captions — figure_title is the only caption label PP-DocLayoutV3
    # produces; smart-routed to figure or table handler based on content.
    "figure_title": "caption",
    # structural → metadata (headers/footers)
    "header": "structural",
    "footer": "structural",
    # abandoned → discard silently
    "number": "abandon",
    "header_image": "abandon",
    "footer_image": "abandon",
    "aside_text": "abandon",
}

# Body-text labels eligible for running-header de-duplication. A running
# header misclassified as body text repeats verbatim across pages; demoting it
# keeps page furniture out of section content (notably the References block).
_BODY_TEXT_LABELS: frozenset[str] = frozenset({"text", "content", "vertical_text"})

# Layout labels of reference entries and lists: their text gets the line-break repairs that
# are written for a printed reference (see ``fix_ocr_artifacts``).
_REFERENCE_LABELS: frozenset[str] = frozenset({"reference", "reference_content"})

# Layout labels that a figure caption can carry instead of ``figure_title``.
_CAPTION_LIKE_LABELS: frozenset[str] = frozenset(
    {"text", "content", "footnote", "vision_footnote", "footer"}
)
# All that a caption says when its legend is on another page: "Fig. 2 (See legend
# on previous page.)", "FIGURE 1 | Legend on next page."
_LEGEND_ELSEWHERE_RE = re.compile(
    r"^.{4,30}?\(?(?:see\s+)?(?:legend|caption)\s+(?:is\s+)?on\s+(?:the\s+)?"
    r"(?P<side>next|following|previous|preceding)\s+page\.?\)?\s*$",
    re.IGNORECASE | re.DOTALL,
)

# All that a row at the break of a long table says: "(Continues)", "Continued on next page".
# At the end of a text whose figure stands on another page: "(See figure on next page.)".
_OTHER_PAGE = r"\s+(?:the\s+)?(?:next|following|previous)\s+page"
_CONTINUATION_NOTE_RE = re.compile(
    rf"[(\[]?\s*(?:(?:table\s+)?continu(?:es|ed|a)(?:\s+(?:on|from|to){_OTHER_PAGE})?"
    rf"|see\s+figure\s+on{_OTHER_PAGE})[\s.]*[)\]]?",
    re.IGNORECASE,
)

# Max normalized length of a body region treated as a candidate running
# header. Furniture (banners, footers, watermarks) is short; a real paragraph
# that happens to repeat across pages is longer and must be preserved.
_RUNNING_HEADER_MAX_LEN = 200
# Running heads are page furniture: they sit in the top or bottom margin band.
# ``bbox_2d`` is 0..1000 image space, matching the page-edge test in
# ``parse_media``. A heading in the middle of a column is never furniture,
# however often it repeats.
_RUNNING_HEADER_TOP_Y = 100.0
_RUNNING_HEADER_BOTTOM_Y = 900.0
# How far the boxes of one running head lie apart from page to page.
_SAME_PLACE = 5.0
# How far the box of a table can reach into that of its label.
_TABLE_LABEL_SLACK = 5.0

# A row that opens an abstract or a keyword list, in any language the section
# aliases know: the bare heading ("RÉSUMÉ") or its lead-in ("Key words: …",
# "キーワード：…"). CJK headings are often letter-spaced ("摘 要"), so CJK
# aliases are matched against the row with its spaces removed.
_RECORD_LEAD_IN_ALIASES = {
    *CANONICAL_SECTION_ALIASES[CanonicalSection.ABSTRACT],
    *CANONICAL_SECTION_ALIASES[CanonicalSection.KEYWORDS],
    "palabras claves",
    "schlüsselwörter",
}
_CJK_CHAR_RE = re.compile(r"[\u1100-\u11ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_RECORD_LEAD_IN_END = r"\s*(?:[:：.．—–-]|$)"


def _lead_in_re(aliases: set[str]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(alias) for alias in sorted(aliases, key=len, reverse=True))
    return re.compile(rf"(?:{alternatives}){_RECORD_LEAD_IN_END}", re.IGNORECASE)


_RECORD_LEAD_IN_RE = _lead_in_re(
    {alias for alias in _RECORD_LEAD_IN_ALIASES if not _CJK_CHAR_RE.search(alias)}
)
_CJK_RECORD_LEAD_IN_RE = _lead_in_re(
    {alias for alias in _RECORD_LEAD_IN_ALIASES if _CJK_CHAR_RE.search(alias)}
)


def _opens_record_lead_in(row: str) -> bool:
    """Whether a row is an abstract or keywords heading or lead-in."""
    return bool(
        _RECORD_LEAD_IN_RE.match(row) or _CJK_RECORD_LEAD_IN_RE.match(re.sub(r"\s+", "", row))
    )


# A byline's contact line: an e-mail address or an ORCID.
_RECORD_CONTACT_RE = re.compile(
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\borcid\b|\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b",
    re.IGNORECASE,
)


def _bbox_containment_fraction(inner: list | tuple | None, outer: list | tuple | None) -> float:
    """Fraction of *inner* covered by *outer*; zero for malformed boxes."""
    inner_box = bbox_to_tuple(inner)
    outer_box = bbox_to_tuple(outer)
    if inner_box is None or outer_box is None:
        return 0.0
    ix1, iy1, ix2, iy2 = inner_box
    ox1, oy1, ox2, oy2 = outer_box
    inner_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inner_area <= 0:
        return 0.0
    overlap = max(0.0, min(ix2, ox2) - max(ix1, ox1)) * max(0.0, min(iy2, oy2) - max(iy1, oy1))
    return overlap / inner_area


# Page-margin text (header/footer regions) that is paper text: statements the
# layout model boxed at a column foot are matched by their printed lead-in.
_MARGIN_STATEMENT_RE = re.compile(
    r"(?i)(?:competing|conflicts?|declarations?) of interests?[.:]|competing interests?[.:]"
    r"|supplementary (?:material|information|data)s?[.:]|funding(?: statement)?[.:]"
    r"|financial support[.:]|data(?: and code)? availability(?: statement)?[.:]"
    r"|acknowledge?ments?[.:]|author contributions?[.:]|ethical standards?[.:]"
    r"|ethics statement[.:]|open practices statement[.:]|code availability[.:]"
)
_ARTICLE_DATES_RE = re.compile(
    r"(?i)(?:received|revised|submitted|accepted|published(?: online)?)\s*:.*\b(?:19|20)\d{2}\b"
)
_MARGIN_FURNITURE_RE = re.compile(
    r"(?i)\u00a9|copyright|licen[cs]e|creative ?commons|all rights reserved|published online"
    r"|downloaded from|terms of use|\bissn\b|\bvol(?:ume)?\.?\s*\d|\bpp?\.\s*\d"
    r"|corresponding author|e-?mail|@|\bpage \d|\bdoi:|doi\.org/|open access"
    r"|\b(?:received|accepted|published|revised)\b|citation:|cite this|\beditor|reviewed by"
    r"|keywords?:|journal of|proceedings of"
)
_MARGIN_FOOTNOTE_MARK_RE = re.compile(r"(?:\d{1,2}|[*\u2020\u2021\u00a7\u00b6])\s*(?=[A-Z\u201c])")

# An author note printed inside the abstract's column (Springer's Adis
# journals): it opens with an initialled name, "L. Amezcua" or
# "A. A. Tahami Monfared (\u2709) \u00b7 Q. Zhang", and gives an address.
_AUTHOR_NOTE_NAME = r"[A-Z]\.(?:\s?-?[A-Z]\.)*\s+[A-Z][\w'\u2019-]+(?:\s+[A-Z][\w'\u2019-]+){0,2}"
_AUTHOR_NOTE_LEAD_RE = re.compile(rf"{_AUTHOR_NOTE_NAME}\b")
_AUTHOR_NAME_ONLY_RE = re.compile(rf"{_AUTHOR_NOTE_NAME}")
_AUTHOR_NOTE_EVIDENCE_RE = re.compile(
    r"\u2709|\(&\)|e-?mail|@|\b(?:universit\w*|universida\w*|institut\w*|department|"
    r"d[ée]partement|facult\w*|school|college|hospital|h[ôo]pital|cent(?:re|er)|centro|"
    r"laborator\w*|clinic\w*|inc|ltd|llc|gmbh|corporation)\b",
    re.IGNORECASE,
)
# A lettered heading ("A. Background", "B. Methods") is not a name.
_LETTERED_HEADING_RE = re.compile(
    r"[A-Z]\.\s+(?:background|introduction|objectives?|aims?|purpose|methods?|"
    r"materials|design|setting|participants|results?|findings|discussion|conclusions?|"
    r"interpretation|limitations|funding|keywords?)\b",
    re.IGNORECASE,
)
# Springer prints its supplementary-material note in the same column.
_SUPPLEMENT_NOTE_RE = re.compile(
    r"supplementary information\b.{0,80}\bonline version\b", re.IGNORECASE
)
_MARGIN_WORD_RE = re.compile(r"[^\W\d_]{2,}")
# A table's note under it, boxed as a footer: it holds at least this many words,
_MIN_TABLE_NOTE_FOOTER_WORDS = 6
# starts within this many layout units of the table's left edge,
_TABLE_NOTE_FOOTER_INDENT = 12.0
# and each box from it up to the table is at most this far under the one over it,
_TABLE_NOTE_FOOTER_GAP = 18.0
# a note line read as body text being no taller than this,
_TABLE_NOTE_LINE_HEIGHT = 25.0
# with at most this many boxes between the footer and the table.
_MAX_BOXES_UNDER_TABLE = 4


def _margin_key(text: str) -> str:
    """Header/footer text with digits and spacing folded, for repeat detection."""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text)).strip().lower()


class PDFParser(HeadingHandlersMixin):
    """Parses glmocr ``json_result`` into a :class:`PaperContents` object.

    Sentence segmentation is always deferred — call :meth:`apply_segmentation`
    after :meth:`parse` with externally-produced segments.

    Region-handler behaviour is split across
    :class:`~bibr.structure.parse_headings.HeadingHandlersMixin`,
    :class:`~bibr.structure.parse_media.MediaHandlersMixin`, and
    :class:`~bibr.structure.parse_text.TextHandlersMixin`; this class owns
    the ``_process_page`` dispatch.

    Parameters
    ----------
    json_result : list[list[OcrRegionResult | dict]]
        Pages of OCR'd regions in reading order. The pipeline passes typed
        :class:`~bibr.ocr.types.OcrRegionResult` objects; wire-format dicts
        (frozen eval JSONs, fixtures) are normalized at entry via
        ``OcrRegionResult.from_dict``.
    """

    def __init__(
        self,
        json_result: Sequence[Sequence[OcrRegionResult | dict]],
        outline: "list[OutlineItem] | None" = None,
        *,
        settings: "GlobalSettings | None" = None,
        first_page_index: int = 0,
        link_targets: "LinkTargets | None" = None,
    ) -> None:
        super().__init__(json_result, settings, first_page_index)
        self._init_text(link_targets)
        self._init_media()
        self._init_headings(outline)
        self._repeated_margin_text_cache: frozenset[str] | None = None
        self._sentence_counter = 1
        self._paragraph_counter = 0
        self.layout_hints: list[tuple[str, int]] = []
        self._review_rows: list[str] = []
        # Page size in PDF points (as displayed) by 1-based page number, from
        # the native pass's ``_page_w``/``_page_h``: the frame the export
        # converts 0..1000 layout boxes into (bibr.export.geometry).
        self.page_sizes: dict[int, tuple[float, float]] = {}
        self._clean_region_content: dict[tuple[int, int], str] = {}
        self._sidebar_continuations: dict[tuple[int, int], int] = {}
        self._merged_provenance: dict[tuple, list[Provenance]] = {}
        # Regions whose raw text carried corrupted-OCR control chars (counted
        # pre-strip in _process_page); surfaced as one OCR_CONTROL_CHARS
        # processing warning by parse().
        self._corrupt_region_count = 0
        # Citation-critical regions recovered by OCR after rejecting embedded
        # private-use glyphs. Surfaced as one ordinary processing warning.
        self._native_text_pua_fallback_count = 0
        # Page-level ``reference`` envelopes and the ``reference_content``
        # entries inside them can carry the same text. Whichever side the other
        # already covers is shadowed (see ``_mark_reference_envelopes``).
        self._shadowed_reference_regions: set[tuple[int, int]] = set()
        self._reference_entries: set[tuple[int, int]] = set()
        # The only row of a table on its page, by region (see ``_mark_rows_at_page_breaks``).
        self._rows_at_page_breaks: dict[tuple[int, int], list[str]] = {}
        # Body and note regions that are the caption of a figure next to them
        # (see ``_mark_unmarked_figure_captions``), and all captions that a page break
        # parts from their table or figure (see ``_mark_captions_at_page_breaks``).
        self._unmarked_figure_captions: set[tuple[int, int]] = set()
        # Caption regions continued by other regions (a second column, a title
        # under a bare label), and those continuation regions, which dispatch
        # skips: each caption is parsed as one region (see
        # ``_mark_caption_continuations``).
        self._caption_continuation_parts: dict[tuple[int, int], list[tuple[int, int]]] = {}
        self._caption_continuation_regions: set[tuple[int, int]] = set()
        # Captions that only name the page of the legend, which is their one
        # continuation (see ``_find_legends_elsewhere``).
        self._legends_elsewhere: set[tuple[int, int]] = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def _deferred_texts(self) -> list[tuple[str, int | None, int, bool, bool]]:
        """Legacy 5-tuple view of the deferred-text buffer (read-only).

        The source of truth is :attr:`assembler`; this projection keeps the
        historical ``(text, page, section_id, needs_seg, is_formula)`` contract
        that tests and analysis scripts unpack.
        """
        return [
            (e.text, e.page_number, e.section_id, e.needs_segmentation, e.is_formula)
            for e in self.assembler.entries
        ]

    def _is_abstract_author_note(self, label: str, content: str, page_number: int) -> bool:
        """Is this region an author note printed inside the abstract's column?

        Springer's Adis journals print each author's address, and a
        supplementary-material note, in the same column as a structured
        abstract, between its parts. PP-DocLayoutV3 boxes them as footnotes;
        PP-DocLayoutV4 labels the addresses ``text`` and the bare names
        ``paragraph_title``, so the addresses were read as abstract and a name
        opened a section that took the rest of the abstract with it. Only
        while the abstract is the current section, on its first two pages.

        Numbered addresses under the abstract can also be labelled as
        references. They are a note when they name an institution, carry no
        year, "et al." or DOI, and the printed reference heading is still to come.
        """
        if label not in {"text", "paragraph_title", "reference", "reference_content"}:
            return False
        if page_number > self._first_page_number + 1:
            return False
        current = next(
            (s for s in reversed(self.sections) if s.section_id == self._current_section_id),
            None,
        )
        if current is None or current.level == 0:
            return False
        is_abstract = current.section_id == self._hint_section_lookup.get("abstract") or (
            _hint_alias_key(current.header) in _FRONT_ABSTRACT_HEADING_ALIASES
        )
        if not is_abstract:
            return False
        text = " ".join(content.split())
        if label in {"reference", "reference_content"}:
            return (
                bool(_AUTHOR_NOTE_EVIDENCE_RE.search(text))
                and not has_reference_signal(text)
                and self._printed_reference_heading_follows()
            )
        if label == "paragraph_title":
            return bool(_AUTHOR_NAME_ONLY_RE.fullmatch(text)) and not _LETTERED_HEADING_RE.match(
                text
            )
        if _SUPPLEMENT_NOTE_RE.match(text):
            return True
        return (
            len(text) <= 400
            and bool(_AUTHOR_NOTE_LEAD_RE.match(text))
            and not _LETTERED_HEADING_RE.match(text)
            and bool(_AUTHOR_NOTE_EVIDENCE_RE.search(text))
        )

    def parse(self) -> PaperContents:
        """Run the full parse and return :class:`PaperContents`."""
        # Create root section (section_id=0)
        self.sections.append(
            PaperSection(
                section_id=0,
                header="Root",
                level=0,
                parent_section_id=None,
            )
        )

        self._take_lines_from_margins()
        self._take_headings_from_text()
        self._order_panel_headings()
        self._order_table_labels()
        # Identify running headers across pages so they do not break section
        # structure when the layout model labels them as ``doc_title`` or
        # ``paragraph_title``.
        self._mark_reference_envelopes()
        self._mark_running_headers()
        self._mark_unmarked_figure_captions()
        self._mark_caption_continuations()
        self._mark_rows_at_page_breaks()
        self._mark_captions_at_page_breaks()

        for page_idx, page_regions in enumerate(self.json_result):
            page_number = page_idx + 1  # 1-based
            self._process_page(page_regions, page_number, page_idx=page_idx)

        # A provisional caption fragment with no following table remains body
        # content; replay it before flushing cross-region carry-over.
        self._rollback_pending_table_caption_fragment()
        self._expire_pending_table_label_fragment()

        # Caption ownership and multipart grouping require the complete
        # document. Finalize after provisional table-fragment rollback, but
        # before carry-over flush can mutate region ordering/text state.
        caption_assignment_receipt = self._finalize_media()

        # Flush any remaining carry-over text (routes through _flush_carry_over
        # so the originating section_id is honored — see C6). It was printed before
        # the captions that are put back behind it.
        self._flush_carry_over()

        # A caption candidate that found no owner is otherwise deleted — its
        # text reaches the export only through its figure/table. Put it back as
        # body content before the assembler closes.
        self.replay_unowned_captions(caption_assignment_receipt)

        # Apply the PDF outline (bookmarks) as the authoritative heading
        # hierarchy when enabled — overrides numbering inference for matched
        # headings. Inert when there is no outline or the feature is off.
        self._apply_outline_hierarchy()

        # Collapse per-panel figures and per-page continuation tables before
        # detect_xrefs / create_content_sections consume the ids.
        self.figures, figure_remap = merge_figure_panels_with_remap(self.figures)
        self.tables, table_remap = merge_table_continuations_with_remap(self.tables)

        # Both mergers renumber survivors from 1, discarding the printed-id
        # reservation _finalize_media already froze into the receipt above —
        # an assignment naming "figure:12" would otherwise dangle in a
        # document whose highest figure_id is 1. The keys are namespaced
        # ("figure:" / "table:"), so the two maps cannot collide.
        caption_assignment_receipt = remap_caption_receipt(
            caption_assignment_receipt, {**figure_remap, **table_remap}
        )

        processing_warnings: list[ProcessingWarning] = []
        if self._corrupt_region_count:
            processing_warnings.append(
                ProcessingWarning(
                    WarningCode.OCR_CONTROL_CHARS,
                    f"{self._corrupt_region_count} region(s) contained control characters — "
                    "OCR output is corrupted; section headers and references may be unreliable",
                )
            )
        if self._native_text_pua_fallback_count:
            processing_warnings.append(
                ProcessingWarning(
                    WarningCode.OCR_NATIVE_TEXT_PUA_FALLBACK,
                    f"{self._native_text_pua_fallback_count} region(s) contained private-use "
                    "native text and were recovered with OCR",
                )
            )
        if self._dropped_table_count:
            processing_warnings.append(
                ProcessingWarning(
                    WarningCode.OCR_TABLE_DROPPED,
                    f"{self._dropped_table_count} table region(s) could not be parsed and were "
                    "dropped — table content is missing from the output",
                )
            )

        # Sentences not yet created — caller must invoke
        # apply_segmentation() to populate them.
        reviews, review_texts = parse_peer_reviews(self._review_rows)
        return PaperContents(
            sentences=[],
            sections=self.sections,
            tables=self.tables,
            links=self.links,
            sections_text={},
            figures=self.figures,
            xrefs=[],
            detected_title=self._detected_title,
            title_styled=(
                self._styled_for_text(self._detected_title, None) if self._detected_title else None
            ),
            detected_headers=self.detected_headers,
            detected_footers=self.detected_footers,
            layout_hints=self.layout_hints,
            region_summaries=self.region_summaries,
            reviews=reviews,
            review_texts=review_texts,
            page_sizes=self.page_sizes,
            processing_warnings=processing_warnings,
            structure_validation_issues=self._structure_validation_issues,
            caption_assignment_receipt=caption_assignment_receipt,
        )

    def apply_segmentation(
        self,
        contents: PaperContents,
        all_segments: list[list[str]],
    ) -> None:
        """Populate sentences on *contents* from externally-segmented results.

        Must be called after :meth:`parse`.  *all_segments* must have the
        same length as the number of deferred texts that need segmentation
        (i.e. entries where ``needs_segmentation`` is ``True``).

        Deferred entries that do **not** need segmentation (formulas,
        reference entries) are emitted as single sentences in document
        order without consulting *all_segments*.
        """
        all_segments = end_rows_with_boxes(self.assembler, all_segments)
        if contents.pdf_uri_links:
            all_segments = keep_link_labels_together(
                self.assembler, all_segments, contents.pdf_uri_links
            )
        all_segments = _merge_runin_statement_labels(self.assembler, all_segments)
        # The shared assembler drives emission (validation, seg/pass-through
        # split, text_id/paragraph_id bookkeeping, last_text_id trail). URLs are
        # detected inline per emitted sentence via the on_sentence hook.
        emitted, self._sentence_counter, self._paragraph_counter = self.assembler.emit(
            all_segments,
            sentence_factory=self._make_sentence,
            sentence_counter=self._sentence_counter,
            paragraph_counter=self._paragraph_counter,
            on_sentence=self._detect_urls,
            styled_source=self._styled_source,
        )
        # Styles are keyed by the postprocessed region's box. Once attached,
        # restore the physical boxes so a link in the gap between columns
        # cannot match a sentence spanning both.
        if self._merged_provenance:
            for sentence in emitted:
                sentence.provenance = [
                    source
                    for prov in sentence.provenance
                    for source in self._merged_provenance.get((prov.page_no, prov.bbox), [prov])
                ]
        self.sentences.extend(emitted)
        if self._link_targets:
            # Check the links against the PDF's own link annotations.
            from bibr.structure.annotation_links import add_annotated_links, repair_links

            targets = self._link_targets.uris
            repair_links(self.links, targets, self._is_reference_list_section)
            add_annotated_links(
                self.links, self.sentences, targets, self._is_reference_list_section
            )

        contents.sentences = self.sentences
        contents.links = self.links
        contents.sections_text = DocumentAssembler.build_sections_text(self.sentences)
        contents.xrefs = _filter_caption_self_xrefs(
            self.sentences,
            detect_xrefs(self.sentences, self.tables, self.figures),
            receipt=contents.caption_assignment_receipt,
            region_summaries=self.region_summaries,
        )

        # Sentence/link state was rebuilt; drop any DataFrame caches built from
        # an earlier (empty) state so subsequent reads see the new sentences.
        contents.invalidate_text_caches()

    def _caption_permalinks(self, contents: PaperContents) -> dict[str, str]:
        """Recover a separate DOI line trimmed from an owned caption cluster.

        The DOI may be a separate box or only visible in a larger,
        overlapping copy. Both are intentionally left out of the caption
        prose. Keep the printed URL if the boxes agree on a single target
        and the canonical caption has an unambiguous owner.
        """
        receipt = contents.caption_assignment_receipt
        if not receipt:
            return {}
        owners = {
            a.caption_id: a.object_id
            for a in receipt.assignments
            if a.object_id and not a.ambiguous
        }
        by_object: dict[str, set[str]] = {}
        for i, candidate in enumerate(receipt.candidates):
            if "doi.org/" not in candidate.text.lower():
                continue
            tail = self._TRAILING_DOI_URL_RE.search(candidate.text)
            if not tail:
                continue
            separate = not candidate.text[: tail.start()].strip()
            source = candidate
            if separate:
                if not i or not is_caption_permalink(receipt.candidates[i - 1], candidate):
                    continue
                source = receipt.candidates[i - 1]
            canonical = self._caption_canonical_by_id.get(source.caption_id, source.caption_id)
            if not separate and canonical not in self._caption_display_text_by_id:
                continue
            if owner := owners.get(canonical):
                for link in find_text_links(tail.group(), bare=False):
                    by_object.setdefault(owner, set()).add(link.url)
        return {key: next(iter(urls)) for key, urls in by_object.items() if len(urls) == 1}

    @staticmethod
    def _caption_pages(contents: PaperContents) -> dict[tuple[str, str], int]:
        """(Object id, caption text) → the page that prints the caption.

        A table over several pages can have its caption under the last part.
        """
        pages: dict[tuple[str, str], int] = {}
        if receipt := contents.caption_assignment_receipt:
            for candidate, owner in zip(receipt.candidates, receipt.assignments, strict=True):
                if owner.object_id and candidate.page_number:
                    pages.setdefault((owner.object_id, candidate.text), candidate.page_number)
        return pages

    def _detect_caption_urls(self, sent: PaperSentence, permalink: str | None) -> None:
        self._detect_urls(sent)
        if permalink and permalink not in sent.text:
            # The DOI line isn't in the displayed sentence. Keep the association
            # with this caption, leaving the inline span and label unset.
            self.links.append(
                PaperURLLink(
                    url=permalink,
                    section_id=sent.section_id,
                    paragraph_id=sent.paragraph_id,
                    text_id=sent.text_id,
                )
            )

    def create_content_sections(self, contents: PaperContents) -> None:
        """Create dedicated sections for figures, tables, and footnotes.

        Must be called after :meth:`apply_segmentation`.  Appends new
        sections (type ``fig``, ``table``, ``footnote``) after all body
        sections.  Captions and footnote text become sentences in the
        text table, and what they refer to is detected there.  A footnote
        printed with a mark gets a xref from the sentence before it to its
        text, unless the mark is an author's.

        Preserves the original body ``section_id`` on each figure/table
        so that study-ID propagation can inherit from the correct section.
        """
        caption_from_ocr = self._caption_text_from_ocr()
        caption_pages = self._caption_pages(contents)
        permalinks = self._caption_permalinks(contents)

        # --- Figure sections ---
        for fig in self.figures:
            # Remember the body section where the figure was declared so
            # study-ID propagation can inherit from the correct section.
            fig._body_section_id = fig.section_id

            self._section_counter += 1
            section = PaperSection(
                section_id=self._section_counter,
                header=f"Figure {fig.figure_id}",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.FIGURE,
                synthetic_kind="figure",
            )
            contents.sections.append(section)

            # Update figure to point to its own section
            fig.section_id = self._section_counter

            # Add caption as sentence if present
            if fig.caption:
                self._paragraph_counter += 1
                sent = PaperSentence(
                    text_id=self._sentence_counter,
                    text=fig.caption,
                    section_id=self._section_counter,
                    paragraph_id=self._paragraph_counter,
                    page_number=fig.page_number,
                    from_ocr=caption_from_ocr.get(fig.caption.strip(), True),
                    styled_source=self._styled_for_text(fig.caption, fig.page_number),
                )
                contents.sentences.append(sent)
                self._detect_caption_urls(sent, permalinks.get(f"figure:{fig.figure_id}"))
                self._sentence_counter += 1

        # --- Table sections ---
        for tbl in self.tables:
            # Remember the body section where the table was declared.
            tbl._body_section_id = tbl.section_id

            self._section_counter += 1
            section = PaperSection(
                section_id=self._section_counter,
                header=f"Table {tbl.table_id}",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.TABLE,
                synthetic_kind="table",
            )
            contents.sections.append(section)

            # Update table to point to its own section
            tbl.section_id = self._section_counter

            # Add caption as sentence if present
            if tbl.caption:
                caption_page = caption_pages.get(
                    (f"table:{tbl.table_id}", tbl.caption), tbl.page_number
                )
                self._paragraph_counter += 1
                sent = PaperSentence(
                    text_id=self._sentence_counter,
                    text=tbl.caption,
                    section_id=self._section_counter,
                    paragraph_id=self._paragraph_counter,
                    page_number=caption_page,
                    from_ocr=caption_from_ocr.get(tbl.caption.strip(), True),
                    styled_source=self._styled_for_text(tbl.caption, caption_page),
                )
                contents.sentences.append(sent)
                self._detect_caption_urls(sent, permalinks.get(f"table:{tbl.table_id}"))
                self._sentence_counter += 1

        # --- Footnote sections + xrefs ---
        formula_text_ids = {s.text_id for s in self.sentences if s.is_display_formula}
        # The page after the first one counts as front too: a cover can precede it.
        first_page = min((s.page_number for s in self.sentences if s.page_number), default=1)
        for footnote_num, (
            fn_text,
            fn_page,
            _fn_orig_section,
            fn_deferred_idx,
            fn_from_ocr,
        ) in enumerate(self._footnotes, start=1):
            self._section_counter += 1
            footnote_section_id = self._section_counter
            marker = printed_marker(fn_text)

            section = PaperSection(
                section_id=footnote_section_id,
                header=f"Footnote {footnote_num}",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.FOOTNOTE,
                synthetic_kind="footnote",
                footnote_label=marker,
            )
            contents.sections.append(section)

            # Add footnote text as sentence
            self._paragraph_counter += 1
            sent = PaperSentence(
                text_id=self._sentence_counter,
                text=fn_text,
                section_id=footnote_section_id,
                paragraph_id=self._paragraph_counter,
                page_number=fn_page,
                from_ocr=fn_from_ocr,
                styled_source=self._styled_for_text(fn_text, fn_page),
            )
            contents.sentences.append(sent)
            self._detect_urls(sent)
            self._sentence_counter += 1

            # A note printed without a mark (an author note, or text taken
            # for a note) is referenced from nowhere in the text, so it gets
            # no xref: one would carry an ordinal no reader can see. Nor does
            # the text refer to a note whose mark stands beside an author's name.
            if marker is None or marks_an_author(
                fn_text, front_page=fn_page is not None and fn_page <= first_page + 1
            ):
                continue

            # Find nearest preceding text_id for the xref. Display-formula
            # sentences are skipped: they export as "[equation]" placeholders,
            # so an anchor there points consumers at text they never see
            # (mirrors the detect_xrefs guard).
            nearest_text_id = self._find_nearest_text_id(
                fn_deferred_idx, skip_text_ids=formula_text_ids, page_limit=fn_page
            )

            # Link the note to the sentence before it. bibr does not find the
            # mark in the text, so this is where the reference probably is,
            # and ``contents`` is the mark the note is printed with.
            contents.xrefs.append(
                PaperXref(
                    # The footnote's own text row: the xref's target.
                    xref_id=sent.text_id,
                    xref_type="foot",
                    contents=marker,
                    text_id=nearest_text_id,
                )
            )

        contents.xrefs.extend(detect_caption_xrefs(contents))

        # New figure/table/footnote sections plus their caption/footnote
        # sentences were appended; drop any DataFrame caches so downstream
        # consumers rebuild against the post-mutation state.
        contents.invalidate_text_caches()
        # ``sections_text`` was built in ``apply_segmentation``, before any of
        # these sections existed, and nothing refreshed it — so it stayed
        # permanently stale, missing every caption and footnote section.
        # Consumers that noticed had to rebuild it themselves from
        # ``sentences`` (see ``research_integrity``); consumers that did not
        # silently read an incomplete document.
        contents.sections_text = DocumentAssembler.build_sections_text(contents.sentences)

    # ------------------------------------------------------------------
    # Page processing
    # ------------------------------------------------------------------

    def _is_in_margin_band(self, page_idx: int, region_idx: int) -> bool:
        """True if the region sits in a page's top or bottom margin band.

        A missing bbox is unknown rather than disqualifying — falling back to
        the pre-geometry behaviour keeps genuine furniture demoted on inputs
        whose layout carries no coordinates.
        """
        bbox = bbox_to_tuple(self.json_result[page_idx][region_idx].bbox_2d)
        if bbox is None:
            return True
        _, y1, _, y2 = bbox
        return y1 <= _RUNNING_HEADER_TOP_Y or y2 >= _RUNNING_HEADER_BOTTOM_Y

    def _is_inside_margin_band(self, page_idx: int, region_idx: int) -> bool:
        """True if the whole region lies in a page's top or bottom margin band.

        Stricter than :meth:`_is_in_margin_band`: a paragraph that starts
        near the top of a page touches the band, a banner sits inside it.
        """
        bbox = bbox_to_tuple(self.json_result[page_idx][region_idx].bbox_2d)
        if bbox is None:
            return False
        _, y1, _, y2 = bbox
        return y2 <= _RUNNING_HEADER_TOP_Y or y1 >= _RUNNING_HEADER_BOTTOM_Y

    def _is_heading_of_text(
        self,
        place: tuple[int, int],
        repeats: Sequence[tuple[int, int]],
        *,
        by_height: bool = False,
    ) -> bool:
        """True if a heading (page, index) that can be a running head is none.

        It is set in the type of other headings or, with *by_height*, stands between the
        first and last line of the text. ``repeats`` are the headings with the same text: a
        running head stands at the same place of three pages.
        """
        page_idx, region_idx = place
        region = self.json_result[page_idx][region_idx]
        return (
            self._is_printed_as_heading(region.print_style)
            or (by_height and self._is_between_lines(region))
        ) and len({other[0] for other in repeats if self._same_place(place, other)}) < 3

    def _is_between_lines(self, region: OcrRegionResult) -> bool:
        """True if a box is no higher or lower than the text of most pages."""
        from bibr.structure.margin_lines import limits_of_text

        if self._text_limits is None:
            self._text_limits = limits_of_text(self.json_result)
        top, bottom = self._text_limits
        box = bbox_to_tuple(region.bbox_2d)
        return box is not None and top <= box[1] and box[3] <= bottom

    def _same_place(self, one: tuple[int, int], other: tuple[int, int]) -> bool:
        """True if two regions (page, index) start at the same point of their pages."""
        a, b = (bbox_to_tuple(self.json_result[page][i].bbox_2d) for page, i in (one, other))
        return (
            a is not None
            and b is not None
            and max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= _SAME_PLACE
        )

    def _mark_running_headers(self) -> None:
        """Detect heading regions that are actually per-page running headers.

        Three heuristics together catch the cases the layout model
        confuses:

        1. **Multi-page repeats** — a normalized heading content string
           appearing on ≥2 pages is a running header. Real section
           headers (Methods, References, Discussion) appear exactly once,
           or once per study: one that is set in the type of the headings
           or stands between the lines of the text stays (see
           :meth:`_is_heading_of_text`).

        2. **Extra ``doc_title`` regions** — academic papers have exactly
           one ``doc_title`` (the paper title, on page 1). A ``doc_title`` on
           a later page is usually the layout model misclassifying a
           running-header (page-2+ author line, banner, journal name), and
           is demoted when it has furniture's geometry or text (see
           :meth:`_is_later_doc_title_furniture`) or heads a record of its
           own (see :meth:`_heads_own_record`); a mid-page one is otherwise a
           sidebar heading and stays.

        3. **Headings in the place of a running head** — a heading on a later
           page whose text is the first line of a header, footer or other
           region at the same place of two or more pages, in the margin band.
           A heading that starts the section which the running heads after it
           name stands under their line, and stays. Any other region with the text
           and in the place of the page heads of two other pages is one, too.
        """
        from bibr.structure.section_classifier import _classify_lookup

        # Heuristic 1: multi-page repeats (any heading label).
        seen: dict[str, list[tuple[int, int]]] = {}
        # Heuristic 1b: multi-page repeats among *body-text* regions. A running
        # header GLM-OCR tags ``text`` (e.g. a wide-letter-spaced preprint
        # banner) bypasses the heading-only heuristics and leaks into whatever
        # section is active at the page break — corrupting the References
        # block. Page furniture is short; the length cap keeps a genuine
        # paragraph that happens to repeat from being demoted. A longer
        # region counts only when it lies wholly inside the margin band: a
        # preprint banner (the medRxiv rights, licence and DOI lines run to
        # about 340 chars) that the layout model labels ``text`` on some
        # pages. A manuscript that prints its body twice repeats long
        # paragraphs that start or end in the band.
        seen_body: dict[str, list[tuple[int, int]]] = {}
        # Heuristic 2: track doc_title occurrences so all but the first
        # can be demoted regardless of repetition. Content is kept so
        # copyright blurbs can be excluded from anchoring.
        doc_title_occurrences: list[tuple[int, int, str]] = []
        # Heuristic 3: the first line of every other region inside the margin
        # band, and where it is. The layout model can call a running head a
        # heading on one page and a header or a caption on the others.
        margin_lines: dict[str, list[tuple[int, int]]] = {}

        for page_idx, regions in enumerate(self.json_result):
            for region_idx, region in enumerate(regions):
                native_label = region.native_label
                label = region.label
                effective = native_label if native_label in LABEL_TREATMENT else label
                if (page_idx, region_idx) in self._reference_entries:
                    effective = "reference_content"
                clean_content = fix_ocr_artifacts(
                    region.content,
                    reference=effective in _REFERENCE_LABELS,
                    links=self._link_targets,
                )
                self._clean_region_content[(page_idx, region_idx)] = clean_content
                content = clean_content.strip()
                if not content:
                    continue
                if _CONTINUATION_NOTE_RE.fullmatch(content):
                    self._running_header_regions.add((page_idx, region_idx))
                    continue
                if effective not in (
                    "doc_title",
                    "paragraph_title",
                ) and self._is_inside_margin_band(page_idx, region_idx):
                    line = re.sub(r"\s+", " ", content.splitlines()[0]).lower().strip()
                    margin_lines.setdefault(line, []).append((page_idx, region_idx))
                if effective in _BODY_TEXT_LABELS:
                    normalized = re.sub(r"\s+", " ", content).lower().strip()
                    if normalized and (
                        len(normalized) <= _RUNNING_HEADER_MAX_LEN
                        or self._is_inside_margin_band(page_idx, region_idx)
                    ):
                        seen_body.setdefault(normalized, []).append((page_idx, region_idx))
                    continue
                if effective not in ("doc_title", "paragraph_title"):
                    continue
                # Strip markdown prefix + emphasis so identical text at
                # different layout levels still de-dupes.
                normalized = re.sub(r"^#{1,6}\s*", "", content)
                normalized = strip_markdown_emphasis(normalized).lower()
                normalized = re.sub(r"\s+", " ", normalized).strip()
                if not normalized:
                    continue
                seen.setdefault(normalized, []).append((page_idx, region_idx))
                if effective == "doc_title":
                    doc_title_occurrences.append((page_idx, region_idx, normalized))

        titles = {text for _, _, text in doc_title_occurrences}
        for normalized, occurrences in seen.items():
            # A known section name stays a heading wherever it is printed.
            lines = margin_lines.get(normalized)
            if lines and _classify_lookup(normalized)[0] == CanonicalSection.UNKNOWN:
                self._running_header_regions.update(
                    occ
                    for occ in occurrences
                    if occ[0] != self._first_page_index
                    and len({other[0] for other in lines if self._same_place(occ, other)}) >= 2
                )
            if len({pi for pi, _ in occurrences}) >= 2:
                demoted = occurrences
                # Preserve the first printed title occurrence even when the same text is
                # repeated as a running header on later pages.
                first_page, _ = occurrences[0]
                if (
                    first_page == self._first_page_index
                    and not self._is_copyright_notice(normalized)
                    and not is_exact_front_matter_furniture(normalized)
                    and not FRONT_MATTER_MASTHEAD_RE.match(normalized)
                ):
                    demoted = occurrences[1:]
                # Repetition alone is not evidence: multi-study papers
                # legitimately repeat ``Method``/``Results``/``Participants``
                # per study, and demoting those deletes the heading and folds
                # its body into the preceding section. Require the geometry of
                # actual page furniture, a place above or below the text, and another
                # print than that of the headings.
                demoted = [
                    occ
                    for occ in demoted
                    if self._is_in_margin_band(*occ)
                    and (
                        not self._is_heading_of_text(occ, occurrences, by_height=True)
                        or (normalized in titles and self._heads_own_record(*occ))
                    )
                ]
                if not demoted:
                    continue
                self._running_header_regions.update(demoted)
                logger.debug(
                    "Demoting repeated heading %r as running header (%d of %d occurrences)",
                    normalized,
                    len(demoted),
                    len(occurrences),
                )

        # A running head that the layout model called text or a caption on one page. It
        # stood in a sentence, or was the title of a figure or table.
        for line, places in margin_lines.items():
            if any(line in names for names in CANONICAL_SECTION_ALIASES.values()):
                continue  # the heading itself, as above
            heads = {
                (page_idx, region_idx)
                for page_idx, region_idx in places
                if (region := self.json_result[page_idx][region_idx])
                and LABEL_TREATMENT.get(region.native_label or region.label) == "structural"
            }
            for place in set(places) - heads:
                words = self._clean_region_content[place].split()
                pages = {
                    head[0]
                    for head in heads
                    if self._same_place(place, head)
                    and self._clean_region_content[head].split() == words
                }
                if len(pages - {place[0]}) >= 2:
                    self._running_header_regions.add(place)
        # A manuscript can print its title page again, before the supplement. The byline
        # and the addresses stay on the first page then.
        titled_pages = {
            page
            for first_page, _, title in doc_title_occurrences
            if first_page == self._first_page_index
            for page, _ in (*seen[title], *seen_body.get(title, ()))
        } - {self._first_page_index}
        for occurrences in seen_body.values():
            # Repetition alone is not evidence (see the heading path above): a paper can
            # print a question, a note or a reference twice, also at the edge of a page.
            # A running head stands at the same height of two pages. Rows without a box
            # still fall back to demotion.
            tops = sorted(
                ((bbox_to_tuple(self.json_result[page][i].bbox_2d) or (0.0, 0.0))[1], page, i)
                for page, i in occurrences
                if self._is_in_margin_band(page, i)
            )
            if any(
                page != other and top - above <= _SAME_PLACE
                for (above, page, _), (top, other, _) in itertools.pairwise(tops)
            ):
                self._running_header_regions.update((page, i) for _, page, i in tops)
            if any(page == self._first_page_index for page, _ in occurrences):
                self._running_header_regions.update(
                    occ for occ in occurrences if occ[0] in titled_pages
                )

        # All ``doc_title`` regions after the *real* title are running
        # headers. The anchor is the first doc_title that is not a
        # copyright/permission blurb or a cover-sheet label — publishers
        # sometimes print one above the actual title, and anchoring on it
        # would demote (and lose) the real title. Such lines before the
        # anchor are left alone; ``_handle_heading`` already skips them for
        # title detection.
        anchor = next(
            (
                i
                for i, (_, _, text) in enumerate(doc_title_occurrences)
                if not self._is_copyright_notice(text) and not is_cover_sheet_label(text)
            ),
            0,
        )
        if len(doc_title_occurrences) > anchor + 1:
            # A long title is routinely split across two or three doc_title
            # regions on the same page — a main title and its subtitle, or a
            # line break the layout model kept as separate rows. Those are not
            # running headers: a running head is by definition printed on a
            # LATER page. Demoting same-page continuations truncated the title
            # to its first region.
            anchor_page = doc_title_occurrences[anchor][0]
            self._running_header_regions.update(
                (pi, ri)
                for pi, ri, text in doc_title_occurrences[anchor + 1 :]
                if pi != anchor_page
                and (
                    self._is_later_doc_title_furniture(
                        pi, ri, text, anchor_page, doc_title_occurrences, seen
                    )
                    or self._heads_own_record(pi, ri)
                )
            )

        if self._running_header_regions:
            logger.info(
                "Demoted %d heading regions detected as running headers",
                len(self._running_header_regions),
            )

    def _take_headings_from_text(self) -> None:
        """Give the headings that the layout model took for text a box of their own."""
        from bibr.structure.printed_headings import with_printed_headings

        self.json_result = with_printed_headings(self.json_result, self._first_page_index)

    def _take_lines_from_margins(self) -> None:
        """Label the lines of the text that the layout model put in the margins.

        Their box is empty where that of another text holds them, too.
        """
        from bibr.structure.margin_lines import lines_in_margins

        lines = list(lines_in_margins(self.json_result, self._first_page_index))
        for page_idx, region_idx, label in lines:
            page = list(self.json_result[page_idx])
            line = page[region_idx]
            page[region_idx] = (
                replace(line, label=label, native_label=label)
                if label
                else replace(line, content="")
            )
            self.json_result[page_idx] = page

    def _repeated_margin_texts(self) -> frozenset[str]:
        """Normalised header/footer texts printed on two or more pages."""
        cached = self._repeated_margin_text_cache
        if cached is not None:
            return cached
        pages_of: dict[str, set[int]] = {}
        for page_idx, regions in enumerate(self.json_result):
            for region in regions:
                label = (
                    region.native_label if region.native_label in LABEL_TREATMENT else region.label
                )
                if label in ("header", "footer") and region.content:
                    pages_of.setdefault(_margin_key(region.content), set()).add(page_idx)
        cached = frozenset(key for key, pages in pages_of.items() if len(pages) >= 2)
        self._repeated_margin_text_cache = cached
        return cached

    def _is_rescued_page_margin_text(self, _page_idx: int, label: str, content: str) -> bool:
        """Whether a ``header``/``footer`` region is paper text, not furniture.

        The layout model boxes the last lines of a column as ``footer`` and the
        first lines of a page as ``header``: a Competing-interests or
        Supplementary-material statement at a column foot, a footnote, an
        epigraph. Furniture repeats from page to page (running heads, journal
        lines, DOIs, licences) or carries furniture words; a one-off sentence
        does not.
        """
        text = " ".join(content.split())
        if not text or _margin_key(text) in self._repeated_margin_texts():
            return False
        if _MARGIN_STATEMENT_RE.match(text):
            return True
        if _MARGIN_FURNITURE_RE.search(text):
            return False
        words = _MARGIN_WORD_RE.findall(text)
        marker = _MARGIN_FOOTNOTE_MARK_RE.match(text)
        if marker and (len(words) >= 6 or URL_RE.search(text)):
            return True
        if label == "header":
            return len(words) >= 8 and text[0] in "\u201c\"'"
        return len(words) >= 8 and text[0].isupper() and text[-1] in ".?!)\u201d"

    def _is_table_caption_header(self, page_idx: int, region_idx: int, content: str) -> bool:
        """Whether a ``header`` region is the caption of a table on its page.

        A table that opens a page stands where the other pages have their running
        head, and the layout model can box its caption as one.
        """
        text = " ".join(content.split())
        box = bbox_to_tuple(self.json_result[page_idx][region_idx].bbox_2d)
        if (
            box is None
            or opening_label(text, "table") is None
            or _margin_key(text) in self._repeated_margin_texts()
        ):
            return False
        return any(
            other[1] >= box[1] and min(box[2], other[2]) > max(box[0], other[0])
            for region in self.json_result[page_idx]
            if (region.native_label if region.native_label in LABEL_TREATMENT else region.label)
            == "table"
            and (other := bbox_to_tuple(region.bbox_2d))
        )

    def _is_table_note_footer(self, page_idx: int, region_idx: int, content: str) -> bool:
        """Whether a ``footer`` region is the note of the table right over it.

        The note of a table that ends a page is where the page's foot is, and
        the layout model boxes it, or its last lines, as ``footer``. Page
        furniture repeats from page to page or carries furniture words, and is
        set apart from the table. The note is set from the table's left edge,
        right under the table or under the table's other note lines.
        """
        text = " ".join(content.split())
        if (
            _margin_key(text) in self._repeated_margin_texts()
            or _MARGIN_FURNITURE_RE.search(text)
            or len(_MARGIN_WORD_RE.findall(text)) < _MIN_TABLE_NOTE_FOOTER_WORDS
        ):
            return False
        regions = self.json_result[page_idx]
        footer = regions[region_idx].bbox_2d
        if not footer:
            return False
        box = footer
        for _ in range(_MAX_BOXES_UNDER_TABLE + 1):
            over = [
                (other, bounds)
                for other in regions
                if (bounds := other.bbox_2d)
                and bounds[1] < box[1]
                and -_TABLE_NOTE_FOOTER_GAP <= box[1] - bounds[3] <= _TABLE_NOTE_FOOTER_GAP
                and min(box[2], bounds[2]) - max(box[0], bounds[0])
                > 0.5 * min(box[2] - box[0], bounds[2] - bounds[0])
            ]
            if not over:
                return False
            above, box = max(over, key=lambda item: item[1][3])
            label = above.native_label if above.native_label in LABEL_TREATMENT else above.label
            if label == "table":
                return abs(footer[0] - box[0]) <= _TABLE_NOTE_FOOTER_INDENT
            line = box[3] - box[1] <= _TABLE_NOTE_LINE_HEIGHT
            if label not in ("vision_footnote", "footnote", "footer") and not (
                label == "text" and line
            ):
                return False
        return False

    def _is_later_doc_title_furniture(
        self,
        page_idx: int,
        region_idx: int,
        text: str,
        anchor_page: int,
        doc_title_occurrences: list[tuple[int, int, str]],
        seen: dict[str, list[tuple[int, int]]],
    ) -> bool:
        """Whether a ``doc_title`` on a page after the title's is page furniture.

        A running head, a journal banner or a copyright line sits in the
        margin band, repeats on other pages, or is the title again (the
        article page behind a cover sheet). A ``doc_title`` in the middle of
        a later page that is none of these is a sidebar or box heading ("When
        No Default Is Your Best Option") and stays a heading; demoting it
        dropped the heading and merged the sidebar into the section around it.
        So does one in the type of the paper's headings: a manuscript prints its
        title again over the introduction.
        """
        if self._is_copyright_notice(text):
            return True
        if self._is_heading_of_text((page_idx, region_idx), seen.get(text, ())):
            return False
        if self._is_in_margin_band(page_idx, region_idx):
            return True
        if len({pi for pi, _ in seen.get(text, ())}) >= 2:
            return True
        key = alnum_key(text)
        title_key = alnum_key(
            " ".join(t for pi, _, t in doc_title_occurrences if pi == anchor_page)
        )
        return bool(key and title_key) and (
            alnum_text_covered(key, title_key) or alnum_text_covered(title_key, key)
        )

    def _heads_own_record(self, page_idx: int, region_idx: int) -> bool:
        """Whether a later-page ``doc_title`` heads an article record of its own.

        The article's title in a second language (over its translated
        abstract and keywords, or over the byline again) and the article's
        title page behind a cover sheet are followed on their page by record
        anatomy: an abstract region, an abstract or keywords heading or
        lead-in, or a byline's e-mail or ORCID. A sidebar heading is followed
        by the sidebar's prose. Kept as a heading, such a title opens a second
        title section, and front matter then cannot choose between the two
        records, so it stays demoted as before. The rows read are the body
        rows after it on its page, up to the next ``doc_title``. The
        ``doc_title`` rows directly before and after it are parts of the same
        title (a title split across regions).

        The layout model often takes the text of a manuscript for an abstract.
        So that label alone says nothing below a heading that is set in the
        type of the paper's other headings.
        """
        page = self.json_result[page_idx]
        labels = [
            region.native_label if region.native_label in LABEL_TREATMENT else region.label
            for region in page
        ]
        first, end = region_idx, region_idx + 1
        while first and labels[first - 1] == "doc_title":
            first -= 1
        while end < len(page) and labels[end] == "doc_title":
            end += 1
        in_type = any(self._is_printed_as_heading(part.print_style) for part in page[first:end])
        for row_idx in range(end, len(page)):
            label = labels[row_idx]
            if label == "doc_title":
                return False
            if label == "abstract" and not in_type:
                return True
            if (page_idx, row_idx) in self._running_header_regions or (
                label not in ("abstract", "paragraph_title")
                and LABEL_TREATMENT.get(label) != "content"
            ):
                continue
            row = self._clean_region_content.get((page_idx, row_idx), "")
            row = strip_markdown_emphasis(re.sub(r"^#{1,6}\s*", "", row.strip()))
            row = " ".join(row.split())
            if _opens_record_lead_in(row) or _RECORD_CONTACT_RE.search(row):
                return True
        return False

    def _order_panel_headings(self) -> None:
        """Put the heading of a boxed panel in front of the text printed below it.

        The layout model can list the second column of a panel ("Research in
        context") from the bottom up. The text then goes to the heading of the
        first column, and its own heading stands empty.
        """
        for page_idx, page in enumerate(self.json_result):
            regions = list(page)
            for heading in page:
                box = bbox_to_tuple(heading.bbox_2d)
                if (
                    not box
                    or (heading.native_label or heading.label) != "paragraph_title"
                    or not _is_panel_heading(heading.content or "")
                ):
                    continue
                at = next(i for i, region in enumerate(regions) if region is heading)
                # Only what stands right below it: a body paragraph under the panel
                # is rightly listed before the whole panel. The heading's region can
                # reach a little into that of its text.
                below = min(
                    (
                        (other[1], i)
                        for i, region in enumerate(regions)
                        if (other := bbox_to_tuple(region.bbox_2d))
                        and 2 * other[1] >= box[1] + box[3]
                        and 2 * (min(box[2], other[2]) - max(box[0], other[0]))
                        >= min(box[2] - box[0], other[2] - other[0])
                    ),
                    default=(0.0, at),
                )[1]
                if (
                    below < at
                    and (regions[below].native_label or regions[below].label) in _BODY_TEXT_LABELS
                ):
                    regions.insert(below, regions.pop(at))
            self.json_result[page_idx] = regions

    def _order_table_labels(self) -> None:
        """Put a table's label that has a line of its own before the title and the table.

        An author manuscript prints "Table 2." in the middle of the page, and the
        title and a narrow table below it at the left. The label then passes for
        another column and is listed after the table. On a page printed sideways
        it stands left of both.
        """
        for page_idx, page in enumerate(self.json_result):
            boxes = [bbox_to_tuple(region.bbox_2d) for region in page]
            tables = [i for i, region in enumerate(page) if region.label == "table" and boxes[i]]
            captions = [
                i
                for i, region in enumerate(page)
                if boxes[i]
                and region.content
                and LABEL_TREATMENT.get(region.native_label or region.label) == "caption"
            ]
            named = {
                i
                for i in captions
                if self._TABLE_WORD_CAPTION_RE.match((page[i].content or "").strip())
            }
            order = list(range(len(page)))
            for label in captions:
                box = boxes[label]
                if box is None or not self._BARE_TABLE_LABEL_RE.fullmatch(
                    (page[label].content or "").strip()
                ):
                    continue
                turned = is_turned(box)
                start, end = (0, 2) if turned else (1, 3)
                low, high = (1, 3) if turned else (0, 2)
                # Right below it first, then beside: (another column, distance, table).
                below = [
                    (min(box[high], other[high]) <= max(box[low], other[low]), gap, i)
                    for i in tables
                    if (other := boxes[i])
                    and (gap := other[start] - box[end]) >= -_TABLE_LABEL_SLACK
                ]
                if not below:
                    continue
                # A table that begins under the nearest one belongs to another label.
                nearest = boxes[min(below, key=lambda item: item[1])[2]]
                assert nearest is not None
                table = min(
                    item for item in below if (boxes[item[2]] or nearest)[start] < nearest[end]
                )[2]
                first = max((i for i in tables if i < table), default=-1)
                if any(first < i < table for i in named - {label}):
                    continue  # it has a label of its own
                target = boxes[table]
                assert target is not None
                titles = [
                    i
                    for i in captions
                    if i not in named
                    and (other := boxes[i])
                    and 2 * box[start] <= other[start] + other[end] <= 2 * target[start]
                    and min(other[high], target[high]) > max(other[low], target[low])
                ]
                titles.sort(key=lambda i: (boxes[i] or box)[start])
                if label < table and not titles:
                    continue
                order = [i for i in order if i != label and i not in titles]
                at = order.index(table)
                order[at:at] = [label, *titles]
            self.json_result[page_idx] = [page[i] for i in order]

    def _mark_rows_at_page_breaks(self) -> None:
        """Find single rows that a page break parts from the rest of their table.

        A single row without marked names counts as a label box and is dropped. At the
        foot of a page it holds the names of the table on top of the next page, which lost
        them and its caption. On top of a page it is the last row of the table before.
        """

        def outermost(page_idx: int, order: range) -> int | None:
            page = self.json_result[page_idx]
            for i in order:
                label = page[i].native_label or page[i].label
                if (
                    LABEL_TREATMENT.get(label) not in ("structural", "abandon")
                    and label != "footnote"
                    and (page_idx, i) not in self._running_header_regions
                ):
                    return i if label == "table" else None
            return None

        for page_idx, (page, following) in enumerate(itertools.pairwise(self.json_result)):
            last = outermost(page_idx, range(len(page))[::-1])
            first = outermost(page_idx + 1, range(len(following)))
            if last is None or first is None:
                continue
            above, below = table_grid(page[last]), table_grid(following[first])
            if (len(above) == 1) == (len(below) == 1):
                continue
            if len(above) == 1:
                row, rest, place = above[0], below, (page_idx, last)
            else:
                row, rest, place = below[0], above, (page_idx + 1, first)
            if sum(bool(cell.strip()) for cell in row) < 2:
                continue
            columns = max(map(len, rest), default=0)
            if rest is below and len(row) == columns - 1:
                # The first column has no name, and its empty cell leaves no trace on the page.
                row = ["", *row]
                self._clean_region_content[place] = re.sub(
                    r"<tr\b[^>]*>", r"\g<0><td></td>", self._clean_region_content[place], count=1
                )
            if len(row) == columns:
                self._rows_at_page_breaks[place] = row
                self._tables_cut_after_page.add(page_idx + 1)

    def _mark_reference_envelopes(self) -> None:
        """Shadow whichever of an aggregate reference box and its entries is redundant.

        The layout model can return one ``reference`` box over several entries
        plus ``reference_content`` boxes for some or all of them. The aggregate
        box is shadowed only when the entry boxes inside it already carry its
        text. Otherwise it stays and only the entry boxes whose text it holds
        are shadowed, so an entry without a box of its own is not lost and no
        entry is emitted twice. Shadowed regions keep their region summaries.

        Only entry boxes inside the aggregate box take part. They replace it at
        its place in reading order, where it keys the References section even
        when the OCR stage blanked its text, and a separate short entry
        elsewhere on the page ("PubMed") is never hidden because the aggregate
        box's text happens to contain it. Short lines of a watermark stamp at
        the ends of an entry box do not keep it (``covered_without_edge_fragments``).
        """
        for page_idx, regions in enumerate(self.json_result):
            envelopes = [
                region for region in regions if (region.native_label or region.label) == "reference"
            ]
            footnotes = [
                i
                for i, region in enumerate(regions)
                if (region.native_label or region.label) == "footnote"
            ]
            promoted: set[int] = set()
            if len(footnotes) >= 3:
                enclosed = {
                    i
                    for i in footnotes
                    if any(
                        _bbox_containment_fraction(regions[i].bbox_2d, box.bbox_2d) >= 0.8
                        for box in envelopes
                    )
                }
                promoted = reference_footnotes(regions, enclosed)
                self._reference_entries.update((page_idx, i) for i in promoted)
            children = [
                (child_idx, child)
                for child_idx, child in enumerate(regions)
                if (child.native_label or child.label) == "reference_content"
                or child_idx in promoted
            ]
            for region_idx, region in enumerate(regions):
                if (region.native_label or region.label) != "reference":
                    continue
                # The layout envelope can also wrap a supplementary file
                # list. Its children are ordinary text and a heading mixed
                # with reference_content. Prefer them if they cover it all.
                if SUPPORTING_MATERIAL_RE.match(region.content or ""):
                    parts = [
                        part.content or ""
                        for part in regions
                        if (part.native_label or part.label)
                        in {"paragraph_title", "text", "content", "reference_content"}
                        # The filename list is often narrower than the
                        # introductory line. Require a majority overlap;
                        # matching the aggregate's full text is decisive.
                        and _bbox_containment_fraction(part.bbox_2d, region.bbox_2d) > 0.5
                    ]
                    if parts and alnum_text_covered(
                        alnum_key(region.content), alnum_key(" ".join(parts))
                    ):
                        self._shadowed_reference_regions.add((page_idx, region_idx))
                        continue
                contained = [
                    (child_idx, child)
                    for child_idx, child in children
                    if _bbox_containment_fraction(child.bbox_2d, region.bbox_2d) >= 0.8
                ]
                envelope_text = alnum_key(region.content or "")
                # The aggregate and entry detectors can both fire, while
                # some or all of the individual entries keep a text label.
                # Insist on both geometric and textual containment.
                ordinary = [
                    (i, part)
                    for i, part in enumerate(regions)
                    if (part.native_label or part.label) in {"content", "text"}
                    and len((part.content or "").strip()) >= 30
                    and _bbox_containment_fraction(part.bbox_2d, region.bbox_2d) >= 0.8
                ]
                if ordinary and bibliographic_entries(
                    [(part.content or "").strip() for _, part in contained + ordinary]
                ):
                    ordinary = [
                        (i, part)
                        for i, part in ordinary
                        if alnum_text_covered(alnum_key(part.content or ""), envelope_text)
                    ]
                    contained = sorted(contained + ordinary, key=lambda pair: pair[0])
                    self._reference_entries.update((page_idx, i) for i, _ in ordinary)
                if not contained:
                    continue
                children_text = alnum_key("".join(child.content or "" for _, child in contained))
                # A page-wide envelope can begin or end inside a running
                # head. Those glyphs still have an owner in the margin.
                for part in regions:
                    label = part.native_label or part.label
                    if (
                        label in {"header", "footer"}
                        and part.content
                        and _bbox_containment_fraction(part.bbox_2d, region.bbox_2d) > 0
                    ):
                        margin = alnum_key(part.content)
                        children_text = (
                            margin + children_text if label == "header" else children_text + margin
                        )
                if alnum_text_covered(envelope_text, children_text):
                    self._shadowed_reference_regions.add((page_idx, region_idx))
                    continue
                self._shadowed_reference_regions.update(
                    (page_idx, child_idx)
                    for child_idx, child in contained
                    if alnum_text_covered(alnum_key(child.content or ""), envelope_text)
                    # or once the watermark words around the entry are set aside
                    or covered_without_edge_fragments(child.content or "", envelope_text)
                )

        if self._shadowed_reference_regions:
            logger.info(
                "Shadowing %d duplicate reference region(s)",
                len(self._shadowed_reference_regions),
            )

    def _mark_unmarked_figure_captions(self) -> None:
        """Find figure captions among the body and note regions.

        Some publishers set no mark after the label ("Fig. 3 Survival curves"), so
        the text alone could be a sentence. It is a caption when it stands next to
        a figure that has no caption region, or anywhere on such a figure's page
        when that page has no other caption, and no caption region of the paper
        prints its label.

        A label on a line of its own ("FIGURE 7") can also be boxed apart from the
        caption under it. It is that caption's first line, whatever the layout model
        called it, and at a figure that has no caption also where it called both a note
        or the caption a paragraph of the text.
        """
        labels = {
            opening_label(region.content, "figure")
            for regions in self.json_result
            for region in regions
            if region.label == "figure_title"
        }
        for page_idx, regions in enumerate(self.json_result):
            boxed = [
                (region_idx, region.label, box, region.content)
                for region_idx, region in enumerate(regions)
                if (box := bbox_to_tuple(region.bbox_2d)) is not None
            ]
            captions = [
                box
                for _, label, box, text in boxed
                if label == "figure_title"
                and (opening_label(text, "figure") or OTHER_FLOAT_CAPTION_RE.match(text.strip()))
            ]
            waiting = [
                box
                for _, label, box, text in boxed
                if (label in ("image", "chart") or (label == "table" and not text.strip()))
                and all(box_gap(box, caption) > self._NEARBY_LABEL_GAP for caption in captions)
            ]
            openers = [
                (region_idx, box)
                for region_idx, label, box, text in boxed
                if label in _CAPTION_LIKE_LABELS
                and len(text.split()) > 2
                and opening_label(text, "figure") not in {None, *labels}
            ]
            alone = bool(waiting) and not captions and len(openers) == 1
            self._unmarked_figure_captions.update(
                (page_idx, region_idx)
                for region_idx, box in openers
                if alone
                or any(box_gap(box, figure) <= self._NEARBY_LABEL_GAP for figure in waiting)
            )
            unlabelled = [
                (label, box, text)
                for _, label, box, text in boxed
                if text.strip()
                and not opening_label(text, "figure")
                and not opening_label(text, "table")
            ]
            titles = {
                name: [box for label, box, _ in unlabelled if label == name]
                for name in ("figure_title", "vision_footnote")
            }
            self._unmarked_figure_captions.update(
                (page_idx, region_idx)
                for region_idx, label, box, text in boxed
                if label in _CAPTION_LIKE_LABELS | {"paragraph_title"}
                and is_bare_figure_label(text)
                and (
                    any(stands_directly_under(title, box) for title in titles["figure_title"])
                    or (
                        any(box_gap(box, figure) <= self._NEARBY_LABEL_GAP for figure in waiting)
                        and any(
                            stands_directly_under(note, box) for note in titles["vision_footnote"]
                        )
                    )
                    or any(
                        kind in ("text", "content", "abstract", "figure_title")
                        and is_paragraph_of_figure(box, paragraph, words, waiting)
                        for kind, paragraph, words in unlabelled
                    )
                )
            )

    def _mark_caption_continuations(self) -> None:
        """Find regions that continue an explicit caption (a split caption).

        The detector lives in :mod:`bibr.structure.caption_continuations`.
        Dispatch then parses each caption with its continuations' text and
        box, and skips the continuation regions, so a caption's second column
        is neither replayed into the body, made a footnote, nor joined to the
        paragraph before the figure. Region summaries keep every region.
        """
        self._caption_continuation_parts = find_caption_continuations(
            self.json_result,
            lambda key: self._clean_region_content.get(key, ""),
            lambda region: (
                region.native_label if region.native_label in LABEL_TREATMENT else region.label
            ),
            self._running_header_regions | self._shadowed_reference_regions,
            lambda text: bool(
                self._TABLE_CAPTION_RE.match(text) or self._FIGURE_CAPTION_RE.match(text)
            ),
            self._unmarked_figure_captions,
        )
        for key, legend in self._find_legends_elsewhere().items():
            self._legends_elsewhere.add(key)
            self._caption_continuation_parts[key] = [
                legend,
                *self._caption_continuation_parts.pop(legend, []),
            ]
        self._caption_continuation_regions = {
            key for keys in self._caption_continuation_parts.values() for key in keys
        }

    def _mark_captions_at_page_breaks(self) -> None:
        """Find captions that a page break parts from their table or figure.

        Whatever the layout model called such a line, it is parsed as a caption, together
        with the title under a bare label (see :mod:`bibr.structure.page_break_captions`).
        """
        found = find_page_break_captions(
            self.json_result,
            lambda key: self._clean_region_content.get(key, ""),
            lambda region: (
                region.native_label if region.native_label in LABEL_TREATMENT else region.label
            ),
            self._running_header_regions | self._shadowed_reference_regions,
            self._caption_continuation_parts,
            lambda key: (
                key not in self._rows_at_page_breaks
                and len(table_grid(self.json_result[key[0]][key[1]])) == 1
            ),
        )
        self._page_break_captions = found.captions
        self._unmarked_figure_captions.update(pair.caption for pair in found.captions)
        self._caption_continuation_parts.update(found.titles)
        self._caption_continuation_regions.update(
            key for title in found.titles.values() for key in title
        )

    def _find_legends_elsewhere(self) -> dict[tuple[int, int], tuple[int, int]]:
        """Map each caption that only says "Legend on next page" to that legend.

        A figure that fills its page has its legend on the page before or after.
        The legend opens with the same label, whatever layout took it for. It stays
        where it is when it is the one figure caption of a page and stands at a
        figure there: then the figure takes two pages.
        """

        def captions_a_figure(legend: tuple[int, int]) -> bool:
            page = self.json_result[legend[0]]
            box = bbox_to_tuple(page[legend[1]].bbox_2d)
            return (
                box is not None
                and sum(page_idx == legend[0] for page_idx, _ in captions) == 1
                and any(
                    region.label in ("image", "chart")
                    and (figure := bbox_to_tuple(region.bbox_2d)) is not None
                    and box_gap(box, figure) <= self._NEARBY_LABEL_GAP
                    for region in page
                )
            )

        captions = {
            (page_idx, region_idx): (label, _LEGEND_ELSEWHERE_RE.match(region.content))
            for page_idx, regions in enumerate(self.json_result)
            for region_idx, region in enumerate(regions)
            if (label := opening_label(region.content, "figure"))
        }
        legends = {}
        for (page_idx, region_idx), (label, pointer) in captions.items():
            if pointer is None:
                continue
            page = page_idx + (1 if pointer["side"].lower() in ("next", "following") else -1)
            found = [
                key
                for key, (other, elsewhere) in captions.items()
                if key[0] == page and other == label and elsewhere is None
            ]
            if len(found) == 1 and not captions_a_figure(found[0]):
                legends[(page_idx, region_idx)] = found[0]
        return legends

    def _page_has_float_kind(self, page_idx: int, kinds: set[str]) -> bool:
        """True when *page_idx* (0-based) contains a layout region in *kinds*."""
        if not (0 <= page_idx < len(self.json_result)):
            return False
        return any(
            (region.native_label if region.native_label in LABEL_TREATMENT else region.label)
            in kinds
            for region in self.json_result[page_idx]
        )

    def _is_footnote_caption(self, page_idx: int, text: str) -> bool:
        """Is a footnote region a full caption of a float on its page?

        The layout model reads some captions as notes ("Table 1: Characteristics
        of …" under its table, Frontiers "TABLE 4 Study 2 correlations." /
        "TABLE 4 (Continued)" above it, or a rotated table's caption beside it).
        A note that opens with a table/figure caption pattern is promoted when
        its page has a float of that kind; ordinary notes ("Data are n (%)")
        never match.
        """
        if self._TABLE_CAPTION_RE.match(text) or self._UNPUNCTUATED_TABLE_CAPTION_RE.match(text):
            kinds = {"table"}
        elif self._FIGURE_CAPTION_RE.match(text):
            kinds = {"image", "chart"}
        else:
            return False
        return self._page_has_float_kind(page_idx, kinds)

    def _caption_region_keys(self, key: tuple[int, int]) -> list[tuple[int, int]]:
        """The regions that print a caption: its own, unless that only names the
        page of the legend, and those that continue it."""
        own = [] if key in self._legends_elsewhere else [key]
        return own + self._caption_continuation_parts.get(key, [])

    def _caption_regions(self, key: tuple[int, int]) -> list[OcrRegionResult]:
        return [self.json_result[page][index] for page, index in self._caption_region_keys(key)]

    def _joined_caption_region(
        self, key: tuple[int, int], content: str, bbox: list | None
    ) -> tuple[str, list | None]:
        """A caption region's text and box with its continuations appended."""
        parts = self._caption_continuation_parts.get(key)
        if not parts:
            return content, bbox
        regions = self._caption_regions(key)
        joined = regions[0].content.strip()
        for region, following in itertools.pairwise(regions):
            text = following.content.strip()
            if region.native_text_used and re.search(r"[^\W\d_]-$", joined) and text[:1].islower():
                # In native text, a hyphen at the end of a region was pdfium's mark of a
                # wrapped word (``native_text._resolve_region_hyphens``). Put back, it
                # mends the word like one that is wrapped inside a region.
                joined = f"{joined[:-1]}\x02{text}"
            else:
                joined += f"\n{text}"
        joined = fix_ocr_artifacts(joined, reference=False, links=self._link_targets)
        boxes = [
            box
            for (page, _), region in zip(self._caption_region_keys(key), regions, strict=True)
            # The title of the last line of a page can stand on top of the next page.
            if page == key[0] and (box := bbox_to_tuple(region.bbox_2d)) is not None
        ]
        if boxes and key not in self._legends_elsewhere:
            # A note under the figure belongs to the text of the title over it, not to its box:
            # that would cover all panels of the figure.
            figures = [
                (box[1] + box[3]) / 2
                for region in self.json_result[key[0]]
                if region.label in ("image", "chart") and (box := bbox_to_tuple(region.bbox_2d))
            ]
            boxes = [
                box
                for box in boxes
                if not any(boxes[0][3] <= middle <= box[1] for middle in figures)
            ]
            bbox = [
                min(box[0] for box in boxes),
                min(box[1] for box in boxes),
                max(box[2] for box in boxes),
                max(box[3] for box in boxes),
            ]
        return joined, bbox

    def _joined_caption_styled(self, key: tuple[int, int]) -> str | None:
        """The styled source of a caption region joined with its continuations."""
        return join_styled(
            [
                (region.content.strip(), self._region_styled(region))
                for region in self._caption_regions(key)
            ],
            "\n",
        )

    @staticmethod
    def _region_styled(region: OcrRegionResult) -> str | None:
        """The region's styled source: read from the text layer, or from the
        markers in its OCR text (bibr.ocr.markup_styles)."""
        if region.native_text_used or region.styled is not None:
            return region.styled
        return styled_from_ocr(region.content)

    def _styled_for_text(self, text: str, page: int | None) -> str | None:
        """The styled source of the region that printed *text* (a caption or a
        note, which keep no provenance): the first styled region on *page*
        whose text holds *text*, or else is held by it, as the parts of a joined
        caption are; None when there is none."""
        from bibr.utils.inline_markup import plain_text

        needle = " ".join(text.split())
        if not needle:
            return None
        part = None
        for (region_page, _box), (content, styled) in self._region_styles.items():
            if styled is None or (page is not None and region_page != page):
                continue
            for candidate in (content, plain_text(styled)):
                hay = " ".join(candidate.split())
                if needle in hay:
                    return styled
                if part is None and len(hay) > 20 and hay in needle:
                    part = styled
        return part

    def _recover_declaration_box(
        self, region: OcrRegionResult, page: int, bbox: list | None, region_meta: dict | None
    ) -> bool:
        """Restore declarations at their printed location before table ownership is finalized."""
        grid = region.text_layer_table_rows
        if not grid:
            return False
        keep, rows = declaration_box_rows(grid)
        if not rows:
            return False
        if keep:
            from bs4 import BeautifulSoup

            # Retain spans and styling in the real table's HTML as well as
            # its grid. If the two disagree, leave the original intact.
            html = BeautifulSoup(region.content, "html.parser")
            trs = html.find_all("tr")
            if len(trs) != len(grid) or (region.text_layer_table_header_rows or 0) >= keep:
                return False
            for tr in trs[keep:]:
                tr.decompose()
            self._handle_table(
                str(html),
                page,
                bbox,
                preparsed_rows=grid[:keep],
                preparsed_header_rows=region.text_layer_table_header_rows,
                doubtful=bool(region.text_layer_table_doubtful),
            )
        else:
            from bibr.structure.section_classifier import _classify_lookup

            if not self.sections or self.sections[-1].section_id != self._current_section_id:
                return False
            section, _score = _classify_lookup(normalize_text(self.sections[-1].header))
            if section not in {
                CanonicalSection.OPEN_DATA,
                CanonicalSection.FUNDING,
                CanonicalSection.COI,
            }:
                return False
        for heading, text in rows:
            if heading:
                self._handle_heading("paragraph_title", text, page, bbox, from_ocr=False)
            else:
                self._emit_content_without_promotion(
                    text, page, bbox, region_meta=region_meta, from_ocr=False
                )
                # Individual credit lines often lack terminal punctuation.
                if not keep:
                    self._flush_carry_over()
        return True

    def _split_table_notes(
        self, region: OcrRegionResult, content: str, regions: list[OcrRegionResult]
    ) -> tuple[str, list[list[str]] | None, list[str]]:
        """A table region's HTML and grid without the notes read as its last rows.

        Also returns the notes that still have to be emitted: one that has a
        region of its own on the page (a note set beside a turned table, inside
        the table's box) is emitted from there.
        """
        grid = region.text_layer_table_rows
        if not grid:
            return content, grid, []
        keep, notes = table_note_rows(grid)
        if not notes:
            return content, grid, []
        html = table_html_without_last_rows(content, len(grid), keep)
        if html is None:
            return content, grid, []

        def _letters(text: str) -> str:
            return re.sub(r"\W+", "", text.casefold())

        elsewhere = [
            _letters(other.content or "")
            for other in regions
            if other is not region and other.label != "table"
        ]
        unowned = [
            note
            for note in notes
            if len(_letters(note)) < 20
            or not any(_letters(note)[:80] in printed for printed in elsewhere)
        ]
        # What is left can be the header row alone, which only the markup still
        # tells from a one-row grid.
        header_only = keep < 2 or (region.text_layer_table_header_rows or 0) >= keep
        return html, (None if header_only else grid[:keep]), unowned

    def _finish_declaration_sidebar(self, page_idx: int, region_idx: int) -> None:
        """A narrow front-page column can continue beside the body on page two.

        Layout reads the sidebar before the article title. Its last line must
        not join the title's article-type label. Only follow the sidebar onto
        the next page when another declaration confirms the same column.
        """
        page = self.json_result[page_idx]
        if region_idx + 1 >= len(page):
            return
        box = bbox_to_tuple(page[region_idx].bbox_2d)
        following = bbox_to_tuple(page[region_idx + 1].bbox_2d)
        if (
            not box
            or not following
            or box[2] > 350
            or box[3] < 700
            or following[0] < box[2]
            or following[1] >= box[1]
            or not is_exact_front_matter_furniture(
                self._clean_region_content[(page_idx, region_idx + 1)]
            )
        ):
            return

        next_idx = page_idx + 1
        column = []
        if next_idx < len(self.json_result):
            for i, region in enumerate(self.json_result[next_idx]):
                b = bbox_to_tuple(region.bbox_2d)
                if b and abs(b[0] - box[0]) <= 25 and b[2] <= 350:
                    text = self._clean_region_content[(next_idx, i)].strip()
                    if text and (region.native_label or region.label) in _BODY_TEXT_LABELS:
                        column.append((i, region, text))
        if len(column) >= 2:
            i, tail, text = column[0]
            head, _, answer = self._clean_region_content[(page_idx, region_idx)].partition(":")
            if (
                tail.bbox_2d is not None
                and tail.bbox_2d[1] < 250
                and not is_short_declaration_answer(answer, head)
                and not _MARGIN_STATEMENT_RE.match(text)
                and not re.match(r"^(?:[\w-]+ ){0,3}[\w-]+:", text)
                and _MARGIN_STATEMENT_RE.match(column[1][2])
                and self._should_join(self._carry_over.text, text)
            ):
                self._emit_content_without_promotion(
                    text,
                    next_idx + 1,
                    tail.bbox_2d,
                    from_ocr=not tail.native_text_used,
                    _aligned_sidebar=True,
                )
                self._sidebar_continuations[(next_idx, i)] = self._current_section_id
        self._flush_carry_over()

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
        if (
            self._TABLE_CAPTION_RE.match(text)
            or self._BARE_TABLE_LABEL_RE.fullmatch(text)
            or (
                self._UNPUNCTUATED_TABLE_CAPTION_RE.match(text)
                and self._page_has_float_kind(page_number - 1, {"table"})
            )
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
            self._handle_heading(
                "paragraph_title",
                heading,
                page_number,
                bbox,
                from_ocr=from_ocr,
                print_style=(region_meta or {}).get("print_style"),
            )
            return

        bbox_tuple = bbox_to_tuple(bbox)
        region_styled = (
            self._region_styles.get((page_number, bbox_tuple), (None, None))[1]
            if bbox_tuple is not None
            else None
        )
        run_in = self._split_run_in_subheading(
            content.strip(), region_styled, page_number=page_number, from_ocr=from_ocr
        )
        if run_in is not None:
            run_in_heading, run_in_body, run_in_styled = run_in
            parent_sec = next(
                (
                    s
                    for s in reversed(self.sections)
                    if s.section_id not in self._run_in_section_ids
                    and s.section_id not in self._hint_section_ids
                ),
                None,
            )
            prev_count = len(self.sections)
            self._flush_carry_over()
            self._handle_heading(
                "paragraph_title",
                run_in_heading,
                page_number,
                bbox,
                from_ocr=from_ocr,
            )
            if len(self.sections) > prev_count:
                opened = self.sections[-1]
                self._run_in_section_ids.add(opened.section_id)
                if parent_sec is not None:
                    opened.parent_section_id = parent_sec.section_id
                    opened.level = max(parent_sec.level + 1, 2)
            cleaned_body = clean_text_content(run_in_body)
            if cleaned_body:
                if bbox_tuple is not None:
                    self._region_styles[(page_number, bbox_tuple)] = (
                        cleaned_body,
                        run_in_styled,
                    )
                self._emit_content_without_promotion(
                    cleaned_body,
                    page_number,
                    bbox,
                    region_meta=region_meta,
                    from_ocr=from_ocr,
                    _already_cleaned=True,
                )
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

    def _process_page(
        self, regions: list[OcrRegionResult], page_number: int, page_idx: int
    ) -> None:
        """Process all regions on a single page (``page_idx`` is its 0-based index)."""
        review_page = bool(self._review_rows) or (
            page_number > 1
            and starts_peer_reviews(regions)
            and any(self._is_reference_list_section(s.section_id) for s in self.sections)
        )
        for region_idx, region in enumerate(regions):
            if region.page_w and region.page_h and page_number not in self.page_sizes:
                self.page_sizes[page_number] = (region.page_w, region.page_h)
            label = region.label
            native_label = region.native_label
            if (
                region.native_text_rejection_reason == "private_use"
                and region.native_text_candidate is not None
                and region.content.strip()
                and (native_label or label)
                in {"text", "content", "vertical_text", "reference", "reference_content"}
            ):
                self._native_text_pua_fallback_count += 1
            if ocr_corruption_count(region.content) >= OCR_CORRUPTION_MIN_CHARS:
                self._corrupt_region_count += 1
            key = (page_idx, region_idx)
            content = self._clean_region_content.get(key)
            if content is None:
                effective = native_label if native_label in LABEL_TREATMENT else label
                content = fix_ocr_artifacts(
                    region.content,
                    reference=effective in _REFERENCE_LABELS,
                    links=self._link_targets,
                )
                self._clean_region_content[key] = content
            bbox = region.bbox_2d

            bbox_tuple = bbox_to_tuple(bbox)
            bbox_h = bbox_w = char_dens = est_lh = None
            if bbox_tuple:
                x1, y1, x2, y2 = bbox_tuple
                bbox_h = y2 - y1
                bbox_w = x2 - x1
                area = bbox_h * bbox_w
                if area > 0 and content:
                    char_dens = round(len(content) / area, 4)
                if bbox_h > 0 and content:
                    n_lines = max(1, content.count("\n") + 1)
                    est_lh = round(bbox_h / n_lines, 2)

            region_summary = RegionSummary(
                page=page_number,
                index=region.index,
                label=native_label or label,
                bbox=bbox_tuple,
                font_size=region.font_size,
                font_weight=region.numeric_font_weight,
                font_bold=region.font_bold,
                content=content[:200] if content else None,
                canonical_ocr_content=(
                    content if region.native_text_rejection_reason is not None else None
                ),
                raw_ocr_content=region.raw_content,
                native_text_candidate=region.native_text_candidate,
                native_text_rejection_reason=region.native_text_rejection_reason,
                bbox_height=bbox_h,
                bbox_width=bbox_w,
                char_density=char_dens,
                estimated_line_height=est_lh,
                source=("text_layer" if region.native_text_used else "ocr") if content else None,
                ocr_backend=(region.ocr_consensus or {}).get("chosen_backend"),
                read_as=region.text_layer_kind,
                native_text_edge_cut=bool(region.native_text_used and region.native_text_edge_cut),
                envelope=bool(region.envelope and content and content.count("@") == 1),
            )
            self.region_summaries.append(region_summary)
            self._source_region_index = len(self.region_summaries) - 1
            self._source_of_region[key] = self._source_region_index

            if review_page:
                # Preserve the source regions without assigning reviewer
                # words, links, citations or floats to the article.
                treatment = LABEL_TREATMENT.get(native_label or label, "content")
                if content and treatment not in {"structural", "abandon", "figure"}:
                    self._review_rows.append(content)
                continue

            if bbox_tuple is not None:
                self._region_styles[(page_number, bbox_tuple)] = (
                    content,
                    self._region_styled(region),
                )
                if region.source_boxes:
                    self._merged_provenance[(page_number, bbox_tuple)] = [
                        Provenance(page_number, bbox_to_tuple(box)) for box in region.source_boxes
                    ]
            if key in self._sidebar_continuations:
                region_summary.section_id = self._sidebar_continuations[key] or None
                continue
            if key in self._shadowed_reference_regions or key in self._caption_continuation_regions:
                region_summary.section_id = self._current_section_id or None
                continue
            content, bbox = self._joined_caption_region(key, content, bbox)
            if self._caption_continuation_parts.get(key) and (joined_box := bbox_to_tuple(bbox)):
                self._region_styles[(page_number, joined_box)] = (
                    content,
                    self._joined_caption_styled(key),
                )

            # Prefer native_label for treatment dispatch — glmocr's _map_label()
            # collapses specific labels (e.g. "abstract" → "text"); native_label
            # preserves the original layout detector label.
            effective_label = native_label if native_label in LABEL_TREATMENT else label
            if key in self._reference_entries:
                effective_label = "reference_content"
                # Text-layer crumbs from the line above a numbered entry.
                content = re.sub(r"^[\s.,]+(?=\d{1,3}[.)]\s)", "", content)
            treatment = LABEL_TREATMENT.get(effective_label, "content")
            if effective_label in (
                "vision_footnote",
                "header",
                "footer",
            ) and self._BARE_TABLE_LABEL_RE.fullmatch(content.strip()):
                # Some rotated PMC table labels are emitted as vision
                # footnotes, and a label at the top of a page as a header.
                # Only a bare TABLE label ("TABLE 2", "TABLE IV",
                # "Table S1") is safe to promote; ordinary statistical notes
                # remain footnotes.
                treatment = "table_caption"
            elif key in self._unmarked_figure_captions or (
                effective_label in ("vision_footnote", "footnote")
                and self._is_footnote_caption(page_idx, content.strip())
            ):
                treatment = "caption"
            dispatch_treatment = (
                "structural"
                if (page_idx, region_idx) in self._running_header_regions
                else treatment
            )
            self._prepare_table_caption_state_for_region(dispatch_treatment, content)

            # Region metadata for v4 training feature export and source-region
            # provenance.  Built once per region and threaded through to
            # sentences via _handle_content / _handle_formula /
            # _handle_section_hint (References path).
            region_meta: dict | None = {
                "font_size": region.font_size,
                "font_bold": region.font_bold,
                "is_italic": region.is_italic,
                "print_style": region.print_style,
                # The 0..1000 layout-space box; the export converts it to
                # points on the displayed page (bibr.export.geometry).
                "bbox": list(bbox_tuple) if bbox_tuple else None,
                "region_type": native_label or label or None,
                # This region's RegionSummary key, exported as the ``page`` and
                # ``index`` of its ``extraction.regions`` row. ``index`` is the
                # region's position on the page after OCR post-processing and
                # with_printed_headings renumbered it, which can differ from
                # the layout detector's slot.
                "region_page": region_summary.page,
                "region_index": region_summary.index,
                "list_entry": region.list_entry,
            }

            if treatment == "abandon":
                continue
            if treatment in {
                "content",
                "heading",
                "section_hint",
            } and self._is_abstract_author_note(effective_label, content, page_number):
                # V3 boxes these notes as footnotes; V4 calls them text or a
                # heading, which filed them into the abstract or split it, or
                # references, which opened the reference list on the first page.
                treatment = "footnote"

            # Text read from the PDF text layer is not OCR output: the late
            # cleanup leaves its prose alone (``PaperSentence.from_ocr``).
            from_ocr = not region.native_text_used

            # A brief declaration can be typeset like its heading. It can
            # also recur under another heading, including in the margin.
            if (
                region_idx
                and treatment in {"content", "heading"}
                and self.region_summaries[-2].label in {"doc_title", "paragraph_title"}
                and is_short_declaration_answer(content, self.region_summaries[-2].content or "")
            ):
                self._emit_content_without_promotion(
                    content, page_number, bbox, region_meta=region_meta, from_ocr=from_ocr
                )
                self._flush_carry_over()
                region_summary.section_id = self._current_section_id or None
                continue

            # Demote running headers detected by _mark_running_headers,
            # regardless of how the layout model labeled them (doc_title /
            # paragraph_title heading OR body ``text``). Routing to
            # ``_handle_structural`` keeps the furniture out of section
            # content (so it never pollutes the References block) while
            # preserving it via ``detected_headers``.
            if (page_idx, region_idx) in self._running_header_regions:
                self._running_head_sources.add(self._source_region_index)
                self._handle_structural("header", content)
                continue

            if treatment == "structural" and self._is_rescued_page_margin_text(
                page_idx, effective_label, content
            ):
                # A statement, footnote or epigraph the layout model boxed as
                # page furniture: kept as a footnote so its text is not lost.
                treatment = "footnote"
            elif (
                treatment == "structural"
                and effective_label == "footer"
                and self._is_table_note_footer(page_idx, region_idx, content)
            ):
                # The note of a table that ends the page. Its box can start in
                # the line over it and bring that line's last mark along.
                treatment = "footnote"
                content = content.lstrip(" ,.;:\r\n")
            elif (
                treatment == "structural"
                and effective_label == "header"
                and self._is_table_caption_header(page_idx, region_idx, content)
            ):
                treatment = "caption"
            if treatment == "structural":
                self._handle_structural(effective_label, content)
                continue

            if treatment == "heading":
                # Only a real section boundary flushes (inside
                # _handle_heading); a heading demoted or dropped there leaves
                # a barrier the carry-over can cross only in lowercase.
                self._mark_carry_over_barrier()
                self._handle_heading(
                    effective_label,
                    content,
                    page_number,
                    bbox,
                    from_ocr=from_ocr,
                    print_style=region.print_style,
                )

            elif treatment == "section_hint":
                self._flush_carry_over()
                self._handle_section_hint(
                    effective_label,
                    content,
                    page_number,
                    bbox,
                    region_meta=region_meta,
                    from_ocr=from_ocr,
                )

            elif treatment == "content" and region.list_entry:
                # Without promotion: "COI Conflict of interest" would read as a heading.
                self._flush_carry_over()
                self._emit_content_without_promotion(
                    content, page_number, bbox, region_meta=region_meta, from_ocr=from_ocr
                )
                self._flush_carry_over()

            elif treatment == "content":
                # Dates and grant numbers commonly end without punctuation.
                # Keep separately boxed, labelled front-page fields separate.
                front = self._is_front_page(page_number)
                statement = front and _MARGIN_STATEMENT_RE.match(content.strip())
                previous = self._carry_over.text
                if (
                    front
                    and previous
                    and (
                        (statement and _ARTICLE_DATES_RE.match(previous))
                        or (
                            _MARGIN_STATEMENT_RE.match(previous)
                            and re.match(r"(?i)key\s*words?\s*:", content.strip())
                        )
                    )
                ):
                    self._flush_carry_over()
                self._handle_content(
                    content, page_number, bbox, region_meta=region_meta, from_ocr=from_ocr
                )
                if statement and self._carry_over.text:
                    self._finish_declaration_sidebar(page_idx, region_idx)

            elif treatment == "formula":
                self._handle_formula(
                    content,
                    page_number,
                    bbox,
                    region_meta=region_meta,
                    plain_text=region.formula_source == "text_layer",
                )

            elif treatment == "table":
                if self._recover_declaration_box(region, page_number, bbox, region_meta):
                    region_summary.section_id = self._current_section_id or None
                    continue
                # A full-width table may sit below a two-column sentence whose
                # continuation starts on the next page. Tables do not emit text
                # rows, so keep an unfinished prose carry-over alive across the
                # table; the normal heading/section and continuation guards
                # still prevent unrelated text from being joined.
                table_html, table_rows, table_notes = self._split_table_notes(
                    region, content, regions
                )
                row = self._rows_at_page_breaks.get(key)
                self._handle_table(
                    table_html,
                    page_number,
                    bbox,
                    preparsed_rows=table_rows if row is None else [row],
                    preparsed_header_rows=region.text_layer_table_header_rows,
                    doubtful=bool(region.text_layer_table_doubtful),
                    keep_one_row=row is not None,
                )
                # A note the table's box took in follows the table as any note
                # under a table does.
                for note in table_notes:
                    self._handle_footnote(note, page_number, from_ocr=False)

            elif treatment == "table_caption":
                self._handle_table_caption(content, bbox, page_number, from_ocr=from_ocr)

            elif treatment == "figure":
                # Figures emit no text rows, so they keep an unfinished prose
                # carry-over alive across the region for a cross-page or
                # lowercase continuation (see CarryOverState.barrier).
                self._mark_carry_over_barrier()
                self._handle_figure(
                    page_number,
                    bbox,
                    region.image_b64,
                    source_label=effective_label,
                )

            elif treatment == "caption":
                # Smart route: "Table …" → table caption, else → figure caption
                self._handle_caption(
                    content, bbox, page_number, source_label=effective_label, from_ocr=from_ocr
                )

            elif treatment == "footnote":
                self._handle_footnote(content, page_number, from_ocr=from_ocr)

            region_summary.section_id = self._current_section_id or None

            # Record layout hints for section classification boosts
            if effective_label in (
                "abstract",
                "reference",
                "reference_content",
                "footnote",
                "vision_footnote",
            ) and treatment in {"footnote", "section_hint"}:
                self.layout_hints.append((effective_label, page_number))


_RUNIN_STATEMENT_LABEL_ONLY_RE: re.Pattern[str] | None = None
_CAPTION_PROSE_VERB_RE = re.compile(
    r"^(?:is|are|was|were|has|have|had|can|could|may|might|will|would|shall|should|"
    r"shows?|showed|shown|illustrates?|presents?|depicts?|summarizes?|lists?|reports?|"
    r"compares?|displays?|demonstrates?|reveals?|indicates?|contains?|gives?|provides?|"
    r"describes?|highlights?|outlines?|captures?|confirms?|supports?|suggests?|also|"
    r"clearly|further)\b",
    re.IGNORECASE,
)


def _runin_label_only_pattern() -> re.Pattern[str]:
    global _RUNIN_STATEMENT_LABEL_ONLY_RE
    if _RUNIN_STATEMENT_LABEL_ONLY_RE is None:
        from bibr.extract.integrity_statements import (
            _SECTION_LABEL_WORDS,
            _STATEMENT_LABEL_WORDS,
        )

        with_field = "|".join(_STATEMENT_LABEL_WORDS.values())
        others = "|".join(
            [r"consent (?:for publication|to participate)", *_SECTION_LABEL_WORDS.values()]
        )
        _RUNIN_STATEMENT_LABEL_ONLY_RE = re.compile(
            rf"^\W*(?:(?!consent\b)(?:{with_field})(?:\s+statements?)?\s*[:.—–-]*"
            rf"|(?:{others})(?:\s+statements?)?\s*[:.—–-]+)$",
            re.IGNORECASE,
        )
    return _RUNIN_STATEMENT_LABEL_ONLY_RE


def _merge_runin_statement_labels(
    assembler: DocumentAssembler, segments: list[list[str]]
) -> list[list[str]]:
    """Re-attach a bare run-in statement label to the statement prose it introduces
    when the sentence segmenter splits them inside the same deferred paragraph.

    That is a label a metadata field is read by, or one closed by a mark
    ("Acknowledgments:"). "Authors' contributions" in bold and without a mark is a
    heading of what follows, so it stays a row of its own."""
    pattern = _runin_label_only_pattern()
    result = segments.copy()
    entries = (entry for entry in assembler if entry.needs_segmentation)
    for i, (_entry, parts) in enumerate(zip(entries, segments, strict=False)):
        if len(parts) < 2:
            continue
        joined: list[str] = []
        changed = False
        idx = 0
        while idx < len(parts):
            seg = parts[idx]
            left = seg.rstrip()
            if (
                idx + 1 < len(parts)
                and left
                and not left.endswith((".", "?", "!"))
                and pattern.fullmatch(left.strip())
                and (right := parts[idx + 1].lstrip())
            ):
                joined.append(f"{left} {right}")
                changed = True
                idx += 2
                continue
            joined.append(seg)
            idx += 1
        if changed:
            result[i] = joined
    return result


def _is_caption_self_xref(tail: str) -> bool:
    """Return True when text immediately after a sentence-initial figure/table label reads like a caption."""
    after = tail.lstrip()
    if not after:
        return False
    if after[0] in ":—–|":
        after_sep = after[1:].lstrip()
        return bool(after_sep) and (after_sep[0].isupper() or after_sep[0].isdigit())
    if after[0] == ".":
        after_sep = after[1:].lstrip()
        return bool(after_sep) and (after_sep[0].isupper() or after_sep.lower().startswith("cont"))
    if after.lower().startswith(("cont.", "continued")):
        return True
    if not after[0].isupper():
        return False
    first_words = re.findall(r"[A-Za-z]+", after)[:5]
    return bool(first_words) and not any(_CAPTION_PROSE_VERB_RE.match(word) for word in first_words)


def _is_caption_provenance_sentence(
    sent: PaperSentence,
    unowned_boxes: set[tuple[int | None, tuple[float, ...]]],
    unowned_texts: set[str],
    caption_region_boxes: set[tuple[int | None, tuple[float, ...]]],
) -> bool:
    """Return True when *sent* came from an unowned caption candidate or caption region."""
    for prov in sent.provenance or ():
        if prov.bbox is not None:
            key = (prov.page_no if prov.page_no is not None else sent.page_number, tuple(prov.bbox))
            if key in unowned_boxes or key in caption_region_boxes:
                return True
    norm = " ".join(sent.text.split()).casefold()
    return bool(norm) and (
        norm in unowned_texts
        or any(
            len(cand) >= 12 and (norm.startswith(cand) or cand.startswith(norm))
            for cand in unowned_texts
        )
    )


def _filter_caption_self_xrefs(
    sentences: list[PaperSentence],
    xrefs: list[PaperXref],
    *,
    receipt=None,
    region_summaries: list[RegionSummary] | None = None,
) -> list[PaperXref]:
    """Drop self-referential xrefs triggered at offset 0 of unowned caption lines."""
    if not xrefs:
        return xrefs
    unowned_boxes: set[tuple[int | None, tuple[float, ...]]] = set()
    unowned_texts: set[str] = set()
    if receipt is not None:
        for cand, assign in zip(receipt.candidates, receipt.assignments, strict=True):
            if assign.object_id is not None:
                continue
            if cand.bbox is not None:
                unowned_boxes.add((cand.page_number, tuple(cand.bbox)))
            if cand.text and cand.text.strip():
                unowned_texts.add(" ".join(cand.text.split()).casefold())
    caption_region_boxes: set[tuple[int | None, tuple[float, ...]]] = set()
    if region_summaries:
        for region in region_summaries:
            if (
                region.label in ("figure_title", "table_title", "caption")
                and region.bbox is not None
            ):
                caption_region_boxes.add((region.page, tuple(region.bbox)))

    if not unowned_boxes and not unowned_texts and not caption_region_boxes:
        return xrefs

    by_id = {sent.text_id: sent for sent in sentences}
    filtered: list[PaperXref] = []
    for xref in xrefs:
        if xref.start == 0 and xref.end is not None and xref.xref_type in ("figure", "table"):
            sent = by_id.get(xref.text_id)
            if (
                sent is not None
                and _is_caption_provenance_sentence(
                    sent, unowned_boxes, unowned_texts, caption_region_boxes
                )
                and _is_caption_self_xref(sent.text[xref.end :])
            ):
                continue
        filtered.append(xref)
    return filtered
