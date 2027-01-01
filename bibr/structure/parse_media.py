"""Table / figure / caption region handlers for :class:`PDFParser`.

:class:`MediaHandlersMixin` owns caption accounting end to end: collecting
candidates, de-duplicating overlaps, grouping panel evidence and
continuation tables, assigning captions to floats globally, reserving
printed ids, and replaying unowned captions as body text.
"""

import html as html_lib
import logging
import re
from bisect import bisect_left
from collections.abc import Sequence
from typing import Literal, NamedTuple

import pandas as pd

from bibr.ocr.table_headers import flatten_dataframe_columns
from bibr.ocr.types import OcrRegionResult
from bibr.paper_contents import (
    CaptionAssignment,
    CaptionAssignmentReceipt,
    CaptionCandidate,
    PaperFigure,
    PaperFigurePart,
    PaperTable,
    PaperTablePart,
    Provenance,
    RegionSummary,
)
from bibr.structure.caption_matcher import (
    Box,
    CaptionTarget,
    _horizontal_overlap,
    _vertical_gap,
    _vertical_overlap,
    assign_captions,
    box_gap,
    box_union,
)
from bibr.structure.figure_groups import figure_groups, single_figure_regions
from bibr.structure.float_images import composite_panel_image
from bibr.structure.float_labels import (
    LABEL,
    OTHER_FIGURE_WORD,
    OTHER_FLOAT_CAPTION_RE,
    OTHER_TABLE_WORD,
    SUPPLEMENT_WORD,
    TABLE_CAPTION_OPENER,
    FloatKind,
    caption_label,
    is_bare_label,
    is_continuation_caption,
    named_otherwise,
    normalize_label,
    opening_label,
    reserved_numeric_id,
)
from bibr.structure.floats_normalize import (
    _EDITORIAL_COLOPHON_TABLE_RE,
    _continuation_pieces,
    _header_key,
    _is_synthetic_int_columns,
    _stack_frames,
    demote_continuation_table_headers,
)
from bibr.structure.footnote_buffer import printed_marker
from bibr.structure.html_table import HtmlParserName, html_table_frame, resolved_html_parser
from bibr.structure.page_break_captions import PageBreakCaption, RegionKey
from bibr.structure.pdf_state import PDFParserState
from bibr.structure.text_repair import bbox_to_tuple, is_turned
from bibr.utils.frame_html import frame_html
from bibr.validation import IssueSeverity, ValidationIssue

logger = logging.getLogger(__name__)

_CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
#: How much of the table regions that are left out one message names.
_DROPPED_REGIONS_NAMED = 5
_DROPPED_WORDS_SHOWN = 60


def _cell_words(markup: str) -> str:
    """The words in the cells of a table region, on one line."""
    cells = " ".join(re.sub(r"<[^>]*>", " ", cell) for cell in _CELL_RE.findall(markup))
    return " ".join(html_lib.unescape(cells).split())


def dropped_tables_message(dropped: Sequence[tuple[int, str]]) -> str:
    """Say where table regions were left out and quote them: some are no tables at all."""
    named = []
    for page, words in dropped[:_DROPPED_REGIONS_NAMED]:
        if len(words) > _DROPPED_WORDS_SHOWN:
            words = words[:_DROPPED_WORDS_SHOWN].rsplit(" ", 1)[0] + "…"
        named.append(f"page {page} (“{words}”)" if words else f"page {page}")
    count = "1 table region" if len(dropped) == 1 else f"{len(dropped)} table regions"
    more = len(dropped) - len(named)
    return (
        f"{count} could not be read as a table and {'was' if len(dropped) == 1 else 'were'} "
        f"left out: {', '.join(named)}" + (f" and {more} more" if more else "")
    )


# A markdown cell separator is a pipe that is not backslash-escaped, which is
# how GFM (and OCR following it) writes a literal "|" inside a cell.
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
# Leading numeric/statistic cell text used to stop multi-row spanner header
# promotion before data rows (e.g. "57 (20/37)", "<.001", "-0.71", "1679 (54.65)").
# Excludes hyphenated header words ("3-month follow-up", "2-way") and
# confidence-interval column labels ("95% CI", "90% CrI").
_TABLE_DATA_CELL_RE = re.compile(
    r"^\s*[-+\u2212\u2013<>≤≥~≈]?\s*(?:\d[\d,]*\.?\d*|\.\d+)"
    r"(?:\s*(?:%(?!\s*(?:CI|CrI|confidence|credible)\b)|±|\(|\[|/|"
    r"(?:\u2013|-)(?=\s*[\d.\-+]|$)|to\b|\*|†|‡|$))",
    re.IGNORECASE,
)
_SPAN_INT_RE = re.compile(r"\s*\+?(\d+)")
_MAX_SPANNER_HEADER_DEPTH = 4

_CREDIT_HEADING = re.compile(r"authors?[’']? contributions?:?", re.I)
_DECLARATION_HEADING = re.compile(
    r"acknowledg(?:e)?ments?|funding|competing interests?|conflicts? of interest|"
    r"data availability(?: statement)?|availability of data(?: and materials)?",
    re.I,
)


def _reaches_into(box: Box | None, other: Box | None) -> bool:
    """Does at least a third of *box* lie in *other*?"""
    if box is None or other is None:
        return False
    width = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
    height = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
    return 3 * width * height >= (box[2] - box[0]) * (box[3] - box[1]) > 0


def _same_names(first: Sequence[str], second: Sequence[str]) -> bool:
    """Do two table parts have the same column names (header keys)?

    A word can stand in the next column of a shorter part, and a name can be cut off at
    the edge of the table.
    """
    return "".join(first) == "".join(second) or all(
        a == b or (a and b and (a.startswith(b) or b.startswith(a)))
        for a, b in zip(first, second, strict=True)
    )


def table_grid(region: OcrRegionResult) -> list[list[str]]:
    """The rows of a table region as they were read, the marked names first."""
    if region.text_layer_table_rows:
        return region.text_layer_table_rows
    frame = html_table_frame(region.content)
    if frame is None:
        return []
    names = frame.columns
    levels = 0 if isinstance(names, pd.RangeIndex) else names.nlevels
    rows = [list(map(str, names.get_level_values(k))) for k in range(levels)]
    return rows + frame.values.tolist()


def declaration_box_rows(grid: list[list[str]]) -> tuple[int, list[tuple[bool, str]]]:
    """Split a text-layer table into a retained grid and declarations in reading order.

    A list of credit roles can be mistaken for a table. A real table (e.g.
    abbreviations) can also extend into several declarations below it. A
    spanning cell is repeated across columns by the table recognizer.
    """
    if len(grid) < 4:
        return 0, []
    # Wider grids qualify only if *every* row is a single piece of text
    # repeated across a span or padded with empty cells.
    wide = any(len(row) > 2 for row in grid)
    cells = []
    for row in grid:
        values = list(dict.fromkeys(s.strip() for s in row if s.strip()))
        if wide and len(values) > 1:
            return 0, []
        cells.append(values)
    lines = [" ".join(row) for row in cells]
    authors = next((i for i, line in enumerate(lines) if _CREDIT_HEADING.fullmatch(line)), None)
    if authors is None or _EDITORIAL_COLOPHON_TABLE_RE.search(" ".join(lines)):
        return 0, []
    headings = {i for i, line in enumerate(lines) if _DECLARATION_HEADING.fullmatch(line)}
    headings.add(authors)
    if authors <= 1:
        # A first sentence may belong to the preceding availability section.
        if sum(len(row) == 2 for row in cells) * 2 >= len(grid):
            return 0, []
        roles = lines[authors + 1 :]
        if sum(bool(re.match(r"^[A-Za-z][A-Za-z –—-]{2,44}:\s+\S", s)) for s in roles) < 3:
            return 0, []
        start = 0
    else:
        # Split an actual table only at a sequence of stand-alone headings
        # followed by prose, with no tabular rows interspersed.
        start = min(headings)
        if (
            start < 2
            or len(headings) < 3
            or not any("availability" in lines[i].lower() for i in headings)
            or any(len(row) > 1 for row in cells[start:])
            or any(i + 1 >= len(lines) or i + 1 in headings for i in headings)
        ):
            return 0, []
    result = []
    for i, line in enumerate(lines[start:], start):
        if i in headings:
            result.append((True, line.replace("’", "'").rstrip(":")))
            continue
        if match := re.match(r"^(conf\s*licts? of interest)\b[: ]*", line, re.I):
            # A ligature sometimes leaves a spurious space inside "conflicts".
            result.append((True, re.sub(r"(?i)(conf)\s+(licts?)", r"\1\2", match[1])))
            line = line[match.end() :]
        if line:
            appendix = bool(re.fullmatch(r"(?:multimedia )?appendix \d+", line, re.I))
            result.append((appendix, line))
    return start, result


# The note under a figure or table whose title stands over it: "Note. Error bars show ...".
_FLOAT_NOTE_RE = re.compile(r"\W*notes?\b", re.I)

# A table note says what it is with its first word ...
_TABLE_NOTE_LABEL_RE = re.compile(r"(?:abbreviations?|notes?|nota|sources?)\s*[:.]\s*\S", re.I)
# ... or opens with the mark the cells point to it with: a symbol, or one of the
# first letters set before a sentence ("a At least two of ...").
_TABLE_NOTE_MARK_RE = re.compile(
    r"[*\u2020\u2021\u00a7\u00b6#]{1,3}\s*(?=[A-Za-z])|[a-h]\s+(?=[A-Z])"
)
_MIN_MARKED_NOTE_WORDS = 4


def _opens_table_note(text: str) -> bool:
    if _TABLE_NOTE_LABEL_RE.match(text):
        return True
    return bool(_TABLE_NOTE_MARK_RE.match(text)) and len(text.split()) >= _MIN_MARKED_NOTE_WORDS


def table_note_rows(grid: list[list[str]]) -> tuple[int, list[str]]:
    """Split the notes read as a table's last rows off its grid.

    A note set right under its table, with nothing between them the layout
    model takes for an edge, ends up inside the table's box. The recognizer
    reads it as a last row that spans the table, so its text fills every column
    it spans. Returns how many leading rows are the table, and the notes under
    them in order; ``(len(grid), [])`` when the table ends in no note.

    Only the rows at the foot of the table that hold a single text are looked
    at, from the first of them that opens as a note does. A spanning row inside
    the table is a group heading, and one at its foot that opens as no note (a
    line of fit statistics, a total) is the table's own.
    """
    if len(grid) < 2 or max(len(row) for row in grid) < 2:
        return len(grid), []
    foot: dict[int, str] = {}
    start = len(grid)
    while start > 1:
        values = list(dict.fromkeys(s.strip() for s in grid[start - 1] if s and s.strip()))
        if len(values) != 1:
            break
        start -= 1
        foot[start] = values[0]
    first = next((i for i in range(start, len(grid)) if _opens_table_note(foot[i])), None)
    if first is None:
        return len(grid), []
    notes: list[str] = []
    for i in range(first, len(grid)):
        if notes and not _opens_table_note(foot[i]):
            # A note's own next line, read as a row of its own.
            notes[-1] = f"{notes[-1]} {foot[i]}"
        else:
            notes.append(foot[i])
    return first, notes


def table_html_without_last_rows(html: str, rows: int, keep: int) -> str | None:
    """A table's HTML cut down to its first *keep* of *rows* rows.

    None when the markup has another number of rows than the grid it was read
    with, when a cell of a kept row reaches down into the rows that go, or
    when all that would be left is a single row of plain cells, which is no
    table.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    trs = soup.find_all("tr")
    if len(trs) != rows or not 1 <= keep < rows:
        return None
    for at, tr in enumerate(trs[:keep]):
        for cell in tr.find_all(["td", "th"]):
            if at + _parse_span_attr(cell.get("rowspan")) > keep:
                return None
    if keep == 1 and trs[0].find("th") is None:
        return None
    for tr in trs[keep:]:
        tr.decompose()
    return str(soup)


def _parse_span_attr(raw: object) -> int:
    if raw is None:
        return 1
    m = _SPAN_INT_RE.match(str(raw))
    return int(m.group(1)) if m else 1


def _infer_spanner_header_depth(html: str, *, parser: HtmlParserName = "lxml") -> int:
    """Count leading header rows in an HTML table that lacks ``<thead>``/``<th>``.

    OCR engines (e.g. PaddleOCR-VL) emit ``<table><tr><td>...`` with
    ``colspan``/``rowspan`` for multi-level spanner headers ("Pressure" over
    "β", "OR", "p") without ``<thead>`` or ``<th>``. When row 0 carries at
    least one column spanner (``colspan > 1``) alongside another cell, walk
    down through the spanned sub-header rows while they remain non-numeric
    labels. Returns ``1`` for ordinary single-header tables.
    """
    if "colspan" not in html.lower():
        return 1
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, parser)
    tbl = soup.find("table")
    if tbl is None or tbl.find("thead") is not None or tbl.find("th") is not None:
        return 1
    trs = tbl.find_all("tr", recursive=False)
    if not trs:
        tbody = tbl.find("tbody")
        trs = tbody.find_all("tr", recursive=False) if tbody is not None else tbl.find_all("tr")
    if len(trs) < 3:
        return 1
    r0_cells = trs[0].find_all(["td", "th"], recursive=False)
    if len(r0_cells) < 2:
        return 1
    has_colspan = False
    max_rs = 1
    for cell in r0_cells:
        if _parse_span_attr(cell.get("colspan")) > 1:
            has_colspan = True
        rs = _parse_span_attr(cell.get("rowspan"))
        if 1 < rs <= _MAX_SPANNER_HEADER_DEPTH:
            max_rs = max(max_rs, rs)
    if not has_colspan:
        return 1
    cand_depth = max(max_rs, 2)
    depth = 1
    row_idx = 1
    limit = min(len(trs) - 1, _MAX_SPANNER_HEADER_DEPTH)
    while row_idx < min(cand_depth, limit):
        cells = trs[row_idx].find_all(["td", "th"], recursive=False)
        non_empty = [txt for c in cells if (txt := c.get_text(" ", strip=True))]
        if not non_empty:
            break
        # A single-cell row spanning multiple columns (e.g. a full-width
        # section divider like "Primary Outcome" or "Theory of mind Measure")
        # begins the table body, not another header tier.
        if len(cells) == 1 and _parse_span_attr(cells[0].get("colspan")) > 1:
            break
        data_like = sum(1 for txt in non_empty if _TABLE_DATA_CELL_RE.match(txt))
        if data_like / len(non_empty) >= 0.25:
            break
        depth = row_idx + 1
        row_has_colspan = False
        for cell in cells:
            if _parse_span_attr(cell.get("colspan")) > 1:
                row_has_colspan = True
            rs = _parse_span_attr(cell.get("rowspan"))
            if 1 < rs <= _MAX_SPANNER_HEADER_DEPTH:
                cand_depth = max(cand_depth, row_idx + rs)
        if row_has_colspan and len(cells) >= 2:
            cand_depth = max(cand_depth, row_idx + 2)
        row_idx += 1
    return depth


class _TableNote(NamedTuple):
    """A potential table row with a known position and the full footnote text."""

    source_index: int
    bbox: Box
    text: str
    record_index: int | None


class _CaptionFragment(NamedTuple):
    """A provisional caption and the information needed to replay it as prose."""

    label: tuple[str, list | None, int, str]
    content: str
    bbox: list | None
    page: int
    region_meta: dict | None
    source_label: str
    source_index: int
    from_ocr: bool


class MediaHandlersMixin(PDFParserState):
    """Table, figure, and caption handlers for ``PDFParser``."""

    # Regex to detect table/figure captions embedded in *content* regions.
    # A separator (":", ".", dash, or "|") is REQUIRED here so prose like
    # "Table 7 shows the results." is not misrouted as a caption.  The pipe
    # covers backends that emit "Table 1 | Caption".  Case-insensitive.
    #
    # The id may be hierarchical ("Table 7.5: Descriptives"), so it consumes
    # its own dotted parts BEFORE the separator alternation, and a "." only
    # separates when it is not a decimal point.  Without that lookahead the
    # regex is satisfied by the decimal in ordinary prose — "Table 7.5 shows
    # the results" reads as id "7" + separator "." + caption "5 shows the
    # results" — and ``_handle_content`` then re-routes that sentence into
    # caption ownership, dropping it from the body text entirely.
    #
    # The id is any printed label (``bibr.structure.float_labels.LABEL``):
    # "Table S2:", "Figure A1.", "TABLE IV.", "Supplementary Table 4:".
    #
    _TABLE_CAPTION_RE = re.compile(
        rf"^({SUPPLEMENT_WORD}?{TABLE_CAPTION_OPENER}{LABEL}\s*(?:[:–\-—|]|\.(?!\d)).*)$",
        re.IGNORECASE | re.DOTALL,
    )
    # Unpunctuated table captions printed without a separator after the number
    # (e.g. Ubiquity Press "Table 1 Mixed Models…", Springer "Table 2 Binary
    # probit model", Frontiers "TABLE 4 Study 2 correlations." /
    # "TABLE 4 (Continued)").  The case-sensitive leading capital (or
    # continuation marker) separates them from prose ("Table 1 shows…",
    # "Supplementary Table S8 depicts…"), and callers additionally require a
    # table region on the same page.
    _UNPUNCTUATED_TABLE_CAPTION_RE = re.compile(
        rf"^({SUPPLEMENT_WORD}?{TABLE_CAPTION_OPENER}{LABEL}\s+"
        r"(?:(?-i:[A-Z])|\(?\s*cont(?:(?:inued|inuation|['’]d|d)\b|\.)).*)$",
        re.IGNORECASE | re.DOTALL,
    )
    _FIGURE_CAPTION_RE = re.compile(
        rf"^({SUPPLEMENT_WORD}?(?:Figure\s+|Fig\.\s*|Fig\s+|{OTHER_FIGURE_WORD}\s+){LABEL}"
        r"\s*(?:[:–\-—|]|\.(?!\d)).*)$",
        re.IGNORECASE | re.DOTALL,
    )

    # Loose discriminator used ONLY on regions the layout model already labelled
    # as a caption (figure_title).  No separator required — some
    # backends emit "Table 1 Overview" (space) or "Table 1 | Overview" (pipe).
    # Any printed label counts, so "Table S1" is routed to the tables too.
    _LOOSE_TABLE_CAPTION_RE = re.compile(
        rf"^{SUPPLEMENT_WORD}?{TABLE_CAPTION_OPENER}(?:{LABEL}|contin(?:ued|uation)\b)",
        re.IGNORECASE,
    )

    # Panel/sub-figure markers: "(a)", "(A)", "A", "A.", "b)", "(c) With BN".
    # A single letter (either case) with an optional paren/dot marker and an
    # optional short description. The marker must be one letter — a longer
    # word ("Methods") is body text, not a panel label — and a bare marker
    # with no tail ("(A)", "A") yields no description.
    _PANEL_LABEL_RE = re.compile(r"^\(?[a-z](?:\)\s*|[\s.]+)(.*)$", re.IGNORECASE | re.DOTALL)

    _MARKDOWN_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*[-:]+[-|:\s]*$")

    # Salvage normalization for OCR-corrupted table markup: control-char
    # stripping can shred tag attributes (``<table\x00\x00">`` → ``<table">``),
    # making html5lib see an unknown tag. Rewriting table-family tags to their
    # bare form recovers the structure when rows/cells survived.
    _TABLE_TAG_RE = re.compile(r"<(/?)(table|thead|tbody|tr|t[dh])\b[^>]*>", re.IGNORECASE)
    # The caption of a table whose OCR text holds it, too (``bibr.ocr.otsl``).
    _HTML_CAPTION_RE = re.compile(
        r"\s*<table\b[^>]*>\s*<caption\b[^>]*>(.*?)</caption>", re.IGNORECASE | re.DOTALL
    )
    # Captions that print a label (``bibr.structure.float_labels.LABEL``):
    # "Table 3", "Table 3.1", "Table S2", "Figure A1", "TABLE IV", and the
    # "Supplementary Table 4" spelling.
    _BARE_TABLE_LABEL_RE = re.compile(
        rf"^(?:{SUPPLEMENT_WORD}?{TABLE_CAPTION_OPENER}{LABEL}\s*[.:|]?|Table\s?[.:])\s*$",
        re.IGNORECASE,
    )
    _EXPLICIT_FIGURE_RE = re.compile(
        rf"^(?P<supplement>{SUPPLEMENT_WORD})?(?:(?:Figure|{OTHER_FIGURE_WORD})\s+"
        rf"|Fig(?:\.\s*|\s+(?=\S)|\s*(?=\d)))(?P<label>{LABEL})",
        re.IGNORECASE,
    )
    _TABLE_LABEL_RE = re.compile(
        rf"^(?P<supplement>{SUPPLEMENT_WORD})?{TABLE_CAPTION_OPENER}(?P<label>{LABEL})",
        re.IGNORECASE,
    )
    # A caption region that opens with the word "Table" is a table's even when
    # OCR garbled the label ("Table Il", "T able |"); it never captions a figure.
    _TABLE_WORD_CAPTION_RE = re.compile(
        rf"^{SUPPLEMENT_WORD}?(?:(?:T\s?able|{OTHER_TABLE_WORD})(?![A-Za-z])|(?:Tab|Tbl)\.(?![A-Za-z]))",
        re.IGNORECASE,
    )
    # The label over a table's next part, in brackets as a whole: "(Table 1 continued)".
    _CONTINUED_LABEL_RE = re.compile(
        rf"\(\s*({TABLE_CAPTION_OPENER}{LABEL}\s*,?\s*cont(?:inued|['’]d|d\.?|\.)?)\s*\.?\)\.?",
        re.IGNORECASE,
    )
    # A cell of numbers and signs only: "69", ".92*", "4 (0-6)". A year names a column.
    _NUMBER_CELL_RE = re.compile(
        r"(?=.*\d)(?!(?:19|20)\d\d$)[\d\s.,;()\[\]%<>=*+/\u00b1\u2212\u2013-]+"
    )
    # What a page says under a table that goes on, or over its next part: "(Contd.)",
    # "(Continues)", "TABLE 2 | (Continued)", "Appendix 1—table 1 Continued".
    _TABLE_GOES_ON_RE = re.compile(
        r"\(?\s*(?:(?:Appendix\s+\w+\s?[\u2013\u2014-]\s?)?"
        rf"{TABLE_CAPTION_OPENER}{LABEL}\s*[,.:|]?\s*\(?)?\s*"
        r"cont(?:inued|inues|['’]?d)?\.?(?:\s+on\s+(?:the\s+)?next\s+page)?\s*\)?\.?",
        re.IGNORECASE,
    )
    _DOI_URL_RE = re.compile(r"https?://doi\.org/[^\s]+", re.IGNORECASE)
    _TRAILING_DOI_URL_RE = re.compile(
        r"\s*https?://doi\.org/\S++(?:\s++https?://doi\.org/\S++)*+\s*$",
        re.IGNORECASE,
    )

    # ---- Decoration suppression -------------------------------------------
    # ``bbox_to_tuple`` casts glmocr ``bbox_2d`` to float and nothing else, so
    # what reaches this mixin is PP-DocLayoutV3 image space normalized to
    # 0..1000 on BOTH axes, y-down from the top-left of the rendered CropBox
    # (``bibr/ocr/native_text.py`` module docstring and :445-447; the same
    # space ``parse_headings.py:522`` divides by 1000.0 to read a page-height
    # fraction, and ``_group_continuation_tables`` below reads as ``>= 800`` /
    # ``<= 200`` page edges). Every bound here is therefore a page fraction
    # times 1000 — not points, not pixels.
    _PAGE_SPAN = 1000.0
    # Bound publisher badges and licence stamps by page-relative height and area. Retain the
    # ownership and caption checks before suppressing any crop.
    _DECORATION_MAX_HEIGHT = 0.08 * _PAGE_SPAN  # 80
    _DECORATION_MAX_AREA = 0.012 * _PAGE_SPAN * _PAGE_SPAN  # 12_000
    # Off-body bands also cover repeated footer decorations beyond the first page. Apply the
    # remaining caption and ownership checks before suppressing a crop.
    _DECORATION_FOOTER_TOP = 0.88 * _PAGE_SPAN  # 880
    _DECORATION_MARGIN = 0.08 * _PAGE_SPAN  # 80
    # Inside the body column past the front page, only an icon-sized crop
    # (licence and open-access marks) is decoration: smaller than this area,
    # with no side this long.
    _DECORATION_ICON_MAX_AREA = 0.0045 * _PAGE_SPAN * _PAGE_SPAN  # 4_500
    _DECORATION_ICON_MAX_SIDE = 0.08 * _PAGE_SPAN  # 80
    # Both labels that can reach ``_handle_figure``: ``LABEL_TREATMENT`` maps
    # only "chart" and "image" to the "figure" treatment
    # (``pdf_parser.py:105-106``). The old filter accepted "image" alone, so a
    # badge the layout model happened to call a chart was never even eligible.
    _DECORATION_LABELS = frozenset({"chart", "image"})

    # ---- Figure grouping ----------------------------------------------------
    # Same 0..1000 page space as the decoration bounds above.
    # A figure region at least this much inside a larger one is part of it.
    _NESTED_FIGURE_CONTAINMENT = 0.9
    # Body regions this long between a region and the group keep them apart.
    _ANCHOR_BODY_LABELS = frozenset({"text", "content", "paragraph_title", "abstract"})
    _ANCHOR_BODY_MIN_CHARS = 80
    # A page with a figure and nothing else holds none of the first, and its margins can
    # print the second at any length (see ``_uncaptioned_plate``).
    _TABLE_AND_REFERENCE_LABELS = frozenset({"table", "reference", "reference_content"})
    _PAGE_FURNITURE_LABELS = frozenset({"header", "footer", "number", "aside_text"})
    # A figure without a caption takes a label printed at most this far from it,
    # in 0..1000 page space.
    _NEARBY_LABEL_GAP = 80.0
    # An explicit figure caption for anchoring: the figure word followed by
    # anything, so "Fig.2" and named labels anchor too.
    _FIGURE_ANCHOR_RE = re.compile(
        rf"^{SUPPLEMENT_WORD}?Fig(?:ure|ura|uur|uren|ur)?s?\.?(?![a-z])\s*\S", re.IGNORECASE
    )

    # ---- Table parts ----------------------------------------------------------
    # A block printed this close under a captioned table on the same page is
    # one of its parts (a table wrapped into stacked blocks).
    _TABLE_BLOCK_MAX_GAP = 30.0
    # Regions between two table parts that end the first table: a figure, or
    # a table note (notes are printed at a table's end).
    _TABLE_RUN_ENDING_LABELS = frozenset({"image", "chart", "vision_footnote"})

    def _init_media(self) -> None:
        self._empty_table_regions: list[tuple[int, Box, int, int]] = []
        self._figure_source_labels: dict[int, str | None] = {}
        self.tables: list[PaperTable] = []
        self.figures: list[PaperFigure] = []
        self.region_summaries: list[RegionSummary] = []
        # Regions with the running head of other pages, whatever their label says.
        self._running_head_sources: set[int] = set()
        self._table_counter = 1
        self._figure_counter = 1
        # Table regions left out of the export: the page, and the words of the region.
        self._dropped_tables: list[tuple[int, str]] = []
        # Caption-matching state: pending captions awaiting a target
        # figure/table region, plus retro-attachment trackers for the last
        # captionless target.
        self._caption_candidates: list[CaptionCandidate] = []
        self._caption_display_text_by_id: dict[str, str] = {}
        # Every caption candidate id -> the id of the candidate that survived
        # de-duplication for its cluster. Ids recorded at parse time can be
        # de-duplicated away, so anything holding one must resolve it here.
        self._caption_canonical_by_id: dict[str, str] = {}
        self._table_caption_fragments: dict[str, str] = {}
        self._confirmed_table_caption_owners: dict[str, int] = {}
        self._non_caption_candidate_reasons: dict[str, tuple[str, ...]] = {}
        # caption_id → section the candidate was printed under, recorded at
        # capture time so an unowned candidate can be replayed as body text
        # under its own section rather than whatever section parsing ended in.
        self._caption_candidate_sections: dict[str, int] = {}
        # caption_id → deferred-buffer position at capture time, so a replay
        # lands where the caption was printed instead of at the end.
        self._caption_candidate_positions: dict[str, int] = {}
        # caption_id → footnotes already recorded at capture time. A footnote
        # and a caption can record the same deferred position; this capture
        # order says which one was printed first (see ``replay_unowned_captions``).
        self._caption_candidate_footnote_counts: dict[str, int] = {}
        # caption_id → whether OCR produced the candidate's text (False for
        # the PDF text layer); rides to the sentences it becomes.
        self._caption_candidate_from_ocr: dict[str, bool] = {}
        # Captions printed after a paragraph that stops inside a sentence.
        self._captions_after_open_text: set[str] = set()
        self._figure_source_indices: dict[int, int] = {}
        self._table_source_indices: dict[int, int] = {}
        # Pages whose last table goes on as the first one of the next page.
        self._tables_cut_after_page: set[int] = set()
        # Captions whose table or figure may stand on the other side of a page break, and
        # the region summary of each region, by its place on its page.
        self._page_break_captions: list[PageBreakCaption] = []
        self._source_of_region: dict[RegionKey, int] = {}
        self._structure_validation_issues: list[ValidationIssue] = []
        self._caption_barriers: list[int] = []
        # The box of each heading in ``_caption_barriers`` (see ``_stands_beside``).
        self._caption_barrier_boxes: dict[int, Box | None] = {}
        self._source_region_index = -1
        # A bare ``Table N`` label may compose with exactly the next content
        # region, but that fragment stays provisional until the following
        # parseable table confirms ownership.
        self._pending_table_caption_fragment: _CaptionFragment | None = None

    def _add_caption_candidate(
        self,
        text: str,
        object_type: str,
        bbox: list | tuple | None,
        page_number: int | None,
        *,
        source_index: int | None = None,
        from_ocr: bool = True,
    ) -> str:
        caption_id = f"caption:{len(self._caption_candidates) + 1}"
        # Remember where the candidate was printed. ``CaptionCandidate`` is
        # part of the exported receipt, so the owning section rides in this
        # internal side map instead of widening that schema. Used to replay an
        # unowned candidate as body text (see ``replay_unowned_captions``).
        self._caption_candidate_sections[caption_id] = self._current_section_id
        # Likewise the buffer position at capture time, so a replay lands
        # where the caption was printed instead of at the end of the buffer.
        # A pending carry-over was printed before the caption and becomes the
        # next entry when it flushes, so the replay goes after it.
        self._caption_candidate_positions[caption_id] = len(self.assembler) + (
            1 if self._carry_over.has_pending() else 0
        )
        # A footnote recorded before this point was printed before the
        # caption, even when both recorded the same buffer position.
        self._caption_candidate_footnote_counts[caption_id] = len(self._footnotes)
        # Likewise whether OCR produced the text (``PaperSentence.from_ocr``).
        self._caption_candidate_from_ocr[caption_id] = from_ocr
        if self._carry_over.has_pending():
            self._captions_after_open_text.add(caption_id)
        self._caption_candidates.append(
            CaptionCandidate(
                caption_id=caption_id,
                text=text.strip(),
                object_type=object_type,
                page_number=page_number,
                bbox=bbox_to_tuple(bbox),
                source_index=(self._source_region_index if source_index is None else source_index),
            )
        )
        return caption_id

    def _handle_table(
        self,
        content: str,
        page_number: int,
        bbox: list | None = None,
        *,
        preparsed_rows: list[list[str]] | None = None,
        preparsed_header_rows: int | None = None,
        doubtful: bool = False,
        keep_one_row: bool = False,
    ) -> None:
        """Parse a table (HTML or markdown) into a PaperTable.

        A single row without marked names is dropped unless *keep_one_row* says that a
        page break parts it from the rest of its table.
        """
        from bibr.ocr.table_headers import count_html_header_rows, flatten_header_levels

        text = content.strip()
        if not text:
            self._rollback_pending_table_caption_fragment()
            self._expire_pending_table_label_fragment()
            if (bbox_tuple := bbox_to_tuple(bbox)) is not None:
                self._empty_table_regions.append(
                    (page_number, bbox_tuple, self._source_region_index, self._current_section_id)
                )
            return

        # Detect format and parse accordingly. For HTML input, keep the source
        # markup verbatim: the VLM's rowspan/colspan and multi-level headers
        # carry structure a flat DataFrame cannot, and round-tripping through
        # the DataFrame -> ``to_html`` drops rowspan and injects
        # ``Unnamed: 0_level_0`` / ``class="dataframe"`` noise. The DataFrame is
        # still used for the flattened ``contents`` grid.
        source_html: str | None = None
        header_rows: int | None = None
        if preparsed_rows:
            # Build the header-promoted DataFrame directly in one shot (mirrors
            # ``_promote_unnamed_table_header(_table_frame([], preparsed_rows, []))``:
            # a 1-row region without <th> drops rather than becoming header-only).
            source_html = text if text.lstrip().startswith(("<table", "<TABLE")) else None
            width = max((len(row) for row in preparsed_rows), default=0)
            if (len(preparsed_rows) < 2 and not keep_one_row) or width == 0:
                df = None
            else:
                padded = [
                    row if len(row) == width else row + [""] * (width - len(row))
                    for row in preparsed_rows
                ]
                if isinstance(preparsed_header_rows, int) and 1 <= preparsed_header_rows < len(
                    padded
                ):
                    header_rows = preparsed_header_rows
                    columns = flatten_header_levels(padded[:preparsed_header_rows])
                    df = pd.DataFrame(padded[preparsed_header_rows:], columns=columns, dtype=str)
                else:
                    header_depth = 1
                    if (
                        source_html is not None
                        and len(padded) >= 3
                        and "colspan" in source_html.lower()
                    ):
                        settings = self._settings
                        html_parser = resolved_html_parser(settings)
                        header_depth = _infer_spanner_header_depth(source_html, parser=html_parser)
                    if 1 < header_depth < len(padded):
                        header_rows = header_depth
                        cols: list[str] = []
                        for col_idx in range(width):
                            parts: list[str] = []
                            for row_idx in range(header_depth):
                                val = str(padded[row_idx][col_idx]).strip()
                                if val and (not parts or parts[-1] != val):
                                    parts.append(val)
                            cols.append(" / ".join(parts))
                        df = pd.DataFrame(padded[header_depth:], columns=cols, dtype=str)
                    else:
                        header_rows = 1
                        df = pd.DataFrame(
                            padded[1:], columns=[str(v) for v in padded[0]], dtype=str
                        )
        elif text.lstrip().startswith("<table") or text.lstrip().startswith("<TABLE"):
            settings = self._settings
            html_parser = resolved_html_parser(settings)
            parse_kwargs = {"parser": html_parser} if html_parser != "lxml" else {}
            df, header_rows = self._parse_html_table_with_header_depth(text, **parse_kwargs)
            source_html = text
            if df is None or len(df.columns) == 0:
                salvaged = self._TABLE_TAG_RE.sub(r"<\1\2>", text)
                if salvaged != text:
                    df, header_rows = self._parse_html_table_with_header_depth(
                        salvaged, **parse_kwargs
                    )
                    source_html = salvaged
        else:
            df = self._parse_markdown_table(text)
        # A frame with columns but zero rows is a header-only table (a split
        # whose first page holds just the header row, or a small key-value
        # table): keep it so its text is not lost. Only a column-less frame
        # is unparseable.
        if df is None or len(df.columns) == 0:
            self._rollback_pending_table_caption_fragment()
            self._expire_pending_table_label_fragment()
            self._dropped_tables.append((page_number, _cell_words(text)))
            logger.warning(dropped_tables_message(self._dropped_tables[-1:]))
            return

        # Markdown input has no source HTML; render it from the DataFrame.
        html = source_html if source_html is not None else frame_html(df)
        if header_rows is None:
            header_rows = count_html_header_rows(html, df)

        # Caption-fragment composition stays provisional until a parseable,
        # nearby table confirms ownership.
        confirmed_caption_id = self._confirm_pending_table_caption_fragment(bbox, page_number)

        bbox_tuple = bbox_to_tuple(bbox)
        provenance = [Provenance(page_no=page_number, bbox=bbox_tuple)] if bbox_tuple else []
        part = PaperTablePart(
            page_number=page_number,
            bbox=bbox_tuple,
            tbl_html=html,
            df=df.copy(deep=True),
            provenance=list(provenance),
            doubtful=doubtful,
        )
        table = PaperTable(
            table_id=self._table_counter,
            df=df,
            tbl_html=html,
            section_id=self._current_section_id,
            caption=None,
            page_number=page_number,
            provenance=provenance,
            parts=[part],
            header_rows=header_rows,
        )
        self.tables.append(table)
        self._table_source_indices[id(table)] = self._source_region_index
        if confirmed_caption_id is not None:
            self._confirmed_table_caption_owners[confirmed_caption_id] = id(table)

        self._table_counter += 1

    def _handle_figure(
        self,
        page_number: int,
        bbox: list | None = None,
        image_b64: str | None = None,
        *,
        source_label: str | None = None,
    ) -> None:
        """Create a PaperFigure from an image/chart region.

        Decoration is no longer rejected here. Deleting a region at parse time
        means the object is gone before any caption can vouch for it, so one
        mis-set bound silently deletes a real float — which is how the bounds
        this replaced came to miss every badge in the campaign. Suppression now
        runs in :meth:`_suppress_unowned_decoration_figures` at finalize, on
        figures nothing owns.
        """
        self._expire_pending_table_label_fragment()
        bbox_tuple = bbox_to_tuple(bbox)
        provenance = [Provenance(page_no=page_number, bbox=bbox_tuple)] if bbox_tuple else []
        part = PaperFigurePart(
            page_number=page_number,
            bbox=bbox_tuple,
            image_b64=image_b64,
            provenance=list(provenance),
        )
        figure = PaperFigure(
            figure_id=self._figure_counter,
            section_id=self._current_section_id,
            image_b64=image_b64,
            caption=None,
            page_number=page_number,
            provenance=provenance,
            parts=[part],
        )
        self.figures.append(figure)
        self._figure_source_indices[id(figure)] = self._source_region_index
        self._figure_source_labels[id(figure)] = source_label

        self._figure_counter += 1

    def _handle_table_caption(
        self,
        content: str,
        bbox: list | None,
        page_number: int,
        *,
        from_ocr: bool = True,
    ) -> None:
        """Collect a table-caption candidate without mutating any table."""
        self._expire_pending_table_label_fragment()
        text = content.strip()
        if not text:
            return
        caption_id = self._add_caption_candidate(
            text, "table", bbox, page_number, from_ocr=from_ocr
        )
        pending = (text, bbox, page_number, caption_id)
        if self._BARE_TABLE_LABEL_RE.fullmatch(text):
            self._pending_bare_table_label = pending

    def _stage_pending_table_label_fragment(
        self,
        content: str,
        bbox: list | None,
        page_number: int,
        *,
        region_meta: dict | None = None,
        source_label: str = "content",
        from_ocr: bool = True,
    ) -> bool:
        """Buffer the next adjacent fragment until a table confirms ownership."""
        pending = self._pending_bare_table_label
        self._pending_bare_table_label = None
        if pending is None:
            return False

        label, label_bbox, label_page, _caption_id = pending
        if label_page != page_number or not self._is_near_label(
            label_bbox, label_bbox, label_page, bbox, page_number
        ):
            return False
        if self._TABLE_CAPTION_RE.match(content) or self._FIGURE_CAPTION_RE.match(content):
            return False

        self._pending_table_caption_fragment = _CaptionFragment(
            pending,
            content,
            bbox,
            page_number,
            region_meta,
            source_label,
            self._source_region_index,
            from_ocr,
        )
        return True

    def _confirm_pending_table_caption_fragment(
        self, table_bbox: list | None, page_number: int
    ) -> str | None:
        """Commit a staged label/fragment pair when the next table owns it."""
        staged = self._pending_table_caption_fragment
        self._pending_table_caption_fragment = None
        self._pending_bare_table_label = None
        if staged is None:
            return None

        _, label_bbox, label_page, caption_id = staged.label
        composed_bbox = self._merge_bboxes(label_bbox, staged.bbox)
        if staged.page != page_number or not self._is_near_label(
            label_bbox, composed_bbox, label_page, table_bbox, page_number
        ):
            self._replay_table_caption_fragment(staged)
            return None

        fragment_id = self._add_caption_candidate(
            staged.content,
            "table",
            staged.bbox,
            staged.page,
            source_index=staged.source_index,
            from_ocr=staged.from_ocr,
        )
        self._table_caption_fragments[caption_id] = fragment_id
        return caption_id

    def _is_near_label(
        self,
        label_bbox: list | None,
        caption_bbox: list | None,
        caption_page: int,
        bbox: list | None,
        page_number: int,
    ) -> bool:
        """``_is_bbox_nearby`` for the caption of a label that can be printed up the page."""
        label = bbox_to_tuple(label_bbox)
        if label and is_turned(label):
            caption, other = bbox_to_tuple(caption_bbox), bbox_to_tuple(bbox)
            caption_bbox = [caption[1], caption[0], caption[3], caption[2]] if caption else None
            bbox = [other[1], other[0], other[3], other[2]] if other else None
        return self._is_bbox_nearby(caption_bbox, caption_page, bbox, page_number)

    def _rollback_pending_table_caption_fragment(self) -> None:
        """Replay an unowned provisional fragment through normal content handling."""
        staged = self._pending_table_caption_fragment
        self._pending_table_caption_fragment = None
        self._pending_bare_table_label = None
        if staged is not None:
            self._replay_table_caption_fragment(staged)

    def _replay_table_caption_fragment(self, staged: _CaptionFragment) -> None:
        if staged.source_label == "figure_title":
            self._handle_figure_caption(
                staged.content,
                staged.bbox,
                staged.page,
                source_index=staged.source_index,
                from_ocr=staged.from_ocr,
            )
        else:
            self._handle_content(
                staged.content,
                staged.page,
                staged.bbox,
                region_meta=staged.region_meta,
                from_ocr=staged.from_ocr,
            )

    def _prepare_table_caption_state_for_region(self, treatment: str, content: str) -> None:
        """Advance provisional caption state at every OCR region boundary."""
        if treatment == "structural":
            return  # a running header is no part of the text it is read in
        if self._pending_table_caption_fragment is not None and treatment != "table":
            self._rollback_pending_table_caption_fragment()
        if not content or treatment not in {"caption", "content", "table"}:
            self._expire_pending_table_label_fragment()

    def _handle_caption(
        self,
        content: str,
        bbox: list | None,
        page_number: int,
        *,
        source_label: str | None = None,
        from_ocr: bool = True,
    ) -> None:
        """Route a caption to figure or table handler based on content.

        The layout model (PP-DocLayoutV3) only produces ``figure_title`` for
        all captions — there is no dedicated table-caption label.  Because the
        region is ALREADY a caption, discriminate with a loose "Table N" prefix
        (no separator required — backends emit "Table 1 Overview" with a space
        or "Table 1 | Overview" with a pipe).  Everything else is routed to
        ``_handle_figure_caption`` (which also groups sub-panel labels).
        """
        text = content.strip()
        if not text:
            return
        if continued := self._CONTINUED_LABEL_RE.fullmatch(text):
            content = text = continued[1]
        if not self._LOOSE_TABLE_CAPTION_RE.match(
            text
        ) and self._stage_pending_table_label_fragment(
            text,
            bbox,
            page_number,
            source_label=source_label or "figure_title",
            from_ocr=from_ocr,
        ):
            return
        if self._LOOSE_TABLE_CAPTION_RE.match(text) or self._TABLE_WORD_CAPTION_RE.match(text):
            self._handle_table_caption(content, bbox, page_number, from_ocr=from_ocr)
        else:
            self._handle_figure_caption(content, bbox, page_number, from_ocr=from_ocr)

    @classmethod
    def _panel_description(cls, text: str) -> str:
        """Return the descriptive tail of a panel label ("" for a bare marker)."""
        m = cls._PANEL_LABEL_RE.match(text.strip())
        return m.group(1).strip() if m else ""

    def _handle_figure_caption(
        self,
        content: str,
        bbox: list | None,
        page_number: int,
        *,
        source_index: int | None = None,
        from_ocr: bool = True,
    ) -> None:
        """Collect every figure-title region for lossless ownership accounting."""
        self._expire_pending_table_label_fragment()
        text = content.strip()
        if not text:
            return
        caption_id = self._add_caption_candidate(
            text,
            "figure",
            bbox,
            page_number,
            source_index=source_index,
            from_ocr=from_ocr,
        )
        if text.casefold() == "author manuscript":
            self._non_caption_candidate_reasons[caption_id] = ("publisher_noise",)
        elif not self._caption_useful_text(text) and self._caption_doi_urls(text):
            self._non_caption_candidate_reasons[caption_id] = ("doi_only_evidence",)
        elif re.fullmatch(r"p\s*[<=>≤≥]\s*\.?\d+", text, re.IGNORECASE):
            self._non_caption_candidate_reasons[caption_id] = ("table_note",)

    def _caption_text_from_ocr(self) -> dict[str, bool]:
        """Caption candidate text → whether OCR may have produced it.

        A figure or table caption taken whole from one candidate read from the
        PDF text layer is not OCR text. A caption composed from several
        candidates, or rewritten for display, matches no candidate here and
        keeps the OCR default, as does text any OCR candidate shares.
        """
        from_ocr: dict[str, bool] = {}
        for candidate in self._caption_candidates:
            flag = self._caption_candidate_from_ocr.get(candidate.caption_id, True)
            from_ocr[candidate.text] = from_ocr.get(candidate.text, False) or flag
        return from_ocr

    def replay_unowned_captions(self, receipt: CaptionAssignmentReceipt) -> int:
        """Re-emit caption candidates that never found an owner as body text.

        A caption candidate lives only in ``_caption_candidates`` — nothing
        appends it to the assembler. Its text reaches ``contents.sentences``
        solely by being attached to a figure or table in
        ``create_content_sections``. So a candidate that ends with
        ``object_id is None`` was *deleted*: the parse raised
        ``VAL_CAPTION_OWNERSHIP`` and moved on, and the printed text appeared
        in no field of the export at all. That is the same silent body-text
        loss the caption re-router used to cause, one step further downstream.

        Replaying keeps the text in the document. Candidates deliberately
        rejected as non-captions (publisher noise, DOI-only fragments, table
        notes) stay dropped, de-duplication duplicates stay dropped (their
        canonical copy replays once when it is itself unowned), and a
        candidate whose text — or caption meaning ignoring a trailing DOI —
        was already assigned elsewhere is skipped so nothing is duplicated.

        Returns the number of replayed candidates.
        """
        assigned_text = {
            candidate.text.strip()
            for candidate, assignment in zip(receipt.candidates, receipt.assignments, strict=True)
            if assignment.object_id is not None
        }
        assigned_keys = {
            self._caption_semantic_key(candidate.text)
            for candidate, assignment in zip(receipt.candidates, receipt.assignments, strict=True)
            if assignment.object_id is not None
        }
        assigned_keys.discard("")
        # A heading inside a table that the layout model boxed as a caption is in
        # the table's names or cells; only a printed label makes it a caption there.
        table_cells = [
            (part.page_number, part.bbox, cells)
            for table in self.tables
            for cells in [
                _header_key("".join(map(str, [*table.df.columns, *table.df.to_numpy().ravel()])))
            ]
            for part in table.parts
        ]
        replayed = 0
        pending: list[tuple[int, CaptionCandidate, CaptionAssignment]] = []
        for candidate, assignment in zip(receipt.candidates, receipt.assignments, strict=True):
            text = candidate.text.strip()
            # A de-duplication duplicate is never replayed: its canonical
            # copy either replays once (when unowned) or already owns the
            # text (when owned, possibly with a slightly different tail such
            # as a trailing period or DOI URL the exact-text check misses).
            canonical_id = self._caption_canonical_by_id.get(
                candidate.caption_id, candidate.caption_id
            )
            semantic_key = self._caption_semantic_key(text)
            if (
                assignment.object_id is not None
                or not text
                or text in assigned_text
                or (bool(semantic_key) and semantic_key in assigned_keys)
                or canonical_id != candidate.caption_id
                or candidate.caption_id in self._non_caption_candidate_reasons
                or (
                    not self._EXPLICIT_FIGURE_RE.match(text)
                    and not self._TABLE_LABEL_RE.match(text)
                    and any(
                        page == candidate.page_number
                        and self._caption_overlap(candidate.bbox, box)
                        >= self._NESTED_FIGURE_CONTAINMENT
                        and _header_key(text) in cells
                        for page, box, cells in table_cells
                    )
                )
            ):
                continue
            pending.append(
                (
                    self._caption_candidate_positions.get(
                        candidate.caption_id, len(self.assembler)
                    ),
                    candidate,
                    assignment,
                )
            )
        # Replays go back where the caption was printed, in capture order,
        # so text_id order keeps matching reading order. Each insert shifts
        # the buffer, so later positions are adjusted and footnote anchors
        # after the insert follow their entry. A footnote at exactly the
        # insert position follows it only when it was captured after the
        # caption: a page-bottom note captured first was printed first, and
        # shifting it would anchor it to a caption on the next page.
        pending.sort(key=lambda item: item[0])
        for inserted, (position, candidate, _assignment) in enumerate(pending):
            text = candidate.text.strip()
            insert_at = min(position + inserted, len(self.assembler))
            self.assembler.insert(
                insert_at,
                text,
                candidate.page_number,
                self._caption_candidate_sections.get(
                    candidate.caption_id, self._current_section_id
                ),
                True,
                provenance=(
                    [Provenance(page_no=candidate.page_number, bbox=candidate.bbox)]
                    if candidate.bbox is not None and candidate.page_number is not None
                    else None
                ),
                from_ocr=self._caption_candidate_from_ocr.get(candidate.caption_id, True),
            )
            self._footnotes.shift_deferred_indices(
                insert_at,
                ties_from=self._caption_candidate_footnote_counts.get(candidate.caption_id, 0),
            )
            replayed += 1
        if replayed:
            logger.debug("Replayed %d unowned caption candidate(s) as body text", replayed)
        return replayed

    @staticmethod
    def _caption_overlap(
        left: tuple[float, float, float, float] | None,
        right: tuple[float, float, float, float] | None,
    ) -> float:
        if left is None or right is None:
            return 0.0
        width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
        height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
        intersection = width * height
        left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
        right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
        return intersection / max(1.0, min(left_area, right_area))

    def _deduplicate_caption_candidates(
        self,
    ) -> tuple[list[CaptionCandidate], list[CaptionAssignment]]:
        candidates = list(self._caption_candidates)
        semantic_keys = [self._caption_semantic_key(item.text) for item in candidates]
        doi_urls = [self._caption_doi_urls(item.text) for item in candidates]
        explicit_labels = [self._caption_printed_label(item) for item in candidates]
        parents = list(range(len(candidates)))

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(left: int, right: int) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parents[right_root] = left_root

        for left_index, left in enumerate(candidates):
            for right_index in range(left_index + 1, len(candidates)):
                right = candidates[right_index]
                if left.object_type != right.object_type or left.page_number != right.page_number:
                    continue
                overlap = self._caption_overlap(left.bbox, right.bbox)
                # A table's label on a line of its own is boxed alone and once
                # more with the title under it, whose box reaches into its line.
                if overlap < (0.9 if not self._is_label_of(left, right) else 0.1):
                    continue
                left_label = explicit_labels[left_index]
                right_label = explicit_labels[right_index]
                if left_label is not None and right_label is not None and left_label != right_label:
                    continue
                left_key = semantic_keys[left_index]
                right_key = semantic_keys[right_index]
                same_useful_caption = bool(left_key) and left_key == right_key
                same_number_prefix = bool(
                    left_key
                    and right_key
                    and left_label is not None
                    and left_label == right_label
                    and self._caption_key_prefix_overlap(left_key, right_key)
                )
                if same_useful_caption or same_number_prefix:
                    union(left_index, right_index)

        # DOI-only regions may corroborate one meaningful caption cluster, but
        # must never become a transitive bridge between otherwise distinct
        # captions that happen to carry the same article-level DOI.
        for doi_index, doi_candidate in enumerate(candidates):
            if semantic_keys[doi_index] or not doi_urls[doi_index]:
                continue
            owners = [
                owner_index
                for owner_index, owner in enumerate(candidates)
                if owner_index != doi_index
                and semantic_keys[owner_index]
                and doi_urls[doi_index] & doi_urls[owner_index]
                and doi_candidate.object_type == owner.object_type
                and doi_candidate.page_number == owner.page_number
                and self._caption_overlap(doi_candidate.bbox, owner.bbox) >= 0.9
            ]
            if owners:
                owner_index = max(
                    owners,
                    key=lambda index: (
                        self._caption_overlap(doi_candidate.bbox, candidates[index].bbox),
                        -abs(doi_candidate.source_index - candidates[index].source_index),
                        -candidates[index].source_index,
                        candidates[index].caption_id,
                    ),
                )
                union(doi_index, owner_index)

        clusters: dict[int, list[int]] = {}
        for index in range(len(candidates)):
            clusters.setdefault(find(index), []).append(index)

        canonical_indices: set[int] = set()
        duplicates: list[CaptionAssignment] = []
        self._caption_display_text_by_id = {}
        self._caption_canonical_by_id = {}
        for members in clusters.values():
            canonical_index = max(
                members,
                key=lambda index: (
                    len(self._caption_useful_text(candidates[index].text)),
                    not bool(self._caption_doi_urls(candidates[index].text)),
                    -candidates[index].source_index,
                    candidates[index].caption_id,
                ),
            )
            canonical = candidates[canonical_index]
            canonical_indices.add(canonical_index)
            for index in members:
                self._caption_canonical_by_id[candidates[index].caption_id] = canonical.caption_id
            if len(members) > 1:
                useful_text = self._caption_useful_text(canonical.text)
                if useful_text:
                    self._caption_display_text_by_id[canonical.caption_id] = useful_text
            for index in members:
                if index == canonical_index:
                    continue
                duplicates.append(
                    CaptionAssignment(
                        caption_id=candidates[index].caption_id,
                        object_id=None,
                        score=0.0,
                        reasons=(
                            f"duplicate_of:{canonical.caption_id}",
                            "semantic_caption_cluster",
                            "strong_overlap",
                        ),
                    )
                )
        active = [
            candidate for index, candidate in enumerate(candidates) if index in canonical_indices
        ]
        if duplicates:
            self._structure_validation_issues.append(
                ValidationIssue(
                    code="VAL_CAPTION_DUPLICATE",
                    severity=IssueSeverity.WARNING,
                    message=f"{len(duplicates)} duplicate caption region(s) retained as evidence",
                    origin_stage="structure",
                    evidence_ids=tuple(item.caption_id for item in duplicates),
                    count=len(duplicates),
                )
            )
        return active, duplicates

    @classmethod
    def _caption_useful_text(cls, text: str) -> str:
        return cls._TRAILING_DOI_URL_RE.sub("", text).strip()

    @classmethod
    def _caption_semantic_key(cls, text: str) -> str:
        useful = cls._caption_useful_text(text)
        useful = useful.replace(r"\(", "").replace(r"\)", "").replace("$", "")
        return " ".join(useful.casefold().split())

    @classmethod
    def _caption_printed_label(cls, candidate: CaptionCandidate) -> str | None:
        """The candidate's printed label, normalized for comparison ("3.1", "s2")."""
        label = caption_label(
            candidate.text, "table" if candidate.object_type == "table" else "figure"
        )
        return normalize_label(label) if label is not None else None

    @classmethod
    def _caption_explicit_label(cls, text: str) -> int | None:
        """The number an explicit caption prints, as the printed-id reservation
        in :meth:`_reconcile_object_ids` reads it: "TABLE IV" → 4. ``None``
        for a label that is not a number ("S2", "A1", "2a"), a hierarchical
        sub-number ("Table 3.1" — every sibling would claim the same major
        number and warn falsely), or a supplementary caption; mentions
        resolve by the whole printed label
        (``PaperTable.label``/``PaperFigure.label``) instead.
        """
        if (fig_id := reserved_numeric_id(text, "figure")) is not None:
            return fig_id
        return reserved_numeric_id(text, "table")

    @classmethod
    def _is_label_of(cls, left: CaptionCandidate, right: CaptionCandidate) -> bool:
        """Is one of two table captions no more than the label the other opens with?"""
        short, long = sorted((left.text.strip(), right.text.strip()), key=len)
        return bool(cls._BARE_TABLE_LABEL_RE.fullmatch(short)) and cls._caption_key_prefix_overlap(
            cls._caption_semantic_key(short), cls._caption_semantic_key(long)
        )

    @staticmethod
    def _caption_key_prefix_overlap(left: str, right: str) -> bool:
        shorter, longer = sorted((left, right), key=len)
        if shorter == longer or not longer.startswith(shorter):
            return False
        return longer[len(shorter)] in " \t\n:;,.–—-|()"

    @classmethod
    def _is_continuation_claim(
        cls,
        object_type: str,
        printed_id: int,
        claim_records: list[tuple[str, str, int]],
        candidate_by_id: dict[str, CaptionCandidate],
    ) -> bool:
        """True when every claim on *printed_id* is one multi-page float.

        All claiming captions must print the same whole label ("Table 2",
        not just "Table 2" vs "Table 3") with at least one carrying a
        parenthesized continuation marker — the shape the continuation
        merger collapses back into a single float.
        """
        kind: Literal["figure", "table"] = "table" if object_type == "table" else "figure"
        labels: set[str | None] = set()
        continued = False
        for caption_id, _object_id, claim_id in claim_records:
            if claim_id != printed_id:
                continue
            text = candidate_by_id[caption_id].text
            label = caption_label(text, kind)
            labels.add(normalize_label(label) if label is not None else None)
            if is_continuation_caption(text, kind, allow_inline_marker=True):
                continued = True
        return len(labels) == 1 and continued

    def _reconcile_object_ids(
        self,
        objects: list,
        object_type: str,
        id_attribute: str,
        assignments: list[CaptionAssignment],
        candidate_by_id: dict[str, CaptionCandidate],
    ) -> tuple[dict[str, str], list[str]]:
        """Reserve unique printed IDs and place unclaimed objects above them."""
        kind: Literal["figure", "table"] = "table" if object_type == "table" else "figure"
        old_object_ids = {f"{object_type}:{getattr(item, id_attribute)}": item for item in objects}
        claims_by_printed_id: dict[int, set[str]] = {}
        claims_by_object_id: dict[str, set[int]] = {}
        claim_records: list[tuple[str, str, int]] = []
        for assignment in assignments:
            if assignment.object_id not in old_object_ids or assignment.ambiguous:
                continue
            candidate = candidate_by_id[assignment.caption_id]
            if candidate.object_type != object_type:
                continue
            printed_id = reserved_numeric_id(candidate.text, kind)
            if printed_id is None:
                continue
            claims_by_printed_id.setdefault(printed_id, set()).add(assignment.object_id)
            claims_by_object_id.setdefault(assignment.object_id, set()).add(printed_id)
            claim_records.append((assignment.caption_id, assignment.object_id, printed_id))

        conflicting_printed_ids = {
            printed_id
            for printed_id, object_ids in claims_by_printed_id.items()
            if len(object_ids) > 1
        }
        conflicting_object_ids = {
            object_id
            for object_id, printed_ids in claims_by_object_id.items()
            if len(printed_ids) > 1
        }
        # A multi-page table claims one printed id from two objects that the
        # continuation merger collapses back into one ("Table 2 ..." plus
        # "Table 2 ... (continued)"): not a conflict. The marker shape must
        # match the merger's (parenthesized), which always resolves them.
        suppressed_printed_ids = {
            printed_id
            for printed_id in conflicting_printed_ids
            if self._is_continuation_claim(object_type, printed_id, claim_records, candidate_by_id)
        }
        conflicting_printed_ids -= suppressed_printed_ids
        conflict_caption_ids = [
            caption_id
            for caption_id, object_id, printed_id in claim_records
            if printed_id in conflicting_printed_ids or object_id in conflicting_object_ids
        ]
        reserved_by_object_id = {
            next(iter(object_ids)): printed_id
            for printed_id, object_ids in claims_by_printed_id.items()
            if len(object_ids) == 1 and next(iter(object_ids)) not in conflicting_object_ids
        }
        # A suppressed continuation group still needs one owner for the id:
        # the first claimant in document order keeps it (the merger folds the
        # rest into it), the others take unclaimed ids without a warning.
        document_order = {old_id: index for index, old_id in enumerate(old_object_ids)}
        for printed_id in sorted(suppressed_printed_ids):
            claimants = sorted(claims_by_printed_id[printed_id], key=document_order.__getitem__)
            if claimants[0] not in conflicting_object_ids:
                reserved_by_object_id[claimants[0]] = printed_id

        used_ids = set(reserved_by_object_id.values())
        next_unclaimed_id = max(claims_by_printed_id, default=0) + 1
        remapped_ids: dict[str, str] = {}
        for old_object_id, item in old_object_ids.items():
            final_id = reserved_by_object_id.get(old_object_id)
            if final_id is None:
                while next_unclaimed_id in used_ids:
                    next_unclaimed_id += 1
                final_id = next_unclaimed_id
                next_unclaimed_id += 1
            used_ids.add(final_id)
            setattr(item, id_attribute, final_id)
            remapped_ids[old_object_id] = f"{object_type}:{final_id}"
        # Document order, not id order: a reservation above the maximum (or a
        # continuation page taking an unclaimed id) must not move its float
        # ahead of floats printed before it.
        return remapped_ids, conflict_caption_ids

    def _reconcile_media_ids(
        self,
        assignments: list[CaptionAssignment],
        candidate_by_id: dict[str, CaptionCandidate],
    ) -> list[CaptionAssignment]:
        figure_remap, figure_conflicts = self._reconcile_object_ids(
            self.figures,
            "figure",
            "figure_id",
            assignments,
            candidate_by_id,
        )
        table_remap, table_conflicts = self._reconcile_object_ids(
            self.tables,
            "table",
            "table_id",
            assignments,
            candidate_by_id,
        )
        conflicts = [*figure_conflicts, *table_conflicts]
        if conflicts:
            self._structure_validation_issues.append(
                ValidationIssue(
                    code="VAL_MEDIA_ID_CONFLICT",
                    severity=IssueSeverity.WARNING,
                    message=(
                        f"{len(conflicts)} explicit media caption(s) claim conflicting printed IDs"
                    ),
                    origin_stage="structure",
                    evidence_ids=tuple(conflicts),
                    count=len(conflicts),
                )
            )
        remapped_ids = {**figure_remap, **table_remap}
        return [
            CaptionAssignment(
                caption_id=item.caption_id,
                object_id=(
                    remapped_ids.get(item.object_id, item.object_id)
                    if item.object_id is not None
                    else None
                ),
                score=item.score,
                reasons=item.reasons,
                ambiguous=item.ambiguous,
            )
            for item in assignments
        ]

    @classmethod
    def _caption_doi_urls(cls, text: str) -> set[str]:
        return {
            match.group(0).rstrip(".,;)").casefold() for match in cls._DOI_URL_RE.finditer(text)
        }

    def _figure_targets(self) -> list[CaptionTarget]:
        targets: list[CaptionTarget] = []
        for figure in self.figures:
            last_part = figure.parts[-1] if figure.parts else None
            bbox = last_part.bbox if last_part else None
            if last_part is not None and bbox is not None:
                # A grouped figure's caption sits against the whole group on
                # that page, not against whichever panel came last.
                page_boxes = [
                    part.bbox
                    for part in figure.parts
                    if part.page_number == last_part.page_number and part.bbox is not None
                ]
                bbox = (
                    min(item[0] for item in page_boxes),
                    min(item[1] for item in page_boxes),
                    max(item[2] for item in page_boxes),
                    max(item[3] for item in page_boxes),
                )
            targets.append(
                CaptionTarget(
                    object_id=f"figure:{figure.figure_id}",
                    object_type="figure",
                    page_number=last_part.page_number if last_part else figure.page_number,
                    bbox=bbox,
                    source_index=self._figure_source_indices[id(figure)],
                )
            )
        return targets

    def _table_targets(self) -> list[CaptionTarget]:
        targets: list[CaptionTarget] = []
        for table in self.tables:
            first_part = table.parts[0] if table.parts else None
            targets.append(
                CaptionTarget(
                    object_id=f"table:{table.table_id}",
                    object_type="table",
                    page_number=first_part.page_number if first_part else table.page_number,
                    bbox=first_part.bbox if first_part else None,
                    source_index=self._table_source_indices[id(table)],
                )
            )
        return targets

    def _group_panel_figures(
        self, candidates: list[CaptionCandidate]
    ) -> tuple[dict[str, list[str]], dict[str, int], dict[str, int], dict[str, int]]:
        descriptions: dict[str, list[str]] = {}
        panel_owners: dict[str, int] = {}
        supporting_owners: dict[str, int] = {}
        caption_owners: dict[str, int] = {}
        previous_caption_source = -1
        grouped_ids: set[int] = set()
        explicit_captions = sorted(
            [
                item
                for item in candidates
                if item.object_type == "figure" and self._EXPLICIT_FIGURE_RE.match(item.text)
            ],
            key=lambda item: item.source_index,
        )
        figure_sources = sorted(self._figure_source_indices.values())
        for caption_index, caption in enumerate(explicit_captions):
            boundary = max(
                [
                    previous_caption_source,
                    *(
                        barrier
                        for barrier in self._caption_barriers
                        if previous_caption_source < barrier < caption.source_index
                    ),
                ]
            )
            eligible = [
                figure
                for figure in self.figures
                if id(figure) not in grouped_ids
                and boundary < self._figure_source_indices[id(figure)] < caption.source_index
            ]
            previous_caption_source = caption.source_index
            if len(eligible) < 2:
                continue
            eligible.sort(key=lambda item: self._figure_source_indices[id(item)])
            trailing: list[PaperFigure] = [eligible[-1]]
            for figure in reversed(eligible[:-1]):
                figure_page = figure.parts[-1].page_number if figure.parts else figure.page_number
                next_figure = trailing[0]
                next_page = (
                    next_figure.parts[-1].page_number
                    if next_figure.parts
                    else next_figure.page_number
                )
                if (
                    figure_page is None
                    or next_page is None
                    or next_page - figure_page not in {0, 1}
                    or caption.page_number is None
                    or caption.page_number - figure_page > 3
                ):
                    break
                trailing.insert(0, figure)
            if len(trailing) < 2:
                continue
            if any(
                self._fenced_from_caption(figure, caption, explicit_captions) for figure in trailing
            ):
                # A region printed beyond another explicit caption belongs to
                # that caption's figure, whatever the reading order says.
                continue
            off_page = [
                figure
                for figure in trailing
                if (figure.parts[-1].page_number if figure.parts else figure.page_number)
                != caption.page_number
            ]
            if (
                off_page
                and all(
                    self._captioned_above_on_own_page(figure, explicit_captions)
                    for figure in off_page
                )
                and self._captions_figure_below(caption, grouped_ids)
            ):
                # A caption printed above a figure on its own page captions
                # that figure, not the previous page's panels (caption-above
                # layouts put those panels before it in reading order) — as
                # long as those panels sit under a caption of their own. A
                # figure split across the page break has none on its first page.
                continue

            next_figure_source = next(
                (source for source in figure_sources if source > caption.source_index),
                float("inf"),
            )
            current_label = self._caption_printed_label(caption)
            future_captions: list[CaptionCandidate] = []
            future_labels: set[str] = set()
            for later in explicit_captions[caption_index + 1 :]:
                label = self._caption_printed_label(later)
                if (
                    later.page_number is None
                    or caption.page_number is None
                    or not 0 <= later.page_number - caption.page_number <= 3
                    or later.source_index >= next_figure_source
                    or any(
                        caption.source_index < barrier < later.source_index
                        for barrier in self._caption_barriers
                    )
                    or label is None
                    or label == current_label
                    or label in future_labels
                ):
                    continue
                future_labels.add(label)
                future_captions.append(later)
            reserved_count = min(len(future_captions), len(trailing))
            if len(trailing) - reserved_count < 2:
                continue
            grouped_members = trailing[:-reserved_count] if reserved_count else trailing
            reserved_members = trailing[-reserved_count:] if reserved_count else []

            first_source = self._figure_source_indices[id(trailing[0])]
            evidence = [
                item
                for item in candidates
                if item.object_type == "figure"
                and first_source - 1 <= item.source_index < caption.source_index
                and self._is_short_panel_candidate(item)
            ]
            if len(evidence) < len(trailing):
                continue
            panel_targets = [
                target
                for target in self._figure_targets()
                if any(target.object_id == f"figure:{figure.figure_id}" for figure in trailing)
            ]
            evidence_assignments = assign_captions(
                evidence,
                panel_targets,
                ambiguity_margin=-1.0,
            )
            target_ids = {assignment.object_id for assignment in evidence_assignments}
            if None in target_ids or target_ids != {target.object_id for target in panel_targets}:
                continue
            primary = grouped_members[0]
            for member in grouped_members[1:]:
                primary.parts.extend(member.parts)
                primary.provenance.extend(member.provenance)
                grouped_ids.add(id(member))
            # The whole figure, not just its first panel's crop.
            primary.image_b64 = composite_panel_image(primary.parts) or primary.image_b64
            self._figure_source_indices[id(primary)] = max(
                self._figure_source_indices[id(item)] for item in grouped_members
            )
            evidence_by_id = {item.caption_id: item for item in evidence}
            grouped_target_ids = {f"figure:{figure.figure_id}" for figure in grouped_members}
            reserved_by_target = {
                f"figure:{figure.figure_id}": figure for figure in reserved_members
            }
            grouped_evidence = [
                evidence_by_id[item.caption_id]
                for item in evidence_assignments
                if item.object_id in grouped_target_ids
            ]
            descriptions[caption.caption_id] = [item.text for item in grouped_evidence]
            panel_owners.update({item.caption_id: id(primary) for item in grouped_evidence})
            caption_owners[caption.caption_id] = id(primary)
            caption_owners.update(
                {
                    future_caption.caption_id: id(member)
                    for future_caption, member in zip(
                        future_captions[:reserved_count], reserved_members, strict=True
                    )
                }
            )
            supporting_owners.update(
                {
                    item.caption_id: id(reserved_by_target[item.object_id])
                    for item in evidence_assignments
                    if item.object_id in reserved_by_target
                }
            )
        if grouped_ids:
            self.figures = [figure for figure in self.figures if id(figure) not in grouped_ids]
        return descriptions, panel_owners, supporting_owners, caption_owners

    @staticmethod
    def _captioned_above_on_own_page(
        figure: PaperFigure, explicit_captions: list[CaptionCandidate]
    ) -> bool:
        """Is an explicit caption printed above *figure* on the figure's own page?"""
        part = figure.parts[0] if figure.parts else None
        if part is None or part.bbox is None:
            return False
        x1, y1, x2, _y2 = part.bbox
        for item in explicit_captions:
            if item.page_number != part.page_number or item.bbox is None:
                continue
            overlap = min(item.bbox[2], x2) - max(item.bbox[0], x1)
            narrower = max(1.0, min(item.bbox[2] - item.bbox[0], x2 - x1))
            if item.bbox[3] <= y1 + 8 and overlap / narrower >= 0.2:
                return True
        return False

    def _captions_figure_below(self, caption: CaptionCandidate, grouped_ids: set[int]) -> bool:
        """Is an ungrouped figure printed right below *caption* on its page?"""
        if caption.bbox is None:
            return False
        cx1, _cy1, cx2, cy2 = caption.bbox
        for figure in self.figures:
            if id(figure) in grouped_ids:
                continue
            for part in figure.parts:
                if part.page_number != caption.page_number or part.bbox is None:
                    continue
                x1, y1, x2, _y2 = part.bbox
                overlap = min(cx2, x2) - max(cx1, x1)
                narrower = max(1.0, min(cx2 - cx1, x2 - x1))
                if y1 >= cy2 - 8 and overlap / narrower >= 0.2:
                    return True
        return False

    @staticmethod
    def _fenced_from_caption(
        figure: PaperFigure, caption: CaptionCandidate, explicit_captions: list[CaptionCandidate]
    ) -> bool:
        """Is another explicit caption printed between *figure* and *caption* on their page?"""
        part = figure.parts[-1] if figure.parts else None
        if part is None or part.bbox is None or caption.bbox is None:
            return False
        if part.page_number != caption.page_number:
            return False
        box = part.bbox
        if box[3] <= caption.bbox[1]:
            low, high = box[3], caption.bbox[1]
        elif caption.bbox[3] <= box[1]:
            low, high = caption.bbox[3], box[1]
        else:
            return False
        for other in explicit_captions:
            if other is caption or other.page_number != caption.page_number or other.bbox is None:
                continue
            width = max(0.0, min(other.bbox[2], box[2]) - max(other.bbox[0], box[0]))
            if (
                other.bbox[1] >= low - 2
                and other.bbox[3] <= high + 2
                and width / max(1.0, min(other.bbox[2] - other.bbox[0], box[2] - box[0])) >= 0.3
            ):
                return True
        return False

    def _absorb_nested_figures(self) -> None:
        """Drop a figure region that lies inside a larger figure region.

        Containment filtering keeps every image/chart box (``_PRESERVE_LABELS``
        in ``bibr.layout_utils``), so a whole-figure box and the panel boxes
        inside it all reach :meth:`_handle_figure` as separate figures. The
        outer box's crop already shows the inner one, so the inner figure is
        dropped; the outer takes its reading-order position when it is later.
        """
        single = list(single_figure_regions(self.figures))
        dropped: set[int] = set()
        for inner, inner_page, inner_box in single:
            inner_area = (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1])
            if inner_area <= 0:
                continue
            for outer, outer_page, outer_box in single:
                if (
                    outer is inner
                    or id(outer) in dropped
                    or outer_page != inner_page
                    or (outer_box[2] - outer_box[0]) * (outer_box[3] - outer_box[1]) <= inner_area
                ):
                    continue
                width = max(0.0, min(inner_box[2], outer_box[2]) - max(inner_box[0], outer_box[0]))
                height = max(0.0, min(inner_box[3], outer_box[3]) - max(inner_box[1], outer_box[1]))
                if width * height / inner_area >= self._NESTED_FIGURE_CONTAINMENT:
                    dropped.add(id(inner))
                    self._figure_source_indices[id(outer)] = max(
                        self._figure_source_indices[id(outer)],
                        self._figure_source_indices[id(inner)],
                    )
                    break
        if dropped:
            self.figures = [figure for figure in self.figures if id(figure) not in dropped]

    def _drop_tables_of_figures(self, captions: list[tuple[str | None, Box | None]]) -> None:
        """Drop an uncaptioned table that is a piece of a figure.

        The layout model boxes a row of axis labels between two panels as a
        table, or the frame a figure is drawn in. A box inside a figure is the
        figure's. So is one around several pictures if the caption of one of
        them stands right under the box; a caption inside the box belongs to a
        picture in a cell. *captions* pairs each labelled figure caption's box
        with the id of the figure that owns it.
        """
        figures = [
            (target, len(figure.parts))
            for figure, target in zip(self.figures, self._figure_targets(), strict=True)
        ]
        for table in list(self.tables):
            box = table.parts[0].bbox if len(table.parts) == 1 else None
            if table.caption or box is None:
                continue
            nested = [
                (target, pictures)
                for target, pictures in figures
                if target.page_number == table.parts[0].page_number
                and self._caption_overlap(box, target.bbox) >= self._NESTED_FIGURE_CONTAINMENT
            ]
            inside = any(
                target.bbox and self._box_area(box) < self._box_area(target.bbox)
                for target, _ in nested
            )
            owners = {target.object_id for target, _ in nested}
            framed = sum(pictures for _, pictures in nested) > 1 and any(
                owner in owners and self._stands_under(caption, box) for owner, caption in captions
            )
            if inside or framed:
                self.tables.remove(table)

    @staticmethod
    def _box_area(box: Box) -> float:
        return (box[2] - box[0]) * (box[3] - box[1])

    def _stands_under(self, caption: Box | None, box: Box | None) -> bool:
        """Is a caption printed right under a table's or figure's box?"""
        return bool(
            caption
            and box
            and 0 <= caption[1] - box[3] <= self._TABLE_BLOCK_MAX_GAP
            and _horizontal_overlap(caption, box) >= 0.5
        )

    def _take_figures_boxed_as_tables(self, candidates: list[CaptionCandidate]) -> None:
        """Turn an uncaptioned table that stands right over a figure caption into its figure.

        A figure drawn like a table (a grid of words in a frame) is boxed as
        one, and its caption then takes the next figure on the page. That is
        told by a page whose other figures each stand right over a caption of
        their own. On any other page the figure of the caption may be missing
        or printed on the next page, and the table's cells would be lost. So
        would those of a table whose own caption has found no table.
        """
        for table in list(self.tables):
            box = table.parts[0].bbox if len(table.parts) == 1 else None
            if table.caption or self._caption_inside(table) or box is None:
                continue
            page = table.parts[0].page_number
            on_page = [item for item in candidates if item.page_number == page]
            captions = [
                item.bbox
                for item in on_page
                if item.object_type == "figure" and self._EXPLICIT_FIGURE_RE.match(item.text)
            ]
            owned = {item.caption for item in self.tables}
            boxes = [
                box,
                *(figure.parts[0].bbox for figure in self.figures if figure.page_number == page),
            ]
            if (
                not 1 < len(boxes) <= len(captions)
                or any(
                    item.object_type == "table"
                    and self._TABLE_LABEL_RE.match(item.text)
                    and item.text not in owned
                    for item in on_page
                )
                or not all(
                    any(self._stands_under(caption, over) for caption in captions) for over in boxes
                )
            ):
                continue
            figure = PaperFigure(
                figure_id=len(self.figures) + 1,
                section_id=table.section_id,
                image_b64=None,
                caption=None,
                page_number=page,
                provenance=table.provenance,
                parts=[PaperFigurePart(page, box, None, table.parts[0].provenance)],
            )
            self._figure_source_indices[id(figure)] = self._table_source_indices[id(table)]
            self.figures.append(figure)
            self.figures.sort(key=lambda item: self._figure_source_indices[id(item)])
            self.tables.remove(table)

    def _group_figures_by_caption(
        self, candidates: list[CaptionCandidate], taken: dict[str, int]
    ) -> tuple[dict[str, int], dict[str, tuple[int, list[str]]]]:
        """Group the figure regions printed around one explicit caption into one figure.

        :meth:`_group_panel_figures` needs one panel letter per region and only
        looks before the caption in reading order, so unlettered panels, fewer
        letters than boxes, or a caption printed above its figure all stay one
        figure per box. The geometry pass finds groups next to each explicit
        caption and the area where panel labels can belong to that group.

        The caption itself still goes through the global solve, which sees the
        group's union box. Short panel labels inside the group (or inside a
        single region seeded alone) become its evidence instead of competing
        with the caption.

        Returns the panel-label owners, and per anchor caption the merged
        figure's identity with its panel labels, whose descriptions are
        appended to the caption only when the solve gives it that figure.
        """
        anchors: list[CaptionCandidate] = []
        rivals: list[CaptionCandidate] = []
        for item in candidates:
            if item.object_type != "figure":
                continue
            if self._EXPLICIT_FIGURE_RE.match(item.text) or self._FIGURE_ANCHOR_RE.match(item.text):
                anchors.append(item)
            elif OTHER_FLOAT_CAPTION_RE.match(item.text):
                # It anchors no group of its own, but it keeps its regions out
                # of a neighbouring Figure's group.
                rivals.append(item)
        if not anchors:
            return {}, {}
        body_boxes: dict[int, list[Box]] = {}
        for region in self.region_summaries:
            if (
                region.label in self._ANCHOR_BODY_LABELS
                and region.bbox is not None
                and len(region.content or "") >= self._ANCHOR_BODY_MIN_CHARS
            ):
                body_boxes.setdefault(region.page, []).append(region.bbox)
        panel_owners: dict[str, int] = {}
        anchor_groups: dict[str, tuple[int, list[str]]] = {}
        members: set[int] = set()
        for anchor, cluster, reach in figure_groups(
            self.figures, anchors, rivals, body_boxes, taken
        ):
            cluster.sort(key=lambda item: self._figure_source_indices[id(item)])
            primary = cluster[0]
            for member in cluster[1:]:
                primary.parts.extend(member.parts)
                primary.provenance.extend(member.provenance)
                members.add(id(member))
            primary.image_b64 = composite_panel_image(primary.parts) or primary.image_b64
            self._figure_source_indices[id(primary)] = max(
                self._figure_source_indices[id(item)] for item in cluster
            )
            labels = [
                item
                for item in candidates
                if item.object_type == "figure"
                and item.page_number == anchor.page_number
                and item.bbox is not None
                and item is not anchor
                and item.caption_id not in taken
                and self._is_short_panel_candidate(item)
                and item.bbox[0] >= reach[0]
                and item.bbox[1] >= reach[1]
                and item.bbox[2] <= reach[2]
                and item.bbox[3] <= reach[3]
            ]
            panel_owners.update({item.caption_id: id(primary) for item in labels})
            anchor_groups[anchor.caption_id] = (id(primary), [item.text for item in labels])
        if members:
            self.figures = [figure for figure in self.figures if id(figure) not in members]
        return panel_owners, anchor_groups

    def _claim_anchor_groups(
        self,
        assignments: list[CaptionAssignment],
        anchor_groups: dict[str, tuple[int, list[str]]],
    ) -> list[CaptionAssignment]:
        """Give an abstaining caption the figure grouped around it, when nothing else took it.

        The solve abstains when a caption's two best edges score alike, as
        for a caption printed between two figures. The figure that
        :meth:`_group_figures_by_caption` seeded from this caption is the
        geometric reading; the caption takes it when the solve left it
        unowned.
        """
        figure_id_by_identity = {
            id(figure): f"figure:{figure.figure_id}" for figure in self.figures
        }
        taken = {item.object_id for item in assignments if item.object_id is not None}
        claimed: list[CaptionAssignment] = []
        for assignment in assignments:
            owner = anchor_groups.get(assignment.caption_id, (None, []))[0]
            object_id = figure_id_by_identity.get(owner) if owner is not None else None
            if (
                assignment.object_id is None
                and assignment.ambiguous
                and object_id is not None
                and object_id not in taken
            ):
                taken.add(object_id)
                assignment = CaptionAssignment(
                    caption_id=assignment.caption_id,
                    object_id=object_id,
                    score=0.0,
                    reasons=("same_page", "anchor_group"),
                )
            claimed.append(assignment)
        return claimed

    def _leave_out_figure_lettering(self, candidates: list[CaptionCandidate]) -> None:
        """Take no single word inside a figure ("EVs" over a drawing) for a caption.

        It is a part of the picture, like the names of its axes.
        """
        figures = [target for target in self._figure_targets() if target.bbox is not None]
        for item in candidates:
            if (
                item.object_type == "figure"
                and re.fullmatch(r"\w{2,}", item.text.strip())
                and any(
                    target.page_number == item.page_number
                    and self._caption_overlap(item.bbox, target.bbox)
                    >= self._NESTED_FIGURE_CONTAINMENT
                    for target in figures
                )
            ):
                self._non_caption_candidate_reasons[item.caption_id] = ("figure_lettering",)

    def _is_short_panel_candidate(self, candidate: CaptionCandidate) -> bool:
        text = self._caption_useful_text(candidate.text)
        return bool(
            text
            and not self._EXPLICIT_FIGURE_RE.match(text)
            and len(text) <= 60
            and len(text.split()) <= 6
            and not text.endswith((".", ":", ";", "?", "!"))
        )

    @staticmethod
    def _table_label(caption: str | None) -> str | None:
        # The whole printed label, so "Table 3.1" and "Table 3.2" on adjacent
        # pages are two tables, not one continued.
        label = caption_label(caption, "table")
        return normalize_label(label) if label is not None else None

    def _group_continuation_tables(
        self, candidates: list[CaptionCandidate]
    ) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
        fragment_ids = set(self._table_caption_fragments.values())
        table_candidates = [
            item
            for item in candidates
            if item.object_type == "table"
            and item.caption_id not in fragment_ids
            and item.caption_id not in self._confirmed_table_caption_owners
        ]
        table_targets = self._table_targets()
        preliminary = list(assign_captions(table_candidates, table_targets, same_page_only=True))
        candidate_by_id = {item.caption_id: item for item in candidates}
        caption_by_object = {
            assignment.object_id: candidate_by_id[assignment.caption_id]
            for assignment in preliminary
            if assignment.object_id is not None
        }
        for table in self.tables:
            confirmed_caption_id = next(
                (
                    caption_id
                    for caption_id, owner_id in self._confirmed_table_caption_owners.items()
                    if owner_id == id(table)
                ),
                None,
            )
            if confirmed_caption_id is not None:
                # The id was recorded at parse time; de-duplication may since
                # have elected a different cluster member as canonical, and
                # only canonical members are in ``candidate_by_id``. Indexing
                # it directly raised KeyError, which ParseSegmentStage turned
                # into parse_failed — dropping the whole paper.
                canonical_id = self._caption_canonical_by_id.get(
                    confirmed_caption_id, confirmed_caption_id
                )
                confirmed_candidate = candidate_by_id.get(canonical_id)
                if confirmed_candidate is not None:
                    caption_by_object[f"table:{table.table_id}"] = confirmed_candidate
        for table in self.tables:
            candidate = caption_by_object.get(f"table:{table.table_id}")
            table.caption = candidate.text if candidate else None

        base_candidate_by_identity = {
            id(table): caption_by_object.get(f"table:{table.table_id}") for table in self.tables
        }
        continuation_owners: dict[str, int] = {}
        grouped: list[PaperTable] = []
        group_last_source: dict[int, int] = {}
        last_header_keys: dict[int, list[str]] = {}
        pending_frames: dict[int, list[pd.DataFrame]] = {}
        pending_html_parts: dict[int, list[tuple[str, int]]] = {}
        for table in self.tables:
            if not grouped:
                grouped.append(table)
                group_last_source[id(table)] = self._table_source_indices[id(table)]
                continue
            previous = grouped[-1]
            previous_candidate = base_candidate_by_identity.get(id(previous))
            current_candidate = base_candidate_by_identity.get(id(table))
            previous_label = self._table_label(previous.caption)
            current_label = self._table_label(table.caption)
            part_df = self._with_empty_last_columns(table.df, previous.df)
            same_column_count = len(previous.df.columns) == len(part_df.columns)
            previous_header_keys = [
                _header_key(item) for item in flatten_dataframe_columns(previous.df.columns)
            ]
            current_header_keys = [
                _header_key(item) for item in flatten_dataframe_columns(part_df.columns)
            ]
            same_headers = same_column_count and current_header_keys in (
                previous_header_keys,
                last_header_keys.get(id(previous)),
            )
            has_named_headers = len(previous_header_keys) >= 2 and any(previous_header_keys)
            adjacent_page = (
                previous.parts
                and table.parts
                and previous.parts[-1].page_number is not None
                and table.parts[0].page_number == previous.parts[-1].page_number + 1
            )
            explicit_continuation = is_continuation_caption(
                table.caption, "table", allow_inline_marker=True
            )
            same_explicit_label = previous_label is not None and previous_label == current_label
            continuation_of_previous = bool(
                explicit_continuation and previous_label is not None and current_label is None
            )
            previous_last_source = group_last_source[id(previous)]
            current_source = self._table_source_indices[id(table)]
            no_heading_barrier = not any(
                previous_last_source < barrier < current_source
                for barrier in self._caption_barriers
            )
            no_new_table_label = not any(
                item.object_type == "table"
                and item.caption_id not in fragment_ids
                and previous_last_source < item.source_index < current_source
                for item in candidates
            )
            previous_bbox = previous.parts[-1].bbox if previous.parts else None
            current_bbox = table.parts[0].bbox if table.parts else None
            horizontally_aligned = self._tables_horizontally_aligned(previous_bbox, current_bbox)
            strict_page_edge = bool(
                previous_bbox is not None
                and current_bbox is not None
                and previous_bbox[3] >= 800
                and current_bbox[1] <= 200
            )
            # Journals with tall running headers/footers often end a page-bottom
            # table above y=800 or begin the next page's continuation below
            # y=200. When both parts share the same horizontal footprint and no
            # intervening content ended the table run, allow that margin band.
            relaxed_page_edge = bool(
                previous_bbox is not None
                and current_bbox is not None
                and horizontally_aligned
                and previous_bbox[3] >= 650
                and current_bbox[1] <= 260
            )
            between = self._printed_between(previous_last_source, current_source, previous_bbox)
            notes = self._table_goes_on_notes(previous_last_source, current_source)
            # Printed sideways, a table ends at the right edge of its page, and its next
            # part begins at the left one. A part that repeats the column names is joined
            # there, too. A table that ends in the middle of its page is over.
            title_box = bbox_to_tuple(previous_candidate.bbox) if previous_candidate else None
            repeats_header = bool(
                has_named_headers
                and same_column_count
                and _same_names(previous_header_keys, current_header_keys)
                and previous_bbox is not None
                and current_bbox is not None
                and (
                    previous_bbox[2] >= 650 and current_bbox[0] <= 260
                    if title_box and is_turned(title_box)
                    else previous_bbox[3] >= 650 and current_bbox[1] <= 260
                )
            )
            page_edge_continuation = strict_page_edge or relaxed_page_edge or repeats_header
            row_cut_off = bool(
                adjacent_page and previous.parts[-1].page_number in self._tables_cut_after_page
            )
            # Whatever else was read between them, a note says that the table goes on.
            announced_part = bool(
                notes
                and adjacent_page
                and same_column_count
                and (current_candidate is None or explicit_continuation)
                and current_label in (None, previous_label)
                and (previous_label is None or notes <= {None, previous_label})
            )
            implicit_repeated_header = bool(
                current_candidate is None
                and previous_label is not None
                and previous_candidate is not None
                and previous_candidate.caption_id in self._table_caption_fragments
                and page_edge_continuation
                and no_new_table_label
            )
            stacked = self._is_stacked_table_block(previous_bbox, current_bbox, previous, table)
            # Over a block with column names of its own, the words are its title.
            unnamed = same_headers or any(
                self._NUMBER_CELL_RE.fullmatch(name)
                for name in flatten_dataframe_columns(part_df.columns)[1:]
            )
            rows_between = [
                item
                for item in candidates
                if unnamed
                and previous_last_source < item.source_index < current_source
                and self._is_row_between(item, previous_bbox, current_bbox)
            ]
            run_ended = self._ends_table_run(
                previous_last_source,
                current_source,
                [item for item in candidates if item not in rows_between],
                between,
            )
            # A caption printed under a table stands under its last part only. The note
            # that ends the part before tells them from two tables with the same columns.
            captioned_last = bool(
                previous.caption is None and current_candidate is not None and notes
            )
            uncaptioned_part = bool(
                (current_candidate is None or captioned_last)
                and self._caption_inside(table) is None
                and same_column_count
                and (
                    (
                        previous_label is not None
                        and ((adjacent_page and page_edge_continuation) or stacked)
                    )
                    or (
                        previous_label is None
                        and adjacent_page
                        and same_headers
                        and has_named_headers
                        and horizontally_aligned
                        and page_edge_continuation
                    )
                )
                and not run_ended
            )
            if not (
                no_heading_barrier
                and (
                    (
                        adjacent_page
                        and (
                            (
                                same_column_count
                                and (same_explicit_label or continuation_of_previous)
                            )
                            or (same_headers and implicit_repeated_header)
                        )
                    )
                    or uncaptioned_part
                    or announced_part
                    or row_cut_off
                )
            ):
                grouped.append(table)
                group_last_source[id(table)] = current_source
                continue
            pieces = _continuation_pieces(previous.df.columns, part_df)
            if pieces is None:
                grouped.append(table)
                group_last_source[id(table)] = current_source
                continue
            previous.parts.extend(table.parts)
            previous.provenance.extend(table.provenance)
            # Accumulate frames per survivor and concatenate once at the end of
            # the loop instead of O(K^2) repeated pd.concat and HTML joins.
            pid = id(previous)
            frames = pending_frames.get(pid)
            if frames is None:
                frames = pending_frames[pid] = [previous.df]
                pending_html_parts[pid] = [(previous.tbl_html, 0)]
            for item in rows_between:
                row = [item.text, *[""] * (len(previous.df.columns) - 1)]
                frames.append(pd.DataFrame([row], columns=previous.df.columns))
                cell = f'<td colspan="{len(row)}">{html_lib.escape(item.text)}</td>'
                pending_html_parts[pid].append((f"<table><tr>{cell}</tr></table>", 0))
                self._non_caption_candidate_reasons[item.caption_id] = ("table_row",)
            frames.extend(pieces)
            strip_rows = (
                0
                if len(pieces) != 1 or _is_synthetic_int_columns(part_df.columns)
                else (table.header_rows or 1)
            )
            pending_html_parts[pid].append((table.tbl_html, strip_rows))
            self._table_source_indices[pid] = min(
                self._table_source_indices[pid], self._table_source_indices[id(table)]
            )
            group_last_source[pid] = current_source
            last_header_keys[pid] = current_header_keys
            if current_candidate is not None and captioned_last:
                previous.caption = table.caption
                base_candidate_by_identity[pid] = current_candidate
                self._confirmed_table_caption_owners[current_candidate.caption_id] = pid
            elif current_candidate is not None and (explicit_continuation or same_explicit_label):
                continuation_owners[current_candidate.caption_id] = pid
        for table in grouped:
            frames = pending_frames.get(id(table))
            if frames is not None:
                table.df = _stack_frames(frames)
                # Preserve one HTML <table> per printed piece per Schema v13
                # (matching ``floats_normalize.merge_table_continuations_with_remap``
                # and ``TableExport.html``), while ``table.df`` / ``contents`` holds
                # the deduplicated merged rows.
                table.tbl_html = (
                    self._merge_continuation_table_html(pending_html_parts.get(id(table), []))
                    or "\n".join(part.tbl_html for part in table.parts if part.tbl_html)
                    or frame_html(table.df)
                )
        self.tables = grouped
        fragment_owners = {
            self._table_caption_fragments[candidate.caption_id]: id(table)
            for table in grouped
            if (candidate := base_candidate_by_identity.get(id(table))) is not None
            and candidate.caption_id in self._table_caption_fragments
        }
        confirmed_owners = {
            candidate.caption_id: id(table)
            for table in grouped
            if (candidate := base_candidate_by_identity.get(id(table))) is not None
            and candidate.caption_id in self._confirmed_table_caption_owners
        }
        return continuation_owners, fragment_owners, confirmed_owners

    @classmethod
    def _caption_inside(cls, table: PaperTable) -> str | None:
        """The labelled caption that was read as a part of *table*."""
        match = cls._HTML_CAPTION_RE.match(table.tbl_html or "")
        text = html_lib.unescape(re.sub(r"<[^<>]*>", "", match[1])).strip() if match else ""
        return text if caption_label(text, "table") else None

    @staticmethod
    def _merge_continuation_table_html(parts: list[tuple[str, int]]) -> str:
        """Join multi-page table HTML pieces per Schema v13 (one ``<table>`` per printed piece).

        Continuation pieces whose first row was restored as data (``strip_rows == 0``)
        have any page-local ``<thead>`` / ``<th>`` demoted to ``<tbody>`` / ``<td>`` so
        each piece's HTML stays consistent with the merged ``contents`` matrix.
        """
        non_empty = [
            (html_str, strip) for html_str, strip in parts if html_str and html_str.strip()
        ]
        if not non_empty:
            return ""
        rendered = [non_empty[0][0]]
        for html_str, strip_rows in non_empty[1:]:
            if strip_rows == 0:
                rendered.append(demote_continuation_table_headers(html_str))
            else:
                rendered.append(html_str)
        return "\n".join(rendered)

    @staticmethod
    def _with_empty_last_columns(df: pd.DataFrame, first: pd.DataFrame) -> pd.DataFrame:
        """A table's next part with the last columns that only its *first* part has.

        A last column with neither a name nor a cell is a strip of the page that
        the first part's box took in. Boxed without it, the next part would have
        another number of columns and count as a table of its own.
        """
        extra = first.iloc[:, len(df.columns) :]
        if (
            not len(extra.columns)
            or any(map(_header_key, flatten_dataframe_columns(extra.columns)))
            or extra.astype(str).ne("").any(axis=None)
        ):
            return df
        return pd.concat([df, extra.iloc[:0].reindex(df.index, fill_value="")], axis=1)

    @staticmethod
    def _tables_horizontally_aligned(
        previous_bbox: tuple[float, float, float, float] | None,
        current_bbox: tuple[float, float, float, float] | None,
    ) -> bool:
        """Whether two table pieces share at least half of the narrower piece's x-span."""
        if previous_bbox is None or current_bbox is None:
            return False
        width = max(
            0.0, min(previous_bbox[2], current_bbox[2]) - max(previous_bbox[0], current_bbox[0])
        )
        narrower = max(
            1.0, min(previous_bbox[2] - previous_bbox[0], current_bbox[2] - current_bbox[0])
        )
        return width / narrower >= 0.5

    def _is_stacked_table_block(
        self,
        previous_bbox: tuple[float, float, float, float] | None,
        current_bbox: tuple[float, float, float, float] | None,
        previous: PaperTable,
        table: PaperTable,
    ) -> bool:
        """Is *table* a block printed directly under *previous* on the same page?"""
        if (
            previous_bbox is None
            or current_bbox is None
            or not previous.parts
            or not table.parts
            or previous.parts[-1].page_number != table.parts[0].page_number
        ):
            return False
        width = max(
            0.0, min(previous_bbox[2], current_bbox[2]) - max(previous_bbox[0], current_bbox[0])
        )
        narrower = max(
            1.0, min(previous_bbox[2] - previous_bbox[0], current_bbox[2] - current_bbox[0])
        )
        gap = current_bbox[1] - previous_bbox[3]
        return (
            width / narrower >= 0.5
            and -self._TABLE_BLOCK_MAX_GAP / 6 <= gap <= self._TABLE_BLOCK_MAX_GAP
        )

    def _ends_table_run(
        self,
        previous_source: int,
        current_source: int,
        candidates: list[CaptionCandidate],
        between: list[RegionSummary],
    ) -> bool:
        """Is anything printed between two table parts that ends the first table?

        A caption of any kind, a figure, a table note, or a body paragraph
        between them means the second part is a table of its own (one whose
        caption the layout model missed), not a continuation. A note that the
        table goes on ("(Contd.)") says the opposite.
        """
        if any(previous_source < item.source_index < current_source for item in candidates):
            return True
        return any(
            region.label in self._TABLE_RUN_ENDING_LABELS
            or (
                region.label in self._ANCHOR_BODY_LABELS
                and len(region.content or "") >= self._ANCHOR_BODY_MIN_CHARS
            )
            for region in between
            if not self._TABLE_GOES_ON_RE.fullmatch((region.content or "").strip())
        )

    def _printed_between(
        self, previous_source: int, current_source: int, table_box: Box | None
    ) -> list[RegionSummary]:
        """The regions between two table parts, without the page heads and the cells
        of the first part (in *table_box*) that the layout model took for other text.
        """
        page = self.region_summaries[previous_source].page
        return [
            region
            for source, region in enumerate(
                self.region_summaries[previous_source + 1 : current_source], previous_source + 1
            )
            if source not in self._running_head_sources
            and not (region.page == page and _reaches_into(region.bbox, table_box))
        ]

    def _table_goes_on_notes(self, previous_source: int, current_source: int) -> set[str | None]:
        """The numbers of the tables that notes between two parts say go on: "Table 2
        (Continued)". None stands for a note without a number. Under a figure on the
        same page such a note is the figure's.
        """
        notes: set[str | None] = set()
        figure_page = None
        for region in self.region_summaries[previous_source + 1 : current_source]:
            text = " ".join((region.content or "").split())
            if region.label in self._DECORATION_LABELS:  # a picture or a chart
                figure_page = region.page
            elif self._TABLE_GOES_ON_RE.fullmatch(text):
                label = self._table_label(text)
                if label is not None or region.page != figure_page:
                    notes.add(label)
        return notes

    def _is_row_between(self, item: CaptionCandidate, above: Box | None, below: Box | None) -> bool:
        """Is a short unlabelled caption box a row printed between two blocks of one table?"""
        slack = self._TABLE_BLOCK_MAX_GAP / 6
        return bool(
            item.bbox
            and above
            and below
            and self._is_short_panel_candidate(item)
            and item.bbox[1] >= above[3] - slack
            and item.bbox[3] <= below[1] + slack
            and item.bbox[0] >= min(above[0], below[0]) - slack
            and item.bbox[2] <= max(above[2], below[2]) + slack
        )

    def _is_decoration_shaped(self, figure: PaperFigure) -> bool:
        """Does this figure have publisher-furniture geometry?

        Geometry and region label only — ownership is the caller's business
        (see :meth:`_suppress_unowned_decoration_figures`). A multipart figure
        is never decoration: parts are only ever joined by panel grouping,
        which is itself caption evidence.
        """
        if self._figure_source_labels.get(id(figure)) not in self._DECORATION_LABELS:
            return False
        if len(figure.parts) != 1:
            return False
        part = figure.parts[0]
        if part.bbox is None or part.page_number is None:
            return False
        x1, y1, x2, y2 = part.bbox
        height = y2 - y1
        if height > self._DECORATION_MAX_HEIGHT:
            return False
        if (x2 - x1) * height > self._DECORATION_MAX_AREA:
            return False
        if self._is_front_page(part.page_number):
            # Front-page badges sit anywhere: beside the byline, under the
            # masthead, against the DOI block. No band restriction applies.
            return True
        # Past the front page only page furniture and icons qualify — a
        # badge-sized region inside the body column there may be a real
        # (small) float, but an icon-sized one is a licence or access mark.
        return (
            y1 >= self._DECORATION_FOOTER_TOP
            or x2 <= self._DECORATION_MARGIN
            or x1 >= self._PAGE_SPAN - self._DECORATION_MARGIN
            or (
                (x2 - x1) * height < self._DECORATION_ICON_MAX_AREA
                and max(x2 - x1, height) < self._DECORATION_ICON_MAX_SIDE
            )
        )

    def _assignment_veto_reason(
        self,
        candidate: CaptionCandidate,
        target: CaptionTarget | None,
    ) -> str | None:
        """Why the parse refuses a matcher edge, or ``None`` when it stands.

        Called once, from the assignment loop in :meth:`_finalize_media`. A
        vetoed edge becomes an ``object_id=None`` assignment, so decoration
        suppression sees the veto without replaying it.
        """
        if target is None:
            return None
        bare_table_label_nearby = (
            candidate.object_type == "table"
            and bool(self._BARE_TABLE_LABEL_RE.fullmatch(candidate.text))
            and abs(candidate.source_index - target.source_index) <= 2
        )
        # Side-margin/rotated captions sit horizontally beside their float at
        # the same vertical band; column-wise reading order can read main-column
        # headings between the float and the sidebar without crossing sections.
        same_page_side_by_side = (
            candidate.page_number is not None
            and candidate.page_number == target.page_number
            and candidate.bbox is not None
            and target.bbox is not None
            and _horizontal_overlap(candidate.bbox, target.bbox) < 0.2
            and _vertical_overlap(candidate.bbox, target.bbox) >= 0.5
        )
        # Nor does a heading beside the caption separate the two: reading order
        # went to the body and back, as for a caption in the margin column.
        if (
            not bare_table_label_nearby
            and not same_page_side_by_side
            and any(
                min(candidate.source_index, target.source_index)
                < barrier
                < max(candidate.source_index, target.source_index)
                and not self._stands_beside(
                    self._caption_barrier_boxes.get(barrier), candidate.bbox
                )
                for barrier in self._caption_barriers
            )
        ):
            return "heading_boundary"
        return None

    @staticmethod
    def _stands_beside(heading: Box | None, caption: Box | None) -> bool:
        """Is a heading printed level with a caption, so in another column?"""
        return bool(heading and caption and _vertical_overlap(heading, caption) >= 0.5)

    def _recover_unowned_captions(
        self,
        finalized: list[CaptionAssignment],
        candidate_by_id: dict[str, CaptionCandidate],
        figure_by_id: dict[str, PaperFigure],
        table_by_id: dict[str, PaperTable],
        figure_id_by_identity: dict[int, str],
        table_id_by_identity: dict[int, str],
    ) -> None:
        """Bind unowned explicit captions to uncaptioned same-page floats or mislabeled regions.

        Handles three generalizable layout-model failures without inventing floats
        when no physical float evidence exists on the page:
        1. Same-page uncaptioned float of the same type left unclaimed due to
           side-margin bounds or multi-target tie-breaking against already-claimed floats.
        2. Unowned explicit figure caption on a page with empty ``table`` region(s)
           (raster figures/diagrams with no text layer misclassified as ``table``).
        3. Unowned explicit table caption adjacent to a contiguous stack of
           ``footnote``/``vision_footnote`` rows misclassified by layout.
        """
        taken = {item.object_id for item in finalized if item.object_id is not None}
        owned_labels: dict[str, set[str]] = {"figure": set(), "table": set()}
        for fig in self.figures:
            if fig.caption and (lbl := caption_label(fig.caption, "figure")):
                owned_labels["figure"].add(normalize_label(lbl))
        for tbl in self.tables:
            if tbl.caption and (lbl := caption_label(tbl.caption, "table")):
                owned_labels["table"].add(normalize_label(lbl))

        target_by_id = {t.object_id: t for t in [*self._figure_targets(), *self._table_targets()]}
        empty_tables = self._empty_table_regions
        used_empty_tables: set[int] = set()
        used_footnote_srcs: set[int] = set()
        next_fig_num = max((f.figure_id for f in self.figures), default=0) + 1
        next_tbl_num = max((t.table_id for t in self.tables), default=0) + 1

        def _spatial_gap(
            cap_box: tuple[float, float, float, float],
            tgt_box: tuple[float, float, float, float],
        ) -> float | None:
            h_ov = _horizontal_overlap(cap_box, tgt_box)
            v_ov = _vertical_overlap(cap_box, tgt_box)
            if h_ov >= 0.15:
                gap = max(0.0, cap_box[1] - tgt_box[3], tgt_box[1] - cap_box[3])
                return gap if gap <= 250.0 else None
            if v_ov >= 0.35:
                gap = max(0.0, cap_box[0] - tgt_box[2], tgt_box[0] - cap_box[2])
                return gap if gap <= 250.0 else None
            return None

        def _is_last_pair(cap_idx: int) -> bool:
            """Are one figure caption and one figure left on the page?"""
            page_number = eligible_cands[cap_idx][0].page_number
            figures = [
                fig
                for obj_id, fig in figure_by_id.items()
                if obj_id not in taken
                and (target := target_by_id.get(obj_id)) is not None
                and target.page_number == page_number
            ]
            empty = [
                r_idx
                for r_idx, region in enumerate(empty_tables)
                if region[0] == page_number and r_idx not in used_empty_tables
            ]
            return (
                page_number is not None
                and len(figures) + len(empty) == 1
                and not any(self._is_decoration_shaped(fig) for fig in figures)
                and not _competing_cands(cap_idx, "figure", page_number)
            )

        def _separated(page_number: int, cap_box: Box, box: Box) -> bool:
            """Does text stand between a caption and a figure? In two columns, a
            caption or a figure that stands between them parts them, too."""
            area = box_union(cap_box, box)
            one_column = _horizontal_overlap(cap_box, box) >= 0.15
            return any(
                region.page == page_number
                and region.bbox is not None
                and not (one_column and region.label in {"image", "chart", "figure_title"})
                and _horizontal_overlap(region.bbox, area) > 0
                and _vertical_overlap(region.bbox, area) > 0
                # What lies inside one of the two is a part of it.
                and box_union(region.bbox, cap_box) != cap_box
                and box_union(region.bbox, box) != box
                for region in self.region_summaries
            )

        def _blocked_by_heading(src_a: int, src_b: int, box_a: tuple, box_b: tuple) -> bool:
            if _horizontal_overlap(box_a, box_b) < 0.2 and _vertical_overlap(box_a, box_b) >= 0.35:
                return False
            lo, hi = min(src_a, src_b), max(src_a, src_b)
            return any(lo < barrier < hi for barrier in self._caption_barriers)

        # Pre-collect all eligible unowned explicit captions so each caption can
        # respect closer competing captions on the same page before consuming
        # shared empty regions or footnote stacks.
        eligible_cands: dict[int, tuple[CaptionCandidate, bool, bool, str | None]] = {}
        for idx, item in enumerate(finalized):
            if (
                item.object_id is not None
                or item.caption_id in self._non_caption_candidate_reasons
                or any(reason.startswith("duplicate_of:") for reason in item.reasons)
            ):
                continue
            cand = candidate_by_id.get(item.caption_id)
            if cand is None or cand.bbox is None or cand.page_number is None:
                continue
            is_fig = cand.object_type == "figure" and bool(
                self._EXPLICIT_FIGURE_RE.match(cand.text)
            )
            is_tbl = cand.object_type == "table" and bool(self._TABLE_LABEL_RE.match(cand.text))
            cand_kind: Literal["figure", "table"] = (
                "table" if cand.object_type == "table" else "figure"
            )
            if not (is_fig or is_tbl) or is_continuation_caption(
                cand.text, cand_kind, allow_inline_marker=True
            ):
                continue
            printed_lbl = self._caption_printed_label(cand)
            if printed_lbl is not None and printed_lbl in owned_labels[cand.object_type]:
                continue
            eligible_cands[idx] = (cand, is_fig, is_tbl, printed_lbl)
        resolved_idxs: set[int] = set()

        def _competing_cands(
            cur_idx: int, obj_type: str, page_number: int
        ) -> list[CaptionCandidate]:
            return [
                c
                for c_idx, (c, _f, _t, _lbl) in eligible_cands.items()
                if c_idx != cur_idx
                and c_idx not in resolved_idxs
                and c.object_type == obj_type
                and c.page_number == page_number
            ]

        def _table_run_gap(
            cap_cand: CaptionCandidate,
            first_src: int,
            first_bbox: tuple[float, float, float, float],
        ) -> float | None:
            if cap_cand.bbox is None:
                return None
            if _blocked_by_heading(cap_cand.source_index, first_src, cap_cand.bbox, first_bbox):
                return None
            side_by_side = (
                _horizontal_overlap(cap_cand.bbox, first_bbox) < 0.2
                and _vertical_overlap(cap_cand.bbox, first_bbox) >= 0.35
            )
            if side_by_side:
                g = max(0.0, cap_cand.bbox[0] - first_bbox[2], first_bbox[0] - cap_cand.bbox[2])
                return g if g <= 100.0 else None
            if _horizontal_overlap(cap_cand.bbox, first_bbox) >= 0.15:
                g = first_bbox[1] - cap_cand.bbox[3]
                return g if 0.0 <= g <= 60.0 else None
            return None

        def _has_tabular_evidence(texts: list[str]) -> bool:
            if any("\t" in t or "|" in t or re.search(r"\S\s{3,}\S", t) for t in texts):
                return True
            if all(printed_marker(t) is None for t in texts):
                # Bullet/itemized table rows (e.g. "+ - ..." / "- ...").
                bullet_rows = sum(1 for t in texts if re.match(r"^[+\-•*]\s+\S", t))
                if bullet_rows >= max(2, len(texts) // 2):
                    return True
                # Reject sentence-like prose declarations (e.g. COI/funding notes
                # ending in terminal punctuation) when no explicit delimiters exist.
                if any(t.rstrip().endswith((".", "!", "?")) for t in texts):
                    return False
                # Key-value rows ("Metric: 42") or short non-sentence item labels.
                kv_rows = sum(1 for t in texts if re.match(r"^[^.!?]{1,40}:\s+\S", t))
                if kv_rows >= max(2, len(texts) // 2):
                    return True
                if all(1 <= len(t.split()) <= 5 for t in texts):
                    return True
            return False

        def _caption_separates_boxes(
            page_number: int,
            box_a: tuple[float, float, float, float],
            box_b: tuple[float, float, float, float],
            own_caption_id: str,
        ) -> bool:
            top_lo = min(box_a[3], box_b[3])
            bot_hi = max(box_a[1], box_b[1])
            left_lo = min(box_a[2], box_b[2])
            right_hi = max(box_a[0], box_b[0])
            for c in candidate_by_id.values():
                if (
                    c.caption_id == own_caption_id
                    or c.page_number != page_number
                    or c.bbox is None
                    or c.object_type != "figure"
                    or not self._EXPLICIT_FIGURE_RE.match(c.text)
                ):
                    continue
                cy = (c.bbox[1] + c.bbox[3]) / 2.0
                cx = (c.bbox[0] + c.bbox[2]) / 2.0
                if top_lo <= cy <= bot_hi and (
                    _horizontal_overlap(c.bbox, box_a) >= 0.15
                    or _horizontal_overlap(c.bbox, box_b) >= 0.15
                ):
                    return True
                if left_lo <= cx <= right_hi and (
                    _vertical_overlap(c.bbox, box_a) >= 0.25
                    or _vertical_overlap(c.bbox, box_b) >= 0.25
                ):
                    return True
            return False

        def _is_panel_companion(
            cap_cand: CaptionCandidate,
            primary_bbox: tuple[float, float, float, float],
            other_bbox: tuple[float, float, float, float],
        ) -> bool:
            assert cap_cand.bbox is not None and cap_cand.page_number is not None
            if _caption_separates_boxes(
                cap_cand.page_number, primary_bbox, other_bbox, cap_cand.caption_id
            ):
                return False
            # Side-by-side panels in the same horizontal band.
            if _vertical_overlap(primary_bbox, other_bbox) >= 0.35:
                h_gap = max(0.0, primary_bbox[0] - other_bbox[2], other_bbox[0] - primary_bbox[2])
                return h_gap <= 60.0
            # Tightly stacked panels on the exact same vertical side of the caption.
            if _horizontal_overlap(primary_bbox, other_bbox) >= 0.35:
                v_gap = max(0.0, primary_bbox[1] - other_bbox[3], other_bbox[1] - primary_bbox[3])
                if v_gap > 35.0:
                    return False
                same_above = (
                    primary_bbox[3] <= cap_cand.bbox[1] + 5.0
                    and other_bbox[3] <= cap_cand.bbox[1] + 5.0
                )
                same_below = (
                    primary_bbox[1] >= cap_cand.bbox[3] - 5.0
                    and other_bbox[1] >= cap_cand.bbox[3] - 5.0
                )
                return same_above or same_below
            return False

        for idx, (cand, is_fig, is_tbl, printed_lbl) in eligible_cands.items():
            assert cand.bbox is not None and cand.page_number is not None
            if printed_lbl is not None and printed_lbl in owned_labels[cand.object_type]:
                continue

            text = self._caption_display_text_by_id.get(cand.caption_id, cand.text)
            if is_tbl and (frag_id := self._table_caption_fragments.get(cand.caption_id)):
                text = f"{text} {candidate_by_id[frag_id].text}".strip()

            # A page's last figure and last caption belong together at any distance.
            last_pair = is_fig and _is_last_pair(idx)

            # 1. Bind to an existing uncaptioned same-type float on the same page.
            pool: dict[str, PaperFigure] | dict[str, PaperTable] = (
                figure_by_id if is_fig else table_by_id
            )
            competing_3a = _competing_cands(idx, cand.object_type, cand.page_number)
            candidates_3a: list[tuple[float, int, str]] = []
            for obj_id in pool:
                if obj_id in taken:
                    continue
                tgt = target_by_id.get(obj_id)
                if (
                    tgt is None
                    or tgt.page_number != cand.page_number
                    or tgt.bbox is None
                    or self._assignment_veto_reason(cand, tgt) is not None
                ):
                    continue
                gap = _spatial_gap(cand.bbox, tgt.bbox)
                if (
                    gap is None
                    and last_pair
                    and not _separated(cand.page_number, cand.bbox, tgt.bbox)
                ):
                    gap = 0.0
                if gap is not None:
                    candidates_3a.append((gap, tgt.source_index, obj_id))
            candidates_3a.sort()
            if candidates_3a and (
                len(candidates_3a) == 1 or candidates_3a[1][0] - candidates_3a[0][0] > 15.0
            ):
                best_gap, _, best_id = candidates_3a[0]
                best_tgt = target_by_id[best_id]
                best_box = best_tgt.bbox
                contested_by_other = best_box is not None and any(
                    other.bbox is not None
                    and self._caption_printed_label(other) != printed_lbl
                    and self._assignment_veto_reason(other, best_tgt) is None
                    and (other_gap := _spatial_gap(other.bbox, best_box)) is not None
                    and (
                        "target_contention" in finalized[idx].reasons
                        or other_gap <= best_gap + 100.0
                    )
                    for other in competing_3a
                )
                if not contested_by_other:
                    pool[best_id].caption = text
                    taken.add(best_id)
                    resolved_idxs.add(idx)
                    if printed_lbl is not None:
                        owned_labels[cand.object_type].add(printed_lbl)
                    finalized[idx] = CaptionAssignment(
                        cand.caption_id,
                        best_id,
                        0.0,
                        ("same_page", "recovered_unowned"),
                    )
                    continue

            # 2. For unowned figure captions, promote empty `table` region(s) on the page,
            # reserving any region closer to another unowned explicit figure caption and
            # requiring positive panel evidence before grouping multiple regions.
            if is_fig and empty_tables:
                competing_figs = _competing_cands(idx, "figure", cand.page_number)
                matches: list[tuple[float, int, tuple[float, float, float, float], int, int]] = []
                for r_idx, (r_page, r_bbox, r_src, r_sec) in enumerate(empty_tables):
                    if (
                        r_idx in used_empty_tables
                        or r_page != cand.page_number
                        or _blocked_by_heading(cand.source_index, r_src, cand.bbox, r_bbox)
                    ):
                        continue
                    gap = _spatial_gap(cand.bbox, r_bbox)
                    if (
                        gap is None
                        and last_pair
                        and not _separated(cand.page_number, cand.bbox, r_bbox)
                    ):
                        gap = 0.0
                    if gap is None:
                        continue
                    reserved_for_competitor = any(
                        other.bbox is not None
                        and not _blocked_by_heading(other.source_index, r_src, other.bbox, r_bbox)
                        and (og := _spatial_gap(other.bbox, r_bbox)) is not None
                        and og < gap - 1e-6
                        for other in competing_figs
                    )
                    if not reserved_for_competitor:
                        matches.append((gap, r_idx, r_bbox, r_src, r_sec))
                if matches:
                    matches.sort()
                    best_gap, _, best_bbox, _, _ = matches[0]
                    chosen = [matches[0]]
                    for m in matches[1:]:
                        if m[0] <= best_gap + 60.0 and _is_panel_companion(cand, best_bbox, m[2]):
                            chosen.append(m)
                    for _, r_idx, _, _, _ in chosen:
                        used_empty_tables.add(r_idx)
                    parts = [
                        PaperFigurePart(
                            page_number=cand.page_number,
                            bbox=r_bbox,
                            image_b64=None,
                            provenance=[Provenance(page_no=cand.page_number, bbox=r_bbox)],
                        )
                        for _, _, r_bbox, _, _ in chosen
                    ]
                    provs = [p.provenance[0] for p in parts if p.provenance]
                    sec_id = self._caption_candidate_sections.get(cand.caption_id, chosen[0][4])
                    fig = PaperFigure(
                        figure_id=next_fig_num,
                        section_id=sec_id,
                        image_b64=None,
                        caption=text,
                        page_number=cand.page_number,
                        provenance=provs,
                        parts=parts,
                    )
                    next_fig_num += 1
                    fig_src = max(m[3] for m in chosen)
                    self._figure_source_indices[id(fig)] = fig_src
                    insert_at = next(
                        (
                            pos
                            for pos, existing in enumerate(self.figures)
                            if self._figure_source_indices.get(id(existing), 10**9) > fig_src
                        ),
                        len(self.figures),
                    )
                    self.figures.insert(insert_at, fig)
                    obj_id = f"figure:{fig.figure_id}"
                    figure_by_id[obj_id] = fig
                    figure_id_by_identity[id(fig)] = obj_id
                    taken.add(obj_id)
                    resolved_idxs.add(idx)
                    if printed_lbl is not None:
                        owned_labels["figure"].add(printed_lbl)
                    finalized[idx] = CaptionAssignment(
                        cand.caption_id,
                        obj_id,
                        0.0,
                        ("same_page", "recovered_empty_table_figure"),
                    )
                    continue

            # 3. For unowned table captions, recover adjacent mislabeled footnote-row stacks,
            # skipping consumed region indices, numbered/marked prose footnotes, and stacks
            # closer to a competing unowned table caption.
            if is_tbl:
                # Resolve each summary against ``self._footnotes._records`` on this
                # page so rows > 200 chars retain full untruncated text (RegionSummary.content
                # is capped at 200 chars) and exact record indices can be removed.
                matched_rec_indices: set[int] = set()

                def _resolve_note_text_and_rec(
                    raw_summary: str,
                    page_num: int,
                    _matched: set[int] = matched_rec_indices,
                ) -> tuple[str, int | None]:
                    stripped = raw_summary.strip()
                    norm_prefix = " ".join(stripped.split())
                    if not norm_prefix:
                        return "", None
                    # Prefer an exact normalized match first.
                    for r_i, (r_txt, r_page, *_rest) in enumerate(self._footnotes._records):
                        if r_i in _matched or r_page != page_num:
                            continue
                        if " ".join(r_txt.split()) == norm_prefix:
                            _matched.add(r_i)
                            return r_txt.strip(), r_i
                    # Fall back to prefix match when RegionSummary truncated at 200 chars.
                    if len(raw_summary) >= 200:
                        for r_i, (r_txt, r_page, *_rest) in enumerate(self._footnotes._records):
                            if r_i in _matched or r_page != page_num:
                                continue
                            if " ".join(r_txt.split()).startswith(norm_prefix):
                                _matched.add(r_i)
                                return r_txt.strip(), r_i
                    return stripped, None

                page_notes: list[_TableNote] = []
                for src_idx, reg in enumerate(self.region_summaries):
                    if (
                        src_idx in used_footnote_srcs
                        or reg.page != cand.page_number
                        or reg.label not in {"footnote", "vision_footnote"}
                        or reg.bbox is None
                        or not (reg.content or "").strip()
                    ):
                        continue
                    full_txt, rec_idx = _resolve_note_text_and_rec(
                        reg.content or "", cand.page_number
                    )
                    if full_txt:
                        page_notes.append(_TableNote(src_idx, reg.bbox, full_txt, rec_idx))

                runs: list[list[_TableNote]] = []
                cur_run: list[_TableNote] = []
                for note in page_notes:
                    note_txt = note.text
                    has_cols = bool(
                        "\t" in note_txt or "|" in note_txt or re.search(r"\S\s{3,}\S", note_txt)
                    )
                    if _opens_table_note(note_txt) or (
                        printed_marker(note_txt) is not None and not has_cols
                    ):
                        if len(cur_run) >= 2:
                            runs.append(cur_run)
                        cur_run = []
                        continue
                    if not cur_run:
                        cur_run = [note]
                        continue
                    previous = cur_run[-1]
                    v_gap = note.bbox[1] - previous.bbox[3]
                    if (
                        note.source_index == previous.source_index + 1
                        and -5.0 <= v_gap <= 30.0
                        and _horizontal_overlap(previous.bbox, note.bbox) >= 0.25
                    ):
                        cur_run.append(note)
                    else:
                        if len(cur_run) >= 2:
                            runs.append(cur_run)
                        cur_run = [note]
                if len(cur_run) >= 2:
                    runs.append(cur_run)

                competing_tbls = _competing_cands(idx, "table", cand.page_number)
                best_run = None
                best_run_gap = float("inf")
                for run in runs:
                    run_texts_cand = [note.text for note in run]
                    if not _has_tabular_evidence(run_texts_cand):
                        continue
                    first = run[0]
                    g = _table_run_gap(cand, first.source_index, first.bbox)
                    if g is None:
                        continue
                    reserved_for_competitor = any(
                        (og := _table_run_gap(other, first.source_index, first.bbox)) is not None
                        and og < g - 1e-6
                        for other in competing_tbls
                    )
                    if not reserved_for_competitor and g < best_run_gap:
                        best_run_gap = g
                        best_run = run

                if best_run is not None:
                    row_texts = [note.text for note in best_run]
                    union_box = (
                        min(reg.bbox[0] for reg in best_run),
                        min(reg.bbox[1] for reg in best_run),
                        max(reg.bbox[2] for reg in best_run),
                        max(reg.bbox[3] for reg in best_run),
                    )
                    df = pd.DataFrame(
                        [[t] for t in row_texts[1:]], columns=[row_texts[0]], dtype=str
                    )
                    tbl_html = (
                        "<table><tbody>"
                        + "".join(f"<tr><td>{html_lib.escape(t)}</td></tr>" for t in row_texts)
                        + "</tbody></table>"
                    )
                    prov = [Provenance(page_no=cand.page_number, bbox=union_box)]
                    part = PaperTablePart(
                        page_number=cand.page_number,
                        bbox=union_box,
                        tbl_html=tbl_html,
                        df=df.copy(deep=True),
                        provenance=list(prov),
                    )
                    sec_id = self._caption_candidate_sections.get(
                        cand.caption_id, self._current_section_id
                    )
                    tbl = PaperTable(
                        table_id=next_tbl_num,
                        df=df,
                        tbl_html=tbl_html,
                        section_id=sec_id,
                        caption=text,
                        page_number=cand.page_number,
                        provenance=prov,
                        parts=[part],
                        header_rows=0,
                    )
                    next_tbl_num += 1
                    tbl_src = best_run[0].source_index
                    self._table_source_indices[id(tbl)] = tbl_src
                    insert_at = next(
                        (
                            pos
                            for pos, existing in enumerate(self.tables)
                            if self._table_source_indices.get(id(existing), 10**9) > tbl_src
                        ),
                        len(self.tables),
                    )
                    self.tables.insert(insert_at, tbl)
                    obj_id = f"table:{tbl.table_id}"
                    table_by_id[obj_id] = tbl
                    table_id_by_identity[id(tbl)] = obj_id
                    taken.add(obj_id)
                    resolved_idxs.add(idx)
                    used_footnote_srcs.update(row.source_index for row in best_run)
                    if printed_lbl is not None:
                        owned_labels["table"].add(printed_lbl)
                    finalized[idx] = CaptionAssignment(
                        cand.caption_id,
                        obj_id,
                        0.0,
                        ("same_page", "recovered_footnote_table"),
                    )
                    consumed_keys = {(" ".join(t.split()), cand.page_number) for t in row_texts}
                    removed_indices = {
                        row.record_index for row in best_run if row.record_index is not None
                    }
                    removed_indices.update(
                        r_i
                        for r_i, rec in enumerate(self._footnotes._records)
                        if rec[1] == cand.page_number
                        and (" ".join(rec[0].split()), rec[1]) in consumed_keys
                    )
                    if removed_indices:
                        removed_sorted = sorted(removed_indices)
                        self._footnotes._records = [
                            rec
                            for r_i, rec in enumerate(self._footnotes._records)
                            if r_i not in removed_indices
                        ]
                        for cid, prev_count in list(
                            self._caption_candidate_footnote_counts.items()
                        ):
                            self._caption_candidate_footnote_counts[cid] = prev_count - bisect_left(
                                removed_sorted, prev_count
                            )
                    remaining_keys = {
                        (" ".join(rec[0].split()), rec[1]) for rec in self._footnotes._records
                    }
                    self._footnotes._seen -= consumed_keys - remaining_keys

    def _suppress_unowned_decoration_figures(
        self,
        finalized: list[CaptionAssignment],
        figure_by_id: dict[str, PaperFigure],
    ) -> None:
        """Drop badge-shaped figures the finished assignment left unowned.

        *finalized* is the assignment list ``_finalize_media`` has already
        built: grouping owners, the matcher pass with its vetoes applied, the
        non-caption abstentions and the duplicate abstentions. Ownership is
        therefore read off the real run rather than modelled — same candidate
        set, same vetoes, same target ids, same matcher call — which is what
        two earlier preview-based versions of this method could not achieve.

        Ownership is the only permission this method has. Both code paths that
        set ``PaperFigure.caption`` in ``_finalize_media`` — the panel-caption
        loop and the assignment loop — put the matching assignment into
        *finalized*, so a figure absent from ``owned`` has ``caption is None``
        at this instant. Asserted, not assumed, by
        ``test_suppression_reads_captions_that_are_already_attached``: nothing
        dropped carried a caption, and the figures kept already had theirs.

        What this does NOT bound: a decoration-shaped region is a live matcher
        target, so it can win an explicit caption and survive — captioned and
        spurious. See ``test_a_badge_that_wins_a_caption_survives_captioned``.
        The geometry predicate is not consulted before matching and this method
        never overrides an assignment, so that case is out of reach here.
        """
        owned = {item.object_id for item in finalized if item.object_id is not None}
        dropped = [
            figure
            for figure in self.figures
            if f"figure:{figure.figure_id}" not in owned and self._is_decoration_shaped(figure)
        ]
        if not dropped:
            return
        logger.debug("Dropping %d unowned decoration figure(s)", len(dropped))
        dropped_identities = {id(figure) for figure in dropped}
        self.figures = [figure for figure in self.figures if id(figure) not in dropped_identities]
        # ``figure_by_id`` is not read again below today; kept in step so a
        # later statement cannot resolve a figure that is no longer exported.
        for figure in dropped:
            figure_by_id.pop(f"figure:{figure.figure_id}", None)

    def _sides_of_captions(
        self,
        finalized: list[CaptionAssignment],
        candidate_by_id: dict[str, CaptionCandidate],
        targets: dict[str, CaptionTarget],
    ) -> dict[str, int]:
        """Does the paper print captions over its figures and tables (above 0) or under them?

        Captions at a page break do not count, as it is not clear what they belong to.
        """
        at_breaks = {self._source_of_region.get(pair.caption) for pair in self._page_break_captions}
        sides: dict[str, int] = {"figure": 0, "table": 0}
        for item in finalized:
            caption, target = candidate_by_id[item.caption_id], targets.get(item.object_id or "")
            kind: FloatKind = "table" if caption.object_type == "table" else "figure"
            if (
                target is not None
                and target.object_type == kind
                and target.page_number == caption.page_number
                and target.bbox is not None
                and caption.bbox is not None
                and caption.source_index not in at_breaks
                and caption_label(caption.text, kind) is not None
                and _horizontal_overlap(caption.bbox, target.bbox) > 0
            ):
                sides[kind] += 1 if self._stands_over(caption.bbox, target.bbox) else -1
        return sides

    @staticmethod
    def _stands_over(caption: Box, box: Box) -> bool:
        return caption[1] + caption[3] < box[1] + box[3]

    def _take_captions_at_page_breaks(
        self,
        finalized: list[CaptionAssignment],
        candidate_by_id: dict[str, CaptionCandidate],
    ) -> bool:
        """Give tables and figures the captions that only a page break parts from them.

        They have found no caption on their own page. The caption has found nothing on its
        page either, or it took what stands on its wrong side: in a paper that prints
        captions over its figures, a caption at the foot of a page is not that of the figure
        above it. Returns whether a figure or table has lost its caption in this way.
        """
        targets = {
            item.object_id: item for item in (*self._figure_targets(), *self._table_targets())
        }
        sides = self._sides_of_captions(finalized, candidate_by_id, targets)
        index_of = {
            (caption.source_index, caption.object_type): index
            for index, item in enumerate(finalized)
            if not any(reason.startswith("duplicate_of:") for reason in item.reasons)
            and (caption := candidate_by_id[item.caption_id])
        }
        floats: dict[str, PaperFigure | PaperTable] = {
            **{f"figure:{item.figure_id}": item for item in self.figures},
            **{f"table:{item.table_id}": item for item in self.tables},
        }

        def display_text(index: int) -> str:
            caption_id = finalized[index].caption_id
            return self._caption_display_text_by_id.get(
                caption_id, candidate_by_id[caption_id].text
            )

        def is_waiting(object_id: str, kind: FloatKind) -> bool:
            caption = floats[object_id].caption or ""
            return caption_label(caption, kind) is None and (
                bool(_FLOAT_NOTE_RE.match(caption)) or not named_otherwise(caption)
            )

        def has_choice(index: int, kind: FloatKind) -> bool:
            """Is there something on its own page that a caption belongs to or could belong to?"""
            page = candidate_by_id[finalized[index].caption_id].page_number
            return finalized[index].object_id is not None or any(
                object_id.startswith(kind)
                and any(part.page_number == page for part in item.parts)
                and is_waiting(object_id, kind)
                for object_id, item in floats.items()
            )

        def at_page_break(pair: PageBreakCaption) -> str | None:
            """The table or figure at the other side of the page break."""
            region = self.region_summaries[self._source_of_region[pair.float_region]]
            return next(
                (
                    object_id
                    for object_id, item in floats.items()
                    if object_id.startswith(pair.kind)
                    and any(
                        part.page_number == region.page
                        and self._caption_overlap(region.bbox, part.bbox)
                        >= self._NESTED_FIGURE_CONTAINMENT
                        for part in item.parts
                    )
                    and not (isinstance(item, PaperFigure) and self._is_decoration_shaped(item))
                ),
                None,
            )

        def is_on_wrong_side(index: int, pair: PageBreakCaption) -> bool:
            """Has a caption at a page break taken a figure that is not its own?"""
            owner = finalized[index].object_id or ""
            box, target = candidate_by_id[finalized[index].caption_id].bbox, targets.get(owner)
            return (
                sides[pair.kind] != 0
                and target is not None
                and target.bbox is not None
                and box is not None
                and self._stands_over(box, target.bbox) != pair.comes_first
                and floats[owner].caption == display_text(index)
            )

        def is_listed(pair: PageBreakCaption) -> bool:
            """Is it one of several captions that stand together without a figure?

            The layout model takes the lines of such a list for text, too, and then they are
            not among the captions.
            """
            source = self._source_of_region.get(pair.neighbour) if pair.neighbour else None
            return source is not None and (
                source not in captions
                or any(
                    finalized[index].object_id is None
                    for (other, _kind), index in index_of.items()
                    if other == source
                )
            )

        lost = changed = False
        captions = {candidate_by_id[item.caption_id].source_index for item in finalized}
        waiting = [pair for pair in self._page_break_captions if not is_listed(pair)]
        while waiting:
            changed = False
            for pair in list(waiting):
                index = index_of.get((self._source_of_region.get(pair.caption, -1), pair.kind))
                object_id = at_page_break(pair)
                side = sides[pair.kind] if pair.comes_first else -sides[pair.kind]
                # A table stands under its caption unless the paper shows something else, and
                # so does a figure that is printed right below one.
                unusual = pair.contested or (pair.kind == "table" and not pair.comes_first)
                if (
                    index is None
                    or object_id is None
                    or (unusual and side < 1)
                    or (side < 0 and has_choice(index, pair.kind))
                ):
                    waiting.remove(pair)
                    continue
                if not is_waiting(object_id, pair.kind):
                    continue
                owner = finalized[index].object_id
                if owner is not None:
                    if not is_on_wrong_side(index, pair):
                        continue
                    floats[owner].caption = None
                    lost = True
                text, found = display_text(index), floats[object_id]
                if found.caption and not (
                    _FLOAT_NOTE_RE.match(found.caption) or is_bare_label(text, pair.kind)
                ):
                    # A paragraph next to the figure, taken for its caption.
                    for other, item in enumerate(finalized):
                        if item.object_id == object_id and display_text(other) == found.caption:
                            finalized[other] = CaptionAssignment(
                                item.caption_id, None, 0.0, ("caption_at_page_break",)
                            )
                            found.caption = None
                            break
                found.caption = f"{text}\n{found.caption}" if found.caption else text
                finalized[index] = CaptionAssignment(
                    finalized[index].caption_id, object_id, 0.0, ("page_break",)
                )
                waiting.remove(pair)
                changed = True
            if not changed:
                break
        return lost

    def _take_nearby_labels(self) -> None:
        """Give a figure whose caption was not found the label printed next to it.

        Layout can take a caption for a note or for running text, so any region
        that opens like a figure caption counts. The nearest pair comes first; a
        figure takes one label, and none that another figure has. A caption with
        such figures above and below it may be either's, so neither takes it.
        """
        waiting = [f for f in self.figures if not f.label and not named_otherwise(f.caption)]
        taken = {normalize_label(figure.label) for figure in self.figures if figure.label}
        nearby: list[tuple[float, int, str]] = []
        for region in self.region_summaries if waiting else ():
            label = opening_label(region.content, "figure")
            if label is None or region.bbox is None:
                continue
            near: list[tuple[float, int, str]] = []
            sides: set[str] = set()
            for index, figure in enumerate(waiting):
                for part in figure.parts:
                    if part.page_number != region.page or part.bbox is None:
                        continue
                    gap = box_gap(region.bbox, part.bbox)
                    if gap <= self._NEARBY_LABEL_GAP:
                        near.append((gap, index, label))
                        sides.add(_vertical_gap(region.bbox, part.bbox, 0)[1])
            if not sides >= {"caption_before", "caption_after"}:
                nearby += near
        for _gap, index, label in sorted(nearby):
            if not waiting[index].label and normalize_label(label) not in taken:
                waiting[index].label = label
                taken.add(normalize_label(label))

    def _uncaptioned_plate(self, page: int) -> PaperFigure | None:
        """The first figure of a page that holds only figures without a caption."""
        figures = [figure for figure in self.figures if figure.page_number == page]
        if any(figure.caption or figure.label for figure in figures) or any(
            region.label in self._TABLE_AND_REFERENCE_LABELS
            or (
                region.label not in self._PAGE_FURNITURE_LABELS
                and len(region.content or "") >= self._ANCHOR_BODY_MIN_CHARS
            )
            for region in self.region_summaries
            if region.page == page
        ):
            return None
        return figures[0] if figures else None

    def _take_unowned_legends(
        self,
        finalized: list[CaptionAssignment],
        candidate_by_id: dict[str, CaptionCandidate],
    ) -> None:
        """Give figures without a caption the legends that no figure has.

        A manuscript lists its legends apart from its figures. A figure with a
        printed label takes the one legend with that label. Without labels, the
        figures take the legends in order, but only where nothing else can be
        meant: the list numbers at least two figures, from 1 on, and is followed by
        as many pages, each with a figure and nothing else, to the end of the paper.
        """

        def is_waiting(figure: PaperFigure) -> bool:
            return not figure.caption or len(figure.caption.split()) <= 2

        def legend(index: int) -> CaptionCandidate:
            return candidate_by_id[finalized[index].caption_id]

        def goes_on(candidate: CaptionCandidate) -> bool:
            """Is it a paragraph that goes on with a sentence ("... are given in" /
            "Fig. 2. The yield rose")?"""
            return (
                candidate.caption_id in self._captions_after_open_text
                and self.region_summaries[candidate.source_index].label in self._ANCHOR_BODY_LABELS
            )

        def give(figure: PaperFigure, index: int) -> None:
            caption_id, text = legend(index).caption_id, legend(index).text
            figure.caption = self._caption_display_text_by_id.get(caption_id, text)
            figure.label = opening_label(text, "figure")
            finalized[index] = CaptionAssignment(
                caption_id, f"figure:{figure.figure_id}", 0.0, ("legend_list",)
            )

        owned = {
            normalize_label(figure.label)
            for figure in self.figures
            if figure.label and not is_waiting(figure)
        }
        found: dict[str, list[int]] = {}
        for index, item in enumerate(finalized):
            text = legend(index).text
            label = normalize_label(opening_label(text, "figure") or "")
            if (
                label
                and label not in owned
                and item.object_id is None
                and not goes_on(legend(index))
                and not any(reason.startswith("duplicate_of:") for reason in item.reasons)
            ):
                found.setdefault(label, []).append(index)
        legends = {label: indices[0] for label, indices in found.items() if len(indices) == 1}

        for figure in self.figures:
            label = normalize_label(figure.label or "")
            if label in legends and is_waiting(figure):
                give(figure, legends.pop(label))

        ordered = sorted(legends, key=lambda label: legend(legends[label]).source_index)
        if len(ordered) < 2 or ordered != [str(n + 1) for n in range(len(ordered))]:
            return
        last = legend(legends[ordered[-1]]).page_number or 0
        pages = range(last + 1, max(region.page for region in self.region_summaries) + 1)
        plates = [plate for page in pages if (plate := self._uncaptioned_plate(page)) is not None]
        if len(pages) == len(plates) == len(ordered):
            for plate, label in zip(plates, ordered, strict=True):
                give(plate, legends[label])

    def _finalize_media(self) -> CaptionAssignmentReceipt:
        """Group explicit multipart media, assign captions globally, and retain abstentions."""

        active_candidates, duplicate_assignments = self._deduplicate_caption_candidates()
        # Ownership of a bare-label/fragment composition is recorded at parse
        # time, but de-duplication may since have elected a different cluster
        # member as canonical while later lookups use the canonical id. Re-key
        # once so every lookup below sees canonical ids (a duplicated bare
        # label is always non-canonical: ties go to the lower source_index).
        self._table_caption_fragments = {
            self._caption_canonical_by_id.get(label_id, label_id): fragment_id
            for label_id, fragment_id in self._table_caption_fragments.items()
        }
        self._confirmed_table_caption_owners = {
            self._caption_canonical_by_id.get(label_id, label_id): owner_id
            for label_id, owner_id in self._confirmed_table_caption_owners.items()
        }
        self._absorb_nested_figures()
        (
            panel_descriptions,
            panel_owner_ids,
            supporting_figure_owner_ids,
            panel_caption_owner_ids,
        ) = self._group_panel_figures(active_candidates)
        # Before renumbering, so the provisional ids the number bonus compares
        # against count each grouped figure once.
        anchored_panel_owner_ids, anchor_groups = self._group_figures_by_caption(
            active_candidates,
            {**panel_owner_ids, **supporting_figure_owner_ids, **panel_caption_owner_ids},
        )
        panel_owner_ids.update(anchored_panel_owner_ids)
        (
            continuation_owners,
            fragment_owners,
            confirmed_table_caption_owners,
        ) = self._group_continuation_tables(active_candidates)
        self._take_figures_boxed_as_tables(active_candidates)
        self._leave_out_figure_lettering(
            [item for item in active_candidates if item.caption_id not in panel_owner_ids]
        )

        # The matcher compares a printed figure number with these provisional
        # ids. A badge or icon on a page with no caption (it can own none:
        # the solve is same-page only) would shift every later id by one, so
        # it is numbered after the rest (``_reconcile_media_ids`` restores
        # document order afterwards).
        caption_pages = {candidate.page_number for candidate in active_candidates}
        decoration = {
            id(figure)
            for figure in self.figures
            if self._is_decoration_shaped(figure)
            and figure.parts[0].page_number not in caption_pages
        }
        numbered = [figure for figure in self.figures if id(figure) not in decoration]
        numbered += [figure for figure in self.figures if id(figure) in decoration]
        for index, figure in enumerate(numbered, 1):
            figure.figure_id = index
            figure.caption = None
        for index, table in enumerate(self.tables, 1):
            table.table_id = index
            table.caption = None

        matching_candidates = [
            candidate
            for candidate in active_candidates
            if candidate.caption_id not in panel_owner_ids
            and candidate.caption_id not in supporting_figure_owner_ids
            and candidate.caption_id not in panel_caption_owner_ids
            and candidate.caption_id not in continuation_owners
            and candidate.caption_id not in fragment_owners
            and candidate.caption_id not in confirmed_table_caption_owners
            and candidate.caption_id not in self._non_caption_candidate_reasons
        ]
        # A caption owns a float on its own page only, so cross-page edges
        # stay out of the solve: one that outscored a caption's same-page
        # edge would win and leave the caption with no owner at all.
        # A figure that already owns its panel caption is not a target
        # either: the solve would hand it a second caption, and the figure
        # that caption belongs to would stay uncaptioned.
        panel_captioned = set(panel_caption_owner_ids.values())
        captioned = {
            f"figure:{figure.figure_id}" for figure in self.figures if id(figure) in panel_captioned
        }
        # Nor is a table whose label and title were confirmed at parse time:
        # it would take the next table's label.
        confirmed = set(confirmed_table_caption_owners.values())
        captioned |= {f"table:{table.table_id}" for table in self.tables if id(table) in confirmed}
        assignments = list(
            assign_captions(
                matching_candidates,
                [
                    target
                    for target in (*self._figure_targets(), *self._table_targets())
                    if target.object_id not in captioned
                ],
                same_page_only=True,
            )
        )
        assignments = self._claim_anchor_groups(assignments, anchor_groups)
        candidate_by_id = {item.caption_id: item for item in self._caption_candidates}
        figure_by_id = {f"figure:{item.figure_id}": item for item in self.figures}
        table_by_id = {f"table:{item.table_id}": item for item in self.tables}
        target_by_id = {
            target.object_id: target for target in [*self._figure_targets(), *self._table_targets()]
        }
        figure_id_by_identity = {
            id(figure): f"figure:{figure.figure_id}" for figure in self.figures
        }
        table_id_by_identity = {id(table): f"table:{table.table_id}" for table in self.tables}
        finalized: list[CaptionAssignment] = [
            CaptionAssignment(
                caption_id=caption_id,
                object_id=figure_id_by_identity[owner_id],
                score=0.0,
                reasons=("panel_evidence", "bounded_sequence"),
            )
            for caption_id, owner_id in panel_owner_ids.items()
        ]
        finalized.extend(
            CaptionAssignment(
                caption_id=caption_id,
                object_id=figure_id_by_identity[owner_id],
                score=0.0,
                reasons=("owner_evidence", "bounded_sequence"),
            )
            for caption_id, owner_id in supporting_figure_owner_ids.items()
        )
        finalized.extend(
            CaptionAssignment(
                caption_id=caption_id,
                object_id=figure_id_by_identity[owner_id],
                score=0.0,
                reasons=(
                    "panel_caption",
                    "bounded_sequence",
                    f"panel_evidence:{len(panel_descriptions.get(caption_id, []))}",
                ),
            )
            for caption_id, owner_id in panel_caption_owner_ids.items()
        )
        finalized.extend(
            CaptionAssignment(
                caption_id=caption_id,
                object_id=table_id_by_identity[owner_id],
                score=0.0,
                reasons=("confirmed_caption_sequence",),
            )
            for caption_id, owner_id in confirmed_table_caption_owners.items()
        )
        finalized.extend(
            CaptionAssignment(
                caption_id=caption_id,
                object_id=table_id_by_identity[owner_id],
                score=0.0,
                reasons=("continuation_evidence",),
            )
            for caption_id, owner_id in continuation_owners.items()
        )
        finalized.extend(
            CaptionAssignment(
                caption_id=caption_id,
                object_id=table_id_by_identity[owner_id],
                score=0.0,
                reasons=("caption_fragment", "confirmed_by_table"),
            )
            for caption_id, owner_id in fragment_owners.items()
        )
        active_ids = {candidate.caption_id for candidate in active_candidates}
        finalized.extend(
            CaptionAssignment(
                caption_id=caption_id,
                object_id=None,
                score=0.0,
                reasons=reasons,
            )
            for caption_id, reasons in self._non_caption_candidate_reasons.items()
            if caption_id in active_ids
        )
        for caption_id, owner_id in confirmed_table_caption_owners.items():
            text = self._caption_display_text_by_id.get(
                caption_id, candidate_by_id[caption_id].text
            )
            if table_fragment_id := self._table_caption_fragments.get(caption_id):
                text = f"{text} {candidate_by_id[table_fragment_id].text}".strip()
            table_by_id[table_id_by_identity[owner_id]].caption = text
        for caption_id, owner_id in panel_caption_owner_ids.items():
            text = self._caption_display_text_by_id.get(
                caption_id, candidate_by_id[caption_id].text
            )
            evidence = panel_descriptions.get(caption_id, [])
            descriptions = [item for item in evidence if self._panel_description(item)]
            if descriptions:
                text = f"{text} | {'; '.join(descriptions)}"
            figure_by_id[figure_id_by_identity[owner_id]].caption = text
        for assignment in assignments:
            candidate = candidate_by_id[assignment.caption_id]
            target = target_by_id.get(assignment.object_id or "")
            veto_reason = self._assignment_veto_reason(candidate, target)
            if veto_reason is not None:
                assignment = CaptionAssignment(
                    assignment.caption_id,
                    None,
                    0.0,
                    (*assignment.reasons, veto_reason),
                )
            elif (
                assignment.object_id in figure_by_id
                and figure_by_id[assignment.object_id].caption
                and self._is_short_panel_candidate(candidate)
            ):
                # Grouping already captioned this figure; a short label the
                # solve gives it is one of its panel labels, not its caption.
                assignment = CaptionAssignment(
                    assignment.caption_id,
                    assignment.object_id,
                    assignment.score,
                    (*assignment.reasons, "panel_evidence"),
                    assignment.ambiguous,
                )
            elif assignment.object_id in figure_by_id:
                text = self._caption_display_text_by_id.get(candidate.caption_id, candidate.text)
                evidence = panel_descriptions.get(candidate.caption_id, [])
                anchor_owner, anchor_descriptions = anchor_groups.get(
                    candidate.caption_id, (None, [])
                )
                if anchor_owner == id(figure_by_id[assignment.object_id]):
                    evidence = anchor_descriptions
                descriptions = [item for item in evidence if self._panel_description(item)]
                if descriptions:
                    text = f"{text} | {'; '.join(descriptions)}"
                figure_by_id[assignment.object_id].caption = text
                if evidence:
                    assignment = CaptionAssignment(
                        assignment.caption_id,
                        assignment.object_id,
                        assignment.score,
                        (*assignment.reasons, f"panel_evidence:{len(evidence)}"),
                        assignment.ambiguous,
                    )
            elif assignment.object_id in table_by_id:
                text = self._caption_display_text_by_id.get(candidate.caption_id, candidate.text)
                if table_fragment_id := self._table_caption_fragments.get(candidate.caption_id):
                    text = f"{text} {candidate_by_id[table_fragment_id].text}".strip()
                table_by_id[assignment.object_id].caption = text
            finalized.append(assignment)

        finalized.extend(duplicate_assignments)
        for _ in range(2):
            self._recover_unowned_captions(
                finalized,
                candidate_by_id,
                figure_by_id,
                table_by_id,
                figure_id_by_identity,
                table_id_by_identity,
            )
            # A figure that lost a wrong caption is free for the right one on its page.
            if not self._take_captions_at_page_breaks(finalized, candidate_by_id):
                break
        # Every caption is attached now. Its printed label is what in-text
        # mentions resolve by (``detect_xrefs``); the ids stay provisional.
        for figure in self.figures:
            figure.label = caption_label(figure.caption, "figure")
        for table in self.tables:
            table.caption = table.caption or self._caption_inside(table)
            table.label = caption_label(table.caption, "table")
        self._drop_tables_of_figures(
            [
                (item.object_id, candidate_by_id[item.caption_id].bbox)
                for item in finalized
                if self._EXPLICIT_FIGURE_RE.match(candidate_by_id[item.caption_id].text)
                and item.reasons != ("page_break",)
            ]
        )
        # ``finalized`` is complete here, so unowned means unowned. Delete
        # before ``_reconcile_media_ids`` renumbers, and it renumbers the
        # survivors only; no assignment can name a deleted figure, so the list
        # it rewrites needs no repair.
        self._suppress_unowned_decoration_figures(finalized, figure_by_id)
        self._take_nearby_labels()
        self._take_unowned_legends(finalized, candidate_by_id)
        finalized = self._reconcile_media_ids(finalized, candidate_by_id)
        duplicate_ids = {item.caption_id for item in duplicate_assignments}
        ownership_failures = [
            item
            for item in finalized
            if (
                item.object_id is None
                and item.caption_id not in duplicate_ids
                and item.caption_id not in self._non_caption_candidate_reasons
                and (
                    self._EXPLICIT_FIGURE_RE.match(candidate_by_id[item.caption_id].text)
                    or self._TABLE_LABEL_RE.match(candidate_by_id[item.caption_id].text)
                )
            )
        ]
        if ownership_failures:
            self._structure_validation_issues.append(
                ValidationIssue(
                    code="VAL_CAPTION_OWNERSHIP",
                    severity=IssueSeverity.WARNING,
                    message=(
                        f"{len(ownership_failures)} explicit caption(s) could not be assigned "
                        "unambiguously"
                    ),
                    origin_stage="structure",
                    evidence_ids=tuple(item.caption_id for item in ownership_failures),
                    count=len(ownership_failures),
                )
            )
        assignment_by_id = {item.caption_id: item for item in finalized}
        return CaptionAssignmentReceipt(
            candidates=tuple(self._caption_candidates),
            assignments=tuple(
                assignment_by_id[item.caption_id] for item in self._caption_candidates
            ),
        )

    @staticmethod
    def _promote_unnamed_table_header(
        df: pd.DataFrame | None, *, header_depth: int = 1
    ) -> pd.DataFrame | None:
        if df is None:
            return None
        # When OCR/rebuilt HTML lacks <th> tags, the columns are numbered
        # (0, 1, 2, …). Promote the leading header row(s) to column labels —
        # even when there is only one row. A one-row region without <th> is
        # usually a publisher label or masthead box ("Supplementary material"),
        # not a data table, and downstream evidence (notably DOI
        # source-identity) relies on it dropping rather than surviving as a
        # one-row table — so a promotion that leaves zero rows is unparseable,
        # not header-only.
        if len(df) > 0 and all(isinstance(c, (int, float)) for c in df.columns):
            depth = header_depth if 1 < header_depth < len(df) else 1
            if depth == 1:
                df.columns = [str(v) for v in df.iloc[0]]
            else:
                cols: list[str] = []
                for col_idx in range(df.shape[1]):
                    parts: list[str] = []
                    for row_idx in range(depth):
                        val = str(df.iloc[row_idx, col_idx]).strip()
                        if val and (not parts or parts[-1] != val):
                            parts.append(val)
                    cols.append(" / ".join(parts))
                df.columns = cols
            df = df.iloc[depth:].reset_index(drop=True)
            if len(df) == 0:
                return None
        return df

    @classmethod
    def _parse_html_table_with_header_depth(
        cls, html: str, *, parser: HtmlParserName = "lxml"
    ) -> tuple[pd.DataFrame | None, int | None]:
        """Parse an HTML ``<table>`` and preserve any inferred multi-row spanner header depth."""
        try:
            frame = html_table_frame(html, parser=parser)
            header_depth = 1
            unnamed = frame is not None and all(isinstance(c, (int, float)) for c in frame.columns)
            if frame is not None and len(frame) >= 3 and unnamed:
                header_depth = _infer_spanner_header_depth(html, parser=parser)
            df = cls._promote_unnamed_table_header(frame, header_depth=header_depth)
            inferred = header_depth if (df is not None and unnamed and header_depth > 1) else None
            return df, inferred
        except Exception:
            logger.debug("HTML table parse failed, falling back to markdown parser")
        return None, None

    @classmethod
    def _parse_markdown_table(cls, markdown: str) -> pd.DataFrame | None:
        """Parse a markdown table string into a DataFrame.

        Handles the standard GFM format with ``|`` column delimiters and
        a ``---`` separator row between header and body.
        """
        lines = [s for line in markdown.strip().splitlines() if (s := line.strip())]
        if not lines:
            return None

        # Find the separator row
        separator_idx = None
        for i, line in enumerate(lines):
            if cls._MARKDOWN_TABLE_SEPARATOR.match(line):
                separator_idx = i
                break

        if separator_idx is not None and separator_idx > 0:
            header_lines = lines[:separator_idx]
            body_lines = lines[separator_idx + 1 :]
            # Every pre-separator line is header. Taking only the last one
            # deleted the spanner rows of a hierarchical header ("Group A" /
            # "Group B" above "Mean" / "SD"), so the surviving names were
            # ambiguous duplicates and the grouping printed in the paper was
            # gone from the export.
            columns = cls._merge_header_rows([cls._split_row(line) for line in header_lines])
            rows = [cls._split_row(line) for line in body_lines if line]
        else:
            # No separator found — treat first row as header
            columns = cls._split_row(lines[0])
            rows = [cls._split_row(line) for line in lines[1:] if line]

        if not columns:
            return None

        # Pad rows out to the widest row present. Truncating to the header
        # width silently deleted printed cells whenever a body row carried more
        # columns than the header — common with a stray/escaped pipe or a
        # header whose leading label cell is blank.
        n_cols = max([len(columns), *(len(row) for row in rows)]) if rows else len(columns)
        if n_cols > len(columns):
            logger.debug(
                "Markdown table body is wider than its header (%d > %d); widening",
                n_cols,
                len(columns),
            )
            columns = columns + [""] * (n_cols - len(columns))
        padded = [row + [""] * (n_cols - len(row)) for row in rows]

        df = pd.DataFrame(padded, columns=columns) if padded else pd.DataFrame(columns=columns)
        return df.fillna("")

    @staticmethod
    def _merge_header_rows(header_rows: list[list[str]]) -> list[str]:
        """Flatten a multi-row markdown header into one name per column.

        Cells are joined top-to-bottom with a space, skipping empties, so a
        spanner ("Group A" over "Mean"/"SD") becomes "Group A Mean" /
        "Group A SD" — the same flattening the HTML table path applies to
        rowspan/colspan headers. A single header row is returned unchanged.
        """
        rows = [row for row in header_rows if row]
        if not rows:
            return []
        if len(rows) == 1:
            return rows[0]
        width = max(len(row) for row in rows)
        merged = []
        for col in range(width):
            parts = [row[col].strip() for row in rows if col < len(row) and row[col].strip()]
            merged.append(" ".join(parts))
        return merged

    @staticmethod
    def _split_row(line: str) -> list[str]:
        """Split a markdown table row on unescaped ``|`` delimiters.

        A cell may contain a literal pipe as ``\\|`` (GFM's escape, and what
        OCR emits for a printed "|" inside a cell). Splitting on every pipe
        tore those cells in two and shifted every column after them.
        """
        # Strip leading/trailing pipes — but not an escaped trailing one.
        stripped = line.strip()
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|") and not stripped.endswith("\\|"):
            stripped = stripped[:-1]
        return [cell.strip().replace("\\|", "|") for cell in _UNESCAPED_PIPE_RE.split(stripped)]
