"""Native PDF text extraction for OCR bypass.

When a PDF has an embedded text layer (typical for modern academic PDFs),
extracting text directly via pypdfium2 is faster and more accurate than
sending a rendered page crop to GLM-OCR. This module exposes the primitive
that lets the OCR stage opt out of GLM-OCR on a per-region basis.

Coordinate systems:
    - PP-DocLayoutV3 bboxes: normalized (0..1000) image-space, y-down,
      origin top-left, relative to the rendered CropBox.
    - pypdfium2 text coords: PDF points (1/72 inch), origin bottom-left, y-up,
      in the page's native (MediaBox) space.
    The CropBox origin offsets the two systems. pypdfium2 renders the CropBox
    to the image the layout indexes into, but ``get_text_bounded`` queries the
    native page space. On PDFs whose CropBox origin is non-zero (common for
    publisher typesetting, e.g. Elsevier), that offset must be added back or
    every box is shifted and text columns get sliced.
"""

from __future__ import annotations

import bisect
import ctypes
import heapq
import logging
import math
import re
import statistics
import threading
import unicodedata
import weakref
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Any, NamedTuple

from bibr.input.consolidate_text import DOI_URL_CONTEXT_RE, fix_ocr_artifacts
from bibr.ocr import _pdfium_bulk
from bibr.ocr.char_styles import HeadingLine, page_char_styles, styled_text_in_box
from bibr.ocr.utils import pdfium_lock

if TYPE_CHECKING:
    from PIL import Image

    from bibr.ocr.types import PageTextCache
    from bibr.utils.link_targets import LinkTargets

logger = logging.getLogger(__name__)

# Flags of a char record in a PageCharTrace (see _build_page_char_records).
# A space the word-boundary repair inserted; it has no pdfium char.
REC_SYNTH_SPACE = 1
# A flat whitespace box that _settle placed against the glyph before it.
REC_SETTLED_RAISED = 2
# A letter with a spacing accent merged into it.
REC_COMPOSED_ACCENT = 4
# A non-BMP char read from a UTF-16 surrogate pair (two pdfium chars).
REC_SURROGATE_PAIR = 8
# A minus sign read from the shape of a glyph its font leaves unmapped.
REC_UNMAPPED_MINUS = 16

_Box = tuple[float, float, float, float]


@dataclass(slots=True)
class PageCharTrace:
    """What :func:`_build_page_char_records` read and produced, for the document layer.

    ``codes`` and ``boxes`` are indexed by pdfium char index: the raw
    ``FPDFText_GetUnicode`` value and the tight char box (None when pdfium had
    none). ``record_src`` and ``record_flags`` run parallel to the returned
    records: the pdfium index each record starts at (-1 for an inserted space)
    and its ``REC_*`` flags. ``complete`` turns True once the records are
    returned. Filling a trace never changes the records.
    """

    codes: list[int] = field(default_factory=list)
    boxes: list[tuple[float, float, float, float] | None] = field(default_factory=list)
    record_src: list[int] = field(default_factory=list)
    record_flags: list[int] = field(default_factory=list)
    complete: bool = False


# A private-use glyph in prose or references is especially dangerous: many
# publisher PDFs encode old-style digits in the PUA, so accepting the native
# string silently changes years and citation identity.  Keep this narrower
# than the general native-text usability gate; headings and other labels retain
# their existing behavior.
_CITATION_CRITICAL_NATIVE_LABELS = frozenset(
    {"text", "content", "vertical_text", "reference", "reference_content"}
)
_PRIVATE_USE_REJECTION_REASON = "private_use"
_PRIVATE_USE_RE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]")
# Layout labels of reference entries and lists, whose text gets the line-break repairs
# written for a printed reference (see ``fix_ocr_artifacts``).
_REFERENCE_LABELS = frozenset({"reference", "reference_content"})

# Backward-compat alias — callers that imported _pdfium_lock from this module
# continue to work and share the same canonical lock object.
_pdfium_lock = pdfium_lock


def _page_crop_box(page) -> tuple[float, float, float, float]:
    """Return the page CropBox ``(x0, y0, x1, y1)`` in PDF points.

    This is the region pypdfium2 renders to the image PP-DocLayoutV3 indexes
    into: the CropBox clipped to the MediaBox, either inherited from the page
    tree. ``get_cropbox()`` reads the page dictionary alone and falls back to
    a US Letter MediaBox, so an A4 page whose MediaBox sits on the page tree
    put the byline's text under the title region.
    Falls back to ``(0, 0, width, height)`` when the box is missing or
    degenerate so callers always get a usable box.
    """
    try:
        x0, y0, x1, y1 = page.get_bbox()
        if x1 - x0 > 0 and y1 - y0 > 0:
            return (float(x0), float(y0), float(x1), float(y1))
    except Exception:  # noqa: BLE001, S110 - fall back to mediabox-origin page size
        pass
    w, h = page.get_size()
    return (0.0, 0.0, float(w), float(h))


def _page_rotation(page) -> int:
    """Page ``/Rotate`` in degrees clockwise, normalised to 0/90/180/270."""
    try:
        return int(page.get_rotation()) % 360
    except Exception:  # noqa: BLE001, S110 - treat an unreadable rotation as none
        return 0


def _unrotate_normalized_bbox(
    bbox_normalized: list[float], rotation: int
) -> tuple[float, float, float, float]:
    """Map a rendered-image bbox back into the unrotated CropBox frame.

    ``page.render()`` applies the page's ``/Rotate``, so on a 90°/270° page the
    image PP-DocLayoutV3 indexes is transposed while the CropBox and the char
    boxes stay in unrotated user space. Without this the bbox emitted for a
    text region queried no characters at all.
    """
    x1, y1, x2, y2 = (float(v) for v in bbox_normalized[:4])
    if rotation == 90:
        corners = ((y1, 1000.0 - x1), (y2, 1000.0 - x2))
    elif rotation == 180:
        corners = ((1000.0 - x1, 1000.0 - y1), (1000.0 - x2, 1000.0 - y2))
    elif rotation == 270:
        corners = ((1000.0 - y1, x1), (1000.0 - y2, x2))
    else:
        return (x1, y1, x2, y2)
    us = [corner[0] for corner in corners]
    vs = [corner[1] for corner in corners]
    return (min(us), min(vs), max(us), max(vs))


def _normalized_bbox_to_pdf_points(
    bbox_normalized: list[float],
    crop_box: tuple[float, float, float, float],
    rotation: int = 0,
) -> tuple[float, float, float, float]:
    """Convert image-space (0..1000) bbox to PDF-point coords.

    ``crop_box`` is the page CropBox ``(x0, y0, x1, y1)`` in PDF points (see
    :func:`_page_crop_box`). The crop origin (``x0``/``y0``) is added back so
    the result lands in the page's native text-coordinate space; it is zero
    for the common case where MediaBox == CropBox == ``[0, 0, w, h]``.

    ``rotation`` is the page's ``/Rotate`` in degrees clockwise, which
    ``page.render()`` applies and the text layer does not.
    """
    cx0, cy0, cx1, cy1 = crop_box
    crop_w = cx1 - cx0
    crop_h = cy1 - cy0
    bx1, by1, bx2, by2 = _unrotate_normalized_bbox(bbox_normalized, rotation)
    left = cx0 + bx1 / 1000.0 * crop_w
    right = cx0 + bx2 / 1000.0 * crop_w
    top_pts = cy1 - (by1 / 1000.0 * crop_h)
    bottom_pts = cy1 - (by2 / 1000.0 * crop_h)
    return (left, bottom_pts, right, top_pts)


def _pdf_points_to_normalized_bbox(
    box_pts: tuple[float, float, float, float],
    crop_box: tuple[float, float, float, float],
    rotation: int = 0,
) -> tuple[float, float, float, float]:
    """Inverse of :func:`_normalized_bbox_to_pdf_points`.

    Maps a ``(left, bottom, right, top)`` box in PDF points (the text layer's
    frame) into the 0..1000 rendered-image space layout boxes use, as
    ``(x1, y1, x2, y2)``, applying the page's ``/Rotate`` the way
    ``page.render()`` does.
    """
    cx0, cy0, cx1, cy1 = crop_box
    crop_w = (cx1 - cx0) or 1.0
    crop_h = (cy1 - cy0) or 1.0
    left, bottom, right, top = box_pts
    u1 = (left - cx0) / crop_w * 1000.0
    u2 = (right - cx0) / crop_w * 1000.0
    v1 = (cy1 - top) / crop_h * 1000.0
    v2 = (cy1 - bottom) / crop_h * 1000.0
    if rotation == 90:
        corners = ((1000.0 - v1, u1), (1000.0 - v2, u2))
    elif rotation == 180:
        corners = ((1000.0 - u1, 1000.0 - v1), (1000.0 - u2, 1000.0 - v2))
    elif rotation == 270:
        corners = ((v1, 1000.0 - u1), (v2, 1000.0 - u2))
    else:
        return (min(u1, u2), min(v1, v2), max(u1, u2), max(v1, v2))
    xs = [corner[0] for corner in corners]
    ys = [corner[1] for corner in corners]
    return (min(xs), min(ys), max(xs), max(ys))


# Whitespace placement in _build_page_char_records. A whitespace box flatter
# than this fraction of the preceding glyph's height is flat (no ink).
_FLAT_WHITESPACE_HEIGHT_RATIO = 0.25
# The preceding glyph stands on the flat box's baseline when its own box
# starts at most this fraction of its height above it.
_BASELINE_TOLERANCE_RATIO = 0.1
# A flat box sits on a raised baseline (a superscript's) when it lies more
# than this fraction of the next glyph's height above that glyph's bottom,
# and no higher than its top (higher up, the next glyph opens the line
# below). A descender reaches about a third of its glyph's height below the
# line.
_RAISED_BASELINE_RATIO = 0.5
# A space lies inside the preceding ligature when its box starts within the
# ligature's box and ends at most this fraction of its own width past it...
_INNER_WHITESPACE_OVERSHOOT = 0.25
# ...and it adds no gap when the next glyph's advance box then starts less
# than this fraction of the space's width after the ligature's.
_INNER_WHITESPACE_MAX_GAP = 0.25
# Latin ligature presentation forms (ff, fi, fl, ffi, ffl, long st, st).
_LIGATURE_CHARS = frozenset("\ufb00\ufb01\ufb02\ufb03\ufb04\ufb05\ufb06")
# "Microsoft Print to PDF" writes no table of the characters. pdfium then returns a ligature
# as the number of its glyph in the font, and in Calibri "ti" is 415: "funcƟon".
_CALIBRI_LIGATURES = {"Ɵ": "ti", "Ō": "ft", "Ʃ": "tt", "ƫ": "tti", "Ư": "ff"}
# macOS Quartz Word-to-PDF exports subset Calibri fonts with arbitrary ASCII punctuation
# codes assigned to ligature glyphs ("Popula;on", "ar*cle", "Misinforma.on", "Objec>ves",
# "Par$cipants", "Contribu?ons", "Affilia&ons", "h`p://", "le:ers", "Dra$"). Every such
# glyph carries the tight bounding box of a tall baseline-sitting Calibri ligature rather
# than the box of real punctuation (`.` is tiny, `*`/`>`/`` ` `` float high, `;`/`:`/`?`
# are narrow or descend below the baseline).
_MAC_CALIBRI_PUNCT_SLOTS = frozenset(";*.?>`:&$!~^<")
_MAC_CALIBRI_PUNCT_ORDS = frozenset(ord(c) for c in _MAC_CALIBRI_PUNCT_SLOTS)
_X_HEIGHT_LETTERS = frozenset("acemnorsuvwxz")
_DESCENDER_LETTERS = frozenset("gjpqy")
# One of them inside a word, and no theta or sum in a formula: "dƟd", "sinƟcosφ", "nƩxy".
_LIGATURE_IN_WORD_RE = re.compile(
    r"[a-z][ŌƫƯ][a-z]|(?<!sin)(?<!cos)(?<!tan)(?<=[a-z][a-zƟŌƩƫƯ])[ƟƩ][a-z]"
)
# Token boundary for math-token exclusion during Calibri ligature repair.
_CALIBRI_TOKEN_RE = re.compile(r"[^\s,;:.()\[\]{}<>=+\-*/^|\\\"'“”‘’′!?~`]+")
# Whole math / variable tokens containing theta-like "Ɵ" or sigma-like "Ʃ" that
# stay untouched even when another token on the same page has real Calibri ligatures.
_CALIBRI_MATH_TOKEN_RE = re.compile(
    r"^(?:"
    r"\d*(?:(?:(?:arc)?(?:sin|cos|tan|sec|csc|cot)h?|log|ln|exp|[dΔ∂])[²³\d]*[ƟƩ\u0370-\u03ff]\d*)+d?"
    r"|\d*[A-Za-z\u0370-\u03ffΔ∂][ƟƩ]\d*"
    r"|[\u0370-\u03ffΔ∂][ƟƩ][A-Za-z\u0370-\u03ff\d]*"
    r"|Ʃ[A-Za-zƟƩ\u0370-\u03ff\d]*"
    r"|[bcdfgjklmnpqrstvwxyzBCDFGJKLMNPQRSTVWXYZ]Ʃ[A-Za-zƟƩ\u0370-\u03ff\d]*"
    r"|Ɵ(?:[ijkxyz]|\d+)"
    r")$"
)
_FONT_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")
_FONT_STYLE_SUFFIX_RE = re.compile(
    r"(?:[-,](?:bold|italic|oblique|regular|roman|medium|light|semibold|demibold|black|"
    r"condensed|narrow|book|heavy|thin|mt|ps|std|pro|it|bd|bi|rg|lt))+$",
    re.IGNORECASE,
)
_FONT_CAMEL_STYLE_RE = re.compile(
    r"(?:bolditalic|boldoblique|bold|italic|oblique|regular|roman|mt|ps)+$"
)
# pdfium returns a glyph its font leaves unmapped as the raw char code, so a
# font that draws a symbol at a low code puts a C0 control char in the text.
# Cambridge's fonts (Psychological Medicine) draw the minus sign at code 1 or
# 3: "t(41) = −2.31" reads "t(41) = \x012.31", and the sign was lost with the
# control char (stripped, or the region set aside for OCR). A control glyph
# whose ink is a thin bar along its baseline is read as a minus. STX (pdfium's
# line-end hyphen), NUL and the whitespace controls keep their meaning; an STX
# with a map error is a glyph at code 2 and is read like one at code 1.
_UNMAPPED_MINUS_CODES = frozenset({0x01, *range(0x03, 0x09), *range(0x0E, 0x20)})
_MINUS_BAR_MIN_ASPECT = 6.0
UNMAPPED_MINUS = "\u2212"


def _is_unmapped_minus(
    code_unit: int,
    box: tuple[float, float, float, float] | None,
    angle_at: Callable[[int], float],
    index: int,
) -> bool:
    """Whether a glyph pdfium read as control char *code_unit* is a minus sign.

    *box* is the glyph's tight box in page space, and ``angle_at(index)`` its
    rotation in radians (pdfium's ``FPDFText_GetCharAngle``; negative when
    unknown), so a bar on a page turned a quarter turn is measured along its
    own baseline. The angle is read only for a box that is a thin bar one way
    or the other. See ``_UNMAPPED_MINUS_CODES``.
    """
    if code_unit not in _UNMAPPED_MINUS_CODES or box is None:
        return False
    width, height = box[2] - box[0], box[3] - box[1]
    if width < 0 or height < 0 or max(width, height) <= 0:
        return False
    if max(width, height) < _MINUS_BAR_MIN_ASPECT * min(width, height):
        return False
    angle = angle_at(index)
    if angle >= 0 and abs(math.sin(angle)) > abs(math.cos(angle)):
        width, height = height, width
    return width >= _MINUS_BAR_MIN_ASPECT * height


# A page whose generated spaces pdfium put out of place: at least this many of
# them between two glyphs of one line ...
_MISPLACED_SPACES_MIN = 20
# ... and at least this share of all of them there.
_MISPLACED_SPACES_MIN_SHARE = 0.8


def _generated_space_misplaced(
    space: tuple[float, float, float, float],
    before: tuple[float, float, float, float],
    after: tuple[float, float, float, float],
) -> bool | None:
    """Whether a generated space between two glyphs of one line lies out of place.

    None when the glyphs are not on one line in reading order. In place, the
    space's centre lies between the left edge of the glyph *before* it and a
    line height past the left edge of the glyph *after* it.
    """
    height = max(before[3] - before[1], 1.0)
    if abs((before[1] + before[3]) - (after[1] + after[3])) / 2.0 > height:
        return None
    if after[0] < before[2]:
        return None
    centre = (space[0] + space[2]) / 2.0
    return centre < before[0] or centre > after[0] + height


def _generated_spaces_misplaced(misplaced: int, placed: int) -> bool:
    """Whether a page's generated spaces are out of place as a rule, not by chance.

    Some PDFs give every space pdfium generates a zero-width box far to the
    right of its gap, often in the next word or past the end of the line. A
    region whose edge falls in the gap then loses the space or gets one from
    the next word, and its words run together ("plimvorstaden"). One stray
    space is a kerned gap or a column edge; a page where most are stray
    places them all wrongly.
    """
    total = misplaced + placed
    return misplaced >= _MISPLACED_SPACES_MIN and misplaced >= _MISPLACED_SPACES_MIN_SHARE * total


def _charbox(textpage, index: int, *, loose: bool = False) -> _Box | None:
    try:
        box = textpage.get_charbox(index, loose=True) if loose else textpage.get_charbox(index)
        left, bottom, right, top = box
        return left, bottom, right, top
    except Exception:  # noqa: BLE001 - pdfium per-char failures are noisy and benign here
        return None


# Word-boundary repair. Two glyphs are on one line when their loose
# (font ascent/descent) boxes start and end within this fraction of the line
# height of each other: same font size, same baseline. Superscript markers and
# subscripts never qualify.
_SAME_LINE_TOLERANCE = 0.15
# Between two such glyphs, a gap of at least this fraction of the line height
# is a word gap when pdfium put nothing there...
_WORD_GAP_MIN = 0.12
# ...and it is this many times the in-word gaps next to it (a letter-spaced
# heading has no in-word gap smaller than its spacing, so it is never split).
_WORD_GAP_RATIO = 3.0
_WORD_GAP_FLOOR = 0.02
# A tight line and the thin space before a unit ("24 h") have narrower word gaps. A sign, or
# a capital before its small capitals ("M agnetic"), can stand as far off, so only a gap
# between two words or numbers can be this narrow, with these around it.
_TIGHT_GAP_MIN = 0.08
_TIGHT_GAP_AFTER = frozenset(",;:.)]%")
_TIGHT_GAP_BEFORE = frozenset("([")
# A gap from here on is one only before a small letter where the letters next to it touch
# (their gaps are at most the second number).
_TIGHTEST_GAP_MIN = 0.072
_TOUCHING_GAP = 0.01
# Two words, or two numbers, are at least this part of the line's usual word space apart. A
# narrower gap between their letters or digits is uneven letter spacing or a thin space.
_WORD_SPACE_SHARE = 0.5
# ... and this part where the letter has such a gap behind it nearly everywhere on the line, as
# "e" has in one font ("inde|pe|nde|nce").
_WORD_SPACE_SHARE_WIDE_LETTER = 0.75
# A line with fewer spaces than one in this many glyphs has lost some of them. One that has more
# than one in the second number has them all: a wide gap that is left is inside a word.
_GLYPHS_PER_SPACE_MAX = 15
_GLYPHS_PER_SPACE_FULL = 8
# A number with one or two commas between its groups of digits ("14,393", "10,898,701").
_GROUPED_NUMBER_RE = re.compile(r"(?<![\w.])[1-9]\d{0,2}(,\s?)\d{3}(?:\1\d{3})?(?!\d|\1\d{3})")
# LaTeX sets a thin space, a sixth of an em, behind each comma of a formula: 0.33 of the width of
# a digit. The spaces of the line have to be clearly wider: in some papers they are thin, too.
_SPACE_IN_NUMBER_MAX = 0.36
_SPACE_IN_NUMBER_SHARE = 0.75
# In a list the commas have the same thin space: "F(1, 215)", "n = 50, 100 and 150".
_LIST_BEFORE_RE = re.compile(r"(?:[\[({]|\d,)\s?[-–−]?\Z")
_LIST_BEHIND_RE = re.compile(r"\s*(?:[-–—−]|,?\s*(?:(?:and|or)\s)?)\s*\d")
# The most glyphs looked at to find where a list of raised marks begins.
_RAISED_LIST_MAX = 24
# The middle of a raised mark is at least this part of the line height above that of the line.
_RAISED_MARK_RISE = 0.1
# The capitals looked at on either side to tell spaced capitals from words.
_SPACED_CAPITALS_REACH = 8
# Spaces are taken out of the words of a line whose letters are set apart. At least this many
# pairs of letters show that they are, and a gap inside a word is at most this many times as
# wide as the usual one.
_SPACED_LETTERS_MIN = 4
_SPACED_LETTERS_SLACK = 1.7
# Hebrew, Arabic and the scripts of South and South East Asia. Their letters overlap or have
# signs beside them, so the gaps between them don't tell where a word ends.
_OVERLAPPING_LETTERS_RE = re.compile("[\u0590-\u109f\u1780-\u17ff]")
# The two gaps around a word of one letter are alike. This is the most by which they differ.
_ONE_LETTER_WORD_RATIO = 1.1
# Gaps outside this range (in line heights) are not neighbours on one line.
_LINE_GAP_RANGE = (-0.3, 1.5)
# No space is inserted before closing punctuation, next to a slash, hyphen,
# underscore or at sign, or between a dot and a lowercase letter or digit:
# url.sty stretches the space around these in a URL, DOI or e-mail address
# ("doi.org/10.0000/...", "uni-example.edu"). A sentence still splits
# ("temperament.As"). Where pdfium set a line break, the gap is already
# marked, so only the punctuation and slash rules apply there ("Fig. 3",
# "3-1- Sample") and the link-run check guards links.
_NO_SPACE_BEFORE = frozenset(".,:;/")
_NO_SPACE_AFTER = frozenset("/")
_NO_SPACE_NEXT_TO = frozenset("-\u2010_@")
# url.sty also stretches around ( ) ? = & #, so no space at all is inserted
# inside a URL, DOI or e-mail address: from where DOI_URL_CONTEXT_RE matches
# to the end of its run of glyphs, or over the whole address.
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# pdfium itself sometimes sets a space next to these inside a link
# ("https ://", "view _only"), so a link run reads through such a space.
_LINK_JOINERS = frozenset(":/?=&#_@%~+-\u2010")
# A link run ends before an opening bracket that follows closing punctuation
# ("org) [55]", "[77] (http", "s. <https"), but not inside "10.0000/(SICI)".
_OPENING_BRACKETS = frozenset("([{<")
_CLOSING_PUNCTUATION = frozenset(".,;)]}>\"'\u201d\u2019")


def _is_cjk(ch: str) -> bool:
    """Han, Hiragana, Katakana and their punctuation: written without word spaces."""
    code = ord(ch)
    return (
        0x3000 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF01 <= code <= 0xFF9F
        or 0x20000 <= code <= 0x3FFFF
    )


def _may_split(before: str, after: str, *, line_break: bool = False) -> bool:
    if _is_cjk(before) and _is_cjk(after):
        return False
    if after in _NO_SPACE_BEFORE or before in _NO_SPACE_AFTER:
        return False
    if line_break:
        return True
    if before in _NO_SPACE_NEXT_TO or after in _NO_SPACE_NEXT_TO:
        return False
    return not (before == "." and (after.islower() or after.isdigit()))


def _bracket_gap(glyphs: list, k: int) -> bool:
    """Whether the gap after glyph *k* opens a bracket after closing punctuation."""
    return glyphs[k + 1][1] in _OPENING_BRACKETS and glyphs[k][1] in _CLOSING_PUNCTUATION


def _link_kinds(
    glyphs: list[tuple[int, str, tuple[float, float, float, float] | None]],
    connected: list[bool],
    word_gaps: set[int],
) -> Callable[[int], str | None]:
    """Look up the link the gap after glyph *k* lies inside: "url" (URL or DOI), "email" or None.

    The run is the glyphs around the gap with no whitespace between them. It
    reads through pdfium's generated breaks within a line and its generated
    spaces next to a ``_LINK_JOINERS`` char, and ends at printed whitespace,
    line ends, other generated spaces, the other word gaps between two
    letters or digits (a glued "seethe" before a link is not part of it) and
    before an opening bracket that follows closing punctuation. The gap is
    inside the link only when the link has glyphs on both sides of it, so a
    space before "https://" or before an address stays. A gap inside both kinds
    is reported as "url".

    Run ends are found once and each run's links matched once: walking and
    matching the run again for every gap in it took quadratic time on a long
    line of inserted spaces.
    """
    count = len(glyphs)
    # Whether a run ends at the gap after each glyph.
    ends = [not connected[j] or j in word_gaps or _bracket_gap(glyphs, j) for j in range(count - 1)]
    run_start = list(range(count))
    for j in range(1, count):
        if not ends[j - 1]:
            run_start[j] = run_start[j - 1]
    run_end = list(range(count))
    for j in range(count - 2, -1, -1):
        if not ends[j]:
            run_end[j] = run_end[j + 1]
    # (first URL or DOI start, e-mail spans) of each run, in run indexes.
    links: dict[tuple[int, int], tuple[int | None, list[tuple[int, int]]]] = {}

    def kind(k: int) -> str | None:
        if _bracket_gap(glyphs, k):
            return None
        # The gap itself never ends the run it lies inside.
        start, end = run_start[k], run_end[k + 1]
        found = links.get((start, end))
        if found is None:
            run = "".join(glyphs[index][1] for index in range(start, end + 1))
            url = DOI_URL_CONTEXT_RE.search(run)
            emails = [m.span() for m in _EMAIL_RE.finditer(run)] if "@" in run else []
            found = links[start, end] = (None if url is None else url.start(), emails)
        url_start, emails = found
        at = k + 1 - start  # the run index of the glyph after the gap
        if url_start is not None and url_start < at:
            return "url"
        # The spans are disjoint and in order: only the last one starting
        # before *at* can hold it.
        last = bisect.bisect_left(emails, (at,)) - 1
        if last >= 0 and at < emails[last][1]:
            return "email"
        return None

    return kind


def _printable_glyph(ch: str) -> bool:
    if len(ch) == 1:
        code = ord(ch)
        if code < 128:
            return 0x21 <= code <= 0x7E
    return ch != "\ufffd" and unicodedata.category(ch)[0] in "LNPS"


def _same_line_gap(a: _Box | None, b: _Box | None) -> float | None:
    """The gap from glyph *a* to glyph *b* in line heights, or None when not on one line."""
    if a is None or b is None:
        return None
    height = max(a[3] - a[1], b[3] - b[1])
    if height <= 0:
        return None
    tolerance = _SAME_LINE_TOLERANCE * height
    if not (abs(a[1] - b[1]) <= tolerance and abs(a[3] - b[3]) <= tolerance):
        return None
    gap = (b[0] - a[2]) / height
    return gap if _LINE_GAP_RANGE[0] <= gap <= _LINE_GAP_RANGE[1] else None


def _rising_script(a: _Box, b: _Box) -> bool:
    ha = a[3] - a[1]
    hb = b[3] - b[1]
    height = max(ha, hb)
    return (
        height > 0
        and b[1] > a[1] + _SAME_LINE_TOLERANCE * height
        and min(a[3], b[3]) > max(a[1], b[1])
        and 0.35 * ha <= hb <= 1.25 * ha
        and -0.25 <= (b[0] - a[2]) / height < _WORD_GAP_MIN
    )


_EXPONENT_SIGNS = frozenset("+-\u2010\u2011\u2013\u2212")
_SUPERSCRIPT_SIGN_MAP: dict[str, str] = {
    "+": "\u207a",
    "-": "\u207b",
    "\u2010": "\u207b",
    "\u2011": "\u207b",
    "\u2013": "\u207b",
    "\u2212": "\u207b",
}
_SUPERSCRIPT_DIGIT_TABLE = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_UNICODE_SUPERSCRIPT_DIGITS = frozenset("⁰¹²³⁴⁵⁶⁷⁸⁹")


def _is_exponent_digit(ch: str) -> bool:
    return (ch.isascii() and ch.isdigit()) or ch in _UNICODE_SUPERSCRIPT_DIGITS


def _is_raised_exponent_sign(
    base: _Box | None, sign: _Box | None, digit: _Box | None, digit_ch: str = "0"
) -> bool:
    """True when *sign* and *digit* sit on a smaller raised baseline right after *base* ('0' of '10')."""
    if base is None or sign is None or digit is None:
        return False
    ha = base[3] - base[1]
    hb = sign[3] - sign[1]
    if ha <= 0 or hb <= 0 or not (0.35 * ha <= hb <= 0.90 * ha):
        return False
    if not (
        sign[1] > base[1] + _SAME_LINE_TOLERANCE * ha
        and min(base[3], sign[3]) > max(base[1], sign[1])
    ):
        return False
    if not (-0.25 <= (sign[0] - base[2]) / ha <= 0.30):
        return False
    if digit_ch in _UNICODE_SUPERSCRIPT_DIGITS:
        dx = (digit[0] - sign[2]) / ha
        return -0.25 <= dx <= 0.50 and min(base[3], digit[3]) > max(base[1], digit[1])
    gap = _same_line_gap(sign, digit)
    return gap is not None and gap <= 0.50


def _continues_raised_exponent(
    base: _Box | None,
    sign: _Box | None,
    prev: _Box | None,
    cur: _Box | None,
    prev_ch: str,
    cur_ch: str,
) -> bool:
    """True when *cur* continues the raised exponent digit run started at *sign*."""
    if base is None or sign is None or prev is None or cur is None:
        return False
    ha = base[3] - base[1]
    hb = sign[3] - sign[1]
    hc = cur[3] - cur[1]
    if ha <= 0 or hb <= 0 or hc <= 0:
        return False
    if cur_ch in _UNICODE_SUPERSCRIPT_DIGITS:
        # Never jump from a raised ASCII exponent digit into a trailing Unicode
        # superscript citation mark ("10−5 ¹,²").
        if prev_ch.isascii() and prev_ch.isdigit():
            return False
        dx = (cur[0] - prev[2]) / ha
        return -0.25 <= dx <= 0.50 and min(base[3], cur[3]) > max(base[1], cur[1])
    h = max(hb, hc)
    tolerance = _SAME_LINE_TOLERANCE * h
    if not (abs(sign[1] - cur[1]) <= tolerance and abs(sign[3] - cur[3]) <= tolerance):
        return False
    return -0.25 <= (cur[0] - prev[2]) / h <= 0.50


def _is_tight_word_gap(
    gap: float,
    before: str,
    after: str,
    left: tuple[float, str] | None,
    right: tuple[float, str] | None,
) -> bool:
    """Whether a *gap* under ``_WORD_GAP_MIN`` parts two words or numbers.

    *left* is the gap on the other side of the glyph *before*, with the glyph beyond it, and
    *right* the same for the glyph *after* (None where no glyph follows directly).
    """
    if not (
        gap >= _TIGHTEST_GAP_MIN
        and (before.isalnum() or before in _TIGHT_GAP_AFTER)
        and (after.isalnum() or after in _TIGHT_GAP_BEFORE)
    ):
        return False
    if _is_cjk(before) or _is_cjk(after):
        return False  # Japanese type sets a quarter of an em around a number ("2010|年").
    in_word = []
    for near, glyph in ((left, before), (right, after)):
        if near is None:
            continue
        distance, beyond = near
        if distance < _TIGHTEST_GAP_MIN:
            in_word.append(distance)
        elif glyph.isdigit() and beyond.isdigit():
            return False  # The digits are spaced out ("doi.org/10.1017/s|0|1|4").
        elif glyph.isalpha() and beyond.isalpha():
            # Around "a" or "I" this is a word gap, too. Otherwise the letters are spaced out.
            alone = glyph == "a" or (glyph in "AI" and beyond.islower())
            if not alone or max(gap, distance) > _ONE_LETTER_WORD_RATIO * min(gap, distance):
                return False
    if not in_word:
        return False
    if right is not None and right[0] >= _TIGHTEST_GAP_MIN and right[1] in _NO_SPACE_BEFORE:
        return False  # "2|0,": no word ends before a comma, so these are spaced out, too.
    if left is None or left[0] >= _TIGHTEST_GAP_MIN:  # *before* opens its word
        if after in _TIGHT_GAP_BEFORE:
            return False  # "f (x)"
        if before.isupper() and after.isalpha() and (left is None or before not in "AI"):
            return False  # "M agnetic"
        if before == "a" and after == "r" and right is not None and right[1] == "X":
            return False  # "a rXiv"
    if gap < _TIGHT_GAP_MIN:
        return (
            after.islower()
            and (before.islower() or before.isdigit())
            and max(map(abs, in_word)) <= _TOUCHING_GAP
        )
    return gap >= _WORD_GAP_RATIO * max(max(in_word), _WORD_GAP_FLOOR)


class _LineSpaces(NamedTuple):
    """How wide the spaces of a line are, in line heights, and the letters set apart like them."""

    usual: float | None
    wide_letters: frozenset[str]


def _line_spaces(
    records: list[tuple[str, float, float, bool]],
    glyphs: list[tuple[int, str, tuple[float, float, float, float] | None]],
    k: int,
    known: dict[int, _LineSpaces],
) -> _LineSpaces:
    """The usual space between two words on the line of glyph *k*, and its wide letters.

    The space is the median of the gaps with whitespace in them. A line with hardly any has
    lost them, so there its other wide gaps count, too. None where fewer than two gaps besides
    the one behind glyph *k* show how wide the spaces are. A wide letter has a gap behind it
    in most other places inside the words of the line, and in two at least; only a line that
    kept its spaces shows that. *known* keeps the answer for all the glyphs of the line, so
    each line is measured once.
    """
    if k in known:
        return known[k]
    start = k
    while start > 0 and _same_line_gap(glyphs[start - 1][2], glyphs[start][2]) is not None:
        start -= 1
    spaces: list[float] = []
    others: list[float] = []
    seen: Counter[str] = Counter()
    wide: Counter[str] = Counter()
    end = start
    while end + 1 < len(glyphs):
        (ra, char, la), (rb, _, lb) = glyphs[end], glyphs[end + 1]
        gap = _same_line_gap(la, lb)
        if gap is None:
            break
        if any(records[index][0].isspace() for index in range(ra + 1, rb)):
            spaces.append(gap)
        else:
            seen[char] += 1
            if gap >= _TIGHTEST_GAP_MIN:
                others.append(gap)
                wide[char] += 1
        end += 1
    if _GLYPHS_PER_SPACE_FULL * len(spaces) < end - start:
        wide.clear()
    needed = 2
    if _GLYPHS_PER_SPACE_MAX * len(spaces) < end - start:
        spaces += others
        needed += 1  # The gap behind glyph *k* is one of them.
    line = _LineSpaces(
        usual=statistics.median(spaces) if len(spaces) >= needed else None,
        # The gap behind glyph *k* is one of the wide ones.
        wide_letters=frozenset(
            char for char, count in wide.items() if 2 * (count - 1) > seen[char] - 1 >= 2
        ),
    )
    known.update(dict.fromkeys(range(start, end + 1), line))
    return line


def _spaces_inside_words(
    glyphs: list[tuple[int, str, tuple[float, float, float, float] | None]],
    spaced: list[int],
    generated_spaces: frozenset[int],
) -> set[int]:
    """The generated spaces inside words whose letters are set apart.

    pdfium takes a gap for a space by its width. Where the letters of a line stand apart it
    put spaces into the words ("AVA I L A BI L I T Y"). Such a gap is about as wide as the
    others between the letters of the line. Gaps between digits say nothing here: they can
    part numbers ("1 2 3 4"). *spaced* holds the glyphs before the generated spaces.
    """
    inside: set[int] = set()
    end = 0
    for k in spaced:
        if k < end:
            continue  # its line is done
        start = k
        while start > 0 and _same_line_gap(glyphs[start - 1][2], glyphs[start][2]) is not None:
            start -= 1
        gaps: list[float] = []
        spaces: list[tuple[int, float]] = []
        end = start
        while end + 1 < len(glyphs):
            (ra, ca, la), (rb, cb, lb) = glyphs[end], glyphs[end + 1]
            gap = _same_line_gap(la, lb)
            if gap is None:
                break
            end += 1
            if ca.isalpha() and cb.isalpha():
                gaps.append(gap)
            spaces.extend((index, gap) for index in range(ra + 1, rb) if index in generated_spaces)
        if len(gaps) < _SPACED_LETTERS_MIN or any(
            _OVERLAPPING_LETTERS_RE.search(ch) for _, ch, _ in glyphs[start : end + 1]
        ):
            continue
        usual = statistics.median_low(gaps)
        # Between words of one letter the usual gap is as wide as a space.
        if _WORD_GAP_FLOOR <= usual < 2 * _WORD_GAP_MIN:
            inside.update(index for index, gap in spaces if gap <= _SPACED_LETTERS_SLACK * usual)
    return inside


def _in_spaced_capitals(
    glyphs: list[tuple[int, str, tuple[float, float, float, float] | None]], k: int
) -> bool:
    """Whether the gap behind glyph *k* is inside a word of spaced capitals ("RESULT|S").

    The two letters before it can stand close ("LT"). Most gaps around it are wide then;
    in "EFFECT OF|ICE" only those between the words are.
    """
    if not (glyphs[k][1].isupper() and glyphs[k + 1][1].isupper()):
        return False
    wide = tight = 0
    for j, step in ((k, -1), (k + 1, 1)):
        for _ in range(_SPACED_CAPITALS_REACH):
            beyond = j + step
            if not (0 <= beyond < len(glyphs) and glyphs[beyond][1].isupper()):
                break
            (ra, _, la), (rb, _, lb) = glyphs[min(j, beyond)], glyphs[max(j, beyond)]
            gap = _same_line_gap(la, lb) if rb == ra + 1 else None
            if gap is None:
                break
            wide += gap >= _TIGHTEST_GAP_MIN
            tight += gap < _TIGHTEST_GAP_MIN
            j = beyond
    return wide > tight


def _groups_a_number(
    glyphs: list[tuple[int, str, tuple[float, float, float, float] | None]], k: int
) -> bool:
    """Whether the gap behind glyph *k* groups the digits of a number ("11|360", "0.000|12").

    Some journals print a thin space there. Read as a word gap, "n = 11 360" was n = 11.
    """

    def digits(j: int, step: int) -> tuple[int, str]:
        """How many digits stand together from glyph *j* on, and what ends them (" ": a gap)."""
        count = 0
        while 0 <= j < len(glyphs) and glyphs[j][1].isdecimal():
            count += 1
            beyond = j + step
            if 0 <= beyond < len(glyphs) and glyphs[beyond][1].isdecimal():
                (ra, _, la), (rb, _, lb) = glyphs[min(j, beyond)], glyphs[max(j, beyond)]
                gap = _same_line_gap(la, lb) if rb == ra + 1 else None
                if gap is None or gap >= _TIGHTEST_GAP_MIN:
                    return count, " "
            j = beyond
        return count, glyphs[j][1] if 0 <= j < len(glyphs) else ""

    before, opening = digits(k, -1)
    after, _ = digits(k + 1, 1)
    if before == 3 and opening == ".":
        return after > 0
    return after == 3 and (before == 3 or (before < 3 and before > 0 and opening not in (" ", ".")))


def _commas_in_numbers(text: str) -> set[int]:
    """The places of the commas in *text* that stand inside a number, by what is around them.

    "N = 14, 393" is one number, "n = 50, 100, 150" are three. A group of digits that begins
    with a zero ("1, 000") is no number of its own.
    """
    found: set[int] = set()
    for match in _GROUPED_NUMBER_RE.finditer(text) if "," in text else ():
        groups = [int(group) for group in re.findall(r"\d+", match[0])]
        round_numbers = all(group % 5 == 0 for group in groups) and groups[-1] <= 10 * groups[0]
        if re.search(r",\s?0", match[0]) or not (
            round_numbers
            or _LIST_BEFORE_RE.search(text, match.start() - 4, match.start())
            or _LIST_BEHIND_RE.match(text, match.end(), match.end() + 12)
        ):
            found.update(i for i in range(match.start(), match.end()) if text[i] == ",")
    return found


def _is_thin_space(
    records: list[tuple[str, float, float, bool]],
    glyphs: list[tuple[int, str, tuple[float, float, float, float] | None]],
    k: int,
    lines: dict[int, _LineSpaces],
) -> bool:
    """Whether the gap behind the comma *k* of a number is far smaller than the line's spaces."""
    boxes = [box for _, _, box in glyphs[k - 1 : k + 4] if box is not None]
    if len(boxes) < 5:
        return False
    before, comma, *digits = boxes
    # A digit off the line is an exponent: "10⁻¹, 10⁰, 10¹" reads "10–1, 100, 101".
    if any(_same_line_gap(a, b) is None for a, b in pairwise([before, *digits])):
        return False
    gap = digits[0][0] - comma[2]
    if not 0 <= gap <= _SPACE_IN_NUMBER_MAX * max(box[2] - box[0] for box in digits):
        return False
    usual = _line_spaces(records, glyphs, k + 1, lines).usual
    height = digits[0][3] - digits[0][1]
    return usual is None or gap < _SPACE_IN_NUMBER_SHARE * usual * height


def _in_raised_list(
    glyphs: list[tuple[int, str, tuple[float, float, float, float] | None]], k: int
) -> bool:
    """Whether glyph *k* is a comma in a list of raised marks ("Su¹,²", "Wang ᶜ,ᵈ").

    The gap behind it is the comma's own, and the marks are read as one list.
    """
    if glyphs[k][1] not in ",;":
        return False
    for j in range(k, max(0, k - _RAISED_LIST_MAX), -1):
        before, letter, base = glyphs[j - 1]
        index, _, mark = glyphs[j]
        if base is None or mark is None:
            return False
        if _same_line_gap(base, mark) is None:
            height = base[3] - base[1]
            rise = (mark[1] + mark[3] - base[1] - base[3]) / 2
            # No mark follows a bracket or a sign. They come from a taller font: "(1, 192)".
            return (
                (letter.isalnum() or letter in _CLOSING_PUNCTUATION)
                and 0 < mark[3] - mark[1] < height
                and rise >= _RAISED_MARK_RISE * height
                and mark[1] < base[3]
                and _LINE_GAP_RANGE[0] <= (mark[0] - base[2]) / height <= _LINE_GAP_RANGE[1]
            )
        if index != before + 1:
            return False
    return False


def _repair_word_boundaries(
    records: list[tuple[str, float, float, bool]],
    glyphs: list[tuple[int, str, tuple[float, float, float, float] | None]],
    generated_breaks: set[int],
    blank: frozenset[int] = frozenset(),
    generated_spaces: frozenset[int] = frozenset(),
    meta: list[tuple[int, int]] | None = None,
    *,
    exponent_pairs: frozenset[tuple[int, int]] = frozenset(),
) -> list[tuple[str, float, float, bool]]:
    """Fix pdfium's whitespace between consecutive glyphs of one line.

    pdfium decides spaces and line breaks per text object. A PDF that draws
    each glyph (or each punctuation mark) as its own object can come out with
    no space at a word gap ("arterialand") or with a generated line break in
    the middle of a line ("projects\\r\\n, are"). Between two glyphs of the
    same size on the same baseline, a generated break is dropped (replaced by
    a space when the gap is word-sized), and a missing space is inserted when
    the gap is at least ``_WORD_GAP_MIN`` of the line height and
    ``_WORD_GAP_RATIO`` times an in-word gap next to it, or parts two words of a
    tight line (:func:`_is_tight_word_gap`, :func:`_line_spaces`). A generated space
    inside a word whose letters are set apart (:func:`_spaces_inside_words`) or inside
    a number (:func:`_commas_in_numbers`) is dropped. Printed whitespace and printed
    line breaks are never touched, and no space goes into a
    URL, DOI or e-mail address. *glyphs* holds the record index, char and
    loose box of every non-whitespace glyph, in order; the records in
    *blank* (accents merged into their letter) count as absent, and so does a
    generated space next to one, which pdfium set for the accent; at a word gap
    the space comes back as an inserted one. *meta*, when given, runs parallel
    to *records* and is rebuilt in place with the same drops and inserts
    (``(-1, REC_SYNTH_SPACE)`` for an inserted space).
    """
    n_pairs = len(glyphs) - 1
    if n_pairs <= 0:
        return records
    drop: set[int] = set()
    insert: dict[int, tuple[float, float]] = {}
    spaces: dict[int, int] = {}
    # A generated break before an e-mail can separate a glued word
    # ("mail jane@uni.edu"). Preserve that space inside the matched run.
    marked: set[int] = set()
    word_gap_min = _WORD_GAP_MIN
    lines: dict[int, _LineSpaces] = {}
    spaced: list[int] = []
    # One character for each record: an accent merged into its letter leaves an empty one.
    in_numbers = _commas_in_numbers("".join(record[0][:1] or "\0" for record in records))
    for k in range(n_pairs):
        ra, ca, la = glyphs[k]
        rb, cb, lb = glyphs[k + 1]
        if la is None or lb is None:
            continue
        adjacent = rb == ra + 1
        if exponent_pairs and (ra, rb) in exponent_pairs:
            if not adjacent:
                between = range(ra + 1, rb)
                if all(
                    i in generated_spaces or i in generated_breaks or i in blank for i in between
                ):
                    drop.update(
                        i for i in between if i in generated_spaces or i in generated_breaks
                    )
            continue
        if (
            ra in in_numbers
            and all(i in generated_spaces for i in range(ra + 1, rb))
            and _is_thin_space(records, glyphs, k, lines)
        ):
            drop.update(range(ra + 1, rb))
            continue
        if not adjacent:
            between = range(ra + 1, rb)
            if rb == ra + 2:
                adjacent = ra + 1 in blank
                if not adjacent and ra + 1 not in generated_breaks:
                    if ra + 1 in generated_spaces:
                        spaced.append(k)
                    continue
            else:
                adjacent = bool(blank) and all(i in blank for i in between)
                if not adjacent:
                    after_accent = bool(blank) and any(i in blank for i in between)
                    if not all(
                        i in generated_breaks
                        or i in blank
                        or (after_accent and i in generated_spaces)
                        for i in between
                    ):
                        continue
        if adjacent:
            # Only a positive, word-sized advance can insert a space.
            # Measure the in-word gaps on either side only for those candidates.
            if lb[0] <= la[2]:
                continue
            ha = la[3] - la[1]
            hb = lb[3] - lb[1]
            height = ha if ha >= hb else hb
            if height <= 0.0 or (lb[0] - la[2]) / height < _TIGHTEST_GAP_MIN:
                continue
        if not (_printable_glyph(ca) and _printable_glyph(cb)):
            continue
        gap = _same_line_gap(la, lb)
        if not adjacent:
            if gap is None:
                # A rising superscript after its base or subscript ("ηp\r\n2")
                # can have a generated break. Drop it without inserting a space.
                if _rising_script(la, lb) and all(i in generated_breaks for i in between):
                    drop.update(between)
                continue
            drop.update(i for i in between if i in generated_breaks or i in generated_spaces)
            if gap < word_gap_min or not _may_split(ca, cb, line_break=True):
                continue
            if ca.isalnum() and cb.isalnum():
                marked.add(k)
        else:
            if gap is None or not _may_split(ca, cb):
                continue
            near: list[tuple[float, str] | None] = [None, None]
            for side, j in enumerate((k - 1, k + 1)):
                if not 0 <= j < n_pairs:
                    continue
                ri, ci, li = glyphs[j]
                rj, cj, lj = glyphs[j + 1]
                if rj != ri + 1 and not (blank and all(i in blank for i in range(ri + 1, rj))):
                    continue
                if _printable_glyph(ci) and _printable_glyph(cj):
                    neighbour = _same_line_gap(li, lj)
                    if neighbour is not None:
                        near[side] = neighbour, cj if side else ci
            if gap < word_gap_min:
                if (
                    not _is_tight_word_gap(gap, ca, cb, *near)
                    or _in_raised_list(glyphs, k)
                    or _in_spaced_capitals(glyphs, k)
                    or _groups_a_number(glyphs, k)
                ):
                    continue
                if (ca.isalpha() and cb.isalpha()) or (ca.isdigit() and cb.isdigit()):
                    line = _line_spaces(records, glyphs, k, lines)
                    share = (
                        _WORD_SPACE_SHARE_WIDE_LETTER
                        if ca in line.wide_letters
                        else _WORD_SPACE_SHARE
                    )
                    if line.usual is None or gap < share * line.usual:
                        continue
            else:
                in_word = [n[0] for n in near if n is not None and n[0] < word_gap_min]
                if not in_word or gap < _WORD_GAP_RATIO * max(max(in_word), _WORD_GAP_FLOOR):
                    continue
        insert[ra] = (
            (la[2] + lb[0]) / 2.0,
            (max(la[1], lb[1]) + min(la[3], lb[3])) / 2.0,
        )
        spaces[ra] = k
    drop |= _spaces_inside_words(glyphs, spaced, generated_spaces)
    if insert:
        # Build ``connected`` lazily only when at least one synthetic space is
        # being considered (skips ~35k bools on pages with no insertions).
        link_joiners = _LINK_JOINERS
        connected = [True] * n_pairs
        for k in range(n_pairs):
            ra, ca, la = glyphs[k]
            rb, cb, lb = glyphs[k + 1]
            if rb == ra + 1:
                continue
            for i in range(ra + 1, rb):
                if i in blank or (
                    i in generated_spaces and (ca in link_joiners or cb in link_joiners)
                ):
                    continue
                if (
                    i in generated_breaks
                    and _printable_glyph(ca)
                    and _printable_glyph(cb)
                    and _same_line_gap(la, lb) is not None
                ):
                    continue
                connected[k] = False
                break
        word_gaps = {
            k for k in spaces.values() if glyphs[k][1].isalnum() and glyphs[k + 1][1].isalnum()
        }
        link_kind = _link_kinds(glyphs, connected, word_gaps)
        for ra, k in spaces.items():
            kind = link_kind(k)
            if kind == "url" or (kind == "email" and k not in marked):
                del insert[ra]
    if not drop and not insert:
        return records
    repaired: list[tuple[str, float, float, bool]] = []
    repaired_meta: list[tuple[int, int]] = []
    for index, record in enumerate(records):
        if index in drop:
            continue
        repaired.append(record)
        if meta is not None:
            repaired_meta.append(meta[index])
        if index in insert:
            x, y = insert[index]
            repaired.append((" ", x, y, False))
            if meta is not None:
                repaired_meta.append((-1, REC_SYNTH_SPACE))
    if meta is not None:
        meta[:] = repaired_meta
    return repaired


def _is_inner_whitespace(
    textpage,
    n_chars: int,
    ligature_index: int,
    ligature_box: tuple[float, float, float, float],
    space_box: tuple[float, float, float, float],
    next_index: int,
    math_signs: Mapping[int, int],
) -> bool:
    """True for a space drawn inside the ligature before it that adds no gap.

    Some fonts follow a ligature ("fi", "fl", "ff") with a space drawn inside
    the ligature's box. Inside a word the next glyph then starts where the
    ligature's advance ends ("Traffi cking" is one word); after a word-final
    ligature the same space is a real word space and pushes the next glyph a
    space-width further ("Sofi Oksanen"). Only the advance (loose) boxes tell
    the two apart. Plain glyphs are never passed here: an italic "f" hangs
    over the real space after it ("of pervasive"). A sign in *math_signs* is
    a glyph, also where its bare code is that of a space.
    """
    import pypdfium2 as pdfium

    gl, _gb, gr, _gt = ligature_box
    sl, _sb, sr, _st = space_box
    width = sr - sl
    if not (width > 0 and gl <= sl and sr <= gr + _INNER_WHITESPACE_OVERSHOOT * width):
        return False
    if next_index >= n_chars:
        return False
    next_code = math_signs.get(next_index)
    if next_code is None:
        next_code = pdfium.raw.FPDFText_GetUnicode(textpage.raw, next_index)
    # Past U+10FFFF chr() raises; the page records keep U+FFFD there, a glyph.
    if next_code <= 0x10FFFF and chr(next_code).isspace():
        return False
    ligature_loose = _charbox(textpage, ligature_index, loose=True)
    next_loose = _charbox(textpage, next_index, loose=True)
    if ligature_loose is None or next_loose is None:
        return False
    return next_loose[0] - ligature_loose[2] < _INNER_WHITESPACE_MAX_GAP * width


# --- Spacing accents --------------------------------------------------------
#
# TeX and some other generators set an accented letter as the letter plus a
# spacing accent glyph moved over (or under) it. pdfium reports both chars, in
# either order, so names came out as "Bas¸kaya", "Brˇci´c",
# "Ca´rcel". An accent that covers most of a neighbouring letter (or that the
# letter covers), above it (below it for a cedilla or ogonek), is merged into
# that letter and the result NFC-composed. A spacing accent between two letters,
# such as an acute typed for an apostrophe ("don´t"), is over neither and
# stays. The fonts of some publishers have combining signs for the accents, and the
# PDF draws them after the word or the line: "Bermudez, \u0301 M." for "Bermúdez, M.".
_SPACING_ACCENTS = {
    "\u00b4": "\u0301",  # acute
    "\u02c7": "\u030c",  # caron
    "\u00a8": "\u0308",  # diaeresis
    "\u02d8": "\u0306",  # breve
    "\u02d9": "\u0307",  # dot above
    "\u02da": "\u030a",  # ring above
    "\u02dd": "\u030b",  # double acute
    "\u00b8": "\u0327",  # cedilla
    "\u02db": "\u0328",  # ogonek
    "\u02dc": "\u0303",  # tilde
    "\u02c6": "\u0302",  # circumflex
    "\u0060": "\u0300",  # grave
    "\u02cb": "\u0300",  # grave
    "\u00af": "\u0304",  # macron
    "\u02c9": "\u0304",  # macron
}
_SPACING_ACCENTS |= {accent: accent for accent in _SPACING_ACCENTS.values()}
_ACCENTS_BELOW = frozenset("\u00b8\u02db\u0327\u0328")
# TeX puts an accent over a dotless i or j.
_DOTLESS = {"\u0131": "i", "\u0237": "j"}

_ACCENT_MIN_OVERLAP = 0.5
# How far the middle of an accent is above that of its letter, in heights of the letter. A letter
# on the line below is two of them away or more.
_ACCENT_MAX_RISE = 1.25
# A combining sign stays with the letter before it, unless the middle of another one is this near
# to its own, in widths of the wider one. Some fonts draw it beside its letter.
_COMBINING_OFFSET = 0.3
# Some PDFs draw the accents of a line after its words: "Losing ¨" for "Lösing". The letter
# is then up to a line of glyphs back.
_ACCENT_REACH = 120
# What follows a "^" that was typed for a power ("R^2", "10^-4"). TeX's fonts of text have the
# hat of "ê" at its place.
_POWER_NEXT = frozenset("0123456789-\u2212\u2013+{(")


def _distance_to_accent(
    accent: str, box: _Box, letter: str, letter_box: _Box | None, *, behind: bool = False
) -> float:
    """How far the middle of *accent* is from that of *letter*; infinite if it is not on it.

    *behind*: the accent comes right after the letter.
    """
    if letter_box is None or len(letter) != 1 or not letter.isalpha():
        return math.inf
    left, bottom, right, top = letter_box
    # Most of the narrower ink box lies under (over) the other: a narrow
    # stem such as a dotless i sits under part of a wider accent.
    overlap = min(right, box[2]) - max(left, box[0])
    narrower = min(right - left, box[2] - box[0])
    if narrower <= 0 or overlap < _ACCENT_MIN_OVERLAP * narrower:
        return math.inf
    accent_y, letter_y = (box[1] + box[3]) / 2.0, (bottom + top) / 2.0
    if abs(accent_y - letter_y) > _ACCENT_MAX_RISE * (top - bottom):
        return math.inf
    if (accent_y < letter_y) != (accent in _ACCENTS_BELOW):
        return math.inf
    distance = abs(box[0] + box[2] - left - right) / 2.0
    if accent == "\u02c6" and distance > 0.75 * narrower:
        return math.inf  # a "^" typed after the letter: "R^2"
    if unicodedata.combining(accent) and not behind:
        wider = max(right - left, box[2] - box[0])
        return distance if distance <= _COMBINING_OFFSET * wider else math.inf
    return distance


def _spacing_accent_targets(glyphs: Sequence[tuple[str, _Box | None]]) -> dict[int, int]:
    """Map the index of each spacing accent set on a letter to that letter."""
    targets: dict[int, int] = {}
    for index, (ch, box) in enumerate(glyphs):
        if ch not in _SPACING_ACCENTS or box is None:
            continue
        beside = (index - 1, index + 1, index - 2, index + 2)
        before = range(index - 3, index - _ACCENT_REACH, -1)
        for others in (beside, before):
            distances = {
                other: _distance_to_accent(ch, box, *glyphs[other], behind=other == index - 1)
                for other in others
                if 0 <= other < len(glyphs)
            }
            nearest = min(distances, key=distances.__getitem__, default=index)
            if distances.get(nearest, math.inf) < math.inf:
                targets[index] = nearest
                break
        else:
            # A dotless letter is printed for the accent behind it.
            if unicodedata.combining(ch) and index and glyphs[index - 1][0] in _DOTLESS:
                targets[index] = index - 1
    return targets


def _with_accent(letter: str, accent: str) -> str:
    if accent not in _ACCENTS_BELOW:
        letter = _DOTLESS.get(letter, letter)
    return unicodedata.normalize("NFC", letter + _SPACING_ACCENTS[accent])


def compose_spacing_accents(
    chars: list[tuple[str, _Box]],
    *,
    src: list[int] | None = None,
) -> list[tuple[str, _Box]]:
    """Merge spacing accents into the letters they are set on, for ``(char, box)`` lists."""
    positions = [index for index, (ch, _box) in enumerate(chars) if not ch.isspace()]
    targets = _spacing_accent_targets([chars[index] for index in positions])
    if not targets:
        return chars
    composed: dict[int, str] = {}
    for accent, letter in targets.items():
        at = positions[letter]
        composed[at] = _with_accent(composed.get(at, chars[at][0]), chars[positions[accent]][0])
    dropped = {positions[accent] for accent in targets}
    if src is not None and len(src) == len(chars):
        src[:] = [src[index] for index in range(len(chars)) if index not in dropped]
    return [
        (composed.get(index, ch), box)
        for index, (ch, box) in enumerate(chars)
        if index not in dropped
    ]


def _is_calibri_math_token(token: str) -> bool:
    """True when *token* is a math/variable expression whose ``Ɵ``/``Ʃ`` is not a ligature."""
    if "Ɵ" not in token and "Ʃ" not in token:
        return False
    return bool(_CALIBRI_MATH_TOKEN_RE.match(token))


def _calibri_font_family(font_name: str) -> str:
    """Normalize a PDF font name to its family key for Calibri ligature scoping."""
    if not font_name:
        return ""
    name = _FONT_SUBSET_PREFIX_RE.sub("", font_name).strip()
    name = _FONT_STYLE_SUFFIX_RE.sub("", name).strip("-, ")
    lowered = _FONT_CAMEL_STYLE_RE.sub("", name.lower()).strip("-, ")
    return lowered or name.lower()


def _font_lookup_for_indices(textpage, src: Sequence[int]) -> Callable[[int], str]:
    """Lazy per-char font name lookup mapped from output index to PDFium char index."""
    cache: dict[int, str] = {}

    def lookup(index: int) -> str:
        if not (0 <= index < len(src)):
            return ""
        pdf_idx = src[index]
        if pdf_idx < 0:
            return ""
        name = cache.get(pdf_idx)
        if name is None:
            try:
                name, _flags = _char_font_info(textpage, pdf_idx)
            except Exception:  # noqa: BLE001 - best-effort font scoping
                name = ""
            cache[pdf_idx] = name
        return name

    return lookup


def with_calibri_ligatures(
    chars: list[Any],
    *,
    font_of: Callable[[int], str] | Sequence[str] | None = None,
) -> list[Any]:
    """A page's ``(char, ...)`` tuples, with the letters of Calibri's ligatures.

    A page of such a file has them inside words. Elsewhere "Ɵ" is a theta ("cosƟ", "dƟ").
    Beside small letters, none of the letters that stand for them is then real ("aƩenƟon",
    "AŌer"). Only the one for "ti" can open a word ("Ɵme"): "Ōe" is a name.

    Page-level enabling preserves short/edge ligature words such as ``leŌ``, ``Ɵme`` and
    ``sƟll``, while whole math/variable tokens (``cosƟ``, ``dƟ``, ``sinƟ``, ``ΔƟ``, ``∂Ɵ``,
    ``xƟ``, ``sƩ``, ``nƩxy``, etc.) and distinct non-ligature font runs (when *font_of*
    is available) stay untouched.
    """
    found = [n for n, char in enumerate(chars) if char[0] in _CALIBRI_LIGATURES]
    if not found:
        return chars
    parts = [char[0] for char in chars]
    text = "".join(parts)
    if not _LIGATURE_IN_WORD_RE.search(text):
        return chars

    offsets: list[int] = []
    pos = 0
    for part in parts:
        offsets.append(pos)
        pos += len(part)

    # Map each candidate index to its enclosing non-punctuation token in linear time.
    token_of: dict[int, str] = {}
    found_idx = 0
    n_found = len(found)
    for match in _CALIBRI_TOKEN_RE.finditer(text):
        m_start, m_end = match.span()
        while found_idx < n_found and offsets[found[found_idx]] < m_start:
            found_idx += 1
        if found_idx >= n_found:
            break
        tok = match.group(0)
        while found_idx < n_found and offsets[found[found_idx]] < m_end:
            token_of[found[found_idx]] = tok
            found_idx += 1

    evidence = [
        n
        for n in found
        if (cand_tok := token_of.get(n, ""))
        and not _is_calibri_math_token(cand_tok)
        and _LIGATURE_IN_WORD_RE.search(cand_tok)
    ]
    if not evidence:
        return chars

    font_lookup: Callable[[int], str] | None
    if callable(font_of):
        font_lookup = font_of
    elif font_of is not None:
        seq = font_of
        font_lookup = lambda idx: seq[idx] if 0 <= idx < len(seq) else ""  # noqa: E731
    else:
        font_lookup = None

    ligature_families: set[str] = set()
    if font_lookup is not None:
        for n in evidence:
            fam = _calibri_font_family(font_lookup(n))
            if fam:
                ligature_families.add(fam)

    for n in found:
        if _is_calibri_math_token(token_of.get(n, "")):
            continue
        if ligature_families and font_lookup is not None:
            fam = _calibri_font_family(font_lookup(n))
            if fam and fam not in ligature_families:
                continue
        ch, *rest = chars[n]
        # Latin letters only: "βƩ" is a sum, and "ΔƟi"/"∂Ɵx" do not open a word.
        raw_before = chars[n - 1][0] if n else ""
        before = raw_before if raw_before <= "ÿ" else ""
        behind = chars[n + 1][0] if n + 1 < len(chars) else ""
        opens_word = not raw_before or (not raw_before.isalpha() and raw_before not in "Δ∂")
        if before.islower() or (
            behind.islower() and ((ch == "Ɵ" and opens_word) or before.isupper())
        ):
            chars[n] = (_CALIBRI_LIGATURES[ch], *rest)
    return chars


def _is_latin_alpha(ch: str) -> bool:
    return len(ch) == 1 and ch.isalpha() and ch <= "ÿ"


def _is_latin_lower(ch: str) -> bool:
    return len(ch) == 1 and ch.islower() and ch <= "ÿ"


def _mac_calibri_ligature_replacement(
    ch: str,
    font_name: str,
    box: _Box,
    adj_box: _Box,
    adj_char: str,
    *,
    adj_before: bool,
    word_final: bool,
    next_char: str,
) -> str | None:
    """Return ``'ti'``, ``'tt'`` or ``'ft'`` when *box* in Calibri is a disguised ligature.

    Real punctuation in Calibri fails at least one geometric invariant:
    - ``.`` has tiny height (~0.24× x-height vs ~1.35× for ligatures);
    - ``*``, ``>``, ``<``, `` ` ``, ``~``, ``^`` float above the baseline;
    - ``:``, ``;``, ``?``, ``!`` are narrow (``w/h <= 0.55`` vs ``0.68..1.02``);
    - real ``&`` has ``w/h ≈ 0.96`` so ``&`` is only ever decoded as ``ti`` (``w/h <= 0.88``).
    """
    x0, y0, x1, y1 = box
    ax0, ay0, ax1, ay1 = adj_box
    h = y1 - y0
    w = x1 - x0
    adj_h = ay1 - ay0
    if h <= 2.5 or w <= 0.0 or adj_h <= 1.5:
        return None
    # Directly attached to the adjacent letter (no word-space gap).
    if adj_before:
        if x0 - ax1 > 0.35 * h or x0 < ax0 - 0.15 * h:
            return None
    elif ax0 - x1 > 0.35 * h or x1 > ax1 + 0.15 * h:
        return None
    # Sits on the baseline (not floating high like '*' or descending like ';').
    db = y0 - ay0
    if adj_char in _DESCENDER_LETTERS:
        if not (-0.12 * h <= db <= 0.48 * h):
            return None
    elif abs(db) > 0.16 * h:
        return None
    # Ascender height (taller than x-height letters; near-full height beside ascenders).
    min_h_ratio = 1.12 if adj_char in _X_HEIGHT_LETTERS else 0.82
    if h < min_h_ratio * adj_h:
        return None
    ratio = w / h
    if not (0.68 <= ratio <= 1.02):
        return None
    is_italic = "italic" in font_name.lower() or "oblique" in font_name.lower()
    if ratio >= 0.91:
        if ch == "&":
            return None
        return "tt"
    if 0.85 <= ratio < 0.91 and (not is_italic or ratio >= 0.865):
        if word_final or next_char in "eioswylhbn":
            return "ft"
        return None
    if ratio <= (0.865 if is_italic else 0.85):
        return "ti"
    return None


def _has_mac_calibri_candidate(chars: Sequence[Any]) -> bool:
    """Fast O(n) pre-check before touching PDFium font/box metadata."""
    n = len(chars)
    for i, item in enumerate(chars):
        ch = item[0]
        if ch not in _MAC_CALIBRI_PUNCT_SLOTS:
            continue
        prev_ch = chars[i - 1][0] if i > 0 else ""
        next_ch = chars[i + 1][0] if i + 1 < n else ""
        if (_is_latin_alpha(prev_ch) and _is_latin_lower(next_ch)) or (
            not _is_latin_alpha(prev_ch) and _is_latin_lower(next_ch)
        ):
            return True
        if ch == "$" and _is_latin_lower(prev_ch) and not _is_latin_alpha(next_ch):
            return True
    return False


def with_mac_calibri_ligatures(
    chars: list[Any],
    *,
    font_of: Callable[[int], str] | Sequence[str] | None,
    box_of: Callable[[int], _Box | None] | None,
) -> list[Any]:
    """Repair macOS Quartz Calibri subset ligatures encoded as ASCII punctuation.

    Inspects only runs in the ``calibri`` font family using each glyph's tight
    bounding box against its attached Latin letter. Single-occurrence title
    ligatures (``Misinforma.on``, ``Affilia&ons:``, ``the fa.gue``) are repaired
    directly from mid-word geometric evidence; word-initial/word-final ligatures
    (``;me`` → ``time``, ``*tle`` → ``title``, ``sani;`` → ``saniti``) reuse
    confirmed ``(font, char)`` pairs on the page or clear word-edge geometry.
    """
    if font_of is None or box_of is None or not chars:
        return chars
    font_lookup: Callable[[int], str]
    if callable(font_of):
        font_lookup = font_of
    else:
        seq = font_of
        font_lookup = lambda idx: seq[idx] if 0 <= idx < len(seq) else ""  # noqa: E731

    n = len(chars)
    confirmed_mid: dict[tuple[str, str], str] = {}
    mid_replacements: dict[int, str] = {}
    edge_candidates: list[tuple[int, str, str, bool]] = []

    for i, item in enumerate(chars):
        ch = item[0]
        if ch not in _MAC_CALIBRI_PUNCT_SLOTS:
            continue
        prev_ch = chars[i - 1][0] if i > 0 else ""
        next_ch = chars[i + 1][0] if i + 1 < n else ""
        mid_word = _is_latin_alpha(prev_ch) and _is_latin_lower(next_ch)
        word_initial = not _is_latin_alpha(prev_ch) and _is_latin_lower(next_ch)
        word_final = _is_latin_lower(prev_ch) and not _is_latin_alpha(next_ch)
        if not (mid_word or word_initial or word_final):
            continue
        fname = font_lookup(i)
        if _calibri_font_family(fname) != "calibri":
            continue
        box = box_of(i)
        if box is None:
            continue
        if mid_word:
            # Prefer an x-height neighbor when comparing height, falling back to either side.
            adj_idx, adj_ch, adj_before = (
                (i - 1, prev_ch, True)
                if prev_ch in _X_HEIGHT_LETTERS or next_ch not in _X_HEIGHT_LETTERS
                else (i + 1, next_ch, False)
            )
            adj_box = box_of(adj_idx)
            if adj_box is None:
                adj_idx = i + 1 if adj_before else i - 1
                adj_ch = next_ch if adj_before else prev_ch
                adj_before = not adj_before
                adj_box = box_of(adj_idx)
            if adj_box is None:
                continue
            repl = _mac_calibri_ligature_replacement(
                ch,
                fname,
                box,
                adj_box,
                adj_ch,
                adj_before=adj_before,
                word_final=False,
                next_char=next_ch,
            )
            if repl is not None:
                mid_replacements[i] = repl
                confirmed_mid.setdefault((fname, ch), repl)
        else:
            edge_candidates.append((i, fname, ch, word_initial))

    if not mid_replacements and not edge_candidates:
        return chars

    for i, repl in mid_replacements.items():
        _ch, *rest = chars[i]
        chars[i] = (repl, *rest)

    for i, fname, ch, word_initial in edge_candidates:
        prev_ch = chars[i - 1][0] if i > 0 else ""
        next_ch = chars[i + 1][0] if i + 1 < n else ""
        box = box_of(i)
        adj_idx = i + 1 if word_initial else i - 1
        adj_ch = next_ch if word_initial else prev_ch
        adj_box = box_of(adj_idx)
        if box is None or adj_box is None:
            continue
        repl = _mac_calibri_ligature_replacement(
            ch,
            fname,
            box,
            adj_box,
            adj_ch,
            adj_before=not word_initial,
            word_final=not word_initial,
            next_char=next_ch,
        )
        if repl is None:
            continue
        known = confirmed_mid.get((fname, ch))
        if known == repl:
            _ch, *rest = chars[i]
            chars[i] = (repl, *rest)
        elif word_initial and repl == "ti" and ch in ";*?>":
            next2 = chars[i + 2][0] if i + 2 < n else ""
            if _is_latin_lower(next2):
                _ch, *rest = chars[i]
                chars[i] = (repl, *rest)
        elif not word_initial and repl == "ft" and ch == "$" and prev_ch in "aeiou":
            _ch, *rest = chars[i]
            chars[i] = (repl, *rest)
    return chars


def _page_has_mac_calibri_punct(
    textpage,
    prefetched: dict[str, Any],
) -> bool:
    """Fast O(candidates) check that avoids tracing non-Calibri pages.

    Checks only pdfium indices whose raw code is in ``_MAC_CALIBRI_PUNCT_ORDS``
    and sits beside a Latin letter, querying ``_char_font_info`` lazily until a
    Calibri font is seen (or returning False immediately for non-Calibri pages).
    """
    bulk = prefetched.get("bulk")
    if bulk is not None:
        codes = bulk[0]
        n = len(codes)
        for i, code in enumerate(codes):
            if code not in _MAC_CALIBRI_PUNCT_ORDS:
                continue
            prev_c = chr(codes[i - 1]) if i > 0 and codes[i - 1] < 0x110000 else ""
            next_c = chr(codes[i + 1]) if i + 1 < n and codes[i + 1] < 0x110000 else ""
            if _is_latin_lower(next_c) or (code == 36 and _is_latin_lower(prev_c)):
                try:
                    fname, _flags = _char_font_info(textpage, i)
                except Exception:  # noqa: BLE001, S112 - best-effort font probe
                    continue
                if _calibri_font_family(fname) == "calibri":
                    return True
        return False
    # Fallback when bulk reader isn't active: probe a small stride of chars for Calibri.
    n_chars = int(prefetched.get("n_chars") or 0)
    if not n_chars:
        return False
    step = max(1, n_chars // 32)
    for i in range(0, n_chars, step):
        try:
            fname, _flags = _char_font_info(textpage, i)
        except Exception:  # noqa: BLE001, S112 - best-effort font probe
            continue
        if _calibri_font_family(fname) == "calibri":
            return True
    return False


_CharRecord = tuple[str, float, float, bool]
_LineRun = tuple[float, float, float, float, str, list[_CharRecord]]


class _IndexedRecords(list):
    """List of ``(char, center_x, center_y, is_newline)`` with a lazy line-run bbox index.

    Transparently behaves as a plain ``list`` while allowing
    :func:`_reconstruct_text_from_records` to skip disjoint lines in O(lines)
    and append fully contained lines in one shot.
    """

    __slots__ = ("_line_runs",)

    def __init__(self, iterable=()):
        super().__init__(iterable)
        self._line_runs: list[_LineRun] | None = None

    def _get_line_runs(self) -> list[_LineRun]:
        runs = self._line_runs
        if runs is not None:
            return runs
        runs = []
        run_items: list[_CharRecord] = []
        min_x = min_y = float("inf")
        max_x = max_y = float("-inf")
        for record in self:
            ch, cx, cy, is_newline = record
            if is_newline:
                if run_items:
                    runs.append(
                        (
                            min_x,
                            max_x,
                            min_y,
                            max_y,
                            "".join([item[0] for item in run_items]),
                            run_items,
                        )
                    )
                    run_items = []
                    min_x = min_y = float("inf")
                    max_x = max_y = float("-inf")
                continue
            run_items.append(record)
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
        if run_items:
            runs.append(
                (min_x, max_x, min_y, max_y, "".join([item[0] for item in run_items]), run_items)
            )
        self._line_runs = runs
        return runs

    def __setitem__(self, key, value):
        self._line_runs = None
        super().__setitem__(key, value)

    def append(self, item):
        self._line_runs = None
        super().append(item)

    def extend(self, iterable):
        self._line_runs = None
        super().extend(iterable)

    def clear(self):
        self._line_runs = None
        super().clear()


def _build_page_char_records(
    textpage,
    trace: PageCharTrace | None = None,
    *,
    raw_out: PageTextCache | None = None,
    has_legacy_math_font: bool | None = None,
) -> list[tuple[str, float, float, bool]]:
    """Precompute ``(char, center_x, center_y, is_newline)`` for every char on the page.

    ``get_text_bounded`` assigns a glyph to a region whenever its char box merely
    INTERSECTS the query rect, so a region bbox edge that slices through an
    adjacent line bleeds in that neighbor's partial glyphs as garbage. Using the
    glyph's CENTER instead assigns each char to exactly one region.

    Whitespace is placed against the glyph before it on the same line:

    - A space's tight box is flat on the baseline, below the centre of the
      letters around it. A region whose bottom edge crosses the line between
      the baseline and the letters' centres kept the words and dropped the
      spaces between them ("MODEL ANALYSIS" became "MODELANALYSIS"), so a flat
      whitespace box is raised to the vertical centre of that glyph when the
      glyph stands on the same baseline. A raised glyph (closing quote,
      superscript) is skipped, since a region's top edge can cut it off its
      line, and the space is never lowered to a comma hanging below the
      baseline, which a region's bottom edge can cut off the same way. pdfium
      sets the space after a LaTeX superscript on the superscript's own
      baseline, which the baseline test cannot tell from the line's, so a
      flat box that sits more than half the next glyph's height above that
      glyph's bottom, and not above its top, is raised no higher than the
      next glyph's centre: a top edge that cuts the superscript off would
      take the space too.
    - A space drawn inside a ligature that adds no gap (some fonts follow
      "fi" with one) is dropped; keeping it split the word ("Traffi cking").
      See :func:`_is_inner_whitespace`. A ligature is a presentation-form
      char or a glyph whose box pdfium shares across the chars it maps to.
    - pdfium's generated spaces (word gaps it inferred, with no space glyph
      in the PDF) are normally boxed in their gap. On a page where most of
      them lie out of place (see :func:`_generated_spaces_misplaced`), every
      generated space is put at the right edge of the glyph before it, and the
      page is read a second time that way.

    Computing this once per page (rather than once per region) avoids
    O(regions × chars) pdfium calls in :func:`_fill_page_regions_from_textpage`,
    which queries one region at a time over the same page.

    *trace*, when given, receives every pdfium code and tight box the loop
    reads and, parallel to the returned records, where each record came from
    (see :class:`PageCharTrace`). The records are the same either way.
    *raw_out*, when given, receives ``"codes"`` and ``"boxes"`` (parallel to
    pdfium char indices) so callers can reuse them without re-walking pdfium.
    """
    prefetched: dict[str, Any] = {}
    records, spaces_misplaced = _page_char_records(
        textpage,
        trace,
        spaces_at_glyph_end=False,
        raw_out=raw_out,
        has_legacy_math_font=has_legacy_math_font,
        prefetched=prefetched,
    )
    if spaces_misplaced:
        records, _ = _page_char_records(
            textpage,
            trace,
            spaces_at_glyph_end=True,
            raw_out=raw_out,
            has_legacy_math_font=has_legacy_math_font,
            prefetched=prefetched,
        )
    need_calibri = any(rec[0] in _CALIBRI_LIGATURES for rec in records)
    need_mac_calibri = _has_mac_calibri_candidate(records)
    if need_calibri or need_mac_calibri:
        import pypdfium2 as pdfium

        is_real_tp = isinstance(textpage, pdfium.PdfTextPage)
        if need_mac_calibri and (
            not is_real_tp or not _page_has_mac_calibri_punct(textpage, prefetched)
        ):
            need_mac_calibri = False
    if need_calibri or need_mac_calibri:
        import pypdfium2 as pdfium

        font_of: Callable[[int], str] | None = None
        box_of: Callable[[int], _Box | None] | None = None
        if isinstance(textpage, pdfium.PdfTextPage):
            active_trace = trace if (trace is not None and trace.complete) else None
            if active_trace is None:
                local_trace = PageCharTrace()
                _page_char_records(
                    textpage,
                    local_trace,
                    spaces_at_glyph_end=spaces_misplaced,
                    has_legacy_math_font=has_legacy_math_font,
                    prefetched=prefetched,
                )
                if local_trace.complete and len(local_trace.record_src) == len(records):
                    active_trace = local_trace
            if active_trace is not None:
                src = active_trace.record_src
                boxes = active_trace.boxes
                font_of = _font_lookup_for_indices(textpage, src)

                def _box_lookup(
                    index: int,
                    _src: list[int] = src,
                    _boxes: list[_Box | None] = boxes,
                ) -> _Box | None:
                    if not (0 <= index < len(_src)):
                        return None
                    pdf_idx = _src[index]
                    if 0 <= pdf_idx < len(_boxes):
                        return _boxes[pdf_idx]
                    return None

                box_of = _box_lookup
        if need_calibri:
            records = with_calibri_ligatures(records, font_of=font_of)
        if need_mac_calibri and font_of is not None and box_of is not None:
            records = with_mac_calibri_ligatures(records, font_of=font_of, box_of=box_of)
    return _IndexedRecords(records)


def _page_char_records(
    textpage,
    trace: PageCharTrace | None,
    *,
    spaces_at_glyph_end: bool,
    raw_out: PageTextCache | None = None,
    has_legacy_math_font: bool | None = None,
    prefetched: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, float, float, bool]], bool]:
    """The page's char records and whether its generated spaces lie out of place.

    See :func:`_build_page_char_records` and :func:`_generated_spaces_misplaced`.
    With *spaces_at_glyph_end*, each generated space after a glyph of its line
    is boxed at that glyph's right edge instead of where pdfium put it.
    """
    import pypdfium2 as pdfium

    from bibr.ocr.math_font_repair import math_font_repairs

    pdfium_c = pdfium.raw
    raw_handle = textpage.raw
    get_unicode = pdfium_c.FPDFText_GetUnicode
    is_generated_fn = pdfium_c.FPDFText_IsGenerated
    get_angle = getattr(pdfium_c, "FPDFText_GetCharAngle", None)

    def _angle(index: int) -> float:
        if get_angle is None:
            return -1.0
        try:
            return float(get_angle(raw_handle, index))
        except Exception:  # noqa: BLE001 - an unknown angle measures the glyph in page space
            return -1.0

    is_hyphen = pdfium_c.FPDFText_IsHyphen
    is_real_tp = isinstance(textpage, pdfium.PdfTextPage)
    if prefetched is not None and "bulk" in prefetched:
        math_signs = prefetched["math_signs"]
        n_chars = prefetched["n_chars"]
        bulk = prefetched["bulk"]
    else:
        math_signs = math_font_repairs(textpage, enabled=has_legacy_math_font)
        n_chars = textpage.count_chars()
        bulk = None
        if is_real_tp and _pdfium_bulk.reader is not None:
            bulk = _pdfium_bulk.reader.read_chars(textpage, n_chars)
        if prefetched is not None:
            prefetched["math_signs"] = math_signs
            prefetched["n_chars"] = n_chars
            prefetched["bulk"] = bulk
    if is_real_tp:
        _c_l = ctypes.c_double()
        _c_r = ctypes.c_double()
        _c_b = ctypes.c_double()
        _c_t = ctypes.c_double()
        _b_l = ctypes.byref(_c_l)
        _b_r = ctypes.byref(_c_r)
        _b_b = ctypes.byref(_c_b)
        _b_t = ctypes.byref(_c_t)
        _get_box = pdfium_c.FPDFText_GetCharBox
        _loose_rect = pdfium_c.FS_RECTF()
        _b_loose = ctypes.byref(_loose_rect)
        _get_loose_box = pdfium_c.FPDFText_GetLooseCharBox

    records: list[tuple[str, float, float, bool]] = []
    # (pdfium index, REC_* flags) of each record, parallel to *records*, when
    # tracing for the document layer.
    meta: list[tuple[int, int]] | None = None
    record_raw = trace is not None or raw_out is not None
    codes: list[int]
    char_boxes: list[tuple[float, float, float, float] | None]
    if bulk is not None:
        codes, char_boxes, loose_boxes, generated = bulk
    else:
        codes = [0] * n_chars if record_raw else []
        char_boxes = [None] * n_chars if record_raw else []
    if trace is not None:
        meta = []
        trace.codes = codes
        trace.boxes = char_boxes
    if raw_out is not None:
        raw_out["codes"] = codes
        raw_out["boxes"] = char_boxes
    # Index, box and ligature flag of the last non-whitespace glyph on the line.
    line_glyph: tuple[int, tuple[float, float, float, float], bool] | None = None
    # Raised spaces waiting for the glyph after them: (record index, the
    # space's own centre, the centre of the glyph before it).
    raised: list[tuple[int, float, float]] = []
    # Thin baseline underscores emitted at line start before any full-height glyph
    # ("_2015_report.pdf"): (record index, left x, bottom y, top y) settled on the next glyph.
    pending_underscores: list[tuple[int, float, float, float]] = []
    # Every non-whitespace glyph (record index, char, loose box) and the
    # record indexes of pdfium's generated line breaks, for the word-boundary
    # repair after the loop.
    glyphs: list[tuple[int, str, tuple[float, float, float, float] | None]] = []
    generated_breaks: set[int] = set()
    # pdfium's generated spaces, for link runs and the accent merge.
    generated_spaces: set[int] = set()
    # Generated spaces after a glyph of their line, waiting for the glyph after
    # them: (the space's box, the box of the glyph before it). Each is counted
    # out of place or in place once that glyph comes.
    spaces_waiting: list[tuple[_Box, _Box]] = []
    spaces_misplaced = spaces_placed = 0
    # The tight box of each entry of *glyphs*, for the spacing-accent merge.
    glyph_boxes: list[tuple[str, tuple[float, float, float, float]]] = []

    def _settle(next_box: tuple[float, float, float, float] | None) -> None:
        for index, own_y, glyph_y in raised:
            ch, x, _y, is_newline = records[index]
            limit = glyph_y
            if next_box is not None:
                _nl, nb, _nr, nt = next_box
                if nb + _RAISED_BASELINE_RATIO * (nt - nb) < own_y <= nt:
                    limit = min(glyph_y, (nb + nt) / 2.0)
            records[index] = (ch, x, max(own_y, limit), is_newline)
            if meta is not None:
                meta[index] = (meta[index][0], meta[index][1] | REC_SETTLED_RAISED)
        raised.clear()

    spacing_accents = _SPACING_ACCENTS
    ligature_chars = _LIGATURE_CHARS
    ascii_chars = _ASCII_CHARS
    ascii_ws_table = _ASCII_WS_TABLE
    records_append = records.append
    glyphs_append = glyphs.append
    glyph_boxes_append = glyph_boxes.append
    raised_append = raised.append
    has_spacing_accent = False
    i = 0
    while i < n_chars:
        code_unit = codes[i] if bulk is not None else get_unicode(raw_handle, i)
        if i in math_signs:
            code_unit = math_signs[i]
        consumed = 1
        unmapped_minus = False
        # pdfium's line-end hyphen is code 2 as well, and a font's table can give another
        # glyph that code: an accent then read as a hyphen inside a word.
        unmapped_stx = code_unit == 0x02 and is_real_tp and is_hyphen(raw_handle, i) != 1
        if bulk is not None:
            box0 = char_boxes[i]
        elif is_real_tp:
            box0 = (
                (_c_l.value, _c_b.value, _c_r.value, _c_t.value)
                if _get_box(raw_handle, i, _b_l, _b_r, _b_b, _b_t)
                else None
            )
        else:
            box0 = _charbox(textpage, i)
        box1: tuple[float, float, float, float] | None = None
        if record_raw:
            codes[i] = code_unit
            char_boxes[i] = box0

        # PDFium exposes non-BMP text as UTF-16 code units. Joining each unit
        # independently creates lone-surrogate Python strings that cannot be
        # UTF-8 encoded and crash Hugging Face tokenizers downstream.
        if code_unit < 128:
            ch = ascii_chars[code_unit]
            if code_unit < 0x20 and _is_unmapped_minus(
                0x01 if unmapped_stx else code_unit, box0, _angle, i
            ):
                ch = UNMAPPED_MINUS
                unmapped_minus = True
            elif unmapped_stx:
                ch = "\x01"  # in the text, code 2 stands for the hyphen
        elif 0xD800 <= code_unit <= 0xDBFF and i + 1 < n_chars:
            low = codes[i + 1] if bulk is not None else get_unicode(raw_handle, i + 1)
            if 0xDC00 <= low <= 0xDFFF:
                scalar = 0x10000 + ((code_unit - 0xD800) << 10) + (low - 0xDC00)
                ch = chr(scalar)
                consumed = 2
                if bulk is not None:
                    box1 = char_boxes[i + 1]
                elif is_real_tp:
                    box1 = (
                        (_c_l.value, _c_b.value, _c_r.value, _c_t.value)
                        if _get_box(raw_handle, i + 1, _b_l, _b_r, _b_b, _b_t)
                        else None
                    )
                else:
                    box1 = _charbox(textpage, i + 1)
                if record_raw:
                    codes[i + 1] = low
                    char_boxes[i + 1] = box1
            else:
                ch = "\ufffd"
        elif 0xD800 <= code_unit <= 0xDFFF or code_unit > 0x10FFFF:
            ch = "\ufffd"
        else:
            ch = chr(code_unit)

        if code_unit == 10 or code_unit == 13:
            if raised:
                _settle(None)
            if pending_underscores:
                pending_underscores.clear()
            if (generated[i] if bulk is not None else is_generated_fn(raw_handle, i)) == 1:
                generated_breaks.add(len(records))
            records_append((ch, 0.0, 0.0, True))
            if meta is not None:
                meta.append((i, 0))
            line_glyph = None
            if spaces_waiting:
                spaces_waiting.clear()
            i += consumed
            continue

        if consumed == 1:
            if box0 is None:
                i += 1
                continue
            box = box0
            cl, cb, cr, ct = box0
        elif box0 is not None and box1 is not None:
            cl = box0[0] if box0[0] <= box1[0] else box1[0]
            cb = box0[1] if box0[1] <= box1[1] else box1[1]
            cr = box0[2] if box0[2] >= box1[2] else box1[2]
            ct = box0[3] if box0[3] >= box1[3] else box1[3]
            box = (cl, cb, cr, ct)
        elif box0 is not None:
            box = box0
            cl, cb, cr, ct = box0
        elif box1 is not None:
            box = box1
            cl, cb, cr, ct = box1
        else:
            i += 2
            continue

        # An invisible soft hyphen (zero-area tight box) carries no ink on the page;
        # Springer Nature's WarnockPro/MyriadPro emits one after U+2009/U+00A0
        # ("P=2.45×\u2009\xad10−6"), which consolidate_text otherwise turns into "-".
        if ch == "\u00ad" and not unmapped_minus and (ct <= cb or cr <= cl):
            i += consumed
            continue

        generated_space = (
            code_unit == 32
            and (generated[i] if bulk is not None else is_generated_fn(raw_handle, i)) == 1
        )
        if generated_space and line_glyph is not None:
            spaces_waiting.append((box, line_glyph[1]))
            if spaces_at_glyph_end:
                cl = cr = line_glyph[1][2]
                box = (cl, cb, cr, ct)
        center_y = (cb + ct) * 0.5
        if code_unit < 128 and consumed == 1 and not unmapped_minus:
            is_space = ascii_ws_table[code_unit]
        else:
            is_space = ch == " " or ch.isspace()
        if not is_space:
            if spaces_waiting:
                for space_box, before_box in spaces_waiting:
                    stray = _generated_space_misplaced(space_box, before_box, box)
                    if stray is not None:
                        spaces_misplaced += stray
                        spaces_placed += not stray
                spaces_waiting.clear()
            if raised:
                _settle(box)
            # A baseline-hugging underscore ('_') has a ~0.4pt-tall box whose vertical
            # center sits BELOW the line baseline (e.g. "978-1-4614-6865-3_4"), so a tight
            # layout box bottom drops it from DOIs and URLs. Raise it to the adjacent
            # full-height glyph's vertical center, matching the flat-whitespace raise below.
            flat_underscore = False
            if code_unit == 95:
                if line_glyph is not None:
                    gl, gb, _gr, gt = line_glyph[1]
                    gh = gt - gb
                    if (
                        gl <= cl
                        and gh > 0.0
                        and (ct - cb) < 0.25 * gh
                        and gb - 0.5 * gh <= cb <= gb + 0.25 * gh
                    ):
                        center_y = (gb + gt) * 0.5
                        flat_underscore = True
                elif (ct - cb) < 1.5:
                    pending_underscores.append((len(records), cl, cb, ct))
                    flat_underscore = True
            elif pending_underscores:
                gh = ct - cb
                if gh > 0.0:
                    for u_idx, u_cl, u_cb, u_ct in pending_underscores:
                        if (
                            u_cl <= cl
                            and (u_ct - u_cb) < 0.25 * gh
                            and cb - 0.5 * gh <= u_cb <= cb + 0.25 * gh
                        ):
                            u_ch, u_x, _u_y, u_nl = records[u_idx]
                            records[u_idx] = (u_ch, u_x, (cb + ct) * 0.5, u_nl)
                pending_underscores.clear()
            is_ligature = ch in ligature_chars or (line_glyph is not None and line_glyph[1] == box)
            if not flat_underscore:
                line_glyph = (i, box, is_ligature)
            # The bulk read takes a sign at code 10, 13 or 32 for whitespace and skips its box.
            if bulk is not None and i not in math_signs:
                loose_box = loose_boxes[i]
            elif is_real_tp:
                loose_box = (
                    (_loose_rect.left, _loose_rect.bottom, _loose_rect.right, _loose_rect.top)
                    if _get_loose_box(raw_handle, i, _b_loose)
                    else None
                )
            else:
                loose_box = _charbox(textpage, i, loose=True)
            glyphs_append((len(records), ch, loose_box))
            glyph_boxes_append((ch, box))
            if ch in spacing_accents:
                has_spacing_accent = True
        elif line_glyph is not None:
            glyph_index, glyph_box, glyph_is_ligature = line_glyph
            if glyph_is_ligature and _is_inner_whitespace(
                textpage, n_chars, glyph_index, glyph_box, box, i + consumed, math_signs
            ):
                i += consumed
                continue
            gl, gb, _gr, gt = glyph_box
            if (
                gl <= cl
                and ct - cb < _FLAT_WHITESPACE_HEIGHT_RATIO * (gt - gb)
                and gb <= cb + _BASELINE_TOLERANCE_RATIO * (gt - gb)
            ):
                raised_append((len(records), center_y, (gb + gt) * 0.5))
        if generated_space:
            generated_spaces.add(len(records))
        records_append((ch, (cl + cr) * 0.5, center_y, False))
        if meta is not None:
            flags = REC_SURROGATE_PAIR if consumed == 2 else 0
            meta.append((i, flags | (REC_UNMAPPED_MINUS if unmapped_minus else 0)))
        i += consumed
    if raised:
        _settle(None)
    misplaced = _generated_spaces_misplaced(spaces_misplaced, spaces_placed)
    accents = _spacing_accent_targets(glyph_boxes) if has_spacing_accent else {}
    if has_spacing_accent:
        for k in range(1, len(glyphs) - 1):
            at = glyphs[k][0]
            if glyphs[k][1] == "\u02c6" and k not in accents and glyphs[k + 1][1] in _POWER_NEXT:
                records[at] = ("^", *records[at][1:])
    exponent_pairs: set[tuple[int, int]] = set()
    for k in range(2, len(glyphs) - 1):
        if (
            glyphs[k][1] in _EXPONENT_SIGNS
            and glyphs[k - 2][1] == "1"
            and glyphs[k - 1][1] == "0"
            and glyphs[k - 1][0] == glyphs[k - 2][0] + 1
            and not (
                k >= 3
                and glyphs[k - 3][1].isdigit()
                and (
                    glyphs[k - 2][0] == glyphs[k - 3][0] + 1
                    or (
                        all(
                            j in generated_breaks
                            for j in range(glyphs[k - 3][0] + 1, glyphs[k - 2][0])
                        )
                        and glyphs[k - 3][2] is not None
                        and glyphs[k - 2][2] is not None
                        and (gap_prev := _same_line_gap(glyphs[k - 3][2], glyphs[k - 2][2]))
                        is not None
                        and gap_prev < _WORD_GAP_MIN
                    )
                )
            )
            and _is_exponent_digit(glyphs[k + 1][1])
            and all(
                j in generated_breaks or j in generated_spaces
                for j in range(glyphs[k - 1][0] + 1, glyphs[k][0])
            )
            and all(
                j in generated_breaks or j in generated_spaces
                for j in range(glyphs[k][0] + 1, glyphs[k + 1][0])
            )
            and _is_raised_exponent_sign(
                glyphs[k - 1][2], glyphs[k][2], glyphs[k + 1][2], glyphs[k + 1][1]
            )
        ):
            end_m = k + 2
            while (
                end_m < len(glyphs)
                and _is_exponent_digit(glyphs[end_m][1])
                and all(
                    j in generated_breaks
                    or (
                        j in generated_spaces
                        and glyphs[end_m][1].isascii()
                        and glyphs[end_m][1].isdigit()
                    )
                    for j in range(glyphs[end_m - 1][0] + 1, glyphs[end_m][0])
                )
                and _continues_raised_exponent(
                    glyphs[k - 1][2],
                    glyphs[k][2],
                    glyphs[end_m - 1][2],
                    glyphs[end_m][2],
                    glyphs[end_m - 1][1],
                    glyphs[end_m][1],
                )
            ):
                end_m += 1
            # Keep the rewrite atomic across contiguous exponent digits and preserve
            # adjacent Unicode citation boundaries: if an immediately adjacent ASCII
            # or Unicode superscript digit failed to absorb (e.g. missing loose box on
            # "10−20" or trailing citation "10−5¹,²"), leave the exponent as ASCII.
            if (
                end_m < len(glyphs)
                and _is_exponent_digit(glyphs[end_m][1])
                and glyphs[end_m][0] == glyphs[end_m - 1][0] + 1
            ):
                continue
            sign_at = glyphs[k][0]
            sup_sign = _SUPERSCRIPT_SIGN_MAP[glyphs[k][1]]
            records[sign_at] = (sup_sign, *records[sign_at][1:])
            glyphs[k] = (sign_at, sup_sign, glyphs[k][2])
            for idx in range(k + 1, end_m):
                dig_at = glyphs[idx][0]
                sup_dig = glyphs[idx][1].translate(_SUPERSCRIPT_DIGIT_TABLE)
                records[dig_at] = (sup_dig, *records[dig_at][1:])
                glyphs[idx] = (dig_at, sup_dig, glyphs[idx][2])
            for j in range(k - 1, end_m - 1):
                exponent_pairs.add((glyphs[j][0], glyphs[j + 1][0]))
    frozen_exponent_pairs = frozenset(exponent_pairs)
    if not accents:
        repaired = _repair_word_boundaries(
            records,
            glyphs,
            generated_breaks,
            generated_spaces=frozenset(generated_spaces),
            meta=meta,
            exponent_pairs=frozen_exponent_pairs,
        )
        if trace is not None and meta is not None:
            _finish_trace(trace, meta)
        return repaired, misplaced
    for accent, letter in accents.items():
        at = glyphs[letter][0]
        ch, x, y, is_newline = records[at]
        records[at] = (_with_accent(ch, glyphs[accent][1]), x, y, is_newline)
        records[glyphs[accent][0]] = ("", 0.0, 0.0, False)
        if meta is not None:
            meta[at] = (meta[at][0], meta[at][1] | REC_COMPOSED_ACCENT)
    kept = [glyph for index, glyph in enumerate(glyphs) if index not in accents]
    blank = frozenset(glyphs[accent][0] for accent in accents)
    repaired = _repair_word_boundaries(
        records,
        kept,
        generated_breaks,
        blank,
        frozenset(generated_spaces),
        meta=meta,
        exponent_pairs=frozen_exponent_pairs,
    )
    if trace is None or meta is None:
        return [record for record in repaired if record[0]], misplaced
    kept_records: list[tuple[str, float, float, bool]] = []
    kept_meta: list[tuple[int, int]] = []
    for record, record_meta in zip(repaired, meta, strict=True):
        if record[0]:
            kept_records.append(record)
            kept_meta.append(record_meta)
    _finish_trace(trace, kept_meta)
    return kept_records, misplaced


def _finish_trace(trace: PageCharTrace, meta: list[tuple[int, int]]) -> None:
    trace.record_src = [src for src, _flags in meta]
    trace.record_flags = [flags for _src, flags in meta]
    trace.complete = True


def _printed_capitals(
    text: str, records: list[tuple[str, float, float, bool]] | None
) -> frozenset[str]:
    """Unbroken spellings of capitalized codes on a page with a wrapped code."""
    if not records or not re.search(r"[A-Z]{2}\x02[A-Z]{2}", text):
        return frozenset()
    page = "".join(rec[0] for rec in records)
    words: set[str] = set()
    for match in re.finditer(
        r"(?<![\w\x02])[A-Z]{2,}(?:[-\u2010\u2011][A-Z]{2,})?(?![\w\x02])", page
    ):
        word = match.group().replace("\u2010", "-").replace("\u2011", "-")
        words.add(word)
        if prefix := re.search(r"[\w.-]{2,}/$", page[max(0, match.start() - 64) : match.start()]):
            words.add(prefix.group() + word)
    return frozenset(words)


def _resolve_region_hyphens(
    text: str,
    label: str | None,
    records: list[tuple[str, float, float, bool]] | None = None,
    links: LinkTargets | None = None,
    printed_words: Mapping[str, int] | None = None,
) -> str:
    """Resolve PDFium's line-end hyphens before the control-character gate.

    Internal STX marks have both word fragments available. At a text or caption
    region's end, keep the hyphen for the join with the next region ("ro-" /
    "bust"), which can be the caption's second column.
    """
    if label in ("text", "figure_title"):
        end = text.rstrip()
        if end.endswith("\x02") and end[-2:-1].isalpha():
            text = end[:-1] + "-"
    if "\u00ad" in text:
        # Native PDF text already dropped zero-ink U+00AD in _page_char_records.
        # Strip break marks beside printed hyphens ("SARS-\xadCoV-2"), then turn
        # any remaining inked soft hyphen into a literal "-" so geometry-free OCR
        # soft-hyphen rules cannot drop a genuine printed minus sign.
        text = re.sub(r"(?<=[-\u2010\u2011])\u00ad+|\u00ad+(?=[-\u2010\u2011])", "", text).replace(
            "\u00ad", "-"
        )
    return fix_ocr_artifacts(
        text,
        reference=label in _REFERENCE_LABELS,
        links=links,
        printed_capitals=_printed_capitals(text, records),
        printed_words=printed_words,
    )


# How far, in points, a line that runs up the page may stick out of a box that reads it whole.
_EDGE_LINE_OVERHANG = 2.0
# The centres of the characters of a level line differ by no more than this in height, in points.
_LINE_MAX_SPREAD = 12.0
# How far, in points, a character can stand to the left of the one before it on its line.
_LINE_MAX_STEP_BACK = 5.0
# The next letter of a line, also across a space, is no further away than this many times the
# usual distance between two of its letters (from centre to centre).
_NEXT_LETTER_MAX = 2.5


def _held(line: Sequence[_CharRecord], box: _Box) -> int:
    """How many characters of *line* have their centre in *box*."""
    left, bottom, right, top = box
    return sum(left <= x <= right and bottom <= y <= top for _, x, y, _ in line)


def _has_the_line(
    line: Sequence[_CharRecord], inside: int, box: _Box, others: Sequence[_Box]
) -> bool:
    """Does the line belong to *box*, which holds *inside* of its characters?

    It does with a third of them or more if no other box holds more. The lower one of two boxes
    that hold as many has the line: it can be the raised mark that opens its first line. A box in
    *box* or around it, such as a reference list around its entries, doesn't count where *box*
    holds half of the line: their texts are compared later.
    """
    if 3 * inside < len(line):
        return False
    middle = (box[1] + box[3]) / 2
    return not any(
        _held(line, other) >= (inside if other[3] < middle else inside + 1)
        for other in others
        if 2 * inside < len(line)
        or not (other[1] <= middle <= other[3] or box[1] <= (other[1] + other[3]) / 2 <= box[3])
    )


def _with_its_ends(
    line: Sequence[_CharRecord], whole: range, printed: list[int], others: Sequence[_Box]
) -> range:
    """What a box reads of the printed line *whole* of which it holds *printed*.

    A box is often too narrow for the last letter, full stop or short word of a line
    ("behaviora", "Table" for "Table 4"), or for the first letters of a name. On the left only
    the rest of a word is read: the numbers of the lines stand there. On the right a number
    alone is one of them, or the number of the page, if it is further away than any two words
    in the box. What another text box holds is left there: a word with a hyphen goes on in the
    next column. A word that another box holds as well is read to its end in both.
    """

    def goes_on(k: int, after: int) -> bool:
        in_word = abs(after - k) == 1 and line[k][0].strip()
        return abs(line[after][1] - line[k][1]) <= near and not any(
            _held([line[after]], other) and not (in_word and _held([line[k]], other))
            for other in others
        )

    def is_number_beside(k: int, step: float) -> bool:
        word = "".join(line[j][0] for j in range(k, whole.stop)).split()[0]
        return word.isdecimal() and step > max(gaps, default=math.inf)

    first, last = printed[0], printed[-1]
    letters = [k for k in whole if line[k][0].strip()]
    pairs = [(a, b, line[b][1] - line[a][1]) for a, b in pairwise(letters)]
    steps = [step for a, b, step in pairs if b == a + 1]
    near = _NEXT_LETTER_MAX * statistics.median(steps) if steps else 0.0
    gaps = [step for _, b, step in pairs if b <= last and line[b - 1][0].isspace()]
    for _, k, step in pairs:
        if k > last:
            if not goes_on(last, k) or is_number_beside(k, step):
                break
            last = k
    while first - 1 in whole and line[first][0].strip() and line[first - 1][0].strip():
        if not goes_on(first, first - 1):
            break
        first -= 1
    return range(first, last + 1)


def _lines_of_box(line: list[_CharRecord], box: _Box, others: Sequence[_Box]) -> list[int]:
    """The characters that a box reads of a PDFium line which one of its edges cuts.

    A printed line that the upper or lower edge cuts belongs to the box that holds most of it
    (:func:`_has_the_line`) and is read whole there. The strict query would lose its commas,
    full stops and low letters ("Therafor" for "Therapy for", "F1109" for "F1,109") or its
    capitals ("eerences"). Of the line above the box it would take only those ("g . ." of
    "Fig. 1.", ", , ."). Never expand across a column. The ends of a line can stand a little
    beside the box (:func:`_with_its_ends`).

    PDFium ends a line with the raised mark that opens the next one ("Bulgaria 9", "Kyung Hee
    University"). It stands further left than the character before it, and is judged alone.
    """
    left, bottom, right, top = box
    is_cut = any(not bottom <= y <= top for _, _, y, _ in line)
    own: list[int] = []
    start = 0
    for end in range(1, len(line) + 1):
        if end < len(line) and line[end][1] >= line[end - 1][1] - _LINE_MAX_STEP_BACK:
            continue
        whole = range(start, end)
        start = end
        printed = [k for k in whole if left <= line[k][1] <= right]
        letters = [line[k] for k in printed if line[k][0].strip()]
        heights = [y for _, _, y, _ in letters]
        held = sum(bottom <= y <= top for y in heights)
        if not held:
            continue
        low, high = min(heights), max(heights)
        if high - low <= _LINE_MAX_SPREAD:
            if not is_cut or _has_the_line(letters, held, box, others):
                own.extend(_with_its_ends(line, whole, printed, others))
        # A line that runs up the page: the edge can cut its first or last character.
        elif low >= bottom - _EDGE_LINE_OVERHANG and high <= top + _EDGE_LINE_OVERHANG:
            own.extend(printed)
        else:
            own.extend(k for k in printed if bottom <= line[k][2] <= top)
    return own


def _begins_a_line(line: Sequence[_CharRecord], before: int | None, k: int) -> bool:
    """Does the character *k* of a PDFium line begin a new printed line after *before*?

    PDFium doesn't always see that a new line follows the space at the end of one. The next
    letter stands further left then, and the space can lie outside the box: the words of both
    lines ran together, and so did some words of a line that runs up the page. A hyphen at the
    end of a line (U+0002) already says what becomes of the two parts.
    """
    return (
        before is not None
        and line[before][0] != "\x02"
        and line[k][1] < line[before][1]
        and any(line[j][0].isspace() for j in range(before + 1, k))
    )


def _reconstruct_text_from_records(
    records: list[tuple[str, float, float, bool]],
    left: float,
    bottom: float,
    right: float,
    top: float,
    *,
    complete_lines: bool = False,
    others: Sequence[_Box] = (),
) -> str:
    """Reconstruct region text from precomputed char records via center-containment.

    With the default strict box query, a glyph belongs to the region iff its center falls within
    ``[left, right] x [bottom, top]``. Orphan newlines belonging to excluded
    neighboring lines are swallowed: a line break is only emitted once content
    has already been emitted AND another in-region char follows it, joined as
    ``"\\r\\n"`` (matching ``get_text_bounded``'s line separator).

    With *complete_lines*, as in an extraction, a line that the top or bottom edge runs
    through is read whole or not at all: it belongs to the box that holds most of it. Its ends
    can stand a little beside the box. *others* are the text boxes of the page.
    """
    if complete_lines and not isinstance(records, _IndexedRecords):
        records = _IndexedRecords(records)
    if isinstance(records, _IndexedRecords):
        parts: list[str] = []
        for min_x, max_x, min_y, max_y, run_text, run_items in records._get_line_runs():
            if max_x < left or min_x > right or max_y < bottom or min_y > top:
                continue
            if left <= min_x and max_x <= right and bottom <= min_y and max_y <= top:
                if parts:
                    parts.append("\r\n")
                parts.append(run_text)
                continue
            if complete_lines:
                inside = _lines_of_box(run_items, (left, bottom, right, top), others)
            else:
                inside = [
                    k
                    for k, (_, cx, cy, _) in enumerate(run_items)
                    if left <= cx <= right and bottom <= cy <= top
                ]
            if not inside:
                continue
            if parts:
                parts.append("\r\n")
            for k, before in zip(inside, [None, *inside], strict=False):
                if _begins_a_line(run_items, before, k):
                    parts.append("\r\n")
                parts.append(run_items[k][0])
        return "".join(parts)

    parts = []
    pending_break = False
    for ch, cx, cy, is_newline in records:
        if is_newline:
            if parts:
                pending_break = True
            continue
        if left <= cx <= right and bottom <= cy <= top:
            if pending_break:
                parts.append("\r\n")
                pending_break = False
            parts.append(ch)
    return "".join(parts)


def _text_from_bbox_on_textpage(
    textpage,
    crop_box: tuple[float, float, float, float],
    bbox_normalized: list[float],
    *,
    rotation: int = 0,
    records: list[tuple[str, float, float, bool]] | None = None,
    complete_lines: bool = False,
    others: Sequence[_Box] = (),
) -> str:
    """Extract text inside *bbox_normalized* from an already-open textpage.

    Parameters
    ----------
    textpage :
        An open pypdfium2 ``PdfTextPage`` object.
    crop_box : tuple[float, float, float, float]
        Page CropBox ``(x0, y0, x1, y1)`` in PDF points (see
        :func:`_page_crop_box`).
    bbox_normalized : list[float]
        Bounding box ``[x1, y1, x2, y2]`` in image-space normalised
        coordinates (range 0..1000), y-down, origin top-left.
    records : list[tuple[str, float, float, bool]] | None
        Precomputed per-page char records from :func:`_build_page_char_records`
        (char, center_x, center_y, is_newline). When callers process many
        regions on the same page (see :func:`_fill_page_regions_from_textpage`),
        passing shared records avoids re-walking every page char per region.
        When ``None`` (the single-shot public path via
        :func:`get_native_text_in_bbox`), records are built from *textpage*.

    Returns
    -------
    str
        Extracted text, or ``""`` if no characters fall inside the bbox.
    """
    left, bottom, right, top = _normalized_bbox_to_pdf_points(bbox_normalized, crop_box, rotation)
    if records is None:
        records = _build_page_char_records(textpage)
    return _reconstruct_text_from_records(
        records, left, bottom, right, top, complete_lines=complete_lines, others=others
    )


def get_native_text_in_bbox(
    pdf_bytes: bytes,
    page_idx: int,
    bbox_normalized: list[float],
) -> str:
    """Extract native PDF text whose characters fall inside a normalised bbox.

    Queries the PDF text layer directly via pypdfium2 without rendering the page
    to an image.  When a region is covered by native text this is faster and
    more accurate than sending a rendered crop to the VLM OCR engine.

    Parameters
    ----------
    pdf_bytes : bytes
        Raw PDF file contents.
    page_idx : int
        0-indexed page number.
    bbox_normalized : list[float]
        Bounding box ``[x1, y1, x2, y2]`` in image-space normalised coordinates
        (range 0..1000), y-down, origin top-left.  This matches the coordinate
        system used by PP-DocLayoutV3 bounding-box outputs.

    Returns
    -------
    str
        Concatenated native text whose characters fall inside *bbox_normalized*
        in reading order.  Returns an empty string when: the PDF has no embedded
        text layer, *page_idx* is out of range, or no characters are found
        within the specified bbox.
    """
    import pypdfium2

    with _pdfium_lock:
        doc = pypdfium2.PdfDocument(pdf_bytes)
        try:
            if page_idx < 0 or page_idx >= len(doc):
                return ""
            page = doc[page_idx]
            try:
                crop_box = _page_crop_box(page)
                rotation = _page_rotation(page)
                textpage = open_text_page(page)
                try:
                    if textpage.count_chars() == 0:
                        return ""
                    return _text_from_bbox_on_textpage(
                        textpage, crop_box, bbox_normalized, rotation=rotation
                    )
                finally:
                    textpage.close()
            finally:
                page.close()
        finally:
            doc.close()


# Labels in LABEL_TREATMENT that receive text treatment but are intentionally
# excluded from DEFAULT_ELIGIBLE_LABELS:
#   - figure_title / table_title / chart_title: the layout model often cuts the
#     label off a caption. bibr.ocr.text_layer completes these boxes first and
#     reads them itself (``apply_captions`` for a run with an OCR model).
#   - formula_number: short inline text (typically 1-3 chars) that is better
#     handled by OCR than by the min_chars threshold. Eligible only when
#     OCR_NATIVE_TEXT_FORMULA_NUMBER is on (see FORMULA_NUMBER_LABELS), with
#     its own short-text allowance (1..16 characters).
#   - header / footer: eligible when OCR_NATIVE_TEXT_HEADER_FOOTER is on, the
#     default (see HEADER_FOOTER_LABELS). Their only consumers (detected_headers /
#     detected_footers feeding DOI furniture candidates and front-matter
#     masthead checks) need plain text, which the native layer returns exactly
#     on born-digital PDFs — about half of all OCR calls there. The
#     printable-ratio corruption gate still applies.
DEFAULT_ELIGIBLE_LABELS: frozenset[str] = frozenset(
    {
        "text",
        "content",
        "vertical_text",
        "paragraph_title",
        "doc_title",
        "abstract",
        "reference",
        "reference_content",
        "footnote",
        "vision_footnote",
        "algorithm",
        "seal",
    }
)

# Labels whose text-layer reading also records its inline formatting (italic,
# bold, sub- and superscripts) as the region's ``_styled`` source; see
# :mod:`bibr.ocr.char_styles`.
STYLED_LABELS: frozenset[str] = frozenset(
    {
        "text",
        "content",
        "vertical_text",
        "abstract",
        "doc_title",
        "footnote",
        "vision_footnote",
        "reference",
        "reference_content",
        "figure_title",
        "table_title",
        "chart_title",
    }
)

# Header/footer labels, eligible when the header/footer native-text setting
# is on (the default; see furniture_to_ocr for the regions that stay on OCR).
HEADER_FOOTER_LABELS: frozenset[str] = frozenset({"header", "footer"})


# Equation numbers, eligible only when the formula-number native-text setting
# is on (off by default, so default output is unchanged).
FORMULA_NUMBER_LABELS: frozenset[str] = frozenset({"formula_number"})


def resolve_eligible_labels(
    include_header_footer: bool, include_formula_number: bool = False
) -> frozenset[str]:
    """Eligible native-text labels for the header/footer and formula-number settings.

    Takes plain bools (not Settings) to keep this module free of the
    config import cycle; callers pass
    ``settings.ocr.native_text_header_footer`` and
    ``settings.ocr.native_text_formula_number``.
    """
    labels = DEFAULT_ELIGIBLE_LABELS
    if include_header_footer:
        labels = labels | HEADER_FOOTER_LABELS
    if include_formula_number:
        labels = labels | FORMULA_NUMBER_LABELS
    return labels


# Short running heads ("Cell Biology", "Benartzi et al.") are shorter than
# the body min_chars: "header"/"footer" share the short-text allowance, but
# only take effect when the header/footer setting makes them eligible —
# otherwise they are skipped as ineligible before this check.
_SHORT_NATIVE_TEXT_LABELS: frozenset[str] = frozenset(
    {"doc_title", "paragraph_title", "header", "footer"}
)
_SHORT_NATIVE_TEXT_MIN_CHARS = 3
# Equation numbers ("1", "(3)", "(2.14a)") have their own allowance: one
# character is enough, and anything longer than _FORMULA_NUMBER_MAX_CHARS means
# the box caught part of the formula, so that region goes to OCR instead.
_FORMULA_NUMBER_MIN_CHARS = 1
_FORMULA_NUMBER_MAX_CHARS = 16
# Text-layer equation numbers must also look like one once whitespace is
# removed: an optional bracket, up to four letters (a section or appendix
# prefix, a roman numeral), digits with up to two dotted or dashed parts, an
# optional letter suffix and an optional closing bracket, with a digit
# somewhere or, without one, a roman numeral of i, v and x between the
# brackets ("(ii)", "(ix)", "(XII)"), the numerals equation numbering uses.
# Anything else, such as brackets from a symbol font ("ð1Þ" for "(1)"), a
# formula glyph the box caught ("g (3)"), a bare letter ("(a)", also "(c)" and
# "(d)", which are roman digits too) or a word ("(mid)"), goes to OCR.
_FORMULA_NUMBER_RE = re.compile(
    r"[(\[]?[A-Za-z]{0,4}[.\-]?\d{0,3}(?:[.\-\u2013]\d{1,3}){0,2}[a-z]?[)\]]?"
)
_ROMAN_NUMERAL_RE = re.compile(
    r"(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})|(?=[IVX])X{0,3}(?:IX|IV|V?I{0,3})"
)

_HEADING_LABELS = frozenset({"doc_title", "paragraph_title"})
# The parser takes a line of text for a heading where its words say so ("Study 2").
_LINE_LABELS = frozenset({"text", "content"})
# Now and then such a box is a line of the text, too (see bibr.structure.margin_lines).
_MARGIN_LABELS = frozenset({"header", "footer"})
_LINE_MAX_HEIGHT = 36.0  # PDF points: two lines
_COLUMN_LABELS = _LINE_LABELS | {"abstract", "reference", "reference_content"}
# In PDF points: two lines are not lower than this, and sizes closer than this are one.
_TWO_LINES_MIN_HEIGHT = 15.0
_SAME_TYPE_SIZE = 0.35
_FONT_SAMPLE_SIZE = 15
_FONT_BBOX_TOLERANCE = 5.0  # PDF points
# Line breaks, space and tab carry no glyph metrics to sample.
_UNSAMPLED_CODES = frozenset(map(ord, "\n\r \t"))

# PDF font-descriptor "Italic" flag (spec Table 121: bit position 7 → 1 << 6).
# pypdfium2's ``FPDFText_GetFontInfo`` returns these descriptor flags. Note that
# the standard-14 fonts (Helvetica-Oblique, Times-Italic, ...) carry no embedded
# descriptor, so pdfium leaves this bit clear for them — hence italic detection
# ALSO falls back to the font name (see ``_font_name_looks_italic``).
_FONT_FLAG_ITALIC = 0x40


def _char_font_info(textpage, idx: int) -> tuple[str, int]:
    """Return ``(font_name, descriptor_flags)`` for the character at *idx*.

    Wraps ``FPDFText_GetFontInfo``; returns ``("", 0)`` when the font name
    cannot be read.
    """
    import pypdfium2 as pdfium

    flags = ctypes.c_int(0)
    buf = ctypes.create_string_buffer(256)
    n = pdfium.raw.FPDFText_GetFontInfo(textpage.raw, idx, buf, 256, ctypes.byref(flags))
    if n <= 0:
        return "", flags.value
    name = buf.raw[:n].split(b"\x00", 1)[0].decode("utf-8", "replace")
    return name, flags.value


def _font_name_looks_italic(font_name: str) -> bool:
    """True when a font name signals an italic/oblique style.

    Covers the standard-14 fonts (Helvetica-Oblique, Times-Italic) and the
    common ``...-It`` / ``...ItalicMT`` embedded-font naming conventions where
    the descriptor Italic flag is unreliable.
    """
    lowered = font_name.lower()
    return "italic" in lowered or "oblique" in lowered


def _char_is_italic(textpage, idx: int) -> bool:
    """Whether the character at *idx* is rendered italic/oblique.

    Uses the descriptor Italic flag when present (embedded fonts) and falls
    back to the font name (standard-14 obliques leave the flag clear).
    """
    name, flags = _char_font_info(textpage, idx)
    return bool(flags & _FONT_FLAG_ITALIC) or _font_name_looks_italic(name)


_DEFAULT_CHAR_IS_ITALIC = _char_is_italic


def _sample_font_metadata_in_bbox(
    textpage,
    n_chars: int,
    left: float,
    bottom: float,
    right: float,
    top: float,
    *,
    codes: list[int] | None = None,
    boxes: list[tuple[float, float, float, float] | None] | None = None,
    font_obj_cache: dict[int, tuple[int, bool]] | None = None,
    font_buf=None,
    flags_c=None,
    flags_ref=None,
) -> tuple[float | None, int | None, bool | None]:
    """Sample character font metrics within a PDF-coordinate bbox.

    Returns ``(median_charbox_height, dominant_font_weight, is_italic)`` or
    ``(None, None, None)`` when no characters are found. ``is_italic`` is a
    majority vote over the sampled characters.
    """
    import pypdfium2 as pdfium

    from bibr.ocr.char_styles import text_obj_addr_fn

    raw = pdfium.raw
    tp_raw = textpage.raw
    tol = _FONT_BBOX_TOLERANCE
    start_idx = raw.FPDFText_GetCharIndexAtPos(
        tp_raw,
        (left + right) / 2,
        (top + bottom) / 2,
        (right - left) / 2 + tol,
        (top - bottom) / 2 + tol,
    )
    if start_idx < 0:
        return None, None, None

    char_heights: list[float] = []
    char_weights: list[int] = []
    char_italics: list[bool] = []

    if codes is not None and len(codes) != n_chars:
        codes = None
    if boxes is not None and len(boxes) != n_chars:
        boxes = None
    is_real_tp = (
        isinstance(textpage, pdfium.PdfTextPage) and _char_is_italic is _DEFAULT_CHAR_IS_ITALIC
    )
    get_unicode = raw.FPDFText_GetUnicode
    get_weight = raw.FPDFText_GetFontWeight
    get_font_info = raw.FPDFText_GetFontInfo
    get_obj_addr = (
        text_obj_addr_fn(getattr(raw, "FPDFText_GetTextObject", None)) if is_real_tp else None
    )
    if font_buf is None:
        font_buf = ctypes.create_string_buffer(256)
    if flags_c is None:
        flags_c = ctypes.c_int(0)
        flags_ref = ctypes.byref(flags_c)
    if font_obj_cache is None:
        font_obj_cache = {}
    unsampled = _UNSAMPLED_CODES
    italic_flag = _FONT_FLAG_ITALIC

    scan_start = max(0, start_idx - 10)
    scan_end = min(n_chars, start_idx + 40)
    for i in range(scan_start, scan_end):
        # Compared as a code: past U+10FFFF (a broken ToUnicode map) chr() raises.
        code = codes[i] if codes is not None else get_unicode(tp_raw, i)
        if code in unsampled:
            continue
        if boxes is not None:
            box = boxes[i]
            if box is None:
                continue
            cl, cb, cr, ct = box
        else:
            try:
                cl, cb, cr, ct = textpage.get_charbox(i)
            except Exception:  # noqa: S112, BLE001 - pdfium per-char failures are noisy and benign here
                continue
        if cl < left - tol or cr > right + tol or cb < bottom - tol or ct > top + tol:
            continue
        char_h = abs(ct - cb)
        if char_h > 0:
            char_heights.append(char_h)
        if is_real_tp:
            addr = get_obj_addr(tp_raw, i) if get_obj_addr is not None else 0
            cached = font_obj_cache.get(addr) if addr else None
            if cached is not None:
                weight, is_it = cached
            else:
                weight = get_weight(tp_raw, i)
                flags_c.value = 0
                n_bytes = get_font_info(tp_raw, i, font_buf, 256, flags_ref)
                if flags_c.value & italic_flag:
                    is_it = True
                elif n_bytes > 0:
                    fname = font_buf.raw[:n_bytes].split(b"\x00", 1)[0].decode("utf-8", "replace")
                    is_it = _font_name_looks_italic(fname)
                else:
                    is_it = False
                if addr:
                    font_obj_cache[addr] = (weight, is_it)
        else:
            weight = get_weight(tp_raw, i)
            is_it = _char_is_italic(textpage, i)
        if weight > 0:
            char_weights.append(weight)
        char_italics.append(is_it)
        if len(char_heights) >= _FONT_SAMPLE_SIZE:
            break

    if not char_heights:
        return None, None, None

    from statistics import median

    med_h = median(char_heights)

    from collections import Counter

    dominant_weight: int | None = None
    if char_weights:
        dominant_weight = Counter(char_weights).most_common(1)[0][0]

    is_italic: bool | None = None
    if char_italics:
        # Majority vote: italic when at least half the sampled glyphs are italic.
        is_italic = sum(char_italics) * 2 >= len(char_italics)

    return med_h, dominant_weight, is_italic


def _attach_page_dimensions(page, regions: list[dict]) -> None:
    """Attach ``_page_w`` / ``_page_h`` (PDF points) to every region.

    Page geometry is a property of the page, not a character measurement, so it
    is available with or without a text layer and is attached before any
    char-sampling gate.
    """
    page_w, page_h = page.get_size()
    for region in regions:
        region["_page_w"] = round(float(page_w), 2)
        region["_page_h"] = round(float(page_h), 2)


def _attach_bbox_pdf_pts(
    crop_box: tuple[float, float, float, float],
    regions: list[dict],
    rotation: int = 0,
) -> None:
    """Attach ``_bbox_pdf_pts`` (PDF points) to every region.

    Converts each region's ``bbox_2d`` from PP-DocLayoutV3 image space
    (0..1000, y-down, top-left origin, relative to the rendered CropBox) into
    PDF points via :func:`_normalized_bbox_to_pdf_points`. The result lives in
    the page's native text-coordinate space and follows that convention:
    **PDF points (1/72 inch), bottom-left origin, y-up**, as ``(x1, y1, x2,
    y2)`` with ``x1 <= x2`` and ``y1 <= y2``. This matches the ``_page_w`` /
    ``_page_h`` frame (see :func:`_attach_page_dimensions`), so region geometry
    can be checked for page containment against them.

    This is a SEPARATE field from ``bbox_2d``: internal consumers (region
    cropping, containment dedup, caption matching) stay tuned to the 0..1000
    image space, so ``bbox_2d`` is left untouched. Regions without a
    ``bbox_2d`` get ``None``. Like page geometry, this is a coordinate
    transform of the layout bbox, so it is attached with or without a text
    layer (scanned pages that fall back to OCR still carry it).
    """
    for region in regions:
        bbox = region.get("bbox_2d")
        if not bbox:
            region["_bbox_pdf_pts"] = None
            continue
        left, bottom, right, top = _normalized_bbox_to_pdf_points(bbox, crop_box, rotation)
        # Crop-relative, matching the ``_page_w`` / ``_page_h`` frame this
        # docstring promises: ``page.get_size()`` returns the CropBox extent,
        # so leaving the crop origin in broke the ``0 <= x1 <= x2 <= page_w``
        # invariant on any page whose CropBox does not start at (0, 0).
        cx0, cy0, _cx1, _cy1 = crop_box
        region["_bbox_pdf_pts"] = [
            round(left - cx0, 2),
            round(bottom - cy0, 2),
            round(right - cx0, 2),
            round(top - cy0, 2),
        ]


def _char_boxes(textpage, n_chars: int) -> list[tuple[float, float, float, float] | None]:
    """The tight box of every char of a page; None where pdfium has none."""
    boxes: list[tuple[float, float, float, float] | None] = []
    for index in range(n_chars):
        try:
            boxes.append(textpage.get_charbox(index))
        except Exception:  # noqa: BLE001 - as in _sample_font_metadata_in_bbox
            boxes.append(None)
    return boxes


def _in_another_type(above: HeadingLine, below: HeadingLine) -> bool:
    """Whether two lines differ in size, weight or slant, or in capitals."""
    size, weight, upright = above.type
    other_size, other_weight, other_upright = below.type
    return (
        abs(size - other_size) > _SAME_TYPE_SIZE
        or weight != other_weight
        or upright != other_upright
        or above.text.isupper() != below.text.isupper()
    )


def _is_a_level_below(above: HeadingLine, below: HeadingLine) -> bool:
    """Whether the lower line is clearly smaller, as a subsection is, and no text ("None.")."""
    size, smaller = above.type[0], below.type[0]
    return 0.7 * size <= smaller <= 0.9 * size and not below.text.endswith(".")


def _part_stacked_headings(
    textpage,
    crop_box: tuple[float, float, float, float],
    n_chars: int,
    regions: list[dict],
    page_cache: PageTextCache,
) -> None:
    """Part a box that holds two headings: "Methods" and, right below it, "Study site".

    Layout can take the name of a part and its first subsection for one heading
    of two lines. They are two where the first lines hold the name and nothing
    else, and the next one is set in another type. Below other headings, the next
    line has to be clearly smaller. Changes *regions* in place, before their text
    is read. For a page that is not turned.
    """
    from bibr.ocr.char_styles import heading_lines
    from bibr.structure.section_tree import is_part_heading

    boxes = page_cache.get("boxes")
    for region in list(regions):
        bbox = region.get("bbox_2d")
        if region.get("label") != "paragraph_title" or not bbox:
            continue
        box = _normalized_bbox_to_pdf_points(bbox, crop_box)
        if box[3] - box[1] < _TWO_LINES_MIN_HEIGHT:
            continue
        if boxes is None or len(boxes) != n_chars:
            boxes = _char_boxes(textpage, n_chars)
        lines = heading_lines(textpage, box, boxes)
        for count in range(1, len(lines)):
            above, below = lines[count - 1], lines[count]
            # Wiley prints a bar behind the number: "2 | METHODS".
            name = " ".join(line.text for line in lines[:count]).replace("|", " ")
            if (below.text[0].isupper() or below.text[0].isdigit()) and (
                _is_a_level_below(above, below)
                or (is_part_heading(" ".join(name.split())) and _in_another_type(above, below))
            ):
                x0, y0, x1, y1 = bbox[:4]
                between = (box[0], box[1], box[2], (above.bottom + below.top) / 2)
                middle = _pdf_points_to_normalized_bbox(between, crop_box)[1]
                second = (x0, middle, x1, y1)
                region["bbox_2d"] = [x0, y0, x1, middle]
                # The layout can have the second heading in a box of its own, too,
                # if not always all of its lines.
                if not any(
                    other is not region
                    and other.get("label") == "paragraph_title"
                    and (own := other.get("bbox_2d"))
                    and _overlap_share(own, second) >= 0.5
                    and min(own[3], y1) - max(own[1], middle) >= 0.6 * (y1 - middle)
                    for other in regions
                ):
                    place = next(k for k, other in enumerate(regions) if other is region)
                    regions.insert(place + 1, {**region, "bbox_2d": list(second)})
                break


def _sample_page_font_metadata(
    textpage,
    crop_box: tuple[float, float, float, float],
    n_chars: int,
    regions: list[dict],
    rotation: int = 0,
    *,
    page_cache: PageTextCache | None = None,
    scanned: bool = False,
) -> None:
    """Attach per-region font metadata sampled from an already-open textpage.

    Sets ``_font_size`` / ``_font_weight`` / ``_font_bold`` / ``_is_italic`` on
    regions with a ``bbox_2d`` and at least one measurable character, and on
    headings and single lines ``_print_style``, the type they are set in and
    whether they are centred. ``_first_lines`` is the same for the first lines of a
    text that are bold or in italics, unlike the next one, with the height at which
    they end. Operates on a caller-provided (lock-held) textpage; does not open or
    lock anything.
    """
    from bibr.ocr.char_styles import dominant_type, first_lines, is_centred

    codes = page_cache.get("codes") if page_cache is not None else None
    boxes = page_cache.get("boxes") if page_cache is not None else None
    char_styles = page_cache.get("char_styles") if page_cache is not None else None
    font_obj_cache: dict[int, tuple[int, bool]] = {}
    font_buf = ctypes.create_string_buffer(256)
    flags_c = ctypes.c_int(0)
    flags_ref = ctypes.byref(flags_c)
    types: dict[int, tuple[float, int, bool]] = {}
    texts: list[tuple[float, float, float, float]] | None = None
    for region in regions:
        bbox = region.get("bbox_2d")
        if not bbox:
            continue
        left, bottom, right, top = _normalized_bbox_to_pdf_points(bbox, crop_box, rotation)
        label = region.get("label")
        if not scanned and (
            label in _HEADING_LABELS
            or (label in _LINE_LABELS | _MARGIN_LABELS and top - bottom <= _LINE_MAX_HEIGHT)
        ):
            if boxes is None or len(boxes) != n_chars:
                boxes = _char_boxes(textpage, n_chars)
            box = (left, bottom, right, top)
            style = dominant_type(textpage, box, boxes, cache=types)
            if style is not None:
                if texts is None:
                    texts = [
                        _normalized_bbox_to_pdf_points(other["bbox_2d"], crop_box, rotation)
                        for other in regions
                        if other.get("label") in _COLUMN_LABELS and other.get("bbox_2d")
                    ]
                # The lines of a turned page do not run from left to right.
                centred = not rotation and is_centred(textpage, box, boxes, texts, style[0])
                region["_print_style"] = (*style, centred)
        if char_styles and label in _LINE_LABELS and not (scanned or rotation):
            if boxes is None or len(boxes) != n_chars:
                boxes = _char_boxes(textpage, n_chars)
            first = first_lines(textpage, (left, bottom, right, top), boxes, char_styles)
            if first is not None:
                style, end = first
                above, below = (left, end, right, top), (left, bottom, right, end)
                region["_first_lines"] = (
                    *style,
                    is_centred(textpage, above, boxes, [below], style[0]),
                    _pdf_points_to_normalized_bbox(below, crop_box)[1],
                )
        med_h, weight, is_italic = _sample_font_metadata_in_bbox(
            textpage,
            n_chars,
            left,
            bottom,
            right,
            top,
            codes=codes,
            boxes=boxes,
            font_obj_cache=font_obj_cache,
            font_buf=font_buf,
            flags_c=flags_c,
            flags_ref=flags_ref,
        )
        if med_h is not None:
            region["_font_size"] = round(med_h, 2)
        if weight is not None:
            region["_font_weight"] = weight
            region["_font_bold"] = weight >= 700
        if is_italic is not None:
            region["_is_italic"] = is_italic


# Text-layer headers and footers go to OCR where the text layer is known to
# miss or garble them:
# - right-to-left scripts (Arabic, Hebrew): pdfium hands the glyphs over in
#   visual order, so an Arabic journal's running heads read "(14)" as
#   ")41(" and "2024" as "1 202", with the words scrambled;
# - a first-page masthead drawn partly as an image: a header or footer box on
#   the first page that images cover by at least _MASTHEAD_MAX_IMAGE_COVERAGE,
#   or whose native glyphs span less than _MASTHEAD_MIN_GLYPH_COVERAGE of its
#   height. On the 390 dev exports (2026-10-26) that sends 11 of the 690
#   fillable first-page header/footer boxes to OCR, a Brazilian journal's
#   raster "DOI: ..." line among them. The check runs on the PDF's first page
#   only: behind a repository or download cover (HAL, ResearchGate,
#   Taylor & Francis) the article's own first page is a later one, but bibr
#   tells a cover page only from the parsed front matter
#   (bibr.extract.front_matter._without_cover_pages), after this fill;
# - a page whose text is mostly invisible (render mode 3/7), an OCR layer the
#   scan check did not accept: its furniture stays with OCR like a scan's;
# - a page images cover as a scan does (_coverage_qualifies) whose text is
#   visible: a scanning service's OCR layer drawn in a filling mode, so the
#   scan check keeps it as text. Its running heads read worse than our OCR
#   (a scanned paper from the evaluation set: "althof ef af.i" for
#   "Althof et al.:", a scanned Lancet paper: "1025" for the whole Lancet
#   running head), so they go to OCR; body text keeps its route. On the 392
#   dev PDFs (2026-10-26) only that journal's first page and one other paper
#   qualify; on the 80 scans of the evaluation set, 7 PDFs.
# A box that cuts a printed line is filled but marked (_box_cuts_a_line).
# The OCR cache keeps the regions after the fill, so the routing has a version
# in its key (bibr.pipeline.ocr_cache): bump FURNITURE_ROUTE_RULE with any
# change to which header and footer boxes the text layer fills or marks.
FURNITURE_ROUTE_RULE = "furniture_route/1"
_MASTHEAD_MAX_IMAGE_COVERAGE = 0.5
_MASTHEAD_MIN_GLYPH_COVERAGE = 0.2
_RTL_BIDI_CLASSES = frozenset({"R", "AL"})


def _has_rtl(text: str) -> bool:
    return any(unicodedata.bidirectional(ch) in _RTL_BIDI_CLASSES for ch in text)


def _covered_length(spans: list[tuple[float, float]]) -> float:
    """Total length of the union of the 1-D *spans*."""
    if not spans:
        return 0.0
    ordered = iter(sorted(spans))
    run_start, run_end = next(ordered)
    total = 0.0
    for start, end in ordered:
        if start > run_end:
            total += run_end - run_start
            run_start, run_end = start, end
        elif end > run_end:
            run_end = end
    return total + (run_end - run_start)


def _masthead_needs_ocr(
    textpage,
    box_pts: tuple[float, float, float, float],
    image_boxes: list[_Box],
    *,
    boxes: list[tuple[float, float, float, float] | None] | None = None,
) -> bool:
    """Whether a first-page header/footer box is partly raster (see the rule above)."""
    left, bottom, right, top = box_pts
    area = (right - left) * (top - bottom)
    if area <= 0:
        return False
    clipped = [
        (max(left, x0), max(bottom, y0), min(right, x1), min(top, y1))
        for x0, y0, x1, y1 in image_boxes
    ]
    clipped = [box for box in clipped if box[2] > box[0] and box[3] > box[1]]
    if clipped and _union_area(clipped) >= _MASTHEAD_MAX_IMAGE_COVERAGE * area:
        return True
    spans = []
    n_chars = len(boxes) if (textpage is None and boxes is not None) else textpage.count_chars()
    if boxes is not None and len(boxes) != n_chars:
        boxes = None
    for index in range(n_chars):
        if boxes is not None:
            box = boxes[index]
            if box is None:
                continue
            char_left, char_bottom, char_right, char_top = box
        else:
            char_left, char_bottom, char_right, char_top = textpage.get_charbox(index)
        centre_x, centre_y = (char_left + char_right) / 2, (char_bottom + char_top) / 2
        if char_top > char_bottom and left <= centre_x <= right and bottom <= centre_y <= top:
            spans.append((max(bottom, char_bottom), min(top, char_top)))
    return _covered_length(spans) < _MASTHEAD_MIN_GLYPH_COVERAGE * (top - bottom)


# A text-layer header or footer whose box cuts a printed line: the glyph
# after the box's last glyph on a line continues the word in another text box
# (within _EDGE_CUT_MAX_GAP of the glyph height), or a glyph line straddles the
# bottom edge with its centres outside. The region text then ends mid-token,
# and a DOI there is a truncated reading ("...311603" for "...31160397"); the
# region is marked ``_native_text_edge_cut`` so identity never lets such a DOI
# outrank the full one (bibr.extract.doi_identity).
_EDGE_CUT_MAX_GAP = 0.5


def _char_geometry(
    textpage,
    *,
    codes: list[int] | None = None,
    boxes: list[tuple[float, float, float, float] | None] | None = None,
) -> list[tuple[float, float, float, float, bool]]:
    """``(left, bottom, right, top, blank)`` of every char of *textpage*."""
    if textpage is None and codes is not None and boxes is not None:
        n_chars = min(len(codes), len(boxes))
        get_unicode = None
        tp_raw = None
    else:
        import pypdfium2.raw as pdfium_c

        n_chars = textpage.count_chars()
        if codes is not None and len(codes) != n_chars:
            codes = None
        if boxes is not None and len(boxes) != n_chars:
            boxes = None
        get_unicode = pdfium_c.FPDFText_GetUnicode
        tp_raw = textpage.raw
    uncounted = _UNCOUNTED_CHAR_CODES
    ascii_ws = _ASCII_WHITESPACE_CODES
    out: list[tuple[float, float, float, float, bool]] = []
    append = out.append
    for index in range(n_chars):
        if boxes is not None:
            box = boxes[index]
            if box is None:
                left = bottom = right = top = 0.0
            else:
                left, bottom, right, top = box
        else:
            left, bottom, right, top = textpage.get_charbox(index)
        if codes is not None:
            code = codes[index]
        else:
            assert get_unicode is not None  # noqa: S101
            code = get_unicode(tp_raw, index)
        if code < 128:
            blank = code in ascii_ws or code in uncounted
        else:
            blank = code in uncounted or (
                code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF and chr(code).isspace()
            )
        append((left, bottom, right, top, blank or top <= bottom))
    return out


def _box_cuts_a_line(
    chars: list[tuple[float, float, float, float, bool]], box: _Box, others: Sequence[_Box]
) -> bool:
    """Whether *box* cuts a printed line at its right or bottom edge (see above).

    *others* are the text boxes of the page."""
    left, bottom, right, top = box
    previous_inside = None
    for char_left, char_bottom, char_right, char_top, blank in chars:
        if blank:
            previous_inside = None
            continue
        centre_x, centre_y = (char_left + char_right) / 2, (char_bottom + char_top) / 2
        inside = left <= centre_x <= right and bottom <= centre_y <= top
        if not inside and previous_inside is not None and centre_x > right:
            p_left, p_bottom, p_right, p_top = previous_inside
            height = p_top - p_bottom
            if (
                abs(centre_y - (p_bottom + p_top) / 2) <= 0.5 * height
                and char_left - p_right <= _EDGE_CUT_MAX_GAP * height
                and any(_held([("", centre_x, centre_y, False)], other) for other in others)
            ):
                return True
        if (
            not inside
            and centre_y < bottom < char_top
            and left <= centre_x <= right
            and char_top - bottom >= 0.3 * (char_top - char_bottom)
        ):
            return True
        previous_inside = (char_left, char_bottom, char_right, char_top) if inside else None
    return False


def _page_image_boxes(page) -> list[_Box]:
    import pypdfium2.raw as pdfium_c

    boxes: list[_Box] = []
    top_level = (
        pdfium_c.FPDFPage_GetObject(page.raw, index)
        for index in range(pdfium_c.FPDFPage_CountObjects(page.raw))
    )
    _collect_image_boxes(pdfium_c, top_level, None, 0, boxes)
    return boxes


def _looks_like_equation_number(compact: str) -> bool:
    """Whether whitespace-free *compact* reads as an equation number (see _FORMULA_NUMBER_RE)."""
    if not _FORMULA_NUMBER_RE.fullmatch(compact):
        return False
    return any(ch.isdigit() for ch in compact) or bool(
        _ROMAN_NUMERAL_RE.fullmatch(compact.strip("()[]"))
    )


def _prepare_page_fill_cache(
    page,
    textpage,
    crop_box: tuple[float, float, float, float],
    regions: list[dict],
    *,
    eligible_labels: frozenset[str],
    page_idx: int,
    page_cache: PageTextCache,
    records: list[tuple[str, float, float, bool]] | None = None,
    include_page_furniture: bool = True,
    include_styles: bool = True,
) -> list[tuple[str, float, float, bool]]:
    """Capture all PDFium-backed data needed by :func:`_fill_page_regions_from_textpage`.

    Must run under ``pdfium_lock``. Once populated, calling
    ``_fill_page_regions_from_textpage(None, ..., records=records, page=None,
    page_cache=page_cache)`` executes 100% pure-Python work outside the lock.
    """
    if records is None or "codes" not in page_cache or "boxes" not in page_cache:
        raw_records: PageTextCache = {}
        built = _build_page_char_records(
            textpage,
            raw_out=raw_records,
            has_legacy_math_font=page_cache.get("has_legacy_math_font"),
        )
        if records is None:
            records = built
        if "codes" in raw_records:
            page_cache.setdefault("codes", raw_records["codes"])
            page_cache.setdefault("boxes", raw_records["boxes"])

    active_labels = {
        region.get("label")
        for region in regions
        if region.get("bbox_2d") and region.get("label") in eligible_labels
    }
    if active_labels & HEADER_FOOTER_LABELS:
        try:
            _cached_invisible_share(page, textpage, page_cache)
        except Exception:  # noqa: BLE001 - without the rule the page reads as visible
            page_cache["invisible_share"] = None
        if include_page_furniture and page is not None:
            try:
                _cached_image_coverage(page, crop_box, page_cache)
            except Exception:  # noqa: BLE001 - without the rule the page reads as born-digital
                page_cache["image_coverage"] = 0.0
            if page_idx == 0 and "image_boxes" not in page_cache:
                page_cache["image_boxes"] = _page_image_boxes(page)
    if include_styles and (active_labels & STYLED_LABELS) and "char_styles" not in page_cache:
        if not records:
            page_cache["char_styles"] = {}
        else:
            page_cache["char_styles"] = page_char_styles(
                textpage,
                codes=page_cache.get("codes"),
                boxes=page_cache.get("boxes"),
                parent_scales=page_cache.get("text_parent_scales"),
            )
    return records


# The layout boxes that are not read as lines of text.
_NOT_TEXT_LABELS = frozenset({"image", "chart", "table", "header_image", "footer_image"})


def text_boxes(regions: Sequence[dict], crop_box: _Box, rotation: int) -> list[_Box]:
    """The boxes of a page's text regions in PDF points."""
    return [
        _normalized_bbox_to_pdf_points(region["bbox_2d"], crop_box, rotation)
        for region in regions
        if region.get("bbox_2d") and region.get("label") not in _NOT_TEXT_LABELS
    ]


def _fill_page_regions_from_textpage(
    textpage,
    crop_box: tuple[float, float, float, float],
    regions: list[dict],
    *,
    min_chars: int,
    eligible_labels: frozenset[str],
    min_printable_ratio: float,
    page_idx: int,
    rotation: int = 0,
    records: list[tuple[str, float, float, bool]] | None = None,
    page=None,
    page_cache: PageTextCache | None = None,
    links=None,
    document_words: Mapping[str, int] | None = None,
) -> None:
    """Pre-fill eligible regions' ``content`` from an already-open textpage.

    Operates on a caller-provided (lock-held) textpage; does not open or lock
    anything. See :func:`fill_regions_from_native_text` for eligibility rules.
    Header and footer regions also pass the furniture routing above; its
    first-page masthead check needs the *page* (without one it is skipped).

    Per-page char records (center coordinates for center-containment) are
    computed ONCE and reused across every region on the page, avoiding
    O(regions × chars) pdfium calls. A caller that already built them from
    *textpage* (the document layer does) passes them as *records*.
    *document_words* are the words of all pages, to settle line-end hyphens by
    (:func:`~bibr.input.consolidate_text.count_printed_words`).
    """
    cache: PageTextCache = {} if page_cache is None else page_cache
    if records is None:
        raw_records: PageTextCache = {}
        records = _build_page_char_records(
            textpage,
            raw_out=raw_records,
            has_legacy_math_font=cache.get("has_legacy_math_font"),
        )
        if "codes" in raw_records:
            cache.setdefault("codes", raw_records["codes"])
            cache.setdefault("boxes", raw_records["boxes"])
    chars = None

    def furniture_to_ocr(region: dict, text: str) -> bool:
        if _has_rtl(text):
            return True
        try:
            share = _cached_invisible_share(page, textpage, cache)
        except Exception:  # noqa: BLE001 - without the rule the page reads as visible
            share = cache["invisible_share"] = None
        if _share_qualifies(share):
            return True
        if page is None and "image_coverage" not in cache:
            return False
        try:
            coverage = _cached_image_coverage(page, crop_box, cache)
        except Exception:  # noqa: BLE001 - without the rule the page reads as born-digital
            coverage = cache["image_coverage"] = 0.0
        if _coverage_qualifies(coverage):
            return True
        if page_idx != 0:
            return False
        if "image_boxes" not in cache:
            if page is None:
                return False
            cache["image_boxes"] = _page_image_boxes(page)
        box_pts = _normalized_bbox_to_pdf_points(region["bbox_2d"], crop_box, rotation)
        return _masthead_needs_ocr(
            textpage, box_pts, cache["image_boxes"], boxes=cache.get("boxes")
        )

    boxes = text_boxes(regions, crop_box, rotation)
    for region in regions:
        label = region.get("label")
        if label not in eligible_labels:
            continue
        bbox = region.get("bbox_2d")
        if not bbox:
            continue
        native_text = _text_from_bbox_on_textpage(
            textpage,
            crop_box,
            bbox,
            rotation=rotation,
            records=records,
            complete_lines=True,
            others=boxes,
        )
        if not native_text:
            continue
        if "\x02" in native_text or "\u00ad" in native_text:
            native_text = _resolve_region_hyphens(
                native_text, label, records, links, document_words
            )
        if label in _CITATION_CRITICAL_NATIVE_LABELS and _PRIVATE_USE_RE.search(native_text):
            region["_native_text_candidate"] = native_text
            region["_native_text_rejection_reason"] = _PRIVATE_USE_REJECTION_REASON
            # The gate that set the text layer aside, for page triage
            # (bibr.scan.page_kind); layout-dict only, never exported.
            region["_native_gate"] = "private_use"
            logger.debug(
                "Native text contained a private-use character (page %d), "
                "falling back to OCR for this region",
                page_idx,
            )
            continue
        effective_min_chars = min_chars
        if label in _SHORT_NATIVE_TEXT_LABELS:
            effective_min_chars = min(min_chars, _SHORT_NATIVE_TEXT_MIN_CHARS)
        elif label in FORMULA_NUMBER_LABELS:
            effective_min_chars = min(min_chars, _FORMULA_NUMBER_MIN_CHARS)
            if len(native_text.strip()) > _FORMULA_NUMBER_MAX_CHARS:
                continue
            compact = "".join(native_text.split())
            if not _looks_like_equation_number(compact):
                continue
            native_text = compact
        if label in HEADER_FOOTER_LABELS and furniture_to_ocr(region, native_text):
            logger.debug("Text-layer %s on page %d left to OCR", label, page_idx)
            continue
        edge_cut = False
        if label in HEADER_FOOTER_LABELS:
            if chars is None:
                chars = _char_geometry(textpage, codes=cache.get("codes"), boxes=cache.get("boxes"))
            edge_cut = _box_cuts_a_line(
                chars, _normalized_bbox_to_pdf_points(bbox, crop_box, rotation), boxes
            )
        if len(native_text.strip()) < effective_min_chars:
            continue
        if not _is_native_text_usable(native_text, min_printable_ratio):
            region["_native_gate"] = "usability"
            logger.debug(
                "Native text failed corruption gate (page %d), falling back to OCR for this region",
                page_idx,
            )
            continue
        region.pop("_native_text_candidate", None)
        region.pop("_native_text_rejection_reason", None)
        region.pop("_native_gate", None)
        region["content"] = native_text
        region["_native_text_used"] = True
        region.pop("_styled", None)
        if label in STYLED_LABELS:
            if "char_styles" not in cache:
                cache["char_styles"] = page_char_styles(
                    textpage,
                    codes=cache.get("codes"),
                    boxes=cache.get("boxes"),
                    parent_scales=cache.get("text_parent_scales"),
                )
            styled = styled_text_in_box(
                records,
                cache["char_styles"],
                *_normalized_bbox_to_pdf_points(bbox, crop_box, rotation),
                others=boxes,
            )
            if styled is not None:
                region["_styled"] = styled
        if edge_cut:
            region["_native_text_edge_cut"] = True


def fill_font_metadata(
    pdf_bytes: bytes,
    pages_regions: list[list[dict]],
) -> list[list[dict]]:
    """Extract font metadata for layout-detected regions.

    Samples characters within each region's bbox via pypdfium2 and attaches:

    - ``_font_size``: median charbox height in PDF points (reliable even when
      the PDF encodes font_size as 1.0 with transform matrices).
    - ``_font_weight``: dominant font weight (400 = regular, 700+ = bold).
    - ``_font_bold``: ``True`` when weight >= 700.
    - ``_is_italic``: majority-vote italic/oblique flag (descriptor Italic bit,
      falling back to the font name for standard-14 obliques).
    - ``_page_w`` / ``_page_h``: page dimensions in PDF points. These are a
      page property, not a character measurement, so they are attached to every
      region — including regions with no measurable text and pages with no text
      layer at all (which fall back to OCR but still carry page geometry).

    Font/italic keys require a ``bbox_2d`` and at least one measurable
    character; page dimensions do not.

    Mutates *pages_regions* in place and returns the same list.
    """
    import pypdfium2

    with _pdfium_lock:
        doc = pypdfium2.PdfDocument(pdf_bytes)
        try:
            for page_idx, regions in enumerate(pages_regions):
                if page_idx >= len(doc):
                    break
                page = doc[page_idx]
                try:
                    # Page geometry is available with or without a text layer;
                    # attach it to every region before any char-sampling gate.
                    _attach_page_dimensions(page, regions)
                    crop_box = _page_crop_box(page)
                    rotation = _page_rotation(page)
                    _attach_bbox_pdf_pts(crop_box, regions, rotation)
                    textpage = open_text_page(page)
                    try:
                        n_chars = textpage.count_chars()
                        if n_chars == 0:
                            continue
                        _sample_page_font_metadata(textpage, crop_box, n_chars, regions, rotation)
                    finally:
                        textpage.close()
                finally:
                    page.close()
        finally:
            doc.close()
    return pages_regions


# --- Corruption gate ---------------------------------------------------
#
# Some PDFs carry a broken CID-to-Unicode map: pypdfium2 still returns
# "text" for such pages, but it is mojibake/garbage rather than the
# printed content. Trusting it verbatim is worse than falling back to
# GLM-OCR. The checks below are deliberately Unicode-wide (not ASCII-only)
# because scientific papers routinely contain diacritics (Müller, café),
# Greek letters (α, β, Ω — used as variables/coefficients), math symbols
# (±, ∑, ∫, χ²), and typographic dashes/quotes ('-', em dash, curly quotes).

# Unicode general-category first letters treated as "reasonable" content:
#   L* - letters (any script/case: Latin, Greek, Cyrillic, CJK, ...)
#   M* - combining marks (precomposed diacritics decompose into these)
#   N* - digits/numerals (any script)
#   P* - punctuation (hyphens, dashes, quotes, brackets, ...)
#   Z* - separators (spaces, line/paragraph separators)
# "Sm" (math symbol, e.g. ±, ∑, ∫, <, =) is included explicitly so formula-
# heavy prose isn't penalized. Deliberately EXCLUDED: "Cc" (control chars,
# except the common whitespace controls below), "Cf"/"Co"/"Cs"/"Cn"
# (format/private-use/surrogate/unassigned — exactly where broken font
# maps tend to dump undecodable glyphs), and "So"/"Sk" (misc symbols,
# which is also where U+FFFD REPLACEMENT CHARACTER lives).
_REASONABLE_CATEGORY_PREFIXES = ("L", "M", "N", "P", "Z")
_REASONABLE_EXTRA_CATEGORIES = frozenset({"Sm"})
_REASONABLE_WHITESPACE_CONTROLS = frozenset({"\t", "\n", "\r", "\f", "\v"})
# Unicode Cc consists of C0 and C1 plus DEL. Allow TAB through CR.
_DISALLOWED_CONTROL_RE = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f]")
# Of the printable ASCII characters, only dollar (Sc), caret and grave
# accent (Sk) need to go through the category check below.
_CHECK_CATEGORY_RE = re.compile(r"[^\x20-\x7e]|[$^`]")

# A run of "(cid:123)" tokens is an unambiguous artifact of pypdfium2 falling
# back to raw glyph IDs because the font's CID-to-Unicode map is broken or
# missing. It never occurs in legitimately extracted text, regardless of
# printable-ratio (the tokens themselves are plain ASCII).
_CID_ARTIFACT_RE = re.compile(r"\(cid:\d+\)")
_CID_ARTIFACT_MIN_COUNT = 2

# A high density of U+FFFD (used by decoders to stand in for bytes/glyphs
# they couldn't map) is a second, independent corruption signal.
_FFFD_MAX_DENSITY = 0.05


def _is_disallowed_control_char(ch: str) -> bool:
    """Return True for a Unicode category-Cc char other than the whitespace controls."""
    return ch not in _REASONABLE_WHITESPACE_CONTROLS and unicodedata.category(ch) == "Cc"


def _has_disallowed_control_char(text: str) -> bool:
    """Return True if *text* contains any Unicode category-Cc char other than
    the common whitespace controls (tab/newline/CR/FF/VT).

    Broken ToUnicode CMaps in LaTeX math fonts sometimes leak raw CIDs as C0
    control chars (e.g. 0x0F). A single such glyph never trips the overall
    printable-ratio gate in an otherwise clean paragraph, but genuine text
    never contains raw control bytes, so any occurrence is disqualifying.
    Known STX soft-hyphen markers are resolved before this function is called.
    """
    return _DISALLOWED_CONTROL_RE.search(text) is not None


def _printable_ratio(text: str) -> float:
    """Return the fraction of *text* made up of "reasonable" characters.

    Empty text returns ``1.0`` (vacuously fine — callers gate on length
    separately via ``min_chars``).
    """
    if not text:
        return 1.0
    reasonable = len(text)
    for ch in _CHECK_CATEGORY_RE.findall(text):
        if ch in _REASONABLE_WHITESPACE_CONTROLS:
            continue
        category = unicodedata.category(ch)
        if (
            category[0] not in _REASONABLE_CATEGORY_PREFIXES
            and category not in _REASONABLE_EXTRA_CATEGORIES
        ):
            reasonable -= 1
    return reasonable / len(text)


def _is_native_text_usable(text: str, min_printable_ratio: float) -> bool:
    """Decide whether *text* looks like a genuine extraction vs. mojibake.

    Rejects text that:
      - contains repeated ``(cid:N)`` artifact tokens (broken glyph map), or
      - has a high density of U+FFFD replacement characters, or
      - contains any C0 control char other than tab/newline/CR/FF/VT (a
        broken font CMap leaking a raw CID), or
      - falls below *min_printable_ratio* fraction of "reasonable" chars
        (letters/digits/punctuation/whitespace/math symbols, any script).
    """
    if len(_CID_ARTIFACT_RE.findall(text)) >= _CID_ARTIFACT_MIN_COUNT:
        return False
    if text and (text.count("�") / len(text)) > _FFFD_MAX_DENSITY:
        return False
    if _has_disallowed_control_char(text):
        return False
    return _printable_ratio(text) >= min_printable_ratio


# A scanned page run through an OCR engine (Acrobat Paper Capture, ABBYY,
# Tesseract's PDF renderer) keeps the scan as a page-sized image and lays the
# recognised text over it in an invisible text render mode, so the page is
# searchable. That layer is usually printable, so the corruption gate above
# accepts it, but it is the legacy engine's reading of the scan: misread titles
# and merged reference lines. Such a page counts as a scan and is read by OCR.
# Only the render mode is checked, not paint order: visible text painted under
# an opaque image is hidden too, but PDFium cannot tell whether an image has a
# soft mask, so a watermark over real text would look the same.
# On the dev PDFs (2026-09-27), every scanned page of the targets is >= 0.93
# covered by images with >= 0.96 of its text invisible; no born-digital page
# has more than 2% of its text invisible.
_INVISIBLE_TEXT_RENDER_MODES = frozenset({3, 7})  # FPDF_TEXTRENDERMODE_INVISIBLE, _CLIP
_SCAN_PAGE_MIN_IMAGE_COVERAGE = 0.85
_SCAN_PAGE_MIN_INVISIBLE_SHARE = 0.5
# Coverage is the union of the largest image boxes, so a cap can only
# under-count it (and keep a page on the text layer).
_SCAN_PAGE_MAX_IMAGE_BOXES = 64
_SCAN_PAGE_MAX_FORM_DEPTH = 8
_UNCOUNTED_CHAR_CODES = frozenset({0x00, 0x02, 0xFFFE})


_OBJ_TLS = threading.local()


def _object_bounds(pdfium_c, obj) -> tuple[float, float, float, float] | None:
    bufs = getattr(_OBJ_TLS, "bounds_bufs", None)
    if bufs is None:
        left = ctypes.c_float()
        bottom = ctypes.c_float()
        right = ctypes.c_float()
        top = ctypes.c_float()
        bufs = (
            left,
            bottom,
            right,
            top,
            ctypes.byref(left),
            ctypes.byref(bottom),
            ctypes.byref(right),
            ctypes.byref(top),
        )
        _OBJ_TLS.bounds_bufs = bufs
    if not pdfium_c.FPDFPageObj_GetBounds(obj, bufs[4], bufs[5], bufs[6], bufs[7]):
        return None
    return (bufs[0].value, bufs[1].value, bufs[2].value, bufs[3].value)


def _compose(
    inner: tuple[float, ...], outer: tuple[float, ...] | None
) -> tuple[float, float, float, float, float, float]:
    """The affine matrix applying *inner*, then *outer* (``None`` = identity)."""
    a1, b1, c1, d1, e1, f1 = inner
    if outer is None:
        return (a1, b1, c1, d1, e1, f1)
    a2, b2, c2, d2, e2, f2 = outer
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        e1 * a2 + f1 * c2 + e2,
        e1 * b2 + f1 * d2 + f2,
    )


def _transform_box(
    matrix: tuple[float, ...], box: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    a, b, c, d, e, f = matrix
    left, bottom, right, top = box
    if b == 0.0 and c == 0.0:
        x0 = a * left + e
        x1 = a * right + e
        y0 = d * bottom + f
        y1 = d * top + f
        return (
            x0 if x0 <= x1 else x1,
            y0 if y0 <= y1 else y1,
            x1 if x1 >= x0 else x0,
            y1 if y1 >= y0 else y0,
        )
    x0 = a * left + c * bottom + e
    x1 = a * right + c * bottom + e
    x2 = a * left + c * top + e
    x3 = a * right + c * top + e
    y0 = b * left + d * bottom + f
    y1 = b * right + d * bottom + f
    y2 = b * left + d * top + f
    y3 = b * right + d * top + f
    return (min(x0, x1, x2, x3), min(y0, y1, y2, y3), max(x0, x1, x2, x3), max(y0, y1, y2, y3))


def _collect_image_boxes(pdfium_c, objects, matrix, depth: int, boxes: list[_Box]) -> None:
    """Append the page-space box of every image object, descending into forms.

    PDFium reports an object inside a Form XObject in the form's own space, so
    each level's box goes through the matrices of the forms that contain it.
    """
    for obj in objects:
        kind = pdfium_c.FPDFPageObj_GetType(obj)
        if kind == pdfium_c.FPDF_PAGEOBJ_IMAGE:
            box = _object_bounds(pdfium_c, obj)
            if box is not None:
                boxes.append(box if matrix is None else _transform_box(matrix, box))
        elif kind == pdfium_c.FPDF_PAGEOBJ_FORM and depth < _SCAN_PAGE_MAX_FORM_DEPTH:
            form_matrix = pdfium_c.FS_MATRIX()
            if not pdfium_c.FPDFPageObj_GetMatrix(obj, ctypes.byref(form_matrix)):
                continue
            inner = _compose(
                (
                    form_matrix.a,
                    form_matrix.b,
                    form_matrix.c,
                    form_matrix.d,
                    form_matrix.e,
                    form_matrix.f,
                ),
                matrix,
            )
            children = (
                pdfium_c.FPDFFormObj_GetObject(obj, index)
                for index in range(pdfium_c.FPDFFormObj_CountObjects(obj))
            )
            _collect_image_boxes(pdfium_c, children, inner, depth + 1, boxes)


# --- Diagonal watermarks ------------------------------------------------
#
# Review copies and stamped PDFs draw a large diagonal string over every page
# ("For Review Only", a review disclaimer, "RETRACTED", "ARTICLE IN PRESS").
# PP-DocLayoutV3 has no watermark class, so its glyphs land in whatever region
# box their centres fall in: a few stray letters at the start (drawn first) or
# end (drawn last) of abstracts, headings and statements, and skewed region font
# sizes. Drawn first, the object also skews pdfium's line breaking, which then
# breaks the line before every one-glyph text object ("Buyer -Supplier").
# Dropping the chars afterwards cannot undo that, so such text objects are
# removed from the in-memory page before its text page is built.
#
# A watermark is a text object whose baseline, composed through the forms that
# hold it, is more than _WATERMARK_MIN_SKEW_DEG off a multiple of 90 degrees,
# at an effective size (Tf size times the matrix scale) of at least
# _WATERMARK_MIN_SIZE_PT. Colour, alpha and /Artifact tags do not separate
# them (red, grey or light blue; opaque or not; mostly untagged). On the dev
# PDFs (2026-10-02) watermarks are 24-100 pt and the only other off-axis text,
# rotated chart tick labels, is 5-9 pt; 90/270 degree text (side stamps,
# landscape tables) is on-axis and kept. FPDFText_GetCharAngle is not used:
# it reports the shear of synthetic italics as rotation.
_WATERMARK_MIN_SKEW_DEG = 3.0
_WATERMARK_MIN_SIZE_PT = 16.0


def _object_matrix(pdfium_c, obj) -> tuple[float, float, float, float, float, float] | None:
    mat_pair = getattr(_OBJ_TLS, "matrix_buf", None)
    mat_cls = pdfium_c.FS_MATRIX
    if mat_pair is None or mat_pair[0] is not mat_cls:
        mat = mat_cls()
        mat_pair = (mat_cls, mat, ctypes.byref(mat))
        _OBJ_TLS.matrix_buf = mat_pair
    mat = mat_pair[1]
    if not pdfium_c.FPDFPageObj_GetMatrix(obj, mat_pair[2]):
        return None
    return (mat.a, mat.b, mat.c, mat.d, mat.e, mat.f)


@dataclass(slots=True)
class _PageObjectScan:
    """Single recursive walk of a PDFium page's object tree.

    Captures text entries, paint order (with lazy bounds for non-image non-text
    objects), image boxes, text clip boxes, and invisible-text presence in one
    pass instead of walking every form/path/text object 5-6 times per page.
    """

    text_objects: list = field(default_factory=list)
    paint_order: list = field(default_factory=list)
    image_boxes: list[_Box] = field(default_factory=list)
    clips: dict = field(default_factory=dict)
    invisible_text_addrs: list[int] = field(default_factory=list)
    has_deep_form: bool = False
    render_mode_checked: bool = False
    has_legacy_math_font: bool = False
    legacy_math_font_checked: bool = False


def _walk_page_tree(pdfium_c, page) -> _PageObjectScan:
    """Walk *page*'s object tree once, collecting everything needed by furniture, hidden-text, and scan checks."""
    from bibr.ocr.math_font_repair import is_math_font

    scan = _PageObjectScan()
    get_type = pdfium_c.FPDFPageObj_GetType
    type_text = pdfium_c.FPDF_PAGEOBJ_TEXT
    type_image = pdfium_c.FPDF_PAGEOBJ_IMAGE
    type_form = pdfium_c.FPDF_PAGEOBJ_FORM
    form_count = pdfium_c.FPDFFormObj_CountObjects
    form_get = pdfium_c.FPDFFormObj_GetObject
    get_render_mode = getattr(pdfium_c, "FPDFTextObj_GetTextRenderMode", None)
    get_clip_path = getattr(pdfium_c, "FPDFPageObj_GetClipPath", None)
    get_obj_font = getattr(pdfium_c, "FPDFTextObj_GetFont", None)
    get_base_font_name = getattr(pdfium_c, "FPDFFont_GetBaseFontName", None)
    scan.render_mode_checked = get_render_mode is not None
    scan.legacy_math_font_checked = get_obj_font is not None and get_base_font_name is not None
    invisible_modes = _INVISIBLE_TEXT_RENDER_MODES
    max_depth = _SCAN_PAGE_MAX_FORM_DEPTH

    text_objects = scan.text_objects
    paint_order = scan.paint_order
    image_boxes = scan.image_boxes
    clips = scan.clips
    inv_addrs = scan.invisible_text_addrs
    clip_budget = [_HIDDEN_TEXT_MAX_CLIP_POINTS]
    seen_fonts: set[int] = set()
    font_name_buf = ctypes.create_string_buffer(256)

    def _visit(objects, parent, matrix, inherited_clip, depth: int) -> None:
        for obj in objects:
            kind = get_type(obj)
            if kind == type_text:
                text_objects.append((parent, obj, matrix))
                paint_order.append((obj, kind, None, None))
                if (
                    not scan.has_legacy_math_font
                    and get_obj_font is not None
                    and get_base_font_name is not None
                ):
                    font = get_obj_font(obj)
                    if font:
                        faddr = _object_address(font)
                        if faddr and faddr not in seen_fonts:
                            seen_fonts.add(faddr)
                            nlen = get_base_font_name(font, font_name_buf, 256)
                            if 0 < nlen <= 256 and is_math_font(
                                font_name_buf.raw[: nlen - 1].decode("latin-1")
                            ):
                                scan.has_legacy_math_font = True
                if get_clip_path is not None:
                    own_c, shaped = _clip_box(pdfium_c, obj, clip_budget)
                    if own_c is not None and matrix:
                        own_c = _transform_box(matrix, own_c)
                    cbox = _intersection(inherited_clip[0], own_c)
                    if cbox is not None:
                        clips[_object_address(obj)] = (cbox, inherited_clip[1] or shaped)
                if get_render_mode is not None and get_render_mode(obj) in invisible_modes:
                    addr = _object_address(obj)
                    if addr is not None:
                        inv_addrs.append(addr)
            elif kind == type_image:
                bounds = _object_bounds(pdfium_c, obj)
                box = (
                    None
                    if bounds is None
                    else (_transform_box(matrix, bounds) if matrix else bounds)
                )
                if box is not None:
                    image_boxes.append(box)
                paint_order.append((obj, kind, None, box))
            elif kind == type_form:
                if get_clip_path is not None:
                    own_c, shaped = _clip_box(pdfium_c, obj, clip_budget)
                    if own_c is not None and matrix:
                        own_c = _transform_box(matrix, own_c)
                    child_clip = (
                        _intersection(inherited_clip[0], own_c),
                        inherited_clip[1] or shaped,
                    )
                else:
                    child_clip = inherited_clip
                if depth >= max_depth:
                    scan.has_deep_form = True
                    continue
                own_m = _object_matrix(pdfium_c, obj)
                if own_m is None:
                    scan.has_deep_form = True
                    continue
                child_m = _compose(own_m, matrix)
                n_ch = form_count(obj)
                if n_ch > 0:
                    children = [form_get(obj, idx) for idx in range(n_ch)]
                    _visit(children, obj, child_m, child_clip, depth + 1)  # noqa: F821 - cycle broken below
            else:
                # Defer _object_bounds for paths/shadings until _under_later_objects needs it.
                paint_order.append((obj, kind, matrix, None))

    n_top = pdfium_c.FPDFPage_CountObjects(page.raw)
    if n_top > 0:
        get_top = pdfium_c.FPDFPage_GetObject
        top_level = [get_top(page.raw, idx) for idx in range(n_top)]
        _visit(top_level, None, None, (None, False), 0)
    # Break the recursive closure's reference to itself so it does not
    # retain the page's entire object tree until a cyclic collection.
    del _visit
    return scan


def _image_coverage_from_boxes(
    boxes: list[tuple[float, float, float, float]], crop_box: tuple[float, float, float, float]
) -> float:
    cx0, cy0, cx1, cy1 = crop_box
    area = (cx1 - cx0) * (cy1 - cy0)
    if area <= 0 or not boxes:
        return 0.0
    clipped = []
    for left, bottom, right, top in boxes:
        if left < cx0:
            left = cx0
        if bottom < cy0:
            bottom = cy0
        if right > cx1:
            right = cx1
        if top > cy1:
            top = cy1
        if right > left and top > bottom:
            clipped.append((left, bottom, right, top))
    if not clipped:
        return 0.0
    clipped.sort(key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True)
    return min(1.0, _union_area(clipped[:_SCAN_PAGE_MAX_IMAGE_BOXES]) / area)


def _is_watermark_text(pdfium_c, obj, matrix: tuple[float, ...]) -> bool:
    """True for a large text object set on an off-axis baseline (see above)."""
    a, b, c, d, _e, _f = matrix
    skew = math.degrees(math.atan2(b, a)) % 90.0
    if min(skew, 90.0 - skew) <= _WATERMARK_MIN_SKEW_DEG:
        return False
    size = ctypes.c_float(0.0)
    if not pdfium_c.FPDFTextObj_GetFontSize(obj, ctypes.byref(size)):
        return False
    return size.value * math.sqrt(abs(a * d - b * c)) >= _WATERMARK_MIN_SIZE_PT


def _collect_text_objects(pdfium_c, objects, parent, matrix, depth: int, found: list) -> None:
    """Append ``(parent form or None, text object, parent matrix)`` for every text object.

    Like :func:`_collect_image_boxes`, an object inside a Form XObject is
    judged in page space, through the matrices of the forms that contain it
    (*matrix*, ``None`` at the top level): a stamp can be upright text inside
    a rotated form.
    """
    for obj in objects:
        kind = pdfium_c.FPDFPageObj_GetType(obj)
        if kind == pdfium_c.FPDF_PAGEOBJ_TEXT:
            found.append((parent, obj, matrix))
        elif kind == pdfium_c.FPDF_PAGEOBJ_FORM and depth < _SCAN_PAGE_MAX_FORM_DEPTH:
            own = _object_matrix(pdfium_c, obj)
            if own is None:
                continue
            children = [
                pdfium_c.FPDFFormObj_GetObject(obj, index)
                for index in range(pdfium_c.FPDFFormObj_CountObjects(obj))
            ]
            _collect_text_objects(pdfium_c, children, obj, _compose(own, matrix), depth + 1, found)


def _text_object_text(pdfium_c, obj, textpage) -> str:
    length = pdfium_c.FPDFTextObj_GetText(obj, textpage.raw, None, 0)
    if length <= 2:
        return ""
    buffer = ctypes.create_string_buffer(length)
    pdfium_c.FPDFTextObj_GetText(
        obj, textpage.raw, ctypes.cast(buffer, ctypes.POINTER(pdfium_c.FPDF_WCHAR)), length
    )
    return buffer.raw[: length - 2].decode("utf-16-le", "replace")


# --- Manuscript line numbers ----------------------------------------------
#
# A line-numbered manuscript prints a number in the outer margin beside every
# text line. Native text assigns glyphs to regions by centre containment, so a
# layout box that reaches over the margin takes the numbers: headings like
# "239 References", reference titles with "675" inside them. Each number is
# its own text object (on nearly every line-numbered dev PDF and the reported
# preprint), so the column is found among the page's text objects and removed
# like the watermark, and every reader of the text layer drops it. A Google
# Docs manuscript printed from Chrome has one object per glyph, so digits
# right behind one another are one number first (_joined_digits).
#
# A column is at least _LINE_NUMBER_MIN_COUNT integer-only numbers (1-4
# digits, no punctuation) wholly inside the outer _LINE_NUMBER_MARGIN of the
# page width, aligned on the edge that faces the text within
# _LINE_NUMBER_ALIGN_PT, mostly increasing down the page in steps of 1, 2, 5
# or 10. More rules keep numbered lists out:
# - one step of the numbers spans one text line: between two consecutive
#   numbers there is no text line other than the ones a step of 2, 5 or 10
#   skips, for at least _LINE_NUMBER_MIN_CLEAN_PAIRS of the pairs (a caption
#   or table between two numbers is not numbered). A bare-numbered reference
#   list has its entries' continuation lines between the numbers.
# - the text keeps a gap of at least _LINE_NUMBER_MIN_GAP_PT from the column,
#   or of _LINE_NUMBER_MIN_GAP_HEIGHTS of the numbers' height where they are
#   small (Google Docs sets 6 pt digits 4 to 5 pt in front of the text, and a
#   word space in front of a label's text is half its height), and nothing on
#   the numbers' lines lies further out. Numbers that touch their text are
#   labels; text further out makes them a table column ("ID-" before "99").
# - the document has such a column on at least _LINE_NUMBER_MIN_PAGES pages
#   and on _LINE_NUMBER_MIN_PAGE_SHARE of its pages with text. A manuscript
#   numbers nearly every page; a numbered table or list covers a few. A long
#   supplement can be without them: then the numbers of _LINE_NUMBER_MIN_RUN pages
#   in a row count on, from one of the first _LINE_NUMBER_FRONT_PAGES. The rows of
#   a table that goes on over so many pages are further back.
# - a column further in than _LINE_NUMBER_NEAR_MARGIN has the margin for itself.
#   LaTeX's wide margins have line numbers there, but a table on a page with
#   margins of an inch has its first column there too, and so does the text
#   over it. No more than _LINE_NUMBER_MAX_SHARED of these pages may have any.
# - at least _LINE_NUMBER_MIN_PAGES pages, and _LINE_NUMBER_MIN_SAME_SHARE of
#   the numbered ones, have it at the same distance from the page's edge, within
#   _LINE_NUMBER_SAME_EDGE_PT. The rows of a table on some pages of a numbered
#   manuscript stand elsewhere. Where the pages agree, one with formulas may have
#   more text between its lines (_LINE_NUMBER_MIN_CLEAN_PAIRS_NUMBERED).
# A page with fewer than _LINE_NUMBER_MIN_COUNT numbers (a title page, the end of a section,
# the page of a figure) has no column. In a numbered document the other pages tell which
# numbers count its lines: they stand as far from the page's edge, and they go on from the
# page before or lead up to the one behind (_short_pages). Where a manuscript starts again on
# every page, they begin with the first number there. Up to _LINE_NUMBER_MAX_MISSING can be
# missing between two of them, joined to the text of their line perhaps.
# Pages read by OCR keep their numbers.
_LINE_NUMBER_MARGIN = 0.21
_LINE_NUMBER_NEAR_MARGIN = 0.13
_LINE_NUMBER_MAX_SHARED = 0.1
_LINE_NUMBER_MIN_COUNT = 8
_LINE_NUMBER_MIN_PAGES = 2
_LINE_NUMBER_MIN_PAGE_SHARE = 0.4
_LINE_NUMBER_MIN_RUN = 4
_LINE_NUMBER_FRONT_PAGES = 3
_LINE_NUMBER_ALIGN_PT = 4.0
_LINE_NUMBER_SAME_EDGE_PT = 8.0
_LINE_NUMBER_MIN_SAME_SHARE = 0.25
_LINE_NUMBER_MAX_WIDTH_PT = 40.0
_LINE_NUMBER_MAX_HEIGHT_PT = 20.0
_LINE_NUMBER_STEPS = frozenset({1, 2, 5, 10})
_LINE_NUMBER_MIN_INCREASING = 0.9
_LINE_NUMBER_MIN_CLEAN_PAIRS = 0.75
_LINE_NUMBER_MIN_CLEAN_PAIRS_NUMBERED = 0.5
_LINE_NUMBER_LINE_TOLERANCE = 0.35
_LINE_NUMBER_MIN_GAP_PT = 6.0
_LINE_NUMBER_MIN_GAP_HEIGHTS = 0.6
_LINE_NUMBER_MAX_DIGIT_GAP_HEIGHTS = 0.5
_LINE_NUMBER_MAX_TOUCHING = 0.2
_LINE_NUMBER_MAX_OUTER = 0.2
_LINE_NUMBER_MAX_MISSING = 2
# No page has as many lines.
_LINE_NUMBER_MAX_COUNT = 200
# Where in a document a look at a page tells whether it is numbered at all, beside the last
# of the front pages.
_LINE_NUMBER_SAMPLE = (0.25, 0.5, 0.75)
_LINE_NUMBER_RE = re.compile(r"\d{1,4}")


def _line_number_candidate(box: _Box, page_left: float, page_right: float) -> bool:
    left, bottom, right, top = box
    if not (0 < right - left <= _LINE_NUMBER_MAX_WIDTH_PT):
        return False
    if not (0 < top - bottom <= _LINE_NUMBER_MAX_HEIGHT_PT):
        return False
    margin = _LINE_NUMBER_MARGIN * (page_right - page_left)
    return right <= page_left + margin or left >= page_right - margin


def _joined_digits(found: list[tuple[int, _Box, str]]) -> list[tuple[list[int], _Box, str]]:
    """The numbers of *found*, ``(object index, box, digits)``, each with all its objects.

    Chrome prints every glyph of a Google Docs manuscript as an object of its
    own: "61" is a "6" and a "1" right behind it.
    """
    numbers: list[tuple[list[int], _Box, str]] = []
    for index, box, text in found:
        if numbers:
            parts, last, digits = numbers[-1]
            gap = _LINE_NUMBER_MAX_DIGIT_GAP_HEIGHTS * (last[3] - last[1])
            if _on_number_line(last, box) and abs(box[0] - last[2]) <= gap:
                left, bottom, right, top = zip(last, box, strict=True)
                union = (min(left), min(bottom), max(right), max(top))
                numbers[-1] = ([*parts, index], union, digits + text)
                continue
        numbers.append(([index], box, text))
    return [number for number in numbers if _LINE_NUMBER_RE.fullmatch(number[2])]


def _aligned_cluster(members: list[int], edges: list[float]) -> list[int]:
    """The largest subset of *members* whose *edges* lie within the alignment tolerance."""
    ordered = sorted(members, key=lambda index: edges[index])
    best: list[int] = []
    start = 0
    for end in range(len(ordered)):
        while edges[ordered[end]] - edges[ordered[start]] > _LINE_NUMBER_ALIGN_PT:
            start += 1
        if end - start + 1 > len(best):
            best = ordered[start : end + 1]
    return best


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _clean_pair_share(centres: list[float], steps: list[int], text_centres: list[float]) -> float:
    """Share of consecutive number pairs with no unnumbered text line between them.

    *centres* run down the page with their value *steps*; *text_centres* are
    the sorted centres of the text beside the column. A step of ``s`` skips
    ``s - 1`` lines, which sit at multiples of the per-line pitch.
    """
    pairs = clean = 0
    for upper, lower, step in zip(centres, centres[1:], steps, strict=False):
        if step <= 0:
            continue
        pairs += 1
        pitch = (upper - lower) / step
        slack = _LINE_NUMBER_LINE_TOLERANCE * pitch
        first = bisect.bisect_right(text_centres, lower + slack)
        last = bisect.bisect_left(text_centres, upper - slack)
        expected = True
        for centre in text_centres[first:last]:
            k = round((upper - centre) / pitch)
            if not (1 <= k < step and abs(upper - k * pitch - centre) <= slack):
                expected = False
                break
        clean += expected
    return clean / pairs if pairs else 0.0


def _count_with_box_on_line(
    targets: list[_Box], boxes: list[_Box], qualifies: Callable[[_Box, _Box], bool]
) -> int:
    """How many *targets* have a box in *boxes* for which ``qualifies(target, box)``.

    *qualifies* holds only for a box that overlaps its target vertically. A
    sweep up the page offers each target only the boxes that start below its
    top and still reach above its bottom, so a column of numbers beside a page
    of text lines costs a few checks per line, not one per pair.
    """
    by_bottom = sorted(boxes, key=lambda box: box[1])
    # (top, index in by_bottom) of the boxes started so far, lowest top first.
    active: list[tuple[float, int]] = []
    added = count = 0
    for target in sorted(targets, key=lambda box: box[1]):
        while added < len(by_bottom) and by_bottom[added][1] < target[3]:
            heapq.heappush(active, (by_bottom[added][3], added))
            added += 1
        # Targets come bottom first, so a box that ends below this one's
        # bottom overlaps no later target either.
        while active and active[0][0] <= target[1]:
            heapq.heappop(active)
        count += any(qualifies(target, by_bottom[index]) for _top, index in active)
    return count


def _on_number_line(number: _Box, box: _Box) -> bool:
    """Whether *box* covers more than half of *number*'s height."""
    _, bottom, _, top = number
    return min(top, box[3]) - max(bottom, box[1]) > 0.5 * (top - bottom)


def _outer_share(
    column: list[int], numbers: list[tuple[int, _Box]], others: list[_Box], side: str
) -> float:
    """Share of the column's numbers with a line of text further out on their line.

    Only line-sized boxes count: a vertical stamp in the margin is one tall
    object.
    """
    boxes = [numbers[index][1] for index in column]
    height = 2.0 * max(box[3] - box[1] for box in boxes)
    if side == "left":
        edge = max(box[0] for box in boxes)
        outside = [box for box in others if (box[0] + box[2]) / 2.0 < edge]
    else:
        edge = min(box[2] for box in boxes)
        outside = [box for box in others if (box[0] + box[2]) / 2.0 > edge]
    outside = [box for box in outside if box[3] - box[1] <= height]

    def further_out(number: _Box, box: _Box) -> bool:
        left, bottom, right, top = number
        if min(top, box[3]) - max(bottom, box[1]) <= 0.5 * (top - bottom):
            return False
        if box[3] - box[1] > 2.0 * (top - bottom):
            return False
        centre = (box[0] + box[2]) / 2.0
        return centre < left if side == "left" else centre > right

    return _count_with_box_on_line(boxes, outside, further_out) / len(boxes)


def _line_number_column(
    numbers: list[tuple[int, _Box]],
    others: list[_Box],
    page_left: float,
    page_right: float,
    min_clean_pairs: float = _LINE_NUMBER_MIN_CLEAN_PAIRS,
) -> set[int]:
    """Indices of *numbers* that form a manuscript line-number column.

    *numbers* are the page's integer-only numbers in the outer margins as
    ``(value, box)``, *others* the boxes of its other text objects, all in
    page space (PDF points, y up).
    """
    found: set[int] = set()
    width = page_right - page_left
    for side in ("left", "right"):
        if side == "left":
            members = [i for i, (_, box) in enumerate(numbers) if box[2] <= page_left + 0.5 * width]
            edges = [box[2] for _, box in numbers]
        else:
            members = [i for i, (_, box) in enumerate(numbers) if box[0] >= page_left + 0.5 * width]
            edges = [box[0] for _, box in numbers]
        # The numbers at a chart's axis and the rows of a table can be more than the line
        # numbers, which stand further out.
        columns = []
        while len(column := _aligned_cluster(members, edges)) >= _LINE_NUMBER_MIN_COUNT:
            if _counts_lines(column, numbers, others, edges, side, min_clean_pairs):
                columns.append((sum(edges[index] for index in column) / len(column), column))
            members = [index for index in members if index not in column]
        if columns:
            found.update((min if side == "left" else max)(columns)[1])
    return found


def _counts_lines(
    column: list[int],
    numbers: list[tuple[int, _Box]],
    others: list[_Box],
    edges: list[float],
    side: str,
    min_clean_pairs: float,
) -> bool:
    """Whether the aligned numbers *column* count the lines of the text beside them."""
    column = sorted(column, key=lambda index: -(numbers[index][1][1] + numbers[index][1][3]))
    values = [numbers[index][0] for index in column]
    centres = [(numbers[index][1][1] + numbers[index][1][3]) / 2.0 for index in column]
    steps = [later - earlier for earlier, later in zip(values, values[1:], strict=False)]
    rising = [step for step in steps if step > 0]
    if len(rising) < _LINE_NUMBER_MIN_INCREASING * len(steps):
        return False
    if Counter(rising).most_common(1)[0][0] not in _LINE_NUMBER_STEPS:
        return False
    height = _median([numbers[index][1][3] - numbers[index][1][1] for index in column])
    inner = max(edges[i] for i in column) if side == "left" else min(edges[i] for i in column)
    top, bottom = centres[0] + height, centres[-1] - height
    # Text beside the column, without the empty and dash-thin objects
    # some generators set on the baseline between the glyph runs.
    beside = [
        box
        for box in others
        if bottom <= (box[1] + box[3]) / 2.0 <= top
        and box[3] - box[1] >= 0.5 * height
        and (box[0] >= inner if side == "left" else box[2] <= inner)
    ]
    text_centres = sorted((box[1] + box[3]) / 2.0 for box in beside)
    if _clean_pair_share(centres, steps, text_centres) < min_clean_pairs:
        return False
    gap = min(_LINE_NUMBER_MIN_GAP_PT, _LINE_NUMBER_MIN_GAP_HEIGHTS * height)
    near = [box for box in beside if (box[0] - inner if side == "left" else inner - box[2]) < gap]
    touching = _count_with_box_on_line(
        [numbers[index][1] for index in column], near, _on_number_line
    )
    if touching > _LINE_NUMBER_MAX_TOUCHING * len(column):
        return False
    return _outer_share(column, numbers, others, side) <= _LINE_NUMBER_MAX_OUTER


# --- Hidden text ------------------------------------------------------------
#
# Some text objects sit in the text layer but never print: Springer's glyph-set
# runs ("Vol.:(0123456789)" in white, "(0123456789().,-volV)" at 0.1 pt),
# repository stamps and whole abstracts set in white on white, TCPDF's
# invisible "Powered by" line. Native text took them into headers, footers,
# reference strings and DOIs ("...0654-7(0123456789().,-volV)"), so they are
# removed from the in-memory page like the watermark (rule hidden_text/4) and
# every reader of the text layer drops them. pdfium keeps the render mode, fill
# colour, font size and matrix per text object, so the rule judges objects:
# - invisible: render mode 3 or 7, on a page that is not covered by images
#   as a scan is (_coverage_qualifies) and whose kept characters would not
#   pass the scan check's own share test (_invisible_share and
#   _share_qualifies: characters, not objects, once the other removed objects
#   are left out). A hidden OCR layer over a scan, or one the scan check
#   counts as mostly invisible, stays for the invisible-layer check and its
#   OCR fallback: a count of objects dropped a scan's six long OCR lines
#   beside ten one-glyph stamps, and the page lost its scan route.
# - tiny: an effective size (Tf size times the matrix scale) under
#   _HIDDEN_TEXT_MAX_SIZE_PT, so a reader at 100% sees a grey line, not words,
#   and an LLM reads whatever it says. The object's own height on the page
#   (_ink_height, across the line whatever its rotation) must be under
#   _HIDDEN_TEXT_MAX_INK_HEIGHT_PT too: a Type 3 font can draw 7 pt glyphs at
#   Tf 0.75. Not relative to the page's body size: a payload longer than the
#   page's other text would become the body. See _is_tiny_text. A mark of at
#   most _HIDDEN_TEXT_MAX_MARK_CHARS, printed in an opaque colour that is not
#   light, beside readable text no more than 1/_HIDDEN_TEXT_MIN_MARK_RATIO its
#   size that is not hidden itself, stays (_marks_beside_small_print): a 5 pt
#   table's p-values read "10-5" with the exponent and "10" without.
# - squeezed (reported as tiny): one axis under _HIDDEN_TEXT_MAX_SIZE_PT and under
#   _HIDDEN_TEXT_MAX_SQUEEZE of the other. Some PDFs slip hairline letters into
#   words at a horizontal scale of 5% ("lalin" prints as "lain"), the same trick
#   that shows any string as a thin bar.
# - transparent: a fill alpha of 0 in a filling render mode, unless the page's
#   vector or image ink under it has the shape of its glyphs (_without_ink).
#   Chromium's PDF writer draws fake-bold text as outlines and sets the words
#   over them with alpha 0, so that they can be selected: a preprint server's
#   cover page keeps its title and author names only there. Ink of any other
#   shape (a band, a rule, a different line) and visible text under it do not
#   count. Whitespace stays with the words around it. A fill alpha above
#   0 goes through the background test below with the light fills, so black at
#   1/255 goes as "background" and black at 50% stays.
# - off the page: a box that misses the CropBox.
# - background: a light fill (luma >= _HIDDEN_TEXT_MIN_LUMA) whose drawing
#   changes at most _HIDDEN_TEXT_MAX_SHOWN_SHARE of its box's pixels (beyond
#   _HIDDEN_TEXT_BACKGROUND_TOLERANCE on a channel; see _on_own_colour). The
#   page is rendered with and without the light text: white on white, or white
#   under a logo or line painted over it, changes nothing (Springer's
#   "Vol.:(0123456789)" under its logo, SAGE's white DOI link under the printed
#   DOI, PLOS's white placeholders under its update badge). The render also
#   sees a clip path that hides the glyphs, which the clip points read below
#   could not. White text on a coloured masthead band changes its pixels and
#   stays, also when the band covers only part of its box (the median of the
#   box, the rule before hidden_text/2, judged a line half on a band as all
#   background), and so does text filled white but outlined in a dark stroke
#   (render modes 2 and 6). On the 392 dev PDFs (2026-10-26) every light object
#   changed either no pixel of its box or at least 13% of it (BMC's white
#   "RESEARCH ARTICLE Open Access" on its band). Not on a page images cover as
#   a scan does (_coverage_qualifies):
#   there the light text is the scan's OCR layer filled white, and the
#   "background" the render shows is the scan's paper around its ink, so the
#   test kept some words and dropped others (a scanned Lancet paper from the
#   evaluation set: 318 of 1078 objects on page 1). The page keeps its layer
#   whole, as before the rule.
# - faint: the same test with a tolerance of _HIDDEN_TEXT_FAINT_TOLERANCE, for an
#   effective size under _HIDDEN_TEXT_MAX_FAINT_SIZE_PT and a fill within that
#   tolerance of what lies behind it, unless the glyphs' shapes still print
#   (_without_printed_shape). Grey 0.9 on white goes. Grey 0.75 to 0.85 stays: on
#   real PDFs it is titles, table cells and repository stamps. Larger pale text
#   stays too: a journal's name set large in a pale grey can be read.
# - covered: every pixel of the box unchanged without the object, under later
#   vector or image objects that overlap at least _HIDDEN_TEXT_MIN_COVER_SHARE of
#   its box, unless the glyphs' shapes still print (a logo or a figure's picture of
#   the same words). Overlays on real PDFs hide a previous running head or a
#   wrong-language label this way, and visible replacement text may lie on top. Not
#   on a page images cover as a scan does: some scanners paint their OCR layer under
#   the page image in a visible render mode. Others paint it under an image per
#   block, at less page coverage and in a font that does not match the scan's
#   glyphs, so under images the box must also print nothing at all.
# - overprint: a later copy of an earlier object, the same text at the same
#   size, whose box covers at least _OVERPRINT_MIN_OVERLAP of the smaller box.
#   "Fake bold" draws a running head two or three times a fraction of a point
#   apart; the text layer read it as "Vol. 3, No. 12 Vol. 3, No. 12 ...".
# - clipped: a text object with at most _HIDDEN_TEXT_MAX_CLIP_SHARE of its box
#   inside its clip's bounding box, its forms' clips included, or under a clip that
#   is not one rectangle, and without a single pixel of ink when only such objects
#   are rendered, in opaque black. A figure cropped from a whole page brings that
#   page's text along, hidden by the crop. Clip points are in the object's own
#   frame, before its forms' matrices. Text a clip only cuts stays. So does text
#   inside a clip made of glyphs, which pdfium's clip API does not show.
# On the 392 dev PDFs (2026-10-26) the rule removes the Springer and Nature
# glyph-set markers, white-on-white blocks, PLOS's placeholders, a grey title
# painted over by later drawing and TCPDF's line; no visible masthead, page number
# or figure label it was checked against. On the 80 scans it removes only
# overprinted copies, one tiny and one off-page object, as hidden_text/1 did.
# hidden_text/3 (2026-11-03) raised the tiny limit from 1 pt, and on 6,690 real
# PDFs with a text layer, 336 million characters, it removes 273,000 more, 0.08%,
# in 238 PDFs: 206,000 from one PDF's heatmaps, the rest mostly plot labels and
# diagram text, and squeezed objects in 15 PDFs, which repairs the words of 7. At
# 3.0 pt the first whole table appears, so the limit stops just short of it
# (float noise puts a 3 pt object at 2.9999). It also takes a few table cells
# shrunk to fit a column and small cover-page lines. It drops 10 objects from the
# OCR layers of 100 scans.
# hidden_text/4 (2026-11-03) added the covered and faint tests and tests any fill
# alpha. On 11,544 real PDFs, 677 million characters, it removes 32,500 more, 0.005%,
# in 414 PDFs: 31,750 covered, 131 faint, 643 at a near-zero alpha. Covered text is
# mostly a running head or value an overlay replaced, the wrong abstract under a
# patch and the leftovers of a figure drawn twice; about a third of its characters
# also appear elsewhere on the page. It costs the pale top copy of one embossed ISSN
# and a few pale chart labels. It leaves the OCR layers of 100 scans as they were. A
# pattern search found no instruction to an LLM among the objects it removes.
# The clipped test, in the same version, removes about 209,000 more characters of
# text on 604 pages of 283 of those PDFs, mostly whole draft pages behind cropped
# figures. On those pages the word count falls from 133,000 to 113,000 and moves
# closer to an OCR of the page on 207 of 257 pages checked, farther on 46. It costs
# about 0.75 ms per page. Of 3,177 words gone per page, OCR still reads 104, mostly
# labels of figures and tables printed as pictures; an embedded clipped copy draws
# no glyphs to compare, so those cannot be told from a stale copy. Scans are unchanged.
_HIDDEN_TEXT_MAX_SIZE_PT = 2.95
_HIDDEN_TEXT_MAX_INK_HEIGHT_PT = 4.5
_HIDDEN_TEXT_MAX_SQUEEZE = 0.5
_HIDDEN_TEXT_MAX_MARK_CHARS = 4
_HIDDEN_TEXT_MIN_MARK_RATIO = 0.5
_HIDDEN_TEXT_MAX_MARK_PAIRS = 1_000_000
_HIDDEN_TEXT_MIN_LUMA = 0.6
_HIDDEN_TEXT_BACKGROUND_TOLERANCE = 16
_HIDDEN_TEXT_MAX_SHOWN_SHARE = 0.01
_HIDDEN_TEXT_RENDER_SCALE = 1.0
# Long-side pixel cap for those renders, so a huge MediaBox cannot allocate
# gigabytes. Pages up to A3/tabloid (about 1200 pt) are rendered at full scale.
_HIDDEN_TEXT_MAX_RENDER_PX = 4000.0
_HIDDEN_TEXT_FAINT_TOLERANCE = 32
_HIDDEN_TEXT_MAX_FAINT_SIZE_PT = 14.0
_HIDDEN_TEXT_MIN_COVER_SHARE = 0.8
# Past this many comparisons every text object is rendered as if covered.
_HIDDEN_TEXT_MAX_COVER_PAIRS = 200_000
# The glyph-shape test, for transparent text over its own outlines (_without_ink)
# and for covered text whose words still print (_painted_over). On about 37,000
# transparent objects in real PDFs it hides 87, in 3 PDFs. A band behind single
# letters of 9 pt or more mostly fails it; at smaller sizes, or with a box the
# size of each letter, it can pass: at this scale that ink looks like bold.
_HIDDEN_TEXT_SHAPE_RENDER_SCALE = 4.0
_HIDDEN_TEXT_MAX_SHAPE_RENDER_PX = 6000.0
_HIDDEN_TEXT_MIN_GLYPHS_ON_INK = 0.6
_HIDDEN_TEXT_MIN_INK_NEAR_GLYPHS = 0.7
_HIDDEN_TEXT_MIN_PAPER_MARGIN_PX = 16
_HIDDEN_TEXT_PAINT_COLOURS = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 0, 255))
_HIDDEN_TEXT_MAX_CLIP_SHARE = 0.05
# Clip points read per page; past them the page's remaining text keeps its clips unread
# and stays. Every object of a page can carry the same long clip path.
_HIDDEN_TEXT_MAX_CLIP_POINTS = 100_000
_FILLING_RENDER_MODES = frozenset({0, 2, 4, 6})
_FILL_AND_STROKE_RENDER_MODES = frozenset({2, 6})
_OVERPRINT_MIN_OVERLAP = 0.5


def _fill_rgba(pdfium_c, obj, *, stroke: bool = False) -> tuple[int, int, int, int] | None:
    channels = [ctypes.c_uint() for _ in range(4)]
    getter = pdfium_c.FPDFPageObj_GetStrokeColor if stroke else pdfium_c.FPDFPageObj_GetFillColor
    if not getter(obj, *(ctypes.byref(c) for c in channels)):
        return None
    red, green, blue, alpha = (c.value for c in channels)
    return (red, green, blue, alpha)


def _is_light(rgba: tuple[int, int, int, int]) -> bool:
    luma = (0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]) / 255
    return luma >= _HIDDEN_TEXT_MIN_LUMA


def _glyph_sizes(pdfium_c, obj, matrix: tuple[float, ...] | None) -> tuple[float, float] | None:
    """Tf size times the scale of the matrix composed through its forms: (along, across) the line."""
    own = _object_matrix(pdfium_c, obj)
    if own is None:
        return None
    a, b, c, d, _e, _f = _compose(own, matrix)
    size = ctypes.c_float(0.0)
    if not pdfium_c.FPDFTextObj_GetFontSize(obj, ctypes.byref(size)):
        return None
    return size.value * math.hypot(a, b), size.value * math.hypot(c, d)


def _ink_height(pdfium_c, obj, matrix: tuple[float, ...] | None, box: _Box | None) -> float | None:
    """The object's height across its line in points, whatever its rotation.

    The page-space box says nothing about a rotated object, whose box grows with
    its length. Without FPDFPageObj_GetRotatedBounds the box's short side stands in.
    """
    short_side = None if box is None else min(box[2] - box[0], box[3] - box[1])
    get_quad = getattr(pdfium_c, "FPDFPageObj_GetRotatedBounds", None)
    if get_quad is None:
        return short_side
    quad = pdfium_c.FS_QUADPOINTSF()
    if not get_quad(obj, ctypes.byref(quad)):
        return short_side
    a, b, c, d, _e, _f = _compose((1.0, 0.0, 0.0, 1.0, 0.0, 0.0), matrix)
    across_x, across_y = quad.x4 - quad.x1, quad.y4 - quad.y1
    return math.hypot(a * across_x + c * across_y, b * across_x + d * across_y)


def _is_tiny_text(pdfium_c, obj, matrix: tuple[float, ...] | None, box: _Box | None) -> bool:
    """Whether the object's glyphs are too small or too squeezed to read (see the rule above)."""
    sizes = _glyph_sizes(pdfium_c, obj, matrix)
    if sizes is None or min(sizes) >= _HIDDEN_TEXT_MAX_SIZE_PT:
        return False
    if min(sizes) < _HIDDEN_TEXT_MAX_SQUEEZE * max(sizes):
        return True
    if math.sqrt(sizes[0] * sizes[1]) >= _HIDDEN_TEXT_MAX_SIZE_PT:
        return False
    height = _ink_height(pdfium_c, obj, matrix, box)
    return height is not None and height < _HIDDEN_TEXT_MAX_INK_HEIGHT_PT


def _prints_in_ink(pdfium_c, obj, mode: int) -> bool:
    """Whether *obj* is filled, or outlined, in an opaque colour that is not light."""
    if mode in _FILL_AND_STROKE_RENDER_MODES:
        stroke = _fill_rgba(pdfium_c, obj, stroke=True)
        if stroke is not None and stroke[3] == 255 and not _is_light(stroke):
            return True
    if mode not in _FILLING_RENDER_MODES:
        return False
    rgba = _fill_rgba(pdfium_c, obj)
    return rgba is not None and rgba[3] == 255 and not _is_light(rgba)


def _marks_beside_small_print(
    pdfium_c,
    page,
    objects: list,
    tiny: list,
    unreadable: set[int],
    *,
    box_by_entry: dict[int, _Box | None] | None = None,
) -> set[int]:
    """``id()`` of the *tiny* entries that are a sub- or superscript of readable small print.

    A neighbour must be readable itself: no entry whose ``id()`` is in
    *unreadable* (tiny or hidden text) counts, so tiny text cannot anchor tiny
    text and white small print anchors nothing. It must also be at most
    1/_HIDDEN_TEXT_MIN_MARK_RATIO the mark's size, so ordinary body text
    anchors nothing under half of it. Squeezed objects never count. Past
    _HIDDEN_TEXT_MAX_MARK_PAIRS comparisons the page keeps no marks.
    """
    readable: list[tuple[_Box, float]] = []
    for entry in objects:
        _parent, obj, matrix = entry
        if id(entry) in unreadable:
            continue
        if pdfium_c.FPDFTextObj_GetTextRenderMode(obj) in _INVISIBLE_TEXT_RENDER_MODES:
            continue
        if box_by_entry is not None and id(entry) in box_by_entry:
            box = box_by_entry[id(entry)]
        else:
            bounds = _object_bounds(pdfium_c, obj)
            box = None if bounds is None else (_transform_box(matrix, bounds) if matrix else bounds)
        sizes = _glyph_sizes(pdfium_c, obj, matrix)
        if box is None or sizes is None:
            continue
        readable.append((box, sizes[1]))
    if len(tiny) * len(readable) > _HIDDEN_TEXT_MAX_MARK_PAIRS:
        return set()
    beside: list[tuple] = []
    for entry, box in tiny:
        sizes = _glyph_sizes(pdfium_c, entry[1], entry[2])
        if box is None or sizes is None or min(sizes) < _HIDDEN_TEXT_MAX_SQUEEZE * max(sizes):
            continue
        size = math.sqrt(sizes[0] * sizes[1])
        for other, other_size in readable:
            if (
                size >= _HIDDEN_TEXT_MIN_MARK_RATIO * other_size
                and max(other[0] - box[2], box[0] - other[2]) <= size
                and min(box[3], other[3]) - max(box[1], other[1]) >= -0.5 * size
            ):
                beside.append(entry)
                break
    if not beside:
        return set()
    textpage = page.get_textpage()
    try:
        return {
            id(entry)
            for entry in beside
            if len(_text_object_text(pdfium_c, entry[1], textpage).strip())
            <= _HIDDEN_TEXT_MAX_MARK_CHARS
        }
    finally:
        textpage.close()


def _boxes_meet(box: _Box, other: _Box) -> bool:
    return box[0] <= other[2] and other[0] <= box[2] and box[1] <= other[3] and other[1] <= box[3]


def _object_address(obj) -> int | None:
    """The pdfium handle of a page object as an int, to match it across APIs."""
    return ctypes.cast(obj, ctypes.c_void_p).value


def _kept_invisible_share(pdfium_c, page, dropped: list) -> float | None:
    """The scan check's invisible share of *page* once the *dropped* entries are gone.

    :func:`_invisible_share` over the page's characters, with the characters
    of the ``(parent, object, matrix)`` entries in *dropped* left out, as the
    text page built after their removal will have them.
    """
    text_object_of = getattr(pdfium_c, "FPDFText_GetTextObject", None)
    if text_object_of is None:
        raise RuntimeError("this PDFium build has no FPDFText_GetTextObject")
    is_generated = getattr(pdfium_c, "FPDFText_IsGenerated", None)
    gone = {_object_address(entry[1]) for entry in dropped}
    textpage = page.get_textpage()
    try:
        handle = textpage.raw

        def render_mode_of(index: int) -> int | None:
            obj = text_object_of(handle, index)
            if not obj or _object_address(obj) in gone:
                return None
            return int(pdfium_c.FPDFTextObj_GetTextRenderMode(obj))

        return _invisible_share(
            textpage.count_chars(),
            lambda index: pdfium_c.FPDFText_GetUnicode(handle, index),
            lambda index: is_generated is not None and is_generated(handle, index) == 1,
            render_mode_of,
        )
    finally:
        textpage.close()


def _find_hidden_text(
    pdfium_c,
    page,
    objects: list,
    removed: list | None = None,
    *,
    scan: _PageObjectScan | None = None,
    text_boxes: dict[int, _Box | None] | None = None,
) -> list[tuple[tuple, str, _Box | None]]:
    """``(entry, reason, page-space box)`` for every hidden text object in *objects*.

    *objects* are ``(parent, object, matrix)`` entries as collected by
    :func:`_collect_text_objects`; *removed* are entries the furniture strip
    removes anyway (watermarks, line numbers), which the invisible test leaves
    out of its share. Nothing is removed here. See the rule above.
    """
    crop_box = _page_crop_box(page)
    hidden: list[tuple[tuple, str, _Box | None]] = []
    invisible: list[tuple[tuple, str, _Box | None]] = []
    light: list[tuple[tuple, tuple[int, int, int, int], _Box]] = []
    transparent: list[tuple[tuple, tuple[int, int, int, int], _Box]] = []
    tiny: list[tuple[tuple, _Box | None, bool]] = []
    boxes: list[tuple[tuple, _Box]] = []
    box_by_entry: dict[int, _Box | None] = {}
    for entry in objects:
        _parent, obj, matrix = entry
        eid = id(entry)
        if text_boxes is not None and eid in text_boxes:
            box = text_boxes[eid]
        else:
            bounds = _object_bounds(pdfium_c, obj)
            box = None if bounds is None else _transform_box(matrix, bounds) if matrix else bounds
        box_by_entry[eid] = box
        if box is not None:
            boxes.append((entry, box))
        mode = pdfium_c.FPDFTextObj_GetTextRenderMode(obj)
        if mode in _INVISIBLE_TEXT_RENDER_MODES:
            invisible.append((entry, "invisible", box))
            continue
        if box is not None and not _boxes_meet(box, crop_box):
            hidden.append((entry, "off_page", box))
            continue
        if _is_tiny_text(pdfium_c, obj, matrix, box):
            tiny.append((entry, box, _prints_in_ink(pdfium_c, obj, mode)))
            continue
        if mode not in _FILLING_RENDER_MODES:
            continue
        rgba = _fill_rgba(pdfium_c, obj)
        if rgba is None:
            continue
        if mode in _FILL_AND_STROKE_RENDER_MODES:
            stroke = _fill_rgba(pdfium_c, obj, stroke=True)
            if stroke is not None and stroke[3] > 0 and not _is_light(stroke):
                continue  # outlined in a dark colour: it prints whatever the fill
        if rgba[3] == 0:
            if box is not None:
                transparent.append((entry, rgba, box))
            else:
                hidden.append((entry, "transparent", box))
        elif box is not None and (_is_light(rgba) or rgba[3] < 255):
            light.append((entry, rgba, box))
    scan_like: list[bool] = []

    def covered_as_a_scan() -> bool:
        if not scan_like:
            cov = (
                _image_coverage_from_boxes(scan.image_boxes, crop_box)
                if scan is not None
                else _page_image_coverage(page, crop_box)
            )
            scan_like.append(_coverage_qualifies(cov))
        return scan_like[0]

    if light and not covered_as_a_scan():
        hidden.extend(_on_own_colour(pdfium_c, page, light, crop_box))
    if transparent:
        hidden.extend(_without_ink(pdfium_c, page, objects, transparent, crop_box))
    if tiny:
        # A mark is printed in ink beside small print that is not hidden itself:
        # a white or alpha-0 piece is hidden as tiny whatever stands beside it.
        unreadable = {id(entry) for entry, _box, _inked in tiny}
        unreadable.update(id(entry) for entry, _reason, _box in hidden)
        inked = [(entry, box) for entry, box, in_ink in tiny if in_ink]
        marks = (
            _marks_beside_small_print(
                pdfium_c, page, objects, inked, unreadable, box_by_entry=box_by_entry
            )
            if inked
            else set()
        )
        hidden.extend((entry, "tiny", box) for entry, box, _inked in tiny if id(entry) not in marks)
    taken = {id(entry) for entry, _reason, _box in hidden}
    hidden.extend(
        _overprints(
            pdfium_c,
            page,
            [e for e in objects if id(e) not in taken],
            box_by_entry=box_by_entry,
        )
    )
    taken = {id(entry) for entry, _reason, _box in hidden}
    invisible = [item for item in invisible if id(item[0]) not in taken]
    taken.update(id(item[0]) for item in invisible)
    outside = _outside_their_clips(
        pdfium_c,
        page,
        [item for item in boxes if id(item[0]) not in taken],
        clips=scan.clips if scan is not None else None,
    )
    if outside and not covered_as_a_scan():
        clipped = _clipped_away(pdfium_c, page, outside, crop_box)
        hidden.extend(clipped)
        taken.update(id(entry) for entry, _reason, _box in clipped)
    covered = _under_later_objects(
        pdfium_c,
        page,
        [item for item in boxes if id(item[0]) not in taken],
        paint_order=scan.paint_order if scan is not None else None,
    )
    if covered and not covered_as_a_scan():
        hidden.extend(_painted_over(pdfium_c, page, covered, crop_box))
    if invisible and not covered_as_a_scan():
        dropped = [*(removed or ()), *(entry for entry, _reason, _box in hidden)]
        try:
            share = _kept_invisible_share(pdfium_c, page, dropped)
        except Exception:  # noqa: BLE001 - without the share the invisible text stays
            logger.debug("Invisible-text share unavailable; the page keeps it", exc_info=True)
        else:
            if not _share_qualifies(share):
                hidden.extend(invisible)
    return hidden


def _overlap_share(box: _Box, other: _Box) -> float:
    """The intersection of two boxes as a share of the smaller one's area."""
    width = min(box[2], other[2]) - max(box[0], other[0])
    height = min(box[3], other[3]) - max(box[1], other[1])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min(
        (box[2] - box[0]) * (box[3] - box[1]), (other[2] - other[0]) * (other[3] - other[1])
    )
    return width * height / smaller if smaller > 0 else 0.0


def _overprints(
    pdfium_c,
    page,
    objects: list,
    *,
    box_by_entry: dict[int, _Box | None] | None = None,
) -> list[tuple[tuple, str, _Box]]:
    """Later copies of an earlier text object drawn over it (see the overprint rule).

    Copies have the same box size, so only objects whose rounded box size
    matches are compared, and only overlapping pairs pay for their text.
    """
    groups: dict[tuple[float, float], list[tuple[int, tuple, _Box]]] = {}
    for order, entry in enumerate(objects):
        _parent, obj, matrix = entry
        if box_by_entry is not None and id(entry) in box_by_entry:
            box = box_by_entry[id(entry)]
            if box is None:
                continue
        else:
            bounds = _object_bounds(pdfium_c, obj)
            if bounds is None:
                continue
            box = _transform_box(matrix, bounds) if matrix else bounds
        if box[2] - box[0] <= 0 or box[3] - box[1] <= 0:
            continue
        key = (round(box[2] - box[0], 1), round(box[3] - box[1], 1))
        groups.setdefault(key, []).append((order, entry, box))
    pairs = []
    for members in groups.values():
        members.sort(key=lambda member: member[2][0])
        for k, first in enumerate(members):
            for second in members[k + 1 :]:
                if second[2][0] >= first[2][2]:
                    break
                if _overlap_share(first[2], second[2]) >= _OVERPRINT_MIN_OVERLAP:
                    earlier, later = sorted((first, second), key=lambda member: member[0])
                    pairs.append((earlier[0], earlier[1:], later[1:]))
    if not pairs:
        return []
    pairs.sort(key=lambda pair: pair[0])
    textpage = page.get_textpage()
    try:
        texts: dict[int, str] = {}

        def text_of(entry: tuple) -> str:
            if id(entry) not in texts:
                texts[id(entry)] = " ".join(_text_object_text(pdfium_c, entry[1], textpage).split())
            return texts[id(entry)]

        found: list[tuple[tuple, str, _Box]] = []
        dropped: set[int] = set()
        for _order, (earlier, _earlier_box), (later, later_box) in pairs:
            if id(later) in dropped or id(earlier) in dropped:
                continue
            text = text_of(later)
            if text and text == text_of(earlier):
                dropped.add(id(later))
                found.append((later, "overprint", later_box))
        return found
    finally:
        textpage.close()


def _pixel_area(
    box: _Box, crop_box: tuple[float, float, float, float], rotation: int, size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """*box* (PDF points) as a non-empty pixel area of a render of the page, of *size*."""
    width, height = size
    x1, y1, x2, y2 = _pdf_points_to_normalized_bbox(box, crop_box, rotation)
    left = max(0, min(width - 1, int(x1 / 1000.0 * width)))
    top = max(0, min(height - 1, int(y1 / 1000.0 * height)))
    right = max(left + 1, min(width, math.ceil(x2 / 1000.0 * width)))
    bottom = max(top + 1, min(height, math.ceil(y2 / 1000.0 * height)))
    return left, top, right, bottom


def _on_own_colour(
    pdfium_c, page, light: list, crop_box: tuple[float, float, float, float]
) -> list[tuple[tuple, str, _Box]]:
    """The *light* entries whose drawing leaves the page as it is (the background and faint reasons).

    The page is rendered as it is and with the light text hidden (render
    mode 3). An object is hidden when the two renders differ (beyond
    :data:`_HIDDEN_TEXT_BACKGROUND_TOLERANCE` on a channel) in at most
    :data:`_HIDDEN_TEXT_MAX_SHOWN_SHARE` of its box's pixels: white on white,
    or white under a logo painted over it or a clip that hides it. Text that
    shows on any part of its box, such as white on a band that covers half
    of it, changes more of its box and stays. Small text that only passes at
    :data:`_HIDDEN_TEXT_FAINT_TOLERANCE` goes too, unless its shapes still print.
    """
    set_mode = getattr(pdfium_c, "FPDFTextObj_SetTextRenderMode", None)
    if set_mode is None:
        return []
    shown = _render_rgb(page)
    saved = []
    try:
        for entry, _rgba, _box in light:
            obj = entry[1]
            saved.append((obj, pdfium_c.FPDFTextObj_GetTextRenderMode(obj)))
            set_mode(obj, 3)
        bare = _render_rgb(page)
    finally:
        for obj, mode in saved:
            set_mode(obj, mode)
    shows = _changed_pixels(shown, bare)
    shows_faintly = _changed_pixels(shown, bare, _HIDDEN_TEXT_FAINT_TOLERANCE)
    rotation = _page_rotation(page)
    hidden = []
    faint = []
    for entry, rgba, box in light:
        area = _pixel_area(box, crop_box, rotation, bare.size)
        limit = _HIDDEN_TEXT_MAX_SHOWN_SHARE * (area[2] - area[0]) * (area[3] - area[1])
        if shows.crop(area).histogram()[255] <= limit:
            hidden.append((entry, "background", box))
        elif shows_faintly.crop(area).histogram()[255] <= limit:
            sizes = _glyph_sizes(pdfium_c, entry[1], entry[2])
            if (
                sizes is not None
                and math.sqrt(sizes[0] * sizes[1]) < _HIDDEN_TEXT_MAX_FAINT_SIZE_PT
                and _contrast(rgba, bare.crop(area)) <= _HIDDEN_TEXT_FAINT_TOLERANCE
            ):
                faint.append((entry, box))
    if faint:
        hidden.extend(
            (entry, "faint", box)
            for entry, box in _without_printed_shape(pdfium_c, page, faint, crop_box)
        )
    return hidden


def _without_ink(
    pdfium_c, page, objects: list, transparent: list, crop_box: tuple[float, float, float, float]
) -> list[tuple[tuple, str, _Box]]:
    """The *transparent* entries not printed as outlines under them (the transparent reason).

    The page is rendered with its visible text off, so only vector and image
    ink remains, and again with the transparent text painted in a colour the
    page hardly uses. An object stays when at least
    :data:`_HIDDEN_TEXT_MIN_GLYPHS_ON_INK` of its glyph pixels lie on ink and
    at least :data:`_HIDDEN_TEXT_MIN_INK_NEAR_GLYPHS` of the ink in its box
    lies within a pixel of a glyph (fake bold is a little wider than the font,
    and a band also fills the gaps in a letter). Ink is what differs from the
    most common colour around the box (the box alone can be mostly ink, on one
    bold letter or a hyphen). On a page that cannot be rendered they all count
    as hidden.
    """
    from PIL import Image, ImageChops, ImageFilter

    def everything() -> list[tuple[tuple, str, _Box]]:
        return [(entry, "transparent", box) for entry, _rgba, box in transparent]

    set_mode = getattr(pdfium_c, "FPDFTextObj_SetTextRenderMode", None)
    set_fill = getattr(pdfium_c, "FPDFPageObj_SetFillColor", None)
    if set_mode is None or set_fill is None:
        return everything()
    painted_ids = {id(entry) for entry, _rgba, _box in transparent}
    saved_modes = []
    saved_fills = []
    try:
        for entry in objects:
            if id(entry) not in painted_ids:
                saved_modes.append((entry[1], pdfium_c.FPDFTextObj_GetTextRenderMode(entry[1])))
                set_mode(entry[1], 3)
        scale = _shape_render_scale(page)
        bare = page.render(scale=scale).to_pil().convert("RGB")
        colour = min(
            _HIDDEN_TEXT_PAINT_COLOURS,
            key=lambda c: _changed_pixels(bare, Image.new("RGB", bare.size, c)).histogram()[0],
        )
        for entry, rgba, _box in transparent:
            saved_fills.append((entry[1], rgba))
            set_fill(entry[1], *colour, 255)
        painted = page.render(scale=scale).to_pil().convert("RGB")
    except Exception:  # noqa: BLE001 - no render, no evidence of ink
        logger.debug("Render for the transparent-text check failed", exc_info=True)
        return everything()
    finally:
        for obj, rgba in saved_fills:
            set_fill(obj, *rgba)
        for obj, mode in saved_modes:
            set_mode(obj, mode)
    glyphs = _changed_pixels(painted, bare)
    width, height = bare.size
    rotation = _page_rotation(page)
    textpage = None
    hidden = []
    try:
        for entry, _rgba, box in transparent:
            x1, y1, x2, y2 = _pdf_points_to_normalized_bbox(box, crop_box, rotation)
            left = max(0, min(width - 1, int(x1 / 1000.0 * width)))
            top = max(0, min(height - 1, int(y1 / 1000.0 * height)))
            right = max(left + 1, min(width, math.ceil(x2 / 1000.0 * width)))
            bottom = max(top + 1, min(height, math.ceil(y2 / 1000.0 * height)))
            margin = max(bottom - top, _HIDDEN_TEXT_MIN_PAPER_MARGIN_PX)
            around = bare.crop(
                (
                    max(0, left - margin),
                    max(0, top - margin),
                    min(width, right + margin),
                    min(height, bottom + margin),
                )
            )
            colours = around.getcolors(around.size[0] * around.size[1])
            paper = max(colours)[1] if colours else (255, 255, 255)
            area = (left, top, right, bottom)
            in_box = bare.crop(area)
            ink = _changed_pixels(in_box, Image.new("RGB", in_box.size, paper))
            shape = glyphs.crop(area)
            near = (
                glyphs.crop((left - 1, top - 1, right + 1, bottom + 1))
                .filter(ImageFilter.MaxFilter(3))
                .crop((1, 1, right - left + 1, bottom - top + 1))
            )
            shared = ImageChops.multiply(shape, ink).histogram()[255]
            if shared and (
                shared >= _HIDDEN_TEXT_MIN_GLYPHS_ON_INK * shape.histogram()[255]
                and ImageChops.multiply(near, ink).histogram()[255]
                >= _HIDDEN_TEXT_MIN_INK_NEAR_GLYPHS * ink.histogram()[255]
            ):
                continue
            if textpage is None:
                textpage = page.get_textpage()
            if _text_object_text(pdfium_c, entry[1], textpage).strip():
                hidden.append((entry, "transparent", box))
    finally:
        if textpage is not None:
            textpage.close()
    return hidden


def _contrast(rgba: tuple[int, int, int, int], behind) -> float:
    """The largest channel difference a fill makes over the most common colour of *behind*.

    A render at 100% blurs thin glyphs, so the pixels alone rate white on a mid-grey
    bar as faint.
    """
    colours = behind.getcolors(behind.size[0] * behind.size[1])
    paper = max(colours)[1] if colours else (255, 255, 255)
    return rgba[3] / 255 * max(abs(rgba[i] - paper[i]) for i in range(3))


def _collect_paint_order(pdfium_c, objects, matrix, depth: int, found: list) -> None:
    """Append ``(object, kind, page-space box)`` in paint order, through the forms (text: no box)."""
    for obj in objects:
        kind = pdfium_c.FPDFPageObj_GetType(obj)
        if kind == pdfium_c.FPDF_PAGEOBJ_FORM:
            if depth >= _SCAN_PAGE_MAX_FORM_DEPTH:
                continue
            own = _object_matrix(pdfium_c, obj)
            if own is None:
                continue
            children = [
                pdfium_c.FPDFFormObj_GetObject(obj, index)
                for index in range(pdfium_c.FPDFFormObj_CountObjects(obj))
            ]
            _collect_paint_order(pdfium_c, children, _compose(own, matrix), depth + 1, found)
        elif kind == pdfium_c.FPDF_PAGEOBJ_TEXT:
            found.append((obj, kind, None))
        else:
            bounds = _object_bounds(pdfium_c, obj)
            box = None if bounds is None else _transform_box(matrix, bounds) if matrix else bounds
            found.append((obj, kind, box))


def _paint_order(pdfium_c, page) -> list:
    painted: list = []
    top = [
        pdfium_c.FPDFPage_GetObject(page.raw, index)
        for index in range(pdfium_c.FPDFPage_CountObjects(page.raw))
    ]
    _collect_paint_order(pdfium_c, top, None, 0, painted)
    return painted


_COVER_BAND_PT = 25.0


def _under_later_objects(
    pdfium_c, page, items: list, *, paint_order: list | None = None
) -> list[tuple[tuple, _Box, bool]]:
    """``(entry, box, by vector ink alone)`` for ``(entry, box)`` *items* under later objects.

    Overlaps are added up, so strips that overlap each other can count twice and
    a stack of thin rectangles still counts. The render decides. Without vector
    ink over most of the box, images count, and so does every object once the
    page is past :data:`_HIDDEN_TEXT_MAX_COVER_PAIRS`: its pixels must then be blank.
    """
    if not items:
        return []
    # The shared tree walk puts the same Python object in both lists. A
    # fresh PDFium walk creates new wrappers for the same underlying handles.
    key = id if paint_order is not None else _object_address
    entries = {key(entry[1]): (entry, box) for entry, box in items}
    type_text = pdfium_c.FPDF_PAGEOBJ_TEXT
    type_image = pdfium_c.FPDF_PAGEOBJ_IMAGE
    min_share = _HIDDEN_TEXT_MIN_COVER_SHARE
    max_pairs = _HIDDEN_TEXT_MAX_COVER_PAIRS
    band_inv = 1.0 / _COVER_BAND_PT

    if paint_order is None:
        raw_order = [(obj, kind, None, box) for obj, kind, box in _paint_order(pdfium_c, page)]
    else:
        raw_order = paint_order

    # Non-text objects drawn before the earliest candidate text object never cover
    # any candidate text object, so stop reversed iteration right at that index.
    first_cand = len(raw_order)
    for idx, (obj, kind, _mat, _box) in enumerate(raw_order):
        if kind == type_text and key(obj) in entries:
            first_cand = idx
            break
    if first_cand == len(raw_order):
        return []

    band_buckets: dict[int, list[tuple[int, float, float, float, float, bool]]] = {}
    tall_later: list[tuple[float, float, float, float, bool]] = []
    n_later = 0
    found: list[tuple[tuple, _Box, bool]] = []
    pairs = 0
    exceeded = False

    for idx in range(len(raw_order) - 1, first_cand - 1, -1):
        obj, kind, matrix, other_box = raw_order[idx]
        if kind != type_text:
            if exceeded:
                continue
            if other_box is None and paint_order is not None:
                bounds = _object_bounds(pdfium_c, obj)
                if bounds is None:
                    continue
                other_box = _transform_box(matrix, bounds) if matrix else bounds
            elif other_box is None:
                continue
            ox0, oy0, ox1, oy1 = other_box
            is_image = kind == type_image
            oid = n_later
            n_later += 1
            if pairs + n_later > max_pairs:
                # Every remaining candidate text object (including first_cand) will
                # push pairs > max_pairs without consulting band_buckets/tall_later.
                exceeded = True
                continue
            b0 = int(math.floor(oy0 * band_inv))
            b1 = int(math.floor(oy1 * band_inv))
            if b1 - b0 <= 8:
                rec = (oid, ox0, oy0, ox1, oy1, is_image)
                for b in range(b0, b1 + 1):
                    bucket = band_buckets.get(b)
                    if bucket is None:
                        band_buckets[b] = [rec]
                    else:
                        bucket.append(rec)
            else:
                tall_later.append((ox0, oy0, ox1, oy1, is_image))
            continue
        if n_later == 0:
            continue
        item = entries.get(key(obj))
        if item is None:
            continue
        entry, box = item
        if exceeded:
            found.append((entry, box, False))
            continue
        pairs += n_later
        if pairs > max_pairs:
            exceeded = True
            found.append((entry, box, False))
            continue
        bx0, by0, bx1, by1 = box
        needed = min_share * (bx1 - bx0) * (by1 - by0)
        if needed <= 0.0:
            continue
        vector = 0.0
        image = 0.0
        tb0 = int(math.floor(by0 * band_inv))
        tb1 = int(math.floor(by1 * band_inv))
        if tb0 == tb1:
            bucket = band_buckets.get(tb0)
            if bucket is not None:
                for _oid, ox0, oy0, ox1, oy1, is_image in bucket:
                    if ox1 <= bx0 or ox0 >= bx1 or oy1 <= by0 or oy0 >= by1:
                        continue
                    w = (bx1 if bx1 < ox1 else ox1) - (bx0 if bx0 > ox0 else ox0)
                    h = (by1 if by1 < oy1 else oy1) - (by0 if by0 > oy0 else oy0)
                    if is_image:
                        image += w * h
                    else:
                        vector += w * h
        else:
            seen_oids: set[int] = set()
            for b in range(tb0, tb1 + 1):
                bucket = band_buckets.get(b)
                if bucket is None:
                    continue
                for oid, ox0, oy0, ox1, oy1, is_image in bucket:
                    if ox1 <= bx0 or ox0 >= bx1 or oy1 <= by0 or oy0 >= by1 or oid in seen_oids:
                        continue
                    seen_oids.add(oid)
                    w = (bx1 if bx1 < ox1 else ox1) - (bx0 if bx0 > ox0 else ox0)
                    h = (by1 if by1 < oy1 else oy1) - (by0 if by0 > oy0 else oy0)
                    if is_image:
                        image += w * h
                    else:
                        vector += w * h
        if tall_later:
            for ox0, oy0, ox1, oy1, is_image in tall_later:
                if ox1 <= bx0 or ox0 >= bx1 or oy1 <= by0 or oy0 >= by1:
                    continue
                w = (bx1 if bx1 < ox1 else ox1) - (bx0 if bx0 > ox0 else ox0)
                h = (by1 if by1 < oy1 else oy1) - (by0 if by0 > oy0 else oy0)
                if is_image:
                    image += w * h
                else:
                    vector += w * h
        if vector + image >= needed:
            found.append((entry, box, vector >= needed))
    return found


def _clip_box(pdfium_c, obj, budget: list[int]) -> tuple[_Box | None, bool]:
    """*obj*'s clip in its own frame: its bounding box, and whether it is not one rectangle.

    Reading the clip spends its point count from *budget*; one the budget no
    longer covers reads as no clip.
    """
    clip = pdfium_c.FPDFPageObj_GetClipPath(obj)
    if not clip:
        return None, False
    paths = range(pdfium_c.FPDFClipPath_CountPaths(clip))
    points_in_clip = sum(max(0, pdfium_c.FPDFClipPath_CountPathSegments(clip, p)) for p in paths)
    if points_in_clip > budget[0]:
        budget[0] = 0
        return None, False
    budget[0] -= points_in_clip
    found = None
    shaped = False
    x, y = ctypes.c_float(), ctypes.c_float()
    for path in paths:
        points: list[tuple[float, float]] = []
        for index in range(pdfium_c.FPDFClipPath_CountPathSegments(clip, path)):
            segment = pdfium_c.FPDFClipPath_GetPathSegment(clip, path, index)
            if segment and pdfium_c.FPDFPathSegment_GetPoint(
                segment, ctypes.byref(x), ctypes.byref(y)
            ):
                points.append((x.value, y.value))
        if points:
            shaped = shaped or not _is_rectangle(points)
            xs, ys = zip(*points, strict=True)
            found = _intersection(found, (min(xs), min(ys), max(xs), max(ys)))
    return found, shaped


def _is_rectangle(points: list[tuple[float, float]]) -> bool:
    """Whether *points* walk one axis-aligned rectangle, closing point or not."""
    if len(points) not in (4, 5) or (len(points) == 5 and points[0] != points[4]):
        return False
    return all(
        (first[0] == second[0]) != (first[1] == second[1])
        for first, second in zip(points[:4], [*points[1:4], points[0]], strict=True)
    )


def _intersection(box: _Box | None, other: _Box | None) -> _Box | None:
    """Both boxes in one; it can come out inside out, which overlaps nothing."""
    if box is None or other is None:
        return box or other
    return (
        max(box[0], other[0]),
        max(box[1], other[1]),
        min(box[2], other[2]),
        min(box[3], other[3]),
    )


def _collect_clips(
    pdfium_c,
    objects,
    matrix,
    inherited: tuple[_Box | None, bool],
    depth: int,
    found: dict,
    budget: list[int],
) -> None:
    """Add each clipped text object's page-space clip to *found*, its forms' clips included."""
    for obj in objects:
        kind = pdfium_c.FPDFPageObj_GetType(obj)
        if kind not in (pdfium_c.FPDF_PAGEOBJ_FORM, pdfium_c.FPDF_PAGEOBJ_TEXT):
            continue
        own, shaped = _clip_box(pdfium_c, obj, budget)
        if own is not None and matrix:
            own = _transform_box(matrix, own)
        clip = (_intersection(inherited[0], own), inherited[1] or shaped)
        if kind == pdfium_c.FPDF_PAGEOBJ_FORM:
            if depth >= _SCAN_PAGE_MAX_FORM_DEPTH:
                continue
            own_matrix = _object_matrix(pdfium_c, obj)
            if own_matrix is None:
                continue
            children = [
                pdfium_c.FPDFFormObj_GetObject(obj, index)
                for index in range(pdfium_c.FPDFFormObj_CountObjects(obj))
            ]
            _collect_clips(
                pdfium_c, children, _compose(own_matrix, matrix), clip, depth + 1, found, budget
            )
        elif kind == pdfium_c.FPDF_PAGEOBJ_TEXT and clip[0] is not None:
            found[_object_address(obj)] = clip


def _outside_their_clips(
    pdfium_c, page, items: list, *, clips: dict | None = None
) -> list[tuple[tuple, _Box]]:
    """The ``(entry, box)`` *items* a clip may hide: box next to nothing inside, or shaped."""
    if not items:
        return []
    if clips is None:
        clips = {}
        top = [
            pdfium_c.FPDFPage_GetObject(page.raw, index)
            for index in range(pdfium_c.FPDFPage_CountObjects(page.raw))
        ]
        _collect_clips(pdfium_c, top, None, (None, False), 0, clips, [_HIDDEN_TEXT_MAX_CLIP_POINTS])
    if not clips:
        return []
    outside = []
    for entry, box in items:
        clip, shaped = clips.get(_object_address(entry[1]), (None, False))
        if clip is None:
            continue
        area = (box[2] - box[0]) * (box[3] - box[1])
        width = min(box[2], clip[2]) - max(box[0], clip[0])
        height = min(box[3], clip[3]) - max(box[1], clip[1])
        inside = width * height if width > 0 and height > 0 else 0.0
        if area > 0 and (shaped or inside <= _HIDDEN_TEXT_MAX_CLIP_SHARE * area):
            outside.append((entry, box))
    return outside


def _clipped_away(
    pdfium_c, page, outside: list, crop_box: tuple[float, float, float, float]
) -> list[tuple[tuple, str, _Box]]:
    """The *outside* entries that draw nothing rendered alone in black (the clipped reason)."""
    set_active = getattr(pdfium_c, "FPDFPageObj_SetIsActive", None)
    set_fill = getattr(pdfium_c, "FPDFPageObj_SetFillColor", None)
    if set_active is None or set_fill is None:
        return []
    from PIL import Image

    item_ids = {_object_address(entry[1]) for entry, _box in outside}
    others = [
        obj
        for obj, _kind, _box in _paint_order(pdfium_c, page)
        if _object_address(obj) not in item_ids
    ]
    saved_fills = []
    try:
        for entry, _box in outside:
            rgba = _fill_rgba(pdfium_c, entry[1])
            if rgba is not None:
                saved_fills.append((entry[1], rgba))
                set_fill(entry[1], 0, 0, 0, 255)
        for obj in others:
            set_active(obj, False)
        alone = _render_rgb(page)
    except Exception:  # noqa: BLE001 - no render, no evidence: the text stays
        logger.debug("Render for the clipped-text check failed", exc_info=True)
        return []
    finally:
        for obj in others:
            set_active(obj, True)
        for obj, rgba in saved_fills:
            set_fill(obj, *rgba)
    ink = _changed_pixels(alone, Image.new("RGB", alone.size, (255, 255, 255)))
    rotation = _page_rotation(page)
    found = []
    for entry, box in outside:
        if not ink.crop(_pixel_area(box, crop_box, rotation, alone.size)).histogram()[255]:
            found.append((entry, "clipped", box))
    return found


def _painted_over(
    pdfium_c, page, covered: list, crop_box: tuple[float, float, float, float]
) -> list[tuple[tuple, str, _Box]]:
    """The *covered* entries the page looks the same without (the covered reason)."""
    set_active = getattr(pdfium_c, "FPDFPageObj_SetIsActive", None)
    if set_active is None:
        return []
    try:
        shown = _render_rgb(page)
        try:
            for entry, _box, _by_vector in covered:
                set_active(entry[1], False)
            bare = _render_rgb(page)
        finally:
            for entry, _box, _by_vector in covered:
                set_active(entry[1], True)
    except Exception:  # noqa: BLE001 - no render, no evidence: the text stays
        logger.debug("Render for the covered-text check failed", exc_info=True)
        return []
    shows = _changed_pixels(shown, bare)
    rotation = _page_rotation(page)
    unchanged = []
    for entry, box, by_vector in covered:
        area = _pixel_area(box, crop_box, rotation, bare.size)
        limit = _HIDDEN_TEXT_MAX_SHOWN_SHARE * (area[2] - area[0]) * (area[3] - area[1])
        if shows.crop(area).histogram()[255] > limit:
            continue
        if not by_vector and not _is_blank(bare.crop(area), limit):
            continue
        unchanged.append((entry, box))
    if not unchanged:
        return []
    return [
        (entry, "covered", box)
        for entry, box in _without_printed_shape(pdfium_c, page, unchanged, crop_box)
    ]


def _is_blank(image, limit: float) -> bool:
    """Whether at most *limit* pixels of *image* differ from its most common colour."""
    from PIL import Image

    colours = image.getcolors(image.size[0] * image.size[1])
    if not colours:
        return False
    plain = Image.new("RGB", image.size, max(colours)[1])
    return _changed_pixels(image, plain).histogram()[255] <= limit


def _without_printed_shape(
    pdfium_c, page, items: list, crop_box: tuple[float, float, float, float]
) -> list[tuple[tuple, _Box]]:
    """The ``(entry, box)`` *items* that draw glyphs, none of which the page prints without them.

    The page is rendered without the items, and with only the items, in opaque
    black. An item is printed when at least :data:`_HIDDEN_TEXT_MIN_GLYPHS_ON_INK`
    of its glyph pixels lie on ink and at least
    :data:`_HIDDEN_TEXT_MIN_INK_NEAR_GLYPHS` of the ink in its box lies within a
    pixel of a glyph: outlines of the same words, or a picture of them. Ink is what
    differs from the most common colour around the box. An item that draws nothing
    on its own stays: its font may just be missing here.
    """
    from PIL import Image, ImageChops, ImageFilter

    set_active = getattr(pdfium_c, "FPDFPageObj_SetIsActive", None)
    set_fill = getattr(pdfium_c, "FPDFPageObj_SetFillColor", None)
    if set_active is None or set_fill is None:
        return []
    item_ids = {_object_address(entry[1]) for entry, _box in items}
    others = [
        obj
        for obj, _kind, _box in _paint_order(pdfium_c, page)
        if _object_address(obj) not in item_ids
    ]
    scale = _shape_render_scale(page)
    saved_fills = []
    try:
        for entry, _box in items:
            set_active(entry[1], False)
        bare = page.render(scale=scale).to_pil().convert("RGB")
        for entry, _box in items:
            set_active(entry[1], True)
            rgba = _fill_rgba(pdfium_c, entry[1])
            if rgba is not None:
                saved_fills.append((entry[1], rgba))
                set_fill(entry[1], 0, 0, 0, 255)
        for obj in others:
            set_active(obj, False)
        alone = page.render(scale=scale).to_pil().convert("RGB")
    except Exception:  # noqa: BLE001 - no render, no evidence: the text stays
        logger.debug("Render for the printed-shape check failed", exc_info=True)
        return []
    finally:
        for obj in others:
            set_active(obj, True)
        for entry, _box in items:
            set_active(entry[1], True)
        for obj, rgba in saved_fills:
            set_fill(obj, *rgba)
    glyphs = _changed_pixels(alone, Image.new("RGB", alone.size, (255, 255, 255)))
    width, height = bare.size
    rotation = _page_rotation(page)
    kept = []
    for entry, box in items:
        area = left, top, right, bottom = _pixel_area(box, crop_box, rotation, bare.size)
        shape = glyphs.crop(area)
        glyph_pixels = shape.histogram()[255]
        if not glyph_pixels:
            continue
        margin = max(bottom - top, _HIDDEN_TEXT_MIN_PAPER_MARGIN_PX)
        around = bare.crop(
            (
                max(0, left - margin),
                max(0, top - margin),
                min(width, right + margin),
                min(height, bottom + margin),
            )
        )
        colours = around.getcolors(around.size[0] * around.size[1])
        paper = max(colours)[1] if colours else (255, 255, 255)
        in_box = bare.crop(area)
        ink = _changed_pixels(in_box, Image.new("RGB", in_box.size, paper))
        near = (
            glyphs.crop((left - 1, top - 1, right + 1, bottom + 1))
            .filter(ImageFilter.MaxFilter(3))
            .crop((1, 1, right - left + 1, bottom - top + 1))
        )
        shared = ImageChops.multiply(shape, ink).histogram()[255]
        if (
            shared >= _HIDDEN_TEXT_MIN_GLYPHS_ON_INK * glyph_pixels
            and ImageChops.multiply(near, ink).histogram()[255]
            >= _HIDDEN_TEXT_MIN_INK_NEAR_GLYPHS * ink.histogram()[255]
        ):
            continue
        kept.append((entry, box))
    return kept


def _shape_render_scale(page) -> float:
    """The glyph-shape render scale, lowered so the page's long side stays under the pixel cap."""
    width, height = map(float, page.get_size())
    return min(
        _HIDDEN_TEXT_SHAPE_RENDER_SCALE, _HIDDEN_TEXT_MAX_SHAPE_RENDER_PX / max(width, height, 1.0)
    )


def _render_scale(page) -> float:
    """The hidden-text render scale, lowered so the page's long side stays under the pixel cap."""
    width, height = map(float, page.get_size())
    return min(_HIDDEN_TEXT_RENDER_SCALE, _HIDDEN_TEXT_MAX_RENDER_PX / max(width, height, 1.0))


def _render_rgb(page):
    return page.render(scale=_render_scale(page)).to_pil().convert("RGB")


def _changed_pixels(image, base, tolerance: int = _HIDDEN_TEXT_BACKGROUND_TOLERANCE) -> Image.Image:
    """An 8-bit mask: 255 where *image* differs from *base* beyond *tolerance* on a channel."""
    from PIL import ImageChops

    red, green, blue = ImageChops.difference(image, base).split()
    worst = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    return worst.point(lambda value: 255 if value > tolerance else 0)


def _hidden_text_details(pdfium_c, page, hidden: list) -> list[tuple]:
    """``("hidden_text", entry, page-space box, text)`` for each hidden entry."""
    textpage = page.get_textpage()
    try:
        return [
            (
                "hidden_text",
                entry,
                box,
                " ".join(_text_object_text(pdfium_c, entry[1], textpage).split()),
            )
            for entry, _reason, box in hidden
        ]
    finally:
        textpage.close()


def _remove_objects(pdfium_c, page, found: list, outcomes: list[bool] | None = None) -> None:
    """Remove the ``(parent, object)`` entries in *found* from *page*.

    *outcomes*, when given, gets one bool per entry: whether it was removed.
    """
    remove_from_form = getattr(pdfium_c, "FPDFFormObj_RemoveObject", None)
    for parent, obj in found:
        if parent is None:
            removed = pdfium_c.FPDFPage_RemoveObject(page.raw, obj)
        elif remove_from_form is not None:
            removed = remove_from_form(parent, obj)
        else:
            removed = False
        if outcomes is not None:
            outcomes.append(bool(removed))
        if removed:
            # Removal hands the object to the caller.
            pdfium_c.FPDFPageObj_Destroy(obj)


# A change to what the strip removes moves the document layer's glyph
# indexes: bump WATERMARK_RULE or LINE_NUMBER_RULE in bibr.document.model.
def _find_furniture(
    page,
    *,
    watermark_text: bool = True,
    details: list | None = None,
    walk: list | None = None,
    scan: _PageObjectScan | None = None,
    text_boxes_out: dict[int, _Box | None] | None = None,
    min_clean_pairs: float = _LINE_NUMBER_MIN_CLEAN_PAIRS,
) -> tuple[list, list[str], list, int]:
    """The watermark entries, their strings, the line-number entries and the text-object count.

    Nothing is removed. Entries are ``(parent, object, matrix)`` as collected
    by ``_collect_text_objects``; the strings are only read when
    *watermark_text* is set. *details*, when given, gets ``(kind, entry, box,
    text)`` for every returned watermark and line-number entry: ``kind`` is
    ``"watermark"`` or ``"line_number"``, ``box`` the object's page-space box
    (PDF points, y up; None when pdfium has none) and ``text`` its string.
    *walk*, when given, gets every entry collected.
    """
    import pypdfium2.raw as pdfium_c

    if scan is not None:
        objects = list(scan.text_objects)
    else:
        objects = []
        top_level = [
            pdfium_c.FPDFPage_GetObject(page.raw, index)
            for index in range(pdfium_c.FPDFPage_CountObjects(page.raw))
        ]
        _collect_text_objects(pdfium_c, top_level, None, None, 0, objects)
    if walk is not None:
        walk.extend(objects)
    watermarks = []
    candidates = []
    boxes: list[_Box | None] = []
    page_left, _, page_right, _ = _page_crop_box(page)
    numbered = _page_rotation(page) == 0
    for entry in objects:
        _parent, obj, matrix = entry
        own = _object_matrix(pdfium_c, obj)
        if own is not None and _is_watermark_text(pdfium_c, obj, _compose(own, matrix)):
            watermarks.append(entry)
            boxes.append(None)
            continue
        bounds = _object_bounds(pdfium_c, obj)
        box = None if bounds is None else _transform_box(matrix, bounds) if matrix else bounds
        boxes.append(box)
        if text_boxes_out is not None:
            text_boxes_out[id(entry)] = box
        if numbered and box is not None and _line_number_candidate(box, page_left, page_right):
            candidates.append((len(boxes) - 1, box))
    read_watermarks = watermark_text and bool(watermarks)
    if not read_watermarks and len(candidates) < _LINE_NUMBER_MIN_COUNT:
        _extend_details(
            details, lambda: _watermark_details(pdfium_c, watermarks, [""] * len(watermarks))
        )
        return watermarks, [], [], len(objects)
    texts: list[str] = []
    watermark_texts: list[str] = []
    numbers: list[tuple[int, _Box]] = []
    number_entries: list[list[int]] = []
    number_texts: list[str] = []
    # The strings need a text page of the unstripped page; only pages that
    # carry a watermark or enough margin candidates pay for it.
    textpage = page.get_textpage()
    try:
        if read_watermarks:
            for _parent, obj, _matrix in watermarks:
                text = " ".join(_text_object_text(pdfium_c, obj, textpage).split())
                watermark_texts.append(text)
                if text:
                    texts.append(text)
        if len(candidates) >= _LINE_NUMBER_MIN_COUNT:
            digits = []
            for index, candidate_box in candidates:
                text = _text_object_text(pdfium_c, objects[index][1], textpage).strip()
                if _LINE_NUMBER_RE.fullmatch(text):
                    digits.append((index, candidate_box, text))
            for parts, number_box, text in _joined_digits(digits):
                numbers.append((int(text), number_box))
                number_entries.append(parts)
                number_texts.append(text)
    finally:
        textpage.close()
    line_numbers: list = []
    column: set[int] = set()
    if len(numbers) >= _LINE_NUMBER_MIN_COUNT:
        taken = {index for parts in number_entries for index in parts}
        others = [box for index, box in enumerate(boxes) if box is not None and index not in taken]
        column = _line_number_column(numbers, others, page_left, page_right, min_clean_pairs)
        line_numbers = [objects[index] for i in sorted(column) for index in number_entries[i]]
    if details is not None:
        if len(watermark_texts) != len(watermarks):
            watermark_texts = [""] * len(watermarks)

        def found() -> list[tuple]:
            numbered = [
                ("line_number", objects[number_entries[i][0]], numbers[i][1], number_texts[i])
                for i in sorted(column)
            ]
            return _watermark_details(pdfium_c, watermarks, watermark_texts) + numbered

        _extend_details(details, found)
    return watermarks, texts, line_numbers, len(objects)


def _watermark_details(pdfium_c, watermarks: list, texts: list[str]) -> list[tuple]:
    """``("watermark", entry, page-space box, text)`` for each watermark entry."""
    details = []
    for entry, text in zip(watermarks, texts, strict=True):
        _parent, obj, matrix = entry
        bounds = _object_bounds(pdfium_c, obj)
        box = None if bounds is None else _transform_box(matrix, bounds) if matrix else bounds
        details.append(("watermark", entry, box, text))
    return details


def _furniture_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:500]


def _extend_details(details: list | None, build) -> None:
    """Append ``build()``'s furniture details to *details*.

    The details are bookkeeping for the document layer, so a failure to read
    them never stops the scan: *details* then holds a single ``("error",
    None, None, message)`` entry.
    """
    if details is None:
        return
    try:
        found = list(build())
    except Exception as exc:  # noqa: BLE001 - bookkeeping never costs the furniture scan
        logger.debug("Could not describe the page furniture", exc_info=True)
        details[:] = [("error", None, None, _furniture_error(exc))]
        return
    details.extend(found)


def _removed_furniture(entries: list, outcomes: list[bool], details: list) -> list[tuple]:
    """``(kind, box, text)`` of each removed entry, or one ``("error", None, message)``."""
    try:
        for kind, _entry, _box, text in details:
            if kind == "error":
                return [("error", None, text)]
        removed = {id(entry) for entry, ok in zip(entries, outcomes, strict=True) if ok}
        return [(kind, box, text) for kind, entry, box, text in details if id(entry) in removed]
    except Exception as exc:  # noqa: BLE001 - bookkeeping never costs the removal
        logger.debug("Could not record the removed furniture", exc_info=True)
        return [("error", None, _furniture_error(exc))]


def _column_edges(entries: list, boxes: dict[int, _Box | None], page) -> dict[str, float]:
    """How far the line numbers of *entries* reach in from the left and the right of *page*."""
    page_left, _, page_right, _ = _page_crop_box(page)
    edges: dict[str, float] = {}
    for entry in entries:
        box = boxes[id(entry)]
        if box is None:
            continue
        side = _number_side(box, page_left, page_right)
        reach = box[2] - page_left if side == "left" else page_right - box[0]
        edges[side] = max(edges.get(side, 0.0), reach)
    return edges


def _shares_the_margin(
    side: str, reach: float, entries: list, boxes: dict[int, _Box | None], page
) -> bool:
    """Whether other text of *page* stands as far out as the numbers of *entries* on *side*."""
    page_left, _, page_right, _ = _page_crop_box(page)
    numbers = {id(entry) for entry in entries}
    return any(
        (box[0] - page_left if side == "left" else page_right - box[2]) < reach - 1.0
        for key, box in boxes.items()
        if key not in numbers
        and box is not None
        # Not empty, and no stamp that runs up the page.
        and box[2] - box[0] > 0.5
        and 0.5 < box[3] - box[1] <= _LINE_NUMBER_MAX_HEIGHT_PT
    )


def _number_side(box: _Box, page_left: float, page_right: float) -> str:
    return "left" if box[2] <= (page_left + page_right) / 2.0 else "right"


# The line-number columns of the documents already checked. Callers hold
# ``pdfium_lock``.
_LINE_NUMBER_COLUMNS: weakref.WeakKeyDictionary[object, list[dict[str, float]]] = (
    weakref.WeakKeyDictionary()
)
# The same by the index of the page, each with its numbers by side, from the top down.
_LINE_NUMBER_PAGES: weakref.WeakKeyDictionary[
    object, dict[int, tuple[dict[str, float], dict[str, list[int]]]]
] = weakref.WeakKeyDictionary()


def _line_number_columns(pdf) -> list[dict[str, float]]:
    """Where the pages of *pdf* have their line numbers, as :func:`_column_edges` gives it.

    Nothing unless at least _LINE_NUMBER_MIN_PAGES pages and
    _LINE_NUMBER_MIN_PAGE_SHARE of the pages with text are numbered, or the
    numbers count on over the front pages (_front_run). Pages are
    loaded fresh, so the check sees them unstripped; a page that fails to load
    or scan is skipped.
    """
    columns = _LINE_NUMBER_COLUMNS.get(pdf)
    if columns is not None:
        return columns
    columns = []
    pages: dict[int, tuple[dict[str, float], dict[str, list[int]]]] = {}
    far_in: list[tuple[dict[str, float], str]] = []
    shared = 0
    with_text = 0
    for index in range(len(pdf)):
        try:
            page = pdf[index]
        except Exception:  # noqa: BLE001 - a broken page only drops out of the count
            logger.debug("Line-number scan could not load page %d", index, exc_info=True)
            continue
        try:
            boxes: dict[int, _Box | None] = {}
            details: list = []
            _watermarks, _texts, line_numbers, n_text = _find_furniture(
                page, watermark_text=False, details=details, text_boxes_out=boxes
            )
            if line_numbers:
                edges = _column_edges(line_numbers, boxes, page)
                columns.append(edges)
                pages[index] = (edges, _column_values(details, page))
                page_left, _, page_right, _ = _page_crop_box(page)
                for side, reach in edges.items():
                    if reach > _LINE_NUMBER_NEAR_MARGIN * (page_right - page_left):
                        far_in.append((edges, side))
                        shared += _shares_the_margin(side, reach, line_numbers, boxes, page)
        except Exception:  # noqa: BLE001
            logger.debug("Line-number scan failed on page %d", index, exc_info=True)
            continue
        finally:
            page.close()
        with_text += n_text > 0
    if shared > _LINE_NUMBER_MAX_SHARED * len(far_in):
        for edges, side in far_in:
            del edges[side]
        columns = [edges for edges in columns if edges]
    if len(columns) < max(_LINE_NUMBER_MIN_PAGES, _LINE_NUMBER_MIN_PAGE_SHARE * with_text):
        columns = _front_run(pages)
    _LINE_NUMBER_COLUMNS[pdf] = columns
    _LINE_NUMBER_PAGES[pdf] = pages if columns else {}
    return columns


def _front_run(
    pages: Mapping[int, tuple[dict[str, float], dict[str, list[int]]]],
) -> list[dict[str, float]]:
    """The columns of the front pages whose numbers count on from page to page, if enough do."""
    first = min(pages, default=_LINE_NUMBER_FRONT_PAGES)
    if first >= _LINE_NUMBER_FRONT_PAGES:
        return []
    for side in pages[first][0]:
        run: list[dict[str, float]] = []
        last = None
        index = first
        while index in pages and side in pages[index][0]:
            edges, by_side = pages[index]
            values = by_side[side]
            if last is not None and not 0 < values[0] - last <= max(_LINE_NUMBER_STEPS):
                break
            run.append(edges)
            last = values[-1]
            index += 1
        if len(run) >= _LINE_NUMBER_MIN_RUN:
            return run
    return []


def _column_values(details: list, page) -> dict[str, list[int]]:
    """The line numbers in *details* (see _find_furniture) by side, from the top down."""
    page_left, _, page_right, _ = _page_crop_box(page)
    numbers = [(box, text) for kind, _entry, box, text in details if kind == "line_number"]
    values: dict[str, list[int]] = {"left": [], "right": []}
    for box, text in sorted(numbers, key=lambda number: -(number[0][1] + number[0][3])):
        values[_number_side(box, page_left, page_right)].append(int(text))
    return values


def _shared_sides(edges: Mapping[str, float], columns: list[dict[str, float]]) -> set[str]:
    """The sides on which a page with these *edges* has its numbers where the *columns* are."""
    enough = max(_LINE_NUMBER_MIN_PAGES, _LINE_NUMBER_MIN_SAME_SHARE * len(columns))
    return {
        side
        for side, edge in edges.items()
        if sum(
            abs(other[side] - edge) <= _LINE_NUMBER_SAME_EDGE_PT
            for other in columns
            if side in other
        )
        >= enough
    }


def _with_the_document(entries: list, boxes: dict[int, _Box | None], page) -> list:
    """The line numbers of *entries* that stand where other pages of the document have theirs."""
    pdf = getattr(page, "pdf", None)
    columns = _line_number_columns(pdf) if entries and pdf is not None else []
    sides = _shared_sides(_column_edges(entries, boxes, page), columns)
    page_left, _, page_right, _ = _page_crop_box(page)
    return [
        entry
        for entry in entries
        if (box := boxes[id(entry)]) is not None
        and _number_side(box, page_left, page_right) in sides
    ]


class _MarginNumber(NamedTuple):
    value: int
    box: _Box
    entries: list  # its text objects: one, or one for each digit
    text: str


class _ShortPages(NamedTuple):
    """The pages of a numbered document whose line numbers are too few for a column."""

    step: int
    places: dict[str, list[float]]  # how far the document's numbers reach in, by side, in order
    counts: dict[int, set[int]]  # the first number of each such page, and how many it has


_NO_SHORT_PAGES = _ShortPages(1, {}, {})
_LINE_NUMBER_SHORT_PAGES: weakref.WeakKeyDictionary[object, _ShortPages] = (
    weakref.WeakKeyDictionary()
)


def _short_pages(pdf) -> _ShortPages:
    """The pages of *pdf* whose few numbers go on with those of the pages around them.

    A document without line numbers costs a look at three of its pages. Callers hold
    ``pdfium_lock``.
    """
    short = _LINE_NUMBER_SHORT_PAGES.get(pdf)
    if short is None:
        columns = _line_number_columns(pdf) if _looks_numbered(pdf) else []
        short = _read_short_pages(pdf, columns) if columns else _NO_SHORT_PAGES
        _LINE_NUMBER_SHORT_PAGES[pdf] = short
    return short


def _looks_numbered(pdf) -> bool:
    if (columns := _LINE_NUMBER_COLUMNS.get(pdf)) is not None:
        return bool(columns)
    looks = {int(share * len(pdf)) for share in _LINE_NUMBER_SAMPLE}
    looks.add(min(_LINE_NUMBER_FRONT_PAGES, len(pdf)) - 1)
    for index in sorted(looks):
        try:
            page = pdf[index]
            try:
                if _find_furniture(page, watermark_text=False)[2]:
                    return True
            finally:
                page.close()
        except Exception:  # noqa: BLE001 - a broken page says nothing
            logger.debug("Line-number look at page %d failed", index, exc_info=True)
    return False


def _read_short_pages(pdf, columns: list[dict[str, float]]) -> _ShortPages:
    pages = _LINE_NUMBER_PAGES[pdf]
    places: dict[str, list[float]] = {"left": [], "right": []}
    read: dict[int, list[int]] = {}  # the line numbers of each page, from the top down
    for index, (edges, by_side) in pages.items():
        shared = sorted(_shared_sides(edges, columns))
        for side in shared:
            bisect.insort(places[side], edges[side])
        if numbers := [value for side in shared for value in by_side[side]]:
            read[index] = numbers
    # A cover page can have wider margins, and its numbers stand further out than the others.
    for side, reach in pages[0][0].items() if 0 in pages else ():
        if places[side] and reach < places[side][0]:
            places[side].insert(0, reach)
    others: dict[int, list[int]] = {}  # the numbers at their places on the other pages
    for index in range(len(pdf)):
        if index in read:
            continue
        try:
            page = pdf[index]
            try:
                has_column, numbers = _numbers_at(places, page)
            finally:
                page.close()
        except Exception:  # noqa: BLE001 - a broken page has none
            logger.debug("Line-number scan failed on page %d", index, exc_info=True)
            continue
        if numbers:
            (read if has_column else others)[index] = numbers
    if not read:
        return _NO_SHORT_PAGES
    steps = Counter(lower - upper for values in read.values() for upper, lower in pairwise(values))
    step = next((step for step, _ in steps.most_common() if step in _LINE_NUMBER_STEPS), 1)
    counted = _counted_pages(read, others, step, pages.keys())
    counts: dict[int, set[int]] = {}
    for index in others.keys() & counted.keys():
        counts.setdefault(counted[index][0], set()).add(len(counted[index]))
    return _ShortPages(step, places, counts)


def _counted_pages(
    read: dict[int, list[int]], others: dict[int, list[int]], step: int, columns: Collection[int]
) -> dict[int, list[int]]:
    """*read*, the line numbers of the pages with a column, and those among the *others*.

    The numbers of the *others* count lines where they go on from the page before or lead
    up to the page behind. Before the first page of *read*, and where the pages of *read*
    begin with the first number, they do so too. *columns* are the pages with a column,
    also where it stands elsewhere than in the document.
    """
    counted = dict(read)
    order = sorted(read.keys() | others.keys())
    for way in (1, -1):
        following: int | None = None
        for index in order[::way]:
            if index not in counted and following is not None:
                numbers = others[index][::way]
                if at := _counting_on(numbers, following, way * step):
                    counted[index] = [numbers[n] for n in at][::way]
            if index in counted:
                following = counted[index][-1 if way > 0 else 0] + way * step
    restarts = 2 * sum(numbers[0] in (1, step) for numbers in read.values()) > len(read)
    begin = min(read)
    for index, numbers in others.items():
        if index in counted or not (restarts or index < begin):
            continue
        at = max((_counting_on(numbers, first, step) for first in (1, step)), key=len)
        # Enough of them for a column, but none was found: the entries of a list.
        is_list = len(at) >= _LINE_NUMBER_MIN_COUNT and index not in columns
        if len(at) > (0 if restarts else 1) and not is_list:
            counted[index] = [numbers[n] for n in at]
    return counted


def _numbers_at(places: dict[str, list[float]], page) -> tuple[bool, list[int]]:
    """Whether *page* has a column of line numbers, and the numbers at their *places* on it."""
    boxes: dict[int, _Box | None] = {}
    entries: list = []
    found = _find_furniture(
        page,
        watermark_text=False,
        walk=entries,
        text_boxes_out=boxes,
        min_clean_pairs=_LINE_NUMBER_MIN_CLEAN_PAIRS_NUMBERED,
    )[2]
    column = {id(entry) for entry in _with_the_document(found, boxes, page)}
    numbers = _margin_numbers(page, entries, boxes, places)
    if column:
        numbers = [number for number in numbers if id(number.entries[0]) in column]
    return bool(column and numbers), [number.value for number in numbers]


def _counting_on(values: Sequence[int], first: int, step: int) -> list[int]:
    """Where the numbers that count on from *first* stand in *values*, a few left out perhaps."""
    found: list[int] = []
    for n, value in enumerate(values):
        ahead = value - (values[found[-1]] if found else first)
        most = 1 + _LINE_NUMBER_MAX_MISSING
        if (ahead % step == 0 and 0 < ahead // step <= most) if found else ahead == 0:
            found.append(n)
    return found


def _margin_numbers(
    page, entries: list, boxes: dict[int, _Box | None], places: dict[str, list[float]]
) -> list[_MarginNumber]:
    """The numbers of *page* at the *places* of the document's line numbers, from the top down."""
    import pypdfium2.raw as pdfium_c

    page_left, _, page_right, _ = _page_crop_box(page)
    found = [
        (entry, box)
        for entry in entries
        if (box := boxes.get(id(entry))) is not None
        and _line_number_candidate(box, page_left, page_right)
    ]
    if not found or _page_rotation(page) != 0:
        return []
    digits = []
    textpage = page.get_textpage()
    try:
        for index, (entry, box) in enumerate(found):
            text = _text_object_text(pdfium_c, entry[1], textpage).strip()
            if _LINE_NUMBER_RE.fullmatch(text):
                digits.append((index, box, text))
    finally:
        textpage.close()
    numbers = [
        _MarginNumber(int(text), box, [found[index][0] for index in parts], text)
        for parts, box, text in _joined_digits(digits)
        if _is_at_a_place(box, page_left, page_right, places)
    ]
    if len(numbers) > _LINE_NUMBER_MAX_COUNT:
        return []
    return sorted(numbers, key=lambda number: -(number.box[1] + number.box[3]))


def _is_at_a_place(
    box: _Box, page_left: float, page_right: float, places: dict[str, list[float]]
) -> bool:
    side = _number_side(box, page_left, page_right)
    reach = box[2] - page_left if side == "left" else page_right - box[0]
    known = places.get(side, [])
    n = bisect.bisect_left(known, reach - _LINE_NUMBER_SAME_EDGE_PT)
    return n < len(known) and known[n] <= reach + _LINE_NUMBER_SAME_EDGE_PT


def _numbers_beside(
    column: list, page, entries: list, boxes: dict[int, _Box | None], details: list | None
) -> list:
    """The line numbers of *page* that are not in the *column* found there.

    They are all of them where a page has too few for a column (see _short_pages). Beside a
    column they go on from it: set flush left, the numbers from 1000 on reach further in.
    """
    pdf = getattr(page, "pdf", None)
    taken = {id(entry) for entry in column}
    page_left, _, page_right, _ = _page_crop_box(page)
    free = [
        box
        for entry in entries
        if id(entry) not in taken
        and (box := boxes.get(id(entry))) is not None
        and _line_number_candidate(box, page_left, page_right)
    ]
    short = _short_pages(pdf) if pdf is not None and free else _NO_SHORT_PAGES
    if not (short.counts if not column else short.places):
        return []
    if column and not any(_is_at_a_place(box, page_left, page_right, short.places) for box in free):
        return []
    numbers = _margin_numbers(page, entries, boxes, short.places)
    values = [number.value for number in numbers]
    step = short.step
    at = [n for n, number in enumerate(numbers) if id(number.entries[0]) in taken]
    found: list[int] = []
    if at:
        above = _counting_on(values[: at[0]][::-1], values[at[0]] - step, -step)
        below = _counting_on(values[at[-1] + 1 :], values[at[-1]] + step, step)
        found = [at[0] - 1 - n for n in reversed(above)] + [at[-1] + 1 + n for n in below]
    elif not column:
        for first in sorted(short.counts.keys() & set(values)):
            counted = _counting_on(values, first, step)
            if len(counted) in short.counts[first] and len(counted) > len(found):
                found = counted
    left = [numbers[n] for n in found]
    # A column that stands elsewhere on the page than in the document is in the details already.
    known = {id(entry) for _kind, entry, _box, _text in details or ()}
    _extend_details(
        details,
        lambda: [
            ("line_number", number.entries[0], number.box, number.text)
            for number in left
            if id(number.entries[0]) not in known
        ],
    )
    return [entry for number in left for entry in number.entries]


def strip_furniture_objects(
    page,
    furniture: list | None = None,
    walk: list | None = None,
    *,
    page_cache: PageTextCache | None = None,
) -> tuple[list[str], int]:
    """Remove watermark text, manuscript line numbers and hidden text from *page* in memory.

    Returns the removed watermark strings (whitespace-normalised, one per
    object that had text) and the number of line-number objects removed.
    Line numbers are removed only when enough pages of the document have them
    at the same place. Only the loaded page
    changes: nothing is written back, and the callers open the document from
    bytes for their own pass. Operates on a caller-provided (lock-held) page.

    Hidden text objects (see the hidden_text/4 rule above
    :func:`_find_hidden_text`) go on every page.

    *furniture*, when given, gets ``(kind, box, text)`` for every object
    removed: ``kind`` is ``"watermark"``, ``"line_number"`` or
    ``"hidden_text"``, ``box`` its page-space box (PDF points, y up; None
    when pdfium has none) and ``text`` its whitespace-normalised string (the
    digits of a line number).
    Recording them never changes what is removed: when they cannot be read,
    *furniture* gets one ``("error", None, message)`` entry instead.

    *walk*, when given, gets the ``(parent, object, matrix)`` entry of every
    text object left on the page (see :func:`_collect_text_objects`), so the
    document layer need not walk the page again. It stays empty when the
    strip fails.
    """
    import pypdfium2.raw as pdfium_c

    scan = _walk_page_tree(pdfium_c, page)
    details: list | None = [] if furniture is not None else None
    found: list = []
    text_boxes: dict[int, _Box | None] = {}
    watermarks, texts, line_numbers, _n_text = _find_furniture(
        page,
        details=details,
        walk=found,
        scan=scan,
        text_boxes_out=text_boxes,
        min_clean_pairs=_LINE_NUMBER_MIN_CLEAN_PAIRS_NUMBERED,
    )
    line_numbers = _with_the_document(line_numbers, text_boxes, page)
    line_numbers += _numbers_beside(line_numbers, page, found, text_boxes, details)
    entries = watermarks + line_numbers
    taken = {id(entry) for entry in entries}
    try:
        hidden = _find_hidden_text(
            pdfium_c,
            page,
            [e for e in found if id(e) not in taken],
            removed=entries,
            scan=scan,
            text_boxes=text_boxes,
        )
    except Exception:  # noqa: BLE001 - the hidden-text pass never costs the furniture strip
        logger.debug("Hidden-text scan failed; the page keeps its hidden text", exc_info=True)
        hidden = []
    if hidden:
        entries = entries + [entry for entry, _reason, _box in hidden]
        _extend_details(details, lambda: _hidden_text_details(pdfium_c, page, hidden))
    entry_addrs = (
        [_object_address(entry[1]) for entry in entries] if page_cache is not None else None
    )
    outcomes: list[bool] | None = (
        [] if furniture is not None or walk is not None or page_cache is not None else None
    )
    _remove_objects(pdfium_c, page, [(parent, obj) for parent, obj, _ in entries], outcomes)
    if furniture is not None and details is not None and outcomes is not None:
        furniture.extend(_removed_furniture(entries, outcomes, details))
    if walk is not None and outcomes is not None:
        # A removed object is destroyed; its entry must not outlive it.
        removed = {id(entry) for entry, done in zip(entries, outcomes, strict=True) if done}
        walk.extend(entry for entry in found if id(entry) not in removed)
    if page_cache is not None:
        page_cache.setdefault("image_boxes", scan.image_boxes)
        if "image_coverage" not in page_cache:
            page_cache["image_coverage"] = _image_coverage_from_boxes(
                scan.image_boxes, _page_crop_box(page)
            )
        if scan.legacy_math_font_checked and "has_legacy_math_font" not in page_cache:
            page_cache["has_legacy_math_font"] = bool(
                scan.has_legacy_math_font or scan.has_deep_form
            )
        if scan.render_mode_checked and "has_invisible_text" not in page_cache:
            if scan.has_deep_form:
                page_cache["has_invisible_text"] = True
            elif not scan.invisible_text_addrs:
                page_cache["has_invisible_text"] = False
            else:
                removed_addrs = {
                    addr
                    for addr, done in zip(entry_addrs or (), outcomes or (), strict=True)
                    if done and addr is not None
                }
                page_cache["has_invisible_text"] = any(
                    addr not in removed_addrs for addr in scan.invisible_text_addrs
                )
        if "text_parent_scales" not in page_cache:
            parent_scales: dict[int, float] = {}
            for _parent, obj, matrix in found:
                if matrix is not None:
                    addr = _object_address(obj)
                    if addr is not None:
                        pdet = abs(matrix[0] * matrix[3] - matrix[1] * matrix[2])
                        if pdet > 1e-6:
                            parent_scales[addr] = math.sqrt(pdet)
            page_cache["text_parent_scales"] = parent_scales
    return texts, len(line_numbers)


_DEFAULT_STRIP_FURNITURE_OBJECTS = strip_furniture_objects


def open_text_page(
    page,
    watermarks: list[str] | None = None,
    furniture: list | None = None,
    walk: list | None = None,
    *,
    page_cache: PageTextCache | None = None,
):
    """Build *page*'s pdfium text page without its watermark text, line numbers and hidden text.

    Every native-text reader goes through this, so region text, font
    metadata, reference geometry and DOI evidence see the same characters.
    The removed watermark strings are appended to *watermarks* when it is
    given, and the removed objects to *furniture* as ``(kind, box, text)``
    (see :func:`strip_furniture_objects`; a failed pass adds one ``("error",
    None, message)`` entry). *walk* gets the text objects left on the page,
    and stays empty when the pass fails.
    """
    try:
        if page_cache is not None and strip_furniture_objects is _DEFAULT_STRIP_FURNITURE_OBJECTS:
            removed, _line_numbers = strip_furniture_objects(
                page, furniture, walk, page_cache=page_cache
            )
        elif furniture is None and walk is None:
            removed, _line_numbers = strip_furniture_objects(page)
        else:
            removed, _line_numbers = strip_furniture_objects(page, furniture, walk)
    except Exception as exc:  # noqa: BLE001 - never lose the text layer to the furniture pass
        logger.debug("Page furniture removal failed; reading the page as it is", exc_info=True)
        removed = []
        if furniture is not None:
            furniture.append(("error", None, _furniture_error(exc)))
        if walk is not None:
            walk.clear()
    if watermarks is not None:
        watermarks.extend(removed)
    return page.get_textpage()


def _union_area(boxes: list[tuple[float, float, float, float]]) -> float:
    """Exact area of the union of axis-aligned boxes, by vertical slabs."""
    xs = sorted({x for left, _, right, _ in boxes for x in (left, right)})
    total = 0.0
    for x0, x1 in zip(xs, xs[1:], strict=False):
        spans = [(bottom, top) for left, bottom, right, top in boxes if left <= x0 and right >= x1]
        total += _covered_length(spans) * (x1 - x0)
    return total


def _page_image_coverage(page, crop_box: _Box) -> float:
    """Fraction of the CropBox covered by the page's image objects (0..1)."""
    return _cached_image_coverage(page, crop_box, {})


def _cached_image_coverage(page, crop_box: _Box, cache: PageTextCache) -> float:
    if "image_coverage" not in cache:
        cx0, cy0, cx1, cy1 = crop_box
        if (cx1 - cx0) * (cy1 - cy0) <= 0:
            return 0.0
        if "image_boxes" not in cache:
            cache["image_boxes"] = _page_image_boxes(page)
        cache["image_coverage"] = _image_coverage_from_boxes(cache["image_boxes"], crop_box)
    return cache["image_coverage"]


# The invisible-layer rule has one implementation, shared with the document
# layer (bibr.document.harvest), which reads the same facts from its columns:
# _invisible_share, _share_qualifies and _coverage_qualifies. Bump
# INVISIBLE_LAYER_RULE in bibr.document.model when the rule changes.
def _invisible_share(
    n_chars: int,
    code_of: Callable[[int], int],
    is_generated: Callable[[int], bool],
    render_mode_of: Callable[[int], int | None],
) -> float | None:
    """Share of the countable chars drawn in an invisible text render mode.

    Whitespace and the characters PDFium generates (inferred spaces and line
    breaks) are not counted, nor are chars without a text object
    (*render_mode_of* gives None). ``None`` when nothing is countable.
    """
    counted = invisible = 0
    for index in range(n_chars):
        code = code_of(index)
        if code in _UNCOUNTED_CHAR_CODES or (code <= 0x10FFFF and chr(code).isspace()):
            continue
        if is_generated(index):
            continue
        mode = render_mode_of(index)
        if mode is None:
            continue
        counted += 1
        if mode in _INVISIBLE_TEXT_RENDER_MODES:
            invisible += 1
    return invisible / counted if counted else None


def _share_qualifies(share: float | None) -> bool:
    return share is not None and share >= _SCAN_PAGE_MIN_INVISIBLE_SHARE


def _coverage_qualifies(coverage: float) -> bool:
    return coverage >= _SCAN_PAGE_MIN_IMAGE_COVERAGE


_ASCII_WHITESPACE_CODES = frozenset((9, 10, 11, 12, 13, 28, 29, 30, 31, 32))
_ASCII_CHARS = tuple(chr(c) for c in range(128))
_ASCII_WS_TABLE = tuple(c in _ASCII_WHITESPACE_CODES for c in range(128))


def _page_has_invisible_text_objects(page) -> bool | None:
    """Fast O(page-objects) check for whether *page* holds any invisible text object.

    Returns ``False`` when every text object (including inside nested Form
    XObjects up to depth 8) uses a visible render mode, ``True`` when at least
    one uses render mode 3 or 7, and ``None`` when the check cannot be run
    (e.g. a mocked page or PDFium lacking the form-object helpers).
    """
    import pypdfium2.raw as pdfium_c

    page_raw = getattr(page, "raw", None)
    if page_raw is None:
        return None
    count_objs = getattr(pdfium_c, "FPDFPage_CountObjects", None)
    get_obj = getattr(pdfium_c, "FPDFPage_GetObject", None)
    get_type = getattr(pdfium_c, "FPDFPageObj_GetType", None)
    get_render_mode = getattr(pdfium_c, "FPDFTextObj_GetTextRenderMode", None)
    form_count = getattr(pdfium_c, "FPDFFormObj_CountObjects", None)
    form_get = getattr(pdfium_c, "FPDFFormObj_GetObject", None)
    if not (count_objs and get_obj and get_type and get_render_mode and form_count and form_get):
        return None
    type_text = getattr(pdfium_c, "FPDF_PAGEOBJ_TEXT", 1)
    type_form = getattr(pdfium_c, "FPDF_PAGEOBJ_FORM", 5)
    invisible_modes = _INVISIBLE_TEXT_RENDER_MODES
    try:
        n = count_objs(page_raw)
        stack: list[tuple[object, int]] = [(get_obj(page_raw, i), 0) for i in range(n)]
        while stack:
            obj, depth = stack.pop()
            if not obj:
                continue
            otype = get_type(obj)
            if otype == type_text:
                if get_render_mode(obj) in invisible_modes:
                    return True
            elif otype == type_form:
                if depth >= 8:
                    return True
                fn = form_count(obj)
                for j in range(fn):
                    stack.append((form_get(obj, j), depth + 1))
        return False
    except Exception:  # noqa: BLE001
        return None


def _invisible_text_share(
    textpage,
    *,
    codes: list[int] | None = None,
    page=None,
    page_cache: PageTextCache | None = None,
) -> float | None:
    """:func:`_invisible_share` of a text page, read through PDFium.

    Raises when this PDFium build cannot map a character to its text object,
    so the caller keeps the text layer and reports the rule as unavailable.
    """
    import pypdfium2.raw as pdfium_c

    from bibr.ocr.char_styles import text_obj_addr_fn

    text_object_of = getattr(pdfium_c, "FPDFText_GetTextObject", None)
    if text_object_of is None:
        raise RuntimeError("this PDFium build has no FPDFText_GetTextObject")
    if page is not None:
        has_inv = (
            page_cache.get("has_invisible_text")
            if page_cache is not None and "has_invisible_text" in page_cache
            else _page_has_invisible_text_objects(page)
        )
        if page_cache is not None and has_inv is not None:
            page_cache["has_invisible_text"] = has_inv
        if has_inv is False:
            return 0.0 if textpage.count_chars() > 0 else None

    import pypdfium2 as pdfium

    is_generated = getattr(pdfium_c, "FPDFText_IsGenerated", None)
    get_render_mode = pdfium_c.FPDFTextObj_GetTextRenderMode
    get_unicode = pdfium_c.FPDFText_GetUnicode
    get_obj_addr = (
        text_obj_addr_fn(text_object_of) if isinstance(textpage, pdfium.PdfTextPage) else None
    )
    handle = textpage.raw
    n_chars = textpage.count_chars()
    if codes is not None and len(codes) != n_chars:
        codes = None
    uncounted = _UNCOUNTED_CHAR_CODES
    ascii_ws = _ASCII_WHITESPACE_CODES
    invisible_modes = _INVISIBLE_TEXT_RENDER_MODES
    obj_invisible: dict[int, bool] = {}

    counted = invisible = 0
    for index in range(n_chars):
        code = codes[index] if codes is not None else get_unicode(handle, index)
        if code < 128:
            if code in ascii_ws or code in uncounted:
                continue
        elif code in uncounted or (code <= 0x10FFFF and chr(code).isspace()):
            continue
        if is_generated is not None and is_generated(handle, index) == 1:
            continue
        if get_obj_addr is not None:
            addr = get_obj_addr(handle, index) or 0
            if not addr:
                continue
            counted += 1
            is_inv = obj_invisible.get(addr)
            if is_inv is None:
                obj = text_object_of(handle, index)
                is_inv = bool(obj and get_render_mode(obj) in invisible_modes)
                obj_invisible[addr] = is_inv
            if is_inv:
                invisible += 1
        else:
            obj = text_object_of(handle, index)
            if not obj:
                continue
            counted += 1
            if get_render_mode(obj) in invisible_modes:
                invisible += 1
    return invisible / counted if counted else None


def _cached_invisible_share(page, textpage, cache: PageTextCache) -> float | None:
    if "invisible_share" not in cache:
        cache["invisible_share"] = _invisible_text_share(
            textpage, codes=cache.get("codes"), page=page, page_cache=cache
        )
    return cache["invisible_share"]


def _is_invisible_text_layer_page_cached(
    page,
    textpage,
    crop_box: _Box,
    page_cache: PageTextCache | None,
) -> bool:
    cache: PageTextCache = {} if page_cache is None else page_cache
    if not _coverage_qualifies(_cached_image_coverage(page, crop_box, cache)):
        return False
    return _share_qualifies(_cached_invisible_share(page, textpage, cache))


def _is_invisible_text_layer_page(
    page,
    textpage,
    crop_box: tuple[float, float, float, float],
) -> bool:
    """True when the page is a scan whose text layer is a hidden OCR layer.

    Images cover at least :data:`_SCAN_PAGE_MIN_IMAGE_COVERAGE` of the CropBox
    and at least :data:`_SCAN_PAGE_MIN_INVISIBLE_SHARE` of the characters are
    invisible (render mode 3 or 7). A born-digital page with a background image
    keeps its visible text, and a figure-sized image never qualifies. Operates
    on a caller-provided (lock-held) page and textpage.
    """
    return _is_invisible_text_layer_page_cached(page, textpage, crop_box, None)


def fill_regions_from_native_text(
    pdf_bytes: bytes,
    pages_regions: list[list[dict]],
    *,
    min_chars: int,
    eligible_labels: frozenset[str] = DEFAULT_ELIGIBLE_LABELS,
    min_printable_ratio: float = 0.85,
) -> list[list[dict]]:
    """Pre-fill region ``content`` from the PDF's native text layer where possible.

    Mutates regions in-place and also returns the same list for chaining.

    A region is eligible iff:
      - ``region["label"]`` ∈ *eligible_labels*,
      - the PDF has a text layer covering this region with
        ``len(native_text.strip()) >= min_chars`` (except short heading-like
        labels such as ``doc_title`` / ``paragraph_title``, which use a lower
        native-text threshold so headings like ``Method`` do not fall through
        to OCR), and
      - the extracted text passes the corruption gate (see
        :func:`_is_native_text_usable`) — this rejects pages with a broken
        CID-to-Unicode map (mojibake, ``(cid:N)`` artifacts, U+FFFD-heavy
        text) so they fall back to OCR instead of ingesting garbage.

    Filled regions gain ``region["_native_text_used"] = True`` and have their
    ``content`` set to the extracted native text (unstripped). The downstream
    OCR stage detects this flag and skips the GLM-OCR call for such regions.

    The document is opened once and all pages are processed under a single
    acquisition of :data:`pdfium_lock`, avoiding the overhead of 300+ open/
    close cycles for a typical 15-page paper with ~20 regions per page.

    Parameters
    ----------
    pdf_bytes : bytes
        Raw PDF file bytes.
    pages_regions : list[list[dict]]
        Per-page list of region dicts as produced by the layout detector.
        Each region is expected to carry ``label`` and ``bbox_2d`` keys.
    min_chars : int
        Minimum stripped character count for a region to be pre-filled.
    eligible_labels : frozenset[str]
        Labels eligible for native-text pre-fill. Defaults to text-flavored
        labels — tables, formulas, and figures always go to OCR.
    min_printable_ratio : float
        Minimum fraction of "reasonable" characters (letters/digits/
        punctuation/whitespace/math symbols, any script) required for the
        extracted text to be trusted. See :data:`bibr.config.OcrOptions.
        native_text_min_printable_ratio`.

    Returns
    -------
    list[list[dict]]
        The same *pages_regions* list, mutated in place.
    """
    import pypdfium2

    with _pdfium_lock:
        doc = pypdfium2.PdfDocument(pdf_bytes)
        try:
            for page_idx, regions in enumerate(pages_regions):
                if page_idx >= len(doc):
                    break
                page = doc[page_idx]
                try:
                    crop_box = _page_crop_box(page)
                    rotation = _page_rotation(page)
                    _attach_bbox_pdf_pts(crop_box, regions, rotation)
                    textpage = open_text_page(page)
                    try:
                        if textpage.count_chars() == 0:
                            continue
                        _fill_page_regions_from_textpage(
                            textpage,
                            crop_box,
                            regions,
                            min_chars=min_chars,
                            eligible_labels=eligible_labels,
                            min_printable_ratio=min_printable_ratio,
                            page_idx=page_idx,
                            rotation=rotation,
                            page=page,
                        )
                    finally:
                        textpage.close()
                finally:
                    page.close()
        finally:
            doc.close()
    return pages_regions


def fill_native_text_and_fonts(
    pdf_bytes: bytes,
    pages_regions: list[list[dict]],
    *,
    min_chars: int,
    eligible_labels: frozenset[str] = DEFAULT_ELIGIBLE_LABELS,
    min_printable_ratio: float = 0.85,
) -> list[list[dict]]:
    """Native-text fill and font-metadata sampling from a single PDF open.

    Passes 1 (:func:`fill_regions_from_native_text`) and 2
    (:func:`fill_font_metadata`) each opened the document and derived a textpage
    per page over the *same* pages. This combined pass opens the document once
    and derives one textpage per page that serves BOTH — halving the pdfium
    open/textpage work for native PDFs — under a single acquisition of
    :data:`pdfium_lock`.

    Output is identical to calling the two functions in sequence, with the
    per-pass fallback contract preserved: the font-metadata pass is best-effort
    *per page* — a failure there is logged and skipped so it never discards the
    native-text fill already applied on that page. A failure in the native-text
    fill propagates (as in :func:`fill_regions_from_native_text`) so the caller
    can fall back to full OCR.

    Mutates *pages_regions* in place and returns the same list.
    """
    import pypdfium2

    with _pdfium_lock:
        doc = pypdfium2.PdfDocument(pdf_bytes)
        try:
            for page_idx, regions in enumerate(pages_regions):
                if page_idx >= len(doc):
                    break
                page = doc[page_idx]
                try:
                    crop_box = _page_crop_box(page)
                    rotation = _page_rotation(page)
                    # Page geometry (font pass) and the PDF-point bbox attach to
                    # every region with or without a text layer — set them before
                    # the char-count gate.
                    _attach_page_dimensions(page, regions)
                    _attach_bbox_pdf_pts(crop_box, regions, rotation)
                    textpage = open_text_page(page)
                    try:
                        n_chars = textpage.count_chars()
                        if n_chars == 0:
                            continue
                        # Pass 1: native-text fill (propagates on failure).
                        _fill_page_regions_from_textpage(
                            textpage,
                            crop_box,
                            regions,
                            min_chars=min_chars,
                            eligible_labels=eligible_labels,
                            min_printable_ratio=min_printable_ratio,
                            page_idx=page_idx,
                            rotation=rotation,
                            page=page,
                        )
                        # Pass 2: font metadata — best-effort. A failure here
                        # must NOT discard the native-text fill above.
                        try:
                            _sample_page_font_metadata(
                                textpage, crop_box, n_chars, regions, rotation
                            )
                        except Exception:  # noqa: BLE001
                            logger.warning(
                                "Font metadata sampling failed on page %d; "
                                "keeping native-text fill",
                                page_idx,
                                exc_info=True,
                            )
                    finally:
                        textpage.close()
                finally:
                    page.close()
        finally:
            doc.close()
    return pages_regions
